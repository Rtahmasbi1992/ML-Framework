
import os
os.environ["PYTHONHASHSEED"] = "42"
os.environ["TF_DETERMINISTIC_OPS"] = "1"
os.environ["TF_CUDNN_DETERMINISTIC"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"   # stable numerics on CPU
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"    # hide INFO/WARNING from TF backend

import time
import random
from typing import Tuple
from datetime import datetime  # <-- timestamp

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
import shap

import tensorflow as tf
from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

from deap import base, creator, tools

try:
    tf.get_logger().setLevel("ERROR")
    tf.autograph.set_verbosity(0)
    from absl import logging as absl_logging
    absl_logging.set_verbosity(absl_logging.ERROR)
except Exception:
    pass

# ---------------------------- Configuration ----------------------------
RANDOM_SEED = 42

DATA_PATH = os.path.expanduser(
    r"DATA PATH"
)

# === Speed switch ===
FAST_MODE = True  

if FAST_MODE:
    EPOCHS = 50         
    BATCH_SIZE = 8
    N_FOLDS = 3        
    GA_POP_SIZE = 8     
    GA_GENERATIONS = 5  
    SHAP_NSAMPLES = 50 
    SHAP_BG_MAX = 100    
else:
    EPOCHS = 100
    BATCH_SIZE = 8
    N_FOLDS = 8
    GA_POP_SIZE = 20
    GA_GENERATIONS = 10
    SHAP_NSAMPLES = 50
    SHAP_BG_MAX = 100

RUN_EAGERLY = True  

# ------------------------ Determinism & Threads ------------------------
def set_global_determinism(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism(True)  
    except Exception:
        pass
    try:
        tf.config.threading.set_inter_op_parallelism_threads(1)
        tf.config.threading.set_intra_op_parallelism_threads(1)
    except Exception:
        pass

set_global_determinism(RANDOM_SEED)

# --------------------------- tf.data Options ---------------------------
def dataset_options_single_thread_no_parallel_map() -> tf.data.Options:
    """
    Return tf.data Options that disable map parallelization and keep threading to 1.
    This minimizes 'ParallelMapDataset' noise on some TF/Python combos.
    """
    opts = tf.data.Options()
    try:
        opts.experimental_optimization.map_parallelization = False
        opts.experimental_optimization.apply_default_optimizations = False
    except Exception:
        pass
    try:
        opts.threading.private_threadpool_size = 1
        opts.threading.max_intra_op_parallelism = 1
    except Exception:
        pass
    return opts

def make_dataset(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> tf.data.Dataset:
    """
    Simple Dataset -> batch -> prefetch(0), with safe Options applied.
    """
    ds = tf.data.Dataset.from_tensor_slices((X.astype(np.float32), y.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(X), seed=RANDOM_SEED, reshuffle_each_iteration=False)
    ds = ds.batch(batch_size, drop_remainder=False)
    ds = ds.prefetch(0) 
    ds = ds.with_options(dataset_options_single_thread_no_parallel_map())
    return ds

# --------------------------- Model Builder ----------------------------
def create_ann_model(
    input_dim: int,
    num_hidden_layers: int,
    neurons_per_layer: int,
    learning_rate: float,
) -> Model:
    """
    Build a feedforward ANN with EXACTLY `num_hidden_layers` hidden layers.
    """
    inputs = Input(shape=(input_dim,))
    x = inputs
    for _ in range(int(num_hidden_layers)):
        x = Dense(int(neurons_per_layer), activation="relu")(x)
    outputs = Dense(1, name="stress_output")(x)
    model = Model(inputs, outputs)
    model.compile(
        optimizer=Adam(learning_rate=float(learning_rate)),
        loss="mean_squared_error",
        run_eagerly=RUN_EAGERLY,
    )
    return model

# ------------------------ GA progress accounting -----------------------
_PERF = {"evals": 0, "total_sec": 0.0}

def _note_eval_duration(seconds: float) -> None:
    _PERF["evals"] += 1
    _PERF["total_sec"] += seconds

# ------------------------- GA Fitness Function -------------------------
def evaluate_ann(individual, X: pd.DataFrame, y: pd.Series, n_folds: int = N_FOLDS) -> Tuple[float]:
    """
    Mean MSE over K-Fold splits for ANN defined by `individual` = [num_layers, neurons, learning_rate].
    """
    t_start_eval = time.perf_counter()

    num_layers = int(individual[0])
    neurons = max(1, int(individual[1]))
    lr = float(individual[2])

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    mse_scores = []

    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
        y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_te_scaled = scaler.transform(X_te)

      
        n = len(X_tr_scaled)
        val_size = max(1, int(0.1 * n))
        X_train_fold, X_val_fold = X_tr_scaled[:-val_size], X_tr_scaled[-val_size:]
        y_train_fold, y_val_fold = y_tr.values[:-val_size], y_tr.values[-val_size:]

        train_ds = make_dataset(X_train_fold, y_train_fold, BATCH_SIZE, shuffle=True)
        val_ds   = make_dataset(X_val_fold,   y_val_fold,   BATCH_SIZE, shuffle=False)

        model = create_ann_model(
            input_dim=X_tr_scaled.shape[1],
            num_hidden_layers=num_layers,
            neurons_per_layer=neurons,
            learning_rate=lr,
        )
        es = EarlyStopping(monitor="val_loss", patience=10, min_delta=1e-5, restore_best_weights=True)
        model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, verbose=0, callbacks=[es])

        preds = model.predict(X_te_scaled.astype(np.float32), verbose=0)
        if np.isnan(preds).any():
            _note_eval_duration(time.perf_counter() - t_start_eval)
            return (np.inf,)  
        mse_scores.append(mean_squared_error(y_te, preds))

    _note_eval_duration(time.perf_counter() - t_start_eval)
    return (float(np.mean(mse_scores)),)

# ---------------------------- GA Search --------------------------------
def run_genetic_algorithm(X: pd.DataFrame, y: pd.Series,
                          n_gen: int = GA_GENERATIONS, pop_size: int = GA_POP_SIZE):
    """
    Deterministic GA with per-generation progress + ETA.
    """

    if "FitnessMin" not in creator.__dict__:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    toolbox.register("num_layers", random.randint, 1, 3)
    toolbox.register("neurons", random.randint, 8, 64)
    toolbox.register("lr", random.uniform, 1e-4, 1e-2)

    def init_individual():
        return creator.Individual([toolbox.num_layers(),
                                   toolbox.neurons(),
                                   toolbox.lr()])
    toolbox.register("individual", init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("mate", tools.cxBlend, alpha=0.5)

    def mutate_individual(ind):
        ind[0] = random.randint(1, 5)
        ind[1] = random.randint(5, 100)
        ind[2] = min(1e-2, max(1e-4, ind[2] + random.uniform(-0.01, 0.01)))
        return (ind,)

    toolbox.register("mutate", mutate_individual)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("evaluate", evaluate_ann, X=X, y=y)
    toolbox.register("map", map) 


    pop = toolbox.population(n=pop_size)
    invalid = [ind for ind in pop if not ind.fitness.valid]
    print(f"\n[GA] Evaluating initial population of {len(invalid)} individuals...")
    fits = list(toolbox.map(toolbox.evaluate, invalid))
    for ind, fit in zip(invalid, fits):
        ind.fitness.values = fit

    total_evals_expected = pop_size * (n_gen + 1)
    print(f"[GA] Total expected evaluations ~ {total_evals_expected}.")
    print(f"[GA] FAST_MODE={FAST_MODE}, EPOCHS={EPOCHS}, FOLDS={N_FOLDS}, POP={pop_size}, GEN={n_gen}")


    start_time = time.perf_counter()
    def eta():
        if _PERF["evals"] == 0:
            return "estimating..."
        avg = _PERF["total_sec"] / _PERF["evals"]
        remaining = total_evals_expected - _PERF["evals"]
        return f"~{int(remaining * avg)}s remaining"


    for g in range(1, n_gen + 1):
        # offspring creation
        offspring = tools.selTournament(pop, len(pop), tournsize=3)
        offspring = list(map(toolbox.clone, offspring))
        for i in range(0, len(offspring), 2):
            if i + 1 < len(offspring):
                tools.cxBlend(offspring[i], offspring[i + 1], alpha=0.5)
            if random.random() < 0.2:
                mutate_individual(offspring[i])
            if i + 1 < len(offspring) and random.random() < 0.2:
                mutate_individual(offspring[i + 1])
            del offspring[i].fitness.values
            if i + 1 < len(offspring):
                del offspring[i + 1].fitness.values

        invalid = [ind for ind in offspring if not ind.fitness.valid]
        print(f"[GA][Gen {g}/{n_gen}] Evaluating {len(invalid)} individuals... ({eta()})")
        gen_t0 = time.perf_counter()
        fits = list(toolbox.map(toolbox.evaluate, invalid))
        for ind, fit in zip(invalid, fits):
            ind.fitness.values = fit
        gen_elapsed = time.perf_counter() - gen_t0

   
        pop = tools.selBest(pop + offspring, k=len(pop))
        best = tools.selBest(pop, k=1)[0]
        avg_fit = np.mean([ind.fitness.values[0] for ind in pop])
        print(f"[GA][Gen {g}] best MSE={best.fitness.values[0]:.6f}, avg MSE={avg_fit:.6f}, gen_time={gen_elapsed:.1f}s, total_evals={_PERF['evals']}/{total_evals_expected} ({eta()})")

    elapsed = time.perf_counter() - start_time
    print(f"[GA] Done in {elapsed:.1f}s. Best: {tools.selBest(pop, k=1)[0]}")
    return tools.selBest(pop, k=1)[0], elapsed  

# -------------------------- SHAP Explainability ------------------------
def explain_with_shap_and_save(model: Model,
                               X_scaled_df: pd.DataFrame,
                               feature_names_all: list,
                               out_dir: str,
                               filename_prefix: str) -> dict:
    """
    SHAP (KernelExplainer). Mean|abs| SHAP for 'strain_rate' & 'temperature' only.
    Robust to SHAP returning (n,f), (n,f,1), or list[...] for single-output models.
    """
    matplotlib.rcParams["font.family"] = "Times New Roman"
    matplotlib.rcParams["font.size"] = 12

    prev_eager = tf.config.functions_run_eagerly()
    tf.config.run_functions_eagerly(True)
    try:
        bg_max = globals().get("SHAP_BG_MAX", 100)
        nsamples = globals().get("SHAP_NSAMPLES", 50)

        background = X_scaled_df.sample(min(bg_max, len(X_scaled_df)), random_state=RANDOM_SEED)

        
        predict_fn = lambda x: model.predict(x, verbose=0).reshape(-1)

        explainer = shap.KernelExplainer(predict_fn, background.values)
        shap_vals = explainer.shap_values(X_scaled_df.values, nsamples=nsamples)

        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        shap_vals = np.asarray(shap_vals)
        if shap_vals.ndim == 3 and shap_vals.shape[-1] == 1:
            shap_vals = shap_vals[..., 0]
        elif shap_vals.ndim != 2:
            raise ValueError(f"Unexpected SHAP values shape: {shap_vals.shape}")

        shap_df = pd.DataFrame(shap_vals, columns=feature_names_all)

        target_feats = ["strain_rate", "temperature"]
        for f in target_feats:
            if f not in feature_names_all:
                raise KeyError(f"Feature missing for SHAP: {f}")
        mean_abs = shap_df[target_feats].abs().mean(axis=0).to_dict()

        base = os.path.join(out_dir, filename_prefix)
        idxs = [feature_names_all.index(f) for f in target_feats]

      
        plt.figure()
        shap.summary_plot(shap_vals[:, idxs], X_scaled_df[target_feats], plot_type="bar", show=False)
        plt.tight_layout()
        plt.savefig(f"{base}_shap_bar.png", dpi=300)
        plt.close()

      
        plt.figure()
        shap.summary_plot(shap_vals[:, idxs], X_scaled_df[target_feats], show=False)
        plt.tight_layout()
        plt.savefig(f"{base}_shap_beeswarm.png", dpi=300)
        plt.close()

       
        for f in target_feats:
            plt.figure()
            shap.dependence_plot(
                f,
                shap_values=shap_vals,
                features=X_scaled_df,
                feature_names=feature_names_all,
                interaction_index=None,
                show=False
            )
            plt.tight_layout()
            plt.savefig(f"{base}_shap_dependence_{f}.png", dpi=300)
            plt.close()

        return mean_abs
    finally:
        tf.config.run_functions_eagerly(prev_eager)

# ----------------------------- Utilities -------------------------------
def script_dir_and_prefix() -> Tuple[str, str]:
    try:
        script_path = os.path.abspath(__file__)
    except NameError:
        script_path = os.path.abspath(os.getcwd())
    return os.path.dirname(script_path), os.path.splitext(os.path.basename(script_path))[0]

def save_predictions_text(df_in: pd.DataFrame,
                          preds: np.ndarray,
                          run_timestamp: str,       
                          ga_seconds: float,
                          best_hparams: tuple,
                          train_seconds: float,
                          predict_seconds: float,
                          shap_mean_abs: dict,
                          ga_budget: dict,           
                          out_dir: str,
                          filename_prefix: str) -> str:
    """
    Save predictions + timestamp + GA budget + GA time + best hyperparams + timings + mean|abs| SHAP.
    """
    out_path = os.path.join(out_dir, f"{filename_prefix}_predictions.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        
        f.write(f"Run timestamp: {run_timestamp}\n")

      
        f.write("\nPredictions for new_df (strain, strain_rate, temperature -> stress)\n")
        for row, p in zip(df_in.to_dict(orient="records"), preds.ravel()):
            s = [str(row.get(k, "")) for k in ("strain", "strain_rate", "temperature")]
            f.write(f"{', '.join(s)} -> {float(p):.6f}\n")

        
        f.write("\n-- GA Setup (Budget) --\n")
        f.write(f"FAST_MODE: {ga_budget.get('FAST_MODE')}\n")
        f.write(f"Population: {ga_budget.get('POP')}\n")
        f.write(f"Generations: {ga_budget.get('GEN')}\n")
        f.write(f"Folds (KFold): {ga_budget.get('FOLDS')}\n")
        f.write(f"Epochs per fit: {ga_budget.get('EPOCHS')}\n")
        f.write(f"Batch size: {ga_budget.get('BATCH_SIZE')}\n")
        f.write(f"SHAP nsamples: {ga_budget.get('SHAP_NSAMPLES')}\n")
        f.write(f"SHAP background max: {ga_budget.get('SHAP_BG_MAX')}\n")

      
        layers, neurons, lr = int(best_hparams[0]), int(best_hparams[1]), float(best_hparams[2])
        f.write("\n-- GA Hyperparameter Search --\n")
        f.write(f"GA optimization time (s): {ga_seconds:.6f}\n")
        f.write("Best hyperparameters used for final model:\n")
        f.write(f"  layers: {layers}\n")
        f.write(f"  neurons_per_layer: {neurons}\n")
        f.write(f"  learning_rate: {lr:.6f}\n")

      
        f.write("\n-- Timings --\n")
        f.write(f"Training time (s): {train_seconds:.6f}\n")
        f.write(f"Prediction time (s): {predict_seconds:.6f}\n")

        
        f.write("\n-- Mean |SHAP| (global importance) --\n")
        for k in ("strain_rate", "temperature"):
            v = shap_mean_abs.get(k, float("nan"))
            f.write(f"{k}: {v:.6f}\n")

    print(f"Saved predictions to: {out_path}")
    return out_path

# ------------------------------- Main ----------------------------------
if __name__ == "__main__":
    # Load data
    data = pd.read_csv(DATA_PATH)
    X = data[["strain", "strain_rate", "temperature"]]
    y = data["stress"]

    
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # GA hyperparameter search (deterministic) with progress/ETA
    best, ga_elapsed = run_genetic_algorithm(X, y, n_gen=GA_GENERATIONS, pop_size=GA_POP_SIZE)
    ga_elapsed = float(ga_elapsed)
    print("Best hyperparameters (layers, neurons, lr):", best)
    print(f"GA optimization time: {ga_elapsed:.2f} s")

    # Final training on all data (with timing); small val holdout for EarlyStopping
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)

    n_all = len(X_scaled_df)
    val_size_all = max(1, int(0.1 * n_all))
    X_train_all, X_val_all = X_scaled[:-val_size_all], X_scaled[-val_size_all:]
    y_train_all, y_val_all = y.values[:-val_size_all], y.values[-val_size_all:]

    train_ds_all = make_dataset(X_train_all, y_train_all, BATCH_SIZE, shuffle=True)
    val_ds_all   = make_dataset(X_val_all,   y_val_all,   BATCH_SIZE, shuffle=False)

    final_model = create_ann_model(
        input_dim=X_scaled_df.shape[1],
        num_hidden_layers=int(best[0]),
        neurons_per_layer=int(best[1]),
        learning_rate=float(best[2]),
    )
    es = EarlyStopping(monitor="val_loss", patience=10, min_delta=1e-5, restore_best_weights=True)

    t0 = time.perf_counter()
    final_model.fit(train_ds_all, validation_data=val_ds_all, epochs=EPOCHS, verbose=1, callbacks=[es])
    train_elapsed = time.perf_counter() - t0

    # Predict on new examples (scaled) with timing
    new_df = pd.DataFrame({
        "strain": [TARGET STRAINS],
        "strain_rate": [TARGET STRAIN RATE]*4,
        "temperature": [TARGET TEMPERATURE]*4
    })
    t1 = time.perf_counter()
    preds = final_model.predict(scaler.transform(new_df).astype(np.float32), verbose=0)
    predict_elapsed = time.perf_counter() - t1
    print("Predictions:", preds.ravel())

    # SHAP (only strain_rate & temperature) and save PNGs
    out_dir, base_prefix = script_dir_and_prefix()
    shap_mean_abs = explain_with_shap_and_save(
        model=final_model,
        X_scaled_df=X_scaled_df,
        feature_names_all=list(X.columns),
        out_dir=out_dir,
        filename_prefix=base_prefix
    )
    print("Mean |SHAP|:", shap_mean_abs)

    # Prepare GA budget info for TXT
    ga_budget = {
        "FAST_MODE": FAST_MODE,
        "POP": GA_POP_SIZE,
        "GEN": GA_GENERATIONS,
        "FOLDS": N_FOLDS,
        "EPOCHS": EPOCHS,
        "BATCH_SIZE": BATCH_SIZE,
        "SHAP_NSAMPLES": SHAP_NSAMPLES,
        "SHAP_BG_MAX": SHAP_BG_MAX,
    }

    # Save predictions + timestamp + GA budget + GA time + hyperparams + timings + mean|abs| SHAP
    save_predictions_text(
        df_in=new_df,
        preds=preds,
        run_timestamp=run_ts,         
        ga_seconds=ga_elapsed,
        best_hparams=best,
        train_seconds=train_elapsed,
        predict_seconds=predict_elapsed,
        shap_mean_abs=shap_mean_abs,
        ga_budget=ga_budget,           
        out_dir=out_dir,
        filename_prefix=base_prefix
    )
