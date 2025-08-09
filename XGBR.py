# ======================================================================

import os
import time
import random
from typing import Tuple
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

from deap import base, creator, tools
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

# ---------------------------- Configuration ----------------------------

RANDOM_SEED = 42

DATA_PATH = os.path.expanduser(
    r"DATA PATH"
)


OUTPUT_PREFIX = "XGBR-0.001-25"   

# === Speed switch ===
FAST_MODE = True 

if FAST_MODE:
    N_FOLDS = 8
    GA_POP_SIZE = 16
    GA_GENERATIONS = 10
else:
    N_FOLDS = 8
    GA_POP_SIZE = 16
    GA_GENERATIONS = 10

# XGBoost base settings for determinism & speed
XGB_BASE_PARAMS = dict(
    booster="gbtree",
    tree_method="hist",         
    predictor="cpu_predictor",
    random_state=RANDOM_SEED,
    n_jobs=1                    
)

# Global determinism
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Matplotlib styling for saved figures
matplotlib.rcParams["font.family"] = "Times New Roman"
matplotlib.rcParams["font.size"] = 12

# --------------------------- Utilities ---------------------------------

def script_dir_and_prefix() -> Tuple[str, str]:
    """Return (directory_of_this_script, base_filename_without_ext)."""
    try:
        script_path = os.path.abspath(__file__)
    except NameError:
        script_path = os.path.abspath(os.getcwd())
    return os.path.dirname(script_path), os.path.splitext(os.path.basename(script_path))[0]

def resolve_output_prefix() -> str:
    """Return OUTPUT_PREFIX if set; otherwise use the script's filename."""
    _, base = script_dir_and_prefix()
    return OUTPUT_PREFIX.strip() or base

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
        # Header / timestamp
        f.write(f"Run timestamp: {run_timestamp}\n")

        # Predictions
        f.write("\nPredictions for new_data (strain, strain_rate, temperature -> stress)\n")
        for row, p in zip(df_in.to_dict(orient="records"), np.asarray(preds).ravel()):
            s = [str(row.get(k, "")) for k in ("strain", "strain_rate", "temperature")]
            f.write(f"{', '.join(s)} -> {float(p):.6f}\n")

        # GA budget
        f.write("\n-- GA Setup (Budget) --\n")
        f.write(f"FAST_MODE: {ga_budget.get('FAST_MODE')}\n")
        f.write(f"Population: {ga_budget.get('POP')}\n")
        f.write(f"Generations: {ga_budget.get('GEN')}\n")
        f.write(f"Folds (KFold): {ga_budget.get('FOLDS')}\n")
        f.write(f"SHAP nsamples: {ga_budget.get('SHAP_NSAMPLES')}\n")
        f.write(f"SHAP background max: {ga_budget.get('SHAP_BG_MAX')}\n")

        # GA results
        (n_estimators, max_depth, learning_rate, subsample, colsample_bytree) = best_hparams
        f.write("\n-- GA Hyperparameter Search --\n")
        f.write(f"GA optimization time (s): {ga_seconds:.6f}\n")
        f.write("Best hyperparameters used for final model:\n")
        f.write(f"  n_estimators: {int(n_estimators)}\n")
        f.write(f"  max_depth: {int(max_depth)}\n")
        f.write(f"  learning_rate: {float(learning_rate):.6f}\n")
        f.write(f"  subsample: {float(subsample):.6f}\n")
        f.write(f"  colsample_bytree: {float(colsample_bytree):.6f}\n")

        # Train / Predict timings
        f.write("\n-- Timings --\n")
        f.write(f"Training time (s): {train_seconds:.6f}\n")
        f.write(f"Prediction time (s): {predict_seconds:.6f}\n")

        # SHAP summary
        f.write("\n-- Mean |SHAP| (global importance) --\n")
        for k in ("strain_rate", "temperature"):
            v = shap_mean_abs.get(k, float("nan"))
            f.write(f"{k}: {v:.6f}\n")

    print(f"Saved predictions to: {out_path}")
    return out_path

# --------------------- GA Fitness (KFold CV MSE) -----------------------

def evaluate_xgbr(individual, X: pd.DataFrame, y: pd.Series, n_folds: int = N_FOLDS) -> Tuple[float]:
    """
    Fitness = mean MSE over K-fold splits for XGBRegressor defined by:
    individual = [n_estimators, max_depth, learning_rate, subsample, colsample_bytree]
    """
    # Unpack genes
    n_estimators = int(individual[0])
    max_depth = int(individual[1])
    learning_rate = float(individual[2])
    subsample = float(individual[3])
    colsample_bytree = float(individual[4])

    # -------- Defensive clamp (guarantee valid values reach XGBoost) --------
    n_estimators = int(min(400, max(50, n_estimators)))         
    max_depth    = int(min(8,   max(2,  max_depth)))           
    learning_rate     = float(min(0.3, max(0.01, learning_rate))) 
    subsample         = float(min(1.0, max(1e-6, min(1.0, subsample))))       
    colsample_bytree  = float(min(1.0, max(1e-6, min(1.0, colsample_bytree)))) 
    # ------------------------------------------------------------------------

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    mse_scores = []

    for tr_idx, te_idx in kf.split(X):
        X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
        y_tr, y_te = y.iloc[tr_idx], y.iloc[te_idx]

        model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            **XGB_BASE_PARAMS
        )
        model.fit(X_tr, y_tr, verbose=False)
        preds = model.predict(X_te)
        mse_scores.append(mean_squared_error(y_te, preds))

    return (float(np.mean(mse_scores)),)

# ---------------------------- GA Search --------------------------------

_PERF = {"evals": 0, "total_sec": 0.0}

# --- NEW: repair helper -------------------------------------------------
def _repair_individual(ind):
    """Clamp genes to valid ranges after crossover/mutation."""
    # Integers
    ind[0] = int(round(ind[0])) 
    ind[1] = int(round(ind[1]))  
    ind[0] = min(400, max(50, ind[0]))     
    ind[1] = min(8,   max(2,  ind[1]))     
    # Floats
    ind[2] = float(min(0.3, max(0.01, ind[2])))  
    ind[3] = float(min(1.0,  max(0.7,  ind[3]))) 
    ind[4] = float(min(1.0,  max(0.7,  ind[4])))  
    return ind
# -----------------------------------------------------------------------

def run_genetic_algorithm(X: pd.DataFrame, y: pd.Series,
                          n_gen: int = GA_GENERATIONS, pop_size: int = GA_POP_SIZE):
    """
    Deterministic GA with per-generation progress + ETA for XGBRegressor hyperparameters.
    Individual = [n_estimators, max_depth, learning_rate, subsample, colsample_bytree]
    """
    # DEAP class guards
    if "FitnessMin" not in creator.__dict__:
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()
    # Recommended search ranges
    toolbox.register("n_estimators", random.randint, 50, 400)
    toolbox.register("max_depth", random.randint, 2, 8)
    toolbox.register("learning_rate", random.uniform, 0.01, 0.3)   
    toolbox.register("subsample", random.uniform, 0.7, 1.0)        
    toolbox.register("colsample_bytree", random.uniform, 0.7, 1.0)

    def init_individual():
        return creator.Individual([toolbox.n_estimators(),
                                   toolbox.max_depth(),
                                   toolbox.learning_rate(),
                                   toolbox.subsample(),
                                   toolbox.colsample_bytree()])
    toolbox.register("individual", init_individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("mate", tools.cxBlend, alpha=0.5)

    def mutate_individual(ind):
        # Integers
        ind[0] = random.randint(50, 400)   
        ind[1] = random.randint(2, 8)      
        # Floats (bounded perturbations)
        ind[2] = min(0.3, max(0.01, ind[2] + random.uniform(-0.05, 0.05)))  
        ind[3] = min(1.0,  max(0.7,  ind[3] + random.uniform(-0.2, 0.2)))    
        ind[4] = min(1.0,  max(0.7,  ind[4] + random.uniform(-0.2, 0.2)))    
        return (ind,)

    toolbox.register("mutate", mutate_individual)
    toolbox.register("select", tools.selTournament, tournsize=3)
    toolbox.register("evaluate", evaluate_xgbr, X=X, y=y)
    toolbox.register("map", map)  

    # Initial population + NEW: repair
    pop = toolbox.population(n=pop_size)
    for ind in pop:
        _repair_individual(ind)

    invalid = [ind for ind in pop if not ind.fitness.valid]
    print(f"\n[GA] Evaluating initial population of {len(invalid)} individuals...")
    t0_all = time.perf_counter()
    fits = list(toolbox.map(toolbox.evaluate, invalid))
    for ind, fit in zip(invalid, fits):
        ind.fitness.values = fit
    total_evals_expected = pop_size * (n_gen + 1)
    print(f"[GA] Total expected evaluations ~ {total_evals_expected}.")
    print(f"[GA] FAST_MODE={FAST_MODE}, FOLDS={N_FOLDS}, POP={pop_size}, GEN={n_gen}")

    def eta():
        if _PERF["evals"] == 0:
            return "estimating..."
        avg = _PERF["total_sec"] / max(_PERF["evals"], 1)
        remaining = total_evals_expected - _PERF["evals"]
        return f"~{int(remaining * avg)}s remaining"

    # Generations
    for g in range(1, n_gen + 1):
        offspring = tools.selTournament(pop, len(pop), tournsize=3)
        offspring = list(map(toolbox.clone, offspring))
        for i in range(0, len(offspring), 2):
            if i + 1 < len(offspring):
                tools.cxBlend(offspring[i], offspring[i + 1], alpha=0.5)
                _repair_individual(offspring[i])         
                _repair_individual(offspring[i + 1])

            if random.random() < 0.2:
                mutate_individual(offspring[i])
                _repair_individual(offspring[i])         

            if i + 1 < len(offspring) and random.random() < 0.2:
                mutate_individual(offspring[i + 1])
                _repair_individual(offspring[i + 1])     

            # invalidate fitness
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
        _PERF["evals"] += len(invalid)
        _PERF["total_sec"] += gen_elapsed
        print(f"[GA][Gen {g}] best MSE={best.fitness.values[0]:.6f}, avg MSE={avg_fit:.6f}, "
              f"gen_time={gen_elapsed:.1f}s, total_evals={_PERF['evals']}/{total_evals_expected} ({eta()})")

    ga_elapsed = time.perf_counter() - t0_all
    print(f"[GA] Done in {ga_elapsed:.1f}s. Best: {tools.selBest(pop, k=1)[0]}")
    return tools.selBest(pop, k=1)[0], ga_elapsed

# ----------------------- SHAP (TreeExplainer) --------------------------

def explain_with_shap_and_save(model: xgb.XGBRegressor,
                               X_df: pd.DataFrame,
                               out_dir: str,
                               filename_prefix: str) -> dict:
    """
    Compute SHAP (TreeExplainer), report mean|abs| SHAP for 'strain_rate' and 'temperature',
    and save PNG plots (bar, beeswarm, dependence). Fonts set globally.
    """
    feature_cols = ["strain_rate", "temperature"]
    for f in feature_cols:
        if f not in X_df.columns:
            raise KeyError(f"Feature missing for SHAP: {f}")

    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(X_df)  
    shap_df = pd.DataFrame(shap_vals, columns=list(X_df.columns))
    mean_abs = shap_df[feature_cols].abs().mean(axis=0).to_dict()

    base = os.path.join(out_dir, filename_prefix)
    idxs = [list(X_df.columns).index(f) for f in feature_cols]

    # Bar: mean|abs| for the two features
    plt.figure()
    shap.summary_plot(shap_vals[:, idxs], X_df[feature_cols], plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig(f"{base}_shap_bar.png", dpi=300)
    plt.close()

    # Beeswarm for the two features
    plt.figure()
    shap.summary_plot(shap_vals[:, idxs], X_df[feature_cols], show=False)
    plt.tight_layout()
    plt.savefig(f"{base}_shap_beeswarm.png", dpi=300)
    plt.close()

    # Dependence plots for each target feature
    for f in feature_cols:
        plt.figure()
        shap.dependence_plot(
            f,
            shap_values=shap_vals,
            features=X_df,
            feature_names=list(X_df.columns),
            interaction_index=None,
            show=False
        )
        plt.tight_layout()
        plt.savefig(f"{base}_shap_dependence_{f}.png", dpi=300)
        plt.close()

    return mean_abs

# -------------------------------- Main ---------------------------------

if __name__ == "__main__":
    # Load dataset
    data = pd.read_csv(DATA_PATH)
    X = data[["strain", "strain_rate", "temperature"]]
    y = data["stress"]

    # Timestamp
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ---- GA hyperparameter search (deterministic) ----
    best, ga_elapsed = run_genetic_algorithm(X, y)
    n_estimators = int(best[0])
    max_depth = int(best[1])
    learning_rate = float(best[2])
    subsample = float(best[3])
    colsample_bytree = float(best[4])

    print("Best hyperparameters (n_estimators, max_depth, lr, subsample, colsample_bytree):",
          (n_estimators, max_depth, learning_rate, subsample, colsample_bytree))
    print(f"GA optimization time: {ga_elapsed:.2f} s")

    # ---- Train final model (timed) ----
    final_model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        **XGB_BASE_PARAMS
    )
    t0 = time.perf_counter()
    final_model.fit(X, y, verbose=False)
    train_elapsed = time.perf_counter() - t0

    # ---- Predict on new examples (timed) ----
    new_data = pd.DataFrame({
        "strain": [TARGET STRAINS],
        "strain_rate": [TARGET STRAIN RATE]*4,
        "temperature": [TARGET TEMPERATURE]*4
    })
    t1 = time.perf_counter()
    preds = final_model.predict(new_data)
    predict_elapsed = time.perf_counter() - t1
    print("Predicted stress values for new data points:", preds)

    # ---- SHAP  ----
    out_dir, _ = script_dir_and_prefix()
    prefix = resolve_output_prefix()
    shap_mean_abs = explain_with_shap_and_save(
        model=final_model,
        X_df=X,  
        out_dir=out_dir,
        filename_prefix=prefix
    )
    print("Mean |SHAP|:", shap_mean_abs)

    # ---- Save TXT summary ----
    ga_budget = {
        "FAST_MODE": FAST_MODE,
        "POP": GA_POP_SIZE,
        "GEN": GA_GENERATIONS,
        "FOLDS": N_FOLDS,
        "SHAP_NSAMPLES": 0,    
        "SHAP_BG_MAX": 0        
    }
    save_predictions_text(
        df_in=new_data,
        preds=preds,
        run_timestamp=run_ts,
        ga_seconds=float(ga_elapsed),
        best_hparams=(n_estimators, max_depth, learning_rate, subsample, colsample_bytree),
        train_seconds=float(train_elapsed),
        predict_seconds=float(predict_elapsed),
        shap_mean_abs=shap_mean_abs,
        ga_budget=ga_budget,
        out_dir=out_dir,
        filename_prefix=prefix
    )
