# ML & Johnson–Cook Modeling — Reproducible Code and Dataset

This repository contains the dataset and two Python implementations used in our article to (i) model the flow stress of a metallic material and (ii) compare machine-learning regressors against a constitutive baseline (Johnson–Cook-style parameterization). The two ML models are:

- **ANN.py** — Feed‑forward Artificial Neural Network (TensorFlow/Keras) with a **genetic algorithm (GA)** for hyperparameter tuning, **K‑Fold** cross‑validation, and **SHAP** explainability.
- **XGBR.py** — Gradient boosting regressor using **XGBoost**, also tuned by a **GA** with K‑Fold CV and SHAP analysis (TreeExplainer).

The dataset is provided as `All in one.csv` and contains the features and target used for training and evaluation.

> **Reproducibility:** Both scripts set seeds, disable parallel data‑map transforms, and run single‑threaded where appropriate to reduce nondeterminism. Each run saves a timestamped summary of hyperparameters, timings, and SHAP statistics to a `*_predictions.txt` file.

---

## Repository Contents

```
.
├── All in one.csv      # Dataset used to train/evaluate the models
├── ANN.py              # ANN with GA + K-Fold + SHAP (KernelExplainer)
├── XGBR.py             # XGBoost regressor with GA + K-Fold + SHAP (TreeExplainer)
├── requirements_ann.txt    # Exact Python packages for ANN.py
└── requirements_xgbr.txt   # Exact Python packages for XGBR.py
```

---

## Dataset

- **File:** `All in one.csv`
- **Expected columns:** `strain`, `strain_rate`, `temperature`, `stress`
- **Target:** `stress`
- **Features used:** `strain`, `strain_rate`, `temperature`

If your file has different column names, either rename the headers or adjust the column selections in the scripts.

---

## How the scripts work (high level)

### 1) Genetic Algorithm (GA) Search
Both scripts use **DEAP** to search hyperparameters that minimize the **mean MSE over K‑Fold splits**. Each generation prints:
- best and average MSE in the population,
- elapsed time per generation,
- total evaluations and a rough ETA.

### 2) Final Training & Prediction
After GA, a model is retrained on nearly all data (a small validation slice is kept for early stopping in ANN) and used to **predict stress** for a small set of user‑specified inputs (see “Targets for prediction” below).

### 3) Explainability via SHAP
- **ANN.py** uses **KernelExplainer** (model‑agnostic) and saves:
  - bar plot of mean |SHAP| for `strain_rate` and `temperature`,
  - beeswarm for those features,
  - dependence plots per feature.
- **XGBR.py** uses **TreeExplainer** (model‑specific) and saves the same figure set.

All figures are saved next to the script as PNGs with 300 dpi.

---

## Quick start

### 0) Recommended environment
- **Python:** 3.10–3.11
- Create and activate a virtual environment:
  ```bash
  python -m venv .venv
  source .venv/bin/activate  # on Windows: .venv\Scripts\activate
  ```

### 1) Install requirements
Install the file that corresponds to the script you want to run:

For the ANN:
```bash
pip install -r requirements_ann.txt
```

For the XGBoost regressor:
```bash
pip install -r requirements_xgbr.txt
```

> If you are on Apple Silicon or a machine without CUDA, the pinned **CPU** TensorFlow will be installed for ANN. If you have a CUDA setup, you can adjust the TensorFlow line accordingly.

### 2) Point the script to the dataset
In **both** `ANN.py` and `XGBR.py`, set the `DATA_PATH` constant to the CSV file. For example, if the files are in the repository root:

```python
DATA_PATH = os.path.expanduser(r"All in one.csv")
```

### 3) Targets for prediction (edit placeholders)
Each script contains a small **“new data”** block for predicting stress at specific conditions. Replace the placeholders with your targets:

**ANN.py**
```python
new_df = pd.DataFrame({
    "strain": [ ... your values ... ],
    "strain_rate": [ ... one value ... ] * N,
    "temperature": [ ... one value ... ] * N
})
```

**XGBR.py**
```python
new_data = pd.DataFrame({
    "strain": [ ... your values ... ],
    "strain_rate": [ ... one value ... ] * N,
    "temperature": [ ... one value ... ] * N
})
```

> Make sure the list lengths match (`N` rows).

### 4) Run
```bash
# ANN
python ANN.py

# XGBoost regressor
python XGBR.py
```

Both scripts will print GA progress, the best hyperparameters, training/prediction times, and will write a `*_predictions.txt` file in the same folder. SHAP figures (bar, beeswarm, dependence) are also saved next to the script.

---

## Reproducibility controls (ANN)
- Fixed seeds for Python, NumPy, and TensorFlow (`RANDOM_SEED = 42`).
- `tf.config.experimental.enable_op_determinism(True)` (when available).
- Single‑threaded dataset pipeline (`tf.data.Options`) and `prefetch(0)` to avoid background parallelism.
- Early stopping with a small validation split at each fold and final fit.
- GA budget is recorded (population, generations, folds, epochs, batch size, SHAP nsamples/background).

## Reproducibility controls (XGBR)
- Fixed seeds for Python/NumPy and `random_state` in XGBoost.
- `tree_method="hist"` and `n_jobs=1` for repeatability.
- Bound‑checking and repair of GA individuals to ensure valid hyperparameters reach XGBoost.

---

## Notes & tips

- If you change Python or library versions, re‑run both scripts to regenerate results.
- On some systems, **SHAP** can be slow. You can lower `SHAP_NSAMPLES` (ANN) or reduce the data size used for SHAP to speed up.
- If your dataset is large, consider increasing GA population/generations and adjusting K‑Fold to balance runtime and stability.

---

## License
Choose a license that fits your project (e.g., MIT).

## How to cite
If you publish this code with an article, add your citation here.
