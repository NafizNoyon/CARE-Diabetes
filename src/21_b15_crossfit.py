# CARE-Diabetes | B15 Cross-fitting of the validation subset
# Notebook cell 40 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B15: SENSITIVITY ANALYSIS - REUSE OF THE VALIDATION SUBSET (cross-fitting)
#   Main analysis: ONE validation subset (n=635) for early stopping, Youden threshold,
#   Platt recalibration AND conformal calibration.
#   Here: validation split 50/50 (stratified, seed 42) into halves A and B.
#     Fold 1: early stopping + threshold + Platt on A ; conformal calibration on B
#     Fold 2: the reverse
#   Compared with the original "reuse" scheme, refitted in the same run (reproduction check).
#   * Same locked split, preprocessing, class weights and hyper-parameters as the paper
#   * Six non-recurrent full (14-predictor) models; locked test set used for evaluation only
# ==========================================================
import os, glob, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier

b15_t0 = time.time()
SEED, TARGET, EPS = 42, "diabetic", 1e-6
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES, TAB = os.path.join(OUT, "results"), os.path.join(OUT, "results", "manuscript_tables")
for d in (RES, TAB):
    os.makedirs(d, exist_ok=True)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found - run cells B1-B3 first (they save the locked split).")
    return hits[0]

# ---------- 1. Locked split ----------
tr, va, te = (pd.read_csv(find(f)) for f in ("diabd_train.csv", "diabd_validation.csv", "diabd_test.csv"))
CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi",
        "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr, va, te):
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
y_tr, y_va, y_te = (d[TARGET].values.astype(int) for d in (tr, va, te))
assert (len(te), y_te.sum(), len(va), y_va.sum(), len(tr), y_tr.sum()) == (1058, 68, 635, 41, 3595, 233), \
    "Split does not match the locked split used in the paper"

idx_a, idx_b = train_test_split(np.arange(len(va)), test_size=0.5, random_state=SEED, stratify=y_va)
print(f"Validation halves: A n={len(idx_a)} ({y_va[idx_a].sum()} diabetic), B n={len(idx_b)} ({y_va[idx_b].sum()} diabetic)")

pre = ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]),
                          [f for f in FULL if f in CONT]),
                         ("b", SimpleImputer(strategy="most_frequent"), [f for f in FULL if f in BIN])],
                        remainder="drop").fit(tr[FULL])                       # TRAIN only
X_tr, X_va, X_te = (pre.transform(d[FULL]) for d in (tr, va, te))
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())

def fit(name, es_idx):
    """Fit one model; es_idx = validation rows used for early stopping (boosting models only)."""
    Xe, ye = X_va[es_idx], y_va[es_idx]
    if name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(X_tr, y_tr)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                   random_state=SEED).fit(X_tr, y_tr)
    elif name == "AdaBoost":
        m = AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=SEED).fit(
            X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1, reg_lambda=1.0, scale_pos_weight=spw, eval_metric="logloss",
                          early_stopping_rounds=100, random_state=SEED, n_jobs=-1).fit(
            X_tr, y_tr, eval_set=[(Xe, ye)], verbose=False)
    elif name == "CatBoost":
        m = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100, use_best_model=True,
                               random_seed=SEED, verbose=0, allow_writing_files=False).fit(X_tr, y_tr, eval_set=(Xe, ye))
    else:
        m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=SEED,
                           n_jobs=-1, verbose=-1).fit(X_tr, y_tr, eval_set=[(Xe, ye)],
                                                       callbacks=[lgb_es(100, verbose=False)])
    return m.predict_proba(X_va)[:, 1], m.predict_proba(X_te)[:, 1]

def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))

def platt(p_fit, y_fit, p_new):
    g = sm.GLM(y_fit, sm.add_constant(logit(np.clip(p_fit, EPS, 1 - EPS))), family=sm.families.Binomial()).fit()
    return 1 / (1 + np.exp(-(g.params[0] + g.params[1] * logit(np.clip(p_new, EPS, 1 - EPS)))))

def calib(y, p, n_bins=10):
    p = np.clip(p, EPS, 1 - EPS); lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1)); bins[0], bins[-1] = 0, 1
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(n_bins) if (idx == b).any())
    return brier_score_loss(y, p), ece, citl, slope

def mondrian(p_cal, y_cal, p_new, alpha):
    q = {}
    for c in (0, 1):
        s = (1 - p_cal[y_cal == 1]) if c == 1 else p_cal[y_cal == 0]
        lvl = np.ceil((len(s) + 1) * (1 - alpha)) / len(s)
        q[c] = 1.0 if lvl > 1 else float(np.quantile(s, lvl, method="higher"))
    return p_new <= q[0], (1 - p_new) <= q[1]

def evaluate(scheme, model, p_va, p_te, fit_idx, cal_idx):
    thr = youden(y_va[fit_idx], p_va[fit_idx]); pred = (p_te >= thr).astype(int)
    brier, ece, citl, slope = calib(y_te, platt(p_va[fit_idx], y_va[fit_idx], p_te))
    row = {"Scheme": scheme, "Model": model, "ROC_AUC": roc_auc_score(y_te, p_te), "Threshold": thr,
           "Sensitivity": pred[y_te == 1].mean(), "Specificity": 1 - pred[y_te == 0].mean(),
           "MCC": matthews_corrcoef(y_te, pred), "Brier_recal": brier, "ECE_recal": ece,
           "CITL_recal": citl, "Slope_recal": slope}
    for alpha in (0.10, 0.05):
        inc0, inc1 = mondrian(p_va[cal_idx], y_va[cal_idx], p_te, alpha)
        cover = np.where(y_te == 1, inc1, inc0)
        a = f"a{int(alpha * 100):02d}"
        row.update({f"Coverage_{a}": cover.mean(), f"Coverage_diabetic_{a}": cover[y_te == 1].mean(),
                    f"Coverage_nondiabetic_{a}": cover[y_te == 0].mean(), f"Ambiguous_{a}": (inc0 & inc1).mean()})
    return row

# ---------- 2. Fit and evaluate ----------
MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]
all_idx = np.arange(len(va)); rows = []
for m in MODELS:
    p_va, p_te = fit(m, all_idx)                                              # original scheme
    rows.append(evaluate("Reuse (original)", m, p_va, p_te, all_idx, all_idx))
    for k, (f_idx, c_idx) in enumerate(((idx_a, idx_b), (idx_b, idx_a)), start=1):
        p_va, p_te = fit(m, f_idx)                                            # early stopping on fitting half only
        rows.append(evaluate(f"Cross-fit fold {k}", m, p_va, p_te, f_idx, c_idx))
    print(f"  {m} done ({time.time() - b15_t0:.0f}s)")
res = pd.DataFrame(rows)
num = res.columns.drop(["Scheme", "Model"])
cf = res[res["Scheme"].str.startswith("Cross-fit")].groupby("Model", sort=False)[num].mean().reset_index()
res = pd.concat([res, cf.assign(Scheme="Cross-fit (mean of 2 folds)")], ignore_index=True)
res.to_csv(os.path.join(RES, "b15_crossfit_validation_reuse.csv"), index=False)

order = ["Reuse (original)", "Cross-fit (mean of 2 folds)", "Cross-fit fold 1", "Cross-fit fold 2"]
t25 = res.assign(Scheme=pd.Categorical(res["Scheme"], order, ordered=True),
                 Model=pd.Categorical(res["Model"], MODELS, ordered=True)).sort_values(["Scheme", "Model"])
t25 = t25[["Scheme", "Model", "ROC_AUC", "Sensitivity", "Specificity", "MCC", "ECE_recal", "Slope_recal",
           "Coverage_diabetic_a10", "Coverage_nondiabetic_a10", "Ambiguous_a10",
           "Coverage_diabetic_a05", "Coverage_nondiabetic_a05", "Ambiguous_a05"]].round(3)
t25.to_csv(os.path.join(TAB, "TableS25_Crossfit_validation_reuse.csv"), index=False)

# ---------- 3. Report ----------
pd.set_option("display.width", 250, "display.max_columns", None)
chk = res[res["Scheme"] == "Reuse (original)"].set_index("Model")["ROC_AUC"].round(3).to_dict()
print("\nReproduction check - test ROC-AUC, original scheme "
      "(paper: LR 0.826, RF 0.854, AdaBoost 0.850, XGBoost 0.842, CatBoost 0.860, LightGBM 0.839):\n ", chk)
print("\nTable S25 (locked test set):")
print(t25.to_string(index=False))
print(f"\nSaved: results/b15_crossfit_validation_reuse.csv, manuscript_tables/TableS25_Crossfit_validation_reuse.csv"
      f"  ({time.time() - b15_t0:.0f}s)")
