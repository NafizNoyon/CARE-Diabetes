# ==========================================================
# STEP B22: HARRELL BOOTSTRAP OPTIMISM CORRECTION (Q1-013, analysis E6)
#   All 5,288 participants. 200 bootstrap replicates. The FULL pipeline is run inside each
#   replicate, exactly as in the main analysis (out-of-fold scheme):
#     preprocessing fitted on the sample; 5-fold stratified OOF predictions (early stopping on a
#     stratified 15% inner split); Platt scaling fitted on the OOF predictions; final model refitted
#     on the whole sample (boosting: median best iteration).
#   Apparent performance = model developed on the sample and evaluated on the same sample.
#   Optimism_b = apparent_b (bootstrap sample) - test_b (original 5,288).
#   Corrected = apparent (original data) - mean optimism.
#   Models: LR and CatBoost (best tree ensemble). Metrics: ROC-AUC, calibration slope and CITL
#   of the Platt-recalibrated probabilities. Aggregate numbers only. Runtime about 15-25 min.
# ==========================================================
import os, glob, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

t0 = time.time()
SEED, TARGET, EPS, NBOOT = 42, "diabetic", 1e-6, 200
OUT = "/kaggle/working/CARE_Diabetes_v2"; RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)
def find(name):
    hits = sorted(glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(f"{name} not found - run cells B1-B3 first.")
    return hits[0]
tr, va, te = (pd.read_csv(find(f)) for f in ("diabd_train.csv", "diabd_validation.csv", "diabd_test.csv"))
CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi",
        "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
ALL = pd.concat([tr, va, te], ignore_index=True)
for f, (lo, hi) in LIMITS.items():
    ALL.loc[~ALL[f].between(lo, hi), f] = np.nan
Y = ALL[TARGET].values.astype(int)
assert (len(ALL), Y.sum()) == (5288, 342), "Unexpected data"

def make_pre():
    c = [f for f in FULL if f in CONT]; b = [f for f in FULL if f in BIN]
    return ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c),
                              ("b", SimpleImputer(strategy="most_frequent"), b)], remainder="drop")
def fit_model(name, X, y, Xe=None, ye=None, n_iter=None):
    if name == "LR":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(X, y), None
    es = Xe is not None
    m = CatBoostClassifier(iterations=2000 if es else n_iter, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                           eval_metric="Logloss", early_stopping_rounds=100 if es else None, use_best_model=es,
                           random_seed=SEED, verbose=0, allow_writing_files=False, thread_count=-1)
    m.fit(X, y, eval_set=(Xe, ye)) if es else m.fit(X, y)
    return m, (m.get_best_iteration() + 1 if es else n_iter)

def pipeline(name, D, y):
    """Full main-analysis pipeline on data D: returns a function giving recalibrated probabilities."""
    oof = np.zeros(len(y)); best = []
    for fi, hi in StratifiedKFold(5, shuffle=True, random_state=SEED).split(D, y):
        a, b = train_test_split(fi, test_size=0.15, random_state=SEED, stratify=y[fi])
        pre = make_pre().fit(D.iloc[a][FULL])
        m, bn = fit_model(name, pre.transform(D.iloc[a][FULL]), y[a], pre.transform(D.iloc[b][FULL]), y[b])
        oof[hi] = m.predict_proba(pre.transform(D.iloc[hi][FULL]))[:, 1]
        if bn: best.append(bn)
    g = sm.GLM(y, sm.add_constant(logit(np.clip(oof, EPS, 1 - EPS))), family=sm.families.Binomial()).fit()
    ab = g.params
    pre = make_pre().fit(D[FULL])
    m, _ = fit_model(name, pre.transform(D[FULL]), y, n_iter=int(np.median(best)) if best else None)
    return lambda E: 1 / (1 + np.exp(-(ab[0] + ab[1] * logit(np.clip(m.predict_proba(pre.transform(E[FULL]))[:, 1], EPS, 1 - EPS)))))

def metrics(y, p):
    lp = logit(np.clip(p, EPS, 1 - EPS))
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return np.array([roc_auc_score(y, p), slope, citl])

rng = np.random.RandomState(SEED)
IDX = [rng.randint(0, len(Y), len(Y)) for _ in range(NBOOT)]
rows = []
for name in ("LR", "CatBoost"):
    f = pipeline(name, ALL, Y); app = metrics(Y, f(ALL))
    opt = []
    for b, ii in enumerate(IDX):
        Db = ALL.iloc[ii].reset_index(drop=True); yb = Y[ii]
        fb = pipeline(name, Db, yb)
        opt.append(metrics(yb, fb(Db)) - metrics(Y, fb(ALL)))
        if (b + 1) % 50 == 0: print(f"  {name}: {b + 1}/{NBOOT} replicates ({time.time() - t0:.0f}s)")
    opt = np.array(opt); corr = app - opt.mean(0)
    lo, hi = np.percentile(app - opt, 2.5, axis=0), np.percentile(app - opt, 97.5, axis=0)
    for j, met in enumerate(["ROC-AUC", "Calibration slope", "CITL"]):
        rows.append({"Model": name, "Metric": met, "Apparent": app[j], "Optimism": opt[:, j].mean(),
                     "Optimism_SD": opt[:, j].std(), "Corrected": corr[j], "Approx_95CI": f"{lo[j]:.3f} to {hi[j]:.3f}"})
res = pd.DataFrame(rows); res.to_csv(os.path.join(RES, "b22_bootstrap_optimism.csv"), index=False)
pd.set_option("display.width", 200)
print("\nHarrell bootstrap optimism correction (all 5,288 participants, 342 diabetic, 200 replicates):")
print(res.round(3).to_string(index=False))
print(f"\nB22 finished in {(time.time() - t0) / 60:.1f} min. Copy everything above and send it (aggregate numbers only).")
