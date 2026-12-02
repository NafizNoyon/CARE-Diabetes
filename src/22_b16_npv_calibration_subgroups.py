# CARE-Diabetes | B16 NPV, calibration CIs, isotonic recalibration, BMI and hypertension subgroups
# Notebook cell 41 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B16: ADDITIONAL ANALYSES REQUESTED IN REVIEW
#   (A) Two-stage screening: NPV and PPV with 95% CIs (same strategies and bootstrap as B13)
#   (B) Calibration after recalibration: CITL and slope with 95% CIs; Platt vs isotonic
#   (C) Subgroups by BMI category (Asian cut-offs) and hypertension status
#   * Same locked split, preprocessing, class weights, hyper-parameters and thresholds as the paper
#   * Six non-recurrent full (14-predictor) models; locked test set used for evaluation only
# ==========================================================
import os, glob, time, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier

b16_t0 = time.time()
SEED, TARGET, EPS, B = 42, "diabetic", 1e-6, 1000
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
LABFREE = [f for f in FULL if f != "glucose"]
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr, va, te):
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
y_tr, y_va, y_te = (d[TARGET].values.astype(int) for d in (tr, va, te))
assert (len(te), y_te.sum(), len(va), y_va.sum(), len(tr), y_tr.sum()) == (1058, 68, 635, 41, 3595, 233), \
    "Split does not match the locked split used in the paper"
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())

def make_pre(feats):
    return ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]),
                               [f for f in feats if f in CONT]),
                              ("b", SimpleImputer(strategy="most_frequent"), [f for f in feats if f in BIN])],
                             remainder="drop")

def fit(name, feats):
    pre = make_pre(feats).fit(tr[feats])                                     # TRAIN only
    Xtr, Xva, Xte = (pre.transform(d[feats]) for d in (tr, va, te))
    if name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(Xtr, y_tr)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                   random_state=SEED).fit(Xtr, y_tr)
    elif name == "AdaBoost":
        m = AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=SEED).fit(
            Xtr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1, reg_lambda=1.0, scale_pos_weight=spw, eval_metric="logloss",
                          early_stopping_rounds=100, random_state=SEED, n_jobs=-1).fit(
            Xtr, y_tr, eval_set=[(Xva, y_va)], verbose=False)
    elif name == "CatBoost":
        m = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100, use_best_model=True,
                               random_seed=SEED, verbose=0, allow_writing_files=False).fit(Xtr, y_tr, eval_set=(Xva, y_va))
    else:
        m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=SEED,
                           n_jobs=-1, verbose=-1).fit(Xtr, y_tr, eval_set=[(Xva, y_va)],
                                                      callbacks=[lgb_es(100, verbose=False)])
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    fpr, tpr, thr = roc_curve(y_va, pv)
    return {"p_val": pv, "p_test": pt, "thr": float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))}

MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]
F = {m: fit(m, FULL) for m in MODELS}
S1 = {m: fit(m, LABFREE) for m in ("LR", "CatBoost")}
chk = {m: round(roc_auc_score(y_te, F[m]["p_test"]), 3) for m in MODELS}
print("Reproduction check - test ROC-AUC (paper: LR 0.826, RF 0.854, AdaBoost 0.850, XGBoost 0.842, "
      "CatBoost 0.860, LightGBM 0.839):\n ", chk)
print("Lab-free stage-1 ROC-AUC (paper: LR 0.780, CatBoost 0.775):",
      {m: round(roc_auc_score(y_te, S1[m]["p_test"]), 3) for m in S1})
rng = np.random.RandomState(SEED)
idx = [rng.randint(0, len(y_te), len(y_te)) for _ in range(B)]               # same resamples as B13
ci = lambda v: f"{np.nanpercentile(v, 2.5):.3f}-{np.nanpercentile(v, 97.5):.3f}"

# ---------- (A) Two-stage screening: NPV and PPV ----------
def mondrian(p_cal, y_cal, p_new, alpha):
    q = {}
    for c in (0, 1):
        s = (1 - p_cal[y_cal == 1]) if c == 1 else p_cal[y_cal == 0]
        lvl = np.ceil((len(s) + 1) * (1 - alpha)) / len(s)
        q[c] = 1.0 if lvl > 1 else float(np.quantile(s, lvl, method="higher"))
    return p_new <= q[0], (1 - p_new) <= q[1]

def rule_out_threshold(pv):
    cand = np.sort(np.unique(pv))
    return max(t for t in cand if ((pv >= t) & (y_va == 1)).sum() / (y_va == 1).sum() >= 0.95)

def strategy(name, m, ii):
    st1, st2 = S1[m], F[m]
    full_pred = (st2["p_test"][ii] >= st2["thr"]).astype(int)
    if name == "A: Test everyone":
        tested, pred = np.ones(len(ii), bool), full_pred
    elif name == "B: Lab-free only":
        tested, pred = np.zeros(len(ii), bool), (st1["p_test"][ii] >= st1["thr"]).astype(int)
    elif name.startswith("C"):
        inc0, inc1 = mondrian(st1["p_val"], y_va, st1["p_test"][ii], float(name.split("=")[1]))
        tested = ~(inc0 & ~inc1); pred = np.where(tested, full_pred, 0)
    else:
        tested = st1["p_test"][ii] >= rule_out_threshold(st1["p_val"]); pred = np.where(tested, full_pred, 0)
    return tested, pred

def metrics(y, tested, pred):
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    return {"Tests_saved_pct": 100 * (1 - tested.mean()), "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp),
            "PPV": tp / (tp + fp) if tp + fp else np.nan, "NPV": tn / (tn + fn) if tn + fn else np.nan,
            "Missed": int(fn), "TN": int(tn), "FP": int(fp), "TP": int(tp)}

rowsA = []
all_i = np.arange(len(y_te))
for m in ("LR", "CatBoost"):
    for name in ("A: Test everyone", "B: Lab-free only", "C: Two-stage conformal alpha=0.10",
                 "C: Two-stage conformal alpha=0.05", "D: Two-stage risk threshold"):
        r = {"Model": m, "Strategy": name, **metrics(y_te, *strategy(name, m, all_i))}
        boot = [metrics(y_te[ii], *strategy(name, m, ii)) for ii in idx]
        for k in ("PPV", "NPV"):
            r[f"{k}_CI"] = ci([b[k] for b in boot])
        rowsA.append(r)
tA = pd.DataFrame(rowsA)
tA.to_csv(os.path.join(TAB, "B16a_Two_stage_NPV_PPV.csv"), index=False)

# ---------- (B) Calibration: Platt vs isotonic, with CIs for CITL and slope ----------
def cal(y, p, n_bins=10):
    p = np.clip(p, EPS, 1 - EPS); lp = logit(p)
    try:
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
        citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    except Exception:
        slope = citl = np.nan
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1)); bins[0], bins[-1] = 0, 1
    b = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = sum(abs(p[b == k].mean() - y[b == k].mean()) * (b == k).mean() for k in range(n_bins) if (b == k).any())
    return {"Brier": brier_score_loss(y, p), "ECE": ece, "CITL": citl, "Slope": slope}

rowsB = []
for m in MODELS:
    pv, pt = F[m]["p_val"], F[m]["p_test"]
    g = sm.GLM(y_va, sm.add_constant(logit(np.clip(pv, EPS, 1 - EPS))), family=sm.families.Binomial()).fit()
    recal = {"Platt": 1 / (1 + np.exp(-(g.params[0] + g.params[1] * logit(np.clip(pt, EPS, 1 - EPS))))),
             "Isotonic": IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, y_va).predict(pt)}
    for meth, p in recal.items():
        r = {"Model": m, "Method": meth, **cal(y_te, p)}
        boot = [cal(y_te[ii], p[ii]) for ii in idx]
        for k in ("CITL", "Slope", "ECE"):
            r[f"{k}_CI"] = ci([b[k] for b in boot])
        r["Distinct_probabilities"] = int(len(np.unique(np.round(p, 6))))
        rowsB.append(r)
tB = pd.DataFrame(rowsB)
tB.to_csv(os.path.join(TAB, "B16b_Calibration_Platt_vs_isotonic.csv"), index=False)

# ---------- (C) Subgroups: BMI category (Asian cut-offs) and hypertension ----------
bmi = te["bmi"].values
groups = {"BMI <23": bmi < 23, "BMI 23-27.4": (bmi >= 23) & (bmi < 27.5), "BMI >=27.5": bmi >= 27.5,
          "Hypertension: no": te["hypertensive"].values == 0, "Hypertension: yes": te["hypertensive"].values == 1}
rowsC = []
for gname, msk in groups.items():
    msk = np.asarray(msk, bool); yy = y_te[msk]
    for m in MODELS:
        p, thr = F[m]["p_test"][msk], F[m]["thr"]; pred = (p >= thr).astype(int)
        r = {"Subgroup": gname, "n": int(msk.sum()), "Diabetic": int(yy.sum()), "Model": m,
             "ROC_AUC": roc_auc_score(yy, p) if 0 < yy.sum() < len(yy) else np.nan,
             "Sensitivity": pred[yy == 1].mean() if yy.sum() else np.nan,
             "Specificity": 1 - pred[yy == 0].mean() if (yy == 0).any() else np.nan}
        sub = np.where(msk)[0]; aucs = []
        for _ in range(B):
            ii = rng.choice(sub, len(sub), replace=True); yb = y_te[ii]
            if 0 < yb.sum() < len(yb):
                aucs.append(roc_auc_score(yb, F[m]["p_test"][ii]))
        r["ROC_AUC_CI"] = ci(aucs) if aucs else "-"
        rowsC.append(r)
tC = pd.DataFrame(rowsC)
tC.to_csv(os.path.join(TAB, "B16c_Subgroups_BMI_hypertension.csv"), index=False)
print(f"Test participants with missing BMI (not in any BMI group): {int(np.isnan(bmi).sum())}")

# ---------- Report ----------
pd.set_option("display.width", 250, "display.max_columns", None)
print("\n(A) Two-stage screening - check against Table 5 (LR C alpha=0.10: 52.6% saved, 22 missed; "
      "CatBoost C alpha=0.10: 62.2% saved, 18 missed):")
print(tA.round(3).to_string(index=False))
print("\n(B) Calibration on the locked test set after recalibration on the validation subset "
      "(check: Platt ECE in Table 3 = LR 0.024, RF 0.030, AdaBoost 0.026, XGBoost 0.022, CatBoost 0.018, LightGBM 0.021):")
print(tB.round(3).to_string(index=False))
print("\n(C) Subgroups (threshold selected on validation; 95% CI from 1,000 bootstrap resamples within subgroup):")
print(tC.round(3).to_string(index=False))
print(f"\nSaved: manuscript_tables/B16a_Two_stage_NPV_PPV.csv, B16b_Calibration_Platt_vs_isotonic.csv, "
      f"B16c_Subgroups_BMI_hypertension.csv  ({time.time() - b16_t0:.0f}s)")
