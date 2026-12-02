# ==========================================================
# STEP B25: DIRECT TEST OF CONCEPT SHIFT, DiaBD vs NHANES (Q1-037)
# RUN ORDER IN A FRESH SESSION: B1 -> B2 -> B3 -> B25
# (B4 is not needed. Uses X_tr, y_tr, X_val, y_val from B3.)
# 1. Pool the DiaBD development set (n = 4,230) and the NHANES
#    updating set (30%, stratified, seed 42, as in the model
#    updating analysis). Fit an LR with the 5 predictors, a dataset
#    indicator and all dataset x predictor interactions.
#    Likelihood-ratio test of the 5 interactions (df = 5), and
#    Wald tests of each interaction.
# 2. Report the odds ratios of the 5 predictors in DiaBD and in
#    NHANES side by side (separate LR in each dataset).
# 3. Membership model: how well the 5 predictors distinguish
#    DiaBD from NHANES participants (covariate shift), 5-fold
#    cross-validated ROC-AUC.
# 4. Sensitivity: the same test restricted to NHANES participants
#    within the DiaBD predictor range (as in Table S24).
# Unweighted maximum-likelihood LR (no class weights). Predictors
# in clinical units: age per 10 years, male, height per 10 cm,
# weight per 10 kg, BMI per 5 kg/m2. Missing values imputed with
# the DiaBD training median or mode. Aggregate numbers only.
# Runtime about 1-2 min.
# ==========================================================
import os
import glob
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

assert "X_tr" in globals() and hasattr(y_tr, "values"), \
    "Run B1, B2 and B3 in this session before B25."
t0 = time.time()
SEED = 42
RES = "/kaggle/working/CARE_Diabetes_v2/results"
os.makedirs(RES, exist_ok=True)
F5 = ["age", "gender", "height", "weight", "bmi"]

def find(name):
    hits = glob.glob(f"/kaggle/working/**/{name}", recursive=True)
    hits += glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    hits = sorted(hits)
    if not hits:
        raise FileNotFoundError(f"{name} not found - add the input.")
    return hits[0]


# ---------- NHANES primary cohort (identical to B14/B19) ----------
LIMITS = {"pulse_rate": (30, 200), "height": (1.2, 2.2),
          "weight": (25, 250), "bmi": (10, 80)}


def xpt(code, cols):
    d = pd.read_sas(find(f"{code}.xpt"), format="xport")
    d.columns = d.columns.str.upper()
    return d[[c for c in cols if c in d.columns]]


NH_FILES = {
    "BMX_L": ["SEQN", "BMXHT", "BMXWT", "BMXBMI"],
    "GHB_L": ["SEQN", "LBXGH"],
    "GLU_L": ["SEQN", "LBXGLU"],
    "DIQ_L": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
    "BPXO_L": ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3",
               "BPXODI1", "BPXODI2", "BPXODI3",
               "BPXOPLS1", "BPXOPLS2", "BPXOPLS3"],
    "BPQ_L": ["SEQN", "BPQ020"],
    "MCQ_L": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D",
              "MCQ160E", "MCQ160F", "MCQ300C"]}
ext = xpt("DEMO_L", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"])
for code, cols in NH_FILES.items():
    ext = ext.merge(xpt(code, cols), on="SEQN", how="left")
ext = ext[ext["RIDAGEYR"].between(21, 80) & (ext["RIDEXPRG"] != 1)]
ext = ext.copy()


def yn(s):
    v = np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))
    return pd.Series(v, index=s.index)


CVD_COLS = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]
cvd = pd.concat([yn(ext[c]) for c in CVD_COLS], axis=1)
sex = ext["RIAGENDR"]
nh = pd.DataFrame({
    "SEQN": ext["SEQN"].values,
    "age": ext["RIDAGEYR"].values,
    "gender": np.where(sex == 1, 1, np.where(sex == 2, 0, np.nan)),
    "height": ext["BMXHT"].values / 100.0,
    "weight": ext["BMXWT"].values,
    "bmi": ext["BMXBMI"].values,
    "systolic_bp": ext[["BPXOSY1", "BPXOSY2", "BPXOSY3"]]
    .mean(axis=1).values,
    "diastolic_bp": ext[["BPXODI1", "BPXODI2", "BPXODI3"]]
    .mean(axis=1).values,
    "pulse_rate": ext[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]]
    .mean(axis=1).values,
    "hypertensive": yn(ext["BPQ020"]).values,
    "cardiovascular_disease": np.where(
        cvd.eq(1).any(axis=1), 1.0,
        np.where(cvd.eq(0).all(axis=1), 0.0, np.nan)),
    "stroke": yn(ext["MCQ160F"]).values,
    "HbA1c": ext["LBXGH"].values,
    "FPG": ext["LBXGLU"].values,
    "DIQ010": ext["DIQ010"].values,
    "DIQ050": ext["DIQ050"].values,
    "DIQ070": ext["DIQ070"].values,
    "family_diabetes": (yn(ext["MCQ300C"]).values
                        if "MCQ300C" in ext.columns
                        else np.full(len(ext), np.nan))})
for f in ["height", "weight", "bmi", "pulse_rate"]:
    lo, hi = LIMITS[f]
    nh.loc[~nh[f].between(lo, hi), f] = np.nan
bc = nh["weight"] / nh["height"] ** 2
fill = nh["bmi"].isna() & bc.between(10, 80)
nh.loc[fill, "bmi"] = bc[fill]
answered = (nh["DIQ010"].isin([1, 2, 3]) | (nh["DIQ050"] == 1)
            | (nh["DIQ070"] == 1))
nh = nh[nh["HbA1c"].notna() & answered].reset_index(drop=True)
told = ((nh["DIQ010"] == 1) | (nh["DIQ050"] == 1)
        | (nh["DIQ070"] == 1))
nh["y"] = (told | (nh["HbA1c"] >= 6.5) | (nh["FPG"] >= 126)).astype(int)
print(f"NHANES primary: n={len(nh):,}, diabetic={nh['y'].sum():,}"
      " (paper 5,682 / 1,104)")

# ---------- NHANES updating set (as in the model updating split) ----------
nh5 = nh.copy()
nh5["y"] = nh5["y"].astype(int)
upd, evl = train_test_split(nh5, test_size=0.70, random_state=SEED,
                            stratify=nh5["y"])
print(f"NHANES updating set: n={len(upd):,}, diabetic={upd['y'].sum():,}"
      f" | evaluation set: n={len(evl):,}, diabetic={evl['y'].sum():,}"
      " (paper evaluation set 3,978 / 773)")
saved = glob.glob("/kaggle/working/**/b11_nhanes_updating_split.csv",
                  recursive=True)
if saved:
    sp = pd.read_csv(saved[0])
    ids = set(sp.loc[sp["role"] == "updating_30pct", "SEQN"])
    same = ids == set(upd["SEQN"])
    print("Check against saved B11 split:", "identical" if same
          else "DIFFERENT - using the saved B11 split")
    if not same:
        upd = nh5[nh5["SEQN"].isin(ids)]

# ---------- design matrices in clinical units ----------
dev = pd.concat([X_tr, X_val])
y_dev = np.concatenate([y_tr.values, y_val.values]).astype(int)
MED = {f: X_tr[f].median() for f in ["age", "height", "weight", "bmi"]}
MED["gender"] = X_tr["gender"].mode()[0]
NAMES = ["Age (per 10 years)", "Male sex", "Height (per 10 cm)",
         "Weight (per 10 kg)", "BMI (per 5 kg/m2)"]


def design(D):
    D = D[F5].copy()
    for f in F5:
        D[f] = D[f].fillna(MED[f])
    return pd.DataFrame({"age10": D["age"] / 10,
                         "male": (D["gender"] == 1).astype(float),
                         "height10": D["height"] * 100 / 10,
                         "weight10": D["weight"] / 10,
                         "bmi5": D["bmi"] / 5}).reset_index(drop=True)


def fit(X, y):
    return sm.GLM(y, sm.add_constant(X, has_constant="add"),
                  family=sm.families.Binomial()).fit()


def or_ci(res, k):
    b = res.params[k]
    se = res.bse[k]
    return (f"{np.exp(b):.2f} ({np.exp(b - 1.96 * se):.2f}-"
            f"{np.exp(b + 1.96 * se):.2f})")


def shift_test(Xa, ya, Xb, yb, label):
    X = pd.concat([Xa, Xb], ignore_index=True)
    y = np.concatenate([ya, yb])
    d = np.r_[np.zeros(len(ya)), np.ones(len(yb))]
    Xm = X.copy()
    Xm["nhanes"] = d
    Xi = Xm.copy()
    for c in X.columns:
        Xi[c + ":nhanes"] = X[c].values * d
    m0 = fit(X, y)
    m1 = fit(Xm, y)
    m2 = fit(Xi, y)
    lr_int = 2 * (m2.llf - m1.llf)
    df_int = len(X.columns)
    lr_all = 2 * (m2.llf - m0.llf)
    print(f"\n[{label}] pooled n={len(y):,} (DiaBD {len(ya):,} with"
          f" {ya.sum()} events, NHANES {len(yb):,} with {yb.sum()} events)")
    print(f"  LR test, 5 dataset x predictor interactions: chi2 ="
          f" {lr_int:.1f}, df = {df_int}, p = {chi2.sf(lr_int, df_int):.2e}")
    print(f"  LR test, dataset + interactions (df = {df_int + 1}):"
          f" chi2 = {lr_all:.1f}, p = {chi2.sf(lr_all, df_int + 1):.2e}")
    ra = fit(Xa, ya)
    rb = fit(Xb, yb)
    rows = []
    for c, nm in zip(X.columns, NAMES):
        k = c + ":nhanes"
        rows.append({"Analysis": label, "Predictor": nm,
                     "OR_DiaBD": or_ci(ra, c), "OR_NHANES": or_ci(rb, c),
                     "Ratio_of_ORs": or_ci(m2, k),
                     "p_interaction": m2.pvalues[k]})
    rows.append({"Analysis": label, "Predictor": "Intercept",
                 "OR_DiaBD": f"{ra.params['const']:.2f}",
                 "OR_NHANES": f"{rb.params['const']:.2f}",
                 "Ratio_of_ORs": "", "p_interaction": np.nan})
    summ = {"Analysis": label, "n_DiaBD": len(ya),
            "events_DiaBD": int(ya.sum()), "n_NHANES": len(yb),
            "events_NHANES": int(yb.sum()), "LR_chi2_interactions": lr_int,
            "df": df_int, "p_interactions": chi2.sf(lr_int, df_int),
            "LR_chi2_dataset_and_interactions": lr_all,
            "p_dataset_and_interactions": chi2.sf(lr_all, df_int + 1)}
    return pd.DataFrame(rows), summ


Xd = design(dev)
Xu = design(upd)
coef_main, s_main = shift_test(Xd, y_dev, Xu, upd["y"].values,
                               "Main: DiaBD development vs NHANES updating")

# ---------- sensitivity: NHANES within the DiaBD predictor range ----------
# DiaBD range = 1st-99th percentiles of the training subset (Table S24)
q = X_tr[["age", "height", "weight", "bmi"]].quantile([0.01, 0.99])
inr = np.ones(len(nh5), dtype=bool)
for f in ["age", "height", "weight", "bmi"]:
    inr &= nh5[f].between(q.loc[0.01, f], q.loc[0.99, f]).values
nh_in = nh5[inr]
print(f"\nNHANES within the DiaBD predictor range: n={len(nh_in):,},"
      f" diabetic={nh_in['y'].sum():,} (paper Table S24: 2,103 / 265)")
up_in = nh_in[nh_in["SEQN"].isin(upd["SEQN"])]
coef_rr, s_rr = shift_test(Xd, y_dev, design(up_in), up_in["y"].values,
                           "Sensitivity: NHANES updating, within range")
coef_full, s_full = shift_test(Xd, y_dev, design(nh5), nh5["y"].values,
                               "Sensitivity: all NHANES participants")

# ---------- membership model (covariate shift) ----------
Xm = pd.concat([Xd, design(nh5)], ignore_index=True)
ym = np.r_[np.zeros(len(Xd)), np.ones(len(nh5))].astype(int)
oof = np.zeros(len(ym))
for a, b in StratifiedKFold(5, shuffle=True,
                            random_state=SEED).split(Xm, ym):
    sc = StandardScaler().fit(Xm.iloc[a])
    m = LogisticRegression(max_iter=5000).fit(sc.transform(Xm.iloc[a]),
                                              ym[a])
    oof[b] = m.predict_proba(sc.transform(Xm.iloc[b]))[:, 1]
auc_mem = roc_auc_score(ym, oof)
print(f"\n[Membership model] 5-fold CV ROC-AUC for DiaBD vs NHANES"
      f" from the 5 predictors: {auc_mem:.3f}")
desc = pd.DataFrame({"DiaBD dev": dev[F5].describe().loc[["50%"]].iloc[0],
                     "NHANES": nh5[F5].describe().loc[["50%"]].iloc[0]})
print("Medians:\n" + desc.round(2).to_string())

coef = pd.concat([coef_main, coef_rr, coef_full], ignore_index=True)
summ = pd.DataFrame([s_main, s_rr, s_full])
summ["Membership_AUC"] = auc_mem
coef.to_csv(os.path.join(RES, "b25_concept_shift_coef.csv"), index=False)
summ.to_csv(os.path.join(RES, "b25_concept_shift_tests.csv"), index=False)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
print("\n[A] Likelihood-ratio tests")
print(summ.round(4).to_string(index=False))
print("\n[B] Odds ratios (95% CI) by dataset and ratio of ORs"
      " (NHANES / DiaBD) from the interaction model")
print(coef.round(4).to_string(index=False))
print(f"\nB25 finished in {(time.time() - t0) / 60:.1f} min."
      " Copy everything above and send it (aggregate numbers only).")
