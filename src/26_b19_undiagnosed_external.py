# ==========================================================
# STEP B19: UNDIAGNOSED-ONLY EXTERNAL VALIDATION (Q1-002, analysis E2)
#           + BDHS OUTCOME SENSITIVITY (Q1-027)
#   NHANES (5 and 11 predictors), BDHS 2017-18 and 2022 (5 and 8 predictors)
#   Six non-recurrent models, trained on DiaBD exactly as in B14/B17
#   (same locked split, preprocessing, class weights, thresholds, Platt).
#   Outcomes:
#     Primary      : as in the paper (reproduction check)
#     Undiagnosed  : exclude previously diagnosed or treated diabetes
#                    NHANES: DIQ010=1 or insulin or pills -> excluded;
#                            case = HbA1c >= 6.5% or FPG >= 126 mg/dL
#                    BDHS  : told diabetes or diabetes medication -> excluded;
#                            case = plasma glucose >= 7.0 mmol/L
#     BDHS only    : No-medication (exclude medication users, glucose >= 7.0)
#                    Glucose>=11.1 (glucose >= 11.1 or medication; for possibly
#                    non-fasting samples)
#   Metrics: ROC-AUC (bootstrap CI; BDHS cluster bootstrap within strata),
#   CITL and slope after DiaBD Platt recalibration, sensitivity, specificity
#   and NPV at the DiaBD threshold, and NPV/sens/spec at a threshold
#   re-selected (Youden) on a 30% updating split, evaluated on the other 70%.
#   ONLY aggregate results are printed. Keep BDHS data and notebook PRIVATE.
# ==========================================================
import os, glob, re, zipfile, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier

t0 = time.time()
SEED, TARGET, EPS, B = 42, "diabetic", 1e-6, 1000
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found - run cells B1-B3 first / add the input.")
    return hits[0]

# ---------- 1. DiaBD locked split and models ----------
tr, va, te = (pd.read_csv(find(f)) for f in ("diabd_train.csv", "diabd_validation.csv", "diabd_test.csv"))
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr, va, te):
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
y_tr, y_va, y_te = (d[TARGET].values.astype(int) for d in (tr, va, te))
assert (len(te), y_te.sum(), len(tr), y_tr.sum()) == (1058, 68, 3595, 233), "Not the locked split"
CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
EXP2 = ["age", "gender", "height", "weight", "bmi"]
EXP3 = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "height", "weight", "bmi",
        "hypertensive", "cardiovascular_disease", "stroke"]
BD8 = ["age", "gender", "systolic_bp", "diastolic_bp", "height", "weight", "bmi", "hypertensive"]
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())

def make_pre(feats):
    c = [f for f in feats if f in CONT]; b = [f for f in feats if f in BIN]
    t = [("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c)]
    if b: t.append(("b", SimpleImputer(strategy="most_frequent"), b))
    return ColumnTransformer(t, remainder="drop")

def fit(name, feats):
    pre = make_pre(feats).fit(tr[feats])
    A_tr, A_va = pre.transform(tr[feats]), pre.transform(va[feats])
    if name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(A_tr, y_tr)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                   random_state=SEED).fit(A_tr, y_tr)
    elif name == "AdaBoost":
        m = AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=SEED).fit(
            A_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1, reg_lambda=1.0, scale_pos_weight=spw, eval_metric="logloss",
                          early_stopping_rounds=100, random_state=SEED, n_jobs=-1).fit(
            A_tr, y_tr, eval_set=[(A_va, y_va)], verbose=False)
    elif name == "CatBoost":
        m = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100, use_best_model=True,
                               random_seed=SEED, verbose=0, allow_writing_files=False).fit(A_tr, y_tr, eval_set=(A_va, y_va))
    else:
        m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=SEED,
                           n_jobs=-1, verbose=-1).fit(A_tr, y_tr, eval_set=[(A_va, y_va)],
                                                      callbacks=[lgb_es(100, verbose=False)])
    pv = m.predict_proba(A_va)[:, 1]
    fpr, tpr, thr = roc_curve(y_va, pv)
    g = sm.GLM(y_va, sm.add_constant(logit(np.clip(pv, EPS, 1 - EPS))), family=sm.families.Binomial()).fit()
    return {"pre": pre, "m": m, "feats": feats, "thr": float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1)),
            "platt": (g.params[0], g.params[1])}

MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]
R = {exp: {m: fit(m, feats) for m in MODELS} for exp, feats in
     (("5 predictors", EXP2), ("11 predictors", EXP3), ("8 predictors", BD8))}
print(f"Models fitted ({time.time() - t0:.0f}s)")

# ---------- 2. NHANES (identical to B14) ----------
def xpt(code, cols):
    d = pd.read_sas(find(f"{code}.xpt"), format="xport"); d.columns = d.columns.str.upper()
    missing = [c for c in cols if c not in d.columns]; assert not missing, f"{code}: columns not found {missing}"
    return d[cols]
ext = xpt("DEMO_L", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"])
for code, cols in {"BMX_L": ["SEQN", "BMXHT", "BMXWT", "BMXBMI"], "GHB_L": ["SEQN", "LBXGH"],
                   "GLU_L": ["SEQN", "LBXGLU"], "DIQ_L": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
                   "BPXO_L": ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3",
                              "BPXOPLS1", "BPXOPLS2", "BPXOPLS3"],
                   "BPQ_L": ["SEQN", "BPQ020"],
                   "MCQ_L": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]}.items():
    ext = ext.merge(xpt(code, cols), on="SEQN", how="left")
ext = ext[ext["RIDAGEYR"].between(21, 80) & (ext["RIDEXPRG"] != 1)].copy()
def yn(s):
    return pd.Series(np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan)), index=s.index)
cvd = pd.concat([yn(ext[c]) for c in ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]], axis=1)
nh = pd.DataFrame({
    "age": ext["RIDAGEYR"].values, "gender": np.where(ext["RIAGENDR"] == 1, 1, np.where(ext["RIAGENDR"] == 2, 0, np.nan)),
    "height": ext["BMXHT"].values / 100.0, "weight": ext["BMXWT"].values, "bmi": ext["BMXBMI"].values,
    "systolic_bp": ext[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1).values,
    "diastolic_bp": ext[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1).values,
    "pulse_rate": ext[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1).values,
    "hypertensive": yn(ext["BPQ020"]).values,
    "cardiovascular_disease": np.where(cvd.eq(1).any(axis=1), 1.0, np.where(cvd.eq(0).all(axis=1), 0.0, np.nan)),
    "stroke": yn(ext["MCQ160F"]).values,
    "HbA1c": ext["LBXGH"].values, "FPG": ext["LBXGLU"].values,
    "DIQ010": ext["DIQ010"].values, "DIQ050": ext["DIQ050"].values, "DIQ070": ext["DIQ070"].values})
for f in ["height", "weight", "bmi", "pulse_rate"]:
    lo, hi = LIMITS[f]; nh.loc[~nh[f].between(lo, hi), f] = np.nan
bmi_calc = nh["weight"] / nh["height"] ** 2
fill = nh["bmi"].isna() & bmi_calc.between(*LIMITS["bmi"]); nh.loc[fill, "bmi"] = bmi_calc[fill]
answered = nh["DIQ010"].isin([1, 2, 3]) | (nh["DIQ050"] == 1) | (nh["DIQ070"] == 1)
nh = nh[nh["HbA1c"].notna() & answered].reset_index(drop=True)
known = (nh["DIQ010"] == 1) | (nh["DIQ050"] == 1) | (nh["DIQ070"] == 1)
lab = (nh["HbA1c"] >= 6.5) | (nh["FPG"] >= 126)
nh_primary = nh.assign(**{TARGET: (known | lab).astype(int)})
nh_undiag = nh[~known].assign(**{TARGET: lab[~known].astype(int)}).reset_index(drop=True)
print(f"NHANES primary: n={len(nh_primary):,}, diabetic={nh_primary[TARGET].sum():,} (paper: 5,682 / 1,104)")
print(f"NHANES previously diagnosed or treated (excluded): {int(known.sum()):,}")
print(f"NHANES undiagnosed cohort: n={len(nh_undiag):,}, undiagnosed diabetes={nh_undiag[TARGET].sum():,} "
      f"(HbA1c>=6.5 only: {int((nh_undiag['HbA1c'] >= 6.5).sum())}, FPG measured in {int(nh_undiag['FPG'].notna().sum()):,})")

# ---------- 3. BDHS (identical to B17) ----------
TMP = "/tmp/bdhs"; os.makedirs(TMP, exist_ok=True)
for z in glob.glob("/kaggle/input/**/*.zip", recursive=True) + glob.glob("/kaggle/input/**/*.ZIP", recursive=True):
    if re.search(r"PR\d\w*DT", os.path.basename(z), re.I):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(os.path.join(TMP, os.path.basename(z)[:8].upper()))
def dta(prefix):
    hits = [f for f in glob.glob("/kaggle/input/**/*", recursive=True) + glob.glob(f"{TMP}/**/*", recursive=True)
            if re.match(prefix, os.path.basename(f), re.I) and f.lower().endswith(".dta")]
    if not hits:
        raise FileNotFoundError(f"{prefix}*.DTA not found - add the private BDHS dataset to the inputs.")
    return hits[0]
def clean(x, hi):
    x = pd.to_numeric(x, errors="coerce"); return x.where(x < hi)
def yesno(x):
    x = pd.to_numeric(x, errors="coerce"); return x.where(x.isin([0, 1]))
def bdhs2017():
    d = pd.read_stata(dta("BDPR7"), convert_categoricals=False)
    d = d[d["sb302"].notna()].copy()
    out = pd.DataFrame({
        "age": d["hv105"].astype(float), "gender": (d["hv104"] == 1).astype(float),
        "height": clean(d["sb304d"], 9990) / 1000, "weight": clean(d["sb304c"], 9990) / 10,
        "bmi": clean(d["sbbm"], 9990) / 100,
        "systolic_bp": clean(d["sb333aa"], 990), "diastolic_bp": clean(d["sb333ab"], 990),
        "glucose_mmol": clean(d["sb335b"], 990) / 10,
        "told_ht": yesno(d["sb317b"]), "bp_checked": yesno(d["sb316"]),
        "dm_med": yesno(d["sb327a"]), "told_dm": yesno(d["sb326b"]),
        "pregnant": ((yesno(d["sb304b"]) == 1) | (yesno(d["sb3prg"]) == 1)).astype(int),
        "fasted": 1, "w": d["hv005"] / 1e6, "strata": d["hv022"], "cluster": d["hv001"]})
    out["hypertensive"] = np.where(out["told_ht"] == 1, 1, np.where((out["told_ht"] == 0) | (out["bp_checked"] == 0), 0, np.nan))
    return out
def bdhs2022():
    d = pd.read_stata(dta("BDPR8"), convert_categoricals=False)
    fem = d["hv104"] == 2
    pick = lambda w, m: pd.Series(np.where(fem, d[w], d[m]), index=d.index)
    def last_fast(a, b, c):
        s = pd.to_numeric(d[c], errors="coerce").fillna(pd.to_numeric(d[b], errors="coerce")).fillna(pd.to_numeric(d[a], errors="coerce"))
        return (s == 1).astype(int).where(s.notna())
    gl = pick("sb267g", "sb367g")
    out = pd.DataFrame({
        "age": d["hv105"].astype(float), "gender": (d["hv104"] == 1).astype(float),
        "height": clean(pick("ha3", "hb3"), 9990) / 1000, "weight": clean(pick("ha2", "hb2"), 9990) / 10,
        "systolic_bp": clean(pick("wbp24", "mbp24"), 990), "diastolic_bp": clean(pick("wbp25", "mbp25"), 990),
        "glucose_mmol": clean(gl, 99),
        "told_ht": yesno(pick("wbp16", "mbp16")), "dm_med": yesno(pick("sb240", "sb340")), "told_dm": yesno(pick("sb236", "sb336")),
        "pregnant": ((yesno(d["ha54"]) == 1) & fem).astype(int),
        "fasted": pd.Series(np.where(fem, last_fast("sb263a", "sb263b", "sb263c"), last_fast("sb363a", "sb363b", "sb363c")), index=d.index),
        "w": d["hv005"] / 1e6, "strata": d["hv022"], "cluster": d["hv001"]})
    out = out[gl.notna()].copy()
    out["bmi"] = out["weight"] / out["height"] ** 2
    out["hypertensive"] = out["told_ht"]
    return out
def base(df):
    for f, (lo, hi) in {"height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}.items():
        df.loc[~df[f].between(lo, hi), f] = np.nan
    df = df[df["age"].between(21, 80) & (df["pregnant"] == 0) & df["glucose_mmol"].notna() & (df["fasted"] == 1)]
    return df.reset_index(drop=True)
BD = {"BDHS 2017-18": base(bdhs2017()), "BDHS 2022": base(bdhs2022())}

COH = {("NHANES", "Primary"): nh_primary, ("NHANES", "Undiagnosed"): nh_undiag}
for name, df in BD.items():
    med = df["dm_med"] == 1; told = df["told_dm"] == 1; g = df["glucose_mmol"]
    COH[(name, "Primary")] = df.assign(**{TARGET: ((g >= 7.0) | med).astype(int)})
    keep = ~(med | told)
    COH[(name, "Undiagnosed")] = df[keep].assign(**{TARGET: (g[keep] >= 7.0).astype(int)}).reset_index(drop=True)
    COH[(name, "No medication")] = df[~med].assign(**{TARGET: (g[~med] >= 7.0).astype(int)}).reset_index(drop=True)
    COH[(name, "Glucose >= 11.1")] = df.assign(**{TARGET: ((g >= 11.1) | med).astype(int)})
    print(f"{name}: primary n={len(df):,} diabetic={int(((g >= 7.0) | med).sum()):,} | on medication {int(med.sum())}, "
          f"told diabetes {int(told.sum())}, told or medication {int((med | told).sum())} | "
          f"undiagnosed cohort n={int(keep.sum()):,}, undiagnosed diabetes={int((g[keep] >= 7.0).sum()):,}")

# ---------- 4. Evaluation ----------
rng = np.random.RandomState(SEED)
def boot_idx(df, survey):
    if not survey:
        return [rng.randint(0, len(df), len(df)) for _ in range(B)]
    groups = {}
    for (s, c), g in df.groupby(["strata", "cluster"]):
        groups.setdefault(s, {})[c] = g.index.values
    out = []
    for _ in range(B):
        ii = []
        for s, cl in groups.items():
            keys = list(cl.keys()); pk = rng.choice(len(keys), len(keys), replace=True)
            ii.extend(np.concatenate([cl[keys[k]] for k in pk]))
        out.append(np.asarray(ii))
    return out
def cal(y, p):
    lp = logit(np.clip(p, EPS, 1 - EPS))
    try:
        citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
        slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    except Exception:
        citl = slope = np.nan
    return citl, slope
def cls(y, pred):
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
    return tp / (tp + fn), tn / (tn + fp), (tn / (tn + fn) if tn + fn else np.nan)

PLAN = {"NHANES": ["5 predictors", "11 predictors"], "BDHS 2017-18": ["5 predictors", "8 predictors"],
        "BDHS 2022": ["5 predictors", "8 predictors"]}
rows = []
for (cname, outcome), df in COH.items():
    y = df[TARGET].values.astype(int)
    idx = boot_idx(df, cname.startswith("BDHS"))
    upd, ev = train_test_split(np.arange(len(y)), test_size=0.70, random_state=SEED, stratify=y)
    for exp in PLAN[cname]:
        for m in MODELS:
            r = R[exp][m]
            p = r["m"].predict_proba(r["pre"].transform(df[r["feats"]]))[:, 1]
            a, b = r["platt"]; p_cal = 1 / (1 + np.exp(-(a + b * logit(np.clip(p, EPS, 1 - EPS)))))
            aucs = [roc_auc_score(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)]
            citl, slope = cal(y, p_cal)
            se, sp, npv = cls(y, (p >= r["thr"]).astype(int))
            fpr, tpr, thr = roc_curve(y[upd], p[upd]); t_upd = thr[np.argmax(tpr - fpr)]
            se_u, sp_u, npv_u = cls(y[ev], (p[ev] >= t_upd).astype(int))
            rows.append({"Cohort": cname, "Outcome": outcome, "Predictors": exp, "Model": m,
                         "n": len(y), "Events": int(y.sum()), "Prevalence_pct": 100 * y.mean(),
                         "ROC_AUC": roc_auc_score(y, p),
                         "CI": f"{np.percentile(aucs, 2.5):.3f}-{np.percentile(aucs, 97.5):.3f}",
                         "CITL": citl, "Slope": slope, "Sens_DiaBD_thr": se, "Spec_DiaBD_thr": sp, "NPV_DiaBD_thr": npv,
                         "Sens_updated_thr": se_u, "Spec_updated_thr": sp_u, "NPV_updated_thr": npv_u})
    print(f"  {cname} | {outcome} done ({time.time() - t0:.0f}s)")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(RES, "b19_undiagnosed_and_bdhs_outcomes.csv"), index=False)

pd.set_option("display.width", 260, "display.max_columns", None, "display.max_rows", 400)
print("\nReproduction check (Primary): NHANES 5-pred LR .728 RF .625 AdaBoost .694 XGBoost .581 CatBoost .625 LightGBM .630 |"
      " 11-pred LR .760 | BDHS 2017-18 5-pred LR .672, 8-pred LR .664 | BDHS 2022 5-pred LR .666, 8-pred LR .639")
print(res.round(3).to_string(index=False))
print("\nSummary: ROC-AUC range across the six models")
print(res.groupby(["Cohort", "Outcome", "Predictors"]).agg(n=("n", "first"), events=("Events", "first"),
      AUC_min=("ROC_AUC", "min"), AUC_max=("ROC_AUC", "max"), CITL_min=("CITL", "min"), CITL_max=("CITL", "max"),
      Slope_min=("Slope", "min"), Slope_max=("Slope", "max"), NPV_min=("NPV_DiaBD_thr", "min"),
      NPV_max=("NPV_DiaBD_thr", "max")).round(3).to_string())
print(f"\nB19 finished in {(time.time() - t0) / 60:.1f} min. Copy everything above and send it (aggregate numbers only).")
