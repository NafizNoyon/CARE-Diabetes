# ==========================================================
# STEP B29: EXTERNAL COHORTS - FLOW, COHORT COMPARISON, FULL BDHS
#           AND NHANES TABLES, CALIBRATION PLOTS
#           (Q1-050, Q1-053, Q1-052, Q1-051, Q1-054)
# RUN ORDER IN A FRESH SESSION: B0 (quick start) -> B29
# Inputs: DiaBD, NHANES 2021-2023 xpt files, private BDHS dataset.
# [A] Q1-050/053: participant flow, nested, for NHANES and both
#     BDHS surveys, with events and complete-predictor counts.
# [B] Q1-052: Table S6 with DiaBD, NHANES primary, BDHS 2017-18 and
#     BDHS 2022 (11 predictors + prevalence) and SMD vs DiaBD.
# [C] Q1-051: per model and predictor set, in BDHS (5 and 8
#     predictors) and NHANES (5 and 11 predictors): calibration of
#     the Platt-recalibrated DiaBD probabilities (CITL and slope with
#     95% CI), sensitivity, specificity, NPV and PPV at the DiaBD
#     threshold, and ROC-AUC by sex and urban/rural residence (BDHS)
#     with cluster-bootstrap 95% CI.
# [D] Q1-054: smoothed calibration curves (LR and the best tree
#     model, five predictors) in NHANES and both BDHS surveys:
#     M0 (DiaBD model), M0 + DiaBD Platt, and M2 (logistic
#     recalibration on a 30% updating set), on the 70% evaluation set.
#     Saved as figures/FigS_external_calibration.png.
# Aggregate numbers only. Keep BDHS data and notebook PRIVATE.
# Runtime about 6-10 min.
# ==========================================================
import os
import glob
import re
import zipfile
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from scipy.special import logit, expit
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from statsmodels.nonparametric.smoothers_lowess import lowess

MSG = "Run the B0 quick-start cell in this session before B29."
assert "train_one" in globals(), MSG
assert hasattr(y_tr, "values"), MSG

t0 = time.time()
SEED = 42
EPS = 1e-6
B = 1000
OUTD = "/kaggle/working/CARE_Diabetes_v2"
RES = os.path.join(OUTD, "results")
FIG = os.path.join(OUTD, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 300)
SHORT = {"Logistic_Regression": "LR", "Random_Forest": "RF",
         "AdaBoost": "AdaBoost", "XGBoost": "XGBoost",
         "CatBoost": "CatBoost", "LightGBM": "LightGBM"}
SIX = list(SHORT)
F5 = ["age", "gender", "height", "weight", "bmi"]
F11 = ["age", "gender", "pulse_rate", "systolic_bp",
       "diastolic_bp", "height", "weight", "bmi",
       "hypertensive", "cardiovascular_disease", "stroke"]
F8 = ["age", "gender", "systolic_bp", "diastolic_bp",
      "height", "weight", "bmi", "hypertensive"]
SETS = {"5 predictors": F5, "11 predictors": F11, "8 predictors": F8}
yva = y_val.values.astype(int)
MOD = {}
for sname, feats in SETS.items():
    for m in SIX:
        r = train_one(m, feats, X_tr, y_tr, X_val, y_val, "B29_tmp",
                      save=False, verbose=False)
        pv = np.clip(r["predict"](r["pre"].transform(X_val[feats])),
                     EPS, 1 - EPS)
        g = sm.GLM(yva, sm.add_constant(logit(pv)),
                   family=sm.families.Binomial()).fit()
        r["platt"] = (float(g.params[0]), float(g.params[1]))
        r["feats"] = feats
        MOD[(sname, m)] = r
    print(f"  {sname}: six models trained ({time.time() - t0:.0f}s)")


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
    return d[cols]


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
              "MCQ160E", "MCQ160F"]}
ext = xpt("DEMO_L", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"])
for code, cols in NH_FILES.items():
    ext = ext.merge(xpt(code, cols), on="SEQN", how="left")
FLOW = []
FLOW.append(("NHANES", "Participants in DEMO_L", len(ext)))
ext = ext[ext["RIDAGEYR"].between(21, 80)]
FLOW.append(("NHANES", "Aged 21-80 years", len(ext)))
ext = ext[ext["RIDEXPRG"] != 1].copy()
FLOW.append(("NHANES", "Not pregnant (eligible)", len(ext)))


def yn(s):
    v = np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan))
    return pd.Series(v, index=s.index)


CVD_COLS = ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]
cvd = pd.concat([yn(ext[c]) for c in CVD_COLS], axis=1)
sex = ext["RIAGENDR"]
nh = pd.DataFrame({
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
    "DIQ070": ext["DIQ070"].values})
for f in ["height", "weight", "bmi", "pulse_rate"]:
    lo, hi = LIMITS[f]
    nh.loc[~nh[f].between(lo, hi), f] = np.nan
bc = nh["weight"] / nh["height"] ** 2
fill = nh["bmi"].isna() & bc.between(10, 80)
nh.loc[fill, "bmi"] = bc[fill]
answered = (nh["DIQ010"].isin([1, 2, 3]) | (nh["DIQ050"] == 1)
            | (nh["DIQ070"] == 1))
FLOW.append(("NHANES", "Diabetes questionnaire answered",
             int(answered.sum())))
FLOW.append(("NHANES", "...and HbA1c measured (primary cohort)",
             int((answered & nh["HbA1c"].notna()).sum())))
nh = nh[nh["HbA1c"].notna() & answered].reset_index(drop=True)
told = ((nh["DIQ010"] == 1) | (nh["DIQ050"] == 1)
        | (nh["DIQ070"] == 1))
nh["y"] = (told | (nh["HbA1c"] >= 6.5) | (nh["FPG"] >= 126)).astype(int)
print(f"NHANES primary: n={len(nh):,}, diabetic={nh['y'].sum():,}"
      " (paper 5,682 / 1,104)")

# ---------- BDHS (identical to B17/B19) ----------
TMP = "/tmp/bdhs"
os.makedirs(TMP, exist_ok=True)
ZIPS = glob.glob("/kaggle/input/**/*.zip", recursive=True)
ZIPS += glob.glob("/kaggle/input/**/*.ZIP", recursive=True)
for z in ZIPS:
    if re.search(r"PR\d\w*DT", os.path.basename(z), re.I):
        dest = os.path.join(TMP, os.path.basename(z)[:8].upper())
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)


def dta(prefix):
    files = glob.glob("/kaggle/input/**/*", recursive=True)
    files += glob.glob(f"{TMP}/**/*", recursive=True)
    hits = [f for f in files
            if re.match(prefix, os.path.basename(f), re.I)
            and f.lower().endswith(".dta")]
    if not hits:
        raise FileNotFoundError(
            f"{prefix}*.DTA not found - add the private BDHS dataset.")
    return hits[0]


def clean(x, hi):
    v = pd.to_numeric(x, errors="coerce")
    return v.where(v < hi)


def yesno(x):
    x = pd.to_numeric(x, errors="coerce")
    return x.where(x.isin([0, 1]))


def bdhs2017():
    d = pd.read_stata(dta("BDPR7"), convert_categoricals=False)
    FLOW.append(("BDHS 2017-18", "Household members (PR file)", len(d)))
    d = d[d["sb302"].notna()].copy()
    FLOW.append(("BDHS 2017-18", "Selected for biomarker measurement",
                 len(d)))
    preg = (yesno(d["sb304b"]) == 1) | (yesno(d["sb3prg"]) == 1)
    o = pd.DataFrame({
        "age": d["hv105"].astype(float),
        "gender": (d["hv104"] == 1).astype(float),
        "height": clean(d["sb304d"], 9990) / 1000,
        "weight": clean(d["sb304c"], 9990) / 10,
        "bmi": clean(d["sbbm"], 9990) / 100,
        "systolic_bp": clean(d["sb333aa"], 990),
        "diastolic_bp": clean(d["sb333ab"], 990),
        "glucose_mmol": clean(d["sb335b"], 990) / 10,
        "told_ht": yesno(d["sb317b"]),
        "bp_checked": yesno(d["sb316"]),
        "dm_med": yesno(d["sb327a"]),
        "told_dm": yesno(d["sb326b"]),
        "pregnant": preg.astype(int),
        "fasted": 1,
        "urban": (d["hv025"] == 1).astype(int),
        "strata": d["hv022"],
        "cluster": d["hv001"]})
    no_ht = (o["told_ht"] == 0) | (o["bp_checked"] == 0)
    o["hypertensive"] = np.where(o["told_ht"] == 1, 1,
                                 np.where(no_ht, 0, np.nan))
    return o


def bdhs2022():
    d = pd.read_stata(dta("BDPR8"), convert_categoricals=False)
    FLOW.append(("BDHS 2022", "Household members (PR file)", len(d)))
    fem = d["hv104"] == 2

    def pick(w, m):
        return pd.Series(np.where(fem, d[w], d[m]), index=d.index)

    def lf(a, b, c):
        s = pd.to_numeric(d[c], errors="coerce")
        s = s.fillna(pd.to_numeric(d[b], errors="coerce"))
        s = s.fillna(pd.to_numeric(d[a], errors="coerce"))
        return (s == 1).astype(int).where(s.notna())

    gl = pick("sb267g", "sb367g")
    fast = np.where(fem, lf("sb263a", "sb263b", "sb263c"),
                    lf("sb363a", "sb363b", "sb363c"))
    o = pd.DataFrame({
        "age": d["hv105"].astype(float),
        "gender": (d["hv104"] == 1).astype(float),
        "height": clean(pick("ha3", "hb3"), 9990) / 1000,
        "weight": clean(pick("ha2", "hb2"), 9990) / 10,
        "systolic_bp": clean(pick("wbp24", "mbp24"), 990),
        "diastolic_bp": clean(pick("wbp25", "mbp25"), 990),
        "glucose_mmol": clean(gl, 99),
        "told_ht": yesno(pick("wbp16", "mbp16")),
        "dm_med": yesno(pick("sb240", "sb340")),
        "told_dm": yesno(pick("sb236", "sb336")),
        "pregnant": ((yesno(d["ha54"]) == 1) & fem).astype(int),
        "fasted": pd.Series(fast, index=d.index),
        "urban": (d["hv025"] == 1).astype(int),
        "strata": d["hv022"],
        "cluster": d["hv001"]})
    o = o[gl.notna()].copy()
    FLOW.append(("BDHS 2022", "Glucose recorded", len(o)))
    o["bmi"] = o["weight"] / o["height"] ** 2
    o["hypertensive"] = o["told_ht"]
    return o


def base(df):
    rng_lim = {"height": (1.2, 2.2), "weight": (25, 250),
               "bmi": (10, 80)}
    for f, (lo, hi) in rng_lim.items():
        df.loc[~df[f].between(lo, hi), f] = np.nan
    name = "BDHS 2022" if df["fasted"].nunique() > 1 else "BDHS 2017-18"
    k1 = df["age"].between(21, 80)
    k2 = k1 & (df["pregnant"] == 0)
    k3 = k2 & df["glucose_mmol"].notna()
    k4 = k3 & (df["fasted"] == 1)
    FLOW.append((name, "Aged 21-80 years", int(k1.sum())))
    FLOW.append((name, "Not pregnant", int(k2.sum())))
    FLOW.append((name, "Valid plasma glucose", int(k3.sum())))
    if name == "BDHS 2022":
        FLOW.append((name, "Fasted at least 8 hours (analysed)",
                     int(k4.sum())))
    keep = k4
    df = df[keep].reset_index(drop=True)
    high = df["glucose_mmol"] >= 7.0
    df["y"] = (high | (df["dm_med"] == 1)).astype(int)
    known = (df["dm_med"] == 1) | (df["told_dm"] == 1)
    df["y_undiag"] = np.where(known, np.nan, high.astype(float))
    return df


BD = {"BDHS 2017-18": base(bdhs2017()),
      "BDHS 2022": base(bdhs2022())}
for k, v in BD.items():
    print(f"{k}: n={len(v):,}, diabetic={v['y'].sum():,}")


def prob(r, D):
    return np.clip(r["predict"](r["pre"].transform(D[r["feats"]])),
                   EPS, 1 - EPS)


def platt(r, p):
    a, b = r["platt"]
    return expit(a + b * logit(p))


# =================== [A] participant flow ===================
for k, v in BD.items():
    FLOW.append((k, "Analysed cohort", len(v)))
fl = pd.DataFrame(FLOW, columns=["Cohort", "Step", "n"])
extra = []
for cname, D, feats_list in (("NHANES", nh, [F5, F11]),
                             ("BDHS 2017-18", BD["BDHS 2017-18"], [F5, F8]),
                             ("BDHS 2022", BD["BDHS 2022"], [F5, F8])):
    extra.append((cname, "Diabetic in analysed cohort", int(D["y"].sum())))
    for f in feats_list:
        cc = D[f].notna().all(axis=1)
        extra.append((cname, f"...with complete {len(f)} predictors",
                      int(cc.sum())))
        extra.append((cname, f"   diabetic among them",
                      int(D.loc[cc, "y"].sum())))
fl = pd.concat([fl, pd.DataFrame(extra, columns=fl.columns)],
               ignore_index=True)
fl.to_csv(os.path.join(RES, "b29_flow.csv"), index=False)
print("\n[A] Participant flow (each row a subset of the row above,"
      " complete-predictor rows are subsets of the analysed cohort):")
print(fl.to_string(index=False))

# =================== [B] cohort comparison (Table S6) ===================
DIA = pd.concat([X_tr, X_val, X_test])
DIA["y"] = np.concatenate([y_tr.values, y_val.values, y_test.values])
COH = {"DiaBD": DIA, "NHANES primary": nh,
       "BDHS 2017-18": BD["BDHS 2017-18"], "BDHS 2022": BD["BDHS 2022"]}
VARS = [("age", "Age, years", "c"), ("gender", "Male sex", "b"),
        ("pulse_rate", "Pulse rate, bpm", "c"),
        ("systolic_bp", "Systolic BP, mmHg", "c"),
        ("diastolic_bp", "Diastolic BP, mmHg", "c"),
        ("height", "Height, m", "c"), ("weight", "Weight, kg", "c"),
        ("bmi", "BMI, kg/m2", "c"), ("hypertensive", "Hypertension", "b"),
        ("cardiovascular_disease", "Cardiovascular disease", "b"),
        ("stroke", "Stroke", "b"), ("y", "Diabetes (outcome)", "b")]


def smd(a, b, kind):
    a, b = a.dropna(), b.dropna()
    if kind == "c":
        return (b.mean() - a.mean()) / np.sqrt((a.var() + b.var()) / 2)
    pa, pb = a.mean(), b.mean()
    den = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
    return (pb - pa) / den if den > 0 else np.nan


rows = []
for v, lab, kind in VARS:
    row = {"Variable": lab}
    for cname, D in COH.items():
        if v not in D.columns or D[v].notna().sum() == 0:
            row[cname] = "not available"
            continue
        x = D[v].astype(float)
        miss = 100 * x.isna().mean()
        if kind == "c":
            row[cname] = f"{x.mean():.2f} +/- {x.std():.2f}"
        else:
            row[cname] = f"{100 * (x == 1).sum() / x.notna().sum():.1f}%"
        row[cname] += f" [miss {miss:.1f}%]"
        if cname != "DiaBD":
            row["SMD " + cname] = round(smd(DIA[v].astype(float), x, kind), 3)
    rows.append(row)
rows.append({"Variable": "n", **{c: f"{len(D):,}" for c, D in COH.items()}})
s6 = pd.DataFrame(rows)
s6.to_csv(os.path.join(RES, "b29_table_s6.csv"), index=False)
print("\n[B] Cohort comparison (mean +/- SD or %, SMD = cohort - DiaBD):")
print(s6.to_string(index=False))

# =================== [C] full external metrics ===================
rng = np.random.RandomState(SEED)


def cluster_idx(df):
    groups = {}
    for (s, c), g in df.groupby(["strata", "cluster"]):
        groups.setdefault(s, {})[c] = g.index.values
    out = []
    for _ in range(B):
        ii = []
        for s, cl in groups.items():
            keys = list(cl.keys())
            pk = rng.choice(len(keys), len(keys), replace=True)
            ii.extend(np.concatenate([cl[keys[k]] for k in pk]))
        out.append(np.asarray(ii))
    return out


def cal_ci(y, p, groups=None):
    lp = logit(np.clip(p, EPS, 1 - EPS))
    one = np.ones((len(y), 1))
    kw = {} if groups is None else {"cov_type": "cluster",
                                    "cov_kwds": {"groups": groups}}
    m1 = sm.GLM(y, one, family=sm.families.Binomial(),
                offset=lp).fit(**kw)
    m2 = sm.GLM(y, sm.add_constant(lp, has_constant="add"),
                family=sm.families.Binomial()).fit(**kw)
    c1 = m1.conf_int()[0]
    c2 = m2.conf_int()[1]
    return (m1.params[0], c1[0], c1[1], m2.params[1], c2[0], c2[1])


PLAN = [("NHANES", "5 predictors", nh, False),
        ("NHANES", "11 predictors", nh, False),
        ("BDHS 2017-18", "5 predictors", BD["BDHS 2017-18"], True),
        ("BDHS 2017-18", "8 predictors", BD["BDHS 2017-18"], True),
        ("BDHS 2022", "5 predictors", BD["BDHS 2022"], True),
        ("BDHS 2022", "8 predictors", BD["BDHS 2022"], True)]
IDX = {}
full, subg = [], []
for cname, sname, D, clus in PLAN:
    y = D["y"].values.astype(int)
    grp = (D["strata"].astype(str) + "_" + D["cluster"].astype(str)).values \
        if clus else None
    for m in SIX:
        r = MOD[(sname, m)]
        p = prob(r, D)
        pc = platt(r, p)
        pred = p >= r["threshold"]
        tp = int((pred & (y == 1)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        fp = int((pred & (y == 0)).sum())
        ci_ = cal_ci(y, pc, grp)
        full.append({"Cohort": cname, "Predictors": sname, "Model": SHORT[m],
                     "ROC_AUC": roc_auc_score(y, p),
                     "CITL": ci_[0],
                     "CITL_CI": f"{ci_[1]:.2f} to {ci_[2]:.2f}",
                     "Slope": ci_[3],
                     "Slope_CI": f"{ci_[4]:.2f} to {ci_[5]:.2f}",
                     "Sens": tp / (tp + fn), "Spec": tn / (tn + fp),
                     "NPV": tn / (tn + fn) if tn + fn else np.nan,
                     "PPV": tp / (tp + fp) if tp + fp else np.nan,
                     "Flagged_pct": 100 * pred.mean()})
        if clus:
            if cname not in IDX:
                IDX[cname] = cluster_idx(D)
            for gname, msk in (("Women", D["gender"].values == 0),
                               ("Men", D["gender"].values == 1),
                               ("Urban", D["urban"].values == 1),
                               ("Rural", D["urban"].values == 0)):
                bs = []
                for ii in IDX[cname]:
                    jj = ii[msk[ii]]
                    if 0 < y[jj].sum() < len(jj):
                        bs.append(roc_auc_score(y[jj], p[jj]))
                subg.append({"Cohort": cname, "Predictors": sname,
                             "Model": SHORT[m], "Subgroup": gname,
                             "n": int(msk.sum()),
                             "Diabetic": int(y[msk].sum()),
                             "ROC_AUC": roc_auc_score(y[msk], p[msk]),
                             "CI": f"{np.percentile(bs, 2.5):.3f}-"
                                   f"{np.percentile(bs, 97.5):.3f}"})
    print(f"  [C] {cname} | {sname} done ({time.time() - t0:.0f}s)")
full = pd.DataFrame(full)
subg = pd.DataFrame(subg)
full.to_csv(os.path.join(RES, "b29_external_full.csv"), index=False)
subg.to_csv(os.path.join(RES, "b29_bdhs_subgroups.csv"), index=False)
print("\n[C1] Calibration of Platt-recalibrated DiaBD probabilities and"
      " metrics at the DiaBD threshold (BDHS CIs cluster-robust):")
print(full.round(3).to_string(index=False))
print("\n[C2] BDHS ROC-AUC by sex and residence (cluster bootstrap CI):")
print(subg.round(3).to_string(index=False))

# =================== [D] external calibration curves ===================
fig, axes = plt.subplots(3, 2, figsize=(9, 12.5))
grid = np.linspace(0, 1, 101)
cal_rows = []
for i, (cname, D) in enumerate((("NHANES", nh),
                                ("BDHS 2017-18", BD["BDHS 2017-18"]),
                                ("BDHS 2022", BD["BDHS 2022"]))):
    y = D["y"].values.astype(int)
    upd, ev = train_test_split(np.arange(len(y)), test_size=0.70,
                               random_state=SEED, stratify=y)
    trees = [m for m in SIX if m != "Logistic_Regression"]
    best = max(trees, key=lambda m: roc_auc_score(
        y, prob(MOD[("5 predictors", m)], D)))
    for j, m in enumerate(["Logistic_Regression", best]):
        ax = axes[i, j]
        r = MOD[("5 predictors", m)]
        p = prob(r, D)
        g = sm.GLM(y[upd], sm.add_constant(logit(p[upd]), has_constant="add"),
                   family=sm.families.Binomial()).fit()
        curves = {"M0: DiaBD model": p,
                  "M0 + DiaBD Platt": platt(r, p),
                  "M2: logistic recalibration": expit(
                      g.params[0] + g.params[1] * logit(p))}
        styles = {"M0: DiaBD model": ("#9a9a9a", "--"),
                  "M0 + DiaBD Platt": ("#c2185b", "-"),
                  "M2: logistic recalibration": ("#1f4e8c", "-")}
        for lab, pp in curves.items():
            pe, ye = pp[ev], y[ev]
            sm_ = lowess(ye, pe, frac=0.6, it=0, return_sorted=True)
            c_ = cal_ci(ye, pe)
            ax.plot(sm_[:, 0], sm_[:, 1], color=styles[lab][0],
                    ls=styles[lab][1], lw=1.8,
                    label=f"{lab} (CITL {c_[0]:.2f}, slope {c_[3]:.2f})")
            cal_rows.append({"Cohort": cname, "Model": SHORT[m],
                             "Curve": lab, "CITL": c_[0], "Slope": c_[3],
                             "Mean_pred": pe.mean(), "Observed": ye.mean()})
        ax.plot([0, 1], [0, 1], color="black", lw=0.8)
        top = float(np.quantile(np.r_[curves["M2: logistic recalibration"][ev],
                                      curves["M0 + DiaBD Platt"][ev]], 0.99))
        lim = min(1.0, max(0.4, round(top + 0.1, 1)))
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_title(f"({'abcdef'[2 * i + j]}) {cname}, {SHORT[m]}",
                     loc="left", fontsize=10)
        ax.set_xlabel("Predicted probability")
        ax.set_ylabel("Observed proportion")
        ax.legend(fontsize=7, loc="upper left", frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "FigS_external_calibration.png"), dpi=300)
plt.close(fig)
cr = pd.DataFrame(cal_rows)
cr.to_csv(os.path.join(RES, "b29_external_calibration_curves.csv"),
          index=False)
print("\n[D] Calibration on the 70% evaluation set (curves in"
      " figures/FigS_external_calibration.png):")
print(cr.round(3).to_string(index=False))
print(f"\nB29 finished in {(time.time() - t0) / 60:.1f} min. Copy the text"
      " output and download figures/FigS_external_calibration.png.")
