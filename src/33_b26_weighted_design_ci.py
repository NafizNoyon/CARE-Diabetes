# ==========================================================
# STEP B26: DESIGN-BASED CIs FOR SURVEY-WEIGHTED ROC-AUC (Q1-025)
# RUN ORDER IN A FRESH SESSION: B1 -> B2 -> B3 -> B4 -> B26
# Uses train_one() from B4 and the locked split from B3.
# Same models as Tables 7 and 8: NHANES Experiment 2 (5 predictors)
# and Experiment 3 (11 predictors), BDHS 5 and 8 predictors, six
# non-recurrent models each.
# Survey-weighted ROC-AUC (NHANES: WTMEC2YR, BDHS: hv005/1e6).
# 95% CI from 1,000 bootstrap replicates that resample primary
# sampling units within strata (NHANES: SDMVPSU within SDMVSTRA,
# BDHS: hv001 within hv022), with the Rao-Wu rescaling (n_h - 1
# PSUs drawn per stratum, weights multiplied by n_h / (n_h - 1)),
# which is needed because NHANES has only two PSUs per stratum.
# The weighted AUC in each replicate uses the rescaled weights.
# Aggregate numbers only. Keep BDHS data and notebook PRIVATE.
# Runtime about 5-10 min.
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
from sklearn.metrics import roc_auc_score

MSG = "Run B3 and then B4 in this session before B26."
assert "train_one" in globals(), MSG
assert hasattr(y_tr, "values"), MSG

t0 = time.time()
SEED = 42
B = 1000
RES = "/kaggle/working/CARE_Diabetes_v2/results"
os.makedirs(RES, exist_ok=True)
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
MOD = {}
for sname, feats in SETS.items():
    for m in SIX:
        MOD[(sname, m)] = train_one(m, feats, X_tr, y_tr, X_val, y_val,
                                    "B26_tmp", save=False,
                                    verbose=False)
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
ext = xpt("DEMO_L", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG",
                     "WTMEC2YR", "SDMVSTRA", "SDMVPSU"])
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
    "w": ext["WTMEC2YR"].values,
    "strata": ext["SDMVSTRA"].values,
    "cluster": ext["SDMVPSU"].values})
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
    d = d[d["sb302"].notna()].copy()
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
        "w": d["hv005"] / 1e6,
        "strata": d["hv022"],
        "cluster": d["hv001"]})
    no_ht = (o["told_ht"] == 0) | (o["bp_checked"] == 0)
    o["hypertensive"] = np.where(o["told_ht"] == 1, 1,
                                 np.where(no_ht, 0, np.nan))
    return o


def bdhs2022():
    d = pd.read_stata(dta("BDPR8"), convert_categoricals=False)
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
        "w": d["hv005"] / 1e6,
        "strata": d["hv022"],
        "cluster": d["hv001"]})
    o = o[gl.notna()].copy()
    o["bmi"] = o["weight"] / o["height"] ** 2
    o["hypertensive"] = o["told_ht"]
    return o


def base(df):
    rng_lim = {"height": (1.2, 2.2), "weight": (25, 250),
               "bmi": (10, 80)}
    for f, (lo, hi) in rng_lim.items():
        df.loc[~df[f].between(lo, hi), f] = np.nan
    keep = (df["age"].between(21, 80) & (df["pregnant"] == 0)
            & df["glucose_mmol"].notna() & (df["fasted"] == 1))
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


# ---------- Rao-Wu rescaled PSU bootstrap ----------
rng = np.random.RandomState(SEED)


def raowu(df):
    """List of B weight-multiplier vectors (0 for PSUs not drawn)."""
    groups = {}
    for (s, c), g in df.groupby(["strata", "cluster"]):
        groups.setdefault(s, {})[c] = g.index.values
    out = []
    for _ in range(B):
        mult = np.zeros(len(df))
        for s, cl in groups.items():
            keys = list(cl.keys())
            nh_ = len(keys)
            if nh_ < 2:
                for k in keys:
                    mult[cl[k]] = 1.0
                continue
            draw = rng.choice(nh_, nh_ - 1, replace=True)
            cnt = np.bincount(draw, minlength=nh_)
            for k, c in zip(keys, cnt):
                mult[cl[k]] = c * nh_ / (nh_ - 1)
        out.append(mult)
    return out


PLAN = [("NHANES", "5 predictors", nh),
        ("NHANES", "11 predictors", nh),
        ("BDHS 2017-18", "5 predictors", BD["BDHS 2017-18"]),
        ("BDHS 2017-18", "8 predictors", BD["BDHS 2017-18"]),
        ("BDHS 2022", "5 predictors", BD["BDHS 2022"]),
        ("BDHS 2022", "8 predictors", BD["BDHS 2022"])]
MULT = {}
rows = []
for cname, sname, df in PLAN:
    ok = (np.nan_to_num(df["w"].values) > 0) & df["strata"].notna().values
    ok &= df["cluster"].notna().values
    D = df[ok].reset_index(drop=True)
    y = D["y"].values.astype(int)
    w = D["w"].values.astype(float)
    if cname not in MULT:
        MULT[cname] = raowu(D)
        n_str = D["strata"].nunique()
        n_psu = D.groupby(["strata", "cluster"]).ngroups
        print(f"  {cname}: n={len(D):,} with positive weight,"
              f" {n_str} strata, {n_psu} PSUs")
    feats = SETS[sname]
    for m in SIX:
        r = MOD[(sname, m)]
        p = r["predict"](r["pre"].transform(D[feats]))
        a_u = roc_auc_score(y, p)
        a_w = roc_auc_score(y, p, sample_weight=w)
        bs = []
        for mu in MULT[cname]:
            k = mu > 0
            bs.append(roc_auc_score(y[k], p[k], sample_weight=(w * mu)[k]))
        bs = np.array(bs)
        rows.append({"Cohort": cname, "Predictors": sname,
                     "Model": SHORT[m], "n": len(D),
                     "Unweighted_AUC": a_u, "Weighted_AUC": a_w,
                     "Design_CI_low": np.percentile(bs, 2.5),
                     "Design_CI_high": np.percentile(bs, 97.5),
                     "Design_SE": bs.std(ddof=1)})
    print(f"  {cname} | {sname} done ({time.time() - t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(RES, "b26_weighted_auc_design_ci.csv"), index=False)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
print("\nSurvey-weighted ROC-AUC with design-based 95% CI"
      " (Rao-Wu PSU bootstrap within strata, 1,000 replicates)")
print("Check: Unweighted_AUC and Weighted_AUC should equal Tables 7 and 8.")
print(res.round(3).to_string(index=False))
print(f"\nB26 finished in {(time.time() - t0) / 60:.1f} min."
      " Copy everything above and send it (aggregate numbers only).")
