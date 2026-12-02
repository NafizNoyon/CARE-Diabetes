# ==========================================================
# STEP B24: ADAPTED ADA-TYPE RISK SCORE AS AN ADDITIONAL BASELINE
#           (Q1-007)
# RUN ORDER IN A FRESH SESSION: B1 -> B2 -> B3 -> B4 -> B24
# Uses train_one() and make_preprocessor() from B4 and the locked
# split from B3. Same inputs as B23 (DiaBD, NHANES xpt, BDHS).
# Adapted ADA risk test (Bang et al. 2009): age <40 = 0, 40-49 = 1,
# 50-59 = 2, >=60 = 3, male = 1, family history of diabetes = 1,
# hypertension = 1, BMI <25 = 0, 25-<30 = 1, 30-<40 = 2, >=40 = 3.
# Physical activity and gestational diabetes are not available
# (adapted maximum 9 instead of 11). BDHS has no family history
# (maximum 8). Score converted to a probability with a logistic
# model fitted on the DiaBD development set. Compared with the
# lab-free LR models of the paper on the locked test set, NHANES
# and BDHS: ROC-AUC with 95% CI, paired delta (LR - score),
# calibration before and after intercept recalibration (30% update,
# 70% evaluation in external cohorts), and sensitivity,
# specificity and NPV at the original cut point (score >= 5).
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
import statsmodels.api as sm
from scipy.special import logit
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

MSG = "Run B3 and then B4 in this session before B24."
assert "train_one" in globals(), MSG
assert "make_preprocessor" in globals(), MSG
assert hasattr(y_tr, "values"), MSG

t0 = time.time()
SEED = 42
EPS = 1e-6
B = 1000
RES = "/kaggle/working/CARE_Diabetes_v2/results"
os.makedirs(RES, exist_ok=True)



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

# ---------- bootstrap index generators ----------
rng = np.random.RandomState(SEED)


def iid(n):
    return [rng.randint(0, n, n) for _ in range(B)]


def cluster(df):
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


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def ci(x, digits=3, sep=" to "):
    lo = np.nanpercentile(x, 2.5)
    hi = np.nanpercentile(x, 97.5)
    return f"{lo:.{digits}f}{sep}{hi:.{digits}f}"


# =================== adapted ADA-type score ===================
X_dev = pd.concat([X_tr, X_val])
y_dev = np.concatenate([y_tr.values, y_val.values]).astype(int)
yte = y_test.values.astype(int)
ITEMS = ["age", "gender", "family_diabetes", "hypertensive", "bmi"]
# missing items imputed with DiaBD training median (age, BMI) or mode
FILL = {"age": X_tr["age"].median(), "bmi": X_tr["bmi"].median(),
        "gender": X_tr["gender"].mode()[0],
        "family_diabetes": X_tr["family_diabetes"].mode()[0],
        "hypertensive": X_tr["hypertensive"].mode()[0]}


def ada_score(D, family=True):
    age = D["age"].fillna(FILL["age"])
    bmi = D["bmi"].fillna(FILL["bmi"])
    s = np.select([age >= 60, age >= 50, age >= 40], [3, 2, 1], 0)
    s = s + (D["gender"].fillna(FILL["gender"]) == 1).astype(int)
    s = s + (D["hypertensive"].fillna(FILL["hypertensive"])
             == 1).astype(int)
    s = s + np.select([bmi >= 40, bmi >= 30, bmi >= 25], [3, 2, 1], 0)
    if family:
        fam = D["family_diabetes"].fillna(FILL["family_diabetes"])
        s = s + (fam == 1).astype(int)
    return np.asarray(s, dtype=float)


def n_missing(D, family=True):
    cols = ITEMS if family else [c for c in ITEMS
                                 if c != "family_diabetes"]
    return int(D[cols].isna().any(axis=1).sum())


def score_model(family):
    s = ada_score(X_dev, family)
    X = sm.add_constant(s)
    g = sm.GLM(y_dev, X, family=sm.families.Binomial()).fit()
    b0, b1 = g.params

    def predict(D):
        return 1 / (1 + np.exp(-(b0 + b1 * ada_score(D, family))))
    return predict, (b0, b1)


ADA9, coef9 = score_model(True)
ADA8, coef8 = score_model(False)
print(f"Score model (DiaBD development set, 9-point): intercept"
      f" {coef9[0]:.3f}, slope {coef9[1]:.3f} per point")
print(f"Score model (8-point, no family history): intercept"
      f" {coef8[0]:.3f}, slope {coef8[1]:.3f} per point")

# ---------- comparator lab-free LR models (as in the paper) ----------
F5 = ["age", "gender", "height", "weight", "bmi"]
F11 = ["age", "gender", "pulse_rate", "systolic_bp",
       "diastolic_bp", "height", "weight", "bmi",
       "hypertensive", "cardiovascular_disease", "stroke"]
F8 = ["age", "gender", "systolic_bp", "diastolic_bp",
      "height", "weight", "bmi", "hypertensive"]
F13 = ["age", "gender", "pulse_rate", "systolic_bp",
       "diastolic_bp", "height", "weight", "bmi",
       "family_diabetes", "hypertensive", "family_hypertension",
       "cardiovascular_disease", "stroke"]
LRM = {}
for tag, feats in (("LR 13 lab-free", F13), ("LR 5", F5),
                   ("LR 11", F11), ("LR 8", F8)):
    r = train_one("Logistic_Regression", feats, X_tr, y_tr,
                  X_val, y_val, "B24_tmp", save=False, verbose=False)
    LRM[tag] = (lambda D, r=r, f=feats:
                r["predict"](r["pre"].transform(D[f])))
    print(f"  {tag}: test ROC-AUC"
          f" {roc_auc_score(yte, LRM[tag](X_test)):.3f}")


def cal(y, p):
    lp = logit(np.clip(p, EPS, 1 - EPS))
    one = np.ones((len(y), 1))
    citl = sm.GLM(y, one, family=sm.families.Binomial(),
                  offset=lp).fit().params[0]
    slope = sm.GLM(y, sm.add_constant(lp, has_constant="add"),
                   family=sm.families.Binomial()).fit().params[1]
    return citl, slope


def recal_eval(y, p):
    """Intercept recalibration on 30%, CITL and slope on 70%."""
    upd, ev = train_test_split(np.arange(len(y)), test_size=0.70,
                               random_state=SEED, stratify=y)
    lp = logit(np.clip(p, EPS, 1 - EPS))
    g = sm.GLM(y[upd], np.ones((len(upd), 1)),
               family=sm.families.Binomial(), offset=lp[upd]).fit()
    p_rec = 1 / (1 + np.exp(-(lp + g.params[0])))
    return cal(y[ev], p_rec[ev])


def cut_stats(y, s, cut=5):
    pos = s >= cut
    tp = (pos & (y == 1)).sum()
    tn = (~pos & (y == 0)).sum()
    fn = (~pos & (y == 1)).sum()
    return [100 * pos.mean(), tp / (y == 1).sum(),
            tn / (y == 0).sum(), tn / (tn + fn) if tn + fn else np.nan]


# ---------- cohorts ----------
DATA = [("DiaBD test", X_test.reset_index(drop=True), yte, False, True,
         ["LR 13 lab-free", "LR 5"]),
        ("NHANES", nh, nh["y"].values.astype(int), False, True,
         ["LR 5", "LR 11"])]
NH_FAM = bool(nh["family_diabetes"].notna().any())
print("NHANES family history of diabetes (MCQ300C):",
      "available, 9-point score" if NH_FAM
      else "not in this cycle, 8-point score as in BDHS")
DATA[1] = ("NHANES", nh, nh["y"].values.astype(int), False, NH_FAM,
           ["LR 5", "LR 11"])
for k, v in BD.items():
    DATA.append((k, v, v["y"].values.astype(int), True, False,
                 ["LR 5", "LR 8"]))

rows = []
for cname, D, y, clus, fam, comps in DATA:
    s = ada_score(D, fam)
    p_ada = (ADA9 if fam else ADA8)(D)
    idx = cluster(D) if clus else iid(len(y))
    a_ada = roc_auc_score(y, s)
    b_ada = np.array([roc_auc_score(y[ii], s[ii]) for ii in idx])
    c_raw = cal(y, p_ada)
    c_rec = recal_eval(y, p_ada) if cname != "DiaBD test" else c_raw
    cs = cut_stats(y, s)
    bcs = np.array([cut_stats(y[ii], s[ii]) for ii in idx])
    rows.append({"Cohort": cname, "Model": "ADA-type score"
                 + (" (9 points)" if fam else " (8 points)"),
                 "n": len(y), "Cases": int(y.sum()),
                 "Missing_items": n_missing(D, fam),
                 "ROC_AUC": a_ada, "AUC_CI": ci(b_ada),
                 "Delta_LR_minus_score": np.nan, "Delta_CI": "",
                 "p_Holm": np.nan,
                 "CITL_raw": c_raw[0], "Slope_raw": c_raw[1],
                 "CITL_recal": c_rec[0], "Slope_recal": c_rec[1],
                 "Pct_score_ge5": cs[0], "Sens_ge5": cs[1],
                 "Sens_CI": ci(bcs[:, 1]), "Spec_ge5": cs[2],
                 "Spec_CI": ci(bcs[:, 2]), "NPV_ge5": cs[3]})
    pv = []
    tmp = []
    for tag in comps:
        p = LRM[tag](D)
        a = roc_auc_score(y, p)
        bl = np.array([roc_auc_score(y[ii], p[ii]) for ii in idx])
        d = bl - b_ada
        pval = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        pv.append(pval)
        c_raw = cal(y, p)
        c_rec = recal_eval(y, p) if cname != "DiaBD test" else c_raw
        tmp.append({"Cohort": cname, "Model": tag, "n": len(y),
                    "Cases": int(y.sum()), "Missing_items": np.nan,
                    "ROC_AUC": a, "AUC_CI": ci(bl),
                    "Delta_LR_minus_score": a - a_ada,
                    "Delta_CI": ci(d), "p_Holm": np.nan,
                    "CITL_raw": c_raw[0], "Slope_raw": c_raw[1],
                    "CITL_recal": c_rec[0], "Slope_recal": c_rec[1]})
    for r, a in zip(tmp, holm(pv)):
        r["p_Holm"] = a
    rows += tmp
    print(f"  {cname} done ({time.time() - t0:.0f}s)")

res = pd.DataFrame(rows)
res.to_csv(os.path.join(RES, "b24_ada_score.csv"), index=False)
dist = []
for cname, D, y, clus, fam, comps in DATA:
    s = ada_score(D, fam)
    for v in range(int(s.max()) + 1):
        m = s == v
        dist.append({"Cohort": cname, "Score": v, "n": int(m.sum()),
                     "Cases": int(y[m].sum())})
dist = pd.DataFrame(dist)
dist.to_csv(os.path.join(RES, "b24_ada_distribution.csv"), index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)
print("\n[A] Adapted ADA-type score vs lab-free LR")
print("(DiaBD test: no recalibration, recal columns = raw,")
print(" external: recal = intercept on 30%, evaluated on 70%)")
print(res.round(3).to_string(index=False))
print("\n[B] Score distribution (n and cases per score value)")
print(dist.pivot(index="Score", columns="Cohort",
                 values=["n", "Cases"]).to_string())
print(f"\nB24 finished in {(time.time() - t0) / 60:.1f} min."
      " Copy everything above and send it (aggregate numbers only).")
