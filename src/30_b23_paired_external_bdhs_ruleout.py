# ==========================================================
# STEP B23 (v2, full): PAIRED EXTERNAL COMPARISONS (Q1-026, E4)
#                      + BDHS STAGE-1 RULE-OUT (Q1-024, E5)
# RUN ORDER IN A FRESH SESSION: B1 -> B2 -> B3 -> B4 -> B23
# Uses train_one() and make_preprocessor() from B4 and the locked
# split (X_tr, y_tr, X_val, y_val, X_test, y_test) from B3.
# E4: delta ROC-AUC (LR - model), paired bootstrap (1,000),
#     cluster bootstrap within strata for BDHS, Holm adjustment,
#     Spearman rho (unrounded AUCs) with joint-bootstrap 95% CI.
# E5: 8-predictor lab-free LR, Mondrian conformal thresholds from
#     DiaBD out-of-fold predictions, applied to BDHS. Also local
#     intercept + conformal recalibration on 30%, evaluated on 70%.
# All lines are short so the code does not break when pasted.
# Aggregate numbers only. Keep BDHS data and notebook PRIVATE.
# Runtime about 10-20 min.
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
from scipy.stats import spearmanr
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from catboost import CatBoostClassifier

MSG = "Run B3 and then B4 in this session before B23."
assert "train_one" in globals(), MSG
assert "make_preprocessor" in globals(), MSG
assert hasattr(y_tr, "values"), MSG

t0 = time.time()
SEED = 42
EPS = 1e-6
B = 1000
RES = "/kaggle/working/CARE_Diabetes_v2/results"
os.makedirs(RES, exist_ok=True)

SHORT = {"Logistic_Regression": "LR",
         "Random_Forest": "RF",
         "AdaBoost": "AdaBoost",
         "XGBoost": "XGBoost",
         "CatBoost": "CatBoost",
         "LightGBM": "LightGBM",
         "LSTM": "LSTM",
         "BiLSTM": "BiLSTM"}
SIX = ["Logistic_Regression", "Random_Forest", "AdaBoost",
       "XGBoost", "CatBoost", "LightGBM"]
F5 = ["age", "gender", "height", "weight", "bmi"]
F11 = ["age", "gender", "pulse_rate", "systolic_bp",
       "diastolic_bp", "height", "weight", "bmi",
       "hypertensive", "cardiovascular_disease", "stroke"]
F8 = ["age", "gender", "systolic_bp", "diastolic_bp",
      "height", "weight", "bmi", "hypertensive"]
SETS = {"5 predictors": (F5, list(SHORT)),
        "11 predictors": (F11, SIX),
        "8 predictors": (F8, SIX)}

# ---------- train the paper models (identical to Exp-2/Exp-3/BDHS) ----------
yte = y_test.values.astype(int)
MOD = {}
for sname, (feats, models) in SETS.items():
    for m in models:
        r = train_one(m, feats, X_tr, y_tr, X_val, y_val,
                      "B23_tmp", save=False, verbose=False)
        r["test_p"] = r["predict"](r["pre"].transform(X_test[feats]))
        MOD[(sname, m)] = r
    aucs = {}
    for m in models:
        tp = MOD[(sname, m)]["test_p"]
        aucs[SHORT[m]] = round(roc_auc_score(yte, tp), 3)
    print(f"  {sname}: internal test ROC-AUC {aucs}"
          f" ({time.time() - t0:.0f}s)")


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
    "DIQ070": ext["DIQ070"].values})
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


# =================== E4: paired delta AUC and Spearman ===================
PLAN = [("NHANES", "5 predictors", nh, False),
        ("NHANES", "11 predictors", nh, False),
        ("BDHS 2017-18", "5 predictors", BD["BDHS 2017-18"], True),
        ("BDHS 2017-18", "8 predictors", BD["BDHS 2017-18"], True),
        ("BDHS 2022", "5 predictors", BD["BDHS 2022"], True),
        ("BDHS 2022", "8 predictors", BD["BDHS 2022"], True)]
IDX_TEST = iid(len(yte))
IDX_EXT = {}
dl_rows = []
rho_rows = []
LRN = "Logistic_Regression"
for cname, sname, df, clus in PLAN:
    feats, models = SETS[sname]
    if not (cname == "NHANES" and sname == "5 predictors"):
        models = [m for m in models if m in SIX]
    y = df["y"].values.astype(int)
    if cname not in IDX_EXT:
        IDX_EXT[cname] = cluster(df) if clus else iid(len(y))
    idx = IDX_EXT[cname]
    P = {}
    TP = {}
    for m in models:
        r = MOD[(sname, m)]
        P[m] = r["predict"](r["pre"].transform(df[feats]))
        TP[m] = r["test_p"]
    ext_auc = {m: roc_auc_score(y, P[m]) for m in models}
    int_auc = {m: roc_auc_score(yte, TP[m]) for m in models}
    bext = np.array([[roc_auc_score(y[ii], P[m][ii]) for m in models]
                     for ii in idx])
    bint = np.array([[roc_auc_score(yte[jj], TP[m][jj]) for m in models]
                     for jj in IDX_TEST])
    lr = models.index(LRN)
    pv = []
    tmp = []
    for k, m in enumerate(models):
        if k == lr:
            continue
        d = bext[:, lr] - bext[:, k]
        di = bint[:, lr] - bint[:, k]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        pv.append(p)
        tmp.append({"Cohort": cname,
                    "Predictors": sname,
                    "Comparison": f"LR - {SHORT[m]}",
                    "External_LR_AUC": ext_auc[LRN],
                    "External_model_AUC": ext_auc[m],
                    "Delta_external": ext_auc[LRN] - ext_auc[m],
                    "Delta_CI": ci(d),
                    "p_boot": p,
                    "Delta_internal": int_auc[LRN] - int_auc[m],
                    "Delta_internal_CI": ci(di)})
    for r, a in zip(tmp, holm(pv)):
        r["p_Holm"] = a
    dl_rows += tmp
    x_int = [int_auc[m] for m in models]
    x_ext = [ext_auc[m] for m in models]
    rho = spearmanr(x_int, x_ext).statistic
    brho = np.array([spearmanr(bint[b], bext[b]).statistic
                     for b in range(B)])
    rho_rows.append({"Cohort": cname,
                     "Predictors": sname,
                     "n_models": len(models),
                     "rho": rho,
                     "rho_CI": ci(brho, 2)})
    print(f"  E4 {cname} | {sname} done ({time.time() - t0:.0f}s)")
dl = pd.DataFrame(dl_rows)
rh = pd.DataFrame(rho_rows)
dl.to_csv(os.path.join(RES, "b23_E4_delta_auc.csv"), index=False)
rh.to_csv(os.path.join(RES, "b23_E4_spearman.csv"), index=False)
pd.set_option("display.width", 260)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)
print("\n[E4a] Paired delta ROC-AUC, LR minus each model"
      " (positive = LR better), bootstrap 95% CI, Holm-adjusted p:")
print(dl.round(3).to_string(index=False))
print("\n[E4b] Spearman rho, internal vs external ROC-AUC"
      " (unrounded AUCs, average ranks for ties):")
print(rh.round(3).to_string(index=False))

# =================== E5: BDHS stage-1 rule-out ===================
X_dev = pd.concat([X_tr, X_val])
y_dev = np.concatenate([y_tr.values, y_val.values]).astype(int)


def q_std(s, a):
    k = int(np.ceil((len(s) + 1) * (1 - a)))
    if k > len(s):
        return 1.0
    return float(np.sort(s)[k - 1])


def rule_th(p, y, a):
    q0 = q_std(p[y == 0], a)
    q1 = q_std(1 - p[y == 1], a)
    return q0, 1 - q1, min(q0, 1 - q1)


def fit_lr(X, y):
    m = LogisticRegression(C=1.0, class_weight="balanced",
                           max_iter=5000, random_state=SEED)
    return m.fit(X, y)


def fit_cb(X, y, Xe=None, ye=None, n_iter=None):
    es = Xe is not None
    m = CatBoostClassifier(
        iterations=2000 if es else n_iter, learning_rate=0.03, depth=4,
        auto_class_weights="Balanced", eval_metric="Logloss",
        early_stopping_rounds=100 if es else None, use_best_model=es,
        random_seed=SEED, verbose=0, allow_writing_files=False)
    if es:
        m.fit(X, y, eval_set=(Xe, ye))
    else:
        m.fit(X, y)
    return m


def oof_and_final(model, feats):
    oof = np.zeros(len(y_dev))
    best = []
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for fi, ho in skf.split(X_dev, y_dev):
        a, b = train_test_split(fi, test_size=0.15, random_state=SEED,
                                stratify=y_dev[fi])
        pre = make_preprocessor(feats).fit(X_dev.iloc[a][feats])
        Xa = pre.transform(X_dev.iloc[a][feats])
        if model == "LR":
            m = fit_lr(Xa, y_dev[a])
        else:
            Xb = pre.transform(X_dev.iloc[b][feats])
            m = fit_cb(Xa, y_dev[a], Xb, y_dev[b])
            best.append(m.get_best_iteration() + 1)
        Xh = pre.transform(X_dev.iloc[ho][feats])
        oof[ho] = m.predict_proba(Xh)[:, 1]
    pre = make_preprocessor(feats).fit(X_dev[feats])
    Xd = pre.transform(X_dev[feats])
    if model == "LR":
        m = fit_lr(Xd, y_dev)
    else:
        m = fit_cb(Xd, y_dev, n_iter=int(np.median(best)))

    def predict(D):
        return m.predict_proba(pre.transform(D[feats]))[:, 1]
    return oof, predict


LABFREE = ["age", "gender", "pulse_rate", "systolic_bp",
           "diastolic_bp", "height", "weight", "bmi",
           "family_diabetes", "hypertensive", "family_hypertension",
           "cardiovascular_disease", "stroke"]
print("\n[E5a] Conformal rule-out thresholds (DiaBD out-of-fold):"
      " rule-out if p < min(q0, 1 - q1)")
CHECKS = [("LR", LABFREE, "13-predictor stage-1"),
          ("CatBoost", LABFREE, "13-predictor stage-1"),
          ("LR", F8, "8-predictor stage-1 (BDHS)")]
for model, feats, tag in CHECKS:
    oof, _ = oof_and_final(model, feats)
    for a in (0.10, 0.05):
        q0, one_q1, th = rule_th(oof, y_dev, a)
        bind = "1-q1 binding" if one_q1 <= q0 else "q0 binding"
        print(f"  {model:<8} {tag:<26} alpha={a:.2f}: q0={q0:.4f},"
              f" 1-q1={one_q1:.4f} -> threshold {th:.4f} ({bind})")

oof8, f8 = oof_and_final("LR", F8)
print("  8-predictor lab-free LR: DiaBD OOF ROC-AUC",
      round(roc_auc_score(y_dev, oof8), 3),
      "| DiaBD test ROC-AUC", round(roc_auc_score(yte, f8(X_test)), 3))
TH = {a: rule_th(oof8, y_dev, a)[2] for a in (0.10, 0.05)}


def ruleout_stats(y, ro):
    n_ro = ro.sum()
    cases = y.sum()
    miss = (ro & (y == 1)).sum()
    pct_cases = 100 * miss / n_ro if n_ro else np.nan
    npv = 1 - miss / n_ro if n_ro else np.nan
    sens = 1 - miss / cases if cases else np.nan
    return [100 * ro.mean(), miss, pct_cases, npv, sens]


SCHEMES = ["S1 DiaBD thresholds, all",
           "S2 DiaBD thresholds, 70% eval",
           "S3 local recalibration (30%), 70% eval"]
e5 = []
for cname, df in BD.items():
    p_all = f8(df)
    for outcome in ("y", "y_undiag"):
        keep = df[outcome].notna().values
        D = df[keep].reset_index(drop=True)
        y = D[outcome].values.astype(int)
        p = p_all[keep]
        idx = cluster(D)
        upd, ev = train_test_split(np.arange(len(y)), test_size=0.70,
                                   random_state=SEED, stratify=y)
        lp = logit(np.clip(p, EPS, 1 - EPS))
        g = sm.GLM(y[upd], np.ones((len(upd), 1)),
                   family=sm.families.Binomial(), offset=lp[upd]).fit()
        p_rec = 1 / (1 + np.exp(-(lp + g.params[0])))
        pos = np.full(len(y), -1)
        pos[ev] = np.arange(len(ev))
        idx_ev = [pos[ii][pos[ii] >= 0] for ii in idx]
        for a in (0.10, 0.05):
            th_loc = rule_th(p_rec[upd], y[upd], a)[2]
            plans = [(SCHEMES[0], TH[a], p < TH[a],
                      np.arange(len(y)), idx),
                     (SCHEMES[1], TH[a], p < TH[a], ev, idx_ev),
                     (SCHEMES[2], th_loc, p_rec < th_loc, ev, idx_ev)]
            for scheme, th, ro_all, rows_sel, bidx in plans:
                yy = y[rows_sel]
                rr = ro_all[rows_sel]
                est = ruleout_stats(yy, rr)
                bs = np.array([ruleout_stats(yy[b], rr[b])
                               for b in bidx if len(b)])
                e5.append({
                    "Cohort": cname,
                    "Outcome": "Primary" if outcome == "y"
                    else "Undiagnosed",
                    "alpha": a,
                    "Scheme": scheme,
                    "Threshold": th,
                    "n": len(yy),
                    "Cases": int(yy.sum()),
                    "RuledOut_pct": est[0],
                    "RuledOut_CI": ci(bs[:, 0], 1, "-"),
                    "Cases_ruled_out": int(est[1]),
                    "Pct_RO_cases": est[2],
                    "NPV": est[3],
                    "NPV_CI": ci(bs[:, 3], 3, "-"),
                    "RO_sens": est[4],
                    "Sens_CI": ci(bs[:, 4], 3, "-")})
    print(f"  E5 {cname} done ({time.time() - t0:.0f}s)")
e5 = pd.DataFrame(e5)
e5.to_csv(os.path.join(RES, "b23_E5_bdhs_ruleout.csv"), index=False)
print("\n[E5b] BDHS stage-1 rule-out, 8-predictor lab-free LR")
print("(RO_sens = cases NOT ruled out / all cases):")
print(e5.round(3).to_string(index=False))
print(f"\nB23 finished in {(time.time() - t0) / 60:.1f} min."
      " Copy everything above and send it (aggregate numbers only).")
