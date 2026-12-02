# CARE-Diabetes | B17 Experiment 4: external validation in BDHS 2017-18 and 2022
# Notebook cell 43 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B17: EXTERNAL VALIDATION IN BANGLADESH (BDHS 2017-18 and BDHS 2022)
#   * Models trained on DiaBD only (same locked split, preprocessing, class weights,
#     hyper-parameters and validation-selected thresholds as the paper)
#   * Predictors available in BDHS (8): age, gender, systolic BP, diastolic BP, height,
#     weight, BMI, hypertension (told by a doctor/health worker)
#     -> "Exp-BD8"; the five-predictor models (Exp-2) are also evaluated
#   * Outcome (standard DHS definition): fasting plasma glucose >= 7.0 mmol/L
#     or currently taking medication for diabetes
#   * Eligible: biomarker respondents aged 21-80, not pregnant, with a valid glucose value
#     (BDHS 2022: fasted >= 8 hours)
#   * Survey design: weight hv005/1e6, strata hv022, clusters hv001; CIs from a
#     cluster bootstrap within strata
#   * ONLY aggregate results are printed. Data are read from /kaggle/input or /tmp.
#     Keep the BDHS dataset and this notebook PRIVATE (DHS terms of use).
# ==========================================================
import os, glob, re, zipfile, time, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier

t0 = time.time()
SEED, TARGET, EPS, B = 42, "diabetic", 1e-6, 1000
OUT = "/kaggle/working/CARE_Diabetes_v2"
TAB = os.path.join(OUT, "results", "manuscript_tables")
os.makedirs(TAB, exist_ok=True)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found - run cells B1-B3 first.")
    return hits[0]

# ---------- 1. DiaBD locked split ----------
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
            "platt": (g.params[0], g.params[1]), "test_auc": roc_auc_score(y_te, m.predict_proba(pre.transform(te[feats]))[:, 1])}

MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]
R = {exp: {m: fit(m, feats) for m in MODELS} for exp, feats in (("Exp2_5pred", EXP2), ("BD8_8pred", BD8))}
print("Exp-2 internal test ROC-AUC (paper Table 6: LR 0.647, RF 0.705, AdaBoost 0.680, XGBoost 0.678, CatBoost 0.692, "
      "LightGBM 0.687):", {m: round(R["Exp2_5pred"][m]["test_auc"], 3) for m in MODELS})
print("BD8 internal test ROC-AUC:", {m: round(R["BD8_8pred"][m]["test_auc"], 3) for m in MODELS})

# ---------- 2. BDHS cohorts ----------
TMP = "/tmp/bdhs"
os.makedirs(TMP, exist_ok=True)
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
    d = d[d["sb302"].notna()].copy()                                  # biomarker respondents (18+)
    out = pd.DataFrame({
        "age": d["hv105"].astype(float), "gender": (d["hv104"] == 1).astype(float),
        "height": clean(d["sb304d"], 9990) / 1000, "weight": clean(d["sb304c"], 9990) / 10,
        "bmi": clean(d["sbbm"], 9990) / 100,
        "systolic_bp": clean(d["sb333aa"], 990), "diastolic_bp": clean(d["sb333ab"], 990),
        "glucose_mmol": clean(d["sb335b"], 990) / 10,
        "told_ht": yesno(d["sb317b"]), "bp_checked": yesno(d["sb316"]),
        "dm_med": yesno(d["sb327a"]), "told_dm": yesno(d["sb326b"]),
        "pregnant": ((yesno(d["sb304b"]) == 1) | (yesno(d["sb3prg"]) == 1)).astype(int),
        "fasted": 1, "w": d["hv005"] / 1e6, "strata": d["hv022"], "cluster": d["hv001"], "urban": (d["hv025"] == 1).astype(int)})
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
        "w": d["hv005"] / 1e6, "strata": d["hv022"], "cluster": d["hv001"], "urban": (d["hv025"] == 1).astype(int)})
    out = out[gl.notna()].copy()                                      # biomarker respondents
    out["bmi"] = out["weight"] / out["height"] ** 2
    out["hypertensive"] = out["told_ht"]
    return out

def cohort(df, name):
    for f, (lo, hi) in {"height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}.items():
        df.loc[~df[f].between(lo, hi), f] = np.nan
    steps = [("biomarker respondents", len(df))]
    df = df[df["age"].between(21, 80)]; steps.append(("aged 21-80", len(df)))
    df = df[df["pregnant"] == 0]; steps.append(("not pregnant", len(df)))
    df = df[df["glucose_mmol"].notna()]; steps.append(("valid glucose", len(df)))
    df = df[df["fasted"] == 1]; steps.append(("fasted >= 8 h (2022 only)", len(df)))
    df = df.copy(); df[TARGET] = ((df["glucose_mmol"] >= 7.0) | (df["dm_med"] == 1)).astype(int)
    print(f"\n{name} flow: " + " -> ".join(f"{s}: {n:,}" for s, n in steps))
    w = df["w"]
    print(f"{name}: n={len(df):,}, diabetic={int(df[TARGET].sum()):,} ({100 * df[TARGET].mean():.1f}%; weighted "
          f"{100 * np.average(df[TARGET], weights=w):.1f}%), of whom on medication={int((df['dm_med'] == 1).sum())}")
    print("  missing (%):", (df[BD8].isna().mean() * 100).round(1).to_dict())
    print("  median age {:.0f}, male {:.1f}%, median BMI {:.1f}, median SBP {:.0f}, hypertension (told) {:.1f}%".format(
        df["age"].median(), 100 * df["gender"].mean(), df["bmi"].median(), df["systolic_bp"].median(), 100 * df["hypertensive"].mean()))
    return df

C = {"BDHS 2017-18": cohort(bdhs2017(), "BDHS 2017-18"), "BDHS 2022": cohort(bdhs2022(), "BDHS 2022")}

# ---------- 3. Evaluation ----------
rng = np.random.RandomState(SEED)
def cluster_boot_idx(df, B):
    groups = {}
    for (s, c), g in df.reset_index(drop=True).groupby(["strata", "cluster"]):
        groups.setdefault(s, {})[c] = g.index.values              # global row positions
    out = []
    for _ in range(B):
        ii = []
        for s, cl in groups.items():
            keys = list(cl.keys()); pick = rng.choice(len(keys), len(keys), replace=True)
            ii.extend(np.concatenate([cl[keys[k]] for k in pick]))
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

rows, sub_rows = [], []
for cname, df in C.items():
    y = df[TARGET].values; w = df["w"].values
    idx = cluster_boot_idx(df, B)
    for exp in R:
        for m in MODELS:
            r = R[exp][m]
            p = r["m"].predict_proba(r["pre"].transform(df[r["feats"]]))[:, 1]
            a, b = r["platt"]; p_cal = 1 / (1 + np.exp(-(a + b * logit(np.clip(p, EPS, 1 - EPS)))))
            pred = (p >= r["thr"]).astype(int)
            aucs = [roc_auc_score(y[i], p[i]) for i in idx if 0 < y[i].sum() < len(i)]
            waucs = [roc_auc_score(y[i], p[i], sample_weight=w[i]) for i in idx if 0 < y[i].sum() < len(i)]
            tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
            tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
            citl, slope = cal(y, p_cal)
            rows.append({"Cohort": cname, "Experiment": exp, "Model": m, "Internal_ROC_AUC": r["test_auc"],
                         "ROC_AUC": roc_auc_score(y, p), "ROC_AUC_CI": f"{np.percentile(aucs, 2.5):.3f}-{np.percentile(aucs, 97.5):.3f}",
                         "Weighted_ROC_AUC": roc_auc_score(y, p, sample_weight=w),
                         "Weighted_CI": f"{np.percentile(waucs, 2.5):.3f}-{np.percentile(waucs, 97.5):.3f}",
                         "PR_AUC": average_precision_score(y, p), "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp),
                         "NPV": tn / (tn + fn) if tn + fn else np.nan, "PPV": tp / (tp + fp) if tp + fp else np.nan,
                         "CITL_Platt": citl, "Slope_Platt": slope})
            for gname, msk in (("Women", df["gender"].values == 0), ("Men", df["gender"].values == 1),
                               ("Urban", df["urban"].values == 1), ("Rural", df["urban"].values == 0)):
                if 0 < y[msk].sum() < msk.sum():
                    sub_rows.append({"Cohort": cname, "Experiment": exp, "Model": m, "Subgroup": gname,
                                     "n": int(msk.sum()), "Diabetic": int(y[msk].sum()), "ROC_AUC": roc_auc_score(y[msk], p[msk])})
        print(f"  {cname} {exp} done ({time.time() - t0:.0f}s)")
res = pd.DataFrame(rows)
for (c, e), g in res.groupby(["Cohort", "Experiment"]):
    res.loc[g.index, "Spearman_internal_vs_external"] = spearmanr(g["Internal_ROC_AUC"], g["ROC_AUC"]).statistic
sub = pd.DataFrame(sub_rows)
res.to_csv(os.path.join(TAB, "B17_BDHS_external_validation.csv"), index=False)
sub.to_csv(os.path.join(TAB, "B17_BDHS_subgroups.csv"), index=False)

pd.set_option("display.width", 250, "display.max_columns", None, "display.max_rows", 200)
print("\nExternal validation in BDHS (aggregate results only):")
print(res.round(3).to_string(index=False))
print("\nSubgroups (ROC-AUC):")
print(sub.pivot_table(index=["Cohort", "Experiment", "Model"], columns="Subgroup", values="ROC_AUC").round(3).to_string())
print(sub.groupby(["Cohort", "Subgroup"])[["n", "Diabetic"]].first().to_string())
print(f"\nSaved: manuscript_tables/B17_BDHS_external_validation.csv, B17_BDHS_subgroups.csv ({time.time() - t0:.0f}s)")
