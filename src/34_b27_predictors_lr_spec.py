# ==========================================================
# STEP B27: PREDICTOR CHECKS, LR COLLINEARITY, TABLE 1 AND
#           FULL LR SPECIFICATION (Q1-012, Q1-033, Q1-047, Q1-034)
# RUN ORDER IN A FRESH SESSION: B1 -> B2 -> B3 -> B4 -> B27
# Uses make_preprocessor() from B3, train_one() from B4 and the
# locked split (X_tr, y_tr, X_val, y_val, X_test, y_test).
# [A] Q1-012: BMI recorded vs weight/height^2 (raw file before
#     cleaning) and coding of the hypertension variable.
# [B] Q1-012/033: LR with height + weight + BMI (as in the paper),
#     without BMI, and with BMI only. Test ROC-AUC, paired delta,
#     VIF, and exact linear SHAP (log-odds) ranking.
# [C] Q1-047: Table 1 tests recomputed, with standardised mean
#     differences (SMD).
# [D] Q1-034: LR intercepts and coefficients (standardised and on
#     the original scale), scaling and imputation values, Youden
#     thresholds, Platt a and b from out-of-fold predictions and
#     conformal rule-out thresholds, plus a worked example.
# Aggregate numbers and model parameters only.
# Runtime about 2-4 min.
# ==========================================================
import os
import glob
import time
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from scipy.special import logit, expit
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.stats.outliers_influence import variance_inflation_factor

MSG = "Run B1, B2, B3 and then B4 in this session before B27."
assert "train_one" in globals(), MSG
assert "make_preprocessor" in globals(), MSG
assert hasattr(y_tr, "values"), MSG

t0 = time.time()
SEED = 42
EPS = 1e-6
B = 1000
RES = "/kaggle/working/CARE_Diabetes_v2/results"
os.makedirs(RES, exist_ok=True)
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 200)
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp",
        "glucose", "height", "weight", "bmi", "family_diabetes",
        "hypertensive", "family_hypertension",
        "cardiovascular_disease", "stroke"]
F13 = [f for f in FULL if f != "glucose"]
F8 = ["age", "gender", "systolic_bp", "diastolic_bp",
      "height", "weight", "bmi", "hypertensive"]
F5 = ["age", "gender", "height", "weight", "bmi"]
F2 = ["glucose", "hypertensive"]
yte = y_test.values.astype(int)


def find(name):
    hits = glob.glob(f"/kaggle/working/**/{name}", recursive=True)
    hits += glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found - run B1-B3.")
    return sorted(hits)[0]


# ===================== [A] BMI and hypertension =====================
raw = pd.read_csv(find("diabd_clean.csv"))
print(f"[A] Raw DiaBD file before plausibility cleaning: n={len(raw):,}")
h, w, b = raw["height"], raw["weight"], raw["bmi"]
lim_h = h.between(1.20, 2.20)
lim_w = w.between(25, 250)
lim_b = b.between(10, 80)
calc = w / h ** 2
both = b.notna() & h.notna() & w.notna()
diff = (calc - b).abs()
print(f"  recorded BMI missing: {int(b.isna().sum())}")
print(f"  recorded BMI outside 10-80: {int((b.notna() & ~lim_b).sum())}")
ok = both & lim_b & lim_h & lim_w
print(f"  with plausible height, weight and BMI: {int(ok.sum()):,}")
for cut in (0.1, 0.5, 1.0, 2.0, 5.0):
    print(f"  |recorded BMI - weight/height^2| > {cut}:"
          f" {int((ok & (diff > cut)).sum())}")
print("  absolute difference among plausible records: median"
      f" {diff[ok].median():.3f}, 99th percentile"
      f" {diff[ok].quantile(0.99):.3f}, max {diff[ok].max():.2f}")
# cleaned data actually used in the paper (CSV files from B3)
cl = pd.concat([pd.read_csv(find(f)) for f in
                ("diabd_train.csv", "diabd_validation.csv",
                 "diabd_test.csv")], ignore_index=True)
d2 = (cl["weight"] / cl["height"] ** 2 - cl["bmi"]).abs()
print("  after cleaning (data used in all analyses): max |BMI -"
      f" weight/height^2| = {d2.max():.3f},"
      f" n > 1 = {int((d2 > 1).sum())}, BMI missing ="
      f" {int(cl['bmi'].isna().sum())}")
print("  hypertension variable, raw values (count):")
print("  " + raw["hypertensive"].value_counts(dropna=False)
      .to_string().replace("\n", "\n  "))
print("  hypertension by systolic/diastolic BP (cleaned data):")
bp_high = (cl["systolic_bp"] >= 140) | (cl["diastolic_bp"] >= 90)
print("  " + pd.crosstab(cl["hypertensive"], bp_high,
                         rownames=["hypertensive"],
                         colnames=["SBP>=140 or DBP>=90"])
      .to_string().replace("\n", "\n  "))

# ===================== [B] collinearity sensitivity =====================
rng = np.random.RandomState(SEED)
BOOT = [rng.randint(0, len(yte), len(yte)) for _ in range(B)]


def ci(x, d=3):
    return (f"{np.percentile(x, 2.5):.{d}f} to"
            f" {np.percentile(x, 97.5):.{d}f}")


def linear_shap(r, feats, X_bg, X_ev):
    """Exact interventional SHAP of LR on the log-odds scale."""
    pre = r["pre"]
    names = list(pre.get_feature_names_out())
    zb = pre.transform(X_bg[feats])
    ze = pre.transform(X_ev[feats])
    coef = r["model"].coef_[0]
    phi = (ze - zb.mean(axis=0)) * coef
    s = pd.Series(np.abs(phi).mean(axis=0), index=names)
    return s.sort_values(ascending=False)


VARIANTS = {"height + weight + BMI (paper)": None,
            "height + weight, no BMI": ["bmi"],
            "BMI only, no height or weight": ["height", "weight"]}
rows = []
shap_rows = []
for sname, feats in (("14 predictors", FULL), ("13 lab-free", F13),
                     ("5 predictors", F5)):
    base_p = None
    for vname, drop in VARIANTS.items():
        f = [x for x in feats if not drop or x not in drop]
        r = train_one("Logistic_Regression", f, X_tr, y_tr, X_val,
                      y_val, "B27_tmp", save=False, verbose=False)
        p = r["predict"](r["pre"].transform(X_test[f]))
        a = roc_auc_score(yte, p)
        ba = np.array([roc_auc_score(yte[i], p[i]) for i in BOOT])
        if base_p is None:
            base_p = p
            base_b = ba
            dl, dci = 0.0, ""
        else:
            dl = a - roc_auc_score(yte, base_p)
            dci = ci(ba - base_b)
        rows.append({"Predictor set": sname, "Variant": vname,
                     "n_predictors": len(f), "Test_ROC_AUC": a,
                     "AUC_CI": ci(ba), "Delta_vs_paper": dl,
                     "Delta_CI": dci})
        sh = linear_shap(r, f, X_tr, X_test)
        top = ", ".join(f"{k} {v:.2f}" for k, v in sh.head(5).items())
        shap_rows.append({"Predictor set": sname, "Variant": vname,
                          "Top 5 mean |SHAP| (log-odds)": top})
res_b = pd.DataFrame(rows)
print("\n[B1] LR test ROC-AUC by handling of height, weight and BMI"
      " (paired bootstrap delta vs the paper's LR):")
print(res_b.round(3).to_string(index=False))
print("\n[B2] Exact linear SHAP of LR, mean |SHAP| on the test set:")
print(pd.DataFrame(shap_rows).to_string(index=False))
# variance inflation factors in the training subset (full LR design)
pre_f = make_preprocessor(FULL).fit(X_tr[FULL])
Z = pd.DataFrame(pre_f.transform(X_tr[FULL]),
                 columns=pre_f.get_feature_names_out())
Zc = sm.add_constant(Z.astype(float), has_constant="add")
vif = {c: variance_inflation_factor(Zc.values, i)
       for i, c in enumerate(Zc.columns) if c != "const"}
vif = pd.Series(vif).sort_values(ascending=False)
print("\n[B3] Variance inflation factors (14-predictor design,"
      " training subset):")
print(vif.round(1).to_string())
Z2 = Z.drop(columns=["height", "weight"])
Zc2 = sm.add_constant(Z2.astype(float), has_constant="add")
v2 = {c: variance_inflation_factor(Zc2.values, i)
      for i, c in enumerate(Zc2.columns) if c != "const"}
print("  max VIF with BMI only:", round(max(v2.values()), 2))
res_b.to_csv(os.path.join(RES, "b27_lr_collinearity.csv"), index=False)

# ===================== [C] Table 1 tests and SMD =====================
y_all = cl["diabetic"].values.astype(int)
CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose",
        "height", "weight", "bmi"]
BIN = ["gender", "hypertensive", "family_diabetes",
       "family_hypertension", "cardiovascular_disease", "stroke"]
t1 = []
for c in CONT:
    a0 = cl.loc[y_all == 0, c].dropna()
    a1 = cl.loc[y_all == 1, c].dropna()
    u, p = stats.mannwhitneyu(a1, a0, alternative="two-sided")
    smd = (a1.mean() - a0.mean()) / np.sqrt((a1.var() + a0.var()) / 2)
    t1.append({"Variable": c,
               "Non-diabetic median [IQR]":
               f"{a0.median():.3f} [{a0.quantile(.25):.3f}-"
               f"{a0.quantile(.75):.3f}]",
               "Diabetic median [IQR]":
               f"{a1.median():.3f} [{a1.quantile(.25):.3f}-"
               f"{a1.quantile(.75):.3f}]",
               "Mean non-diab": a0.mean(), "Mean diab": a1.mean(),
               "U": u, "P(diab > non-diab)": u / (len(a0) * len(a1)),
               "p": p, "SMD": smd})
for c in BIN:
    p0 = (cl.loc[y_all == 0, c] == 1).mean()
    p1 = (cl.loc[y_all == 1, c] == 1).mean()
    tab = pd.crosstab(cl[c], y_all)
    p = stats.chi2_contingency(tab)[1]
    smd = (p1 - p0) / np.sqrt((p1 * (1 - p1) + p0 * (1 - p0)) / 2)
    t1.append({"Variable": c, "Non-diabetic median [IQR]": f"{p0:.3f}",
               "Diabetic median [IQR]": f"{p1:.3f}", "p": p,
               "SMD": smd})
t1 = pd.DataFrame(t1)
print("\n[C] Table 1 recomputed (all 5,288 after cleaning),"
      " Mann-Whitney U / chi-square and SMD:")
print(t1.round(4).to_string(index=False))
hgt = cl["height"].dropna()
print("  height: distinct values", hgt.nunique(),
      "| share of values with 2 decimals",
      round(float((np.round(hgt, 2) == hgt).mean()), 3))
t1.to_csv(os.path.join(RES, "b27_table1_smd.csv"), index=False)

# ===================== [D] LR specification =====================
X_dev = pd.concat([X_tr, X_val])
y_dev = np.concatenate([y_tr.values, y_val.values]).astype(int)


def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))


def q_std(s, a):
    k = int(np.ceil((len(s) + 1) * (1 - a)))
    return 1.0 if k > len(s) else float(np.sort(s)[k - 1])


def fit_lr(Xa, ya):
    return LogisticRegression(C=1.0, class_weight="balanced",
                              max_iter=5000,
                              random_state=SEED).fit(Xa, ya)


def coef_table(model, pre, feats, label):
    names = list(pre.get_feature_names_out())
    cont = pre.named_transformers_["cont"] \
        if "cont" in pre.named_transformers_ else None
    binr = pre.named_transformers_["bin"] \
        if "bin" in pre.named_transformers_ else None
    stat = {}
    if cont is not None:
        c_names = [n for n in names if n in cont.feature_names_in_]
        imp = cont.named_steps["imp"].statistics_
        sc = cont.named_steps["sc"]
        for n, m_, mu, sd in zip(c_names, imp, sc.mean_, sc.scale_):
            stat[n] = (m_, mu, sd)
    if binr is not None:
        b_names = [n for n in names if n in binr.feature_names_in_]
        for n, m_ in zip(b_names, binr.statistics_):
            stat[n] = (m_, 0.0, 1.0)
    b0 = float(model.intercept_[0])
    coef = model.coef_[0]
    out = []
    raw0 = b0
    for n, bj in zip(names, coef):
        m_, mu, sd = stat[n]
        raw0 -= bj * mu / sd
        out.append({"Model": label, "Term": n, "Impute": m_,
                    "Mean": mu, "SD": sd, "Coef_std": bj,
                    "Coef_original": bj / sd})
    out.insert(0, {"Model": label, "Term": "Intercept", "Impute": np.nan,
                   "Mean": np.nan, "SD": np.nan, "Coef_std": b0,
                   "Coef_original": raw0})
    return out


spec = []
summ = []
# panel A: models as evaluated in Table 2, ablation and external
for label, feats in (("A 14 predictors", FULL),
                     ("A 13 lab-free", F13),
                     ("A 8 predictors (BDHS)", F8),
                     ("A 5 predictors (NHANES, BDHS)", F5),
                     ("A glucose + hypertension", F2)):
    r = train_one("Logistic_Regression", feats, X_tr, y_tr, X_val,
                  y_val, "B27_tmp", save=False, verbose=False)
    spec += coef_table(r["model"], r["pre"], feats, label)
    p = r["predict"](r["pre"].transform(X_test[feats]))
    summ.append({"Model": label, "Fitted on": "training subset",
                 "Test_ROC_AUC": roc_auc_score(yte, p),
                 "Youden_threshold_validation": r["threshold"]})
# panel B: final models of the out-of-fold scheme (refitted on dev)
FINAL = {}
for label, feats in (("B 14 predictors (final)", FULL),
                     ("B 13 lab-free (final, stage 1)", F13)):
    oof = np.zeros(len(y_dev))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for fi, ho in skf.split(X_dev, y_dev):
        a, _ = train_test_split(fi, test_size=0.15, random_state=SEED,
                                stratify=y_dev[fi])
        pre = make_preprocessor(feats).fit(X_dev.iloc[a][feats])
        m = fit_lr(pre.transform(X_dev.iloc[a][feats]), y_dev[a])
        oof[ho] = m.predict_proba(pre.transform(X_dev.iloc[ho][feats]))[:, 1]
    lo = logit(np.clip(oof, EPS, 1 - EPS))
    g = sm.GLM(y_dev, sm.add_constant(lo),
               family=sm.families.Binomial()).fit()
    pa, pb = float(g.params[0]), float(g.params[1])
    pre = make_preprocessor(feats).fit(X_dev[feats])
    m = fit_lr(pre.transform(X_dev[feats]), y_dev)
    FINAL[label] = (m, pre, feats, pa, pb)
    spec += coef_table(m, pre, feats, label)
    p = m.predict_proba(pre.transform(X_test[feats]))[:, 1]
    q0_10 = q_std(oof[y_dev == 0], 0.10)
    q1_10 = q_std(1 - oof[y_dev == 1], 0.10)
    q0_05 = q_std(oof[y_dev == 0], 0.05)
    q1_05 = q_std(1 - oof[y_dev == 1], 0.05)
    summ.append({"Model": label, "Fitted on": "development set",
                 "Test_ROC_AUC": roc_auc_score(yte, p),
                 "Youden_threshold_OOF": youden(y_dev, oof),
                 "Platt_a": pa, "Platt_b": pb,
                 "Rule_out_threshold_a010": min(q0_10, 1 - q1_10),
                 "Rule_out_threshold_a005": min(q0_05, 1 - q1_05)})
spec = pd.DataFrame(spec)
summ = pd.DataFrame(summ)
spec.to_csv(os.path.join(RES, "b27_lr_specification.csv"), index=False)
summ.to_csv(os.path.join(RES, "b27_lr_thresholds_platt.csv"), index=False)
print("\n[D1] LR thresholds, Platt parameters and test ROC-AUC:")
print(summ.round(4).to_string(index=False))
print("\n[D2] LR coefficients: standardised (Coef_std) and per original"
      " unit (Coef_original), with imputation value, mean and SD:")
print(spec.round(5).to_string(index=False))

# worked example for one hypothetical participant
ex = pd.DataFrame([{"age": 50, "gender": 0, "pulse_rate": 78,
                    "systolic_bp": 140, "diastolic_bp": 90,
                    "glucose": 9.0, "height": 1.55, "weight": 60.0,
                    "bmi": 60.0 / 1.55 ** 2, "family_diabetes": 0,
                    "hypertensive": 1, "family_hypertension": 0,
                    "cardiovascular_disease": 0, "stroke": 0}])
print("\n[D3] Worked example: woman, 50 years, pulse 78, BP 140/90,"
      " glucose 9.0 mmol/L, 1.55 m, 60 kg, BMI 24.97, hypertension,"
      " no other history")
for label, (m, pre, feats, pa, pb) in FINAL.items():
    z = pre.transform(ex[feats])
    lp = float(m.intercept_[0] + z[0] @ m.coef_[0])
    p_raw = expit(lp)
    p_cal = expit(pa + pb * logit(np.clip(p_raw, EPS, 1 - EPS)))
    print(f"  {label}: linear predictor {lp:.4f}, model probability"
          f" {p_raw:.4f}, Platt-recalibrated risk {p_cal:.4f}")
print(f"\nB27 finished in {(time.time() - t0) / 60:.1f} min."
      " Copy everything above and send it (aggregate numbers only).")
