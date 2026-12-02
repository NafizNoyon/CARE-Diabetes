# ==========================================================
# STEP B20: STANDARD CONFORMAL QUANTILE (Q1-023) + OUT-OF-FOLD POST-PROCESSING (Q1-015, E3)
#   Part 1  Original scheme (validation subset, 41 events) with the STANDARD split-conformal
#           threshold: q_c = k-th smallest score, k = ceil((n_c + 1)(1 - alpha)); q_c = 1 if k > n_c.
#           Regenerates Table S21 (conformal), Table 5 (two-stage) and Table S22 (cross-fitting).
#   Part 2  Out-of-fold (OOF) scheme: stratified 5-fold CV over the whole development set
#           (n = 4,230, 274 events). In each fold: preprocessing fitted on the fold's training part,
#           early stopping on a stratified 15% inner split of it, predictions for the held-out fold.
#           Platt scaling, the Youden threshold, the Mondrian quantiles and the two-stage rule-out
#           threshold are then estimated on the OOF predictions. Final models are refitted on the full
#           development set (boosting: median best iteration across folds) and applied ONCE to the
#           locked test set.
#   Six non-recurrent models (LSTM/BiLSTM are included in Part 1 only if their saved predictions exist).
#   Output = aggregate numbers only.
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
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier

t0 = time.time()
SEED, TARGET, EPS, B = 42, "diabetic", 1e-6, 1000
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)

def find(name, required=True):
    hits = sorted(glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits and required:
        raise FileNotFoundError(f"{name} not found - run cells B1-B3 first (they save the locked split).")
    return hits[0] if hits else None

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
assert (len(te), y_te.sum(), len(va), y_va.sum(), len(tr), y_tr.sum()) == (1058, 68, 635, 41, 3595, 233), "Not the locked split"
dev = pd.concat([tr, va], ignore_index=True); y_dev = dev[TARGET].values.astype(int)
MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]

# ---------- helpers ----------
def make_pre(feats):
    c = [f for f in feats if f in CONT]; b = [f for f in feats if f in BIN]
    return ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c),
                              ("b", SimpleImputer(strategy="most_frequent"), b)], remainder="drop")

def fit_model(name, X, y, Xe=None, ye=None, n_iter=None):
    """Returns (model, best_n). Early stopping on (Xe, ye) if given, else a fixed n_iter for boosting."""
    spw = float((y == 0).sum() / (y == 1).sum())
    if name == "LR":
        return LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(X, y), None
    if name == "RF":
        return RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                      random_state=SEED).fit(X, y), None
    if name == "AdaBoost":
        return AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=SEED).fit(
            X, y, sample_weight=compute_sample_weight("balanced", y)), None
    es = Xe is not None
    if name == "XGBoost":
        m = XGBClassifier(n_estimators=2000 if es else n_iter, learning_rate=0.03, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0, scale_pos_weight=spw,
                          eval_metric="logloss", early_stopping_rounds=100 if es else None, random_state=SEED, n_jobs=-1)
        m.fit(X, y, eval_set=[(Xe, ye)], verbose=False) if es else m.fit(X, y, verbose=False)
        return m, (m.best_iteration + 1 if es else n_iter)
    if name == "CatBoost":
        m = CatBoostClassifier(iterations=2000 if es else n_iter, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100 if es else None, use_best_model=es,
                               random_seed=SEED, verbose=0, allow_writing_files=False)
        m.fit(X, y, eval_set=(Xe, ye)) if es else m.fit(X, y)
        return m, (m.get_best_iteration() + 1 if es else n_iter)
    m = LGBMClassifier(n_estimators=2000 if es else n_iter, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                       random_state=SEED, n_jobs=-1, verbose=-1)
    m.fit(X, y, eval_set=[(Xe, ye)], callbacks=[lgb_es(100, verbose=False)]) if es else m.fit(X, y)
    return m, (m.best_iteration_ if es else n_iter)

def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))

def platt_fit(p, y):
    g = sm.GLM(y, sm.add_constant(logit(np.clip(p, EPS, 1 - EPS))), family=sm.families.Binomial()).fit()
    return float(g.params[0]), float(g.params[1])
def platt_apply(ab, p):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * logit(np.clip(p, EPS, 1 - EPS)))))

def calib(y, p, n_bins=10):
    p = np.clip(p, EPS, 1 - EPS); lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1)); bins[0], bins[-1] = 0, 1
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(n_bins) if (idx == b).any())
    return brier_score_loss(y, p), ece, citl, slope

def q_standard(s, alpha):
    k = int(np.ceil((len(s) + 1) * (1 - alpha)))
    return 1.0 if k > len(s) else float(np.sort(s)[k - 1])

def mondrian(p_cal, y_cal, p_new, alpha):
    q0 = q_standard(p_cal[y_cal == 0], alpha)          # score of class 0 = p
    q1 = q_standard(1 - p_cal[y_cal == 1], alpha)      # score of class 1 = 1 - p
    return p_new <= q0, (1 - p_new) <= q1, q0, q1

def conformal_row(p_cal, y_cal, p_te, alpha):
    inc0, inc1, q0, q1 = mondrian(p_cal, y_cal, p_te, alpha)
    cover = np.where(y_te == 1, inc1, inc0); single = inc0 ^ inc1
    sing_pred = np.where(inc1 & ~inc0, 1, 0)
    return {"Coverage": cover.mean(), "Cov_diabetic": cover[y_te == 1].mean(), "Cov_nondiabetic": cover[y_te == 0].mean(),
            "Mean_set_size": (inc0.astype(int) + inc1.astype(int)).mean(), "Single_pct": 100 * single.mean(),
            "Ambiguous_pct": 100 * (inc0 & inc1).mean(), "Empty_pct": 100 * (~inc0 & ~inc1).mean(),
            "Acc_single": (sing_pred[single] == y_te[single]).mean() if single.any() else np.nan,
            "q0": q0, "q1": q1, "k_diabetic": int(np.ceil(((y_cal == 1).sum() + 1) * (1 - alpha))), "n_cal_diabetic": int((y_cal == 1).sum())}

rng = np.random.RandomState(SEED)
BOOT = [rng.randint(0, len(y_te), len(y_te)) for _ in range(B)]

def two_stage(s1_cal, s1_te, s2_te, thr2, y_cal, alphas=(0.10, 0.05)):
    """Strategies A-D on the test set; returns list of dict rows with bootstrap CIs."""
    full_pred = (s2_te >= thr2).astype(int)
    rules = {"A: test all": np.ones(len(y_te), bool)}
    lab_free_thr = youden(y_cal, s1_cal)
    rules["B: lab-free only"] = np.zeros(len(y_te), bool)
    for a in alphas:
        inc0, inc1, _, _ = mondrian(s1_cal, y_cal, s1_te, a); rules[f"C: alpha={a:.2f}"] = ~(inc0 & ~inc1)
    cand = np.sort(np.unique(s1_cal))
    t_ro = max(t for t in cand if ((s1_cal >= t) & (y_cal == 1)).sum() / (y_cal == 1).sum() >= 0.95)
    rules["D: risk threshold"] = s1_te >= t_ro
    rows = []
    for name, tested in rules.items():
        pred = (s1_te >= lab_free_thr).astype(int) if name.startswith("B") else np.where(tested, full_pred, 0)
        def stats(ii):
            y, pr, ts = y_te[ii], pred[ii], tested[ii]
            tp = ((pr == 1) & (y == 1)).sum(); fn = ((pr == 0) & (y == 1)).sum()
            tn = ((pr == 0) & (y == 0)).sum(); fp = ((pr == 1) & (y == 0)).sum()
            return [100 * (1 - ts.mean()), tp / (tp + fn), tn / (tn + fp), tn / (tn + fn) if tn + fn else np.nan,
                    tp / (tp + fp) if tp + fp else np.nan, fn]
        est = stats(np.arange(len(y_te))); bs = np.array([stats(ii) for ii in BOOT])
        lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
        r = {"Strategy": name}
        for j, k in enumerate(["Tests_avoided_pct", "Sens", "Spec", "NPV", "PPV"]):
            r[k] = est[j]; r[k + "_CI"] = f"{lo[j]:.3f}-{hi[j]:.3f}" if j else f"{lo[j]:.1f}-{hi[j]:.1f}"
        r["Missed"] = int(est[5]); rows.append(r)
    return rows

pd.set_option("display.width", 260, "display.max_columns", None, "display.max_rows", 300)

# =================== PART 1: ORIGINAL SCHEME, STANDARD QUANTILE ===================
P1 = {}
for feats, tag in ((FULL, "full"), (LABFREE, "labfree")):
    pre = make_pre(feats).fit(tr[feats]); Xtr, Xva, Xte = (pre.transform(d[feats]) for d in (tr, va, te))
    for m in (MODELS if tag == "full" else ["LR", "CatBoost"]):
        mdl, _ = fit_model(m, Xtr, y_tr, Xva, y_va)
        pv, pt = mdl.predict_proba(Xva)[:, 1], mdl.predict_proba(Xte)[:, 1]
        P1[(tag, m)] = {"val": pv, "test": pt, "thr": youden(y_va, pv)}
print("Part 1 reproduction check, test ROC-AUC (paper: LR .826 RF .854 AdaBoost .850 XGBoost .842 CatBoost .860 LightGBM .839):",
      {m: round(roc_auc_score(y_te, P1[("full", m)]["test"]), 3) for m in MODELS})

# saved recurrent-model predictions (from B4), if present in this session
pv_file, pt_file = find("exp1_validation_predictions.csv", False), find("all_models_predictions.csv", False)
if pv_file and pt_file:
    pvs, pts = pd.read_csv(pv_file), pd.read_csv(pt_file)
    for m in ("LSTM", "BiLSTM"):
        col = [c for c in pvs.columns if c.lower() == f"{m.lower()}_prob"]
        if col:
            P1[("full", m)] = {"val": pvs[col[0]].values, "test": pts[col[0]].values, "thr": np.nan}
print("Recurrent-model predictions found:", [m for m in ("LSTM", "BiLSTM") if ("full", m) in P1],
      "(run B4 in this session to include them)")

s21 = []
for a in (0.10, 0.05):
    for m in MODELS + ["LSTM", "BiLSTM"]:
        if ("full", m) in P1:
            s21.append({"alpha": a, "Model": m, **conformal_row(P1[("full", m)]["val"], y_va, P1[("full", m)]["test"], a)})
s21 = pd.DataFrame(s21)
print("\n[1a] Table S21 with the standard quantile (calibration set = validation subset, 41 diabetic / 594 non-diabetic):")
print(s21.round(3).to_string(index=False))

t5 = []
for m in ("LR", "CatBoost"):
    for r in two_stage(P1[("labfree", m)]["val"], P1[("labfree", m)]["test"], P1[("full", m)]["test"],
                       P1[("full", m)]["thr"], y_va):
        t5.append({"Model": m, **r})
t5 = pd.DataFrame(t5)
print("\n[1b] Table 5 (two-stage) with the standard quantile, original scheme:")
print(t5.round(3).to_string(index=False))

# cross-fitting halves (as B15) with the standard quantile
idx_a, idx_b = train_test_split(np.arange(len(va)), test_size=0.5, random_state=SEED, stratify=y_va)
pre = make_pre(FULL).fit(tr[FULL]); Xtr, Xva, Xte = (pre.transform(d[FULL]) for d in (tr, va, te))
s22 = []
for fold, (fi, ci) in {"fold 1 (fit A, conformal B)": (idx_a, idx_b), "fold 2 (fit B, conformal A)": (idx_b, idx_a)}.items():
    for m in MODELS:
        mdl, _ = fit_model(m, Xtr, y_tr, Xva[fi], y_va[fi])
        pv, pt = mdl.predict_proba(Xva)[:, 1], mdl.predict_proba(Xte)[:, 1]
        row = {"Fold": fold, "Model": m}
        for a in (0.10, 0.05):
            c = conformal_row(pv[ci], y_va[ci], pt, a)
            row.update({f"CovD_{a}": c["Cov_diabetic"], f"CovND_{a}": c["Cov_nondiabetic"], f"Ambig_{a}": c["Ambiguous_pct"],
                        f"k_{a}": c["k_diabetic"], "n_cal_diab": c["n_cal_diabetic"]})
        s22.append(row)
s22 = pd.DataFrame(s22)
mean22 = s22.groupby("Model", sort=False)[[c for c in s22.columns if c.startswith(("CovD", "CovND", "Ambig"))]].mean()
print("\n[1c] Cross-fitting conformal results with the standard quantile (per fold and mean of the two folds):")
print(s22.round(3).to_string(index=False)); print(mean22.round(3).to_string())
print(f"Part 1 done ({time.time() - t0:.0f}s)")

# =================== PART 2: OUT-OF-FOLD SCHEME ===================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
OOF, FINAL = {}, {}
for feats, tag in ((FULL, "full"), (LABFREE, "labfree")):
    for m in (MODELS if tag == "full" else ["LR", "CatBoost"]):
        oof = np.zeros(len(y_dev)); best = []
        for k, (fi, hi) in enumerate(skf.split(dev, y_dev)):
            d_fit = dev.iloc[fi]; y_fit = y_dev[fi]
            in_tr, in_es = train_test_split(np.arange(len(fi)), test_size=0.15, random_state=SEED, stratify=y_fit)
            pre = make_pre(feats).fit(d_fit.iloc[in_tr][feats])
            mdl, bn = fit_model(m, pre.transform(d_fit.iloc[in_tr][feats]), y_fit[in_tr],
                                pre.transform(d_fit.iloc[in_es][feats]), y_fit[in_es])
            oof[hi] = mdl.predict_proba(pre.transform(dev.iloc[hi][feats]))[:, 1]
            if bn is not None: best.append(bn)
        n_final = int(np.median(best)) if best else None
        pre = make_pre(feats).fit(dev[feats])
        mdl, _ = fit_model(m, pre.transform(dev[feats]), y_dev, n_iter=n_final)
        OOF[(tag, m)] = oof
        FINAL[(tag, m)] = {"test": mdl.predict_proba(pre.transform(te[feats]))[:, 1], "n_iter": n_final,
                           "thr": youden(y_dev, oof), "platt": platt_fit(oof, y_dev)}
    print(f"  OOF {tag} done ({time.time() - t0:.0f}s)")

rows = []
for m in MODELS:
    f = FINAL[("full", m)]; p = f["test"]; pr = (p >= f["thr"]).astype(int)
    p_rec = platt_apply(f["platt"], p)
    braw, eraw, craw, sraw = calib(y_te, p)
    brec, erec, crec, srec = calib(y_te, p_rec)
    bc = []
    for ii in BOOT:
        try: bc.append(calib(y_te[ii], p_rec[ii])[2:])
        except Exception: pass
    bc = np.array(bc)
    r = {"Model": m, "n_iter_final": f["n_iter"], "OOF_ROC_AUC": roc_auc_score(y_dev, OOF[("full", m)]),
         "Test_ROC_AUC": roc_auc_score(y_te, p), "Threshold": f["thr"],
         "Sens": pr[y_te == 1].mean(), "Spec": 1 - pr[y_te == 0].mean(), "MCC": matthews_corrcoef(y_te, pr),
         "Brier_raw": braw, "CITL_raw": craw, "Slope_raw": sraw,
         "Brier_recal": brec, "ECE_recal": erec, "CITL_recal": crec,
         "CITL_recal_CI": f"{np.percentile(bc[:, 0], 2.5):.2f}-{np.percentile(bc[:, 0], 97.5):.2f}",
         "Slope_recal": srec, "Slope_recal_CI": f"{np.percentile(bc[:, 1], 2.5):.2f}-{np.percentile(bc[:, 1], 97.5):.2f}",
         "Platt_a": f["platt"][0], "Platt_b": f["platt"][1]}
    for a in (0.10, 0.05):
        c = conformal_row(OOF[("full", m)], y_dev, p, a)
        r.update({f"Cov_{a}": c["Coverage"], f"CovD_{a}": c["Cov_diabetic"], f"CovND_{a}": c["Cov_nondiabetic"],
                  f"Ambig_{a}": c["Ambiguous_pct"], f"AccSingle_{a}": c["Acc_single"]})
    rows.append(r)
oofres = pd.DataFrame(rows)
print("\n[2a] OOF scheme on the locked test set (Platt, threshold and conformal quantiles from 4,230 OOF predictions, 274 events):")
print(oofres.round(3).to_string(index=False))

t5o = []
for m in ("LR", "CatBoost"):
    for r in two_stage(OOF[("labfree", m)], FINAL[("labfree", m)]["test"], FINAL[("full", m)]["test"],
                       FINAL[("full", m)]["thr"], y_dev):
        t5o.append({"Model": m, **r})
t5o = pd.DataFrame(t5o)
print("\n[2b] Two-stage screening under the OOF scheme:")
print("Lab-free final-model test ROC-AUC:", {m: round(roc_auc_score(y_te, FINAL[("labfree", m)]["test"]), 3) for m in ("LR", "CatBoost")})
print(t5o.round(3).to_string(index=False))

for name, df in {"b20_S21_standard_quantile": s21, "b20_T5_standard_quantile": t5, "b20_S22_standard_quantile": s22,
                 "b20_oof_scheme": oofres, "b20_T5_oof": t5o}.items():
    df.to_csv(os.path.join(RES, f"{name}.csv"), index=False)
print(f"\nB20 finished in {(time.time() - t0) / 60:.1f} min. Copy everything above and send it (aggregate numbers only).")
