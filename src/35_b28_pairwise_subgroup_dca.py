# ==========================================================
# STEP B28: PAIRWISE COMPARISONS, SUBGROUP DIFFERENCES AND
#           DECISION CURVES (Q1-018, Q1-016, Q1-036, Q1-021)
# RUN ORDER IN A FRESH SESSION: B1 -> B2 -> B3 -> B4 -> B28
# Uses train_one() and make_preprocessor() from B3/B4 and the locked
# split. NHANES xpt files are needed for part [D2].
# [A] Q1-018/016: paired bootstrap delta ROC-AUC and delta MCC
#     with 95% CI (2,000 resamples), DeLong p, Holm over the 15
#     pairs of the six non-recurrent models (main text) and over
#     all 28 pairs (supplement), minimum detectable difference.
# [B] Q1-036: bootstrap 95% CIs of between-subgroup differences
#     in ROC-AUC, TPR and FPR (1,000 resamples within each group).
# [C] Q1-021: decision curves on the DiaBD test set with the
#     out-of-fold Platt recalibration (main scheme, as in B21).
# [D] Q1-021: decision curves on the NHANES evaluation set after
#     logistic recalibration on the updating set (M2, as in B11).
# Thresholds 2, 5, 10, 15, 20 and 30%. Aggregate numbers only.
# Runtime about 15-25 min (recurrent models on CPU).
# ==========================================================
import os
import glob
import time
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logit, expit
from scipy.stats import norm
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score, matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier
import tensorflow as tf

MSG = "Run B1, B2, B3 and then B4 in this session before B28."
assert "train_one" in globals(), MSG
assert "make_preprocessor" in globals(), MSG
assert hasattr(y_tr, "values"), MSG

t0 = time.time()
SEED = 42
EPS = 1e-6
RES = "/kaggle/working/CARE_Diabetes_v2/results"
os.makedirs(RES, exist_ok=True)
pd.set_option("display.width", 240)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 300)
NAMES = ["Logistic_Regression", "Random_Forest", "AdaBoost", "XGBoost",
         "CatBoost", "LightGBM", "LSTM", "BiLSTM"]
SHORT = dict(zip(NAMES, ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost",
                         "LightGBM", "LSTM", "BiLSTM"]))
SIX = NAMES[:6]
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp",
        "glucose", "height", "weight", "bmi", "family_diabetes",
        "hypertensive", "family_hypertension",
        "cardiovascular_disease", "stroke"]
F5 = ["age", "gender", "height", "weight", "bmi"]
yte = y_test.values.astype(int)
THS = np.array([0.02, 0.05, 0.10, 0.15, 0.20, 0.30])

# ---------- Experiment 1 models (as in Table 2) ----------
P, THR = {}, {}
for m in NAMES:
    r = train_one(m, FULL, X_tr, y_tr, X_val, y_val, "B28_tmp",
                  save=False, verbose=False)
    P[m] = np.asarray(r["predict"](r["pre"].transform(X_test[FULL])))
    THR[m] = r["threshold"]
print("Test ROC-AUC (should equal Table 2):",
      {SHORT[m]: round(roc_auc_score(yte, P[m]), 3) for m in NAMES},
      f"({time.time() - t0:.0f}s)")
C = {m: (P[m] >= THR[m]).astype(int) for m in NAMES}


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r_, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r_) * p[i]))
        adj[i] = run
    return adj


def delong(y, p1, p2):
    """Two-sided DeLong test for two correlated ROC-AUCs."""
    pos, neg = p1[y == 1], p1[y == 0]
    pos2, neg2 = p2[y == 1], p2[y == 0]
    m, n = len(pos), len(neg)

    def comps(a, b):
        v10 = np.array([(np.sum(x > b) + 0.5 * np.sum(x == b)) / n
                        for x in a])
        v01 = np.array([(np.sum(a > x) + 0.5 * np.sum(a == x)) / m
                        for x in b])
        return v10, v01
    v10a, v01a = comps(pos, neg)
    v10b, v01b = comps(pos2, neg2)
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    s = s10 / m + s01 / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    d = v10a.mean() - v10b.mean()
    z = d / np.sqrt(var) if var > 0 else 0.0
    return d, 2 * norm.sf(abs(z))


# =================== [A] pairwise comparisons ===================
rng = np.random.RandomState(SEED)
BOOT = [rng.randint(0, len(yte), len(yte)) for _ in range(2000)]
BA = {m: np.array([roc_auc_score(yte[i], P[m][i]) for i in BOOT])
      for m in NAMES}
BM = {m: np.array([matthews_corrcoef(yte[i], C[m][i]) for i in BOOT])
      for m in NAMES}
print(f"  bootstrap done ({time.time() - t0:.0f}s)")
pairs = [(a, b) for i, a in enumerate(NAMES) for b in NAMES[i + 1:]]
rows = []
for a, b in pairs:
    d, p = delong(yte, P[a], P[b])
    db = BA[a] - BA[b]
    dm = matthews_corrcoef(yte, C[a]) - matthews_corrcoef(yte, C[b])
    dmb = BM[a] - BM[b]
    rows.append({"Model_A": SHORT[a], "Model_B": SHORT[b],
                 "Delta_AUC": d, "AUC_CI_low": np.percentile(db, 2.5),
                 "AUC_CI_high": np.percentile(db, 97.5),
                 "SE_boot": db.std(ddof=1), "DeLong_p": p,
                 "Delta_MCC": dm, "MCC_CI_low": np.percentile(dmb, 2.5),
                 "MCC_CI_high": np.percentile(dmb, 97.5),
                 "Both_non_recurrent": a in SIX and b in SIX})
pw = pd.DataFrame(rows)
pw["Holm_p_28"] = holm(pw["DeLong_p"])
pw["Holm_p_15"] = np.nan
six = pw["Both_non_recurrent"].values
pw.loc[six, "Holm_p_15"] = holm(pw.loc[six, "DeLong_p"])
pw["CI_within_0.02"] = ((pw["AUC_CI_low"] > -0.02)
                        & (pw["AUC_CI_high"] < 0.02))
se15 = pw.loc[six, "SE_boot"]
mdd = (norm.ppf(0.975) + norm.ppf(0.80)) * se15
print("\n[A] Pairwise comparisons (Delta = A - B), paired bootstrap"
      " 95% CI, DeLong p, Holm over 15 and over 28 pairs:")
print(pw.drop(columns=["Both_non_recurrent"]).round(3)
      .to_string(index=False))
print(f"  Minimum detectable delta ROC-AUC (80% power, two-sided 0.05)"
      f" among the 15 pairs: median {mdd.median():.3f},"
      f" range {mdd.min():.3f}-{mdd.max():.3f}")
print("  15 pairs with 95% CI inside +/-0.02:",
      int(pw.loc[six, "CI_within_0.02"].sum()))
pw.to_csv(os.path.join(RES, "b28_pairwise.csv"), index=False)

# =================== [B] subgroup differences ===================
Xt = X_test.reset_index(drop=True)
bmi = Xt["bmi"]  # missing BMI (n = 3) excluded, as in Table S20
GROUPS = {"Women": Xt["gender"] == 0, "Men": Xt["gender"] == 1,
          "21-39 y": Xt["age"].between(21, 39),
          "40-59 y": Xt["age"].between(40, 59),
          "60-80 y": Xt["age"].between(60, 80),
          "BMI <23": bmi < 23,
          "BMI 23-27.4": (bmi >= 23) & (bmi < 27.5),
          "BMI >=27.5": bmi >= 27.5,
          "No hypertension": Xt["hypertensive"] == 0,
          "Hypertension": Xt["hypertensive"] == 1}
GROUPS = {k: v.values for k, v in GROUPS.items()}
for k, v in GROUPS.items():
    print(f"  {k}: n={int(v.sum())}, diabetic={int(yte[v].sum())}")
rngs = np.random.RandomState(SEED)
GI = {}
for k, v in GROUPS.items():
    idx = np.where(v)[0]
    GI[k] = [idx[rngs.randint(0, len(idx), len(idx))]
             for _ in range(1000)]


def rates(y, c):
    tpr = c[y == 1].mean() if (y == 1).any() else np.nan
    fpr = c[y == 0].mean() if (y == 0).any() else np.nan
    return tpr, fpr


def gstats(m, idx):
    y = yte[idx]
    a = roc_auc_score(y, P[m][idx]) if len(set(y)) == 2 else np.nan
    t, f = rates(y, C[m][idx])
    return np.array([a, t, f])


COMP = [("Men", "Women"), ("40-59 y", "21-39 y"), ("60-80 y", "21-39 y"),
        ("60-80 y", "40-59 y"), ("BMI 23-27.4", "BMI <23"),
        ("BMI >=27.5", "BMI <23"), ("Hypertension", "No hypertension")]
sub = []
for m in NAMES:
    BG = {k: np.array([gstats(m, i) for i in GI[k]]) for k in GROUPS}
    PT = {k: gstats(m, np.where(GROUPS[k])[0]) for k in GROUPS}
    for g1, g2 in COMP:
        d = BG[g1] - BG[g2]
        e = PT[g1] - PT[g2]
        row = {"Model": SHORT[m], "Comparison": f"{g1} - {g2}"}
        for j, nm in enumerate(["AUC", "TPR", "FPR"]):
            row[f"d{nm}"] = e[j]
            row[f"d{nm}_CI"] = (f"{np.nanpercentile(d[:, j], 2.5):.3f} to"
                                f" {np.nanpercentile(d[:, j], 97.5):.3f}")
        sub.append(row)
    print(f"  subgroups {SHORT[m]} done ({time.time() - t0:.0f}s)")
sub = pd.DataFrame(sub)
sub.to_csv(os.path.join(RES, "b28_subgroup_differences.csv"), index=False)
print("\n[B] Between-subgroup differences (point estimate and bootstrap"
      " 95% CI, resampling within each subgroup):")
print(sub.round(3).to_string(index=False))


# =================== [C] DCA, DiaBD, out-of-fold Platt ===================
def net_benefit(y, p, ths):
    n = len(y)
    out = []
    for t in ths:
        pr = p >= t
        tp = np.sum(pr & (y == 1))
        fp = np.sum(pr & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)


def build_rnn_oof(n, bidirectional):
    tf.keras.utils.set_random_seed(SEED)
    inp = tf.keras.Input(shape=(n, 1))
    rnn = tf.keras.layers.LSTM(32)
    x = tf.keras.layers.Bidirectional(rnn)(inp) if bidirectional \
        else rnn(inp)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(16, activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    mdl = tf.keras.Model(inp, out)
    mdl.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                loss="binary_crossentropy",
                metrics=[tf.keras.metrics.AUC(curve="ROC",
                                              name="roc_auc")])
    return mdl


def fit_model(name, X, y, Xe=None, ye=None, n_iter=None):
    """Same specification as B21 (out-of-fold scheme)."""
    es = Xe is not None
    spw = float((y == 0).sum() / (y == 1).sum())
    if name == "Logistic_Regression":
        m = LogisticRegression(C=1.0, class_weight="balanced",
                               max_iter=5000, solver="lbfgs",
                               random_state=SEED).fit(X, y)
        return (lambda A: m.predict_proba(A)[:, 1]), None
    if name == "Random_Forest":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2,
                                   class_weight="balanced", n_jobs=-1,
                                   random_state=SEED).fit(X, y)
        return (lambda A: m.predict_proba(A)[:, 1]), None
    if name == "AdaBoost":
        m = AdaBoostClassifier(n_estimators=300, learning_rate=0.5,
                               random_state=SEED)
        m.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        return (lambda A: m.predict_proba(A)[:, 1]), None
    if name == "XGBoost":
        m = XGBClassifier(n_estimators=2000 if es else n_iter,
                          learning_rate=0.03, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, min_child_weight=1,
                          reg_lambda=1.0, scale_pos_weight=spw,
                          eval_metric="logloss",
                          early_stopping_rounds=100 if es else None,
                          random_state=SEED, n_jobs=-1)
        if es:
            m.fit(X, y, eval_set=[(Xe, ye)], verbose=False)
            bn = m.best_iteration + 1
        else:
            m.fit(X, y, verbose=False)
            bn = n_iter
        return (lambda A: m.predict_proba(A)[:, 1]), bn
    if name == "CatBoost":
        m = CatBoostClassifier(iterations=2000 if es else n_iter,
                               learning_rate=0.03, depth=4,
                               auto_class_weights="Balanced",
                               eval_metric="Logloss",
                               early_stopping_rounds=100 if es else None,
                               use_best_model=es, random_seed=SEED,
                               verbose=0, allow_writing_files=False)
        if es:
            m.fit(X, y, eval_set=(Xe, ye))
            bn = m.get_best_iteration() + 1
        else:
            m.fit(X, y)
            bn = n_iter
        return (lambda A: m.predict_proba(A)[:, 1]), bn
    if name == "LightGBM":
        m = LGBMClassifier(n_estimators=2000 if es else n_iter,
                           learning_rate=0.03, num_leaves=15,
                           min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8,
                           class_weight="balanced", random_state=SEED,
                           n_jobs=-1, verbose=-1)
        if es:
            m.fit(X, y, eval_set=[(Xe, ye)],
                  callbacks=[lgb_es(100, verbose=False)])
            bn = m.best_iteration_
        else:
            m.fit(X, y)
            bn = n_iter
        return (lambda A: m.predict_proba(A)[:, 1]), bn
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    cw = {0: float(cw[0]), 1: float(cw[1])}
    with tf.device("/CPU:0"):
        m = build_rnn_oof(X.shape[1], name == "BiLSTM")
        if es:
            cb = [tf.keras.callbacks.EarlyStopping(
                monitor="val_roc_auc", mode="max", patience=30,
                restore_best_weights=True)]
            h = m.fit(X[..., None], y, validation_data=(Xe[..., None], ye),
                      epochs=300, batch_size=64, class_weight=cw,
                      callbacks=cb, verbose=0, shuffle=True)
            bn = int(np.argmax(h.history["val_roc_auc"]) + 1)
        else:
            m.fit(X[..., None], y, epochs=n_iter, batch_size=64,
                  class_weight=cw, verbose=0, shuffle=True)
            bn = n_iter
    return (lambda A: m.predict(A[..., None], verbose=0).ravel()), bn


X_dev = pd.concat([X_tr, X_val])
y_dev = np.concatenate([y_tr.values, y_val.values]).astype(int)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
REC = {}
for m in NAMES:
    oof = np.zeros(len(y_dev))
    best = []
    for fi, ho in skf.split(X_dev, y_dev):
        d_fit, y_fit = X_dev.iloc[fi], y_dev[fi]
        a, b = train_test_split(np.arange(len(fi)), test_size=0.15,
                                random_state=SEED, stratify=y_fit)
        pre = make_preprocessor(FULL).fit(d_fit.iloc[a][FULL])
        f, bn = fit_model(m, pre.transform(d_fit.iloc[a][FULL]), y_fit[a],
                          pre.transform(d_fit.iloc[b][FULL]), y_fit[b])
        oof[ho] = f(pre.transform(X_dev.iloc[ho][FULL]))
        if bn is not None:
            best.append(bn)
    nb = int(np.median(best)) if best else None
    pre = make_preprocessor(FULL).fit(X_dev[FULL])
    f, _ = fit_model(m, pre.transform(X_dev[FULL]), y_dev, n_iter=nb)
    pt = f(pre.transform(X_test[FULL]))
    g = sm.GLM(y_dev, sm.add_constant(logit(np.clip(oof, EPS, 1 - EPS))),
               family=sm.families.Binomial()).fit()
    REC[m] = expit(g.params[0]
                   + g.params[1] * logit(np.clip(pt, EPS, 1 - EPS)))
    print(f"  OOF {SHORT[m]}: test ROC-AUC {roc_auc_score(yte, pt):.3f}"
          f" (should equal B21) ({time.time() - t0:.0f}s)")


def dca_table(y, PP, label):
    prev = y.mean()
    rows = []
    for m in NAMES:
        nb = net_benefit(y, PP[m], THS)
        rows.append({"Setting": label, "Model": SHORT[m],
                     **{f"{t:.0%}": v for t, v in zip(THS, nb)}})
    rows.append({"Setting": label, "Model": "Treat all",
                 **{f"{t:.0%}": prev - (1 - prev) * t / (1 - t)
                    for t in THS}})
    return pd.DataFrame(rows)


dca1 = dca_table(yte, REC, "DiaBD test, OOF Platt")

# =================== [D] DCA, NHANES M2 ===================
def find(name):
    hits = glob.glob(f"/kaggle/working/**/{name}", recursive=True)
    hits += glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found - add the input.")
    return sorted(hits)[0]


def xpt(code, cols):
    d = pd.read_sas(find(f"{code}.xpt"), format="xport")
    d.columns = d.columns.str.upper()
    return d[[c for c in cols if c in d.columns]]


ext = xpt("DEMO_L", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG"])
for code, cols in {"BMX_L": ["SEQN", "BMXHT", "BMXWT", "BMXBMI"],
                   "GHB_L": ["SEQN", "LBXGH"],
                   "GLU_L": ["SEQN", "LBXGLU"],
                   "DIQ_L": ["SEQN", "DIQ010", "DIQ050", "DIQ070"]}.items():
    ext = ext.merge(xpt(code, cols), on="SEQN", how="left")
ext = ext[ext["RIDAGEYR"].between(21, 80) & (ext["RIDEXPRG"] != 1)].copy()
sex = ext["RIAGENDR"]
nh = pd.DataFrame({
    "age": ext["RIDAGEYR"].values,
    "gender": np.where(sex == 1, 1, np.where(sex == 2, 0, np.nan)),
    "height": ext["BMXHT"].values / 100.0,
    "weight": ext["BMXWT"].values, "bmi": ext["BMXBMI"].values,
    "HbA1c": ext["LBXGH"].values, "FPG": ext["LBXGLU"].values,
    "DIQ010": ext["DIQ010"].values, "DIQ050": ext["DIQ050"].values,
    "DIQ070": ext["DIQ070"].values})
LIM = {"height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for f_, (lo, hi) in LIM.items():
    nh.loc[~nh[f_].between(lo, hi), f_] = np.nan
bc = nh["weight"] / nh["height"] ** 2
fill = nh["bmi"].isna() & bc.between(10, 80)
nh.loc[fill, "bmi"] = bc[fill]
ans = (nh["DIQ010"].isin([1, 2, 3]) | (nh["DIQ050"] == 1)
       | (nh["DIQ070"] == 1))
nh = nh[nh["HbA1c"].notna() & ans].reset_index(drop=True)
told = ((nh["DIQ010"] == 1) | (nh["DIQ050"] == 1)
        | (nh["DIQ070"] == 1))
nh["y"] = (told | (nh["HbA1c"] >= 6.5) | (nh["FPG"] >= 126)).astype(int)
upd, evl = train_test_split(nh, test_size=0.70, random_state=SEED,
                            stratify=nh["y"])
y_u = upd["y"].values
y_e = evl["y"].values
print(f"NHANES updating n={len(upd):,}, evaluation n={len(evl):,}"
      f" ({int(y_e.sum())} diabetic, paper 3,978 / 773)")
PE = {}
for m in NAMES:
    r = train_one(m, F5, X_tr, y_tr, X_val, y_val, "B28_tmp",
                  save=False, verbose=False)
    pu = np.clip(r["predict"](r["pre"].transform(upd[F5])), EPS, 1 - EPS)
    pe = np.clip(r["predict"](r["pre"].transform(evl[F5])), EPS, 1 - EPS)
    g2 = sm.GLM(y_u, sm.add_constant(logit(pu)),
                family=sm.families.Binomial()).fit()
    PE[m] = expit(g2.params[0] + g2.params[1] * logit(pe))
dca2 = dca_table(y_e, PE, "NHANES evaluation, M2")
dca = pd.concat([dca1, dca2], ignore_index=True)
dca.to_csv(os.path.join(RES, "b28_dca.csv"), index=False)
print("\n[C, D] Net benefit at threshold probabilities (treat none = 0):")
print(dca.round(4).to_string(index=False))
print(f"\nB28 finished in {(time.time() - t0) / 60:.1f} min."
      " Copy everything above and send it (aggregate numbers only).")
