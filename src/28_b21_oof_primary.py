# ==========================================================
# STEP B21: OUT-OF-FOLD SCHEME AS THE PRIMARY POST-PROCESSING (Q1-015 in full, also Q1-044 Figure 3)
#   All EIGHT models (incl. LSTM/BiLSTM). Stratified 5-fold CV over the development set
#   (4,230, 274 events): preprocessing on the fold's training part, early stopping on a stratified
#   15% inner split, predictions for the held-out fold. Final models refitted on the whole development
#   set (boosting: median best iteration; recurrent: median best epoch). Platt scaling, Youden threshold
#   and Mondrian conformal quantiles (standard k = ceil((n+1)(1-alpha))) estimated on OOF predictions.
#   Outputs: new Table 3 (calibration), Table S21 (conformal), Figure 3 (smoothed calibration curves
#   with 95% CI and distribution of predictions). Aggregate numbers only.
#   Runtime: about 10-15 min (recurrent models on CPU for reproducibility).
# ==========================================================
import os, glob, time, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.special import logit
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight, compute_class_weight
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
tf.config.experimental.enable_op_determinism()

t0 = time.time()
SEED, TARGET, EPS, B = 42, "diabetic", 1e-6, 1000
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES, FIG = os.path.join(OUT, "results"), os.path.join(OUT, "figures")
for d in (RES, FIG): os.makedirs(d, exist_ok=True)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(f"{name} not found - run cells B1-B3 first.")
    return hits[0]
tr, va, te = (pd.read_csv(find(f)) for f in ("diabd_train.csv", "diabd_validation.csv", "diabd_test.csv"))
CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi",
        "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr, va, te):
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
yte = te[TARGET].values.astype(int)
assert (len(te), yte.sum(), len(va), va[TARGET].sum(), len(tr), tr[TARGET].sum()) == (1058, 68, 635, 41, 3595, 233), "Not the locked split"
dev = pd.concat([tr, va], ignore_index=True); ydev = dev[TARGET].values.astype(int)
MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM", "LSTM", "BiLSTM"]
COLORS = dict(zip(MODELS, ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD", "#E17C05", "#7F7F7F"]))

def make_pre():
    c = [f for f in FULL if f in CONT]; b = [f for f in FULL if f in BIN]
    return ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c),
                              ("b", SimpleImputer(strategy="most_frequent"), b)], remainder="drop")

def build_rnn(n, bidirectional):
    tf.keras.utils.set_random_seed(SEED)
    inp = tf.keras.Input(shape=(n, 1)); rnn = tf.keras.layers.LSTM(32)
    x = tf.keras.layers.Bidirectional(rnn)(inp) if bidirectional else rnn(inp)
    x = tf.keras.layers.Dropout(0.2)(x); x = tf.keras.layers.Dense(16, activation="relu")(x)
    m = tf.keras.Model(inp, tf.keras.layers.Dense(1, activation="sigmoid")(x))
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(curve="ROC", name="roc_auc")])
    return m

def fit_model(name, X, y, Xe=None, ye=None, n_iter=None):
    """Returns (predict_fn, best_n). Early stopping on (Xe, ye) if given; else fixed n_iter/epochs."""
    es = Xe is not None
    spw = float((y == 0).sum() / (y == 1).sum())
    if name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(X, y); bn = None
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=SEED).fit(X, y); bn = None
    elif name == "AdaBoost":
        m = AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=SEED).fit(X, y, sample_weight=compute_sample_weight("balanced", y)); bn = None
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=2000 if es else n_iter, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1, reg_lambda=1.0, scale_pos_weight=spw, eval_metric="logloss",
                          early_stopping_rounds=100 if es else None, random_state=SEED, n_jobs=-1)
        m.fit(X, y, eval_set=[(Xe, ye)], verbose=False) if es else m.fit(X, y, verbose=False)
        bn = m.best_iteration + 1 if es else n_iter
    elif name == "CatBoost":
        m = CatBoostClassifier(iterations=2000 if es else n_iter, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100 if es else None, use_best_model=es,
                               random_seed=SEED, verbose=0, allow_writing_files=False)
        m.fit(X, y, eval_set=(Xe, ye)) if es else m.fit(X, y)
        bn = m.get_best_iteration() + 1 if es else n_iter
    elif name == "LightGBM":
        m = LGBMClassifier(n_estimators=2000 if es else n_iter, learning_rate=0.03, num_leaves=15, min_child_samples=20,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                           random_state=SEED, n_jobs=-1, verbose=-1)
        m.fit(X, y, eval_set=[(Xe, ye)], callbacks=[lgb_es(100, verbose=False)]) if es else m.fit(X, y)
        bn = m.best_iteration_ if es else n_iter
    else:
        cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y); cw = {0: float(cw[0]), 1: float(cw[1])}
        with tf.device("/CPU:0"):
            m = build_rnn(X.shape[1], name == "BiLSTM")
            if es:
                cb = [tf.keras.callbacks.EarlyStopping(monitor="val_roc_auc", mode="max", patience=30, restore_best_weights=True)]
                h = m.fit(X[..., None], y, validation_data=(Xe[..., None], ye), epochs=300, batch_size=64,
                          class_weight=cw, callbacks=cb, verbose=0, shuffle=True)
                bn = int(np.argmax(h.history["val_roc_auc"]) + 1)
            else:
                m.fit(X[..., None], y, epochs=n_iter, batch_size=64, class_weight=cw, verbose=0, shuffle=True); bn = n_iter
        return (lambda A: m.predict(A[..., None], verbose=0).ravel()), bn
    return (lambda A: m.predict_proba(A)[:, 1]), bn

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
    k = int(np.ceil((len(s) + 1) * (1 - alpha))); return 1.0 if k > len(s) else float(np.sort(s)[k - 1])

# ---------- OOF and final models ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
OOF, TEST, NB = {}, {}, {}
for m in MODELS:
    oof = np.zeros(len(ydev)); best = []
    for fi, hi in skf.split(dev, ydev):
        d_fit, y_fit = dev.iloc[fi], ydev[fi]
        in_tr, in_es = train_test_split(np.arange(len(fi)), test_size=0.15, random_state=SEED, stratify=y_fit)
        pre = make_pre().fit(d_fit.iloc[in_tr][FULL])
        f, bn = fit_model(m, pre.transform(d_fit.iloc[in_tr][FULL]), y_fit[in_tr], pre.transform(d_fit.iloc[in_es][FULL]), y_fit[in_es])
        oof[hi] = f(pre.transform(dev.iloc[hi][FULL]))
        if bn is not None: best.append(bn)
    nb = int(np.median(best)) if best else None
    pre = make_pre().fit(dev[FULL]); f, _ = fit_model(m, pre.transform(dev[FULL]), ydev, n_iter=nb)
    OOF[m], TEST[m], NB[m] = oof, f(pre.transform(te[FULL])), nb
    print(f"  {m:<9} OOF AUC {roc_auc_score(ydev, oof):.3f} | test AUC {roc_auc_score(yte, TEST[m]):.3f} | "
          f"final iterations/epochs {nb} ({time.time() - t0:.0f}s)")

# ---------- Table 3 (OOF primary) ----------
rng = np.random.RandomState(SEED); BOOT = [rng.randint(0, len(yte), len(yte)) for _ in range(B)]
rows, REC = [], {}
for m in MODELS:
    p = TEST[m]; ab = platt_fit(OOF[m], ydev); pr = platt_apply(ab, p); REC[m] = pr
    braw, eraw, craw, sraw = calib(yte, p); brec, erec, crec, srec = calib(yte, pr)
    bc = []
    for ii in BOOT:
        try: bc.append(calib(yte[ii], pr[ii])[2:])
        except Exception: pass
    bc = np.array(bc); thr = youden(ydev, OOF[m]); cl = (p >= thr).astype(int)
    rows.append({"Model": m, "Iter": NB[m], "OOF_AUC": roc_auc_score(ydev, OOF[m]), "Test_AUC": roc_auc_score(yte, p),
                 "Mean_pred_raw": p.mean(), "Mean_pred_recal": pr.mean(),
                 "Brier_raw": braw, "Brier_recal": brec, "ECE_raw": eraw, "ECE_recal": erec,
                 "CITL_raw": craw, "CITL_recal": crec, "CITL_recal_CI": f"{np.percentile(bc[:, 0], 2.5):.2f} to {np.percentile(bc[:, 0], 97.5):.2f}",
                 "Slope_raw": sraw, "Slope_recal": srec, "Slope_recal_CI": f"{np.percentile(bc[:, 1], 2.5):.2f}-{np.percentile(bc[:, 1], 97.5):.2f}",
                 "OOF_threshold": thr, "Sens": cl[yte == 1].mean(), "Spec": 1 - cl[yte == 0].mean(), "Platt_a": ab[0], "Platt_b": ab[1]})
t3 = pd.DataFrame(rows)
pd.set_option("display.width", 260, "display.max_columns", None)
print(f"\n[A] Table 3 under the OOF scheme (observed test prevalence {yte.mean():.3f}):")
print(t3.round(3).to_string(index=False))

# ---------- Table S21 (OOF primary) ----------
s21 = []
for a in (0.10, 0.05):
    for m in MODELS:
        o = OOF[m]; q0 = q_standard(o[ydev == 0], a); q1 = q_standard(1 - o[ydev == 1], a)
        p = TEST[m]; inc0, inc1 = p <= q0, (1 - p) <= q1
        cover = np.where(yte == 1, inc1, inc0); single = inc0 ^ inc1; sp = np.where(inc1 & ~inc0, 1, 0)
        s21.append({"alpha": a, "Model": m, "Coverage": cover.mean(), "Cov_diabetic": cover[yte == 1].mean(),
                    "Cov_nondiabetic": cover[yte == 0].mean(), "Mean_set_size": (inc0.astype(int) + inc1.astype(int)).mean(),
                    "Single_pct": 100 * single.mean(), "Ambiguous_pct": 100 * (inc0 & inc1).mean(),
                    "Empty_pct": 100 * (~inc0 & ~inc1).mean(), "Acc_single": (sp[single] == yte[single]).mean() if single.any() else np.nan})
s21 = pd.DataFrame(s21)
print("\n[B] Table S21 under the OOF scheme (calibration set = 4,230 OOF predictions, 274 diabetic):")
print(s21.round(3).to_string(index=False))

# ---------- Figure 3: smoothed calibration curves with 95% CI ----------
grid = np.linspace(0.005, 0.6, 120)
def smooth(y, p):
    fit = lowess(y, p, frac=0.6, it=0, return_sorted=True)
    return np.interp(grid, fit[:, 0], fit[:, 1], left=np.nan, right=np.nan)
fig, axes = plt.subplots(2, 4, figsize=(12, 6.6), sharex=True, sharey=True)
for ax, m in zip(axes.ravel(), MODELS):
    pr, praw = REC[m], TEST[m]
    est = smooth(yte, pr); bs = np.array([smooth(yte[ii], pr[ii]) for ii in BOOT[:200]])
    lo, hi = np.nanpercentile(bs, 2.5, axis=0), np.nanpercentile(bs, 97.5, axis=0)
    ok = (grid >= np.percentile(pr, 1)) & (grid <= np.percentile(pr, 99))
    ax.fill_between(grid[ok], lo[ok], hi[ok], color=COLORS[m], alpha=0.25, lw=0)
    ax.plot(grid[ok], est[ok], color=COLORS[m], lw=1.8, label="After OOF recalibration (95% CI)")
    raw = smooth(yte, praw); okr = (grid >= np.percentile(praw, 1)) & (grid <= min(0.6, np.percentile(praw, 99)))
    ax.plot(grid[okr], raw[okr], color="black", lw=1.0, ls="--", label="As trained (class-weighted)")
    ax.plot([0, 0.6], [0, 0.6], color="grey", lw=0.8, ls=":", label="Perfect calibration")
    h, e = np.histogram(pr, bins=np.linspace(0, 0.6, 61))
    ax.bar(e[:-1], h / h.max() * 0.06, width=0.01, align="edge", bottom=-0.07, color=COLORS[m], alpha=0.6, lw=0)
    ax.set_title(m, fontsize=10, fontweight="bold", loc="left"); ax.set_xlim(0, 0.6); ax.set_ylim(-0.08, 0.6)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(lw=0.3, alpha=0.5)
for ax in axes[1]: ax.set_xlabel("Predicted probability")
for ax in axes[:, 0]: ax.set_ylabel("Observed proportion diabetic")
hd, lb = axes[0, 0].get_legend_handles_labels()
fig.legend(hd, lb, loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.05, 1, 1))
path = os.path.join(FIG, "Fig3_Calibration_OOF_smoothed.png"); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.show()

t3.to_csv(os.path.join(RES, "b21_table3_oof.csv"), index=False); s21.to_csv(os.path.join(RES, "b21_tableS21_oof.csv"), index=False)
print(f"\nSaved figure: {path}")
print(f"B21 finished in {(time.time() - t0) / 60:.1f} min. Send the printed output AND download the figure file.")
