# CARE-Diabetes | B4 Experiment 1: eight models (14 predictors)
# Notebook cell 7 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B4: EXP-1 — TRAIN EIGHT MODELS (14 DiaBD features)
#   LR | RF | AdaBoost | XGBoost | CatBoost | LightGBM | LSTM | BiLSTM
#   * fitted on TRAIN only, early stopping / checkpoint on VALIDATION
#   * imbalance handled with training-only class / sample weights
#   * decision threshold chosen on VALIDATION (Youden J); TEST untouched
# ==========================================================
import time, platform, datetime
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping
from catboost import CatBoostClassifier

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
tf.config.experimental.enable_op_determinism()   # reproducible LSTM/BiLSTM
RNN_DEVICE = "/CPU:0"                            # GPU cuDNN kernels are non-deterministic

MODEL_NAMES = ["Logistic_Regression", "Random_Forest", "AdaBoost", "XGBoost",
               "CatBoost", "LightGBM", "LSTM", "BiLSTM"]

# ---------- 1. Per-model reproducible project structure (Model_Structure.docx) ----------
PROJECT_FOLDERS = ["01_data/raw", "01_data/processed", "01_data/metadata", "02_preprocessing",
                   "03_features", "04_training", "05_models", "06_results/metrics",
                   "06_results/tables", "06_results/figures",
                   "06_results/figures/explainability", "07_validation", "08_logs",
                   "09_documentation"]

def init_model_project(model_name, experiment, features, params):
    root = Path(OUT) / experiment / f"{model_name}_Project"
    for f in PROJECT_FOLDERS:
        (root / f).mkdir(parents=True, exist_ok=True)
    meta = {"project_name": model_name, "experiment": experiment,
            "created": str(datetime.datetime.now()),
            "python_version": platform.python_version(), "seed": SEED,
            "dataset": "DiaBD v3 (10.17632/m8cgwxs9s6.3)",
            "split": "train_test_split(test_size=0.20, random_state=42, stratify=y); "
                     "validation = 15% of development set",
            "features": features, "hyperparameters": params,
            "imbalance_handling": "training-only class/sample weights; no resampling"}
    with open(root / "09_documentation" / "project_metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    (root / "README.md").write_text(
        f"# {model_name} ({experiment})\n\nFeatures: {', '.join(features)}\n\n"
        f"Folders: 01_data, 02_preprocessing, 03_features, 04_training, 05_models, "
        f"06_results, 07_validation, 08_logs, 09_documentation\n", encoding="utf-8")
    return root

# ---------- 2. Pre-specified hyper-parameters (fixed before seeing the test set) ----------
def get_params(spw):
    return {
        "Logistic_Regression": dict(C=1.0, class_weight="balanced", max_iter=5000,
                                    solver="lbfgs", random_state=SEED),
        "Random_Forest": dict(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                              n_jobs=-1, random_state=SEED),
        "AdaBoost": dict(n_estimators=300, learning_rate=0.5, random_state=SEED),
        "XGBoost": dict(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                        scale_pos_weight=spw, eval_metric="logloss",
                        early_stopping_rounds=100, random_state=SEED, n_jobs=-1),
        "CatBoost": dict(iterations=2000, learning_rate=0.03, depth=4,
                         auto_class_weights="Balanced", eval_metric="Logloss",
                         early_stopping_rounds=100, use_best_model=True,
                         random_seed=SEED, verbose=0, allow_writing_files=False),
        "LightGBM": dict(n_estimators=2000, learning_rate=0.03, num_leaves=15,
                         min_child_samples=20, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, class_weight="balanced",
                         random_state=SEED, n_jobs=-1, verbose=-1),
        "LSTM":   dict(units=32, dense=16, dropout=0.2, lr=1e-3, batch_size=64,
                       max_epochs=300, patience=30,
                       monitor="val_roc_auc"),
        "BiLSTM": dict(units=32, dense=16, dropout=0.2, lr=1e-3, batch_size=64,
                       max_epochs=300, patience=30,
                       monitor="val_roc_auc"),
    }

# ---------- 3. Sequence models (tabular features treated as an ordered sequence) ----------
def build_rnn(n_features, p, bidirectional):
    tf.keras.utils.set_random_seed(SEED)
    inp = tf.keras.Input(shape=(n_features, 1))
    rnn = tf.keras.layers.LSTM(p["units"])
    x = tf.keras.layers.Bidirectional(rnn)(inp) if bidirectional else rnn(inp)
    x = tf.keras.layers.Dropout(p["dropout"])(x)
    x = tf.keras.layers.Dense(p["dense"], activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(p["lr"]), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                       tf.keras.metrics.AUC(curve="ROC", name="roc_auc")])
    return m

def plot_history(hist, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].plot(hist["loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(hist["roc_auc"], label="train"); ax[1].plot(hist["val_roc_auc"], label="validation")
    ax[1].set_title("ROC-AUC"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI); plt.close(fig)

# ---------- 4. Generic train-and-predict (re-used by Exp-2 and the ablation study) ----------
def youden_threshold(y_true, prob):
    fpr, tpr, thr = roc_curve(y_true, prob)
    j = tpr - fpr
    return float(np.clip(thr[np.argmax(j)], 0, 1))

def train_one(name, features, Xtr, ytr, Xva, yva, experiment, save=True, verbose=True):
    pre = make_preprocessor(features).fit(Xtr[features])            # TRAIN only
    A_tr, A_va = pre.transform(Xtr[features]), pre.transform(Xva[features])
    cw  = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    cw  = {0: float(cw[0]), 1: float(cw[1])}
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    p   = get_params(spw)[name]
    root = init_model_project(name, experiment, features, p) if save else None
    t0, history = time.time(), None

    if name == "Logistic_Regression":
        model = LogisticRegression(**p).fit(A_tr, ytr)
    elif name == "Random_Forest":
        model = RandomForestClassifier(**p).fit(A_tr, ytr)
    elif name == "AdaBoost":
        model = AdaBoostClassifier(**p).fit(
            A_tr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    elif name == "XGBoost":
        model = XGBClassifier(**p).fit(A_tr, ytr, eval_set=[(A_va, yva)], verbose=False)
    elif name == "CatBoost":
        model = CatBoostClassifier(**p).fit(A_tr, ytr, eval_set=(A_va, yva))
    elif name == "LightGBM":
        model = LGBMClassifier(**p).fit(A_tr, ytr, eval_set=[(A_va, yva)],
                                        callbacks=[lgb_early_stopping(100, verbose=False)])
    else:  # LSTM / BiLSTM
        ckpt = (root / "05_models" / "best_checkpoint.keras") if save else \
               Path(OUT) / "tmp_ckpt.keras"
        cbs = [tf.keras.callbacks.EarlyStopping(monitor=p["monitor"], mode="max",
                                                patience=p["patience"],
                                                restore_best_weights=True),
               tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor=p["monitor"],
                                                  mode="max", save_best_only=True)]
        with tf.device(RNN_DEVICE):
            model = build_rnn(A_tr.shape[1], p, bidirectional=(name == "BiLSTM"))
            h = model.fit(A_tr[..., None], ytr.values,
                          validation_data=(A_va[..., None], yva.values),
                          epochs=p["max_epochs"], batch_size=p["batch_size"],
                          class_weight=cw, callbacks=cbs, verbose=0, shuffle=True)
        history = pd.DataFrame(h.history)

    fit_sec = time.time() - t0
    predict = (lambda A: model.predict(A[..., None], verbose=0).ravel()) \
              if name in ("LSTM", "BiLSTM") else (lambda A: model.predict_proba(A)[:, 1])
    prob_va = predict(A_va)
    thr = youden_threshold(yva, prob_va)                             # VALIDATION only

    info = {"model": name, "experiment": experiment, "n_features": len(features),
            "fit_seconds": round(fit_sec, 2), "threshold_validation_youden": thr,
            "val_roc_auc": roc_auc_score(yva, prob_va),
            "val_pr_auc": average_precision_score(yva, prob_va)}
    if name == "XGBoost":  info["best_iteration"] = int(model.best_iteration)
    if name == "CatBoost": info["best_iteration"] = int(model.get_best_iteration())
    if name == "LightGBM": info["best_iteration"] = int(model.best_iteration_ or p["n_estimators"])
    if history is not None:
        info["epochs_run"] = int(len(history))
        info["best_epoch"] = int(np.argmax(history[p["monitor"]].values) + 1)

    if save:
        joblib.dump(pre, root / "02_preprocessing" / "preprocessor.joblib")
        if name in ("LSTM", "BiLSTM"):
            model.save(root / "05_models" / "model.keras")
            history.to_csv(root / "04_training" / "training_history.csv", index=False)
            plot_history(history, f"{name} ({experiment})",
                         root / "06_results" / "figures" / "training_curves.png")
        else:
            joblib.dump(model, root / "05_models" / "model.joblib")
        with open(root / "04_training" / "training_summary.json", "w") as f:
            json.dump(info, f, indent=2, default=float)
    if verbose:
        extra = (f"best_iter={info.get('best_iteration', '-')}, "
                 f"epochs={info.get('epochs_run', '-')}, best_epoch={info.get('best_epoch', '-')}")
        print(f"  {name:<20} fit={fit_sec:6.1f}s  val ROC-AUC={info['val_roc_auc']:.4f}  "
              f"val PR-AUC={info['val_pr_auc']:.4f}  thr={thr:.3f}  {extra}")
    return {"model": model, "pre": pre, "predict": predict, "threshold": thr, "info": info}

# ---------- 5. Run Exp-1 ----------
EXP1 = "Exp1_Internal_Full"
print(f"Training 8 models | features={len(FULL_FEATURES)} | train={len(y_tr)} "
      f"| validation={len(y_val)} | test (held out)={len(y_test)}\n")
exp1 = {}
for m in MODEL_NAMES:
    exp1[m] = train_one(m, FULL_FEATURES, X_tr, y_tr, X_val, y_val, EXP1)

# ---------- 6. Predictions on validation and on the LOCKED test set (scored in B5) ----------
def collect_predictions(fitted, features, Xs, ys, split_name):
    out = pd.DataFrame({"row_index": Xs.index, "split": split_name, "y_true": ys.values})
    for m, r in fitted.items():
        prob = r["predict"](r["pre"].transform(Xs[features]))
        out[f"{m}_prob"] = prob
        out[f"{m}_pred"] = (prob >= r["threshold"]).astype(int)
    return out

pred_val  = collect_predictions(exp1, FULL_FEATURES, X_val,  y_val,  "validation")
pred_test = collect_predictions(exp1, FULL_FEATURES, X_test, y_test, "test")
pred_val.to_csv(os.path.join(DIRS["results"], "exp1_validation_predictions.csv"), index=False)
pred_test.to_csv(os.path.join(DIRS["results"], "all_models_predictions.csv"), index=False)

train_log = pd.DataFrame([r["info"] for r in exp1.values()])
train_log.to_csv(os.path.join(DIRS["results"], "exp1_training_summary.csv"), index=False)
THRESHOLDS_EXP1 = {m: r["threshold"] for m, r in exp1.items()}
with open(os.path.join(DIRS["configs"], "exp1_thresholds_validation.json"), "w") as f:
    json.dump(THRESHOLDS_EXP1, f, indent=2)

print("\nTraining summary (validation only - test not scored yet):")
print(train_log.drop(columns=["experiment"]).round(4).to_string(index=False))
print("\nSaved: results/all_models_predictions.csv (test), results/exp1_validation_predictions.csv,")
print("       results/exp1_training_summary.csv, configs/exp1_thresholds_validation.json")
print(f"       per-model projects -> {os.path.join(OUT, EXP1)}/<Model>_Project/")
