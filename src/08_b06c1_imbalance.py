# CARE-Diabetes | B6c-1 Class-imbalance strategies
# Notebook cell 15 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B6c-1: IMBALANCE-HANDLING COMPARISON (sensitivity analysis)
#   none  vs  class/sample weights (primary, per requirement)  vs  SMOTE-NC
#   * SMOTE-NC is applied to the TRAINING subset only (never validation/test)
#   * same locked split, same preprocessing, same validation-selected threshold rule
# ==========================================================
try:
    from imblearn.over_sampling import SMOTENC, SMOTE
except ImportError:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "imbalanced-learn"])
    from imblearn.over_sampling import SMOTENC, SMOTE

def train_variant(name, features, Xtr, ytr, Xva, yva, imbalance="class_weight", seed=None):
    """Same models / hyper-parameters as train_one; imbalance in {'class_weight','none','smote'}."""
    global SEED
    seed = SEED if seed is None else seed
    _old_seed, SEED = SEED, seed                      # seeds every model & Keras init
    try:
        pre = make_preprocessor(features).fit(Xtr[features])            # TRAIN only
        A_tr, A_va = pre.transform(Xtr[features]), pre.transform(Xva[features])
        y_fit = ytr.values
        if imbalance == "smote":
            n_cont = sum(f in CONT for f in features)
            cat_idx = list(range(n_cont, A_tr.shape[1]))               # binary columns
            sm_ = (SMOTENC(categorical_features=cat_idx, random_state=seed)
                   if 0 < len(cat_idx) < A_tr.shape[1] else SMOTE(random_state=seed))
            A_tr, y_fit = sm_.fit_resample(A_tr, y_fit)
        weighted = imbalance == "class_weight"
        cw  = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_fit)
        cw  = {0: float(cw[0]), 1: float(cw[1])}
        spw = float((y_fit == 0).sum() / (y_fit == 1).sum())
        p   = dict(get_params(spw if weighted else 1.0)[name])
        if not weighted:
            for k in ("class_weight", "auto_class_weights"):
                p.pop(k, None)
        if name == "Logistic_Regression":
            model = LogisticRegression(**p).fit(A_tr, y_fit)
        elif name == "Random_Forest":
            model = RandomForestClassifier(**p).fit(A_tr, y_fit)
        elif name == "AdaBoost":
            sw = compute_sample_weight("balanced", y_fit) if weighted else None
            model = AdaBoostClassifier(**p).fit(A_tr, y_fit, sample_weight=sw)
        elif name == "XGBoost":
            model = XGBClassifier(**p).fit(A_tr, y_fit, eval_set=[(A_va, yva)], verbose=False)
        elif name == "CatBoost":
            model = CatBoostClassifier(**p).fit(A_tr, y_fit, eval_set=(A_va, yva))
        elif name == "LightGBM":
            model = LGBMClassifier(**p).fit(A_tr, y_fit, eval_set=[(A_va, yva)],
                                            callbacks=[lgb_early_stopping(100, verbose=False)])
        else:
            cbs = [tf.keras.callbacks.EarlyStopping(monitor=p["monitor"], mode="max",
                                                    patience=p["patience"],
                                                    restore_best_weights=True)]
            with tf.device(RNN_DEVICE):
                model = build_rnn(A_tr.shape[1], p, bidirectional=(name == "BiLSTM"))
                model.fit(A_tr[..., None], y_fit, validation_data=(A_va[..., None], yva.values),
                          epochs=p["max_epochs"], batch_size=p["batch_size"],
                          class_weight=cw if weighted else None, callbacks=cbs,
                          verbose=0, shuffle=True)
        predict = (lambda A: model.predict(A[..., None], verbose=0).ravel()) \
                  if name in ("LSTM", "BiLSTM") else (lambda A: model.predict_proba(A)[:, 1])
        thr = youden_threshold(yva, predict(A_va))                       # VALIDATION only
        return {"model": model, "pre": pre, "predict": predict, "threshold": thr,
                "n_train_after_resampling": int(len(y_fit)), "pos_train": int(y_fit.sum())}
    finally:
        SEED = _old_seed

# ---------- run comparison on the locked test set ----------
imb_rows = []
t0 = time.time()
for mode in ["none", "class_weight", "smote"]:
    for m in MODEL_NAMES:
        if mode == "class_weight":
            r = exp1[m]; n_fit, pos_fit = len(y_tr), int(y_tr.sum())     # primary models (B4)
        else:
            r = train_variant(m, FULL_FEATURES, X_tr, y_tr, X_val, y_val, imbalance=mode)
            n_fit, pos_fit = r["n_train_after_resampling"], r["pos_train"]
        prob = r["predict"](r["pre"].transform(X_test[FULL_FEATURES]))
        pt_y = metric_panel(y_te, prob, (prob >= r["threshold"]).astype(int))
        pt_5 = metric_panel(y_te, prob, (prob >= 0.5).astype(int))
        imb_rows.append({"Imbalance_handling": mode, "Model": m, "n_train_fit": n_fit,
                         "positives_train_fit": pos_fit, "ROC_AUC": pt_y["ROC_AUC"],
                         "PR_AUC": pt_y["PR_AUC"], "Brier": pt_y["Brier"],
                         "Threshold_validation": r["threshold"],
                         "Recall_at_val_threshold": pt_y["Recall_Sensitivity"],
                         "Specificity_at_val_threshold": pt_y["Specificity"],
                         "MCC_at_val_threshold": pt_y["MCC"], "F1_at_val_threshold": pt_y["F1"],
                         "Recall_at_0.5": pt_5["Recall_Sensitivity"],
                         "Specificity_at_0.5": pt_5["Specificity"],
                         "MCC_at_0.5": pt_5["MCC"], "Accuracy_at_0.5": pt_5["Accuracy"]})
    print(f"  {mode:<13} done ({(time.time() - t0) / 60:.1f} min)")
imb = pd.DataFrame(imb_rows)
imb.to_csv(os.path.join(DIRS["results"], "imbalance_handling_comparison.csv"), index=False)

# figure: recall at default 0.5 and MCC at validation threshold
MODE_LABEL = {"none": "No handling", "class_weight": "Class weights (primary)",
              "smote": "SMOTE-NC (train only)"}
MODE_COLOR = {"none": "#BBBBBB", "class_weight": "#4C72B0", "smote": "#DD8452"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a, (k, t) in zip(ax, [("Recall_at_0.5", "(a) Sensitivity at default threshold 0.5"),
                          ("MCC_at_val_threshold", "(b) MCC at validation-selected threshold"),
                          ("Brier", "(c) Brier score (lower is better)")]):
    x, w = np.arange(len(MODEL_NAMES)), 0.27
    for j, mode in enumerate(MODE_LABEL):
        d = imb[imb["Imbalance_handling"] == mode].set_index("Model").loc[MODEL_NAMES]
        a.bar(x + (j - 1) * w, d[k], w, color=MODE_COLOR[mode], label=MODE_LABEL[mode])
    a.set_xticks(x, [MODEL_LABEL[m] for m in MODEL_NAMES], rotation=45, ha="right")
    a.set_title(t, fontsize=9); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "figS01_imbalance_handling_comparison.png"), dpi=FIG_DPI)
plt.show()

print("\nImbalance-handling comparison on the locked test set:")
print(imb[["Imbalance_handling", "Model", "positives_train_fit", "ROC_AUC", "PR_AUC", "Brier",
           "Recall_at_0.5", "MCC_at_0.5", "Recall_at_val_threshold",
           "MCC_at_val_threshold"]].round(3).to_string(index=False))
print("\nMean across 8 models:")
print(imb.groupby("Imbalance_handling")[["ROC_AUC", "PR_AUC", "Brier", "Recall_at_0.5",
      "MCC_at_0.5", "Recall_at_val_threshold", "MCC_at_val_threshold"]].mean()
      .loc[list(MODE_LABEL)].round(3).to_string())
print("\nSaved: results/imbalance_handling_comparison.csv, figures/figS01_imbalance_handling_comparison.png")
