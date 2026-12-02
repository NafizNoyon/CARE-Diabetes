# CARE-Diabetes | B6b Predictor ablation
# Notebook cell 13 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B6b: FEATURE ABLATION — 8 MODELS x 5 FEATURE CONFIGURATIONS
#   * identical locked split, identical training-only preprocessing & weights
#   * threshold re-selected on VALIDATION for every (configuration, model)
#   * scored on the locked test set with paired bootstrap 95% CIs
#   * Full_Features re-uses the Exp-1 models (identical configuration)
# ==========================================================
ABL_METRICS = ["ROC_AUC", "PR_AUC", "MCC", "Cohen_Kappa", "F1", "Recall_Sensitivity",
               "Specificity", "Precision", "Accuracy", "Brier"]
CI_KEYS = ["ROC_AUC", "PR_AUC", "MCC"]

abl_rows, abl_pred_rows = [], []
t_start = time.time()
for cfg, feats in FEATURE_SETS.items():
    print(f"\n=== {cfg} ({len(feats)} features): {', '.join(feats)}")
    if cfg == "Full_Features":
        fitted = exp1
    else:
        fitted = {m: train_one(m, feats, X_tr, y_tr, X_val, y_val, f"Ablation_{cfg}")
                  for m in MODEL_NAMES}
    for m, r in fitted.items():
        prob = r["predict"](r["pre"].transform(X_test[feats]))
        pred = (prob >= r["threshold"]).astype(int)
        pt = metric_panel(y_te, prob, pred)
        row = {"Configuration": cfg, "n_features": len(feats), "Model": m,
               "Threshold_from_validation": r["threshold"],
               **{k: pt[k] for k in ABL_METRICS}, "TP": pt["TP"], "FP": pt["FP"],
               "FN": pt["FN"], "TN": pt["TN"]}
        for k in CI_KEYS:
            fn_ = {"ROC_AUC": lambda i: fast_auc(y_te[i], prob[i]),
                   "PR_AUC":  lambda i: average_precision_score(y_te[i], prob[i]),
                   "MCC":     lambda i: mcc_np(y_te[i], pred[i])}[k]
            vals = np.array([fn_(i) for i in boot_idx])
            row[f"{k}_CI_low"], row[f"{k}_CI_high"] = np.percentile(vals, [2.5, 97.5])
        abl_rows.append(row)
        abl_pred_rows.append(pd.DataFrame({"Configuration": cfg, "Model": m,
                                           "row_index": X_test.index, "y_true": y_te,
                                           "prob": prob, "pred": pred}))

abl = pd.DataFrame(abl_rows)
full_ref = abl[abl["Configuration"] == "Full_Features"].set_index("Model")
for k in ["ROC_AUC", "PR_AUC", "MCC"]:
    abl[f"Delta_{k}_vs_Full"] = abl[k] - abl["Model"].map(full_ref[k])
abl.to_csv(os.path.join(DIRS["results"], "eight_model_feature_ablation_results.csv"), index=False)
pd.concat(abl_pred_rows, ignore_index=True).to_csv(
    os.path.join(DIRS["results"], "eight_model_feature_ablation_predictions.csv"), index=False)

# ranked: (i) models within each configuration, (ii) configurations by mean over models
ranked = abl.sort_values(["Configuration", "ROC_AUC"], ascending=[True, False]).copy()
ranked["Rank_within_configuration_ROC_AUC"] = ranked.groupby("Configuration")["ROC_AUC"] \
    .rank(ascending=False, method="min").astype(int)
ranked["Rank_within_configuration_MCC"] = ranked.groupby("Configuration")["MCC"] \
    .rank(ascending=False, method="min").astype(int)
cfg_summary = (abl.groupby("Configuration")[["ROC_AUC", "PR_AUC", "MCC"]]
                  .agg(["mean", "std", "max"]).round(4))
cfg_summary.columns = ["_".join(c) for c in cfg_summary.columns]
cfg_summary = cfg_summary.sort_values("ROC_AUC_mean", ascending=False)
cfg_summary["Configuration_rank"] = np.arange(1, len(cfg_summary) + 1)
ranked.to_csv(os.path.join(DIRS["results"], "eight_model_feature_ablation_ranked.csv"), index=False)
cfg_summary.to_csv(os.path.join(DIRS["results"], "ablation_configuration_summary.csv"))

# ---------- Figures: ROC-AUC, MCC, PR-AUC comparison (600 dpi) ----------
CFG_ORDER  = list(FEATURE_SETS.keys())
CFG_LABEL  = {"Full_Features": "Full (14)", "Without_Glucose": "Without glucose (13)",
              "Demographic_Anthropometric": "Demographic & anthropometric (5)",
              "Clinical_Measurements": "Clinical measurements (4)",
              "Medical_Family_History": "Medical & family history (5)"}
CFG_COLOR  = dict(zip(CFG_ORDER, ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2"]))
for k, fname, ylab in [("ROC_AUC", "fig07_ablation_roc_auc.png", "ROC-AUC"),
                       ("MCC", "fig08_ablation_mcc.png", "MCC"),
                       ("PR_AUC", "fig09_ablation_pr_auc.png", "PR-AUC (average precision)")]:
    fig, ax = plt.subplots(figsize=(11, 4.2))
    w, x = 0.16, np.arange(len(MODEL_NAMES))
    for j, cfg in enumerate(CFG_ORDER):
        d = abl[abl["Configuration"] == cfg].set_index("Model").loc[MODEL_NAMES]
        err = np.vstack([d[k] - d[f"{k}_CI_low"], d[f"{k}_CI_high"] - d[k]])
        ax.bar(x + (j - 2) * w, d[k], w, yerr=err, capsize=1.5, color=CFG_COLOR[cfg],
               label=CFG_LABEL[cfg], error_kw={"lw": 0.6})
    if k == "ROC_AUC": ax.axhline(0.5, ls="--", c="grey", lw=0.8)
    if k == "PR_AUC":  ax.axhline(y_te.mean(), ls="--", c="grey", lw=0.8)
    ax.set_xticks(x, [MODEL_LABEL[m] for m in MODEL_NAMES])
    ax.set_ylabel(f"{ylab} (95% CI)"); ax.set_title(f"Feature ablation: {ylab} on the locked test set")
    ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(DIRS["figures"], fname), dpi=FIG_DPI)
    plt.show()

# ---------- Print ----------
print(f"\nAblation finished in {(time.time() - t_start) / 60:.1f} min")
pv = lambda k: abl.pivot(index="Model", columns="Configuration", values=k).loc[MODEL_NAMES, CFG_ORDER]
for k in ["ROC_AUC", "PR_AUC", "MCC"]:
    print(f"\n{k} (locked test set):")
    print(pv(k).round(3).to_string())
print("\nConfiguration summary (mean / SD / max across 8 models):")
print(cfg_summary.to_string())
print("\nSaved: results/eight_model_feature_ablation_results.csv, eight_model_feature_ablation_predictions.csv,")
print("       eight_model_feature_ablation_ranked.csv, ablation_configuration_summary.csv")
print("       figures/fig07_ablation_roc_auc.png, fig08_ablation_mcc.png, fig09_ablation_pr_auc.png")
