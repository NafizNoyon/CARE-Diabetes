# CARE-Diabetes | B9 Experiment 2: five-predictor models and NHANES 2021-2023 external validation
# Notebook cell 25 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B9: EXP-2 (5 COMMON PREDICTORS) + NHANES 2021-2023 EXTERNAL VALIDATION
#   * Exp-2 models: same 8 algorithms, same locked split / weights / validation thresholds,
#     trained on DiaBD with age, gender, height, weight, bmi only (kept separate from Exp-1)
#   * NHANES used ONLY for evaluation (no fitting, no tuning, no threshold selection)
#   * primary external outcome: HbA1c-measured cohort (symmetric verification)
# ==========================================================
# ---------- 1. Primary external outcome: HbA1c-measured cohort ----------
hb_measured = ext_df["HbA1c"].notna()
answered    = ext_df["DIQ010"].isin([1, 2, 3]) | (ext_df["DIQ050"] == 1) | (ext_df["DIQ070"] == 1)
case_any    = (ext_df["DIQ010"] == 1) | (ext_df["DIQ050"] == 1) | (ext_df["DIQ070"] == 1) | \
              (ext_df["HbA1c"] >= 6.5) | (ext_df["FPG_mgdl"] >= 126)
y_hb = pd.Series(np.nan, index=ext_df.index)
y_hb[hb_measured & answered] = case_any[hb_measured & answered].astype(int)
ext_df["diabetic_hba1c_cohort"] = y_hb
OUTCOMES = {"diabetic_hba1c_cohort": "Primary: HbA1c-measured cohort (symmetric verification)",
            "diabetic_primary": "Sensitivity: B8 composite (asymmetric verification)",
            "diabetic_selfreport_only": "Sensitivity: self-report / treatment only",
            "diabetic_lab_only": "Sensitivity: laboratory only (HbA1c / FPG)"}
PRIMARY_Y = "diabetic_hba1c_cohort"
for c, lab in OUTCOMES.items():
    v = ext_df[c].dropna()
    print(f"{lab:<60} n={len(v):5d} diabetic={int(v.sum()):5d} prevalence={v.mean()*100:5.2f}%")

# ---------- 2. Train Exp-2 models on DiaBD (5 predictors) ----------
EXP2 = "Exp2_External_Compatible"
print(f"\nTraining Exp-2 models with {EXT_FEATURES}")
exp2 = {m: train_one(m, EXT_FEATURES, X_tr, y_tr, X_val, y_val, EXP2) for m in MODEL_NAMES}
THRESHOLDS_EXP2 = {m: r["threshold"] for m, r in exp2.items()}

# Platt recalibration from DiaBD VALIDATION (used for external calibration analysis)
PLATT2 = {}
for m, r in exp2.items():
    pv = r["predict"](r["pre"].transform(X_val[EXT_FEATURES]))
    g = sm.GLM(y_val.values, sm.add_constant(logit(pv)), family=sm.families.Binomial()).fit()
    PLATT2[m] = (float(g.params[0]), float(g.params[1]))
recal = lambda m, p: 1 / (1 + np.exp(-(PLATT2[m][0] + PLATT2[m][1] * logit(p))))
with open(os.path.join(DIRS["configs"], "exp2_thresholds_and_platt_validation.json"), "w") as f:
    json.dump({"thresholds": THRESHOLDS_EXP2, "platt": PLATT2}, f, indent=2)

def panel_with_ci(y, prob, pred, B=1000, seed=SEED):
    pt = metric_panel(y, prob, pred)
    r_ = np.random.RandomState(seed); vals = []
    for _ in range(B):
        i = r_.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            vals.append(metric_panel(y[i], prob[i], pred[i]))
    V = pd.DataFrame(vals)
    for k in CI_METRICS:
        pt[f"{k}_CI_low"], pt[f"{k}_CI_high"] = np.percentile(V[k], [2.5, 97.5])
    return pt

# ---------- 3. Exp-2 internal metrics (DiaBD locked test) ----------
int_rows = []
for m, r in exp2.items():
    p = r["predict"](r["pre"].transform(X_test[EXT_FEATURES]))
    int_rows.append({"Model": m, "Dataset": "DiaBD locked test (internal)", "n": len(y_te),
                     "Threshold_from_DiaBD_validation": r["threshold"],
                     **panel_with_ci(y_te, p, (p >= r["threshold"]).astype(int))})
int2 = pd.DataFrame(int_rows)
int2.to_csv(os.path.join(DIRS["results"], "external_compatible_models_internal_metrics.csv"), index=False)

# ---------- 4. External validation on NHANES (primary + sensitivity analyses) ----------
def ext_eval(mask_rows, ycol, label, with_ci=False):
    d = ext_df[mask_rows & ext_df[ycol].notna()]
    y = d[ycol].astype(int).values
    rows, probs = [], {}
    for m, r in exp2.items():
        p = r["predict"](r["pre"].transform(d[EXT_FEATURES]))   # training-fitted preprocessing
        pred = (p >= r["threshold"]).astype(int)
        pt = panel_with_ci(y, p, pred) if with_ci else metric_panel(y, p, pred)
        c_raw, c_rec = calib_stats(y, p), calib_stats(y, recal(m, p))
        rows.append({"Scenario": label, "Outcome": ycol, "Model": m, "n": len(y),
                     "n_diabetic": int(y.sum()), "prevalence": y.mean(), **pt,
                     "CITL_raw": c_raw["CITL"], "Slope_raw": c_raw["Calibration_slope"],
                     "ECE_raw": c_raw["ECE"], "Brier_recalibrated": c_rec["Brier"],
                     "CITL_recalibrated": c_rec["CITL"], "Slope_recalibrated": c_rec["Calibration_slope"],
                     "ECE_recalibrated": c_rec["ECE"]})
        probs[m] = p
    return pd.DataFrame(rows), d, probs

all_rows = ext_df.index == ext_df.index
cc_rows  = ext_df[EXT_FEATURES].notna().all(1)
ext_main, d_main, P_EXT = ext_eval(all_rows, PRIMARY_Y,
                                   "Primary (training-median imputation)", with_ci=True)
sens = [ext_main,
        ext_eval(cc_rows, PRIMARY_Y, "Complete-case predictors")[0]]
for ycol in ["diabetic_primary", "diabetic_selfreport_only", "diabetic_lab_only"]:
    sens.append(ext_eval(all_rows, ycol, OUTCOMES[ycol])[0])
ext_sens = pd.concat(sens, ignore_index=True)
ext_main.to_csv(os.path.join(DIRS["results"], "external_validation_metrics_primary.csv"), index=False)
ext_sens.to_csv(os.path.join(DIRS["results"], "external_validation_sensitivity_analyses.csv"), index=False)

# requirement file: external predictions for all models
ext_pred = ext_df[["SEQN"] + EXT_FEATURES + list(OUTCOMES) + ["label_source", "WTMEC2YR"]].copy()
for m, r in exp2.items():
    p = r["predict"](r["pre"].transform(ext_df[EXT_FEATURES]))
    ext_pred[f"{m}_prob"] = p
    ext_pred[f"{m}_prob_recalibrated"] = recal(m, p)
    ext_pred[f"{m}_pred"] = (p >= r["threshold"]).astype(int)
ext_pred["predictors_complete"] = cc_rows.values
ext_pred.to_csv(os.path.join(DIRS["results"], "external_predictions_all_models.csv"), index=False)

# ---------- 5. Figures ----------
y_ext = d_main[PRIMARY_Y].astype(int).values
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for m in MODEL_NAMES:
    au = ext_main.set_index("Model").loc[m]
    fpr, tpr, _ = roc_curve(y_ext, P_EXT[m]); pr, rc, _ = precision_recall_curve(y_ext, P_EXT[m])
    ax[0].plot(fpr, tpr, color=COLORS[m], lw=1.3, label=f"{MODEL_LABEL[m]} (AUC {au['ROC_AUC']:.3f})")
    ax[1].plot(rc, pr, color=COLORS[m], lw=1.3, label=f"{MODEL_LABEL[m]} (AP {au['PR_AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
ax[1].axhline(y_ext.mean(), ls="--", c="grey", lw=0.8, label=f"Prevalence ({y_ext.mean():.3f})")
ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="(a) External ROC - NHANES 2021-2023")
ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) External precision-recall")
for a in ax:
    a.legend(fontsize=7, frameon=False); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig18_external_roc_pr.png"), dpi=FIG_DPI)
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
for k, (title, tf_) in enumerate([("(a) As transported from DiaBD", lambda m, p: p),
                                   ("(b) DiaBD-validation Platt recalibration", recal)]):
    for m in MODEL_NAMES:
        fy, fx = calibration_curve(y_ext, tf_(m, P_EXT[m]), n_bins=10, strategy="quantile")
        ax[k].plot(fx, fy, marker="o", ms=3, lw=1.2, color=COLORS[m], label=MODEL_LABEL[m])
    ax[k].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    ax[k].set(xlabel="Mean predicted probability", title=title, xlim=(0, 1), ylim=(0, 1))
    ax[k].set_aspect("equal"); ax[k].spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Observed proportion diabetic (NHANES)")
ax[1].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig19_external_calibration.png"), dpi=FIG_DPI)
plt.show()

cmp = pd.DataFrame({
    "Exp-1 internal (14 features)": metrics_exp1.set_index("Model")["ROC_AUC"],
    "Exp-2 internal (5 features)":  int2.set_index("Model")["ROC_AUC"],
    "Exp-2 external NHANES (5 features)": ext_main.set_index("Model")["ROC_AUC"]}).loc[MODEL_NAMES]
lo = pd.DataFrame({"Exp-1 internal (14 features)": metrics_exp1.set_index("Model")["ROC_AUC_CI_low"],
                   "Exp-2 internal (5 features)": int2.set_index("Model")["ROC_AUC_CI_low"],
                   "Exp-2 external NHANES (5 features)": ext_main.set_index("Model")["ROC_AUC_CI_low"]}).loc[MODEL_NAMES]
hi = pd.DataFrame({"Exp-1 internal (14 features)": metrics_exp1.set_index("Model")["ROC_AUC_CI_high"],
                   "Exp-2 internal (5 features)": int2.set_index("Model")["ROC_AUC_CI_high"],
                   "Exp-2 external NHANES (5 features)": ext_main.set_index("Model")["ROC_AUC_CI_high"]}).loc[MODEL_NAMES]
fig, ax = plt.subplots(figsize=(11, 4))
w, x = 0.27, np.arange(len(MODEL_NAMES))
for j, (col, colr) in enumerate(zip(cmp.columns, ["#4C72B0", "#55A868", "#C44E52"])):
    ax.bar(x + (j - 1) * w, cmp[col], w, color=colr, label=col,
           yerr=[cmp[col] - lo[col], hi[col] - cmp[col]], capsize=2, error_kw={"lw": 0.6})
ax.axhline(0.5, ls="--", c="grey", lw=0.8)
ax.set_xticks(x, [MODEL_LABEL[m] for m in MODEL_NAMES]); ax.set_ylabel("ROC-AUC (95% CI)")
ax.set_title("Internal vs external discrimination"); ax.set_ylim(0.4, 1.0)
ax.legend(fontsize=8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.08))
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig20_internal_vs_external_rocauc.png"),
                                dpi=FIG_DPI); plt.show()

# ---------- 6. Separate explanations for the external-compatible models ----------
shap_g2, perm_g2, _, _ = explain_set(exp2, EXT_FEATURES, "exp2")
heatmap(shap_g2, "Exp-2 (5 predictors): global SHAP importance, DiaBD test",
        os.path.join(DIRS["figures"], "fig21_exp2_shap_global_8models.png"), "Relative mean |SHAP|")
ref2 = exp2[REF_MODEL]
names2 = list(ref2["pre"].get_feature_names_out())
te2 = shap.TreeExplainer(ref2["model"])
def tree_shap_expl(Xraw):
    sv = te2.shap_values(ref2["pre"].transform(Xraw[EXT_FEATURES]))
    sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
    sv = pd.DataFrame(sv, columns=names2)[EXT_FEATURES]
    return shap.Explanation(values=sv.values, data=Xraw[EXT_FEATURES].values,
                            base_values=np.full(len(sv), float(np.ravel(te2.expected_value)[-1])),
                            feature_names=[FEATURE_LABEL[f] for f in EXT_FEATURES])
med5 = X_tr[EXT_FEATURES].median()
nh_sample = d_main.sample(min(2000, len(d_main)), random_state=SEED)[EXT_FEATURES].fillna(med5)
for tag, Xraw, title in [("a_DiaBD_test", X_test[EXT_FEATURES].fillna(med5), "DiaBD locked test"),
                         ("b_NHANES", nh_sample, "NHANES 2021-2023 (random 2,000)")]:
    plt.figure()
    shap.plots.beeswarm(tree_shap_expl(Xraw), show=False)
    plt.title(f"Exp-2 {MODEL_LABEL[REF_MODEL]} SHAP - {title}", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(DIRS["figures"], f"fig22{tag}_exp2_shap_beeswarm.png"),
                dpi=FIG_DPI, bbox_inches="tight"); plt.show()

# ---------- 7. Print ----------
show = ["Model", "ROC_AUC", "PR_AUC", "MCC", "Cohen_Kappa", "Recall_Sensitivity", "Specificity",
        "Brier", "TP", "FP", "FN", "TN"]
print("\nExp-2 INTERNAL (DiaBD locked test, 5 predictors):")
print(int2[show].round(3).to_string(index=False))
print(f"\nEXTERNAL - NHANES 2021-2023, primary outcome (n={len(y_ext)}, diabetic={int(y_ext.sum())}):")
print(ext_main[show + ["CITL_raw", "Slope_raw", "Brier_recalibrated"]].round(3).to_string(index=False))
print("\nExternal ROC-AUC with 95% CI:")
print(ext_main.apply(lambda r: f"{MODEL_LABEL[r['Model']]:<9} {r['ROC_AUC']:.3f} "
                               f"({r['ROC_AUC_CI_low']:.3f}-{r['ROC_AUC_CI_high']:.3f})", axis=1)
      .to_string(index=False))
print("\nSensitivity analyses - external ROC-AUC:")
print(ext_sens.pivot(index="Model", columns="Scenario", values="ROC_AUC").loc[MODEL_NAMES].round(3).to_string())
print("\nInternal vs external ROC-AUC:\n", cmp.round(3).to_string())
print("\nExp-2 global SHAP (DiaBD test):\n", shap_g2.round(4).to_string())
print("\nSaved: results/external_compatible_models_internal_metrics.csv, external_predictions_all_models.csv,")
print("       external_validation_metrics_primary.csv, external_validation_sensitivity_analyses.csv")
print("       figures/fig18-fig22 (external ROC/PR, calibration, internal vs external, Exp-2 SHAP)")
