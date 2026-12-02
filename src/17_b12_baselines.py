# CARE-Diabetes | B12 Clinical baselines
# Notebook cell 33 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B12: CLINICAL / SIMPLE BASELINES vs THE EIGHT ML MODELS (additive)
#   * Glucose-only LR, Glucose + Hypertension LR (same training-only preprocessing,
#     class weights and validation-selected threshold as the ML models)
#   * Fixed glucose rules: >= 11.1 mmol/L (random-glucose criterion) and >= 7.0 mmol/L
#     (DiaBD does not state whether glucose is fasting or random -> both shown)
#   * Same locked test set, same paired bootstrap resamples (boot_idx from B5)
#   * DeLong + paired-bootstrap delta ROC-AUC for every ML model vs each LR baseline; Holm
# ==========================================================
b12_t0 = time.time()
BASE_SETS = {"Glucose only (LR)": ["glucose"],
             "Glucose + Hypertension (LR)": ["glucose", "hypertensive"]}
base_prob, base_pred, base_thr = {}, {}, {}
for name, feats in BASE_SETS.items():
    pre_b = make_preprocessor(feats).fit(X_tr[feats])                      # TRAIN only
    lr_b = LogisticRegression(class_weight="balanced", max_iter=5000, random_state=SEED).fit(
        pre_b.transform(X_tr[feats]), y_tr)
    pv = lr_b.predict_proba(pre_b.transform(X_val[feats]))[:, 1]
    base_thr[name] = youden_threshold(y_val, pv)                           # VALIDATION only
    base_prob[name] = lr_b.predict_proba(pre_b.transform(X_test[feats]))[:, 1]
    base_pred[name] = (base_prob[name] >= base_thr[name]).astype(int)

g_med = X_tr["glucose"].median()                                           # training median
g_te = X_test["glucose"].fillna(g_med).values
RULES = {"Rule: glucose >= 11.1 mmol/L": 11.1, "Rule: glucose >= 7.0 mmol/L": 7.0}

rows = []
for name in BASE_SETS:
    pt = metric_panel(y_te, base_prob[name], base_pred[name])
    B = pd.DataFrame([metric_panel(y_te[i], base_prob[name][i], base_pred[name][i]) for i in boot_idx])
    row = {"Model": name, "Type": "Simple baseline (LR)", "Threshold": base_thr[name], **pt}
    for k in CI_METRICS:
        row[f"{k}_CI_low"], row[f"{k}_CI_high"] = np.percentile(B[k], [2.5, 97.5])
    rows.append(row)
for name, cut in RULES.items():
    pr = (g_te >= cut).astype(int)
    pt = metric_panel(y_te, pr.astype(float), pr)          # ROC-AUC of a binary rule = (sens+spec)/2
    B = pd.DataFrame([metric_panel(y_te[i], pr[i].astype(float), pr[i]) for i in boot_idx])
    row = {"Model": name, "Type": "Fixed clinical rule", "Threshold": cut, **pt}
    row["Brier"] = np.nan                                  # a rule gives no probability
    for k in CI_METRICS:
        row[f"{k}_CI_low"], row[f"{k}_CI_high"] = (np.nan, np.nan) if k == "Brier" else \
            np.percentile(B[k], [2.5, 97.5])
    rows.append(row)
ml = metrics_exp1.copy(); ml["Type"] = "ML model (Exp-1, 14 features)"
ml = ml.rename(columns={"Threshold_from_validation": "Threshold"})
ml["Model"] = ml["Model"].map(MODEL_LABEL)
base_tab = pd.concat([pd.DataFrame(rows), ml], ignore_index=True)
base_tab.to_csv(os.path.join(DIRS["results"], "b12_clinical_baselines_vs_ml.csv"), index=False)

# ---------- ML vs each LR baseline: DeLong + paired-bootstrap delta ROC-AUC ----------
cmp_rows = []
for bname in BASE_SETS:
    for m in MODEL_NAMES:
        d_auc, p_del = delong_test(y_te, PROB[m], base_prob[bname])
        deltas = [fast_auc(y_te[i], PROB[m][i]) - fast_auc(y_te[i], base_prob[bname][i]) for i in boot_idx]
        lo, hi = np.percentile(deltas, [2.5, 97.5])
        cmp_rows.append({"ML_model": MODEL_LABEL[m], "Baseline": bname, "Delta_ROC_AUC": d_auc,
                         "Delta_CI_low": lo, "Delta_CI_high": hi, "DeLong_p": p_del})
b12_cmp = pd.DataFrame(cmp_rows)
b12_cmp["DeLong_p_Holm"] = multipletests(b12_cmp["DeLong_p"], method="holm")[1]
b12_cmp.to_csv(os.path.join(DIRS["results"], "b12_ml_vs_baseline_delong.csv"), index=False)

# ---------- Figure ----------
fig, ax = plt.subplots(figsize=(6.4, 5.6))
for m in MODEL_NAMES:
    fpr, tpr, _ = roc_curve(y_te, PROB[m])
    ax.plot(fpr, tpr, color=COLORS[m], lw=0.9, alpha=0.45, label=f"{MODEL_LABEL[m]} ({roc_auc_score(y_te, PROB[m]):.3f})")
for name, col, ls in [("Glucose only (LR)", "black", "--"), ("Glucose + Hypertension (LR)", "black", "-")]:
    fpr, tpr, _ = roc_curve(y_te, base_prob[name])
    ax.plot(fpr, tpr, color=col, lw=2, ls=ls, label=f"{name} ({roc_auc_score(y_te, base_prob[name]):.3f})")
for (name, cut), mk in zip(RULES.items(), ["s", "^"]):
    pr = g_te >= cut
    tpr = pr[y_te == 1].mean(); fpr = pr[y_te == 0].mean()
    ax.scatter(fpr, tpr, marker=mk, s=60, color="#C44E52", zorder=5,
               label=f"{name} (sens {tpr:.2f}, spec {1 - fpr:.2f})")
ax.plot([0, 1], [0, 1], ls=":", c="grey", lw=0.8)
ax.set(xlabel="1 - Specificity", ylabel="Sensitivity",
       title="ML models vs clinical baselines (locked DiaBD test set)")
ax.legend(fontsize=6.5, frameon=False, loc="lower right")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig28_ml_vs_clinical_baselines.png"), dpi=FIG_DPI)
plt.show()

# ---------- Tables into the manuscript package ----------
fmt_ci = lambda r, k: (f"{r[k]:.3f} ({r[k + '_CI_low']:.3f}-{r[k + '_CI_high']:.3f})"
                       if pd.notna(r.get(k + "_CI_low")) else (f"{r[k]:.3f}" if pd.notna(r[k]) else "-"))
t22 = pd.DataFrame({"Model": base_tab["Model"], "Type": base_tab["Type"],
                    "ROC-AUC (95% CI)": base_tab.apply(lambda r: fmt_ci(r, "ROC_AUC"), axis=1),
                    "PR-AUC (95% CI)": base_tab.apply(lambda r: fmt_ci(r, "PR_AUC"), axis=1),
                    "MCC (95% CI)": base_tab.apply(lambda r: fmt_ci(r, "MCC"), axis=1),
                    "Sensitivity": base_tab["Recall_Sensitivity"].round(3),
                    "Specificity": base_tab["Specificity"].round(3)})
b12_tables = {"TableS22_Clinical_baselines_vs_ML": t22,
              "TableS23_ML_vs_baseline_DeLong": b12_cmp.round(4)}
for name, t in b12_tables.items():
    t.to_csv(TAB / f"{name}.csv", index=False)
S.update(b12_tables)
write_docx(S, TAB / "CARE_Diabetes_Supplementary_Tables.docx", "CARE-Diabetes - Supplementary tables")

# ---------- Print ----------
pd.set_option("display.width", 250)
print(f"B12 finished in {(time.time() - b12_t0) / 60:.1f} min | locked test n={len(y_te)}, diabetic={int(y_te.sum())}")
print(f"Validation thresholds (LR baselines): { {k: round(v, 3) for k, v in base_thr.items()} }")
print("\nBaselines vs ML models (locked test set):")
print(t22.to_string(index=False))
print("\nML minus baseline ROC-AUC (paired bootstrap CI, DeLong, Holm over 16 comparisons):")
print(b12_cmp.round(3).to_string(index=False))
print("\nSaved: results/b12_clinical_baselines_vs_ml.csv, b12_ml_vs_baseline_delong.csv,")
print("       manuscript_tables/TableS22-S23, figures/fig28_ml_vs_clinical_baselines.png")
