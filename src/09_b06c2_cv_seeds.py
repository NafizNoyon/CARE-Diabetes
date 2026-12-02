# CARE-Diabetes | B6c-2 Cross-validation and seed robustness
# Notebook cell 17 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B6c-2: STRATIFIED 5-FOLD CROSS-VALIDATION (development set only)
#             + MULTI-SEED ROBUSTNESS (locked split, 5 model seeds)
#   * CV never touches the locked test set
#   * inside every fold: 85/15 inner split for early stopping & threshold
# ==========================================================
from sklearn.model_selection import StratifiedKFold

CV_KEYS = ["ROC_AUC", "PR_AUC", "MCC", "Cohen_Kappa", "F1", "Recall_Sensitivity",
           "Specificity", "Brier"]

# ---------- 1. 5-fold CV on the development set (80%) ----------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_rows, t0 = [], time.time()
for fold, (i_fit, i_hold) in enumerate(skf.split(X_train, y_train), 1):
    Xf, yf = X_train.iloc[i_fit], y_train.iloc[i_fit]
    Xh, yh = X_train.iloc[i_hold], y_train.iloc[i_hold]
    Xf_tr, Xf_va, yf_tr, yf_va = train_test_split(Xf, yf, test_size=VAL_SIZE,
                                                  random_state=SEED, stratify=yf)
    for m in MODEL_NAMES:
        r = train_variant(m, FULL_FEATURES, Xf_tr, yf_tr, Xf_va, yf_va, "class_weight")
        prob = r["predict"](r["pre"].transform(Xh[FULL_FEATURES]))
        pt = metric_panel(yh.values, prob, (prob >= r["threshold"]).astype(int))
        cv_rows.append({"Fold": fold, "Model": m, "n_holdout": len(yh),
                        "positives_holdout": int(yh.sum()), **{k: pt[k] for k in CV_KEYS}})
    print(f"  fold {fold}/5 done ({(time.time() - t0) / 60:.1f} min)")
cv = pd.DataFrame(cv_rows)
cv.to_csv(os.path.join(DIRS["results"], "exp1_cv5_fold_results.csv"), index=False)
cv_sum = cv.groupby("Model")[CV_KEYS].agg(["mean", "std"]).loc[MODEL_NAMES]
cv_sum.columns = ["_".join(c) for c in cv_sum.columns]
cv_sum.to_csv(os.path.join(DIRS["results"], "exp1_cv5_summary.csv"))

# ---------- 2. Multi-seed robustness on the locked split ----------
SEEDS = [42, 1, 7, 123, 2024]
ms_rows, t0 = [], time.time()
for s in SEEDS:
    for m in MODEL_NAMES:
        r = train_variant(m, FULL_FEATURES, X_tr, y_tr, X_val, y_val, "class_weight", seed=s)
        prob = r["predict"](r["pre"].transform(X_test[FULL_FEATURES]))
        pt = metric_panel(y_te, prob, (prob >= r["threshold"]).astype(int))
        ms_rows.append({"Seed": s, "Model": m, **{k: pt[k] for k in CV_KEYS}})
    print(f"  seed {s} done ({(time.time() - t0) / 60:.1f} min)")
ms = pd.DataFrame(ms_rows)
ms.to_csv(os.path.join(DIRS["results"], "exp1_multiseed_results.csv"), index=False)
ms_sum = ms.groupby("Model")[CV_KEYS].agg(["mean", "std", "min", "max"]).loc[MODEL_NAMES]
ms_sum.columns = ["_".join(c) for c in ms_sum.columns]
ms_sum.to_csv(os.path.join(DIRS["results"], "exp1_multiseed_summary.csv"))

# reproducibility check: seed 42 must reproduce the B4/B5 primary models exactly
chk = ms[ms["Seed"] == 42].set_index("Model")["ROC_AUC"] - metrics_exp1.set_index("Model")["ROC_AUC"]
print("\nReproducibility check (seed 42 re-run minus B5 ROC-AUC):")
print(chk.round(6).to_string())

# ---------- 3. Figures ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, k in zip(ax, ["ROC_AUC", "MCC"]):
    data = [cv[cv["Model"] == m][k].values for m in MODEL_NAMES]
    bp = a.boxplot(data, patch_artist=True, widths=0.55, medianprops={"color": "black"})
    for patch, m in zip(bp["boxes"], MODEL_NAMES):
        patch.set_facecolor(COLORS[m]); patch.set_alpha(0.75)
    for j, d in enumerate(data, 1):
        a.scatter(np.full(len(d), j), d, s=9, color="black", zorder=3)
    a.set_xticks(range(1, len(MODEL_NAMES) + 1), [MODEL_LABEL[m] for m in MODEL_NAMES],
                 rotation=45, ha="right")
    a.set_title(f"Stratified 5-fold CV (development set): {k.replace('_', '-')}", fontsize=9)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "figS02_cv5_boxplots.png"), dpi=FIG_DPI)
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, k in zip(ax, ["ROC_AUC", "MCC"]):
    mu, sd = ms_sum[f"{k}_mean"], ms_sum[f"{k}_std"]
    a.bar(range(len(MODEL_NAMES)), mu, yerr=sd, capsize=3,
          color=[COLORS[m] for m in MODEL_NAMES], alpha=0.85)
    for j, m in enumerate(MODEL_NAMES):
        a.scatter(np.full(len(SEEDS), j), ms[ms["Model"] == m][k], s=9, color="black", zorder=3)
    a.set_xticks(range(len(MODEL_NAMES)), [MODEL_LABEL[m] for m in MODEL_NAMES],
                 rotation=45, ha="right")
    a.set_ylim(max(0, (mu - sd).min() - 0.1), min(1, (mu + sd).max() + 0.05))
    a.set_title(f"Test-set {k.replace('_', '-')} across {len(SEEDS)} model seeds (mean ± SD)",
                fontsize=9)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "figS03_multiseed_robustness.png"), dpi=FIG_DPI)
plt.show()

# ---------- 4. Print ----------
f2 = lambda d, k: d[f"{k}_mean"].map("{:.3f}".format) + " ± " + d[f"{k}_std"].map("{:.3f}".format)
print("\n5-fold CV on development set (mean ± SD over folds):")
print(pd.DataFrame({k: f2(cv_sum, k) for k in ["ROC_AUC", "PR_AUC", "MCC", "F1",
                    "Recall_Sensitivity", "Specificity", "Brier"]}).to_string())
print(f"\nMulti-seed on locked test set (mean ± SD over seeds {SEEDS}):")
print(pd.DataFrame({k: f2(ms_sum, k) for k in ["ROC_AUC", "PR_AUC", "MCC", "F1",
                    "Recall_Sensitivity", "Specificity"]}).to_string())
print("\nSaved: results/exp1_cv5_fold_results.csv, exp1_cv5_summary.csv,")
print("       exp1_multiseed_results.csv, exp1_multiseed_summary.csv")
print("       figures/figS02_cv5_boxplots.png, figS03_multiseed_robustness.png")
