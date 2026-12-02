# CARE-Diabetes | B5 Locked test-set evaluation and statistical comparison
# Notebook cell 9 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B5: EXP-1 — LOCKED TEST-SET EVALUATION
#   * full metric panel at the VALIDATION-selected threshold
#   * 95% bootstrap CIs (2,000 paired resamples)
#   * McNemar (pairwise), paired permutation test (PRT), DeLong; Holm correction
#   * ROC / PR curves and 8 confusion matrices (600 dpi)
# ==========================================================
from itertools import combinations
from scipy.stats import rankdata, norm
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             roc_curve, precision_recall_curve, confusion_matrix,
                             classification_report)

N_BOOT, N_PERM = 2000, 5000
MODEL_LABEL = {"Logistic_Regression": "LR", "Random_Forest": "RF", "AdaBoost": "AdaBoost",
               "XGBoost": "XGBoost", "CatBoost": "CatBoost", "LightGBM": "LightGBM",
               "LSTM": "LSTM", "BiLSTM": "BiLSTM"}
COLORS = dict(zip(MODEL_NAMES, ["#4C72B0", "#55A868", "#C44E52", "#8172B2",
                                "#CCB974", "#64B5CD", "#E17C05", "#7F7F7F"]))

def fbeta(p, r, b):
    return 0.0 if (p + r) == 0 else (1 + b**2) * p * r / (b**2 * p + r)

def metric_panel(y, prob, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    acc  = (tp + tn) / len(y)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec  = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    den  = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc  = (tp * tn - fp * fn) / den if den else 0.0
    pe   = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / len(y) ** 2
    kap  = (acc - pe) / (1 - pe) if pe != 1 else 0.0
    return {"Accuracy": acc, "Precision": prec, "Recall_Sensitivity": rec,
            "Specificity": spec, "F1": fbeta(prec, rec, 1), "F0.2": fbeta(prec, rec, 0.2),
            "F0.5": fbeta(prec, rec, 0.5), "MCC": mcc, "Cohen_Kappa": kap,
            "ROC_AUC": roc_auc_score(y, prob), "PR_AUC": average_precision_score(y, prob),
            "Brier": brier_score_loss(y, prob),
            "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn)}

y_te = pred_test["y_true"].values
PROB = {m: pred_test[f"{m}_prob"].values for m in MODEL_NAMES}
PRED = {m: pred_test[f"{m}_pred"].values for m in MODEL_NAMES}

# ---------- 1. Point estimates + paired bootstrap CIs ----------
rng = np.random.RandomState(SEED)
boot_idx = []
while len(boot_idx) < N_BOOT:
    idx = rng.randint(0, len(y_te), len(y_te))
    if 0 < y_te[idx].sum() < len(idx):
        boot_idx.append(idx)

CI_METRICS = ["Accuracy", "Precision", "Recall_Sensitivity", "Specificity", "F1", "F0.2",
              "F0.5", "MCC", "Cohen_Kappa", "ROC_AUC", "PR_AUC", "Brier"]
rows, boot_store = [], {}
for m in MODEL_NAMES:
    point = metric_panel(y_te, PROB[m], PRED[m])
    B = pd.DataFrame([metric_panel(y_te[i], PROB[m][i], PRED[m][i]) for i in boot_idx])[CI_METRICS]
    boot_store[m] = B
    row = {"Model": m, "Threshold_from_validation": THRESHOLDS_EXP1[m], **point}
    for k in CI_METRICS:
        row[f"{k}_CI_low"], row[f"{k}_CI_high"] = np.percentile(B[k], [2.5, 97.5])
    rows.append(row)
    # per-model metrics file inside the model project
    pd.DataFrame([row]).to_csv(Path(OUT) / EXP1 / f"{m}_Project" / "06_results" / "metrics" /
                               "test_metrics.csv", index=False)

metrics_exp1 = pd.DataFrame(rows)
metrics_exp1.to_csv(os.path.join(DIRS["results"], "exp1_test_metrics_with_CI.csv"), index=False)

# Manuscript-style table: estimate (95% CI)
fmt = lambda r, k: f"{r[k]:.3f} ({r[k+'_CI_low']:.3f}-{r[k+'_CI_high']:.3f})"
table2 = pd.DataFrame({"Model": metrics_exp1["Model"].map(MODEL_LABEL),
                       **{k: [fmt(r, k) for _, r in metrics_exp1.iterrows()] for k in CI_METRICS}})
table2.to_csv(os.path.join(DIRS["results"], "table2_exp1_test_performance.csv"), index=False)

# ---------- 2. Classification reports (requirement file) ----------
cr_rows = []
for m in MODEL_NAMES:
    cr = classification_report(y_te, PRED[m], labels=[0, 1],
                               target_names=["Non-diabetic", "Diabetic"],
                               output_dict=True, zero_division=0)
    for cls, d in cr.items():
        if isinstance(d, dict):
            cr_rows.append({"Model": m, "Class": cls, **d})
        else:
            cr_rows.append({"Model": m, "Class": cls, "precision": np.nan, "recall": np.nan,
                            "f1-score": d, "support": len(y_te)})
pd.DataFrame(cr_rows).to_csv(os.path.join(DIRS["results"],
                             "all_models_classification_reports.csv"), index=False)

# ---------- 3. Pairwise statistical tests ----------
def fast_auc(y, s):
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def delong_test(y, s1, s2):
    """DeLong et al. (1988) paired ROC-AUC test; fast algorithm of Sun & Xu (2014)."""
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, V10, V01 = [], [], []
    for s in (s1, s2):
        tx, ty, tz = rankdata(s[pos]), rankdata(s[neg]), rankdata(s)
        aucs.append((tz[pos].sum() - m * (m + 1) / 2) / (m * n))
        V10.append((tz[pos] - tx) / n)
        V01.append(1 - (tz[neg] - ty) / m)
    S = np.cov(np.vstack(V10)) / m + np.cov(np.vstack(V01)) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0] - aucs[1], 2 * norm.sf(abs(z))

def mcc_np(y, p):
    tp = np.sum((p == 1) & (y == 1)); tn = np.sum((p == 0) & (y == 0))
    fp = np.sum((p == 1) & (y == 0)); fn = np.sum((p == 0) & (y == 1))
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / den if den else 0.0

def paired_permutation(y, a, b, stat, n_perm=N_PERM, seed=SEED):
    """Paired permutation (randomisation) test: per-patient swap of the two models' outputs."""
    r = np.random.RandomState(seed)
    obs = stat(y, a) - stat(y, b)
    cnt = 0
    for _ in range(n_perm):
        sw = r.rand(len(y)) < 0.5
        aa, bb = np.where(sw, b, a), np.where(sw, a, b)
        cnt += abs(stat(y, aa) - stat(y, bb)) >= abs(obs) - 1e-12
    return obs, (cnt + 1) / (n_perm + 1)

# percentile ranks make scores of different models exchangeable (AUC is rank-invariant)
RANKP = {m: rankdata(PROB[m]) / len(y_te) for m in MODEL_NAMES}

test_rows = []
for a, b in combinations(MODEL_NAMES, 2):
    b01 = int(np.sum((PRED[a] == y_te) & (PRED[b] != y_te)))   # a correct, b wrong
    b10 = int(np.sum((PRED[a] != y_te) & (PRED[b] == y_te)))   # a wrong, b correct
    exact = (b01 + b10) < 25
    mc = mcnemar([[0, b01], [b10, 0]], exact=exact, correction=not exact)
    d_auc, p_delong = delong_test(y_te, PROB[a], PROB[b])
    _, p_prt_auc = paired_permutation(y_te, RANKP[a], RANKP[b], fast_auc)
    d_mcc, p_prt_mcc = paired_permutation(y_te, PRED[a], PRED[b], mcc_np)
    test_rows.append({"Model_A": a, "Model_B": b,
                      "McNemar_b01_Acorrect_Bwrong": b01, "McNemar_b10_Awrong_Bcorrect": b10,
                      "McNemar_method": "exact binomial" if exact else "chi-square (continuity)",
                      "McNemar_stat": float(mc.statistic), "McNemar_p": float(mc.pvalue),
                      "Delta_ROC_AUC": d_auc, "DeLong_p": p_delong, "PRT_ROC_AUC_p": p_prt_auc,
                      "Delta_MCC": d_mcc, "PRT_MCC_p": p_prt_mcc})
tests = pd.DataFrame(test_rows)
for col in ["McNemar_p", "DeLong_p", "PRT_ROC_AUC_p", "PRT_MCC_p"]:
    tests[col.replace("_p", "_p_Holm")] = multipletests(tests[col], method="holm")[1]
tests.to_csv(os.path.join(DIRS["results"], "exp1_pairwise_statistical_tests.csv"), index=False)

# ---------- 4. Figures (600 dpi) ----------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for m in MODEL_NAMES:
    fpr, tpr, _ = roc_curve(y_te, PROB[m])
    ax[0].plot(fpr, tpr, color=COLORS[m], lw=1.4,
               label=f"{MODEL_LABEL[m]} (AUC {metrics_exp1.set_index('Model').loc[m,'ROC_AUC']:.3f})")
    pr, rc, _ = precision_recall_curve(y_te, PROB[m])
    ax[1].plot(rc, pr, color=COLORS[m], lw=1.4,
               label=f"{MODEL_LABEL[m]} (AP {metrics_exp1.set_index('Model').loc[m,'PR_AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
ax[1].axhline(y_te.mean(), ls="--", c="grey", lw=0.8, label=f"Prevalence ({y_te.mean():.3f})")
ax[0].set(xlabel="1 - Specificity", ylabel="Sensitivity", title="(a) ROC curves")
ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-recall curves")
for a in ax:
    a.legend(fontsize=7, frameon=False, loc="lower right" if a is ax[0] else "upper right")
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig02_exp1_roc_pr_curves.png"), dpi=FIG_DPI)
plt.show()

fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
for a, m in zip(axes.ravel(), MODEL_NAMES):
    cm = confusion_matrix(y_te, PRED[m], labels=[0, 1])
    cmn = cm / cm.sum(axis=1, keepdims=True)            # row-normalised (sensitivity/specificity)
    a.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            a.text(j, i, f"{cm[i, j]}\n({cmn[i, j] * 100:.1f}%)", ha="center",
                   va="center", fontsize=8, color="white" if cmn[i, j] > 0.5 else "black")
    a.set_xticks([0, 1], ["Non-diab.", "Diabetic"]); a.set_yticks([0, 1], ["Non-diab.", "Diabetic"])
    a.set_title(f"{MODEL_LABEL[m]} (t={THRESHOLDS_EXP1[m]:.2f})", fontsize=9)
    a.set_xlabel("Predicted", fontsize=8); a.set_ylabel("Actual", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig03_exp1_confusion_matrices.png"), dpi=FIG_DPI)
plt.show()

# ---------- 5. Print ----------
pd.set_option("display.width", 250)
show = ["Model", "Accuracy", "Precision", "Recall_Sensitivity", "Specificity", "F1", "F0.2",
        "F0.5", "MCC", "Cohen_Kappa", "ROC_AUC", "PR_AUC", "Brier", "TP", "FP", "FN", "TN"]
print(f"LOCKED TEST SET: n={len(y_te)}, diabetic={int(y_te.sum())} | thresholds from validation\n")
print(metrics_exp1[show].round(3).to_string(index=False))
print("\nTable 2 (estimate, 95% bootstrap CI) - key metrics:")
print(table2[["Model", "ROC_AUC", "PR_AUC", "MCC", "Cohen_Kappa", "F1", "Brier"]].to_string(index=False))
print("\nPairwise tests (Holm-adjusted p):")
print(tests[["Model_A", "Model_B", "Delta_ROC_AUC", "DeLong_p_Holm", "PRT_ROC_AUC_p_Holm",
             "Delta_MCC", "PRT_MCC_p_Holm", "McNemar_p_Holm"]].round(4).to_string(index=False))
print("\nSaved: results/exp1_test_metrics_with_CI.csv, table2_exp1_test_performance.csv,")
print("       all_models_classification_reports.csv, exp1_pairwise_statistical_tests.csv")
print("       figures/fig02_exp1_roc_pr_curves.png, fig03_exp1_confusion_matrices.png")
