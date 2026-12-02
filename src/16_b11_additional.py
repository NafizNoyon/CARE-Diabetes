# CARE-Diabetes | B11 Model updating, decision curves, subgroups, learning curves, conformal prediction
# Notebook cell 31 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B11: ADDITIONAL REVIEWER-ORIENTED ANALYSES (purely additive)
#   1. Model updating for NHANES (30% updating / 70% independent evaluation)
#   2. Decision curve analysis (net benefit)
#   3. Subgroup / fairness analysis (sex, age group)
#   4. Learning curve + events-per-variable (sample-size adequacy)
#   5. Conformal prediction (label-conditional split conformal)
#   * nothing from B1-B10 is modified or overwritten; all outputs use new names
#   * the DiaBD locked test set is only scored; NHANES evaluation part never used for fitting
# ==========================================================
from scipy.special import expit
b11_t0 = time.time()
b11_tables = {}

# ======================= 1. MODEL UPDATING (NHANES) =======================
b11_d = ext_df[ext_df[PRIMARY_Y].notna()].copy()
b11_d["y"] = b11_d[PRIMARY_Y].astype(int)
b11_upd, b11_evl = train_test_split(b11_d, test_size=0.70, random_state=SEED, stratify=b11_d["y"])
pd.DataFrame({"SEQN": b11_d["SEQN"].values,
              "role": np.where(b11_d.index.isin(b11_upd.index), "updating_30pct", "evaluation_70pct")}
             ).to_csv(os.path.join(DIRS["results"], "b11_nhanes_updating_split.csv"), index=False)
y_u, y_e = b11_upd["y"].values, b11_evl["y"].values

def b11_metrics(y, p, thr):
    pt = metric_panel(y, p, (p >= thr).astype(int)); c = calib_stats(y, p)
    return {"ROC_AUC": pt["ROC_AUC"], "PR_AUC": pt["PR_AUC"], "Brier": c["Brier"],
            "Scaled_Brier": c["Scaled_Brier"], "CITL": c["CITL"], "Calibration_slope": c["Calibration_slope"],
            "ECE": c["ECE"], "Threshold": thr, "Sensitivity": pt["Recall_Sensitivity"],
            "Specificity": pt["Specificity"], "PPV": pt["Precision"], "MCC": pt["MCC"]}

upd_rows, b11_P_upd = [], {}
for m, r in exp2.items():
    pu = r["predict"](r["pre"].transform(b11_upd[EXT_FEATURES]))
    pe = r["predict"](r["pre"].transform(b11_evl[EXT_FEATURES]))
    g1 = sm.GLM(y_u, np.ones((len(y_u), 1)), family=sm.families.Binomial(), offset=logit(pu)).fit()
    g2 = sm.GLM(y_u, sm.add_constant(logit(pu)), family=sm.families.Binomial()).fit()
    pe1 = expit(g1.params[0] + logit(pe))
    pu2, pe2 = (expit(g2.params[0] + g2.params[1] * logit(x)) for x in (pu, pe))
    thr0 = r["threshold"]
    thr1 = float(expit(g1.params[0] + logit(np.array([thr0])))[0])             # same decisions as M0
    thr2 = float(expit(g2.params[0] + g2.params[1] * logit(np.array([thr0])))[0])
    thr3 = youden_threshold(y_u, pu2)                                            # updating set only
    for meth, p_, t_ in [("M0 Transported as-is", pe, thr0),
                         ("M1 Recalibration-in-the-large", pe1, thr1),
                         ("M2 Logistic recalibration", pe2, thr2),
                         ("M3 Logistic recalibration + local threshold", pe2, thr3)]:
        upd_rows.append({"Model": m, "Method": meth, **b11_metrics(y_e, p_, t_)})
    b11_P_upd[m] = pe2
# benchmark: a brand-new local LR fitted on the 30% updating set only
loc_pre = make_preprocessor(EXT_FEATURES).fit(b11_upd[EXT_FEATURES])
loc_lr = LogisticRegression(C=1.0, max_iter=5000, random_state=SEED).fit(
    loc_pre.transform(b11_upd[EXT_FEATURES]), y_u)
pl_u = loc_lr.predict_proba(loc_pre.transform(b11_upd[EXT_FEATURES]))[:, 1]
pl_e = loc_lr.predict_proba(loc_pre.transform(b11_evl[EXT_FEATURES]))[:, 1]
upd_rows.append({"Model": "Local_LR_benchmark", "Method": "Benchmark: new LR fitted on NHANES updating set",
                 **b11_metrics(y_e, pl_e, youden_threshold(y_u, pl_u))})
upd = pd.DataFrame(upd_rows)
upd.to_csv(os.path.join(DIRS["results"], "b11_model_updating_nhanes.csv"), index=False)
b11_tables["TableS17_Model_updating_NHANES"] = upd.assign(
    Model=upd["Model"].map(lambda x: MODEL_LABEL.get(x, "Local LR"))).round(3)

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for k, (title, key) in enumerate([("(a) Transported as-is", "raw"), ("(b) After logistic recalibration", "rec")]):
    for m, r in exp2.items():
        pe = r["predict"](r["pre"].transform(b11_evl[EXT_FEATURES]))
        pp = pe if key == "raw" else b11_P_upd[m]
        fy, fx_ = calibration_curve(y_e, pp, n_bins=10, strategy="quantile")
        ax[k].plot(fx_, fy, marker="o", ms=3, lw=1.2, color=COLORS[m], label=MODEL_LABEL[m])
    ax[k].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8)
    ax[k].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability", title=title)
    ax[k].set_aspect("equal"); ax[k].spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Observed proportion (NHANES evaluation 70%)"); ax[1].legend(fontsize=7, frameon=False)
mm = upd[upd["Model"] != "Local_LR_benchmark"]
for j, meth in enumerate(["M0 Transported as-is", "M3 Logistic recalibration + local threshold"]):
    d_ = mm[mm["Method"] == meth].set_index("Model").loc[MODEL_NAMES]
    ax[2].bar(np.arange(8) + (j - 0.5) * 0.38, d_["MCC"], 0.38,
              color=["#BBBBBB", "#4C72B0"][j], label=["Transported", "Updated (M3)"][j])
ax[2].axhline(upd.loc[upd["Model"] == "Local_LR_benchmark", "MCC"].iloc[0], ls="--", c="#C44E52",
              lw=0.9, label="New local LR (benchmark)")
ax[2].set_xticks(range(8), [MODEL_LABEL[m] for m in MODEL_NAMES], rotation=45, ha="right")
ax[2].set_title("(c) MCC on NHANES evaluation set"); ax[2].legend(fontsize=7, frameon=False)
ax[2].spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig23_model_updating_nhanes.png"), dpi=FIG_DPI)
plt.show()

# ======================= 2. DECISION CURVE ANALYSIS =======================
def net_benefit(y, p, ths):
    n = len(y); out = []
    for t in ths:
        pr = p >= t; tp = np.sum(pr & (y == 1)); fp = np.sum(pr & (y == 0))
        out.append(tp / n - fp / n * t / (1 - t))
    return np.array(out)
dca_rows = []
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
for a, (lab, yy, PP, ths) in zip(ax, [
        ("(a) DiaBD locked test - Exp-1 (validation-recalibrated)", y_te, PROB_RECAL, np.arange(0.01, 0.51, 0.01)),
        ("(b) NHANES evaluation 70% - Exp-2 (updated, M2)", y_e, b11_P_upd, np.arange(0.01, 0.61, 0.01))]):
    prev = yy.mean()
    nb_all = prev - (1 - prev) * ths / (1 - ths)
    top = 0
    for m in MODEL_NAMES:
        nb = net_benefit(yy, PP[m], ths); top = max(top, nb.max())
        a.plot(ths, nb, color=COLORS[m], lw=1.2, label=MODEL_LABEL[m])
        for t_, v_ in zip(ths, nb):
            dca_rows.append({"Setting": lab, "Model": m, "Threshold_probability": round(t_, 2), "Net_benefit": v_,
                             "Net_benefit_treat_all": prev - (1 - prev) * t_ / (1 - t_)})
    a.plot(ths, nb_all, color="black", lw=1, ls=":", label="Treat all")
    a.axhline(0, color="grey", lw=1, label="Treat none")
    a.set(ylim=(-0.01, max(top, prev) * 1.15), xlabel="Threshold probability", ylabel="Net benefit", title=lab)
    a.title.set_fontsize(9); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig24_decision_curve_analysis.png"), dpi=FIG_DPI)
plt.show()
dca = pd.DataFrame(dca_rows)
dca.to_csv(os.path.join(DIRS["results"], "b11_decision_curve_net_benefit.csv"), index=False)
b11_tables["TableS18_Decision_curve_net_benefit"] = (
    dca[dca["Threshold_probability"].isin([0.05, 0.10, 0.20, 0.30])]
    .pivot_table(index=["Setting", "Model"], columns="Threshold_probability", values="Net_benefit")
    .round(4).reset_index())

# ======================= 3. SUBGROUP / FAIRNESS =======================
def auc_ci(y, p, B=1000, seed=SEED):
    if y.sum() < 5 or (y == 0).sum() < 5: return (roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan,
                                                   np.nan, np.nan)
    r_ = np.random.RandomState(seed); v = []
    for _ in range(B):
        i = r_.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i): v.append(fast_auc(y[i], p[i]))
    return roc_auc_score(y, p), *np.percentile(v, [2.5, 97.5])

age_te = X_test["age"].values; sex_te = X_test["gender"].values
GROUPS = {"Female": sex_te == 0, "Male": sex_te == 1,
          "Age 21-39": age_te < 40, "Age 40-59": (age_te >= 40) & (age_te < 60), "Age 60-80": age_te >= 60}
sg_rows = []
for m in MODEL_NAMES:
    for g, msk in GROUPS.items():
        yy, pp, pr = y_te[msk], PROB[m][msk], PRED[m][msk]
        a_, lo_, hi_ = auc_ci(yy, pp)
        tn, fp, fn, tp = confusion_matrix(yy, pr, labels=[0, 1]).ravel()
        sg_rows.append({"Model": m, "Subgroup": g, "n": int(msk.sum()), "n_diabetic": int(yy.sum()),
                        "ROC_AUC": a_, "ROC_AUC_CI_low": lo_, "ROC_AUC_CI_high": hi_,
                        "Sensitivity_TPR": tp / (tp + fn) if tp + fn else np.nan,
                        "FPR": fp / (fp + tn) if fp + tn else np.nan,
                        "PPV": tp / (tp + fp) if tp + fp else np.nan,
                        "Brier_recalibrated": brier_score_loss(yy, PROB_RECAL[m][msk])})
sg = pd.DataFrame(sg_rows)
gap_rows = []
for m in MODEL_NAMES:
    s = sg[sg["Model"] == m].set_index("Subgroup")
    gap_rows.append({"Model": m,
                     "Sex_gap_ROC_AUC (M-F)": s.loc["Male", "ROC_AUC"] - s.loc["Female", "ROC_AUC"],
                     "Sex_gap_TPR (equal opportunity)": s.loc["Male", "Sensitivity_TPR"] - s.loc["Female", "Sensitivity_TPR"],
                     "Sex_gap_FPR": s.loc["Male", "FPR"] - s.loc["Female", "FPR"],
                     "Age_max_gap_ROC_AUC": s.loc[["Age 21-39", "Age 40-59", "Age 60-80"], "ROC_AUC"].max()
                                            - s.loc[["Age 21-39", "Age 40-59", "Age 60-80"], "ROC_AUC"].min()})
gaps = pd.DataFrame(gap_rows)
sg.to_csv(os.path.join(DIRS["results"], "b11_subgroup_performance.csv"), index=False)
gaps.to_csv(os.path.join(DIRS["results"], "b11_fairness_gaps.csv"), index=False)
b11_tables["TableS19_Subgroup_fairness"] = sg.assign(Model=sg["Model"].map(MODEL_LABEL)).round(3)
b11_tables["TableS19b_Fairness_gaps"] = gaps.assign(Model=gaps["Model"].map(MODEL_LABEL)).round(3)

fig, ax = plt.subplots(figsize=(9, 4.6))
gl = list(GROUPS)
for j, m in enumerate(MODEL_NAMES):
    s = sg[sg["Model"] == m].set_index("Subgroup").loc[gl]
    yv = np.arange(len(gl)) + (j - 3.5) * 0.09
    ax.errorbar(s["ROC_AUC"], yv, xerr=[s["ROC_AUC"] - s["ROC_AUC_CI_low"], s["ROC_AUC_CI_high"] - s["ROC_AUC"]],
                fmt="o", ms=3, color=COLORS[m], elinewidth=0.7, capsize=1.5, label=MODEL_LABEL[m])
ax.set_yticks(range(len(gl)), [f"{g} (n={int(GROUPS[g].sum())}, dm={int(y_te[GROUPS[g]].sum())})" for g in gl])
ax.axvline(0.5, ls="--", c="grey", lw=0.8); ax.set_xlabel("ROC-AUC (95% bootstrap CI), DiaBD locked test")
ax.set_title("Subgroup performance (Exp-1)"); ax.legend(fontsize=7, frameon=False, ncol=2, loc="lower left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig25_subgroup_fairness.png"), dpi=FIG_DPI)
plt.show()

# ======================= 4. LEARNING CURVE + EPV =======================
LC_MODELS = ["Logistic_Regression", "Random_Forest", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]
LC_FRACS, LC_SEEDS = [0.10, 0.25, 0.50, 0.75, 1.00], [42, 7, 2024]
lc_rows = []
for frac in LC_FRACS:
    for s in LC_SEEDS:
        if frac < 1.0:
            Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=frac, random_state=s, stratify=y_tr)
        else:
            Xs, ys = X_tr, y_tr
        for m in LC_MODELS:
            r = train_variant(m, FULL_FEATURES, Xs, ys, X_val, y_val, "class_weight", seed=s)
            p = r["predict"](r["pre"].transform(X_test[FULL_FEATURES]))
            lc_rows.append({"Model": m, "Train_fraction": frac, "Seed": s, "n_train": len(ys),
                            "events": int(ys.sum()), "EPV": ys.sum() / len(FULL_FEATURES),
                            "ROC_AUC": roc_auc_score(y_te, p), "PR_AUC": average_precision_score(y_te, p)})
    print(f"  learning curve: fraction {frac:.2f} done ({(time.time() - b11_t0) / 60:.1f} min)")
lc = pd.DataFrame(lc_rows)
lc.to_csv(os.path.join(DIRS["results"], "b11_learning_curve.csv"), index=False)
lc_sum = lc.groupby(["Model", "Train_fraction"]).agg(n_train=("n_train", "mean"), events=("events", "mean"),
         EPV=("EPV", "mean"), ROC_AUC_mean=("ROC_AUC", "mean"), ROC_AUC_sd=("ROC_AUC", "std"),
         PR_AUC_mean=("PR_AUC", "mean")).reset_index()
b11_tables["TableS20_Learning_curve_EPV"] = lc_sum.assign(Model=lc_sum["Model"].map(MODEL_LABEL)).round(3)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for m in LC_MODELS:
    d_ = lc_sum[lc_sum["Model"] == m]
    for a, k in zip(ax, ["ROC_AUC", "PR_AUC"]):
        a.errorbar(d_["n_train"], d_[f"{k}_mean"], yerr=d_["ROC_AUC_sd"] if k == "ROC_AUC" else None,
                   marker="o", ms=3, lw=1.2, capsize=2, color=COLORS[m], label=MODEL_LABEL[m])
for a, k in zip(ax, ["ROC-AUC", "PR-AUC"]):
    a.set(xlabel="Training-set size (n participants)", ylabel=f"Locked-test {k}",
          title=f"Learning curve: {k}"); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig26_learning_curve.png"), dpi=FIG_DPI)
plt.show()

# ======================= 5. CONFORMAL PREDICTION =======================
def mondrian_conformal(p_cal, y_cal, p_new, alpha):
    q = {}
    for c in (0, 1):
        s = (1 - p_cal[y_cal == 1]) if c == 1 else p_cal[y_cal == 0]     # non-conformity of true class
        lvl = np.ceil((len(s) + 1) * (1 - alpha)) / len(s)
        q[c] = 1.0 if lvl > 1 else float(np.quantile(s, lvl, method="higher"))
    inc1 = (1 - p_new) <= q[1]; inc0 = p_new <= q[0]
    return inc0, inc1, q
cp_rows = []
for alpha in [0.10, 0.05]:
    for m in MODEL_NAMES:
        inc0, inc1, q = mondrian_conformal(PROB_VAL[m], y_va, PROB[m], alpha)
        cover = np.where(y_te == 1, inc1, inc0)
        single = inc0 ^ inc1; both = inc0 & inc1; empty = ~inc0 & ~inc1
        sing_pred = np.where(inc1 & ~inc0, 1, 0)
        cp_rows.append({"alpha": alpha, "target_coverage": 1 - alpha, "Model": m,
                        "Coverage_overall": cover.mean(), "Coverage_diabetic": cover[y_te == 1].mean(),
                        "Coverage_non_diabetic": cover[y_te == 0].mean(),
                        "Mean_set_size": (inc0.astype(int) + inc1.astype(int)).mean(),
                        "Pct_singleton": single.mean() * 100, "Pct_ambiguous_{0,1}": both.mean() * 100,
                        "Pct_empty": empty.mean() * 100,
                        "Accuracy_among_singletons": (sing_pred[single] == y_te[single]).mean() if single.any() else np.nan,
                        "q_nondiabetic": q[0], "q_diabetic": q[1]})
cp = pd.DataFrame(cp_rows)
cp.to_csv(os.path.join(DIRS["results"], "b11_conformal_prediction.csv"), index=False)
b11_tables["TableS21_Conformal_prediction"] = cp.assign(Model=cp["Model"].map(MODEL_LABEL)).round(3)

c10 = cp[cp["alpha"] == 0.10].set_index("Model").loc[MODEL_NAMES]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
bot = np.zeros(8)
for col, colr, lab in [("Pct_singleton", "#4C72B0", "Single label (confident)"),
                       ("Pct_ambiguous_{0,1}", "#DD8452", "Both labels (refer / uncertain)"),
                       ("Pct_empty", "#BBBBBB", "Empty set")]:
    ax[0].bar(range(8), c10[col], bottom=bot, color=colr, label=lab); bot += c10[col].values
ax[0].set_xticks(range(8), [MODEL_LABEL[m] for m in MODEL_NAMES], rotation=45, ha="right")
ax[0].set_ylabel("% of test patients"); ax[0].set_title("Conformal prediction sets (alpha = 0.10)")
ax[0].legend(fontsize=7, frameon=False)
x_ = np.arange(8)
ax[1].bar(x_ - 0.2, c10["Coverage_diabetic"], 0.4, color="#C44E52", label="Diabetic")
ax[1].bar(x_ + 0.2, c10["Coverage_non_diabetic"], 0.4, color="#4C72B0", label="Non-diabetic")
ax[1].axhline(0.90, ls="--", c="black", lw=0.8, label="Target 0.90")
ax[1].set_xticks(x_, [MODEL_LABEL[m] for m in MODEL_NAMES], rotation=45, ha="right")
ax[1].set_ylim(0.5, 1.02); ax[1].set_title("Class-conditional coverage on locked test")
ax[1].legend(fontsize=7, frameon=False)
for a in ax: a.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig27_conformal_prediction.png"), dpi=FIG_DPI)
plt.show()

# ======================= save tables (added to supplementary package) =======================
for name, t in b11_tables.items():
    t.to_csv(TAB / f"{name}.csv", index=False)
S.update(b11_tables)
write_docx(S, TAB / "CARE_Diabetes_Supplementary_Tables.docx", "CARE-Diabetes - Supplementary tables")

# ======================= print =======================
pd.set_option("display.width", 250)
print(f"\nB11 finished in {(time.time() - b11_t0) / 60:.1f} min")
print(f"\n[1] MODEL UPDATING - NHANES updating n={len(y_u)} / evaluation n={len(y_e)} "
      f"(diabetic {int(y_e.sum())})")
print(upd.pivot_table(index="Model", columns="Method", values="ROC_AUC").round(3).to_string())
print("\nBrier / CITL / slope / MCC on evaluation set:")
print(upd[["Model", "Method", "Brier", "CITL", "Calibration_slope", "Sensitivity", "Specificity", "MCC"]]
      .round(3).to_string(index=False))
print("\n[2] DECISION CURVE - net benefit at selected thresholds:")
print(b11_tables["TableS18_Decision_curve_net_benefit"].to_string(index=False))
print("\n[3] SUBGROUP ROC-AUC (DiaBD test):")
print(sg.pivot(index="Model", columns="Subgroup", values="ROC_AUC").loc[MODEL_NAMES, gl].round(3).to_string())
print("\nFairness gaps:"); print(gaps.round(3).to_string(index=False))
print("\n[4] LEARNING CURVE (mean over 3 seeds) and EPV:")
print(lc_sum.pivot(index="Model", columns="Train_fraction", values="ROC_AUC_mean").round(3).to_string())
print("EPV at 100% training data:", round(y_tr.sum() / len(FULL_FEATURES), 1),
      f"({int(y_tr.sum())} events / {len(FULL_FEATURES)} predictors)")
print("\n[5] CONFORMAL PREDICTION (calibration = validation subset):")
print(cp[["alpha", "Model", "Coverage_overall", "Coverage_diabetic", "Coverage_non_diabetic",
          "Mean_set_size", "Pct_singleton", "Pct_ambiguous_{0,1}", "Accuracy_among_singletons"]]
      .round(3).to_string(index=False))
print("\nSaved: results/b11_*.csv, manuscript_tables/TableS17-S21, figures/fig23-fig27")
