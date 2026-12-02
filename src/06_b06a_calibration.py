# CARE-Diabetes | B6a Calibration, lift and Fisher scores
# Notebook cell 11 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B6a: CALIBRATION, LIFT CURVES, FISHER-SCORE RANKING
#   * calibration on the locked test set: Brier, scaled Brier, ECE,
#     calibration-in-the-large (CITL) and calibration slope
#   * post-hoc Platt recalibration fitted on VALIDATION only, applied to test
#   * cumulative lift / gains curves
#   * Fisher score computed on the TRAINING subset only
# ==========================================================
import statsmodels.api as sm
from sklearn.calibration import calibration_curve

EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))

def calib_stats(y, p, n_bins=10):
    p = np.clip(p, EPS, 1 - EPS)
    brier = brier_score_loss(y, p)
    brier_ref = y.mean() * (1 - y.mean())
    lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                  offset=lp).fit().params[0]
    bins = np.quantile(p, np.linspace(0, 1, n_bins + 1)); bins[0], bins[-1] = 0, 1
    idx = np.clip(np.digitize(p, bins[1:-1]), 0, n_bins - 1)
    ece = sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
              for b in range(n_bins) if (idx == b).any())
    return {"Brier": brier, "Scaled_Brier": 1 - brier / brier_ref, "ECE": ece,
            "CITL": citl, "Calibration_slope": slope,
            "Mean_predicted": p.mean(), "Observed_rate": y.mean()}

# ---------- 1. Platt recalibration fitted on VALIDATION, applied to TEST ----------
y_va = pred_val["y_true"].values
PROB_VAL = {m: pred_val[f"{m}_prob"].values for m in MODEL_NAMES}
PLATT, PROB_RECAL = {}, {}
for m in MODEL_NAMES:
    g = sm.GLM(y_va, sm.add_constant(logit(PROB_VAL[m])), family=sm.families.Binomial()).fit()
    PLATT[m] = {"a": float(g.params[0]), "b": float(g.params[1])}
    PROB_RECAL[m] = 1 / (1 + np.exp(-(g.params[0] + g.params[1] * logit(PROB[m]))))
with open(os.path.join(DIRS["configs"], "exp1_platt_recalibration_validation.json"), "w") as f:
    json.dump(PLATT, f, indent=2)

cal_rows = []
for m in MODEL_NAMES:
    raw, rec = calib_stats(y_te, PROB[m]), calib_stats(y_te, PROB_RECAL[m])
    cal_rows.append({"Model": m, **{f"{k}_raw": v for k, v in raw.items()},
                     **{f"{k}_recalibrated": v for k, v in rec.items()
                        if k != "Observed_rate"},
                     "ROC_AUC_raw": roc_auc_score(y_te, PROB[m]),
                     "ROC_AUC_recalibrated": roc_auc_score(y_te, PROB_RECAL[m])})
cal_df = pd.DataFrame(cal_rows)
cal_df.to_csv(os.path.join(DIRS["results"], "all_models_calibration_metrics.csv"), index=False)
pred_test_recal = pred_test[["row_index", "split", "y_true"]].copy()
for m in MODEL_NAMES:
    pred_test_recal[f"{m}_prob_recalibrated"] = PROB_RECAL[m]
pred_test_recal.to_csv(os.path.join(DIRS["results"], "exp1_test_recalibrated_probabilities.csv"),
                       index=False)

# ---------- 2. Calibration figure ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
for k, (title, P) in enumerate([("(a) As trained (class-weighted)", PROB),
                                 ("(b) After Platt recalibration (fitted on validation)", PROB_RECAL)]):
    top = 0
    for m in MODEL_NAMES:
        fy, fx = calibration_curve(y_te, P[m], n_bins=10, strategy="quantile")
        ax[k].plot(fx, fy, marker="o", ms=3, lw=1.2, color=COLORS[m], label=MODEL_LABEL[m])
        top = max(top, fx.max(), fy.max())
    lim = min(1.0, np.ceil(top * 1.15 * 10) / 10)          # zoom to the populated range
    ax[k].plot([0, lim], [0, lim], ls="--", c="grey", lw=0.8, label="Perfect calibration")
    ax[k].set(xlabel="Mean predicted probability (decile bins)", title=title,
              xlim=(0, lim), ylim=(0, lim))
    ax[k].set_aspect("equal")
    ax[k].spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Observed proportion diabetic")
ax[1].legend(fontsize=7, frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig04_exp1_calibration_curves.png"), dpi=FIG_DPI)
plt.show()

# ---------- 3. Lift / cumulative gains ----------
def lift_table(y, p, n_bins=10):
    order = np.argsort(-p); ys = y[order]
    frac = np.arange(1, len(y) + 1) / len(y)
    gains = np.cumsum(ys) / ys.sum()
    lift = gains / frac
    dec = []
    for q in np.arange(1, n_bins + 1) / n_bins:
        k = int(np.ceil(q * len(y)))
        dec.append({"top_fraction": q, "cum_gain": ys[:k].sum() / ys.sum(),
                    "cum_lift": (ys[:k].sum() / ys.sum()) / q})
    return frac, gains, lift, pd.DataFrame(dec)

lift_rows = []
fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
for m in MODEL_NAMES:
    frac, gains, lift, dec = lift_table(y_te, PROB[m])
    ax[0].plot(frac, gains, color=COLORS[m], lw=1.3, label=MODEL_LABEL[m])
    ax[1].plot(frac[frac >= 0.02], lift[frac >= 0.02], color=COLORS[m], lw=1.3, label=MODEL_LABEL[m])
    dec.insert(0, "Model", m); lift_rows.append(dec)
ax[0].plot([0, 1], [0, 1], ls="--", c="grey", lw=0.8, label="Random")
ax[1].axhline(1, ls="--", c="grey", lw=0.8, label="Random")
ax[0].set(xlabel="Fraction of population (ranked by risk)", ylabel="Fraction of diabetics captured",
          title="(a) Cumulative gains")
ax[1].set(xlabel="Fraction of population (ranked by risk)", ylabel="Cumulative lift",
          title="(b) Lift curve")
for a in ax:
    a.legend(fontsize=7, frameon=False); a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig05_exp1_lift_gain_curves.png"), dpi=FIG_DPI)
plt.show()
lift_df = pd.concat(lift_rows, ignore_index=True)
lift_df.to_csv(os.path.join(DIRS["results"], "exp1_lift_by_decile.csv"), index=False)

# ---------- 4. Fisher score (TRAINING subset only; training-median imputation) ----------
def fisher_score(X, y):
    out = {}
    for c in X.columns:
        x = X[c].values.astype(float); mu = x.mean()
        num = sum((y == k).sum() * (x[y == k].mean() - mu) ** 2 for k in (0, 1))
        den = sum((y == k).sum() * x[y == k].var() for k in (0, 1))
        out[c] = num / den if den > 0 else 0.0
    return pd.Series(out)

X_tr_imp = X_tr[FULL_FEATURES].fillna(X_tr[FULL_FEATURES].median())
fisher = fisher_score(X_tr_imp, y_tr.values).sort_values(ascending=False)
fisher_df = fisher.rename("Fisher_score").rename_axis("Feature").reset_index()
fisher_df["Rank"] = np.arange(1, len(fisher_df) + 1)
fisher_df.to_csv(os.path.join(DIRS["results"], "fisher_score_ranking.csv"), index=False)

fig, ax = plt.subplots(figsize=(6, 4.6))
ax.barh(fisher_df["Feature"][::-1], fisher_df["Fisher_score"][::-1], color="#4C72B0")
ax.set_xlabel("Fisher score (training subset)")
ax.set_title("Fisher-score feature ranking")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig06_fisher_score_ranking.png"), dpi=FIG_DPI)
plt.show()

# ---------- 5. Print ----------
print("Calibration on locked test set (raw = as trained; recalibrated = Platt fitted on validation):")
print(cal_df[["Model", "Brier_raw", "Brier_recalibrated", "ECE_raw", "ECE_recalibrated",
              "CITL_raw", "CITL_recalibrated", "Calibration_slope_raw",
              "Calibration_slope_recalibrated", "Mean_predicted_raw", "Observed_rate_raw",
              "ROC_AUC_raw", "ROC_AUC_recalibrated"]].round(3).to_string(index=False))
print("\nCumulative lift in the top 10% and 20% highest-risk participants:")
print(lift_df[lift_df["top_fraction"].round(2).isin([0.1, 0.2])]
      .pivot(index="Model", columns="top_fraction", values="cum_lift").round(2).to_string())
print("\nFisher-score ranking (training subset):")
print(fisher_df.round(4).to_string(index=False))
print("\nSaved: results/all_models_calibration_metrics.csv, exp1_test_recalibrated_probabilities.csv,")
print("       exp1_lift_by_decile.csv, fisher_score_ranking.csv, configs/exp1_platt_recalibration_validation.json")
print("       figures/fig04_exp1_calibration_curves.png, fig05_exp1_lift_gain_curves.png, fig06_fisher_score_ranking.png")
