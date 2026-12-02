# CARE-Diabetes | B7a SHAP, LIME and permutation importance
# Notebook cell 19 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B7a: EXPLAINABILITY — SHAP (global + local), LIME, PERMUTATION IMPORTANCE
#   * explanations are computed in the ORIGINAL feature units
#     (training-median imputation; model pipeline applied inside the wrapper)
#   * SHAP for all 8 models: model-agnostic Permutation SHAP (same background,
#     same explained sample) -> comparable global importance
#   * reference model (highest mean 5-fold CV ROC-AUC among tree ensembles, chosen
#     WITHOUT the test set): exact TreeSHAP on the full test set + local cases
#   * SHAP/LIME show associations learned by the model, NOT causal effects
# ==========================================================
import shap, warnings
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
warnings.filterwarnings("ignore")
shap_rng = np.random.RandomState(SEED)

FEATURE_LABEL = {"age": "Age", "gender": "Gender (male)", "pulse_rate": "Pulse rate",
                 "systolic_bp": "Systolic BP", "diastolic_bp": "Diastolic BP",
                 "glucose": "Glucose", "height": "Height", "weight": "Weight", "bmi": "BMI",
                 "family_diabetes": "Family history of diabetes", "hypertensive": "Hypertension",
                 "family_hypertension": "Family history of hypertension",
                 "cardiovascular_disease": "Cardiovascular disease", "stroke": "Stroke"}

def raw_imputer(features):
    med = X_tr[features].median()                      # TRAINING medians only
    return lambda X: X[features].fillna(med)

def make_raw_predict(r, features):
    return lambda A: r["predict"](r["pre"].transform(pd.DataFrame(np.asarray(A, float),
                                                                 columns=features)))

def explain_set(fitted, features, tag, n_explain=300, n_background=50, max_evals=None):
    """Permutation-SHAP for every model + permutation importance (ROC-AUC drop)."""
    imp = raw_imputer(features)
    bg  = imp(X_tr).sample(n_background, random_state=SEED).values
    # stratified explanation sample from the locked test set
    Xt  = imp(X_test)
    idx = (pd.Series(y_test.values, index=X_test.index)
             .groupby(y_test.values, group_keys=False)
             .apply(lambda s: s.sample(int(round(n_explain * len(s) / len(y_test))),
                                       random_state=SEED)).index)
    Xe = Xt.loc[idx]
    masker = shap.maskers.Independent(bg, max_samples=n_background)
    me = max_evals or (4 * len(features) + 1)
    shap_global, shap_store = {}, {}
    for m, r in fitted.items():
        expl = shap.PermutationExplainer(make_raw_predict(r, features), masker, seed=SEED)
        sv = expl(Xe.values, max_evals=me, silent=True)
        shap_store[m] = sv.values
        shap_global[m] = np.abs(sv.values).mean(0)
    g = pd.DataFrame(shap_global, index=features)
    g.to_csv(os.path.join(DIRS["results"], f"{tag}_shap_global_mean_abs_8models.csv"))
    # permutation importance on the locked test set (ROC-AUC decrease, 10 repeats)
    perm = {}
    for m, r in fitted.items():
        f = make_raw_predict(r, features)
        base = roc_auc_score(y_te, f(Xt.values))
        drops = []
        for j in range(len(features)):
            d = []
            for rep in range(10):
                Xp = Xt.values.copy()
                Xp[:, j] = np.random.RandomState(SEED + rep).permutation(Xp[:, j])
                d.append(base - roc_auc_score(y_te, f(Xp)))
            drops.append((np.mean(d), np.std(d)))
        perm[m] = drops
    pm = pd.DataFrame({m: [d[0] for d in v] for m, v in perm.items()}, index=features)
    ps = pd.DataFrame({m: [d[1] for d in v] for m, v in perm.items()}, index=features)
    pm.to_csv(os.path.join(DIRS["results"], f"{tag}_permutation_importance_rocauc_drop.csv"))
    ps.to_csv(os.path.join(DIRS["results"], f"{tag}_permutation_importance_rocauc_drop_sd.csv"))
    return g, pm, shap_store, Xe

def heatmap(mat, title, path, cbar_label):
    norm = mat / mat.max(axis=0).replace(0, 1)            # normalise within each model
    order = norm.mean(1).sort_values(ascending=False).index
    norm = norm.loc[order]
    fig, ax = plt.subplots(figsize=(1.0 * len(mat.columns) + 3, 0.38 * len(mat) + 1.4))
    im = ax.imshow(norm.values, cmap="viridis", aspect="auto", vmin=0, vmax=1)
    ax.set_yticks(range(len(norm)), [FEATURE_LABEL.get(f, f) for f in norm.index])
    ax.set_xticks(range(len(norm.columns)), [MODEL_LABEL[m] for m in norm.columns],
                  rotation=45, ha="right")
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            ax.text(j, i, f"{norm.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if norm.values[i, j] < 0.6 else "black")
    fig.colorbar(im, ax=ax, fraction=0.03, label=cbar_label)
    ax.set_title(title, fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=FIG_DPI); plt.show()

# ---------- 1. Global SHAP + permutation importance for all 8 models ----------
t0 = time.time()
shap_g1, perm_g1, shap_store1, Xe1 = explain_set(exp1, FULL_FEATURES, "exp1")
print(f"Permutation-SHAP and permutation importance done ({(time.time() - t0) / 60:.1f} min)")
heatmap(shap_g1, "Global SHAP importance (mean |SHAP|, normalised within model)",
        os.path.join(DIRS["figures"], "fig10_exp1_shap_global_8models.png"), "Relative mean |SHAP|")
heatmap(perm_g1.clip(lower=0), "Permutation importance (ROC-AUC decrease, normalised within model)",
        os.path.join(DIRS["figures"], "fig11_exp1_permutation_importance_8models.png"),
        "Relative ROC-AUC decrease")

# rank agreement between models (Kendall/Spearman of SHAP importance)
rank_corr = shap_g1.corr(method="spearman")
rank_corr.to_csv(os.path.join(DIRS["results"], "exp1_shap_rank_agreement_spearman.csv"))

# ---------- 2. Reference model: exact TreeSHAP on the full locked test set ----------
TREE_MODELS = ["Random_Forest", "XGBoost", "CatBoost", "LightGBM"]
REF_MODEL = cv_sum.loc[TREE_MODELS, "ROC_AUC_mean"].idxmax()     # chosen without test data
print(f"Reference model for detailed SHAP/LIME: {REF_MODEL} "
      f"(highest mean 5-fold CV ROC-AUC among tree ensembles = {cv_sum.loc[REF_MODEL, 'ROC_AUC_mean']:.3f})")
ref = exp1[REF_MODEL]
A_te = ref["pre"].transform(X_test[FULL_FEATURES])
pre_names = list(ref["pre"].get_feature_names_out())          # column order inside the pipeline
texp = shap.TreeExplainer(ref["model"])
sv_raw = texp.shap_values(A_te)
if isinstance(sv_raw, list):            sv_raw = sv_raw[1]
elif np.ndim(sv_raw) == 3:              sv_raw = sv_raw[:, :, 1]
base_val = texp.expected_value
base_val = float(np.ravel(base_val)[-1])
sv_df = pd.DataFrame(sv_raw, columns=pre_names)[FULL_FEATURES]   # back to canonical order
Xt_raw = raw_imputer(FULL_FEATURES)(X_test)
shap_ref = shap.Explanation(values=sv_df.values, base_values=np.full(len(sv_df), base_val),
                            data=Xt_raw.values,
                            feature_names=[FEATURE_LABEL[f] for f in FULL_FEATURES])
out_space = "log-odds" if REF_MODEL in ("XGBoost", "LightGBM", "CatBoost") else "probability"
sv_df.assign(row_index=X_test.index.values, y_true=y_te).to_csv(
    os.path.join(DIRS["results"], f"exp1_treeshap_values_{REF_MODEL}.csv"), index=False)

plt.figure()
shap.plots.beeswarm(shap_ref, max_display=14, show=False)
plt.title(f"SHAP summary - {MODEL_LABEL[REF_MODEL]} (TreeSHAP, locked test set, {out_space})", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(DIRS["figures"], "fig12_shap_beeswarm_reference.png"),
                                dpi=FIG_DPI, bbox_inches="tight"); plt.show()

plt.figure()
shap.plots.bar(shap_ref, max_display=14, show=False)
plt.title(f"Mean |SHAP| - {MODEL_LABEL[REF_MODEL]}", fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(DIRS["figures"], "fig13_shap_bar_reference.png"),
                                dpi=FIG_DPI, bbox_inches="tight"); plt.show()

# dependence plots for the four most important features
top4 = sv_df.abs().mean().sort_values(ascending=False).index[:4]
fig, axes = plt.subplots(1, 4, figsize=(14, 3.4))
for a, f in zip(axes, top4):
    a.scatter(Xt_raw[f], sv_df[f], c=y_te, cmap="coolwarm", s=7, alpha=0.7)
    a.axhline(0, c="grey", lw=0.6, ls="--")
    a.set_xlabel(FEATURE_LABEL[f]); a.set_ylabel("SHAP value")
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"SHAP dependence - {MODEL_LABEL[REF_MODEL]} (red = diabetic, blue = non-diabetic)",
             fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig14_shap_dependence_top4.png"),
                                dpi=FIG_DPI); plt.show()

# ---------- 3. Local explanations: TP (highest risk), FN, FP ----------
p_ref = ref["predict"](A_te); pr_ref = (p_ref >= ref["threshold"]).astype(int)
cases = {}
tp = np.where((pr_ref == 1) & (y_te == 1))[0]; fn = np.where((pr_ref == 0) & (y_te == 1))[0]
fp = np.where((pr_ref == 1) & (y_te == 0))[0]
if len(tp): cases["TP_highest_risk"] = tp[np.argmax(p_ref[tp])]
if len(fn): cases["FN_missed_diabetic"] = fn[np.argmax(p_ref[fn])]
if len(fp): cases["FP_false_alarm"] = fp[np.argmax(p_ref[fp])]

for k, (name, i) in enumerate(cases.items()):
    plt.figure()
    shap.plots.waterfall(shap_ref[i], max_display=10, show=False)
    plt.title(f"{name.replace('_', ' ')}: predicted risk {p_ref[i]:.2f}, "
              f"threshold {ref['threshold']:.2f}, true = {'diabetic' if y_te[i] else 'non-diabetic'}",
              fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(DIRS["figures"], f"fig15{'abc'[k]}_shap_local_{name}.png"),
                dpi=FIG_DPI, bbox_inches="tight"); plt.show()

# LIME for the same cases (original units; training data as reference distribution)
lime_exp = LimeTabularExplainer(
    training_data=raw_imputer(FULL_FEATURES)(X_tr).values, feature_names=FULL_FEATURES,
    class_names=["Non-diabetic", "Diabetic"], mode="classification",
    categorical_features=[FULL_FEATURES.index(f) for f in BIN], discretize_continuous=True,
    random_state=SEED)
f_ref = make_raw_predict(ref, FULL_FEATURES)
lime_rows, agree_rows = [], []
fig, axes = plt.subplots(1, len(cases), figsize=(5.2 * len(cases), 4.2))
axes = np.atleast_1d(axes)
for a, (name, i) in zip(axes, cases.items()):
    e = lime_exp.explain_instance(Xt_raw.values[i], lambda A: np.c_[1 - f_ref(A), f_ref(A)],
                                  num_features=10, num_samples=5000)
    lst = e.as_list(label=1)
    for rule, w in lst:
        lime_rows.append({"Case": name, "row_index": int(X_test.index[i]), "Rule": rule, "Weight": w})
    lw = {FULL_FEATURES[j]: w for j, w in e.as_map()[1]}
    common = [f for f in FULL_FEATURES if f in lw]
    rho = spearmanr([abs(lw[f]) for f in common], [abs(sv_df.iloc[i][f]) for f in common])[0]
    agree_rows.append({"Case": name, "n_features_compared": len(common),
                       "Spearman_abs_LIME_vs_abs_SHAP": rho})
    rules, ws = zip(*lst[::-1])
    a.barh(range(len(ws)), ws, color=["#C44E52" if w > 0 else "#4C72B0" for w in ws])
    a.set_yticks(range(len(ws)), rules, fontsize=7); a.axvline(0, c="grey", lw=0.6)
    a.set_title(f"{name.replace('_', ' ')} (risk {p_ref[i]:.2f})", fontsize=9)
    a.set_xlabel("LIME weight (towards diabetic)")
    a.spines[["top", "right"]].set_visible(False)
fig.suptitle(f"LIME local explanations - {MODEL_LABEL[REF_MODEL]}", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(DIRS["figures"], "fig16_lime_local_cases.png"),
                                dpi=FIG_DPI); plt.show()
pd.DataFrame(lime_rows).to_csv(os.path.join(DIRS["results"], "exp1_lime_local_explanations.csv"),
                               index=False)
pd.DataFrame(agree_rows).to_csv(os.path.join(DIRS["results"], "exp1_lime_shap_agreement.csv"),
                                index=False)

# ---------- 4. Print ----------
print("\nGlobal mean |SHAP| (probability scale, Permutation SHAP on", len(Xe1), "test cases):")
print(shap_g1.loc[shap_g1.mean(1).sort_values(ascending=False).index].round(4).to_string())
print("\nPermutation importance (ROC-AUC decrease on locked test set):")
print(perm_g1.loc[perm_g1.mean(1).sort_values(ascending=False).index].round(4).to_string())
print("\nBetween-model agreement of SHAP rankings (Spearman), mean off-diagonal =",
      round(rank_corr.values[np.triu_indices(len(rank_corr), 1)].mean(), 3))
print(f"\nLocal cases ({REF_MODEL}):", {k: int(X_test.index[i]) for k, i in cases.items()})
print(pd.DataFrame(agree_rows).round(3).to_string(index=False))
print("\nSaved: results/exp1_shap_global_mean_abs_8models.csv, exp1_permutation_importance_*.csv,")
print(f"       exp1_treeshap_values_{REF_MODEL}.csv, exp1_lime_local_explanations.csv, exp1_lime_shap_agreement.csv")
print("       figures/fig10-fig16 (SHAP global, permutation, beeswarm, bar, dependence, local, LIME)")
