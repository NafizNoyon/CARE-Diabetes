# CARE-Diabetes | B7b HyperSHAP
# Notebook cell 21 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B7b: HyperSHAP — HYPER-PARAMETER IMPORTANCE / TUNABILITY
#   HyperSHAP (Wever et al., 2025; package `hypershap`) explains hyper-parameter
#   optimisation with Shapley values and interactions.
#   * Our primary models use PRE-SPECIFIED hyper-parameters (no test-set tuning).
#   * Here we quantify how much VALIDATION ROC-AUC could change by tuning each
#     hyper-parameter (tunability game) and which hyper-parameters explain the gap
#     between the pre-specified and the best sampled configuration (ablation game).
#   * Only TRAIN (fit) and VALIDATION (score) are used; the locked test set is untouched.
# ==========================================================
try:
    from hypershap import HyperSHAP, ExplanationTask
except ImportError:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "hypershap"])
    from hypershap import HyperSHAP, ExplanationTask
from ConfigSpace import ConfigurationSpace, Float, Integer

N_HPO = 80                                       # random configurations per model (+ default)
A_tr_full = make_preprocessor(FULL_FEATURES).fit(X_tr[FULL_FEATURES])
A_tr_hp, A_va_hp = A_tr_full.transform(X_tr[FULL_FEATURES]), A_tr_full.transform(X_val[FULL_FEATURES])
SPW = float((y_tr == 0).sum() / (y_tr == 1).sum())

def space_xgb():
    cs = ConfigurationSpace(seed=SEED)
    cs.add([Integer("n_estimators", (100, 1500), default=800, log=True),
            Float("learning_rate", (0.01, 0.3), default=0.03, log=True),
            Integer("max_depth", (2, 10), default=4),
            Float("subsample", (0.5, 1.0), default=0.8),
            Float("colsample_bytree", (0.5, 1.0), default=0.8),
            Float("min_child_weight", (1.0, 20.0), default=1.0, log=True),
            Float("reg_lambda", (0.01, 10.0), default=1.0, log=True)])
    return cs

def eval_xgb(c):
    mdl = XGBClassifier(**dict(c), scale_pos_weight=SPW, eval_metric="logloss",
                        random_state=SEED, n_jobs=-1).fit(A_tr_hp, y_tr)
    return roc_auc_score(y_val, mdl.predict_proba(A_va_hp)[:, 1])

def space_rf():
    cs = ConfigurationSpace(seed=SEED)
    cs.add([Integer("n_estimators", (100, 1000), default=500, log=True),
            Float("max_features", (0.1, 1.0), default=0.27),        # ~ sqrt(14)/14
            Integer("min_samples_leaf", (1, 30), default=2, log=True),
            Integer("max_depth", (2, 40), default=40, log=True)])     # 40 ~ unlimited here
    return cs

def eval_rf(c):
    mdl = RandomForestClassifier(**dict(c), class_weight="balanced", random_state=SEED,
                                 n_jobs=-1).fit(A_tr_hp, y_tr)
    return roc_auc_score(y_val, mdl.predict_proba(A_va_hp)[:, 1])

hs_rows, hs_summary, t0 = [], [], time.time()
fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
for row_i, (mname, space_fn, eval_fn) in enumerate([("XGBoost", space_xgb, eval_xgb),
                                                    ("Random_Forest", space_rf, eval_rf)]):
    cs = space_fn()
    default = cs.get_default_configuration()
    configs = [default] + list(cs.sample_configuration(N_HPO))
    data = [(c, float(eval_fn(c))) for c in configs]
    pd.DataFrame([{**dict(c), "val_roc_auc": s} for c, s in data]).to_csv(
        os.path.join(DIRS["results"], f"hypershap_{mname}_hpo_runs_validation.csv"), index=False)
    best_c, best_s = max(data, key=lambda t: t[1])
    task = ExplanationTask.from_data(config_space=cs, data=data)
    hs = HyperSHAP(task)
    iv_tun = hs.get_interaction_values_with_names(hs.tunability(baseline_config=default, order=2))
    iv_abl = hs.get_interaction_values_with_names(hs.ablation(config_of_interest=best_c,
                                                              baseline_config=default, order=2))
    for game, iv in [("Tunability", iv_tun), ("Ablation_default_to_best", iv_abl)]:
        for k, v in iv.items():
            hs_rows.append({"Model": mname, "Game": game,
                            "Term": "baseline" if len(k) == 0 else " x ".join(k),
                            "Order": len(k), "Value": float(v)})
    hs_summary.append({"Model": mname, "n_configs_evaluated": len(data),
                       "val_ROC_AUC_prespecified": data[0][1], "val_ROC_AUC_best_sampled": best_s,
                       "val_ROC_AUC_median_sampled": float(np.median([s for _, s in data])),
                       "best_config": json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                                  for k, v in dict(best_c).items()})})
    for col_i, (game, iv) in enumerate([("Tunability", iv_tun), ("Ablation (default -> best)", iv_abl)]):
        main = {k[0]: v for k, v in iv.items() if len(k) == 1}
        inter = sum(v for k, v in iv.items() if len(k) == 2)
        names = sorted(main, key=lambda n: main[n])
        a = axes[row_i, col_i]
        a.barh(names + ["all pairwise interactions"], [main[n] for n in names] + [inter],
               color=["#4C72B0"] * len(names) + ["#BBBBBB"])
        a.axvline(0, c="grey", lw=0.6)
        a.set_title(f"{MODEL_LABEL[mname]} - {game}", fontsize=9)
        a.set_xlabel("Shapley value (Δ validation ROC-AUC)")
        a.spines[["top", "right"]].set_visible(False)
    print(f"  {mname}: {len(data)} configurations evaluated ({(time.time() - t0) / 60:.1f} min)")
fig.suptitle("HyperSHAP hyper-parameter importance (train fit, validation score; test untouched)",
             fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig17_hypershap_tunability_ablation.png"), dpi=FIG_DPI)
plt.show()

hs_df = pd.DataFrame(hs_rows)
hs_df.to_csv(os.path.join(DIRS["results"], "hypershap_interaction_values.csv"), index=False)
hs_sum = pd.DataFrame(hs_summary)
hs_sum.to_csv(os.path.join(DIRS["results"], "hypershap_summary.csv"), index=False)

print("\nHyperSHAP summary (validation ROC-AUC):")
print(hs_sum.drop(columns="best_config").round(4).to_string(index=False))
print("\nFirst-order HyperSHAP values (top 5 per model and game):")
first = hs_df[hs_df["Order"] == 1].copy()
first["abs"] = first["Value"].abs()
print(first.sort_values(["Model", "Game", "abs"], ascending=[True, True, False])
           .groupby(["Model", "Game"]).head(5).drop(columns=["abs", "Order"]).round(4)
           .to_string(index=False))
print("\nSaved: results/hypershap_interaction_values.csv, hypershap_summary.csv, hypershap_*_hpo_runs_validation.csv")
print("       figures/fig17_hypershap_tunability_ablation.png")
