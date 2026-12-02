# CARE-Diabetes | B10b Requirement checklist and results package
# Notebook cell 29 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B10b: REQUIREMENT CHECKLIST + COMPACT MANUSCRIPT ZIP
#   * figures copied as optimised lossless PNG at 600 dpi (no resolution loss)
#   * models, checkpoints and per-model project folders are NOT zipped
#   * zip is re-opened and verified file by file
# ==========================================================
import zipfile, glob
from PIL import Image

# ---------- 1. Requirement checklist ----------
R = DIRS["results"]; F = DIRS["figures"]
ex = lambda p: os.path.exists(os.path.join(R, p))
fx = lambda p: os.path.exists(os.path.join(F, p))
check = [
    ("1 Dataset: DiaBD primary + NHANES 2021-2023 external", ex("diabd_audit_summary.json") and ex("nhanes_participant_flow.csv")),
    ("1 Automatic file discovery & path validation", os.path.exists(os.path.join(DIRS["configs"], "run_manifest.json"))),
    ("1 Missing-value audit + duplicate SEQN check", ex("diabd_missing_audit.csv") and ex("nhanes_duplicate_seqn_audit.csv")),
    ("1 Feature mapping & outcome harmonisation", ex("nhanes_label_derivation.csv") and ex("table_diabd_vs_nhanes.csv")),
    ("1 Reproducible split (0.20, seed 42, stratified)", os.path.exists(os.path.join(DIRS["data"], "split_indices.csv"))),
    ("1 Training-only preprocessing & weights; leakage prevention", os.path.exists(os.path.join(DIRS["configs"], "experiment_config.json"))),
    ("2 Eight models (LR, RF, AdaBoost, XGB, CatBoost, LGBM, LSTM, BiLSTM)", len(exp1) == 8 and len(exp2) == 8),
    ("3 Imbalance handling per model; no test/external resampling", ex("imbalance_handling_comparison.csv")),
    ("4 Metrics incl. F0.2/F0.5, MCC, Kappa, ROC/PR-AUC, Brier, TP/TN/FP/FN", ex("exp1_test_metrics_with_CI.csv")),
    ("5 McNemar + PRT (paired permutation) + Holm", ex("exp1_pairwise_statistical_tests.csv")),
    ("5 Fisher score", ex("fisher_score_ranking.csv")),
    ("6 SHAP global + local", fx("fig10_exp1_shap_global_8models.png") and fx("fig15a_shap_local_TP_highest_risk.png")),
    ("6 HyperSHAP", ex("hypershap_summary.csv")),
    ("6 LIME", fx("fig16_lime_local_cases.png")),
    ("6 Feature importance plots", fx("fig11_exp1_permutation_importance_8models.png")),
    ("6 Separate explanations internal vs external-compatible", fx("fig21_exp2_shap_global_8models.png")),
    ("7 Feature ablation 8 models x 5 configurations", ex("eight_model_feature_ablation_results.csv")),
    ("8 ROC, PR, 8 confusion matrices, calibration, lift", all(map(fx, ["fig02_exp1_roc_pr_curves.png",
        "fig03_exp1_confusion_matrices.png", "fig04_exp1_calibration_curves.png", "fig05_exp1_lift_gain_curves.png"]))),
    ("8 Ablation ROC-AUC / MCC / PR-AUC figures", all(map(fx, ["fig07_ablation_roc_auc.png",
        "fig08_ablation_mcc.png", "fig09_ablation_pr_auc.png"]))),
    ("9 External validation with verified labels + sensitivity", ex("external_validation_sensitivity_analyses.csv")),
    ("Model_Structure: per-model projects, checkpoints, history", os.path.exists(Path(OUT) / EXP1 / "LSTM_Project" / "05_models" / "best_checkpoint.keras")),
    ("Model_Structure: inference demo from saved artefacts", ex("inference_demo_new_patients.csv")),
    ("Extra: model updating, DCA, fairness, learning curve, conformal (B11)", ex("b11_model_updating_nhanes.csv") and ex("b11_conformal_prediction.csv")),
    ("Extra: clinical baselines vs ML (B12)", ex("b12_clinical_baselines_vs_ml.csv")),
]
REQUIRED_FILES = ["all_models_predictions.csv", "all_models_classification_reports.csv",
                  "all_models_calibration_metrics.csv", "external_predictions_all_models.csv",
                  "external_compatible_models_internal_metrics.csv",
                  "eight_model_feature_ablation_results.csv",
                  "eight_model_feature_ablation_predictions.csv",
                  "eight_model_feature_ablation_ranked.csv"]
check += [(f"10 Output file: {f}", ex(f)) for f in REQUIRED_FILES]
dpi_bad = []
for p in sorted(glob.glob(os.path.join(F, "*.png"))):
    d = Image.open(p).info.get("dpi", (0, 0))
    if round(d[0]) < 590:
        dpi_bad.append(os.path.basename(p))
check.append(("8 All figures saved at 600 dpi", len(dpi_bad) == 0))
checklist = pd.DataFrame(check, columns=["Requirement", "Done"])
checklist["Done"] = checklist["Done"].map({True: "YES", False: "MISSING"})
checklist.to_csv(os.path.join(R, "requirement_checklist.csv"), index=False)
print(checklist.to_string(index=False))
if dpi_bad: print("Figures below 600 dpi:", dpi_bad)

# ---------- 2. Build the manuscript package ----------
PKG = Path(OUT) / "CARE_Diabetes_Manuscript_Package"
if PKG.exists(): shutil.rmtree(PKG)
sub = {k: PKG / k for k in ["01_Figures_Main", "02_Figures_Supplementary", "03_Tables_Main",
                            "04_Tables_Supplementary", "05_Required_Outputs", "06_Configs_Reproducibility"]}
for p in sub.values(): p.mkdir(parents=True)

MAIN_FIGS = [  # (source, new name, caption, manuscript section)
 ("fig02_exp1_roc_pr_curves.png", "Fig1_ROC_PR_curves_internal_test.png",
  "ROC (a) and precision-recall (b) curves of the eight models on the locked DiaBD test set (n=1,058; 68 diabetic).", "Results - model performance"),
 ("fig03_exp1_confusion_matrices.png", "Fig2_Confusion_matrices_8_models.png",
  "Confusion matrices at validation-selected (Youden) thresholds; colour = row percentage.", "Results - model performance"),
 ("fig04_exp1_calibration_curves.png", "Fig3_Calibration_before_after_recalibration.png",
  "Calibration curves before (a) and after (b) Platt recalibration fitted on the validation subset.", "Results - calibration"),
 ("fig07_ablation_roc_auc.png", "Fig4_Feature_ablation_ROC_AUC.png",
  "Feature ablation: test-set ROC-AUC (95% CI) for eight models x five feature configurations.", "Results - ablation"),
 ("fig10_exp1_shap_global_8models.png", "Fig5_SHAP_global_8_models.png",
  "Global SHAP importance (mean |SHAP|, normalised within model) for all eight models.", "Results - explainability"),
 ("fig12_shap_beeswarm_reference.png", "Fig6_SHAP_beeswarm_reference_model.png",
  f"SHAP summary (TreeSHAP) of the reference model ({MODEL_LABEL[REF_MODEL]}) on the locked test set.", "Results - explainability"),
 ("fig18_external_roc_pr.png", "Fig7_External_ROC_PR_NHANES.png",
  "External validation on NHANES 2021-2023 (HbA1c-measured cohort) of the five-predictor models.", "Results - external validation"),
 ("fig20_internal_vs_external_rocauc.png", "Fig8_Internal_vs_external_ROC_AUC.png",
  "ROC-AUC (95% CI): Exp-1 internal, Exp-2 internal and Exp-2 external.", "Results - external validation"),
]
used = {s for s, _, _, _ in MAIN_FIGS}
supp_caps = {
 "fig01": "DiaBD class distribution.", "fig05": "Cumulative gains and lift curves.",
 "fig06": "Fisher-score feature ranking (training subset).", "fig08": "Feature ablation: MCC.",
 "fig09": "Feature ablation: PR-AUC.", "fig11": "Permutation importance (ROC-AUC decrease), eight models.",
 "fig13": "Mean |SHAP| bar plot, reference model.", "fig14": "SHAP dependence plots, top four features.",
 "fig15": "Local SHAP waterfall explanation.", "fig16": "LIME local explanations for three test cases.",
 "fig17": "HyperSHAP tunability and ablation of hyper-parameters (validation).",
 "fig19": "External calibration on NHANES (raw vs DiaBD-validation recalibration).",
 "fig21": "Exp-2 (five predictors) global SHAP importance.", "fig22": "Exp-2 SHAP beeswarm on DiaBD and NHANES.",
 "figS01": "Imbalance-handling comparison.", "figS02": "Stratified 5-fold CV (development set).",
 "figS03": "Multi-seed robustness (locked test set).",
 "fig23": "Model updating on NHANES (30% updating / 70% evaluation): calibration before/after and MCC.",
 "fig24": "Decision curve analysis (net benefit) on DiaBD test and NHANES evaluation set.",
 "fig25": "Subgroup ROC-AUC by sex and age group (DiaBD locked test).",
 "fig26": "Learning curves (ROC-AUC and PR-AUC vs training-set size).",
 "fig27": "Conformal prediction sets and class-conditional coverage (alpha = 0.10).",
 "fig28": "ML models vs clinical baselines (glucose-only, glucose + hypertension, fixed glucose rules)."}

def copy_png(src, dst):
    im = Image.open(src)
    im.save(dst, optimize=True, dpi=(FIG_DPI, FIG_DPI))     # lossless PNG, 600 dpi kept

guide = ["# CARE-Diabetes - Figure & Table Guide\n",
         "All figures: PNG, 600 dpi, lossless. Tables: CSV and Word (.docx).\n",
         "## Main figures\n"]
for src, new, cap, sec in MAIN_FIGS:
    if fx(src):
        copy_png(os.path.join(F, src), sub["01_Figures_Main"] / new)
        guide.append(f"- **{new}** - {cap} *(Section: {sec})*")
guide.append("\n## Supplementary figures\n")
k = 1
for p in sorted(glob.glob(os.path.join(F, "*.png"))):
    b = os.path.basename(p)
    if b in used: continue
    new = f"FigS{k:02d}_{b.split('_', 1)[1]}"
    copy_png(p, sub["02_Figures_Supplementary"] / new)
    cap = next((v for kk, v in supp_caps.items() if b.startswith(kk + "_") or b.startswith(kk)), "")
    guide.append(f"- **{new}** - {cap}"); k += 1
for mdl_name in ["LSTM", "BiLSTM"]:
    p = Path(OUT) / EXP1 / f"{mdl_name}_Project" / "06_results" / "figures" / "training_curves.png"
    if p.exists():
        new = f"FigS{k:02d}_{mdl_name}_training_curves.png"
        copy_png(p, sub["02_Figures_Supplementary"] / new)
        guide.append(f"- **{new}** - {mdl_name} training/validation loss and ROC-AUC (Exp-1)."); k += 1

guide.append("\n## Main tables\n")
for f_ in sorted(TAB.glob("Table[0-9]*.csv")):
    shutil.copy(f_, sub["03_Tables_Main"]); guide.append(f"- {f_.name}")
shutil.copy(TAB / "CARE_Diabetes_Main_Tables.docx", sub["03_Tables_Main"])
guide.append("\n## Supplementary tables\n")
for f_ in sorted(TAB.glob("TableS*.csv")):
    shutil.copy(f_, sub["04_Tables_Supplementary"]); guide.append(f"- {f_.name}")
shutil.copy(TAB / "CARE_Diabetes_Supplementary_Tables.docx", sub["04_Tables_Supplementary"])

guide.append("\n## Required output files (requirement list, section 10)\n")
for f_ in REQUIRED_FILES + ["requirement_checklist.csv", "exp1_test_metrics_with_CI.csv",
                            "external_validation_metrics_primary.csv",
                            "external_validation_sensitivity_analyses.csv", "inference_demo_new_patients.csv"]:
    if ex(f_):
        shutil.copy(os.path.join(R, f_), sub["05_Required_Outputs"]); guide.append(f"- {f_}")
for f_ in glob.glob(os.path.join(DIRS["configs"], "*.json")):
    shutil.copy(f_, sub["06_Configs_Reproducibility"])
shutil.copy(os.path.join(DIRS["data"], "split_indices.csv"), sub["06_Configs_Reproducibility"])

(PKG / "FIGURE_TABLE_GUIDE.md").write_text("\n".join(guide), encoding="utf-8")
(PKG / "README.md").write_text(f"""# CARE-Diabetes manuscript package

Primary data : DiaBD v3 (Mendeley Data, DOI 10.17632/m8cgwxs9s6.3, CC BY 4.0), n = {len(df)}
External data: NHANES August 2021 - August 2023 (CDC/NCHS), files DEMO_L, BMX_L, GHB_L, GLU_L, DIQ_L
Split        : train_test_split(test_size=0.20, random_state=42, stratify=y); validation = 15% of development set
Imbalance    : training-only class / sample weights; no resampling of test or external data
Figures      : 600 dpi PNG

Folders
  01_Figures_Main            main-text figures (see FIGURE_TABLE_GUIDE.md for captions)
  02_Figures_Supplementary   supplementary figures
  03_Tables_Main             main tables (CSV + Word)
  04_Tables_Supplementary    supplementary tables (CSV + Word)
  05_Required_Outputs        the output files named in the requirement list + checklist
  06_Configs_Reproducibility manifest, split indices, thresholds, recalibration, hyper-parameters

Trained models and per-model project folders are kept in /kaggle/working/CARE_Diabetes_v2
and are not included here to keep the archive small.
To reproduce: attach the three inputs (DiaBD v3, NHANES external files, DIQ_L) and run Part B top to bottom.
""", encoding="utf-8")

# ---------- 3. Zip and verify ----------
zip_path = Path("/kaggle/working") / "CARE_Diabetes_Manuscript_Package.zip" \
    if os.path.isdir("/kaggle/working") else Path(OUT) / "CARE_Diabetes_Manuscript_Package.zip"
if zip_path.exists(): zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for p in sorted(PKG.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(PKG.parent))
with zipfile.ZipFile(zip_path) as z:
    bad = z.testzip(); names = z.namelist()
n_src = sum(1 for p in PKG.rglob("*") if p.is_file())
print(f"\nZIP: {zip_path}")
print(f"  size = {zip_path.stat().st_size / 1e6:.1f} MB | files = {len(names)} (source files = {n_src}) "
      f"| integrity = {'OK' if bad is None and len(names) == n_src else 'PROBLEM: ' + str(bad)}")
for k_, p in sub.items():
    print(f"  {k_:<28} {sum(1 for _ in p.iterdir()):3d} files")
