# CARE-Diabetes | B10a Range-restricted sensitivity analysis, inference demo, manuscript tables
# Notebook cell 27 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B10a: (1) case-mix / predictor-support sensitivity for external validation
#            (2) inference demo from SAVED artefacts (Model_Structure requirement)
#            (3) manuscript tables (CSV + Word)
# ==========================================================
import shutil
from pathlib import Path

# ---------- 1. External validation restricted to DiaBD predictor support ----------
q = X_tr[["age", "height", "weight", "bmi"]].quantile([0.01, 0.99])
in_support = pd.Series(True, index=ext_df.index)
for f in ["age", "height", "weight", "bmi"]:
    in_support &= ext_df[f].between(q.loc[0.01, f], q.loc[0.99, f])
supp_res, d_supp, _ = ext_eval(in_support, PRIMARY_Y,
                               "Within DiaBD predictor range (1st-99th percentile)")
supp_res.to_csv(os.path.join(DIRS["results"], "external_validation_within_diabd_support.csv"), index=False)
support_tab = pd.DataFrame({
    "Primary NHANES (all)": ext_main.set_index("Model")["ROC_AUC"],
    "NHANES within DiaBD range": supp_res.set_index("Model")["ROC_AUC"]}).loc[MODEL_NAMES]
print("DiaBD training range used (1st-99th pct):\n", q.round(2).to_string())
print(f"\nNHANES participants inside this range: {len(d_supp)} of {ext_df[PRIMARY_Y].notna().sum()} "
      f"(diabetic = {int(d_supp[PRIMARY_Y].sum())})")
print("\nExternal ROC-AUC, all vs within DiaBD predictor support:")
print(support_tab.round(3).to_string())

# ---------- 2. Inference demo: reload saved artefacts and predict new patients ----------
proj = Path(OUT) / EXP1 / f"{REF_MODEL}_Project"
pre_loaded = joblib.load(proj / "02_preprocessing" / "preprocessor.joblib")
mdl_loaded = joblib.load(proj / "05_models" / "model.joblib")
with open(os.path.join(DIRS["configs"], "exp1_thresholds_validation.json")) as f:
    thr_loaded = json.load(f)[REF_MODEL]
with open(os.path.join(DIRS["configs"], "exp1_platt_recalibration_validation.json")) as f:
    platt_loaded = json.load(f)[REF_MODEL]

chk_mem  = exp1[REF_MODEL]["predict"](exp1[REF_MODEL]["pre"].transform(X_test[FULL_FEATURES]))
chk_disk = mdl_loaded.predict_proba(pre_loaded.transform(X_test[FULL_FEATURES]))[:, 1]
assert np.allclose(chk_mem, chk_disk), "Reloaded model does not reproduce in-memory predictions"
lstm_loaded = tf.keras.models.load_model(Path(OUT) / EXP1 / "LSTM_Project" / "05_models" / "model.keras")
lstm_pre = joblib.load(Path(OUT) / EXP1 / "LSTM_Project" / "02_preprocessing" / "preprocessor.joblib")
lstm_disk = lstm_loaded.predict(lstm_pre.transform(X_test[FULL_FEATURES])[..., None], verbose=0).ravel()
lstm_ok = np.allclose(lstm_disk, exp1["LSTM"]["predict"](exp1["LSTM"]["pre"].transform(X_test[FULL_FEATURES])),
                      atol=1e-5)

new_patients = pd.DataFrame([
    {"age": 58, "gender": 0, "pulse_rate": 84, "systolic_bp": 150, "diastolic_bp": 95, "glucose": 11.2,
     "height": 1.52, "weight": 62, "bmi": 26.8, "family_diabetes": 0, "hypertensive": 1,
     "family_hypertension": 0, "cardiovascular_disease": 0, "stroke": 0},
    {"age": 34, "gender": 1, "pulse_rate": 72, "systolic_bp": 118, "diastolic_bp": 76, "glucose": 5.6,
     "height": 1.68, "weight": 60, "bmi": 21.3, "family_diabetes": 0, "hypertensive": 0,
     "family_hypertension": 0, "cardiovascular_disease": 0, "stroke": 0}],
    index=["Hypothetical patient A", "Hypothetical patient B"])
p_new = mdl_loaded.predict_proba(pre_loaded.transform(new_patients[FULL_FEATURES]))[:, 1]
p_new_cal = 1 / (1 + np.exp(-(platt_loaded["a"] + platt_loaded["b"] * logit(p_new))))
inference = new_patients.assign(model=REF_MODEL, raw_score=p_new.round(4),
                                calibrated_risk=p_new_cal.round(4),
                                threshold=round(thr_loaded, 4),
                                classification=np.where(p_new >= thr_loaded, "High risk", "Low risk"))
inference.to_csv(os.path.join(DIRS["results"], "inference_demo_new_patients.csv"))
print(f"\nInference demo - reloaded {REF_MODEL} reproduces in-memory predictions: True; "
      f"reloaded LSTM reproduces: {lstm_ok}")
print(inference[["model", "raw_score", "calibrated_risk", "threshold", "classification"]].to_string())

# ---------- 3. Manuscript tables ----------
TAB = Path(DIRS["results"]) / "manuscript_tables"; TAB.mkdir(exist_ok=True)
ci = lambda r, k, d=3: f"{r[k]:.{d}f} ({r[k + '_CI_low']:.{d}f}-{r[k + '_CI_high']:.{d}f})"

T = {}
T["Table1_Baseline_characteristics_DiaBD"] = table1
T["Table2_Exp1_internal_test_performance"] = table2
T["Table3_Calibration_before_after_recalibration"] = cal_df.assign(Model=cal_df["Model"].map(MODEL_LABEL))[
    ["Model", "Brier_raw", "Brier_recalibrated", "ECE_raw", "ECE_recalibrated", "CITL_raw",
     "CITL_recalibrated", "Calibration_slope_raw", "Calibration_slope_recalibrated"]].round(3)
T["Table4_Feature_ablation_ROC_AUC"] = (abl.assign(v=abl.apply(lambda r: ci(r, "ROC_AUC"), axis=1))
    .pivot(index="Model", columns="Configuration", values="v").loc[MODEL_NAMES, CFG_ORDER]
    .rename(index=MODEL_LABEL, columns=CFG_LABEL).reset_index())
T["Table5_External_validation_NHANES"] = pd.DataFrame({
    "Model": ext_main["Model"].map(MODEL_LABEL),
    "Internal ROC-AUC (DiaBD, 5 predictors)": int2.apply(lambda r: ci(r, "ROC_AUC"), axis=1).values,
    "External ROC-AUC": ext_main.apply(lambda r: ci(r, "ROC_AUC"), axis=1),
    "External PR-AUC": ext_main.apply(lambda r: ci(r, "PR_AUC"), axis=1),
    "Sensitivity": ext_main["Recall_Sensitivity"].round(3), "Specificity": ext_main["Specificity"].round(3),
    "MCC": ext_main["MCC"].round(3), "Brier (raw)": ext_main["Brier"].round(3),
    "Brier (recalibrated)": ext_main["Brier_recalibrated"].round(3),
    "CITL (raw)": ext_main["CITL_raw"].round(3), "Calibration slope (raw)": ext_main["Slope_raw"].round(3)})

hp_rows = [{"Model": MODEL_LABEL[m], "Hyper-parameters (pre-specified)":
            ", ".join(f"{k}={v}" for k, v in get_params(SCALE_POS_WEIGHT)[m].items()
                      if k not in ("verbose", "n_jobs", "allow_writing_files"))} for m in MODEL_NAMES]
f2 = lambda d, k: d[f"{k}_mean"].map("{:.3f}".format) + " ± " + d[f"{k}_std"].map("{:.3f}".format)
S = {"TableS1_Hyperparameters": pd.DataFrame(hp_rows),
     "TableS2_Plausibility_cleaning": clean_df,
     "TableS3_Split_summary": split_tab,
     "TableS4_Pairwise_tests_Holm": tests.round(4),
     "TableS5_Imbalance_handling_comparison": imb.round(3),
     "TableS6_CV5_development_set": pd.DataFrame({k: f2(cv_sum, k) for k in
                                    ["ROC_AUC", "PR_AUC", "MCC", "F1", "Brier"]}).rename(index=MODEL_LABEL).reset_index(),
     "TableS7_Multiseed_test_set": pd.DataFrame({k: f2(ms_sum, k) for k in
                                   ["ROC_AUC", "PR_AUC", "MCC", "F1"]}).rename(index=MODEL_LABEL).reset_index(),
     "TableS8_Ablation_configuration_summary": cfg_summary.reset_index(),
     "TableS9_Fisher_score_ranking": fisher_df.round(4),
     "TableS10_HyperSHAP_summary": hs_sum,
     "TableS11_DiaBD_vs_NHANES": cmp_df.round(3),
     "TableS12_NHANES_participant_flow": flow_df,
     "TableS13_NHANES_outcome_derivation": label_tab,
     "TableS14_External_sensitivity_ROC_AUC": ext_sens.pivot(index="Model", columns="Scenario",
                                              values="ROC_AUC").loc[MODEL_NAMES].round(3)
                                              .rename(index=MODEL_LABEL).reset_index(),
     "TableS15_External_within_DiaBD_support": support_tab.round(3).rename(index=MODEL_LABEL).reset_index(),
     "TableS16_LIME_SHAP_agreement": pd.read_csv(os.path.join(DIRS["results"], "exp1_lime_shap_agreement.csv")).round(3)}
for name, t in {**T, **S}.items():
    t.to_csv(TAB / f"{name}.csv", index=False)

try:
    import docx
except ImportError:
    import subprocess; subprocess.run([sys.executable, "-m", "pip", "install", "-q", "python-docx"])
    import docx
from docx.shared import Pt
from docx.enum.section import WD_ORIENT

def write_docx(tables, path, title):
    doc = docx.Document()
    sec = doc.sections[0]; sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = sec.page_height, sec.page_width
    doc.add_heading(title, level=1)
    for name, t in tables.items():
        doc.add_heading(name.replace("_", " "), level=2)
        t = t.astype(str)
        tb = doc.add_table(rows=1, cols=len(t.columns)); tb.style = "Table Grid"
        for j, c in enumerate(t.columns):
            tb.rows[0].cells[j].text = str(c)
        for _, row in t.iterrows():
            cells = tb.add_row().cells
            for j, v in enumerate(row):
                cells[j].text = v
        for r_ in tb.rows:
            for c_ in r_.cells:
                for p_ in c_.paragraphs:
                    for run in p_.runs:
                        run.font.size = Pt(7)
        doc.add_paragraph("")
    doc.save(path)

write_docx(T, TAB / "CARE_Diabetes_Main_Tables.docx", "CARE-Diabetes - Main tables")
write_docx(S, TAB / "CARE_Diabetes_Supplementary_Tables.docx", "CARE-Diabetes - Supplementary tables")
print(f"\nManuscript tables: {len(T)} main + {len(S)} supplementary (CSV + Word) -> {TAB}")
