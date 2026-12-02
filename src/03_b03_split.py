# CARE-Diabetes | B3 Plausibility cleaning, Table 1, locked split, training-only preprocessing
# Notebook cell 5 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B3: PLAUSIBILITY CLEANING -> TABLE 1 -> LOCKED SPLIT ->
#          FEATURE SETS -> TRAINING-ONLY PREPROCESSING & WEIGHTS
# ==========================================================
import joblib
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

df = pd.read_csv(os.path.join(DIRS["data"], "diabd_clean.csv"))

# ---------- 1. Physiological plausibility limits (pre-specified, row-level) ----------
# Values outside these limits are measurement/entry errors -> set to NaN
# (rows are KEPT, so the locked split is unchanged; NaN is imputed later
#  with a training-only median).
LIMITS = {
    "age":          (18, 100),    # years
    "pulse_rate":   (30, 200),    # bpm
    "systolic_bp":  (60, 260),    # mmHg
    "diastolic_bp": (30, 150),    # mmHg
    "glucose":      (1.5, 40.0),  # mmol/L
    "height":       (1.20, 2.20), # m
    "weight":       (25, 250),    # kg
    "bmi":          (10, 80),     # kg/m^2
}
clean_log = []
for col, (lo, hi) in LIMITS.items():
    bad = (df[col] < lo) | (df[col] > hi)
    if bad.any():
        clean_log.append({"feature": col, "rule": f"outside [{lo}, {hi}]",
                          "n_set_to_missing": int(bad.sum()),
                          "examples": df.loc[bad, col].head(5).tolist()})
    df.loc[bad, col] = np.nan

# systolic must exceed diastolic
bad_bp = df["systolic_bp"] <= df["diastolic_bp"]
if bad_bp.any():
    clean_log.append({"feature": "systolic_bp/diastolic_bp", "rule": "SBP <= DBP",
                      "n_set_to_missing": int(bad_bp.sum()), "examples": []})
    df.loc[bad_bp, ["systolic_bp", "diastolic_bp"]] = np.nan

# BMI must agree with weight/height^2 (deterministic row-level recomputation)
bmi_calc = df["weight"] / df["height"] ** 2
mismatch = (bmi_calc - df["bmi"]).abs() > 1
fixable  = mismatch & bmi_calc.between(*LIMITS["bmi"])
if fixable.any():
    clean_log.append({"feature": "bmi", "rule": "|bmi - weight/height^2| > 1 -> recomputed",
                      "n_set_to_missing": 0, "n_recomputed": int(fixable.sum()),
                      "examples": df.loc[fixable, "bmi"].head(5).tolist()})
df.loc[fixable, "bmi"] = bmi_calc[fixable]
df.loc[mismatch & ~fixable, "bmi"] = np.nan
# BMI missing but height & weight valid -> recompute
fill_bmi = df["bmi"].isna() & bmi_calc.between(*LIMITS["bmi"])
df.loc[fill_bmi, "bmi"] = bmi_calc[fill_bmi]

clean_df = pd.DataFrame(clean_log)
clean_df.to_csv(os.path.join(DIRS["results"], "diabd_plausibility_cleaning.csv"), index=False)
print("Plausibility cleaning log:")
print(clean_df.to_string(index=False) if len(clean_df) else "  nothing changed")
print("\nMissing after cleaning:\n", df.isna().sum()[df.isna().sum() > 0].to_string() or "  none")

# ---------- 2. Feature definitions ----------
CONT  = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN   = ["gender", "family_diabetes", "hypertensive", "family_hypertension",
         "cardiovascular_disease", "stroke"]
FULL_FEATURES = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose",
                 "height", "weight", "bmi", "family_diabetes", "hypertensive",
                 "family_hypertension", "cardiovascular_disease", "stroke"]
FEATURE_SETS = {   # used by the ablation study (same for all 8 models)
    "Full_Features":                  FULL_FEATURES,
    "Without_Glucose":                [f for f in FULL_FEATURES if f != "glucose"],
    "Demographic_Anthropometric":     ["age", "gender", "height", "weight", "bmi"],
    "Clinical_Measurements":          ["pulse_rate", "systolic_bp", "diastolic_bp", "glucose"],
    "Medical_Family_History":         ["family_diabetes", "hypertensive", "family_hypertension",
                                       "cardiovascular_disease", "stroke"],
}
assert set(EXT_FEATURES) <= set(FULL_FEATURES)

# ---------- 3. Table 1: baseline characteristics by diabetes status ----------
rows = []
g0, g1 = df[df[TARGET] == 0], df[df[TARGET] == 1]
for c in CONT:
    a, b = g0[c].dropna(), g1[c].dropna()
    p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
    rows.append({"Variable": c, "Non-diabetic (n=%d)" % len(g0): f"{a.median():.2f} [{a.quantile(.25):.2f}-{a.quantile(.75):.2f}]",
                 "Diabetic (n=%d)" % len(g1): f"{b.median():.2f} [{b.quantile(.25):.2f}-{b.quantile(.75):.2f}]",
                 "Test": "Mann-Whitney U", "p_value": p})
for c in BIN:
    tab = pd.crosstab(df[c], df[TARGET])
    p = stats.chi2_contingency(tab)[1] if tab.shape == (2, 2) else np.nan
    lab = "male" if c == "gender" else "yes"
    rows.append({"Variable": f"{c} ({lab})",
                 "Non-diabetic (n=%d)" % len(g0): f"{int((g0[c]==1).sum())} ({(g0[c]==1).mean()*100:.1f}%)",
                 "Diabetic (n=%d)" % len(g1): f"{int((g1[c]==1).sum())} ({(g1[c]==1).mean()*100:.1f}%)",
                 "Test": "Chi-square", "p_value": p})
table1 = pd.DataFrame(rows)
table1["p_value"] = table1["p_value"].map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}")
table1.to_csv(os.path.join(DIRS["results"], "table1_baseline_characteristics.csv"), index=False)
print("\nTable 1 - median [IQR] or n (%):")
print(table1.to_string(index=False))

# ---------- 4. LOCKED SPLIT (identical to original code) ----------
X = df[FULL_FEATURES].copy()
y = df[TARGET].astype(int).copy()
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y)

# ---------- 4b. Validation subset carved from the TRAINING split only ----------
# Used for early stopping, checkpoint selection and threshold selection.
# The locked 20 % test set is never touched during model development.
VAL_SIZE = 0.15
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train, y_train, test_size=VAL_SIZE, random_state=SEED, stratify=y_train)

split_label = pd.Series("train", index=X.index)
split_label[X_val.index]  = "validation"
split_label[X_test.index] = "test"
split_label.rename("split").rename_axis("row_index").reset_index().to_csv(
    os.path.join(DIRS["data"], "split_indices.csv"), index=False)
df.loc[X_tr.index].to_csv(os.path.join(DIRS["data"], "diabd_train.csv"), index=False)
df.loc[X_val.index].to_csv(os.path.join(DIRS["data"], "diabd_validation.csv"), index=False)
df.loc[X_test.index].to_csv(os.path.join(DIRS["data"], "diabd_test.csv"), index=False)

def _row(name, yy):
    return {"set": name, "n": len(yy), "diabetic": int(yy.sum()),
            "non_diabetic": int((yy == 0).sum()), "prevalence_%": round(yy.mean()*100, 2)}
split_tab = pd.DataFrame([_row("development (80%)", y_train),
                          _row("  - train (85% of dev)", y_tr),
                          _row("  - validation (15% of dev)", y_val),
                          _row("test (20%, locked)", y_test)])
split_tab.to_csv(os.path.join(DIRS["results"], "split_summary.csv"), index=False)
print("\nLocked split (test_size=0.20, random_state=42, stratify=y) + inner validation:")
print(split_tab.to_string(index=False))
assert len(set(X_tr.index) & set(X_val.index)) == 0
assert len(set(X_train.index) & set(X_test.index)) == 0

# ---------- 5. Training-only preprocessing factory ----------
def make_preprocessor(features):
    """Median-impute + scale continuous; mode-impute binary. Fit on TRAIN only."""
    cont = [f for f in features if f in CONT]
    binr = [f for f in features if f in BIN]
    tr = []
    if cont:
        tr.append(("cont", Pipeline([("imp", SimpleImputer(strategy="median")),
                                     ("sc", StandardScaler())]), cont))
    if binr:
        tr.append(("bin", SimpleImputer(strategy="most_frequent"), binr))
    return ColumnTransformer(tr, remainder="drop", verbose_feature_names_out=False)

# leakage check: fitted statistics come only from training rows
_pp = make_preprocessor(FULL_FEATURES).fit(X_tr)
train_medians = dict(zip([f for f in FULL_FEATURES if f in CONT],
                         _pp.named_transformers_["cont"].named_steps["imp"].statistics_))
print("\nTraining-only medians used for imputation:",
      {k: round(float(v), 3) for k, v in train_medians.items()})

# ---------- 6. Training-only imbalance weights ----------
cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr)
CLASS_WEIGHT     = {0: float(cw[0]), 1: float(cw[1])}
SCALE_POS_WEIGHT = float((y_tr == 0).sum() / (y_tr == 1).sum())
print(f"\nBalanced class weights (train only): {CLASS_WEIGHT}")
print(f"XGBoost scale_pos_weight (train only): {SCALE_POS_WEIGHT:.4f}")
print("Validation / test / external sets: NOT resampled")

# ---------- 7. Save experiment config ----------
exp_cfg = {
    "split": {"test_size": TEST_SIZE, "random_state": SEED, "stratify": True,
              "inner_validation_size_of_development": VAL_SIZE,
              "n_train": int(len(y_tr)), "n_validation": int(len(y_val)),
              "n_test": int(len(y_test))},
    "plausibility_limits": LIMITS,
    "experiments": {
        "Exp1_internal_full": FULL_FEATURES,
        "Exp2_external_compatible": EXT_FEATURES},
    "ablation_feature_sets": FEATURE_SETS,
    "preprocessing": "median impute + StandardScaler (continuous); mode impute (binary); fitted on train only",
    "imbalance": {"class_weight": CLASS_WEIGHT, "scale_pos_weight": SCALE_POS_WEIGHT,
                  "resampling": "none"},
}
with open(os.path.join(DIRS["configs"], "experiment_config.json"), "w") as f:
    json.dump(exp_cfg, f, indent=2)
print("\nSaved: data/diabd_train.csv, diabd_validation.csv, diabd_test.csv, split_indices.csv")
print("       results/table1_baseline_characteristics.csv, split_summary.csv, diabd_plausibility_cleaning.csv")
print("       configs/experiment_config.json")
