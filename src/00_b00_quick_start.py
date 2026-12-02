# ==========================================================
# B0: QUICK START - replaces running B1, B2, B3 and B4 separately
# Run this ONE cell after every new session, then any later cell
# (B23, B24, ... B28) directly.
# It runs B1 (setup), B2 (DiaBD audit), B3 (cleaning, locked split,
# make_preprocessor) and the definitions of B4 (get_params,
# build_rnn, train_one), WITHOUT training the eight Exp-1 models,
# so it takes about 30-60 seconds.
# At the end it checks the locked split and the LR test ROC-AUC.
# ==========================================================
import matplotlib.pyplot as _plt_b0
_show_b0 = _plt_b0.show
_plt_b0.show = lambda *a, **k: None


# ======================= B1 =======================
# CARE-Diabetes | B1 Setup and dataset discovery
# Notebook cell 2 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B1: PROJECT SETUP, LOCKED PROTOCOL, PACKAGE CHECK,
#          AUTOMATIC DATASET DISCOVERY & PATH VALIDATION
# ==========================================================
import os, sys, json, glob, random, platform, datetime, importlib, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# ---------- Locked protocol (never change) ----------
SEED        = 42
TEST_SIZE   = 0.20          # same split as original code
FIG_DPI     = 600           # manuscript figures
TARGET      = "diabetic"
EXT_FEATURES = ["age", "gender", "height", "weight", "bmi"]   # external-compatible set

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED); np.random.seed(SEED)

# ---------- Output structure (separate from Part A) ----------
INPUT_ROOT = "/kaggle/input" if os.path.isdir("/kaggle/input") else "./input"
OUT        = "/kaggle/working/CARE_Diabetes_v2" if os.path.isdir("/kaggle/working") else "./CARE_Diabetes_v2"
DIRS = {k: os.path.join(OUT, k) for k in
        ["data", "results", "figures", "models", "configs", "logs", "manuscript"]}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

# ---------- Package check ----------
pkgs = ["sklearn", "xgboost", "lightgbm", "catboost", "tensorflow",
        "shap", "lime", "statsmodels", "scipy", "matplotlib"]
versions, missing_pkgs = {}, []
for p in pkgs:
    try:
        m = importlib.import_module(p)
        versions[p] = getattr(m, "__version__", "unknown")
    except Exception:
        versions[p] = "NOT INSTALLED"; missing_pkgs.append(p)

print("Python :", sys.version.split()[0], "|", platform.platform())
print("pandas :", pd.__version__, "| numpy:", np.__version__)
for k, v in versions.items():
    print(f"  {k:<12} {v}")
if missing_pkgs:
    print("\n[ACTION] Missing packages ->", missing_pkgs)
    print("Run once:  %pip install -q " + " ".join(
        {"sklearn": "scikit-learn"}.get(p, p) for p in missing_pkgs))

# ---------- Automatic dataset discovery ----------
all_files = [p for p in glob.glob(os.path.join(INPUT_ROOT, "**", "*"), recursive=True)
             if os.path.isfile(p)]

# DiaBD: a CSV whose header contains glucose + bmi + a diabetic label column
diabd_candidates = []
for p in all_files:
    if p.lower().endswith(".csv"):
        try:
            cols = [c.strip().lower().replace(" ", "_")
                    for c in pd.read_csv(p, nrows=0).columns]
        except Exception:
            continue
        if {"glucose", "bmi"} <= set(cols) and any(c.startswith("diabet") for c in cols):
            diabd_candidates.append(p)

# NHANES 2021-2023 (cycle suffix _L)
NHANES_REQUIRED = {
    "DEMO_L": "Demographics (age RIDAGEYR, sex RIAGENDR)",
    "BMX_L" : "Body measures (height BMXHT, weight BMXWT, BMI BMXBMI)",
    "GHB_L" : "HbA1c (LBXGH) - outcome only",
    "GLU_L" : "Fasting plasma glucose (LBXGLU) - outcome only",
    "DIQ_L" : "Diabetes questionnaire (DIQ010, DIQ050, DIQ070) - outcome only",
}
nhanes_paths = {}
for code in NHANES_REQUIRED:
    hits = [p for p in all_files if os.path.basename(p).upper() == f"{code}.XPT"]
    nhanes_paths[code] = hits[0] if hits else None

print("\n================ DATASET DISCOVERY ================")
print("DiaBD candidate files:")
for p in diabd_candidates:
    print("  ", p)
if not diabd_candidates:
    print("  [MISSING] Add DiaBD v3 (https://data.mendeley.com/datasets/m8cgwxs9s6/3) as Kaggle input.")

print("\nNHANES 2021-2023 files:")
for code, desc in NHANES_REQUIRED.items():
    status = nhanes_paths[code] if nhanes_paths[code] else "[MISSING]"
    print(f"  {code:<7} {desc:<62} -> {status}")
if not nhanes_paths["DIQ_L"]:
    print("\n[ACTION] DIQ_L.xpt is required for a verified outcome label:")
    print("  https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DIQ_L.xpt")

DIABD_PATH = diabd_candidates[0] if len(diabd_candidates) >= 1 else None
if len(diabd_candidates) > 1:
    print("\n[NOTE] Several DiaBD candidates found; using the first. Set DIABD_PATH manually if needed.")

# ---------- Save run manifest ----------
manifest = {
    "created": str(datetime.datetime.now()),
    "protocol": {"seed": SEED, "test_size": TEST_SIZE, "stratify": True,
                 "split_fn": "sklearn.model_selection.train_test_split",
                 "resampling_on_test_or_external": False,
                 "imbalance_handling": "training-only class/sample weights",
                 "fig_dpi": FIG_DPI},
    "primary_dataset": {"name": "DiaBD", "version": "v3",
                        "doi": "10.17632/m8cgwxs9s6.3", "path": DIABD_PATH},
    "external_dataset": {"name": "NHANES 2021-2023 (August 2021-August 2023)",
                         "files": nhanes_paths},
    "external_compatible_features": EXT_FEATURES,
    "packages": versions,
}
with open(os.path.join(DIRS["configs"], "run_manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)

print("\nOutput root :", OUT)
print("Manifest    :", os.path.join(DIRS["configs"], "run_manifest.json"))
print("DIABD_PATH  :", DIABD_PATH)


# ======================= B2 =======================
# CARE-Diabetes | B2 DiaBD data-quality audit
# Notebook cell 4 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B2: LOAD DiaBD + SCHEMA VALIDATION + DATA-QUALITY AUDIT
#          (missing values, duplicates, ranges, units, class balance)
# ==========================================================
import matplotlib
import matplotlib.pyplot as plt

assert DIABD_PATH is not None, "DiaBD file not found - fix Step B1 first."
raw = pd.read_csv(DIABD_PATH)
print("Raw shape:", raw.shape)
print("Raw columns:", list(raw.columns))

# ---------- 1. Standardise column names ----------
df = raw.copy()
df.columns = (df.columns.str.strip().str.lower()
              .str.replace(r"[^0-9a-z]+", "_", regex=True).str.strip("_"))
SYNONYMS = {
    "sex": "gender", "hypertension": "hypertensive", "htn": "hypertensive",
    "cvd": "cardiovascular_disease", "pulse": "pulse_rate", "heart_rate": "pulse_rate",
    "sbp": "systolic_bp", "systolic": "systolic_bp", "dbp": "diastolic_bp",
    "diastolic": "diastolic_bp", "family_htn": "family_hypertension",
    "diabetes": "diabetic", "outcome": "diabetic", "class": "diabetic",
}
df = df.rename(columns={c: SYNONYMS[c] for c in df.columns if c in SYNONYMS})

EXPECTED = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose",
            "height", "weight", "bmi", "family_diabetes", "hypertensive",
            "family_hypertension", "cardiovascular_disease", "stroke", TARGET]
missing_cols = [c for c in EXPECTED if c not in df.columns]
extra_cols   = [c for c in df.columns if c not in EXPECTED]
print("\nMissing expected columns:", missing_cols or "None")
print("Extra columns           :", extra_cols or "None")
assert TARGET in df.columns, "Target column 'diabetic' not found - check names above."

# ---------- 2. Encode target & binary fields ----------
YES = {"yes", "y", "1", "true", "diabetic", "positive"}
NO  = {"no", "n", "0", "false", "non-diabetic", "non_diabetic", "negative"}
def to_binary(s):
    v = s.astype(str).str.strip().str.lower()
    out = pd.Series(np.where(v.isin(YES), 1, np.where(v.isin(NO), 0, np.nan)), index=s.index)
    return out

y_raw = df[TARGET].copy()
df[TARGET] = to_binary(df[TARGET])
n_bad_y = int(df[TARGET].isna().sum())
if n_bad_y:
    print(f"[WARNING] {n_bad_y} rows have an unrecognised target value -> dropped:",
          y_raw[df[TARGET].isna()].unique()[:10])
    df = df[df[TARGET].notna()].copy()
df[TARGET] = df[TARGET].astype(int)
for c in ["family_diabetes", "hypertensive", "family_hypertension",
          "cardiovascular_disease", "stroke"]:
    if c in df.columns and df[c].dtype == object:
        df[c] = to_binary(df[c])

# gender -> Male=1 / Female=0 (same coding later applied to NHANES RIAGENDR)
if "gender" in df.columns:
    g = df["gender"].astype(str).str.strip().str.lower()
    df["gender"] = np.where(g.isin(["male", "m", "1"]), 1,
                    np.where(g.isin(["female", "f", "0", "2"]), 0, np.nan))

# ---------- 3. Missing-value audit ----------
miss = pd.DataFrame({"feature": df.columns,
                     "dtype": df.dtypes.astype(str).values,
                     "n_missing": df.isna().sum().values,
                     "pct_missing": (df.isna().mean() * 100).round(3).values,
                     "n_unique": df.nunique().values})
miss.to_csv(os.path.join(DIRS["results"], "diabd_missing_audit.csv"), index=False)
print("\nMissing / dtype audit:")
print(miss.to_string(index=False))

# ---------- 4. Duplicate audit ----------
n_dup = int(df.duplicated().sum())
n_dup_feat = int(df.drop(columns=[TARGET]).duplicated().sum())
conflict = (df.groupby(list(df.columns.drop(TARGET)), dropna=False)[TARGET]
              .nunique().gt(1).sum())
print(f"\nExact duplicate rows            : {n_dup}")
print(f"Duplicate feature vectors        : {n_dup_feat}")
print(f"Same features, different labels  : {int(conflict)}")
if n_dup > 0:
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"-> Exact duplicates removed BEFORE split (prevents train/test overlap). New shape: {df.shape}")

# ---------- 5. Range / unit plausibility ----------
num_cols = [c for c in ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose",
                        "height", "weight", "bmi"] if c in df.columns]
desc = df[num_cols].describe(percentiles=[.01, .5, .99]).T
desc.to_csv(os.path.join(DIRS["results"], "diabd_numeric_summary.csv"))
print("\nNumeric summary:")
print(desc.round(2).to_string())

h_unit = "metres" if df["height"].median() < 3 else "centimetres"
h_m = df["height"] if h_unit == "metres" else df["height"] / 100
bmi_calc = df["weight"] / h_m ** 2
bmi_gap = (bmi_calc - df["bmi"]).abs()
print(f"\nHeight unit detected: {h_unit}")
print(f"BMI consistency |weight/height^2 - bmi|: median={bmi_gap.median():.3f}, "
      f">1 kg/m2 in {(bmi_gap > 1).sum()} rows")

# ---------- 6. Class distribution / imbalance ----------
y_counts = df[TARGET].value_counts().sort_index()
prev = df[TARGET].mean()
ir = y_counts.get(0, 0) / max(y_counts.get(1, 1), 1)
print("\nClass distribution (0 = non-diabetic, 1 = diabetic):")
print(y_counts.to_string())
print(f"Prevalence = {prev*100:.2f}%  |  Imbalance ratio (neg:pos) = {ir:.2f}:1")

pd.DataFrame({"class": y_counts.index, "count": y_counts.values,
              "percent": (y_counts.values / y_counts.sum() * 100).round(2)}
             ).to_csv(os.path.join(DIRS["results"], "diabd_class_distribution.csv"), index=False)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, ax = plt.subplots(figsize=(4.2, 3.4))
bars = ax.bar(["Non-diabetic", "Diabetic"], y_counts.values, color=["#4C72B0", "#C44E52"], width=0.6)
for b, v in zip(bars, y_counts.values):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / y_counts.sum() * 100:.1f}%)",
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Participants"); ax.set_title("DiaBD class distribution")
ax.set_ylim(0, y_counts.max() * 1.18)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(DIRS["figures"], "fig01_diabd_class_distribution.png"), dpi=FIG_DPI)
plt.show()

# ---------- 7. Save clean analysis file ----------
df.to_csv(os.path.join(DIRS["data"], "diabd_clean.csv"), index=False)
audit_summary = {"source_file": DIABD_PATH, "raw_shape": list(raw.shape),
                 "clean_shape": list(df.shape), "exact_duplicates_removed": n_dup,
                 "label_conflicts": int(conflict), "height_unit": h_unit,
                 "prevalence": round(float(prev), 4), "imbalance_ratio": round(float(ir), 2),
                 "missing_expected_columns": missing_cols, "extra_columns": extra_cols}
with open(os.path.join(DIRS["results"], "diabd_audit_summary.json"), "w") as f:
    json.dump(audit_summary, f, indent=2)
print("\nSaved: data/diabd_clean.csv, results/diabd_*_audit, figures/fig01_diabd_class_distribution.png")
print(json.dumps(audit_summary, indent=2))


# ======================= B3 =======================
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


# ======================= B4 (definitions only) =======================
# CARE-Diabetes | B4 Experiment 1: eight models (14 predictors)
# Notebook cell 7 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B4: EXP-1 — TRAIN EIGHT MODELS (14 DiaBD features)
#   LR | RF | AdaBoost | XGBoost | CatBoost | LightGBM | LSTM | BiLSTM
#   * fitted on TRAIN only, early stopping / checkpoint on VALIDATION
#   * imbalance handled with training-only class / sample weights
#   * decision threshold chosen on VALIDATION (Youden J); TEST untouched
# ==========================================================
import time, platform, datetime
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_early_stopping
from catboost import CatBoostClassifier

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
tf.get_logger().setLevel("ERROR")
tf.config.experimental.enable_op_determinism()   # reproducible LSTM/BiLSTM
RNN_DEVICE = "/CPU:0"                            # GPU cuDNN kernels are non-deterministic

MODEL_NAMES = ["Logistic_Regression", "Random_Forest", "AdaBoost", "XGBoost",
               "CatBoost", "LightGBM", "LSTM", "BiLSTM"]

# ---------- 1. Per-model reproducible project structure (Model_Structure.docx) ----------
PROJECT_FOLDERS = ["01_data/raw", "01_data/processed", "01_data/metadata", "02_preprocessing",
                   "03_features", "04_training", "05_models", "06_results/metrics",
                   "06_results/tables", "06_results/figures",
                   "06_results/figures/explainability", "07_validation", "08_logs",
                   "09_documentation"]

def init_model_project(model_name, experiment, features, params):
    root = Path(OUT) / experiment / f"{model_name}_Project"
    for f in PROJECT_FOLDERS:
        (root / f).mkdir(parents=True, exist_ok=True)
    meta = {"project_name": model_name, "experiment": experiment,
            "created": str(datetime.datetime.now()),
            "python_version": platform.python_version(), "seed": SEED,
            "dataset": "DiaBD v3 (10.17632/m8cgwxs9s6.3)",
            "split": "train_test_split(test_size=0.20, random_state=42, stratify=y); "
                     "validation = 15% of development set",
            "features": features, "hyperparameters": params,
            "imbalance_handling": "training-only class/sample weights; no resampling"}
    with open(root / "09_documentation" / "project_metadata.json", "w") as f:
        json.dump(meta, f, indent=2, default=str)
    (root / "README.md").write_text(
        f"# {model_name} ({experiment})\n\nFeatures: {', '.join(features)}\n\n"
        f"Folders: 01_data, 02_preprocessing, 03_features, 04_training, 05_models, "
        f"06_results, 07_validation, 08_logs, 09_documentation\n", encoding="utf-8")
    return root

# ---------- 2. Pre-specified hyper-parameters (fixed before seeing the test set) ----------
def get_params(spw):
    return {
        "Logistic_Regression": dict(C=1.0, class_weight="balanced", max_iter=5000,
                                    solver="lbfgs", random_state=SEED),
        "Random_Forest": dict(n_estimators=500, min_samples_leaf=2, class_weight="balanced",
                              n_jobs=-1, random_state=SEED),
        "AdaBoost": dict(n_estimators=300, learning_rate=0.5, random_state=SEED),
        "XGBoost": dict(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8,
                        colsample_bytree=0.8, min_child_weight=1, reg_lambda=1.0,
                        scale_pos_weight=spw, eval_metric="logloss",
                        early_stopping_rounds=100, random_state=SEED, n_jobs=-1),
        "CatBoost": dict(iterations=2000, learning_rate=0.03, depth=4,
                         auto_class_weights="Balanced", eval_metric="Logloss",
                         early_stopping_rounds=100, use_best_model=True,
                         random_seed=SEED, verbose=0, allow_writing_files=False),
        "LightGBM": dict(n_estimators=2000, learning_rate=0.03, num_leaves=15,
                         min_child_samples=20, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, class_weight="balanced",
                         random_state=SEED, n_jobs=-1, verbose=-1),
        "LSTM":   dict(units=32, dense=16, dropout=0.2, lr=1e-3, batch_size=64,
                       max_epochs=300, patience=30,
                       monitor="val_roc_auc"),
        "BiLSTM": dict(units=32, dense=16, dropout=0.2, lr=1e-3, batch_size=64,
                       max_epochs=300, patience=30,
                       monitor="val_roc_auc"),
    }

# ---------- 3. Sequence models (tabular features treated as an ordered sequence) ----------
def build_rnn(n_features, p, bidirectional):
    tf.keras.utils.set_random_seed(SEED)
    inp = tf.keras.Input(shape=(n_features, 1))
    rnn = tf.keras.layers.LSTM(p["units"])
    x = tf.keras.layers.Bidirectional(rnn)(inp) if bidirectional else rnn(inp)
    x = tf.keras.layers.Dropout(p["dropout"])(x)
    x = tf.keras.layers.Dense(p["dense"], activation="relu")(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    m = tf.keras.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(p["lr"]), loss="binary_crossentropy",
              metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc"),
                       tf.keras.metrics.AUC(curve="ROC", name="roc_auc")])
    return m

def plot_history(hist, title, path):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].plot(hist["loss"], label="train"); ax[0].plot(hist["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("Epoch"); ax[0].legend()
    ax[1].plot(hist["roc_auc"], label="train"); ax[1].plot(hist["val_roc_auc"], label="validation")
    ax[1].set_title("ROC-AUC"); ax[1].set_xlabel("Epoch"); ax[1].legend()
    for a in ax: a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=10); fig.tight_layout()
    fig.savefig(path, dpi=FIG_DPI); plt.close(fig)

# ---------- 4. Generic train-and-predict (re-used by Exp-2 and the ablation study) ----------
def youden_threshold(y_true, prob):
    fpr, tpr, thr = roc_curve(y_true, prob)
    j = tpr - fpr
    return float(np.clip(thr[np.argmax(j)], 0, 1))

def train_one(name, features, Xtr, ytr, Xva, yva, experiment, save=True, verbose=True):
    pre = make_preprocessor(features).fit(Xtr[features])            # TRAIN only
    A_tr, A_va = pre.transform(Xtr[features]), pre.transform(Xva[features])
    cw  = compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)
    cw  = {0: float(cw[0]), 1: float(cw[1])}
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    p   = get_params(spw)[name]
    root = init_model_project(name, experiment, features, p) if save else None
    t0, history = time.time(), None

    if name == "Logistic_Regression":
        model = LogisticRegression(**p).fit(A_tr, ytr)
    elif name == "Random_Forest":
        model = RandomForestClassifier(**p).fit(A_tr, ytr)
    elif name == "AdaBoost":
        model = AdaBoostClassifier(**p).fit(
            A_tr, ytr, sample_weight=compute_sample_weight("balanced", ytr))
    elif name == "XGBoost":
        model = XGBClassifier(**p).fit(A_tr, ytr, eval_set=[(A_va, yva)], verbose=False)
    elif name == "CatBoost":
        model = CatBoostClassifier(**p).fit(A_tr, ytr, eval_set=(A_va, yva))
    elif name == "LightGBM":
        model = LGBMClassifier(**p).fit(A_tr, ytr, eval_set=[(A_va, yva)],
                                        callbacks=[lgb_early_stopping(100, verbose=False)])
    else:  # LSTM / BiLSTM
        ckpt = (root / "05_models" / "best_checkpoint.keras") if save else \
               Path(OUT) / "tmp_ckpt.keras"
        cbs = [tf.keras.callbacks.EarlyStopping(monitor=p["monitor"], mode="max",
                                                patience=p["patience"],
                                                restore_best_weights=True),
               tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor=p["monitor"],
                                                  mode="max", save_best_only=True)]
        with tf.device(RNN_DEVICE):
            model = build_rnn(A_tr.shape[1], p, bidirectional=(name == "BiLSTM"))
            h = model.fit(A_tr[..., None], ytr.values,
                          validation_data=(A_va[..., None], yva.values),
                          epochs=p["max_epochs"], batch_size=p["batch_size"],
                          class_weight=cw, callbacks=cbs, verbose=0, shuffle=True)
        history = pd.DataFrame(h.history)

    fit_sec = time.time() - t0
    predict = (lambda A: model.predict(A[..., None], verbose=0).ravel()) \
              if name in ("LSTM", "BiLSTM") else (lambda A: model.predict_proba(A)[:, 1])
    prob_va = predict(A_va)
    thr = youden_threshold(yva, prob_va)                             # VALIDATION only

    info = {"model": name, "experiment": experiment, "n_features": len(features),
            "fit_seconds": round(fit_sec, 2), "threshold_validation_youden": thr,
            "val_roc_auc": roc_auc_score(yva, prob_va),
            "val_pr_auc": average_precision_score(yva, prob_va)}
    if name == "XGBoost":  info["best_iteration"] = int(model.best_iteration)
    if name == "CatBoost": info["best_iteration"] = int(model.get_best_iteration())
    if name == "LightGBM": info["best_iteration"] = int(model.best_iteration_ or p["n_estimators"])
    if history is not None:
        info["epochs_run"] = int(len(history))
        info["best_epoch"] = int(np.argmax(history[p["monitor"]].values) + 1)

    if save:
        joblib.dump(pre, root / "02_preprocessing" / "preprocessor.joblib")
        if name in ("LSTM", "BiLSTM"):
            model.save(root / "05_models" / "model.keras")
            history.to_csv(root / "04_training" / "training_history.csv", index=False)
            plot_history(history, f"{name} ({experiment})",
                         root / "06_results" / "figures" / "training_curves.png")
        else:
            joblib.dump(model, root / "05_models" / "model.joblib")
        with open(root / "04_training" / "training_summary.json", "w") as f:
            json.dump(info, f, indent=2, default=float)
    if verbose:
        extra = (f"best_iter={info.get('best_iteration', '-')}, "
                 f"epochs={info.get('epochs_run', '-')}, best_epoch={info.get('best_epoch', '-')}")
        print(f"  {name:<20} fit={fit_sec:6.1f}s  val ROC-AUC={info['val_roc_auc']:.4f}  "
              f"val PR-AUC={info['val_pr_auc']:.4f}  thr={thr:.3f}  {extra}")
    return {"model": model, "pre": pre, "predict": predict, "threshold": thr, "info": info}



# ======================= B0 checks =======================
_plt_b0.close("all")
_plt_b0.show = _show_b0
_chk = [(len(y_tr), int(y_tr.sum())), (len(y_val), int(y_val.sum())),
        (len(y_test), int(y_test.sum()))]
print("\n[B0] Locked split (train, validation, test):", _chk,
      "| expected [(3595, 233), (635, 41), (1058, 68)]")
_r = train_one("Logistic_Regression", FULL_FEATURES, X_tr, y_tr, X_val,
               y_val, "B0_check", save=False, verbose=False)
_auc = roc_auc_score(y_test, _r["predict"](_r["pre"].transform(
    X_test[FULL_FEATURES])))
print(f"[B0] LR test ROC-AUC {_auc:.3f} | expected 0.826")
assert _chk == [(3595, 233), (635, 41), (1058, 68)], "Split differs!"
assert abs(_auc - 0.826) < 0.0015, "LR test ROC-AUC differs!"
CARE_READY = True
print("[B0] READY. Now run the next cell (for example B28) directly.")
