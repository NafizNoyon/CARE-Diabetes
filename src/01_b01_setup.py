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
