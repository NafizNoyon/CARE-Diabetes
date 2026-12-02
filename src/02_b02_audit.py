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
