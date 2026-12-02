# CARE-Diabetes | B8 NHANES 2021-2023 cohort and outcome
# Notebook cell 23 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B8: NHANES 2021-2023 — LOAD, AUDIT, HARMONISE, VERIFIED OUTCOME
#   * external cohort is NEVER used for training, tuning or threshold selection
#   * predictors mapped to DiaBD units; same plausibility limits as DiaBD
#   * outcome verified from questionnaire + laboratory; unverified -> excluded
# ==========================================================
NH_VARS = {"DEMO_L": ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG", "WTMEC2YR"],
           "BMX_L":  ["SEQN", "BMXHT", "BMXWT", "BMXBMI"],
           "GHB_L":  ["SEQN", "LBXGH"],
           "GLU_L":  ["SEQN", "LBXGLU"],
           "DIQ_L":  ["SEQN", "DIQ010", "DIQ050", "DIQ070"]}

nh, dup_rows = {}, []
for code, cols in NH_VARS.items():
    assert nhanes_paths[code], f"{code}.xpt not found - check Step B1"
    d = pd.read_sas(nhanes_paths[code], format="xport")
    missing_cols = [c for c in cols if c not in d.columns]
    if missing_cols:
        print(f"[NOTE] {code}: columns not present -> {missing_cols}")
    d = d[[c for c in cols if c in d.columns]].copy()
    n_dup = int(d["SEQN"].duplicated().sum())
    dup_rows.append({"file": code, "rows": len(d), "unique_SEQN": int(d["SEQN"].nunique()),
                     "duplicate_SEQN": n_dup})
    assert n_dup == 0, f"Duplicate SEQN in {code}"
    nh[code] = d
dup_df = pd.DataFrame(dup_rows)
dup_df.to_csv(os.path.join(DIRS["results"], "nhanes_duplicate_seqn_audit.csv"), index=False)
print("Duplicate-SEQN audit:\n", dup_df.to_string(index=False))

ext = nh["DEMO_L"]
for code in ["BMX_L", "GHB_L", "GLU_L", "DIQ_L"]:
    ext = ext.merge(nh[code], on="SEQN", how="left")
assert ext["SEQN"].is_unique

# ---------- 1. Eligibility (participant flow) ----------
flow = [("NHANES 2021-2023 participants (DEMO_L)", len(ext))]
ext = ext[ext["RIDAGEYR"].between(21, 80)]
flow.append(("Aged 21-80 years (DiaBD range)", len(ext)))
if "RIDEXPRG" in ext.columns:
    ext = ext[ext["RIDEXPRG"] != 1]
    flow.append(("Excluding pregnant participants", len(ext)))

# ---------- 2. Predictor mapping to DiaBD units ----------
ext_df = pd.DataFrame({
    "SEQN":   ext["SEQN"].astype(int).values,
    "age":    ext["RIDAGEYR"].values,
    "gender": np.where(ext["RIAGENDR"] == 1, 1, np.where(ext["RIAGENDR"] == 2, 0, np.nan)),
    "height": ext["BMXHT"].values / 100.0,                    # cm -> m (DiaBD unit)
    "weight": ext["BMXWT"].values,
    "bmi":    ext["BMXBMI"].values,
    "WTMEC2YR": ext["WTMEC2YR"].values if "WTMEC2YR" in ext else np.nan,
    "HbA1c":  ext["LBXGH"].values, "FPG_mgdl": ext["LBXGLU"].values,
    "DIQ010": ext["DIQ010"].values,
    "DIQ050": ext["DIQ050"].values if "DIQ050" in ext else np.nan,
    "DIQ070": ext["DIQ070"].values if "DIQ070" in ext else np.nan})

miss_before = ext_df[EXT_FEATURES].isna().sum()
ext_clean_log = []
for col in ["age", "height", "weight", "bmi"]:
    lo, hi = LIMITS[col]
    bad = (ext_df[col] < lo) | (ext_df[col] > hi)
    ext_clean_log.append({"feature": col, "rule": f"outside [{lo}, {hi}]",
                          "n_set_to_missing": int(bad.sum())})
    ext_df.loc[bad, col] = np.nan
bmi_calc = ext_df["weight"] / ext_df["height"] ** 2
fill = ext_df["bmi"].isna() & bmi_calc.between(*LIMITS["bmi"])
ext_df.loc[fill, "bmi"] = bmi_calc[fill]
ext_clean_log.append({"feature": "bmi", "rule": "missing BMI recomputed from weight/height^2",
                      "n_set_to_missing": -int(fill.sum())})

# ---------- 3. Verified, harmonised diabetes outcome ----------
selfrep_yes = ext_df["DIQ010"] == 1
treat_yes   = (ext_df["DIQ050"] == 1) | (ext_df["DIQ070"] == 1)
selfrep_no  = ext_df["DIQ010"].isin([2, 3])                  # 3 = borderline (not diagnosed)
lab_pos     = (ext_df["HbA1c"] >= 6.5) | (ext_df["FPG_mgdl"] >= 126)
lab_neg     = (ext_df["HbA1c"] < 6.5) & ~(ext_df["FPG_mgdl"] >= 126)

y_primary = pd.Series(np.nan, index=ext_df.index)
y_primary[selfrep_no & lab_neg] = 0
y_primary[selfrep_yes | treat_yes | lab_pos] = 1
ext_df["diabetic_primary"] = y_primary

# sensitivity definitions
y_self = pd.Series(np.nan, index=ext_df.index)
y_self[selfrep_no] = 0; y_self[selfrep_yes | treat_yes] = 1
ext_df["diabetic_selfreport_only"] = y_self
y_lab = pd.Series(np.nan, index=ext_df.index)
y_lab[ext_df["HbA1c"].notna() & lab_neg] = 0; y_lab[lab_pos] = 1
ext_df["diabetic_lab_only"] = y_lab

src = np.select([(selfrep_yes | treat_yes) & lab_pos, (selfrep_yes | treat_yes) & ~lab_pos,
                 ~(selfrep_yes | treat_yes) & lab_pos, y_primary == 0],
                ["diagnosed + lab-confirmed", "diagnosed (self-report/treatment) only",
                 "undiagnosed (lab only)", "non-diabetic (self-report no + HbA1c < 6.5)"],
                default="unverified")
ext_df["label_source"] = src
label_tab = ext_df["label_source"].value_counts().rename_axis("label_source").reset_index(name="n")
label_tab.to_csv(os.path.join(DIRS["results"], "nhanes_label_derivation.csv"), index=False)

flow.append(("With verified diabetes outcome", int(ext_df["diabetic_primary"].notna().sum())))
flow.append(("  ... and complete age, gender, height, weight, BMI",
             int((ext_df["diabetic_primary"].notna() & ext_df[EXT_FEATURES].notna().all(1)).sum())))
flow_df = pd.DataFrame(flow, columns=["step", "n"])
flow_df.to_csv(os.path.join(DIRS["results"], "nhanes_participant_flow.csv"), index=False)

# ---------- 4. Missing-value audit (verified cohort) ----------
ver = ext_df[ext_df["diabetic_primary"].notna()].copy()
ver["diabetic_primary"] = ver["diabetic_primary"].astype(int)
nh_miss = pd.DataFrame({"feature": EXT_FEATURES,
                        "n_missing": ver[EXT_FEATURES].isna().sum().values,
                        "pct_missing": (ver[EXT_FEATURES].isna().mean() * 100).round(2).values})
nh_miss.to_csv(os.path.join(DIRS["results"], "nhanes_missing_audit.csv"), index=False)
pd.DataFrame(ext_clean_log).to_csv(os.path.join(DIRS["results"], "nhanes_plausibility_cleaning.csv"),
                                   index=False)

# ---------- 5. DiaBD vs NHANES comparison (population shift, SMD) ----------
def smd(a, b):
    a, b = a.dropna(), b.dropna()
    s = np.sqrt((a.var() + b.var()) / 2)
    return (a.mean() - b.mean()) / s if s > 0 else 0.0
cmp_rows = []
for f in EXT_FEATURES:
    a, b = df[f], ver[f]
    if f == "gender":
        cmp_rows.append({"Variable": "Male, %", "DiaBD": f"{a.mean()*100:.1f}",
                         "NHANES": f"{b.mean()*100:.1f}", "SMD": smd(a, b)})
    else:
        cmp_rows.append({"Variable": f, "DiaBD": f"{a.mean():.2f} ± {a.std():.2f}",
                         "NHANES": f"{b.mean():.2f} ± {b.std():.2f}", "SMD": smd(a, b)})
cmp_rows.append({"Variable": "Diabetes prevalence, %", "DiaBD": f"{df[TARGET].mean()*100:.1f}",
                 "NHANES": f"{ver['diabetic_primary'].mean()*100:.1f}", "SMD": np.nan})
cmp_rows.append({"Variable": "n", "DiaBD": str(len(df)), "NHANES": str(len(ver)), "SMD": np.nan})
cmp_df = pd.DataFrame(cmp_rows)
cmp_df.to_csv(os.path.join(DIRS["results"], "table_diabd_vs_nhanes.csv"), index=False)

ext_df.to_csv(os.path.join(DIRS["data"], "nhanes_2021_2023_external_harmonised.csv"), index=False)

# ---------- 6. Print ----------
print("\nParticipant flow:\n", flow_df.to_string(index=False))
print("\nOutcome derivation (primary definition):\n", label_tab.to_string(index=False))
for c in ["diabetic_primary", "diabetic_selfreport_only", "diabetic_lab_only"]:
    v = ext_df[c].dropna()
    print(f"  {c:<26} n={len(v):5d}  diabetic={int(v.sum()):4d}  prevalence={v.mean()*100:5.2f}%")
print("\nMissing predictors in verified cohort:\n", nh_miss.to_string(index=False))
print("\nPlausibility cleaning (NHANES):\n", pd.DataFrame(ext_clean_log).to_string(index=False))
print("\nDiaBD vs NHANES (mean ± SD; SMD > 0.1 = meaningful difference):")
print(cmp_df.round(3).to_string(index=False))
print("\nSaved: data/nhanes_2021_2023_external_harmonised.csv")
print("       results/nhanes_duplicate_seqn_audit.csv, nhanes_participant_flow.csv, nhanes_label_derivation.csv,")
print("       nhanes_missing_audit.csv, nhanes_plausibility_cleaning.csv, table_diabd_vs_nhanes.csv")
