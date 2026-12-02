# CARE-Diabetes | B17a BDHS variable scan (aggregate output only)
# Notebook cell 42 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B17a: BDHS VARIABLE SCAN (no individual-level data is printed)
#   Finds the BDHS household-member (PR) Stata files, and lists the variables
#   needed for external validation: anthropometry, blood pressure, glucose,
#   diabetes/hypertension questions, medication, survey design.
#   Output = variable names, labels, counts and value labels only (aggregate).
#   Data are unzipped to /tmp (not /kaggle/working) so they are never saved
#   with the notebook output. Keep the Kaggle dataset and notebook PRIVATE.
# ==========================================================
import os, glob, re, zipfile
import pandas as pd

TMP = "/tmp/bdhs"
os.makedirs(TMP, exist_ok=True)
for z in sorted(glob.glob("/kaggle/input/**/*.zip", recursive=True) + glob.glob("/kaggle/input/**/*.ZIP", recursive=True)):
    if re.search(r"PR\d\w*DT", os.path.basename(z), re.I):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(os.path.join(TMP, os.path.basename(z)[:8].upper()))
files = sorted(set(glob.glob("/kaggle/input/**/*.dta", recursive=True) + glob.glob("/kaggle/input/**/*.DTA", recursive=True)
                   + glob.glob(f"{TMP}/**/*.dta", recursive=True) + glob.glob(f"{TMP}/**/*.DTA", recursive=True)))
files = [f for f in files if re.search(r"PR\d", os.path.basename(f), re.I)]
print("PR files found:", [os.path.basename(f) for f in files])
assert files, "No BDPR*.DTA file found - add the private BDHS dataset to the notebook inputs."

KEYS = r"glucose|sugar|diabet|insulin|systolic|diastolic|blood pressure|pulse|hypertens|height|weight|body mass|bmi|" \
       r"heart|stroke|medic|medicine|drug|fast|eaten|ate |drink|pregnan|age of household|sex of household|" \
       r"age$|^sex|line number|cluster|strata|stratum|sample weight|region|residence|type of place|wealth|eligib|consent|selected"

for f in files:
    with pd.io.stata.StataReader(f) as rd:
        labels = rd.variable_labels()
        vlabels = rd.value_labels()
        try:
            lbl_of = dict(zip(rd._varlist, rd._lbllist))
        except Exception:
            lbl_of = {}
    df = pd.read_stata(f, convert_categoricals=False)
    print("\n" + "=" * 100)
    print(f"{os.path.basename(f)}: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    hits = [v for v, l in labels.items() if re.search(KEYS, str(l), re.I)]
    rows = []
    for v in hits:
        s = df[v]
        num = pd.to_numeric(s, errors="coerce")
        rows.append({"variable": v, "label": labels[v][:70], "non_missing": int(s.notna().sum()),
                     "n_unique": int(s.nunique()),
                     "min": num.min() if num.notna().any() else None, "max": num.max() if num.notna().any() else None})
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 80)
    print(pd.DataFrame(rows).to_string(index=False))
    # value labels for short categorical variables (aggregate counts only)
    print("\nValue labels (categorical variables with <= 12 distinct values):")
    for v in hits:
        if df[v].nunique() <= 12 and lbl_of.get(v) in vlabels:
            counts = df[v].value_counts(dropna=False).sort_index()
            lab = vlabels[lbl_of[v]]
            txt = "; ".join(f"{int(k) if pd.notna(k) else 'NA'}={lab.get(k, '?')} (n={n:,})" for k, n in counts.items())
            print(f"  {v}: {txt}")
print("\nDone. Copy everything above and send it (no individual records are shown).")
