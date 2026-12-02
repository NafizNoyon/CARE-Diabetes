# CARE-Diabetes | B14 Experiment 3: NHANES extended validation (11 predictors), Asian subgroup, survey weights
# Notebook cell 37 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B14: EXTENDED EXTERNAL VALIDATION IN NHANES 2021-2023
#   (1) Exp-3: 11 predictors shared with DiaBD (adds blood pressure, pulse, hypertension,
#       cardiovascular disease, stroke from BPXO_L, BPQ_L, MCQ_L) -> no glucose, no family history
#   (2) Ethnicity: non-Hispanic Asian vs other NHANES participants (RIDRETH3 = 6)
#   (3) Survey-weighted ROC-AUC (WTMEC2YR) as a sensitivity analysis
#   * Same locked DiaBD split, preprocessing, class weights and validation thresholds as before
#   * NHANES used ONLY for evaluation; Exp-2 (5 predictors) is re-fitted as a reproduction check
#   * Six non-recurrent models (LSTM/BiLSTM were exploratory and are not repeated here)
# ==========================================================
import os, glob, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping as lgb_es
from catboost import CatBoostClassifier

b14_t0 = time.time()
SEED, FIG_DPI, TARGET = 42, 600, "diabetic"
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES, FIG, TAB = (os.path.join(OUT, p) for p in ("results", "figures", "results/manuscript_tables"))
for d in (RES, FIG, TAB):
    os.makedirs(d, exist_ok=True)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True) + glob.glob(f"/kaggle/working/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found. Add it to the notebook inputs (see instructions).")
    return hits[0]

# ---------- 1. DiaBD locked split ----------
tr, va, te = (pd.read_csv(find(f)) for f in ("diabd_train.csv", "diabd_validation.csv", "diabd_test.csv"))
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr, va, te):
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
y_tr, y_va, y_te = (d[TARGET].values.astype(int) for d in (tr, va, te))
assert (len(te), y_te.sum(), len(tr), y_tr.sum()) == (1058, 68, 3595, 233), "Not the locked split"

CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
EXP2 = ["age", "gender", "height", "weight", "bmi"]
EXP3 = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "height", "weight", "bmi",
        "hypertensive", "cardiovascular_disease", "stroke"]

# ---------- 2. NHANES external cohort (identical to B8/B9 + new predictors) ----------
def xpt(code, cols):
    d = pd.read_sas(find(f"{code}.xpt"), format="xport")
    d.columns = d.columns.str.upper()                       # e.g. MCQ160b -> MCQ160B
    missing = [c for c in cols if c not in d.columns]
    assert not missing, f"{code}: columns not found {missing}"
    assert d["SEQN"].is_unique, f"duplicate SEQN in {code}"
    return d[cols]
ext = xpt("DEMO_L", ["SEQN", "RIDAGEYR", "RIAGENDR", "RIDEXPRG", "RIDRETH3", "WTMEC2YR"])
for code, cols in {"BMX_L": ["SEQN", "BMXHT", "BMXWT", "BMXBMI"], "GHB_L": ["SEQN", "LBXGH"],
                   "GLU_L": ["SEQN", "LBXGLU"], "DIQ_L": ["SEQN", "DIQ010", "DIQ050", "DIQ070"],
                   "BPXO_L": ["SEQN", "BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3",
                              "BPXOPLS1", "BPXOPLS2", "BPXOPLS3"],
                   "BPQ_L": ["SEQN", "BPQ020"],
                   "MCQ_L": ["SEQN", "MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F"]}.items():
    ext = ext.merge(xpt(code, cols), on="SEQN", how="left")
ext = ext[ext["RIDAGEYR"].between(21, 80) & (ext["RIDEXPRG"] != 1)].copy()

def yesno(s):                       # 1 = yes, 2 = no, 7/9/missing -> NaN
    return pd.Series(np.where(s == 1, 1.0, np.where(s == 2, 0.0, np.nan)), index=s.index)
cvd_items = pd.concat([yesno(ext[c]) for c in ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]], axis=1)
nh = pd.DataFrame({
    "SEQN": ext["SEQN"].astype(int).values, "age": ext["RIDAGEYR"].values,
    "gender": np.where(ext["RIAGENDR"] == 1, 1, np.where(ext["RIAGENDR"] == 2, 0, np.nan)),
    "height": ext["BMXHT"].values / 100.0, "weight": ext["BMXWT"].values, "bmi": ext["BMXBMI"].values,
    "systolic_bp": ext[["BPXOSY1", "BPXOSY2", "BPXOSY3"]].mean(axis=1).values,
    "diastolic_bp": ext[["BPXODI1", "BPXODI2", "BPXODI3"]].mean(axis=1).values,
    "pulse_rate": ext[["BPXOPLS1", "BPXOPLS2", "BPXOPLS3"]].mean(axis=1).values,
    "hypertensive": yesno(ext["BPQ020"]).values,
    "cardiovascular_disease": np.where(cvd_items.eq(1).any(axis=1), 1.0,
                                       np.where(cvd_items.eq(0).all(axis=1), 0.0, np.nan)),
    "stroke": yesno(ext["MCQ160F"]).values,
    "asian": (ext["RIDRETH3"] == 6).astype(int).values, "WTMEC2YR": ext["WTMEC2YR"].values,
    "HbA1c": ext["LBXGH"].values, "FPG": ext["LBXGLU"].values,
    "DIQ010": ext["DIQ010"].values, "DIQ050": ext["DIQ050"].values, "DIQ070": ext["DIQ070"].values})
for f in ["height", "weight", "bmi", "pulse_rate"]:
    lo, hi = LIMITS[f]; nh.loc[~nh[f].between(lo, hi), f] = np.nan
bmi_calc = nh["weight"] / nh["height"] ** 2
fill = nh["bmi"].isna() & bmi_calc.between(*LIMITS["bmi"]); nh.loc[fill, "bmi"] = bmi_calc[fill]
# primary outcome exactly as in B9 (HbA1c-measured cohort, symmetric verification)
answered = nh["DIQ010"].isin([1, 2, 3]) | (nh["DIQ050"] == 1) | (nh["DIQ070"] == 1)
case = (nh["DIQ010"] == 1) | (nh["DIQ050"] == 1) | (nh["DIQ070"] == 1) | (nh["HbA1c"] >= 6.5) | (nh["FPG"] >= 126)
nh = nh[nh["HbA1c"].notna() & answered].copy(); nh[TARGET] = case[nh.index].astype(int)
y_nh = nh[TARGET].values
print(f"NHANES primary cohort: n={len(nh)}, diabetic={y_nh.sum()} (paper: 5,682 / 1,104)")
print(f"Non-Hispanic Asian: n={nh['asian'].sum()}, diabetic={int(y_nh[nh['asian'] == 1].sum())}")
miss = (nh[EXP3].isna().mean() * 100).round(1)
print("Missing in NHANES (%):", miss[miss > 0].to_dict())

# ---------- 3. Models (same specification as the main analysis) ----------
def make_pre(feats):
    c = [f for f in feats if f in CONT]; b = [f for f in feats if f in BIN]
    t = [("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c)]
    if b: t.append(("b", SimpleImputer(strategy="most_frequent"), b))
    return ColumnTransformer(t, remainder="drop")
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
def fit(name, feats):
    pre = make_pre(feats).fit(tr[feats])
    A_tr, A_va = pre.transform(tr[feats]), pre.transform(va[feats])
    if name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, solver="lbfgs", random_state=SEED).fit(A_tr, y_tr)
    elif name == "RF":
        m = RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight="balanced", n_jobs=-1,
                                   random_state=SEED).fit(A_tr, y_tr)
    elif name == "AdaBoost":
        m = AdaBoostClassifier(n_estimators=300, learning_rate=0.5, random_state=SEED).fit(
            A_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
    elif name == "XGBoost":
        m = XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                          min_child_weight=1, reg_lambda=1.0, scale_pos_weight=spw, eval_metric="logloss",
                          early_stopping_rounds=100, random_state=SEED, n_jobs=-1).fit(
            A_tr, y_tr, eval_set=[(A_va, y_va)], verbose=False)
    elif name == "CatBoost":
        m = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100, use_best_model=True,
                               random_seed=SEED, verbose=0, allow_writing_files=False).fit(A_tr, y_tr, eval_set=(A_va, y_va))
    else:
        m = LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, class_weight="balanced", random_state=SEED,
                           n_jobs=-1, verbose=-1).fit(A_tr, y_tr, eval_set=[(A_va, y_va)],
                                                       callbacks=[lgb_es(100, verbose=False)])
    pv = m.predict_proba(A_va)[:, 1]
    fpr, tpr, thr = roc_curve(y_va, pv); t = float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))
    P = lambda D: m.predict_proba(pre.transform(D[feats]))[:, 1]
    return {"test": P(te), "nh": P(nh), "thr": t}
MODELS = ["LR", "RF", "AdaBoost", "XGBoost", "CatBoost", "LightGBM"]
R = {exp: {m: fit(m, feats) for m in MODELS} for exp, feats in (("Exp2_5pred", EXP2), ("Exp3_11pred", EXP3))}

# ---------- 4. Metrics with bootstrap CIs ----------
rng = np.random.RandomState(SEED)
def auc_ci(y, p, w=None, B=1000):
    est = roc_auc_score(y, p, sample_weight=w); v = []
    for _ in range(B):
        i = rng.randint(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            v.append(roc_auc_score(y[i], p[i], sample_weight=None if w is None else w[i]))
    return est, *np.percentile(v, [2.5, 97.5])
asian = nh["asian"].values == 1
wts = nh["WTMEC2YR"].values; w_ok = np.nan_to_num(wts) > 0
rows = []
for exp in R:
    for m in MODELS:
        r = R[exp][m]; p = r["nh"]; pred = (p >= r["thr"]).astype(int)
        row = {"Experiment": exp, "Model": m, "Internal_ROC_AUC": roc_auc_score(y_te, r["test"])}
        for lab, msk in (("External_all", np.ones(len(y_nh), bool)), ("External_Asian", asian),
                         ("External_nonAsian", ~asian)):
            a, lo, hi = auc_ci(y_nh[msk], p[msk])
            row[f"{lab}_ROC_AUC"], row[f"{lab}_CI_low"], row[f"{lab}_CI_high"] = a, lo, hi
        row["External_all_PR_AUC"] = average_precision_score(y_nh, p)
        row["External_all_Sensitivity"] = pred[y_nh == 1].mean(); row["External_all_Specificity"] = 1 - pred[y_nh == 0].mean()
        row["External_all_weighted_ROC_AUC"] = roc_auc_score(y_nh[w_ok], p[w_ok], sample_weight=wts[w_ok])
        cc = nh[EXP3 if exp.startswith("Exp3") else EXP2].notna().all(axis=1).values
        row["External_complete_case_ROC_AUC"] = roc_auc_score(y_nh[cc], p[cc])
        rows.append(row)
res = pd.DataFrame(rows)
for exp in R:
    d = res[res["Experiment"] == exp]
    rho = spearmanr(d["Internal_ROC_AUC"], d["External_all_ROC_AUC"]).statistic
    res.loc[res["Experiment"] == exp, "Spearman_internal_vs_external"] = rho
res.to_csv(os.path.join(RES, "b14_extended_external_validation.csv"), index=False)

ci = lambda r, k: f"{r[k + '_ROC_AUC']:.3f} ({r[k + '_CI_low']:.3f}-{r[k + '_CI_high']:.3f})"
t26 = pd.DataFrame({"Predictors": res["Experiment"].map({"Exp2_5pred": "5", "Exp3_11pred": "11"}), "Model": res["Model"],
                    "Internal ROC-AUC": res["Internal_ROC_AUC"].round(3),
                    "External ROC-AUC (95% CI)": res.apply(lambda r: ci(r, "External_all"), axis=1),
                    "Survey-weighted": res["External_all_weighted_ROC_AUC"].round(3),
                    "Complete case": res["External_complete_case_ROC_AUC"].round(3),
                    "Non-Hispanic Asian (95% CI)": res.apply(lambda r: ci(r, "External_Asian"), axis=1),
                    "Other participants (95% CI)": res.apply(lambda r: ci(r, "External_nonAsian"), axis=1)})
t26.to_csv(os.path.join(TAB, "TableS26_Extended_external_validation.csv"), index=False)

# ---------- 5. Figure ----------
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
x = np.arange(len(MODELS)); w = 0.26
for a, exp, lab in zip(ax, R, ["(a) Five shared predictors", "(b) Eleven shared predictors"]):
    d = res[res["Experiment"] == exp].set_index("Model").loc[MODELS]
    for j, (k, col, name) in enumerate([("External_all", "#1f4e79", "All NHANES"),
                                        ("External_Asian", "#e69f00", "Non-Hispanic Asian"),
                                        ("External_nonAsian", "#7f7f7f", "Other participants")]):
        a.errorbar(x + (j - 1) * w, d[f"{k}_ROC_AUC"], yerr=[d[f"{k}_ROC_AUC"] - d[f"{k}_CI_low"],
                   d[f"{k}_CI_high"] - d[f"{k}_ROC_AUC"]], fmt="o", color=col, ms=5, capsize=2, lw=0.9, label=name)
    a.scatter(x, d["Internal_ROC_AUC"], marker="_", s=250, color="black", zorder=4, label="Internal (DiaBD test)")
    a.axhline(0.5, ls=":", c="grey", lw=0.8); a.set_xticks(x, MODELS, rotation=0)
    a.set_title(lab, loc="left", fontsize=10, fontweight="bold")
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", lw=0.4, alpha=0.5)
ax[0].set_ylabel("ROC-AUC (95% CI)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(FIG, "fig30_extended_external_validation.png"), dpi=FIG_DPI, bbox_inches="tight")
plt.show()

# ---------- 6. Print ----------
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
chk = res[res["Experiment"] == "Exp2_5pred"].set_index("Model")["External_all_ROC_AUC"].round(3).to_dict()
print("\nReproduction check, Exp-2 external ROC-AUC (paper: LR .728 RF .625 AdaBoost .694 XGBoost .581 CatBoost .625 LightGBM .630):\n ", chk)
print(f"\nB14 finished in {(time.time() - b14_t0) / 60:.1f} min")
print(t26.to_string(index=False))
print("\nSpearman (internal vs external ROC-AUC):",
      res.groupby("Experiment")["Spearman_internal_vs_external"].first().round(2).to_dict())
print("External sensitivity / specificity at DiaBD thresholds (Exp-3):")
print(res[res["Experiment"] == "Exp3_11pred"][["Model", "External_all_PR_AUC", "External_all_Sensitivity",
      "External_all_Specificity"]].round(3).to_string(index=False))
print("\nSaved: results/b14_extended_external_validation.csv, manuscript_tables/TableS26_Extended_external_validation.csv,")
print("       figures/fig30_extended_external_validation.png")
