# ==========================================================
# STEP B18: OUTCOME-LABEL AUDIT (review issue Q1-001, analysis E1)
#   1) Label x random-glucose band x hypertension, all 5,288 participants
#   2) How rule-like is the label? Shallow trees on glucose + hypertension only
#   3) Sensitivity outcome A : label OR glucose >= 11.1 mmol/L
#   4) Sensitivity outcome B1: drop label-0 participants with glucose >= 11.1
#      Sensitivity outcome B2: also drop label-1 participants with glucose < 7.8
#   LR and CatBoost are refitted with the IDENTICAL locked split, preprocessing,
#   class weighting, Youden threshold, Platt recalibration and conformal two-stage
#   rule (alpha = 0.10). Nothing earlier in the notebook is changed.
#   Output = aggregate numbers only.
# ==========================================================
import os, glob, time
import numpy as np, pandas as pd
import statsmodels.api as sm
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, accuracy_score, balanced_accuracy_score
from catboost import CatBoostClassifier

t0 = time.time()
SEED, TARGET = 42, "diabetic"
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES = os.path.join(OUT, "results"); os.makedirs(RES, exist_ok=True)

# ---------- 0. Load the saved locked split ----------
def find(name):
    hits = glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found - run cells B1-B3 first (they save the locked split).")
    return hits[0]
tr0 = pd.read_csv(find("diabd_train.csv"))
va0 = pd.read_csv(find("diabd_validation.csv"))
te0 = pd.read_csv(find("diabd_test.csv"))

CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi",
        "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
LABFREE = [f for f in FULL if f != "glucose"]
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr0, va0, te0):
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
    d[TARGET] = d[TARGET].astype(int)
assert (len(te0), te0[TARGET].sum(), len(va0), va0[TARGET].sum(), len(tr0), tr0[TARGET].sum()) == \
       (1058, 68, 635, 41, 3595, 233), "Split does not match the locked split used in the paper"
tr0["split"], va0["split"], te0["split"] = "train", "validation", "test"
ALL = pd.concat([tr0, va0, te0], ignore_index=True)
print(f"All participants: n={len(ALL):,}, labelled diabetic={ALL[TARGET].sum()} ({ALL[TARGET].mean()*100:.1f}%)")

# ---------- 1. Label x glucose band x hypertension ----------
def band(g):
    if pd.isna(g): return "missing"
    return "<7.8" if g < 7.8 else ("7.8-11.0" if g < 11.1 else ">=11.1")
ALL["glu_band"] = ALL["glucose"].map(band)
ALL["htn"] = ALL["hypertensive"].map({0: "No HTN", 1: "HTN"}).fillna("HTN missing")
ORDER = ["<7.8", "7.8-11.0", ">=11.1", "missing"]

def tab(df, by):
    g = df.groupby(by, observed=True)[TARGET].agg(n="size", diabetic="sum").reset_index()
    g["non_diabetic"] = g["n"] - g["diabetic"]
    g["pct_labelled_diabetic"] = (100 * g["diabetic"] / g["n"]).round(1)
    return g
t_band = tab(ALL, ["glu_band"]).set_index("glu_band").reindex(ORDER).dropna(how="all").reset_index()
t_band_htn = tab(ALL, ["htn", "glu_band"])
t_band_htn["glu_band"] = pd.Categorical(t_band_htn["glu_band"], ORDER, ordered=True)
t_band_htn = t_band_htn.sort_values(["htn", "glu_band"])
pd.set_option("display.width", 220)
print("\n[1a] Label by random-glucose band (all participants):")
print(t_band.to_string(index=False))
print("\n[1b] Label by hypertension and random-glucose band (all participants):")
print(t_band_htn.to_string(index=False))

# column % : where do the labelled diabetics sit?
col = pd.crosstab(ALL["glu_band"], ALL[TARGET], normalize="columns").reindex(ORDER).fillna(0) * 100
print("\n[1c] Distribution of glucose bands within each label (column %):")
print(col.round(1).rename(columns={0: "label 0 (%)", 1: "label 1 (%)"}).to_string())

disc0 = (ALL[TARGET] == 0) & (ALL["glucose"] >= 11.1)
disc1 = (ALL[TARGET] == 1) & (ALL["glucose"] < 7.8)
print(f"\nDiscordant: labelled NON-diabetic with glucose >= 11.1 : {disc0.sum()} "
      f"({100*disc0.sum()/(ALL[TARGET]==0).sum():.1f}% of non-diabetics)")
print(f"Discordant: labelled DIABETIC with glucose < 7.8        : {disc1.sum()} "
      f"({100*disc1.sum()/(ALL[TARGET]==1).sum():.1f}% of diabetics)")
print("By split (disc0 / disc1):", {s: (int(disc0[ALL.split == s].sum()), int(disc1[ALL.split == s].sum()))
                                   for s in ["train", "validation", "test"]})
hl = ALL[ALL[TARGET] == 1]
print(f"Labelled diabetics: hypertension {hl['hypertensive'].mean()*100:.1f}%, "
      f"glucose < 7.8 AND hypertension {((hl['glucose'] < 7.8) & (hl['hypertensive'] == 1)).sum()} of {len(hl)}")

# ---------- 2. How rule-like is the label? (descriptive, all participants) ----------
Xg = ALL[["glucose", "hypertensive"]].copy()
Xg["glucose"] = Xg["glucose"].fillna(Xg["glucose"].median())
Xg["hypertensive"] = Xg["hypertensive"].fillna(0)
yg = ALL[TARGET].values
print("\n[2] Shallow decision trees predicting the label from glucose and hypertension only (all participants):")
tree_rows = []
for depth in (2, 3):
    for cw in (None, "balanced"):
        dt = DecisionTreeClassifier(max_depth=depth, class_weight=cw, random_state=SEED).fit(Xg, yg)
        pr = dt.predict(Xg); pp = dt.predict_proba(Xg)[:, 1]
        tree_rows.append({"depth": depth, "class_weight": cw or "none", "accuracy": accuracy_score(yg, pr),
                          "balanced_accuracy": balanced_accuracy_score(yg, pr), "ROC_AUC": roc_auc_score(yg, pp),
                          "sensitivity": pr[yg == 1].mean(), "specificity": 1 - pr[yg == 0].mean()})
        if depth == 3 and cw == "balanced":
            rules = export_text(dt, feature_names=["glucose", "hypertensive"], decimals=2)
print(pd.DataFrame(tree_rows).round(3).to_string(index=False))
print("All-non-diabetic accuracy (reference):", round(1 - yg.mean(), 3))
print("\nDepth-3 balanced tree rules:\n" + rules)

# ---------- 3. Model pipeline (identical to B13) ----------
EPS = 1e-6
logit = lambda p: np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS)))

def make_pre(feats):
    c = [f for f in feats if f in CONT]; b = [f for f in feats if f in BIN]
    return ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c),
                              ("b", SimpleImputer(strategy="most_frequent"), b)], remainder="drop")

def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])

def fit(model_name, feats, tr, va, te):
    ytr, yva = tr["y"].values, va["y"].values
    pre = make_pre(feats).fit(tr[feats])
    Xtr, Xva, Xte = (pre.transform(d[feats]) for d in (tr, va, te))
    if model_name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED).fit(Xtr, ytr)
    else:
        m = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100, use_best_model=True,
                               random_seed=SEED, verbose=0, allow_writing_files=False)
        m.fit(Xtr, ytr, eval_set=(Xva, yva))
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    return {"p_val": pv, "p_test": pt, "thr": youden(yva, pv)}

def mondrian(p_cal, y_cal, p_new, alpha):
    q = {}
    for c in (0, 1):
        s = (1 - p_cal[y_cal == 1]) if c == 1 else p_cal[y_cal == 0]
        lvl = np.ceil((len(s) + 1) * (1 - alpha)) / len(s)
        q[c] = 1.0 if lvl > 1 else float(np.quantile(s, lvl, method="higher"))
    return p_new <= q[0], (1 - p_new) <= q[1]

def calib(y, p):
    lp = logit(p)
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return brier_score_loss(y, np.clip(p, EPS, 1 - EPS)), citl, slope

rng = np.random.RandomState(SEED)

def evaluate(outcome_name, tr, va, te):
    yva, yte = va["y"].values, te["y"].values
    rows = []
    S1 = {m: fit(m, LABFREE, tr, va, te) for m in ("LR", "CatBoost")}
    for m in ("LR", "CatBoost"):
        s2 = fit(m, FULL, tr, va, te)
        auc = roc_auc_score(yte, s2["p_test"])
        boot = []
        for _ in range(1000):
            ii = rng.randint(0, len(yte), len(yte))
            if 0 < yte[ii].sum() < len(ii):
                boot.append(roc_auc_score(yte[ii], s2["p_test"][ii]))
        g = sm.GLM(yva, sm.add_constant(logit(s2["p_val"])), family=sm.families.Binomial()).fit()
        p_rec = 1 / (1 + np.exp(-(g.params[0] + g.params[1] * logit(s2["p_test"]))))
        brier, citl, slope = calib(yte, p_rec)
        pred = (s2["p_test"] >= s2["thr"]).astype(int)
        sens = pred[yte == 1].mean(); spec = 1 - pred[yte == 0].mean()
        # two-stage, alpha = 0.10 (stage 1 = lab-free model of the same family)
        inc0, inc1 = mondrian(S1[m]["p_val"], yva, S1[m]["p_test"], 0.10)
        tested = ~(inc0 & ~inc1)
        pred2 = np.where(tested, pred, 0)
        rows.append({"Outcome": outcome_name, "Model": m,
                     "n_train": len(tr), "events_train": int(tr["y"].sum()),
                     "n_test": len(te), "events_test": int(yte.sum()),
                     "ROC_AUC": auc, "AUC_CI": f"{np.percentile(boot, 2.5):.3f}-{np.percentile(boot, 97.5):.3f}",
                     "Lab_free_AUC": roc_auc_score(yte, S1[m]["p_test"]),
                     "Sens": sens, "Spec": spec,
                     "Brier_recal": brier, "CITL_recal": citl, "Slope_recal": slope,
                     "TwoStage_tests_avoided_pct": 100 * (1 - tested.mean()),
                     "TwoStage_sens": pred2[yte == 1].mean(),
                     "TwoStage_missed": int(((pred2 == 0) & (yte == 1)).sum()),
                     "TestAll_missed": int(((pred == 0) & (yte == 1)).sum())})
    return rows

def build(rule):
    out = []
    for d in (tr0, va0, te0):
        d = d.copy()
        g, lab = d["glucose"], d[TARGET]
        if rule == "Primary (physician label)":
            d["y"] = lab
        elif rule == "A: label OR glucose >= 11.1":
            d["y"] = ((lab == 1) | (g >= 11.1)).astype(int)
        elif rule == "B1: drop label-0 with glucose >= 11.1":
            d = d[~((lab == 0) & (g >= 11.1))].copy(); d["y"] = d[TARGET]
        elif rule == "B2: B1 + drop label-1 with glucose < 7.8":
            d = d[~(((lab == 0) & (g >= 11.1)) | ((lab == 1) & (g < 7.8)))].copy(); d["y"] = d[TARGET]
        out.append(d.reset_index(drop=True))
    return out

RULES = ["Primary (physician label)", "A: label OR glucose >= 11.1",
         "B1: drop label-0 with glucose >= 11.1", "B2: B1 + drop label-1 with glucose < 7.8"]
rows = []
for r in RULES:
    rows += evaluate(r, *build(r))
    print(f"  done: {r}")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(RES, "b18_label_audit_sensitivity.csv"), index=False)
t_band_htn.to_csv(os.path.join(RES, "b18_label_by_glucose_band_htn.csv"), index=False)
pd.DataFrame(tree_rows).to_csv(os.path.join(RES, "b18_label_rule_trees.csv"), index=False)

print("\n[3-4] Main metrics under the primary and sensitivity outcomes (locked test set):")
print("Reproduction check: primary ROC-AUC should be LR 0.826, CatBoost 0.860")
print(res.round(3).to_string(index=False))
print(f"\nB18 finished in {(time.time() - t0) / 60:.1f} min. Copy everything above and send it (aggregate numbers only).")
