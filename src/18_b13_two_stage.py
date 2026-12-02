# CARE-Diabetes | B13 Two-stage screening
# Notebook cell 34 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B13: TWO-STAGE SCREENING (lab-free triage -> glucose test only when needed)
#   Stage 1 : lab-free model (13 predictors, NO glucose) + Mondrian conformal prediction
#   Stage 2 : full model (14 predictors incl. glucose), used only for triaged participants
#   * Uses the SAME saved split (data/diabd_train / validation / test) -> nothing earlier changes
#   * All choices (alpha, rule-out threshold) fixed in advance or chosen on VALIDATION only
#   * Locked test set used once, for evaluation
# ==========================================================
import os, glob, json, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
from catboost import CatBoostClassifier

b13_t0 = time.time()
SEED, FIG_DPI, TARGET = 42, 600, "diabetic"
OUT = "/kaggle/working/CARE_Diabetes_v2"
RES, FIG = os.path.join(OUT, "results"), os.path.join(OUT, "figures")
TAB = os.path.join(RES, "manuscript_tables")
for d in (RES, FIG, TAB):
    os.makedirs(d, exist_ok=True)

# ---------- 1. Load the saved locked split ----------
def find(name):
    hits = glob.glob(f"/kaggle/working/**/{name}", recursive=True) + glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(f"{name} not found - run cells B1-B3 first (they save the locked split).")
    return hits[0]
tr = pd.read_csv(find("diabd_train.csv"))
va = pd.read_csv(find("diabd_validation.csv"))
te = pd.read_csv(find("diabd_test.csv"))

CONT = ["age", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi"]
BIN = ["gender", "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
FULL = ["age", "gender", "pulse_rate", "systolic_bp", "diastolic_bp", "glucose", "height", "weight", "bmi",
        "family_diabetes", "hypertensive", "family_hypertension", "cardiovascular_disease", "stroke"]
LABFREE = [f for f in FULL if f != "glucose"]
LIMITS = {"pulse_rate": (30, 200), "glucose": (1.5, 40), "height": (1.2, 2.2), "weight": (25, 250), "bmi": (10, 80)}
for d in (tr, va, te):                                      # idempotent: same limits as B3
    for f, (lo, hi) in LIMITS.items():
        d.loc[~d[f].between(lo, hi), f] = np.nan
y_tr, y_va, y_te = (d[TARGET].values.astype(int) for d in (tr, va, te))
assert (len(te), y_te.sum(), len(va), y_va.sum(), len(tr), y_tr.sum()) == (1058, 68, 635, 41, 3595, 233), \
    "Split does not match the locked split used in the paper"

def make_pre(feats):
    c = [f for f in feats if f in CONT]; b = [f for f in feats if f in BIN]
    return ColumnTransformer([("c", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), c),
                              ("b", SimpleImputer(strategy="most_frequent"), b)], remainder="drop")

def youden(y, p):
    fpr, tpr, thr = roc_curve(y, p); return float(thr[np.argmax(tpr - fpr)])

def fit(model_name, feats):
    pre = make_pre(feats).fit(tr[feats])                     # TRAIN only
    Xtr, Xva, Xte = (pre.transform(d[feats]) for d in (tr, va, te))
    if model_name == "LR":
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, random_state=SEED).fit(Xtr, y_tr)
    else:
        m = CatBoostClassifier(iterations=2000, learning_rate=0.03, depth=4, auto_class_weights="Balanced",
                               eval_metric="Logloss", early_stopping_rounds=100, use_best_model=True,
                               random_seed=SEED, verbose=0, allow_writing_files=False)
        m.fit(Xtr, y_tr, eval_set=(Xva, y_va))
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    return {"p_val": pv, "p_test": pt, "thr": youden(y_va, pv)}

def mondrian(p_cal, y_cal, p_new, alpha):
    q = {}
    for c in (0, 1):
        s = (1 - p_cal[y_cal == 1]) if c == 1 else p_cal[y_cal == 0]
        lvl = np.ceil((len(s) + 1) * (1 - alpha)) / len(s)
        q[c] = 1.0 if lvl > 1 else float(np.quantile(s, lvl, method="higher"))
    inc0, inc1 = p_new <= q[0], (1 - p_new) <= q[1]
    return inc0, inc1

# ---------- 2. Fit stage-1 (lab-free) and stage-2 (full) models ----------
MODELS = ["LR", "CatBoost"]
S1 = {m: fit(m, LABFREE) for m in MODELS}
S2 = {m: fit(m, FULL) for m in MODELS}
check = {m: round(roc_auc_score(y_te, S2[m]["p_test"]), 3) for m in MODELS}
print("Reproduction check - full-model test ROC-AUC (paper: LR 0.826, CatBoost 0.860):", check)
print("Lab-free stage-1 test ROC-AUC:", {m: round(roc_auc_score(y_te, S1[m]["p_test"]), 3) for m in MODELS})

# ---------- 3. Screening strategies on the locked test set ----------
def summarise(name, s1m, s2m, tested, pred):
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    return {"Strategy": name, "Stage1_model": s1m, "Stage2_model": s2m,
            "Glucose_tests_pct": 100 * tested.mean(), "Tests_saved_pct": 100 * (1 - tested.mean()),
            "Sensitivity": tp / (tp + fn), "Specificity": tn / (tn + fp), "PPV": tp / (tp + fp) if tp + fp else np.nan,
            "Missed_cases": int(fn), "False_positives": int(fp), "Cases_not_tested": int(((~tested) & (y_te == 1)).sum())}

def strategies(s1m, s2m):
    st1, st2 = S1[s1m], S2[s2m]
    full_pred = (st2["p_test"] >= st2["thr"]).astype(int)
    out = [summarise("A: Test everyone (glucose + full model)", "-", s2m, np.ones(len(y_te), bool), full_pred),
           summarise("B: Lab-free model only (no glucose tests)", s1m, "-", np.zeros(len(y_te), bool),
                     (st1["p_test"] >= st1["thr"]).astype(int))]
    for alpha in (0.10, 0.05):
        inc0, inc1 = mondrian(st1["p_val"], y_va, st1["p_test"], alpha)
        tested = ~(inc0 & ~inc1)                     # rule out only confident {non-diabetic} sets
        pred = np.where(tested, full_pred, 0)
        out.append(summarise(f"C: Two-stage conformal (alpha={alpha:.2f})", s1m, s2m, tested, pred))
    # D: rule-out threshold chosen on VALIDATION so that stage-1 sensitivity >= 95% (no conformal)
    pv = st1["p_val"]; cand = np.sort(np.unique(pv))
    ok = [t for t in cand if ((pv >= t) & (y_va == 1)).sum() / (y_va == 1).sum() >= 0.95]
    t_ro = max(ok)
    tested = st1["p_test"] >= t_ro
    out.append(summarise("D: Two-stage risk threshold (val. sensitivity >= 95%)", s1m, s2m, tested,
                         np.where(tested, full_pred, 0)))
    return out

rows = []
for m in MODELS:
    rows += strategies(m, m)
res = pd.DataFrame(rows)

# ---------- 4. Bootstrap 95% CIs (1,000 paired resamples of the test set) ----------
rng = np.random.RandomState(SEED); B = 1000
idx = [rng.randint(0, len(y_te), len(y_te)) for _ in range(B)]
def boot_ci(s1m, s2m, strategy_row):
    name = strategy_row["Strategy"]; st1, st2 = S1[s1m] if s1m != "-" else None, S2[s2m] if s2m != "-" else None
    vals = {"Tests_saved_pct": [], "Sensitivity": [], "Specificity": []}
    for ii in idx:
        y = y_te[ii]
        if name.startswith("A"):
            tested = np.ones(len(ii), bool); pred = (st2["p_test"][ii] >= st2["thr"]).astype(int)
        elif name.startswith("B"):
            tested = np.zeros(len(ii), bool); pred = (st1["p_test"][ii] >= st1["thr"]).astype(int)
        else:
            full_pred = (st2["p_test"][ii] >= st2["thr"]).astype(int)
            if name.startswith("C"):
                alpha = float(name.split("=")[1].rstrip(")"))
                inc0, inc1 = mondrian(st1["p_val"], y_va, st1["p_test"][ii], alpha); tested = ~(inc0 & ~inc1)
            else:
                pv = st1["p_val"]; cand = np.sort(np.unique(pv))
                t_ro = max(t for t in cand if ((pv >= t) & (y_va == 1)).sum() / (y_va == 1).sum() >= 0.95)
                tested = st1["p_test"][ii] >= t_ro
            pred = np.where(tested, full_pred, 0)
        tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
        tn = ((pred == 0) & (y == 0)).sum(); fp = ((pred == 1) & (y == 0)).sum()
        vals["Tests_saved_pct"].append(100 * (1 - tested.mean()))
        vals["Sensitivity"].append(tp / (tp + fn)); vals["Specificity"].append(tn / (tn + fp))
    return {f"{k}_CI": f"{np.percentile(v, 2.5):.1f}-{np.percentile(v, 97.5):.1f}" if k.startswith("Tests")
            else f"{np.percentile(v, 2.5):.3f}-{np.percentile(v, 97.5):.3f}" for k, v in vals.items()}
res = pd.concat([res, pd.DataFrame([boot_ci(r.Stage1_model, r.Stage2_model, r) for _, r in res.iterrows()])], axis=1)
res.to_csv(os.path.join(RES, "b13_two_stage_screening.csv"), index=False)

t25 = res[["Stage2_model", "Strategy", "Glucose_tests_pct", "Tests_saved_pct", "Tests_saved_pct_CI", "Sensitivity",
           "Sensitivity_CI", "Specificity", "Specificity_CI", "PPV", "Missed_cases", "Cases_not_tested"]].copy()
t25.loc[t25["Stage2_model"] == "-", "Stage2_model"] = res.loc[t25["Stage2_model"] == "-", "Stage1_model"]
t25 = t25.rename(columns={"Stage2_model": "Model family"}).round(3)
t25.to_csv(os.path.join(TAB, "TableS25_Two_stage_screening.csv"), index=False)

# ---------- 5. Figure: glucose tests used vs sensitivity ----------
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
mk = {"A": "s", "B": "X", "C": "o", "D": "^"}
for a, m in zip(ax, MODELS):
    d = res[(res["Stage1_model"] == m) | ((res["Stage1_model"] == "-") & (res["Stage2_model"] == m))]
    for _, r in d.iterrows():
        a.scatter(r["Glucose_tests_pct"], r["Sensitivity"], marker=mk[r["Strategy"][0]], s=70, zorder=3)
        a.annotate(r["Strategy"].split(":")[0] + (" " + r["Strategy"].split("(")[1].rstrip(")") if "alpha" in r["Strategy"] else ""),
                   (r["Glucose_tests_pct"], r["Sensitivity"]), xytext=(6, -3), textcoords="offset points", fontsize=8)
    a.set(xlabel="Participants receiving a glucose test (%)", xlim=(-5, 105), title=f"{m} (stage 1 and stage 2)")
    a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Sensitivity (locked DiaBD test set)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig29_two_stage_screening.png"), dpi=FIG_DPI); plt.show()

# ---------- 6. Print ----------
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"\nB13 finished in {(time.time() - b13_t0) / 60:.1f} min | locked test n={len(y_te)}, diabetic={int(y_te.sum())}")
print(res[["Stage1_model", "Stage2_model", "Strategy", "Glucose_tests_pct", "Tests_saved_pct", "Tests_saved_pct_CI",
           "Sensitivity", "Sensitivity_CI", "Specificity", "Specificity_CI", "PPV", "Missed_cases",
           "Cases_not_tested"]].round(3).to_string(index=False))
print("\nSaved: results/b13_two_stage_screening.csv, manuscript_tables/TableS25_Two_stage_screening.csv,")
print("       figures/fig29_two_stage_screening.png")
