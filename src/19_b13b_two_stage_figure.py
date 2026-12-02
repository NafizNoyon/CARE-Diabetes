# CARE-Diabetes | B13b Two-stage screening figure
# Notebook cell 35 of notebooks/CARE_Diabetes_pipeline.ipynb.
# Cells are run in order in one session; later steps use objects and files created by earlier steps.

# ==========================================================
# STEP B13b: PUBLICATION FIGURE FOR THE TWO-STAGE SCREENING (reads saved B13 results only)
# ==========================================================
import os, numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = "/kaggle/working/CARE_Diabetes_v2"
res = pd.read_csv(os.path.join(OUT, "results", "b13_two_stage_screening.csv"))
res["key"] = res["Strategy"].str.extract(r"^([A-D])")[0] + np.where(res["Strategy"].str.contains("0.05"), "05", "")
lo_hi = res["Sensitivity_CI"].str.split("-", expand=True).astype(float)
res["s_lo"], res["s_hi"] = lo_hi[0], lo_hi[1]

STYLE = {  # key: (marker, colour, legend label)
    "A":   ("s", "#1f4e79", "A: glucose test for everyone"),
    "B":   ("X", "#c0504d", "B: lab-free model only (no glucose test)"),
    "C":   ("o", "#2e8b57", r"C: two-stage, conformal ($\alpha$ = 0.10)"),
    "C05": ("D", "#7fbf7f", r"C: two-stage, conformal ($\alpha$ = 0.05)"),
    "D":   ("^", "#e69f00", "D: two-stage, risk threshold"),
}
fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
for ax, m, lab in zip(axes, ["LR", "CatBoost"], ["(a) Logistic regression", "(b) CatBoost"]):
    d = res[(res["Stage1_model"] == m) | ((res["Stage1_model"] == "-") & (res["Stage2_model"] == m))]
    for _, r in d.iterrows():
        mk, col, _ = STYLE[r["key"]]
        x = r["Glucose_tests_pct"] + (1.6 if r["key"] == "D" else 0)   # D coincides with C (alpha=0.10): small offset
        ax.errorbar(x, r["Sensitivity"], yerr=[[r["Sensitivity"] - r["s_lo"]], [r["s_hi"] - r["Sensitivity"]]],
                    fmt=mk, color=col, ms=8, mec="black", mew=0.5, elinewidth=0.9, capsize=3, zorder=3)
        same = d[(d["key"] == "C") & np.isclose(d["Glucose_tests_pct"], r["Glucose_tests_pct"])
                 & (d["Missed_cases"] == r["Missed_cases"])]
        if r["key"] == "D" and len(same):          # D identical to C (alpha=0.10): label once
            continue
        txt = f"{int(r['Missed_cases'])} missed" + (" (C = D)" if r["key"] == "C" and (d["key"] == "D").any()
              and np.isclose(d.loc[d["key"] == "D", "Glucose_tests_pct"].iloc[0], r["Glucose_tests_pct"]) else "")
        left = r["key"] == "C"
        ax.annotate(txt, (r["Glucose_tests_pct"], r["Sensitivity"]), xytext=(-9 if left else 9, -4),
                    textcoords="offset points", fontsize=7.5, color="#333333", ha="right" if left else "left")
    ax.set_xlim(-6, 108); ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Participants receiving a glucose test (%)")
    ax.text(0.02, 0.98, lab, transform=ax.transAxes, va="top", fontsize=10, fontweight="bold")
    ax.grid(axis="y", lw=0.4, alpha=0.5); ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("Sensitivity (95% CI), locked DiaBD test set")
handles = [Line2D([], [], marker=v[0], color=v[1], mec="black", mew=0.5, ls="", ms=8, label=v[2]) for v in STYLE.values()]
fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.1, 1, 1))
path = os.path.join(OUT, "figures", "fig29_two_stage_screening.png")
fig.savefig(path, dpi=600, bbox_inches="tight"); plt.show()
print("Saved:", path, "| 68 diabetic participants in the test set; 'missed' = false negatives")
