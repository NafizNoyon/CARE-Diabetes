# CARE-Diabetes | helper (notebook cell 39)

import pandas as pd
pd.set_option("display.width", 250, "display.max_columns", None)
t = pd.read_csv("/kaggle/working/CARE_Diabetes_v2/results/manuscript_tables/TableS26_Extended_external_validation.csv")
print(t.to_string(index=False))
r = pd.read_csv("/kaggle/working/CARE_Diabetes_v2/results/b14_extended_external_validation.csv")
print(r[["Experiment","Model","External_all_PR_AUC","External_all_Sensitivity","External_all_Specificity","Spearman_internal_vs_external"]].round(3).to_string(index=False))
