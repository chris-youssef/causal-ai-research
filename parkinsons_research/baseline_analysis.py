import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.stats as stats


df = pd.read_csv(Path(__file__).resolve().parent / "pd_dataset.csv")

pd_df = df[df["COHORT"] == 1].copy()
baseline_df = pd_df[pd_df["YEAR"] == 0].copy()

numerical_cols = [
    "age_at_visit",
    "MIA_PUTAMEN_BILAT",
    "updrs3_score",
    "rem",
    "nfl_serum",
    "moca"
]

correlations = baseline_df[numerical_cols].corr()

print(correlations["moca"].to_string())
print()

remaining_cols = [
    "CSFSAA",
    "td_pigd",
    "MCI_testscores",
    "orthostasis",
    "upsit_pctl15",
    "subgroup"
]


td_pigd_data = baseline_df[["td_pigd", "moca"]].dropna()
r, p = stats.pointbiserialr(td_pigd_data["td_pigd"], td_pigd_data["moca"])

print(f"TD/PIGD vs MoCA correlation: {r}")
print(f"P-value: {p}")
print()

mci_data = baseline_df[["MCI_testscores", "moca"]].dropna()
r, p = stats.pointbiserialr(mci_data["MCI_testscores"], mci_data["moca"])

print(f"MCI Test Scores vs MoCA correlation: {r}")
print(f"P-value: {p}")
print()

orthostasis_data = baseline_df[["orthostasis", "moca"]].dropna()
r, p = stats.pointbiserialr(orthostasis_data["orthostasis"], orthostasis_data["moca"])

print(f"Orthostasis vs MoCA correlation: {r}")
print(f"P-value: {p}")
print()

upsit_data = baseline_df[["upsit_pctl15", "moca"]].dropna()
r, p = stats.pointbiserialr(upsit_data["upsit_pctl15"], upsit_data["moca"])

print(f"UPSIT vs MoCA correlation: {r}")
print(f"P-value: {p}")
print()

csfsaa_data = baseline_df[["CSFSAA", "moca"]].dropna()

print("CSFSAA vs MoCA")
print(csfsaa_data.groupby("CSFSAA")["moca"].agg(["mean", "count"]).to_string())
print()

subgroup_data = baseline_df[["subgroup", "moca"]].dropna()

print("Subgroup vs MoCA")
print(subgroup_data.groupby("subgroup")["moca"].agg(["mean", "count"]).to_string())
print()