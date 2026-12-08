import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.stats as stats


df = pd.read_csv(Path(__file__).resolve().parent / "pd_dataset.csv")

pd_df = df[df["COHORT"] == 1].copy()
baseline_df = pd_df[pd_df["YEAR"] == 0].copy()

progression_df = pd_df.sort_values(by=["PATNO", "YEAR"])

non_null_progression_df = progression_df.dropna(subset=["moca"])

first_df = non_null_progression_df.groupby("PATNO").first()
last_df = non_null_progression_df.groupby("PATNO").last()

moca_change = last_df["moca"] - first_df["moca"]

moca_counts = pd_df.groupby("PATNO")["moca"].count()

valid_moca_change = moca_change[moca_counts >= 2]

print(f"Average Moca Change: {valid_moca_change.mean()}")

year_difference = last_df["YEAR"] - first_df["YEAR"]
valid_year_difference = year_difference[year_difference > 0]

annual_moca_change = valid_moca_change / valid_year_difference

print(f"Average Annual Moca Change: {annual_moca_change.mean()}")
print()


baseline_age = baseline_df["age_at_visit"]
baseline_age = baseline_df.set_index("PATNO")["age_at_visit"]

age_moca_correlation = baseline_age.corr(annual_moca_change)
print(f"Correlation between baseline age and annual Moca change: {age_moca_correlation}")

age_moca_data = pd.concat([baseline_age, annual_moca_change], axis=1).dropna()
age_moca_r, age_moca_p = stats.pearsonr(age_moca_data.iloc[:, 0], age_moca_data.iloc[:, 1])
print(f"P-value between baseline age and annual Moca change: {age_moca_p}")
print()


baseline_updrs3 = baseline_df.set_index("PATNO")["updrs3_score"]

updrs3_moca_correlation = baseline_updrs3.corr(annual_moca_change)
print(f"Correlation between baseline UPDRS3 score and annual Moca change: {updrs3_moca_correlation}")

updrs3_moca_data = pd.concat([baseline_updrs3, annual_moca_change], axis=1).dropna()
updrs3_moca_r, updrs3_moca_p = stats.pearsonr(updrs3_moca_data.iloc[:, 0], updrs3_moca_data.iloc[:, 1])
print(f"P-value between baseline UPDRS3 score and annual Moca change: {updrs3_moca_p}")
print()


baseline_nfl = baseline_df.set_index("PATNO")["nfl_serum"]

nfl_moca_correlation = baseline_nfl.corr(annual_moca_change)
print(f"Correlation between baseline NFL serum and annual Moca change: {nfl_moca_correlation}")

nfl_moca_data = pd.concat([baseline_nfl, annual_moca_change], axis=1).dropna()
nfl_moca_r, nfl_moca_p = stats.pearsonr(nfl_moca_data.iloc[:, 0], nfl_moca_data.iloc[:, 1])
print(f"P-value between baseline NFL serum and annual Moca change: {nfl_moca_p}")
print()
