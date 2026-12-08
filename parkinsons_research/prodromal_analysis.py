import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.stats as stats


df = pd.read_csv(Path(__file__).resolve().parent / "pd_dataset.csv")


# Identify prodromal patients at baseline and retain their longitudinal observations
prodromal_ids = df[(df["COHORT"] == 4) & (df["YEAR"] == 0)]["PATNO"].unique()

prodromal_df = df[df["PATNO"].isin(prodromal_ids)].copy()


# Exclude patients  diagnosed with Parkinson's at baseline
baseline_pd_ids = prodromal_df[(prodromal_df["PRIMDIAG"] == 1) & (prodromal_df["YEAR"] == 0)]["PATNO"].unique()

prodromal_df = prodromal_df[~prodromal_df["PATNO"].isin(baseline_pd_ids)].copy()


# Exclude patients with missing baseline diagnoses
baseline_missing_ids = prodromal_df[(prodromal_df["YEAR"] == 0) & (prodromal_df["PRIMDIAG"].isna())]["PATNO"].unique()

prodromal_df = prodromal_df[~prodromal_df["PATNO"].isin(baseline_missing_ids)].copy()


# Retain patients with at least one valid follow-up diagnosis
followup_ids = prodromal_df[(prodromal_df["YEAR"] > 0) & (prodromal_df["PRIMDIAG"].notna())]["PATNO"].unique()

prodromal_df = prodromal_df[prodromal_df["PATNO"].isin(followup_ids)].copy()


# Identify converters and create binary conversion status (1 = converted, 0 = no observed conversion)
converted_ids = prodromal_df[(prodromal_df["PRIMDIAG"] == 1) & (prodromal_df["YEAR"] > 0)]["PATNO"].unique()

prodromal_df["converted_to_pd"] = prodromal_df["PATNO"].isin(converted_ids).astype(int)


# Summarize the research population and observed conversion rates
print(f"Total patients: {prodromal_df['PATNO'].nunique()}")
print(f"Converters: {len(converted_ids)} ({len(converted_ids) / prodromal_df['PATNO'].nunique() * 100:.2f}%)")
print(f"Non-converters: {prodromal_df['PATNO'].nunique() - len(converted_ids)} ({((prodromal_df['PATNO'].nunique() - len(converted_ids)) / prodromal_df['PATNO'].nunique()) * 100:.2f}%)")

# Identify each converter's earliest recorded Parkinson's diagnosis year
conversion_years = prodromal_df[prodromal_df["PRIMDIAG"] == 1].groupby("PATNO")
conversion_years = conversion_years["YEAR"].min()

prodromal_df["conversion_year"] = prodromal_df["PATNO"].map(conversion_years)

# Exclude observations during and after conversion while retaining non-converter observations
preconversion_df = prodromal_df[(prodromal_df["converted_to_pd"] == 0) |
                               (prodromal_df["YEAR"] < prodromal_df["conversion_year"])].copy()

# MoCA progression analysis: remove missing scores and sort chronologically
moca_df = preconversion_df[preconversion_df["moca"].notna()].copy()

moca_df = moca_df.sort_values(["PATNO", "YEAR"])

# Extract each patient's first and last valid MoCA measurements and corresponding years
moca_df = moca_df.groupby("PATNO").agg(
    first_moca = ("moca", "first"),
    last_moca = ("moca", "last"),
    first_year = ("YEAR", "first"),
    last_year = ("YEAR", "last"))

# Exclude patients without measurements from at least two distinct years
moca_df = moca_df[moca_df["first_year"] != moca_df["last_year"]]

# Calculate annualized MoCA change for each patient
moca_df["annual_moca_change"] = (moca_df["last_moca"] - moca_df["first_moca"]) / (moca_df["last_year"] - moca_df["first_year"])

# Restore patient-level conversion status following aggregation
moca_df["converted_to_pd"] = moca_df.index.isin(converted_ids).astype(int)

