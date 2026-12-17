import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import scipy.stats as stats


df = pd.read_csv(Path(__file__).resolve().parent / "pd_dataset.csv")


pd.set_option("display.float_format", lambda x: f"{x:.6f}" if abs(x) >= 0.000001 or x == 0 else f"{x:.6e}")

# Identify prodromal patients at baseline and retain their longitudinal observations
prodromal_ids = df[(df["COHORT"] == 4) & (df["YEAR"] == 0)]["PATNO"].unique()

prodromal_df = df[df["PATNO"].isin(prodromal_ids)].copy()


# Exclude patients diagnosed with Parkinson's at baseline
baseline_pd_ids = prodromal_df[(prodromal_df["PRIMDIAG"] == 1) & (prodromal_df["YEAR"] == 0)]["PATNO"].unique()

prodromal_df = prodromal_df[~prodromal_df["PATNO"].isin(baseline_pd_ids)].copy()


# Exclude patients with missing baseline diagnoses
baseline_missing_ids = prodromal_df[(prodromal_df["YEAR"] == 0) & (prodromal_df["PRIMDIAG"].isna())]["PATNO"].unique()

prodromal_df = prodromal_df[~prodromal_df["PATNO"].isin(baseline_missing_ids)].copy()


# Retain patients with at least one valid follow-up diagnosis
followup_ids = prodromal_df[(prodromal_df["YEAR"] > 0) & (prodromal_df["PRIMDIAG"].notna())]["PATNO"].unique()

prodromal_df = prodromal_df[prodromal_df["PATNO"].isin(followup_ids)].copy()


# Identify converters and create binary conversion status
converted_ids = prodromal_df[(prodromal_df["PRIMDIAG"] == 1) & (prodromal_df["YEAR"] > 0)]["PATNO"].unique()

prodromal_df["converted_to_pd"] = prodromal_df["PATNO"].isin(converted_ids).astype(int)



print(f"Total patients: {prodromal_df['PATNO'].nunique()}")
print(f"Converters: {len(converted_ids)} ({len(converted_ids) / prodromal_df['PATNO'].nunique() * 100:.2f}%)")
print(f"Non-converters: {prodromal_df['PATNO'].nunique() - len(converted_ids)} ({((prodromal_df['PATNO'].nunique() - len(converted_ids)) / prodromal_df['PATNO'].nunique()) * 100:.2f}%)")


# Identify each converter's earliest recorded Parkinson's diagnosis year
conversion_years = prodromal_df[(prodromal_df["PRIMDIAG"] == 1) & (prodromal_df["YEAR"] > 0)].groupby("PATNO")

conversion_years = conversion_years["YEAR"].min()

prodromal_df["conversion_year"] = prodromal_df["PATNO"].map(conversion_years)


# Exclude observations during and after conversion
preconversion_df = prodromal_df[(prodromal_df["converted_to_pd"] == 0) |
                               (prodromal_df["YEAR"] < prodromal_df["conversion_year"])].copy()


# Key numerical features selected for longitudinal progression analysis
variables = [

    # DaTscan
    "MIA_PUTAMEN_BILAT",
    "MIA_PUTAMEN_L",
    "MIA_PUTAMEN_R",
    "MIA_CAUDATE_BILAT",
    "MIA_CAUDATE_L",
    "MIA_CAUDATE_R",
    "MIA_STRIATUM_BILAT",
    "MIA_STRIATUM_L",
    "MIA_STRIATUM_R",
    "MIA_LOWPUT_EXPECTED",

    # Motor
    "updrs3_score",
    "updrs3_score_on",
    "updrs2_score",
    "updrs4_score",
    "pigd",

    # Global cognition
    "moca",
    "COG_COMPOSITE_EXT",

    # Cognitive domains
    "hvlt_discrimination",
    "hvlt_immediaterecall",
    "hvlt_retention",
    "bjlot",
    "lns",
    "SDMTOTAL",
    "VLTANIM",
    "TMT_A",
    "TMT_B",
    "lexical",
    "clockdraw",
    "MODBNT",

    # Autonomic
    "scopa",
    "scopa_cv",
    "scopa_gi",
    "scopa_ur",

    # Sleep and olfaction
    "rem",
    "ess",
    "upsit",

    # Neuropsychiatric
    "gds",
    "stai",

    # Function
    "MSEADLG",
    "updrs1_score",
    "PDAQ27",
    "nqol_cogns",
    "nqol_comms",
    "nqol_lefs",
    "nqol_uefs",

    # AD co-pathology
    "abeta",
    "tau",
    "ptau",
    "IU_pTau181_CSF",
    "Lilly_ptau217p",

    # Neuronal injury
    "nfl_serum",
    "IU_NFL_plasma_mean",
    "IU_GFAP_plasma_mean",
    "NFL_CSF",

    # Other biomarkers
    "urate",
    "asyn",
    "total_di_22_6_BMP",
    "Roche_IL_6_CSF",
    "Roche_YKL40_CSF"
]


results = []

progression_data = {}


for variable in variables:

    # Skip unavailable or non-numerical variables
    if variable not in preconversion_df.columns:
        continue

    if not pd.api.types.is_numeric_dtype(preconversion_df[variable]):
        print(f"Non-numerical column: {variable}")
        continue


    # Remove missing measurements and sort chronologically
    variable_df = preconversion_df.dropna(subset=[variable, "YEAR"]).copy()

    variable_df = variable_df.sort_values(["PATNO", "YEAR"])


    # Extract each patient's first and last valid measurements
    variable_df = variable_df.groupby("PATNO").agg(
        first_value = (variable, "first"),
        last_value = (variable, "last"),
        first_year = ("YEAR", "first"),
        last_year = ("YEAR", "last"))


    # Require measurements from at least two distinct years
    variable_df = variable_df[variable_df["last_year"] > variable_df["first_year"]].copy()


    # Calculate annualized change and restore conversion status
    variable_df["annual_change"] = (variable_df["last_value"] - variable_df["first_value"]) / (variable_df["last_year"] - variable_df["first_year"])

    variable_df["converted_to_pd"] = variable_df.index.isin(converted_ids).astype(int)


    # Separate converters and non-converters
    converters = variable_df[variable_df["converted_to_pd"] == 1]["annual_change"]

    non_converters = variable_df[variable_df["converted_to_pd"] == 0]["annual_change"]


    # Perform point-biserial correlation
    if variable_df["converted_to_pd"].nunique() == 2 and variable_df["annual_change"].nunique() > 1:

        correlation, p_value = stats.pointbiserialr(
            variable_df["converted_to_pd"],
            variable_df["annual_change"])

    else:
        correlation, p_value = float("nan"), float("nan")


    # Store statistical results
    results.append({
        "Variable": variable,
        "Sample Size": len(variable_df),
        "Converters": len(converters),
        "Non-Converters": len(non_converters),
        "Converter Mean Change": converters.mean(),
        "Non-Converter Mean Change": non_converters.mean(),
        "Correlation": correlation,
        "P-Value": p_value
    })


# Display correlation results
results_df = pd.DataFrame(results)


# Correct for multiple comparisons using Bonferroni correction
number_of_tests = results_df["P-Value"].count()

results_df["Adjusted P-Value"] = (results_df["P-Value"] * number_of_tests).clip(upper=1)


# Sort results by statistical significance
results_df = results_df.sort_values("P-Value")


print("\nLongitudinal Correlation Results:\n")

print(results_df.to_string(index=False))

print(f"\nNumber of completed correlation tests: {number_of_tests}")

# Display statistically significant results after Bonferroni correction
significant_results = results_df[results_df["Adjusted P-Value"] < 0.05]


print(significant_results.to_string(index=False))

print(f"\nNumber of significant features: {len(significant_results)}")


pd.DataFrame({"PATNO": sorted(converted_ids)}).to_csv("converter_ids.csv", index=False)


pd.DataFrame({"PATNO": sorted(converted_ids)}).to_csv(
    Path.home() / "Downloads" / "converter_ids.csv",
    index=False
)

significant_results.to_csv(
    Path.home() / "Downloads" / "significant_results.csv",
    index=False
)

print()
print(df.columns.tolist())
print(f"Total columns: {len(df.columns)}")
