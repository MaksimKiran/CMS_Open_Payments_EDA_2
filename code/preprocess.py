import pandas as pd
import numpy as np
import os
from pathlib import Path

RUN_DIAGNOSTICS = True

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
os.makedirs(DATA_DIR, exist_ok=True)
RAW_PATH = DATA_DIR / "raw_data.csv"
RAW_CACHE_PATH = DATA_DIR / "raw_data_cache.parquet"
AGG_DIR = DATA_DIR / "aggregates"
os.makedirs(AGG_DIR, exist_ok=True)

COMPANY = "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name"
AMOUNT = "Total_Amount_of_Payment_USDollars"

USECOLS = [
    "Record_ID",
    "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name",
    "Covered_Recipient_Profile_ID",
    "Teaching_Hospital_ID",
    "Covered_Recipient_Type",
    "Recipient_State",
    "Covered_Recipient_Specialty_1",
    "Total_Amount_of_Payment_USDollars",
    "Date_of_Payment",
    "Nature_of_Payment_or_Transfer_of_Value",
    "Form_of_Payment_or_Transfer_of_Value",
    "Number_of_Payments_Included_in_Total_Amount",
    "Related_Product_Indicator",
    "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_1",
]

DTYPES = {
    "Record_ID" : "string",
    "Applicable_Manufacturer_or_Applicable_GPO_Making_Payment_Name": "string",
    "Covered_Recipient_Profile_ID": "string",
    "Teaching_Hospital_ID" : "string",
    "Covered_Recipient_Type": "category",
    "Recipient_State": "category",
    "Covered_Recipient_Specialty_1": "string",
    "Total_Amount_of_Payment_USDollars": "float64",
    "Nature_of_Payment_or_Transfer_of_Value": "category",
    "Form_of_Payment_or_Transfer_of_Value": "category",
    "Number_of_Payments_Included_in_Total_Amount": "Int32",
    "Related_Product_Indicator": "category",
    "Name_of_Drug_or_Biological_or_Device_or_Medical_Supply_1": "string",
}

if os.path.exists(RAW_CACHE_PATH):
    df = pd.read_parquet(RAW_CACHE_PATH)
    print(f"Loaded {len(df):,} rows from cache")
else:
    df = pd.read_csv(
        RAW_PATH,
        usecols=USECOLS,
        dtype=DTYPES,
        parse_dates=["Date_of_Payment"],
        low_memory=False,
    )
    df.to_parquet(RAW_CACHE_PATH, index=False)
    print(f"Loaded {len(df):,} rows from CSV and cached to parquet")

if RUN_DIAGNOSTICS:
    print(df["Covered_Recipient_Type"].value_counts())
    print(df["Covered_Recipient_Type"].value_counts(normalize=True) * 100)
    print("NaNs:\n", df.isna().sum())

# Missing values
# If company name or amount is missing there's not much we can analyze
df = df.dropna(subset=[AMOUNT, COMPANY])

# ===== CHANGE vs previous version: teaching hospitals are split off into their own small dataset =====
# A hospital is an institution, so a payment to it is not comparable to a payment to one practitioner.
# They are NOT part of the main analysis anymore. This replaces the old "Teaching Hospital" specialty and the "TH_" IDs.
th_mask = df["Covered_Recipient_Type"].str.contains("Teaching")
# Profile ID and specialty are empty for hospitals, so they are dropped from this dataset (the hospital has its own ID)
hospitals = df[th_mask].drop(columns=["Covered_Recipient_Profile_ID", "Covered_Recipient_Specialty_1"]).copy()
# The main dataset has only physicians and non-physician practitioners, and no hospital ID column
df = df[~th_mask].drop(columns=["Teaching_Hospital_ID"]).copy()
# ===== END CHANGE =====

if RUN_DIAGNOSTICS:
    print("Here! Recipient ID's and specialty nan check (main dataset).")
    print(df["Covered_Recipient_Profile_ID"].isna().sum(), df["Covered_Recipient_Specialty_1"].isna().sum())
    hospital_share = hospitals[AMOUNT].sum() / (hospitals[AMOUNT].sum() + df[AMOUNT].sum())
    print(f"Teaching hospitals: {len(hospitals):,} rows, {hospital_share:.2%} of all payment dollars")

raw_specialty = df["Covered_Recipient_Specialty_1"]
specialty_parts = raw_specialty.str.split("|")
is_physician = df["Covered_Recipient_Type"] == "Covered Recipient Physician"

if RUN_DIAGNOSTICS:
    segment_counts = specialty_parts.str.len()
    print(pd.crosstab(df["Covered_Recipient_Type"], segment_counts))

segment_2 = specialty_parts.str[1]
segment_last = specialty_parts.str[-1]

extracted = np.where(is_physician, segment_2, segment_last)
df["Covered_Recipient_Specialty_1"] = pd.Series(extracted, index=df.index).fillna(raw_specialty)

# Duplicates
before = len(df)
df = df.drop_duplicates()
hospitals = hospitals.drop_duplicates()

if RUN_DIAGNOSTICS:
    print(f"Dropped {before - len(df):,} duplicate rows")

# Company name standardization check
if RUN_DIAGNOSTICS:
    company_names = df[COMPANY]

    normalized_names = (
        company_names
        .str.upper()
        .str.replace(r"[^A-Z0-9]", "", regex=True)
    )

    name_variants = pd.DataFrame({
        "original": company_names,
        "normalized": normalized_names
    }).drop_duplicates()

    suspicious = (
        name_variants.groupby("normalized")["original"]
        .agg(list)
    )

    suspicious = suspicious[suspicious.str.len() > 1]

    print(f"Potential company-name variants: {len(suspicious):,}")
    for variants in suspicious.head(20):
        print(variants)

# Standardize company names
# The most common spelling is chosen using both datasets, so the hospital dataset uses the same names as the main one
def normalize(names):
    return names.str.casefold().str.replace(r"[^a-z0-9]", "", regex=True)

all_names = pd.concat([df[COMPANY], hospitals[COMPANY]])
canonical_names = (
    pd.DataFrame({
        "normalized": normalize(all_names),
        "original": all_names
    })
    .groupby("normalized")["original"]
    .agg(lambda x: x.mode().iloc[0])
)

df[COMPANY] = normalize(df[COMPANY]).map(canonical_names)
hospitals[COMPANY] = normalize(hospitals[COMPANY]).map(canonical_names)

# Log-transform
df["Log_Amount"] = np.log1p(df[AMOUNT])
hospitals["Log_Amount"] = np.log1p(hospitals[AMOUNT])

# Aggregated tables (main dataset only, no teaching hospitals)


company_specialty = (
    df.groupby([COMPANY, "Covered_Recipient_Specialty_1"], observed=True)
      .agg(total_amount=("Total_Amount_of_Payment_USDollars", "sum"),
           n_payments=("Number_of_Payments_Included_in_Total_Amount", "sum"),
           n_recipients=("Covered_Recipient_Profile_ID", "nunique"))
      .reset_index()
)
company_specialty["mean_amount"] = (
    company_specialty["total_amount"] / company_specialty["n_payments"]
)

company_physician = (
    df.groupby([COMPANY, "Covered_Recipient_Profile_ID"], observed=True)
      .agg(total_amount=("Total_Amount_of_Payment_USDollars", "sum"),
           n_payments=("Number_of_Payments_Included_in_Total_Amount", "sum"))
      .reset_index()
)

# This is really just a specialty aggregated table, since year is constant in this dataset (2024).
specialty_year = (
    df.groupby("Covered_Recipient_Specialty_1", observed=True)
      .agg(total_amount=("Total_Amount_of_Payment_USDollars", "sum"),
           n_payments=("Number_of_Payments_Included_in_Total_Amount", "sum"))
      .reset_index()
)

if RUN_DIAGNOSTICS:
    print(f"company_specialty: {len(company_specialty):,} rows")
    print(f"company_physician: {len(company_physician):,} rows")
    print(f"specialty_year: {len(specialty_year):,} rows")
    print(f"Main dataset: {len(df):,} rows. Teaching hospital dataset: {len(hospitals):,} rows, "
          f"{hospitals['Teaching_Hospital_ID'].nunique():,} hospitals, {hospitals[COMPANY].nunique():,} companies")

# Use parquet for cleaned data because it's faster for large files, keeps dtypes
df.to_parquet(DATA_DIR / "general_payments_2024_clean.parquet", index=False)
hospitals.to_parquet(DATA_DIR / "teaching_hospitals_2024.parquet", index=False)  # NEW: separate tiny dataset
company_specialty.to_csv(AGG_DIR / "company_specialty.csv", index=False)
company_physician.to_csv(AGG_DIR / "company_physician.csv", index=False)
specialty_year.to_csv(AGG_DIR / "specialty_year.csv", index=False)