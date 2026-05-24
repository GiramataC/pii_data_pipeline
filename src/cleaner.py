import pandas as pd
import numpy as np

def clean_data(df):
    log = []

    df = df.copy()

    # Names
    df["first_name"] = df["first_name"].astype(str).str.title().str.strip()
    df["last_name"] = df["last_name"].astype(str).str.title().str.strip()

    # Email normalization
    df["email"] = df["email"].str.lower().str.strip()

    # Phone normalization (basic)
    df["phone"] = df["phone"].astype(str).str.replace(r"\D", "", regex=True)
    df["phone"] = df["phone"].apply(format_phone)

    # Dates
    df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
    df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

    # Income
    df["income"] = pd.to_numeric(df["income"], errors="coerce")
    df.loc[df["income"] < 0, "income"] = np.nan

    # Fill missing
    df = df.fillna("UNKNOWN")

    log.append("Cleaning completed successfully.")
    log.append("Applied: name formatting, email normalization, phone cleanup, date parsing, income validation")

    return df, "\n".join(log)


def format_phone(num):
    if len(str(num)) == 10:
        return f"{num[:3]}-{num[3:6]}-{num[6:]}"
    return "INVALID"