# import pandas as pd
# import numpy as np

# def clean_data(df):
#     log = []

#     df = df.copy()

#     # Names
#     df["first_name"] = df["first_name"].astype(str).str.title().str.strip()
#     df["last_name"] = df["last_name"].astype(str).str.title().str.strip()

#     # Email normalization
#     df["email"] = df["email"].str.lower().str.strip()

#     # Phone normalization (basic)
#     df["phone"] = df["phone"].astype(str).str.replace(r"\D", "", regex=True)
#     df["phone"] = df["phone"].apply(format_phone)

#     # Dates
#     df["date_of_birth"] = pd.to_datetime(df["date_of_birth"], errors="coerce")
#     df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")

#     # Income
#     df["income"] = pd.to_numeric(df["income"], errors="coerce")
#     df.loc[df["income"] < 0, "income"] = np.nan

#     # Fill missing
#     df = df.fillna("UNKNOWN")

#     log.append("Cleaning completed successfully.")
#     log.append("Applied: name formatting, email normalization, phone cleanup, date parsing, income validation")

#     return df, "\n".join(log)


# def format_phone(num):
#     if len(str(num)) == 10:
#         return f"{num[:3]}-{num[3:6]}-{num[6:]}"
#     return "INVALID"

"""
cleaner.py
----------
Cleans and normalises the raw customer dataset.

- Names: convert NaN → np.nan BEFORE fillna so "Nan" artefact cannot appear
- Dates: format back to YYYY-MM-DD strings after coercion (removes 00:00:00 noise)
- Income: use np.nan for missing numerics, not the string "UNKNOWN"
- Address: strip leading/trailing whitespace
- fillna: column-aware strategy (numeric → np.nan kept as NaN, string → "UNKNOWN")
- Cleaning log: per-transformation row counts for production traceability
"""

import re
import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Phone helpers
# ---------------------------------------------------------------------------

def _strip_digits(value: str) -> str:
    """Remove every non-digit character."""
    return re.sub(r"\D", "", str(value))


def _format_phone(digits: str) -> str:
    """
    Format a 10-digit string as XXX-XXX-XXXX.
    Returns 'INVALID' for anything that isn't exactly 10 digits.
    """
    if len(digits) == 10:
        return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    return "INVALID"


# ---------------------------------------------------------------------------
# Main cleaning function
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """
    Apply all cleaning transformations to *df* and return the cleaned
    DataFrame plus a human-readable log string.

    Parameters
    ----------
    df : pd.DataFrame
        Raw customer data (column names already lower-cased and stripped).

    Returns
    -------
    df_clean : pd.DataFrame
    cleaning_log : str
    """
    log_lines: list[str] = ["=== CLEANING LOG ===\n"]
    df = df.copy()
    original_shape = df.shape

    # ------------------------------------------------------------------ Names
    # astype(str) converts NaN → literal "nan"; title-case gives "Nan".
    # Solution: replace "nan" / "Nan" back to np.nan BEFORE fillna.
    for col in ("first_name", "last_name"):
        before_missing = df[col].isna().sum()
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.title()
            .replace({"Nan": np.nan, "nan": np.nan, "None": np.nan})
        )
        filled = df[col].isna().sum()
        df[col] = df[col].fillna("UNKNOWN")
        log_lines.append(
            f"[{col}] Title-cased. "
            f"Missing before: {before_missing} → filled with 'UNKNOWN': {filled}."
        )

    # ----------------------------------------------------------------- Email
    before_missing = df["email"].isna().sum()
    df["email"] = df["email"].str.lower().str.strip()
    log_lines.append(
        f"[email] Lowercased and stripped. Missing: {before_missing}."
    )

    # ----------------------------------------------------------------- Phone
    raw_phones = df["phone"].astype(str).tolist()
    df["phone"] = (
        df["phone"]
        .astype(str)
        .apply(_strip_digits)
        .apply(_format_phone)
    )
    invalid_phones = (df["phone"] == "INVALID").sum()
    log_lines.append(
        f"[phone] Normalised to XXX-XXX-XXXX. "
        f"Invalid/unfixable: {invalid_phones}."
    )

    # ----------------------------------------------------------------- Dates
    for col in ("date_of_birth", "created_date"):
        before_invalid = df[col].apply(
            lambda v: pd.isna(pd.to_datetime(v, errors="coerce"))
        ).sum()
        df[col] = pd.to_datetime(df[col], errors="coerce")
        # FIX: format back to YYYY-MM-DD string — removes the 00:00:00 noise
        df[col] = df[col].dt.strftime("%Y-%m-%d")   # NaT → 'NaN' (str), caught below
        df[col] = df[col].replace("NaT", np.nan).replace("nan", np.nan)
        filled = df[col].isna().sum()
        df[col] = df[col].fillna("UNKNOWN")
        log_lines.append(
            f"[{col}] Parsed to YYYY-MM-DD. "
            f"Unparseable/missing before: {before_invalid} → filled 'UNKNOWN': {filled}."
        )

    # --------------------------------------------------------------- Income
    # coerce to numeric first, then replace negatives with NaN.
    # Do NOT use fillna("UNKNOWN") on a numeric column.
    before_missing = df["income"].isna().sum()
    df["income"] = pd.to_numeric(df["income"], errors="coerce")
    negative_count = (df["income"] < 0).sum()
    df.loc[df["income"] < 0, "income"] = np.nan
    over_limit = (df["income"] > 10_000_000).sum()
    df.loc[df["income"] > 10_000_000, "income"] = np.nan
    final_missing = df["income"].isna().sum()
    # Leave as NaN (not "UNKNOWN") so numeric operations downstream still work.
    log_lines.append(
        f"[income] Coerced to numeric. "
        f"Negative values nulled: {negative_count}. "
        f"Over $10M nulled: {over_limit}. "
        f"Missing before: {before_missing} → after: {final_missing}."
    )

    # --------------------------------------------------------------- Address
    # strip leading/trailing whitespace
    before_missing = df["address"].isna().sum()
    df["address"] = df["address"].astype(str).str.strip()
    df["address"] = df["address"].replace({"nan": np.nan, "": np.nan})
    filled = df["address"].isna().sum()
    df["address"] = df["address"].fillna("UNKNOWN")
    log_lines.append(
        f"[address] Stripped whitespace. "
        f"Missing before: {before_missing} → filled 'UNKNOWN': {filled}."
    )

    # -------------------------------------------------------- account_status
    before_missing = df["account_status"].isna().sum()
    df["account_status"] = df["account_status"].astype(str).str.strip().str.lower()
    valid_statuses = {"active", "inactive", "suspended"}
    invalid_mask = ~df["account_status"].isin(valid_statuses)
    invalid_count = invalid_mask.sum()
    df.loc[invalid_mask, "account_status"] = "UNKNOWN"
    log_lines.append(
        f"[account_status] Stripped whitespace + lowercased. "
        f"Missing before: {before_missing}. "
        f"Invalid values replaced with 'UNKNOWN': {invalid_count}."
    )

    # ---------------------------------------------------------------- Summary
    log_lines.append(
        f"\nShape unchanged: {original_shape} → {df.shape}."
    )
    log_lines.append("All transformations complete.\n")

    cleaning_log = "\n".join(log_lines)
    logger.info("Cleaning complete. %d rows processed.", len(df))
    return df, cleaning_log