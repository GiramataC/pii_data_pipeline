# import re

# EMAIL_REGEX = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
# PHONE_REGEX = r"\d{3}-\d{3}-\d{4}"

# def detect_pii(df):
#     report = []

#     report.append("=== PII DETECTION REPORT ===")

#     # Emails
#     email_count = df["email"].astype(str).str.contains(EMAIL_REGEX, na=False).sum()
#     report.append(f"Valid email patterns found: {email_count}")

#     # Phones
#     phone_count = df["phone"].astype(str).str.contains(PHONE_REGEX, na=False).sum()
#     report.append(f"Valid phone patterns found: {phone_count}")

#     # Sensitive columns
#     pii_columns = ["first_name", "last_name", "email", "phone", "date_of_birth", "address"]
#     report.append("\nPII Columns Detected:")
#     report.append(", ".join(pii_columns))

#     return "\n".join(report)

"""
pii_detector.py
---------------
Detects and quantifies Personally Identifiable Information (PII) in the
customer dataset.

- Phone detection uses a multi-format regex so raw data variants
  (dotted, parenthesised, unformatted) are all counted correctly.
- Per-column severity ratings added (Low / Medium / High / Critical).
- Breach impact assessment: identity-theft risk scoring per row.
- customer_id flagged as a quasi-identifier (re-identification risk).
- Runs correctly on EITHER raw OR cleaned data (documented below).
"""

import re
import logging

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

EMAIL_RE = re.compile(
    r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
)

# Matches all common phone formats present in the raw dataset:
#   555-123-4567  |  (555) 234-5678  |  555.789.0123  |  5557890123
PHONE_RE = re.compile(
    r"""
    (?:
        \(?\d{3}\)?          # area code, optionally in parentheses
        [\s\-\.]?            # optional separator
        \d{3}                # exchange
        [\s\-\.]?            # optional separator
        \d{4}                # subscriber
    )
    """,
    re.VERBOSE,
)

# ---------------------------------------------------------------------------
# PII column metadata
# ---------------------------------------------------------------------------

PII_COLUMNS = [
    {
        "column":      "first_name",
        "category":    "Direct identifier – name",
        "severity":    "High",
        "notes":       "Combined with last_name creates full identity.",
    },
    {
        "column":      "last_name",
        "category":    "Direct identifier – name",
        "severity":    "High",
        "notes":       "Combined with first_name creates full identity.",
    },
    {
        "column":      "email",
        "category":    "Contact information",
        "severity":    "High",
        "notes":       "Enables direct contact, account takeover, and phishing.",
    },
    {
        "column":      "phone",
        "category":    "Contact information",
        "severity":    "High",
        "notes":       "Enables direct contact and SIM-swap attacks.",
    },
    {
        "column":      "date_of_birth",
        "category":    "Sensitive personal data",
        "severity":    "Critical",
        "notes":       "Used for identity verification; combined with name/address = identity theft.",
    },
    {
        "column":      "address",
        "category":    "Location data",
        "severity":    "Critical",
        "notes":       "Physical location; enables stalking, credit fraud.",
    },
    {
        "column":      "income",
        "category":    "Financial data",
        "severity":    "Medium",
        "notes":       "Reveals financial status; useful in fraud and social engineering.",
    },
    {
        "column":      "customer_id",
        "category":    "Quasi-identifier",
        "severity":    "Medium",
        "notes":       (
            "Not PII alone, but acts as a key that links all other fields. "
            "Enables re-identification if cross-referenced with another dataset."
        ),
    },
]


def _count_regex_matches(series: pd.Series, pattern: re.Pattern) -> int:
    return series.astype(str).str.contains(pattern, regex=True, na=False).sum()


def _identity_theft_risk_score(row: pd.Series) -> int:
    """
    Simple additive risk score for a single row.
    Returns 0-5; ≥4 = high identity-theft risk.
    """
    score = 0
    if pd.notna(row.get("email"))         and str(row["email"]).upper()    != "UNKNOWN": score += 1
    if pd.notna(row.get("phone"))         and str(row["phone"]).upper()    not in ("UNKNOWN", "INVALID"): score += 1
    if pd.notna(row.get("date_of_birth")) and str(row["date_of_birth"]).upper() != "UNKNOWN": score += 1
    if pd.notna(row.get("address"))       and str(row["address"]).upper()  != "UNKNOWN": score += 1
    if pd.notna(row.get("first_name"))    and str(row["first_name"]).upper() != "UNKNOWN": score += 1
    return score


# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------

def detect_pii(df: pd.DataFrame) -> str:
    """
    Analyse *df* for PII and return a formatted report string.

    Can be called on raw OR cleaned data.  Phone detection uses a
    multi-format regex, so it correctly counts all variants in raw data.
    """
    report: list[str] = ["=== PII DETECTION REPORT ===\n"]

    n_rows = len(df)
    report.append(f"Dataset: {n_rows} rows, {len(df.columns)} columns.\n")

    # ---- Regex-based detection -----------------------------------------
    report.append("--- Regex detection ---")

    email_hits = _count_regex_matches(df["email"], EMAIL_RE) if "email" in df.columns else 0
    report.append(
        f"Email patterns detected:  {email_hits}/{n_rows} rows "
        f"({email_hits/n_rows*100:.0f}%)"
    )

    phone_hits = _count_regex_matches(df["phone"], PHONE_RE) if "phone" in df.columns else 0
    report.append(
        f"Phone patterns detected:  {phone_hits}/{n_rows} rows "
        f"({phone_hits/n_rows*100:.0f}%)"
        f"  [multi-format regex: handles dashes, dots, parentheses, unformatted]"
    )

    # ---- Column-level PII inventory ------------------------------------
    report.append("\n--- PII column inventory ---")
    header = f"{'Column':<18} {'Severity':<10} {'Non-null rows':<16} {'Category'}"
    report.append(header)
    report.append("-" * 80)

    for meta in PII_COLUMNS:
        col = meta["column"]
        if col not in df.columns:
            continue
        non_null = df[col].apply(
            lambda v: pd.notna(v) and str(v).upper() not in ("UNKNOWN", "INVALID", "NAN", "")
        ).sum()
        report.append(
            f"{col:<18} {meta['severity']:<10} {non_null:<16} {meta['category']}"
        )
        report.append(f"  → {meta['notes']}")

    # ---- Breach impact assessment --------------------------------------
    report.append("\n--- Breach impact assessment ---")
    risk_scores = df.apply(_identity_theft_risk_score, axis=1)
    high_risk    = (risk_scores >= 4).sum()
    medium_risk  = ((risk_scores >= 2) & (risk_scores < 4)).sum()
    low_risk     = (risk_scores < 2).sum()

    report.append(
        f"If this dataset were exposed, the following individuals would be at risk:"
    )
    report.append(
        f"  Critical / high identity-theft risk (score ≥ 4/5): {high_risk} individual(s)"
    )
    report.append(
        f"  Medium risk (score 2-3/5):                         {medium_risk} individual(s)"
    )
    report.append(
        f"  Low risk   (score < 2/5):                          {low_risk} individual(s)"
    )
    report.append(
        "\nKey risk factors: DOB + full name + address + email together constitute "
        "sufficient information for credit-fraud and identity-theft attacks. "
        "This dataset is classified as HIGH SENSITIVITY under GDPR Article 4(1) "
        "and should not be shared, stored unencrypted, or used in non-production "
        "environments without full masking applied."
    )

    result = "\n".join(report)
    logger.info("PII detection complete.")
    return result