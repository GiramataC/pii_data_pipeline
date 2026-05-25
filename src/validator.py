# import pandas as pd

# def validate_data(df):
#     report = []

#     report.append("=== VALIDATION REPORT ===")

#     # customer_id uniqueness
#     report.append(f"Duplicate IDs: {df['customer_id'].duplicated().sum()}")

#     # income rules
#     invalid_income = df[(df["income"] < 0) | (df["income"] > 10_000_000)].shape[0]
#     report.append(f"Invalid income rows: {invalid_income}")

#     # account status
#     valid_status = {"active", "inactive", "suspended"}
#     invalid_status = df[~df["account_status"].isin(valid_status)].shape[0]
#     report.append(f"Invalid account_status rows: {invalid_status}")

#     # age check (approx)
#     if "date_of_birth" in df.columns:
#         report.append("DOB validation applied (coercion check in cleaning step)")

#     return "\n".join(report)

"""
validator.py
------------
Applies all schema-level and semantic validation rules to the CLEANED
customer dataset and produces a row-level failure report.

Rules validated (per project brief):
  customer_id   – unique, positive integer
  first_name    – non-empty, 2-50 chars, alphabetic (ignores "UNKNOWN" fill)
  last_name     – non-empty, 2-50 chars, alphabetic
  email         – valid RFC-5321-style pattern
  phone         – normalised XXX-XXX-XXXX format
  date_of_birth – valid YYYY-MM-DD (not future, age ≤ 150)
  address       – non-empty, 10-200 chars
  income        – non-negative, ≤ $10 M (NaN allowed post-clean)
  account_status– one of: active, inactive, suspended
  created_date  – valid YYYY-MM-DD

NOTE: Run validate_data() on the CLEANED dataframe, not the raw one.
      Leading/trailing whitespace in the raw data causes false positives
      against the account_status allowlist (was the critical bug in v1).
"""

import re
import logging
from datetime import date

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------
EMAIL_RE    = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
PHONE_RE    = re.compile(r"^\d{3}-\d{3}-\d{4}$")
DATE_RE     = re.compile(r"^\d{4}-\d{2}-\d{2}$")
ALPHA_RE    = re.compile(r"^[A-Za-z\s\-']+$")

VALID_STATUSES = {"active", "inactive", "suspended"}

TODAY = date.today()


# ---------------------------------------------------------------------------
# Per-rule checks  (each returns True = PASS, False = FAIL)
# ---------------------------------------------------------------------------

def _check_customer_id(val) -> bool:
    try:
        return int(val) > 0
    except (ValueError, TypeError):
        return False


def _check_name(val) -> bool:
    """2-50 chars, alphabetic. Skips the UNKNOWN sentinel."""
    if str(val).strip().upper() == "UNKNOWN":
        return True          # filled placeholder — not a schema violation
    s = str(val).strip()
    return 2 <= len(s) <= 50 and bool(ALPHA_RE.match(s))


def _check_email(val) -> bool:
    if str(val).strip().upper() == "UNKNOWN":
        return True
    return bool(EMAIL_RE.match(str(val).strip()))


def _check_phone(val) -> bool:
    if str(val).strip().upper() in ("UNKNOWN", "INVALID"):
        return False         # INVALID phones are a genuine failure
    return bool(PHONE_RE.match(str(val).strip()))


def _check_date(val) -> bool:
    """Must be a parseable YYYY-MM-DD and not in the future."""
    if str(val).strip().upper() == "UNKNOWN":
        return True          # filled placeholder
    if not DATE_RE.match(str(val).strip()):
        return False
    try:
        parsed = date.fromisoformat(str(val).strip())
        return parsed <= TODAY
    except ValueError:
        return False


def _check_dob(val) -> bool:
    """Valid date AND age ≤ 150 years."""
    if str(val).strip().upper() == "UNKNOWN":
        return True
    if not _check_date(val):
        return False
    try:
        parsed = date.fromisoformat(str(val).strip())
        age_years = (TODAY - parsed).days / 365.25
        return 0 <= age_years <= 150
    except ValueError:
        return False


def _check_address(val) -> bool:
    if str(val).strip().upper() == "UNKNOWN":
        return True
    s = str(val).strip()
    return 10 <= len(s) <= 200


def _check_income(val) -> bool:
    """NaN is allowed (missing, not invalid); must be 0 ≤ x ≤ 10 M otherwise."""
    if pd.isna(val):
        return True
    try:
        f = float(val)
        return 0 <= f <= 10_000_000
    except (ValueError, TypeError):
        return False


def _check_status(val) -> bool:
    return str(val).strip().lower() in VALID_STATUSES


# ---------------------------------------------------------------------------
# Rule registry
# ---------------------------------------------------------------------------

RULES: list[tuple[str, callable, str]] = [
    ("customer_id",   _check_customer_id, "Must be a positive integer"),
    ("first_name",    _check_name,        "2-50 chars, alphabetic"),
    ("last_name",     _check_name,        "2-50 chars, alphabetic"),
    ("email",         _check_email,       "Valid email format"),
    ("phone",         _check_phone,       "Format XXX-XXX-XXXX"),
    ("date_of_birth", _check_dob,         "Valid YYYY-MM-DD, age 0-150"),
    ("address",       _check_address,     "10-200 chars"),
    ("income",        _check_income,      "0 ≤ income ≤ $10 M"),
    ("account_status",_check_status,      "active | inactive | suspended"),
    ("created_date",  _check_date,        "Valid YYYY-MM-DD, not future"),
]


# ---------------------------------------------------------------------------
# Main validation function
# ---------------------------------------------------------------------------

def validate_data(df: pd.DataFrame) -> str:
    """
    Validate every rule against every row and return a formatted report.

    Parameters
    ----------
    df : pd.DataFrame
        The CLEANED dataframe (post clean_data()).

    Returns
    -------
    str
        Human-readable validation report with per-rule summary and
        a full row-level failure table.
    """
    report_lines: list[str] = ["=== VALIDATION REPORT ===\n"]

    # ---- Uniqueness check (cross-row, can't be done per-cell) --------------
    dup_ids = df["customer_id"].duplicated().sum()
    report_lines.append(f"customer_id uniqueness: "
                        f"{'PASS' if dup_ids == 0 else 'FAIL'} "
                        f"({dup_ids} duplicate(s))")

    # ---- Per-rule per-row checks -------------------------------------------
    failures: list[dict] = []

    for col, check_fn, rule_desc in RULES:
        if col not in df.columns:
            report_lines.append(f"[{col}] SKIP – column not found")
            continue

        fail_mask = ~df[col].apply(check_fn)
        fail_count = fail_mask.sum()
        status = "PASS" if fail_count == 0 else "FAIL"
        report_lines.append(
            f"[{col}] {status} – rule: '{rule_desc}' – "
            f"{fail_count}/{len(df)} row(s) failed"
        )

        for idx in df.index[fail_mask]:
            failures.append({
                "customer_id": df.at[idx, "customer_id"],
                "row_index":   idx,
                "column":      col,
                "rule":        rule_desc,
                "value":       repr(df.at[idx, col]),
            })

    # ---- Row-level failure table -------------------------------------------
    report_lines.append("\n--- Row-level failures ---")
    if not failures:
        report_lines.append("No failures detected.")
    else:
        header = f"{'customer_id':<14} {'row':<5} {'column':<16} {'rule':<35} {'value'}"
        report_lines.append(header)
        report_lines.append("-" * len(header))
        for f in failures:
            report_lines.append(
                f"{str(f['customer_id']):<14} "
                f"{str(f['row_index']):<5} "
                f"{f['column']:<16} "
                f"{f['rule']:<35} "
                f"{f['value']}"
            )

    # ---- Summary -----------------------------------------------------------
    total_checks = len(RULES) * len(df)
    total_failures = len(failures)
    report_lines.append(
        f"\nSummary: {total_failures} failure(s) across "
        f"{total_checks} checks ({len(df)} rows × {len(RULES)} rules)."
    )

    result = "\n".join(report_lines)
    logger.info("Validation complete. %d failure(s) found.", total_failures)
    return result