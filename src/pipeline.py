# import pandas as pd
# from src.cleaner import clean_data
# from src.validator import validate_data
# from src.pii_detector import detect_pii
# from src.utils import save_report

# INPUT_PATH = "data/customers_raw.csv"



# def run_pipeline():
#     log = []

#     # Load data
#     df = pd.read_csv(INPUT_PATH)
#     log.append(f"Loaded dataset with shape: {df.shape}")

#     df.columns = (
#     df.columns
#     .str.strip()
#     .str.lower()
#     .str.replace(" ", "_")
#       )

#     # Part 1: Data Quality Report
#     dq_report = generate_data_quality_report(df)
#     save_report("outputs/data_quality_report.txt", dq_report)

#     # Part 2: PII Detection
#     pii_report = detect_pii(df)
#     save_report("outputs/pii_detection_report.txt", pii_report)

#     # Part 3: Validation
#     validation_report = validate_data(df)
#     save_report("outputs/validation_results.txt", validation_report)

#     # Part 4: Cleaning
#     df_clean, cleaning_log = clean_data(df)
#     df_clean.to_csv("outputs/customers_cleaned.csv", index=False)
#     save_report("outputs/cleaning_log.txt", cleaning_log)

#     # Part 5: Masking
#     df_masked, sample = mask_pii(df_clean)
#     df_masked.to_csv("outputs/customers_masked.csv", index=False)
#     save_report("outputs/masked_sample.txt", sample)

#     # Final report
#     save_report("outputs/pipeline_execution_report.txt", "\n".join(log))

#     print("Pipeline executed successfully!")


# def generate_data_quality_report(df):
#     report = []

#     report.append("=== DATA QUALITY REPORT ===")

#     # Missing values
#     report.append("\nMissing Values (%):")
#     report.append(str((df.isnull().sum() / len(df)) * 100))

#     # Duplicates
#     report.append(f"\nDuplicate customer_id: {df['customer_id'].duplicated().sum()}")

#     # Data types
#     report.append("\nData Types:")
#     report.append(str(df.dtypes))

#     return "\n".join(report)

# def mask_pii(df):
#     df = df.copy()
#     sample = []

#     # Name masking
#     df["first_name"] = df["first_name"].astype(str).apply(lambda x: x[0] + "***")
#     df["last_name"] = df["last_name"].astype(str).apply(lambda x: x[0] + "***")

#     # Email masking
#     def mask_email(email):
#         try:
#             name, domain = email.split("@")
#             return name[0] + "***@" + domain
#         except:
#             return "masked"

#     df["email"] = df["email"].astype(str).apply(mask_email)

#     # Phone masking
#     df["phone"] = df["phone"].astype(str).apply(lambda x: "***-***-" + x[-4:] if len(x) >= 4 else "masked")

#     # Address masking
#     df["address"] = "[MASKED ADDRESS]"

#     # DOB masking
#     df["date_of_birth"] = df["date_of_birth"].astype(str).str.replace(r"-\d{2}-\d{2}", "-**-**", regex=True)

#     sample.append("BEFORE/AFTER SAMPLE GENERATED")

#     return df, "\n".join(sample)


# if __name__ == "__main__":
#     run_pipeline()

"""
pipeline.py
-----------
End-to-end PII data quality pipeline.

Execution order:
  1. Load raw CSV
  2. Data quality profiling  → data_quality_report.txt
  3. PII detection (raw)     → pii_detection_report.txt
  4. Data cleaning           → customers_cleaned.csv + cleaning_log.txt
  5. Post-clean validation   → validation_results.txt
  6. PII masking             → customers_masked.csv + masked_sample.txt
  7. Execution summary       → pipeline_execution_report.txt

Production standards applied:
- Python logging module (timestamped, levelled, stdout + file)
- try/except around every step; pipeline logs failures and continues
- All paths configurable via constants
- Execution report records per-step status, row counts, and timing
"""

import logging
import time
import traceback
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.cleaner      import clean_data
from src.validator    import validate_data
from src.pii_detector import detect_pii
from src.utils        import save_report, setup_logging

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_PATH   = "data/customers_raw.csv"
OUTPUT_DIR   = Path("outputs")

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

setup_logging()
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step helpers
# ---------------------------------------------------------------------------

def _step(name: str, fn, *args, exec_log: list, **kwargs):
    """
    Run *fn(*args, **kwargs)* as a named pipeline step.

    Appends a status line to *exec_log* and returns the result, or None
    on failure (so subsequent steps can guard against it).
    """
    logger.info("Starting step: %s", name)
    t0 = time.perf_counter()
    try:
        result = fn(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        exec_log.append(f"  [PASS] {name:<45} {elapsed:.2f}s")
        logger.info("Completed step: %s (%.2fs)", name, elapsed)
        return result
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        exec_log.append(f"  [FAIL] {name:<45} {elapsed:.2f}s  ERROR: {exc}")
        logger.error("Step '%s' failed: %s", name, exc)
        logger.debug(traceback.format_exc())
        return None


# ---------------------------------------------------------------------------
# Individual pipeline stages
# ---------------------------------------------------------------------------

def _load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
    )
    logger.info("Loaded %d rows × %d columns from '%s'.", *df.shape, path)
    return df


def _generate_dq_report(df: pd.DataFrame) -> str:
    lines = ["=== DATA QUALITY REPORT ===\n"]
    n = len(df)

    # Missing values
    lines.append("--- Missing values ---")
    missing = df.isnull().sum()
    for col, cnt in missing.items():
        pct = cnt / n * 100
        flag = "  ← ACTION REQUIRED" if cnt > 0 else ""
        lines.append(f"  {col:<20} {cnt:>3} / {n}  ({pct:5.1f}%){flag}")

    # Duplicates
    dup_ids = df["customer_id"].duplicated().sum()
    lines.append(f"\n--- Uniqueness ---")
    lines.append(f"  customer_id duplicates: {dup_ids}")

    # Data types
    lines.append("\n--- Data types (raw) ---")
    for col, dtype in df.dtypes.items():
        lines.append(f"  {col:<20} {dtype}")

    # Format issues
    lines.append("\n--- Format issues ---")

    import re, pandas as pd
    phone_nonstandard = df["phone"].astype(str).apply(
        lambda v: not bool(re.match(r"^\d{3}-\d{3}-\d{4}$", v.strip()))
    ).sum()
    lines.append(f"  phone: {phone_nonstandard} row(s) with non-standard format")

    invalid_dob = df["date_of_birth"].apply(
        lambda v: pd.isna(pd.to_datetime(v, errors="coerce"))
    ).sum()
    lines.append(f"  date_of_birth: {invalid_dob} row(s) with unparseable date")

    invalid_created = df["created_date"].apply(
        lambda v: pd.isna(pd.to_datetime(v, errors="coerce"))
    ).sum()
    lines.append(f"  created_date: {invalid_created} row(s) with unparseable date")

    # account_status values
    lines.append("\n--- Categorical values (account_status) ---")
    counts = df["account_status"].astype(str).str.strip().value_counts(dropna=False)
    valid_set = {"active", "inactive", "suspended"}
    for val, cnt in counts.items():
        flag = "" if str(val).strip().lower() in valid_set else "  ← INVALID"
        lines.append(f"  '{val}': {cnt}{flag}")

    # Income range
    lines.append("\n--- Income range ---")
    income_num = pd.to_numeric(df["income"], errors="coerce")
    lines.append(f"  min:     {income_num.min()}")
    lines.append(f"  max:     {income_num.max()}")
    lines.append(f"  missing: {income_num.isna().sum()}")
    neg_income = (income_num < 0).sum()
    lines.append(f"  negative values: {neg_income}")

    return "\n".join(lines)


def _mask_pii(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df = df.copy()

    # ---- Capture before-rows for the sample report ----------------------
    sample_indices = df.index[:3].tolist()
    before_rows = df.loc[sample_indices, [
        "customer_id", "first_name", "last_name",
        "email", "phone", "date_of_birth", "address"
    ]].copy()

    # ---- Name masking: first initial + *** ------------------------------
    def _mask_name(val: str) -> str:
        s = str(val).strip()
        if s.upper() == "UNKNOWN" or not s:
            return s
        return s[0] + "***"

    df["first_name"] = df["first_name"].apply(_mask_name)
    df["last_name"]  = df["last_name"].apply(_mask_name)

    # ---- Email masking: j***@domain.com ---------------------------------
    def _mask_email(val: str) -> str:
        s = str(val).strip()
        if s.upper() == "UNKNOWN" or "@" not in s:
            return s
        local, domain = s.split("@", 1)
        return (local[0] if local else "") + "***@" + domain

    df["email"] = df["email"].apply(_mask_email)

    # ---- Phone masking: ***-***-XXXX (last 4 preserved) ----------------
    def _mask_phone(val: str) -> str:
        s = str(val).strip()
        if s.upper() in ("UNKNOWN", "INVALID"):
            return s
        return "***-***-" + s[-4:] if len(s) >= 4 else "***-***-****"

    df["phone"] = df["phone"].apply(_mask_phone)

    # ---- Address: full replacement --------------------------------------
    df["address"] = df["address"].apply(
        lambda v: v if str(v).upper() == "UNKNOWN" else "[MASKED ADDRESS]"
    )

    # ---- DOB: preserve year only  (1985-03-15 → 1985-**-**) ------------
    def _mask_dob(val: str) -> str:
        s = str(val).strip()
        if s.upper() == "UNKNOWN":
            return s
        import re
        return re.sub(r"-\d{2}-\d{2}$", "-**-**", s)

    df["date_of_birth"] = df["date_of_birth"].apply(_mask_dob)

    # ---- Build before/after sample report -------------------------------
    after_rows = df.loc[sample_indices, [
        "customer_id", "first_name", "last_name",
        "email", "phone", "date_of_birth", "address"
    ]]

    sample_lines = ["=== PII MASKING — BEFORE / AFTER SAMPLE ===\n"]
    sample_lines.append("Showing first 3 rows. All 5 masking strategies applied.\n")
    cols = ["first_name", "last_name", "email", "phone", "date_of_birth", "address"]

    for idx in sample_indices:
        cid = df.at[idx, "customer_id"]
        sample_lines.append(f"--- customer_id {cid} ---")
        for col in cols:
            b = before_rows.at[idx, col]
            a = after_rows.at[idx, col]
            sample_lines.append(f"  {col:<18}  BEFORE: {b}")
            sample_lines.append(f"  {col:<18}  AFTER:  {a}")
        sample_lines.append("")

    sample_lines.append("Masking strategies applied:")
    sample_lines.append("  first_name / last_name : first initial + *** (e.g. John → J***)")
    sample_lines.append("  email                  : first char + ***@domain (e.g. john@g.com → j***@g.com)")
    sample_lines.append("  phone                  : ***-***-XXXX (last 4 digits retained)")
    sample_lines.append("  address                : [MASKED ADDRESS]")
    sample_lines.append("  date_of_birth          : YYYY-**-** (year retained, month+day masked)")

    return df, "\n".join(sample_lines)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def run_pipeline() -> None:
    pipeline_start = time.perf_counter()
    run_ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    exec_log: list[str] = [
        "=== PIPELINE EXECUTION REPORT ===",
        f"Run started: {run_ts}\n",
        "Steps:",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: Load ------------------------------------------------------
    df_raw = _step("1. Load raw CSV", _load, INPUT_PATH, exec_log=exec_log)
    if df_raw is None:
        exec_log.append("\nPipeline aborted: cannot load input data.")
        save_report(str(OUTPUT_DIR / "pipeline_execution_report.txt"), "\n".join(exec_log))
        return

    exec_log.append(f"       Input shape: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

    # ---- Step 2: DQ Report -------------------------------------------------
    dq_report = _step("2. Data quality profiling", _generate_dq_report, df_raw, exec_log=exec_log)
    if dq_report:
        save_report(str(OUTPUT_DIR / "data_quality_report.txt"), dq_report)

    # ---- Step 3: PII Detection (on raw data) -------------------------------
    pii_report = _step("3. PII detection (raw data)", detect_pii, df_raw, exec_log=exec_log)
    if pii_report:
        save_report(str(OUTPUT_DIR / "pii_detection_report.txt"), pii_report)

    # ---- Step 4: Clean -----------------------------------------------------
    clean_result = _step("4. Data cleaning", clean_data, df_raw, exec_log=exec_log)
    if clean_result is None:
        exec_log.append("\nPipeline aborted: cleaning failed.")
        save_report(str(OUTPUT_DIR / "pipeline_execution_report.txt"), "\n".join(exec_log))
        return

    df_clean, cleaning_log = clean_result
    df_clean.to_csv(OUTPUT_DIR / "customers_cleaned.csv", index=False)
    save_report(str(OUTPUT_DIR / "cleaning_log.txt"), cleaning_log)
    exec_log.append(f"       Cleaned shape: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")

    # ---- Step 5: Validate (post-clean) ------------------------------------
    # IMPORTANT: validation MUST run on cleaned data to avoid false positives
    # from leading/trailing whitespace in account_status and other raw quirks.
    validation_report = _step(
        "5. Validation (post-clean)", validate_data, df_clean, exec_log=exec_log
    )
    if validation_report:
        save_report(str(OUTPUT_DIR / "validation_results.txt"), validation_report)

    # ---- Step 6: Mask PII --------------------------------------------------
    mask_result = _step("6. PII masking", _mask_pii, df_clean, exec_log=exec_log)
    if mask_result:
        df_masked, sample = mask_result
        df_masked.to_csv(OUTPUT_DIR / "customers_masked.csv", index=False)
        save_report(str(OUTPUT_DIR / "masked_sample.txt"), sample)
        exec_log.append(f"       Masked shape:  {df_masked.shape[0]} rows × {df_masked.shape[1]} columns")

    # ---- Final execution report -------------------------------------------
    elapsed_total = time.perf_counter() - pipeline_start
    exec_log.append(f"\nTotal runtime: {elapsed_total:.2f}s")
    exec_log.append(f"Run completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    exec_log.append(
        "\nOutput files:\n"
        "  outputs/data_quality_report.txt\n"
        "  outputs/pii_detection_report.txt\n"
        "  outputs/cleaning_log.txt\n"
        "  outputs/customers_cleaned.csv\n"
        "  outputs/validation_results.txt\n"
        "  outputs/customers_masked.csv\n"
        "  outputs/masked_sample.txt\n"
        "  outputs/pipeline_execution_report.txt"
    )

    save_report(str(OUTPUT_DIR / "pipeline_execution_report.txt"), "\n".join(exec_log))
    logger.info("Pipeline finished in %.2fs.", elapsed_total)
    print(f"\nPipeline complete. All outputs written to '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    run_pipeline()