import pandas as pd
from src.cleaner import clean_data
from src.validator import validate_data
from src.pii_detector import detect_pii
from src.utils import save_report

INPUT_PATH = "data/customers_raw.csv"



def run_pipeline():
    log = []

    # Load data
    df = pd.read_csv(INPUT_PATH)
    log.append(f"Loaded dataset with shape: {df.shape}")

    df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
      )

    # Part 1: Data Quality Report
    dq_report = generate_data_quality_report(df)
    save_report("outputs/data_quality_report.txt", dq_report)

    # Part 2: PII Detection
    pii_report = detect_pii(df)
    save_report("outputs/pii_detection_report.txt", pii_report)

    # Part 3: Validation
    validation_report = validate_data(df)
    save_report("outputs/validation_results.txt", validation_report)

    # Part 4: Cleaning
    df_clean, cleaning_log = clean_data(df)
    df_clean.to_csv("outputs/customers_cleaned.csv", index=False)
    save_report("outputs/cleaning_log.txt", cleaning_log)

    # Part 5: Masking
    df_masked, sample = mask_pii(df_clean)
    df_masked.to_csv("outputs/customers_masked.csv", index=False)
    save_report("outputs/masked_sample.txt", sample)

    # Final report
    save_report("outputs/pipeline_execution_report.txt", "\n".join(log))

    print("Pipeline executed successfully!")


def generate_data_quality_report(df):
    report = []

    report.append("=== DATA QUALITY REPORT ===")

    # Missing values
    report.append("\nMissing Values (%):")
    report.append(str((df.isnull().sum() / len(df)) * 100))

    # Duplicates
    report.append(f"\nDuplicate customer_id: {df['customer_id'].duplicated().sum()}")

    # Data types
    report.append("\nData Types:")
    report.append(str(df.dtypes))

    return "\n".join(report)

def mask_pii(df):
    df = df.copy()
    sample = []

    # Name masking
    df["first_name"] = df["first_name"].astype(str).apply(lambda x: x[0] + "***")
    df["last_name"] = df["last_name"].astype(str).apply(lambda x: x[0] + "***")

    # Email masking
    def mask_email(email):
        try:
            name, domain = email.split("@")
            return name[0] + "***@" + domain
        except:
            return "masked"

    df["email"] = df["email"].astype(str).apply(mask_email)

    # Phone masking
    df["phone"] = df["phone"].astype(str).apply(lambda x: "***-***-" + x[-4:] if len(x) >= 4 else "masked")

    # Address masking
    df["address"] = "[MASKED ADDRESS]"

    # DOB masking
    df["date_of_birth"] = df["date_of_birth"].astype(str).str.replace(r"-\d{2}-\d{2}", "-**-**", regex=True)

    sample.append("BEFORE/AFTER SAMPLE GENERATED")

    return df, "\n".join(sample)


if __name__ == "__main__":
    run_pipeline()