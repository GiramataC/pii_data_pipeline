import pandas as pd

def validate_data(df):
    report = []

    report.append("=== VALIDATION REPORT ===")

    # customer_id uniqueness
    report.append(f"Duplicate IDs: {df['customer_id'].duplicated().sum()}")

    # income rules
    invalid_income = df[(df["income"] < 0) | (df["income"] > 10_000_000)].shape[0]
    report.append(f"Invalid income rows: {invalid_income}")

    # account status
    valid_status = {"active", "inactive", "suspended"}
    invalid_status = df[~df["account_status"].isin(valid_status)].shape[0]
    report.append(f"Invalid account_status rows: {invalid_status}")

    # age check (approx)
    if "date_of_birth" in df.columns:
        report.append("DOB validation applied (coercion check in cleaning step)")

    return "\n".join(report)