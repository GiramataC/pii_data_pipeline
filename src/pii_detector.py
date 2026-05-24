import re

EMAIL_REGEX = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"
PHONE_REGEX = r"\d{3}-\d{3}-\d{4}"

def detect_pii(df):
    report = []

    report.append("=== PII DETECTION REPORT ===")

    # Emails
    email_count = df["email"].astype(str).str.contains(EMAIL_REGEX, na=False).sum()
    report.append(f"Valid email patterns found: {email_count}")

    # Phones
    phone_count = df["phone"].astype(str).str.contains(PHONE_REGEX, na=False).sum()
    report.append(f"Valid phone patterns found: {phone_count}")

    # Sensitive columns
    pii_columns = ["first_name", "last_name", "email", "phone", "date_of_birth", "address"]
    report.append("\nPII Columns Detected:")
    report.append(", ".join(pii_columns))

    return "\n".join(report)