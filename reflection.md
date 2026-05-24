# Reflection

## Top Data Quality Issues
1. Missing values in email and address
2. Invalid date formats
3. Negative income values
4. Duplicate customer IDs
5. Inconsistent phone formats

## Risk Assessment
Dataset contains high-risk PII including emails, phone numbers, and DOB.

## Masking Trade-offs
Masking improves privacy but reduces analytical utility.

## Validation Strategy
Rule-based validation ensured structural correctness but not semantic accuracy.

## Production Considerations
Pipeline should be scheduled (Airflow/cron) with monitoring and alerting.

## Lessons Learned
Data cleaning is the most time-consuming yet critical part of data engineering.