# Reflection: PII Detection & Data Quality Validation Pipeline

## 1. Top 5 Data Quality Issues

**Issue 1 — Widespread date parsing failures**
The date columns contained far more parsing failures than the raw data's two
`invalid_date` strings suggested. After cleaning, `date_of_birth` produced 7 `UNKNOWN`
values — only rows 1, 3, and 5 retained parseable dates (`1985-03-15`, `1988-11-08`,
and `2005-12-25` respectively). The confirmed failure causes were: `invalid_date` on
row 6 (Patricia Davis), slash-separated format `1975/05/10` on row 4 (Mary Brown), and
locale-sensitive formats such as `01/15/2024` on row 5's `created_date`. The remaining
failures were valid-looking ISO dates that `pd.to_datetime` coerced to `NaT` under
strict parsing on Windows. `created_date` similarly produced 3 `UNKNOWN` values.
All unparseable values were filled with the sentinel `"UNKNOWN"` via
`pd.to_datetime(..., errors='coerce')`. The business impact is significant: row 6
(Patricia Davis) cannot be age-verified, which in a fintech context may block product
eligibility checks such as under-18 restrictions on certain financial instruments. With
7 of 10 customers missing a usable date of birth, any age-based segmentation or
compliance check on this dataset is unreliable until the upstream data source is fixed.

**Issue 2 — Missing names filled with the string "Nan"**
The original cleaner applied `astype(str)` to name columns before `fillna()`. This
converted pandas `NaN` to the literal string `"nan"`, which then became `"Nan"` after
`.str.title()`. The result was that row 3 (missing first name) and row 5 (missing last
name) were written to the cleaned CSV as `"Nan"` — a value that would pass through
downstream string checks as if it were a real name. Fix: after title-casing, replace
`"Nan"` with `np.nan` before applying `fillna("UNKNOWN")`.

**Issue 3 — Inconsistent phone formats**
The raw dataset contained four distinct phone formats: standard dashes (`555-123-4567`),
parenthesised area code (`(555) 234-5678`), dot-separated (`555.789.0123`), and
unformatted digits (`5557890123`). All were normalised to `XXX-XXX-XXXX` by stripping
non-digit characters and reformatting. Row 9 had a 10-digit unformatted string
(`5557890123`) that evaluated correctly to 10 digits after stripping and was
successfully normalised. Impact: inconsistent formats prevent JOIN operations against
other customer tables and make regex-based PII redaction unreliable.

**Issue 4 — Leading whitespace in account_status causing false validation failures**
The raw CSV stored account_status values with a leading space (e.g. `" active"` rather
than `"active"`). This caused the original validator to report all 10 rows as failing the
status check, even though 8 of them held valid values. Root cause: the validator ran
before cleaning, and the membership test `" active" in {"active","inactive","suspended"}`
correctly returns `False`. The fix was twofold: strip whitespace during cleaning, and run
validation after cleaning. The one genuine failure that remained — row 4 (Mary Brown) —
had a truly missing status, correctly filled with `"UNKNOWN"` and flagged in the
validation report.

**Issue 5 — Income column dtype corruption after fillna**
The original pipeline called `df.fillna("UNKNOWN")` globally after numeric coercion of
the income column. This changed `income` from `float64` to `object` dtype, silently
breaking any downstream aggregation (`df["income"].mean()` would raise `TypeError`).
Fix: leave missing numeric values as `np.nan` — the correct pandas representation — and
apply `"UNKNOWN"` only to string columns. Row 3 (Bob Johnson) had a missing income value
which is now stored as `NaN`, allowing `describe()` and arithmetic to function correctly.

---

## 2. PII Risk Assessment

The dataset contains direct identifiers (name, email, phone), location data (address),
sensitive personal data (date of birth), and financial data (income). Under GDPR Article
4(1) any combination of these fields that allows identification of a living natural person
constitutes personal data; this entire dataset qualifies.

Risk by column:

| Column        | Severity | Rationale                                                    |
|---------------|----------|--------------------------------------------------------------|
| date_of_birth | Critical | Combined with name and address it is sufficient for identity fraud |
| address       | Critical | Physical location; enables stalking, credit applications     |
| email         | High     | Enables phishing, account takeover, credential stuffing      |
| phone         | High     | SIM-swap attacks; combined with DOB can bypass 2FA           |
| first_name    | High     | Part of full-identity composite                              |
| last_name     | High     | Part of full-identity composite                              |
| income        | Medium   | Financial status useful in social engineering                |
| customer_id   | Medium   | Quasi-identifier: links all other fields; enables re-identification |

The breach impact assessment in the PII detection report scored all 10 individuals at
≥ 4/5 on the identity-theft risk scale — the threshold for critical risk. This is
because even customers missing an address still have name + email + phone + date of
birth, which together constitute 4 of the 5 tracked risk factors and are sufficient for
credential fraud and account takeover. No individual in this dataset falls below high
risk. A breach of this dataset in an unmasked state would place all 10 individuals at
immediate, actionable risk.

---

## 3. Masking Trade-offs: Utility vs. Privacy

The five masking strategies applied represent a deliberate trade-off between analytical
utility and privacy protection.

**What is preserved:** The year in date_of_birth (`1985-**-**`) allows cohort analysis
by birth decade. The last 4 digits of phone numbers are consistent with standard display
conventions and allow partial record matching. Email domains are preserved, enabling
analysis by email provider without exposing individual identities.

**What is lost:** After masking, the dataset cannot be used for: (1) email
re-engagement campaigns, (2) age-based eligibility checks (month and day are gone),
(3) address-level geographic analysis (city, state, ZIP are all replaced), (4) duplicate
detection by name matching.

**Alternative approaches worth considering in production:**

- *Tokenisation*: replace identifying values with a consistent pseudonymous token stored
  in a separate key table. Preserves the ability to JOIN and de-duplicate without
  exposing raw PII to analysts.
- *k-anonymity*: generalise quasi-identifiers (e.g. replace full DOB with birth year,
  replace full address with city) until each record is indistinguishable from at least
  k-1 others. Retains more analytical utility than full masking.
- *Differential privacy*: add calibrated statistical noise to aggregate queries,
  allowing aggregate analysis (average income, age distribution) without any individual
  record being exposed.

The current approach (character-level masking) is appropriate for sharing data with
third parties who need no analytical access. For internal BI or ML workloads,
tokenisation would be the better choice.

---

## 4. Validation Strategy

The pipeline uses a custom rule-based validator with 10 explicit rules covering every
column in the schema. The key design decision was to run validation **after** cleaning,
not before. Running it before cleaning (as in the original version) produced a
misleading result: 10/10 rows failing `account_status` when only 1 genuinely had a
missing value. Post-clean validation gives an honest picture of residual data quality
issues that cleaning could not resolve.

**Strengths of the approach:**
- Every rule is explicit and inspectable — no implicit library magic.
- Row-level failure reporting (`customer_id | column | rule | value`) makes it easy to
  triage specific records.
- Sentinel-aware checks (e.g. `"UNKNOWN"` passes name length rules) avoid false
  positives from the deliberate fill strategy.

**Limitations:**
- Semantic validity is not checked. A date of birth of `2025-01-01` in this dataset
  would be flagged as a future date, but a DOB of `1924-01-01` (age 100) passes — it is
  within the 0-150 range rule, but arguably improbable for an active fintech customer.
- The alphabetic name check would incorrectly flag legitimate hyphenated names
  (e.g. `Mary-Jane`) if the regex were stricter. The current regex allows hyphens and
  apostrophes to handle names like `O'Brien`.
- A library like Pandera or Great Expectations would add schema inference, native pandas
  integration, and HTML report generation — worth adopting if the dataset grows beyond
  prototype scale.

---

## 5. Production Operations: Scheduling and Failure Handling

In a production fintech environment this pipeline would be scheduled as a daily batch
job, triggered by the arrival of a new raw customer extract. Apache Airflow is the
natural orchestrator: each pipeline step maps to a task, allowing individual step
retries, dependency enforcement, and SLA alerting.

The pipeline's `_step()` wrapper already logs `[PASS]` / `[FAIL]` per step with elapsed
time. In production this would be extended to: emit a metric to a monitoring system
(e.g. Datadog) on each run, alert on-call engineers if any step fails, and write a
failure record to a dead-letter table for manual triage.

Two failure modes need explicit handling not yet in this implementation:

1. *Schema drift*: if the upstream team renames a column, the pipeline will raise a
   `KeyError`. A schema validation step at load time (checking expected column names
   before any processing) would catch this immediately and produce a clear error message.
2. *Empty input*: a zero-row CSV is a valid file but should halt the pipeline with a
   warning rather than proceeding through all steps to produce empty outputs.

---

## 6. Lessons Learned

**The "Nan" name bug was the most instructive.** `astype(str)` is a common convenience
cast, but it silently converts `np.nan` to the string `"nan"`, which then passes through
string operations as if it were a real value. The correct order is: convert to string,
then replace `"nan"` back to `np.nan`, then fill. This pattern appears in many real
pipelines and is a common source of data corruption that can go undetected for months.

**Validator placement matters as much as validator logic.** The leading-space
`account_status` bug was not a logic error — the membership check was correct. The
error was running it on uncleaned data. The ordering contract between pipeline steps
(clean → then validate) is as important as the steps themselves and should be enforced
structurally, not just by convention.

**Output files are part of the deliverable.** The original `masked_sample.txt` contained
only the string `"BEFORE/AFTER SAMPLE GENERATED"` — a placeholder left in production
output. In a real pipeline, stub outputs are as harmful as missing outputs: a downstream
consumer who reads the file will draw wrong conclusions. Every output file should be
treated as an API contract.

**Data cleaning surfaces assumptions.** Deciding what to do with `"UNKNOWN"` for income
(use `np.nan`, not the string) forced an explicit decision about what "missing" means for
a numeric field. Cleaning is not mechanical — it requires domain knowledge about how
missing values will be used downstream.