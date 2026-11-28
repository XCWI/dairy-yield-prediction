# Data Cleaning Pipeline

This document outlines a cleaning pipeline for `train.csv` and `test.csv`. Keep the original files unchanged and apply the same predictor-cleaning steps to both datasets.

## 1. Load and inspect

- Read the CSV files and confirm the expected columns and data types.
- Check row counts, duplicate rows, missing values, and unexpected values.
- Use `train.csv` to learn any fill values or transformation parameters; reuse them for `test.csv`.

## 2. Identifiers

Columns: `lact_id`, `id`, `herd_id`

- Preserve identifiers for joining, tracing rows, and producing predictions.
- Do not treat identifiers as continuous numeric measurements or impute them.
- Check for missing or duplicated IDs and confirm their uniqueness rules before removing anything.

## 3. Dates and derived calendar fields

Columns: `calving_date`, `calving_year`, `calving_month`, `calving_season`

- Parse `calving_date` as a date and flag values that fail parsing.
- Check consistency between the date and its year/month/season fields.
- Keep the original date for traceability. If modeling needs calendar information, derive features explicitly rather than treating the raw date string as an ordinary category.

## 4. Score and reliability

Columns: `spav`, `spav_reliability`

- The dataset has no column named `cow_score`; `spav` may be the score you had in mind.
- Preserve these columns and inspect their documented ranges and missingness.
- Flag out-of-range values for review rather than silently clipping them. Confirm the intended interpretation and valid ranges from the data source.

## 5. Target columns

Columns: `target_milk_305_kg`, `target_fat_305_kg`, `target_protein_305_kg`

- Preserve targets for training and evaluation.
- Do not use target values to fill or transform predictor columns.
- Keep targets out of the test feature matrix and prevent target leakage in feature engineering.
- Check missingness and plausible ranges; do not impute targets unless the modeling plan explicitly requires it.

## 6. Categorical predictors

Columns include `breed`, `calving_season`, `has_prev_lact`, and `has_ebv`.

- Normalize formatting (for example, whitespace and capitalization) consistently.
- Check allowed categories and binary encodings; flag unexpected values.
- Represent missing categories explicitly or impute using a training-only rule, depending on the model.

## 7. Numeric predictors

The remaining predictors include parity, age, previous-lactation measurements, herd statistics, and reliability values.

- Convert columns to numeric types and flag values that fail conversion.
- Review missingness and domain-specific ranges for each variable.
- For missing numeric values, choose an imputation rule based on the variable and training data only; consider a missingness indicator where useful.
- Investigate outliers before deciding whether they are errors. Avoid automatic deletion or clipping without a domain rationale.

## 8. Train/test consistency and output

- Fit imputers, encoders, scaling, and other learned transformations using training data only.
- Apply the fitted transformations unchanged to test data.
- Preserve row order and identifiers so predictions can be matched back to the correct records.
- Save cleaned data or model-ready features separately from the raw CSV files.

## Initial checks to record

Before finalizing cleaning rules, record:

- Missing-value counts by column in both files.
- Duplicate and uniqueness checks for identifiers.
- Invalid date counts and date/calendar-field mismatches.
- Unexpected categorical values and numeric conversion failures.
- Range and outlier findings, including the domain rule used for any correction.

## 9. Impute `prev_milk_305`

Use this ordered, row-level fallback for missing `prev_milk_305` values:

1. **Use the cow's prior-lactation milk target when available.** For rows with `has_prev_lact == 1`, find the same cow's immediately preceding lactation using the cow identifier and `calving_date`, and use that earlier row's `target_milk_305_kg`. The matched record must be strictly earlier than the current row and exactly one parity lower; if the cow's latest earlier training record is any other lactation, leave the value for step 2.
2. **Use the herd mean for values still missing.** Calculate the mean from observed `prev_milk_305` values in the training data, grouped by `herd_id`. Apply those fixed training means to both train and test. If a herd has no observed values, fall back to the training-set overall mean.
3. **For `has_prev_lact == 0`, skip the prior-lactation lookup** and use the herd mean, then the overall mean if needed.

Apply the same fallback to `prev_fat_305` and `prev_protein_305`, using `target_fat_305_kg` and `target_protein_305_kg` in step 1. Build any grouped-mean variants of these columns before this fill, so their means come from observed values only, and never group by the cow itself: a cow-level mean mixes the cow's later lactations into its earlier ones, which leaks the target.

Keep an indicator such as `prev_milk_305_was_missing` if the model may benefit from knowing which values were imputed. Do not use the current row's `target_milk_305_kg` as the replacement: it is the outcome being predicted and would cause target leakage. If `target_milk_305_kg` is not an observed prior-lactation value on an earlier row, use another legitimate historical source or go directly to the herd-mean fallback.
