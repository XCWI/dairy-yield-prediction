# Session report: predicting milk, fat and protein for the next calving year

Session date: 2026-11-27. This report covers everything done in the session, in order:

- reviewing the archive;
- fixing the original notebook;
- building a new feature pipeline and a PyTorch network;
- three independent reviews;
- the final evaluation on 2025;
- a follow-up comparison with other tree-based models.

All paths are relative to `milk_production_predicting/` unless stated otherwise.

---

## 1. Summary

**Deliverable.** `milk_nn_pipeline.ipynb` is a self-contained notebook that:

1. builds features from the raw data;
2. validates on 2023 and 2024;
3. refits on 2021–2024;
4. scores the 2025 test set once.

The model is a PyTorch network that predicts **305-day milk (kg)**, **fat %** and **protein %** for each
lactation, using what is known at calving.

**Result on 2025.** The model was trained on 2021–2024 with every setting fixed beforehand.

| Model | Score (lower is better) | Milk error | Milk R² | Fat % error | Fat % R² | Protein % error | Protein % R² |
|---|---|---|---|---|---|---|---|
| Guess the training average for every cow | 0.818 | 2,197 kg | – | 0.440 | – | 0.190 | – |
| Simple baseline (herd average milk; previous lactation's % or herd %) | 0.635 | 1,741 kg | 0.33 | 0.347 | 0.32 | 0.142 | 0.38 |
| LightGBM benchmark | 0.539 | **1,204 kg** | **0.64** | 0.329 | 0.38 | 0.130 | 0.48 |
| **Network (the delivered model)** | **0.537** | 1,210 kg | 0.64 | **0.326** | **0.39** | **0.129** | **0.49** |
| Network + LightGBM 50/50 (not a pure network) | 0.535 | 1,203 kg | 0.64 | 0.326 | 0.40 | 0.129 | 0.49 |

"Error" is mean absolute error. For fat and protein it is in percentage points.

**In short:**

- The network clearly beats simple rules.
- It is statistically tied with a strong gradient-boosted trees model.
- Tuned LightGBM, XGBoost and CatBoost don't beat it either (section 13).
- It predicts milk to within about 10% for a typical cow.
- Fat % is the hardest target.
- The remaining error comes mostly from information that isn't in the data, not from the model.

See section 12 for what the score means and how good this is.

---

## 2. Starting point

The folder `/home/Artur/Downloads/milk/` contained one archive, `milk_production_predicting.zip`
(55 MB compressed, 245 MB unpacked). I extracted it into its own folder, `milk_production_predicting/`,
and left the zip unchanged. It contained:

| File | Size | Content |
|---|---|---|
| `data-cleaning-pipeline.md` | 5 KB | A cleaning guide: general advice plus a specific rule (section 9) for filling missing `prev_milk_305` |
| `modeling_pipeline.ipynb` | 117 KB | A feature-engineering notebook. Despite its name, it fits no model. It was run on Windows. |
| `processed/train.csv` | 169 MB | 254,036 rows × 100 columns, calvings 2021–2024 |
| `processed/validate.csv` | 42 MB | 63,510 rows, a random 20% of the 2021–2024 rows |
| `processed/test.csv` | 34 MB | 63,573 rows, calvings 2025-01-01 to 2025-11-20, targets included |

Not in the archive:

- the raw inputs the notebook reads (`training/train.csv`, `test.csv/test.csv`);
- the `data_cleaning.ipynb` the notebook names as its source.

---

## 3. First review of the archive

### 3.1 What the original notebook did

1. A random 80/20 row split of the 2021–2024 data into training and validation, with the 2025 file kept
   separate.
2. Missing-value flags for previous-lactation and herd-percentage columns.
3. Filling previous milk, fat and protein from the cow's earlier training rows. The same lookup for
   validation and test rows was commented out with the note "Test data was fine".
4. Herd fat % and protein % estimates by herd and year, then herd, then year.
5. 39 alternative versions of previous milk, fat and protein: 13 groupings, each filling gaps with a group
   average.
6. Fills for previous calving interval and dry days, a `prev_peak_milk` fill, and SPAV × reliability.
7. One-hot encoding of breed and season. Export of 4 ID columns, 3 targets and 93 features.

### 3.2 Data profile (original processed files)

- **Targets:** milk averages about 10,900 kg, fat 425 kg and protein 368 kg. None are missing. 2025 milk
  averages about 645 kg more than earlier years.
- **Herds and breeds:** 453 herds. 88% of rows are breed EHF and 11% EPK; the other 14 breeds are tiny.
- **First lactations:** 34% of rows. Previous-lactation fields are empty exactly for these.
- **SPAV and its reliability:** missing in about 41% of rows.
- **Clean checks:**
  - lactation IDs are unique and don't overlap between files;
  - every date parses;
  - year, month and season agree with the date.
- **Odd values (training file):**
  - 15 rows with previous milk = 0;
  - 512 rows with 0 dry days;
  - ages up to 230 months;
  - 123 rows with milk below 2,000 kg;
  - 64 rows from herds with 0 milking cows.
- **Simple baseline:** predicting milk with the herd average gave an average error of about 1,700 kg,
  against a spread (standard deviation) of about 2,700 kg.

### 3.3 Problems found

1. **Target leakage.** `prev_*_305_single_cow` filled a first lactation's missing previous milk with the
   average of the same cow's *later* previous-lactation values, which are close to this lactation's own
   result.
   - On first lactations it correlated 0.87 with the target, against 0.61 for the herd average.
   - In the 2025 test set it was empty for every first lactation.
2. **Random row split.** 70% of the cows in validation also appeared in training, so validation would
   look better than a real forecast.
3. **Year-keyed features break on 2025.** Averages for "this herd in this year" don't exist for a year
   absent from training.
   - The `herd_avg_*_pct_est_herd_year` and `_est_year` columns were 100% empty in test.
   - The `prev_*_year_*` columns were 34% empty in test, against about 0% in training.
4. **Unit mix-up in `prev_peak_milk`.** The filler copied *305-day totals* (thousands of kg) into a
   *daily peak* column (about 44 kg/day). This affected 13 training, 3 validation and 15 test rows, with
   values up to 13,225. I confirmed every such value equals an earlier 305-day target of the same cow.
5. **Notebook and guide disagreed.**
   - The guide says to fill `prev_milk_305` with the herd average. The notebook left it empty and added
     the 39 alternative columns instead.
   - The notebook's text promised history lookups for held-out rows, but that code was commented out. In
     practice only 4 training rows were ever filled.
6. **Minor issues.**
   - The `has_prev_lact` correction changed only 6 rows.
   - Many alternative columns duplicated each other.
   - One cell printed 93 separate tables.

---

## 4. Fixing `modeling_pipeline.ipynb` (problems 1, 4 and 5)

Edits were made directly in the notebook's JSON with a script, after backing up the original to the
scratchpad. The original is also still in the zip.

- **Problem 1:**
  - Removed the per-cow grouping.
  - I checked the other group averages for the same leak: leaving the cow out changed their correlation
    with the target by 0.001 at most, so they were kept.
  - Also removed the herd-only grouping, which would duplicate the new fill.
- **Problem 4:**
  - Deleted the code that copied 305-day totals into `prev_peak_milk`.
  - Peak milk is now filled like calving interval and dry days: herd and year, then herd, then overall,
    from training data only and only for cows with a previous lactation.
  - Added a `prev_peak_milk_missing` flag.
- **Problem 5:**
  - The previous-lactation lookup now runs for all splits, only for `has_prev_lact == 1`, and only takes a
    training record that is strictly earlier and exactly one parity lower.
  - Added the guide's step 2–3 fill: training herd mean, then overall mean, for previous milk, fat and
    protein.
  - Rewrote the markdown to match the code and cleared stale outputs. The expected result was 88
    features (95 columns).
- **Guide (`data-cleaning-pipeline.md`):**
  - Step 1 now says "exactly one parity lower".
  - Added a paragraph applying the same fill to fat and protein and warning against grouping by cow.

**Running the notebook was blocked** by the permission system, presumably because it is code from a
downloaded archive. I did not work around this. Instead I:

- tested the new lookup and fill code on a small synthetic dataset covering the edge cases (adjacent and
  non-adjacent parity, same-day calving, unseen herd, observed values kept); all assertions passed;
- checked that every code cell is valid Python.

These edits were never run. `processed/` still holds the original, unfixed output.

---

## 5. Time-based validation and suggestions

### 5.1 Time split in `modeling_pipeline.ipynb`

At your request, the random split was replaced by a calving-year split:

- training 2021–2023 (238,236 rows);
- validation 2024 (79,310 rows).

This added a `VALIDATION_YEAR = 2024` constant and an assert, removed the scikit-learn import and
updated the markdown.

### 5.2 Suggestions (with the evidence behind them)

**Year-based features.**

- The raw herd columns behave like running averages known at calving.
  - `herd_avg_milk_305` tracks the herd's *previous* year (correlation 0.994) more closely than its
    current year (0.956).
  - Fat %: 0.979 against 0.861.
- Suggestions:
  - drop the columns keyed on the calving year;
  - fill gaps by herd only;
  - drop `calving_year` as an input, because the yearly trend is erratic: +231, +547, +361, then +41 kg;
  - use the previous year's herd figures if a yearly herd value is needed. They exist for at least 99.6%
    of rows each year.

**Gaps.**

| Columns | Missing | Pattern |
|---|---|---|
| Previous interval, dry days, peak milk | 34% | Exactly the first lactations |
| SPAV, reliability, product | 40% | Exactly where `has_ebv == 0`: all first lactations, 20% of second lactations, and all minor breeds |
| Herd average milk, parity, herd size | under 0.5% | Scattered |

Suggestions:

- fill and scale in the modeling step, fit on training rows only;
- drop all 33 alternative columns. They are exact copies of `prev_*_305` for cows with history, and empty
  or a herd average for first lactations;
- learn herd and breed as embeddings;
- log-transform herd counts;
- flag odd values rather than clipping them.

**Fat and protein.**

- Predict the percentages directly. Working out % from predicted kg compounds the errors: 5% error on each
  kg value gives a fat % error of 0.22 points, against a natural spread of 0.54.
- Add the previous lactation's fat % and protein % as inputs.
  - Previous fat % correlates 0.68 with this lactation's fat %, but previous fat kg only 0.10.
  - Protein %: 0.71.
- Baselines to beat:
  - fat %: 0.39 points from the herd average, 0.32 from the previous %;
  - protein %: 0.18 and 0.13.
- 2025 fat % jumped to 4.04, from 3.92–3.95 in every earlier year. I flagged in advance that the model
  would likely predict fat % too low for 2025.

---

## 6. Questions asked before building

| Question | Your answer |
|---|---|
| Use raw data rebuilt from the processed files, or will you add the real raw files? | Use rebuilt data, but only if it reproduces your processed files exactly |
| Framework? (machine: RTX 5080 laptop GPU with 16 GB, 24 CPU cores, 61 GB RAM) | PyTorch |
| Are the herd columns known at calving? | Not sure, so go by a data check |
| How long to iterate? | Until it plateaus: stop when two review-and-adjust rounds in a row bring no meaningful gain |

---

## 7. Rebuilding the raw data

Every fill in the original notebook either has a missing-value flag or can be recognised, so it could be
undone:

- previous milk, fat and protein, previous calving interval, and herd fat % and protein % were set back
  to missing where their `_missing` flag is 1;
- `prev_dry_days` was set to missing where `prev_calving_interval_missing` is 1 (an assumption,
  confirmed by the check below);
- `prev_peak_milk` values above 100 were set to missing (the 305-day totals pasted in by the old fill);
- `has_prev_lact` was restored from `has_prev_lact_original`;
- breed and season were recovered from the one-hot columns.

Training rows were placed so that `train_test_split(test_size=0.2, random_state=42)` would reproduce the
same split. Validation rows go at the positions the seeded permutation assigns to validation.

**Verification.** I ran your *original* notebook on the rebuilt files. All three output files matched the
processed files in the archive **exactly**, to 1e-12, for every column. The rebuilt files are in
`rebuilt_raw/`.

---

## 8. Are the herd columns known at calving?

You weren't sure, and if these columns included the cow's own current lactation, they would leak the
answer. I tested it in the data:

- **Within a herd and year, a cow's own yield does not raise her herd average.** The correlation is
  slightly *negative*:
  - milk: −0.10 for herd-years with 2–19 rows, −0.06 for 20–99 rows, −0.01 for larger;
  - fat %: −0.16, −0.11 and −0.04.

  Including the cow's own lactation would make it positive.
- **Cows calving in the same herd on the same day get slightly different herd averages** (in 42% of such
  groups; the median spread is about 1 kg). So the average is computed per cow.
- **That per-cow difference follows the cow's previous lactation, not her current one.** In a regression,
  the standardized β is −0.47 for previous milk and −0.04 for current milk.

**Conclusion:** the herd columns are running averages known at calving that leave out the cow's own past
records. They were kept as inputs, and this is recorded as an assumption in the notebook.

---

## 9. New notebook, part 1: features

`build_features(fit_raw, apply_raw)` learns every statistic from the fit rows only and applies it to
both frames. It runs three times:

| Dataset | Statistics and training rows | Rows scored | Purpose |
|---|---|---|---|
| `val2023` | 2021–2022 | 2023 | Second validation fold |
| `val2024` | 2021–2023 | 2024 | Main validation fold |
| `final` | 2021–2024 | 2025 | Final refit and the single test |

Steps:

1. **Previous-lactation lookup.** For `has_prev_lact == 1` rows with a gap, take the cow's immediately
   preceding training lactation: strictly earlier and exactly one parity lower.
2. **Remaining gaps in previous milk, fat and protein** are filled with the training herd mean, then the
   overall mean (guide section 9). The flags `prev_milk_305_missing` and `has_prev_lact` keep the
   information.
3. **Previous fat % and protein %** are derived from the previous kg values.
4. **Previous calving interval, dry days and peak milk** are filled by herd mean, then overall, only for
   cows with a previous lactation. First lactations stay missing on purpose.
5. **Herd columns** are filled with the herd's own mean, then overall.
6. **Calving month** becomes a sine/cosine pair.
7. **Flags (not clipping):**
   - previous milk of 0;
   - herd with 0 milking cows;
   - age over 180 months;
   - extreme target % (fat outside 2–7%, protein outside 2–5%).
8. **Targets:** fat % and protein % = kg ÷ milk × 100.
9. **Cow history,** from the cow's lactations in *earlier calendar years* of the fit rows:
   - the number of earlier lactations, capped at 2;
   - the mean milk, fat % and protein % over them;
   - the actual results one and two parities back;
   - availability flags.

   The raw `prev_milk_305` is not the previous lactation's target: it averages 178 kg lower and matches
   exactly in only 1.4% of rows, so both are kept. About 66% of 2025 rows have the previous lactation's
   actual result.

Left out on purpose:

- `calving_year` as an input;
- every year-keyed average;
- the 33 alternative columns;
- previous fat and protein in kg (the % versions replace them);
- the season one-hot (the month encoding covers it).

**Leakage check (in the notebook).** Shuffling the 2024 targets and rebuilding leaves every 2024 feature
unchanged.

---

## 10. Modeling setup

**Inputs:**

- 29 continuous features, with herd counts log-transformed, standardized on training rows and gaps set
  to 0 (the training mean);
- 8 binary flags;
- `herd_id` and `breed` as embeddings. Index 0 means "unseen".

**Targets:** milk kg, fat % and protein %, each standardized.

**Score.** For each target, divide the validation MAE by the training standard deviation of that target,
then take the mean over the three targets. Lower is better; 0 would be perfect.

**Baseline:** herd average milk; the previous lactation's % where available, otherwise the herd average %.

**LightGBM benchmark.** One model per target with:

- an absolute-error (L1) objective;
- learning rate 0.03, 63 leaves, at least 50 rows per leaf;
- 0.8 row and column sampling, λ 1;
- herd and breed as categorical features;
- up to 5,000 trees, stopping early on the validation year (patience 200).

**Network (`MilkNet`):**

- **Embeddings:** herd (8 dimensions) and breed (4).
- **Numeric encoding:** continuous inputs go through *periodic embeddings*. Each feature gets 16 learned
  frequencies, and [cos, sin] passes through a per-feature linear layer and ReLU into 16 dimensions.
- **Body:** three blocks of Linear → LayerNorm → SiLU → Dropout 0.1, with widths 256, 256 and 128.
- **Output:** a linear layer with three outputs.

**Training:**

- Huber loss with δ = 0.3 on standardized targets.
- **Recency weighting:** each year back counts 0.5 times as much.
- AdamW: learning rate 2e-3, weight decay 1e-4, batch 1,024.
- A one-cycle schedule over 12 epochs, run to the end; the last state is kept. No epoch is ever picked on
  validation.
- **Category dropout:** 2% of herd and breed indices are replaced by "unseen" during training.
- **Distillation:** the loss is 50% real targets and 50% LightGBM out-of-fold predictions for the
  training rows. Those come from 5 cow-grouped folds, so no row is predicted by a model that saw that
  cow.
- **Seeds:** 10 networks with different seeds are averaged.

---

## 11. Experiments and reviews

All runs are logged in `experiments/results.csv`; round 1 is in `experiments/results_round1.csv`.
`experiments/EXPERIMENTS.md` is the compact log. Each review was done by a separate agent, given the code
and the results but not my conclusions.

### Round 1: single validation year (2024), first network

| Run | 2024 score |
|---|---|
| Baseline | 0.6375 |
| LightGBM (squared-error objective) | 0.5492 |
| Network, 1 seed (40-epoch schedule, early stopping on validation) | 0.5549 |
| Network, 3 seeds | 0.5490 |
| Sweep: 20 settings × 3 seeds | 0.5471–0.5499 |

The sweep varied dropout, weight decay, learning rate, batch size, width, depth, residual blocks, herd
embedding size, epochs, Huber δ and category dropout. Only a smaller herd embedding (8) stood out, at
0.5471.

**Error analysis:**

- Herd-wide shifts explain only about 7% of the remaining milk error. Even knowing each herd's 2024 shift
  exactly would only cut the error from 1,256 to 1,190 kg.
- Removing the overall bias saves 9 kg.
- First lactations are under-predicted by about 300 kg.

**Cow-history features (prototype):**

| Model | 2024 score |
|---|---|
| LightGBM | 0.5417 |
| Network, 3 seeds (early stopping) | 0.5411 |
| Network, 5 seeds (early stopping) | 0.5402 |
| Network, 10 seeds (early stopping) | 0.5400 |
| Network, 5 seeds, fixed 15-epoch schedule, no epoch selection (unbiased) | 0.5440 |

**Review 1:**

- Confirmed the early-stopping optimism: picking an epoch per seed fits the year's milk level.
- The one-cycle schedule never reached its low-learning-rate phase.
- Cow history is the main lever, and raw `prev_milk_305` ≠ the previous lactation's target.
- LightGBM with an L1 objective is a stronger benchmark.
- Suggested a second validation fold.

### Round 2: two folds, unbiased training, stronger benchmark

| Run | 2023 | 2024 | Mean |
|---|---|---|---|
| Baseline | 0.6487 | 0.6375 | 0.6431 |
| LightGBM (L1, with history) | 0.5633 | 0.5403 | 0.5518 |
| Network base (5 seeds, 12 epochs) | 0.5662 | 0.5430 | 0.5546 |

Options tried, by mean score:

| Mean | Options |
|---|---|
| 0.5558 | Targets relative to herd average |
| 0.5535 | Recency weight 0.7 |
| 0.5544 | Separate output heads |
| 0.5535 | Periodic embeddings, σ 0.1 |
| 0.5560 | Periodic embeddings, σ 0.5 |
| 0.5541 | Huber δ 0.3 |
| 0.5542 | Huber δ 0.1 |
| 0.5550 | 20 epochs |
| 0.5544 | Wider network with dropout 0.2 |
| 0.5542 | Milk loss weight 2 |
| 0.5531 | Recency + periodic |
| 0.5528 | Recency + periodic + Huber |
| 0.5525 | Recency 0.5 + Huber 0.3 |
| 0.5522 | Periodic σ 0.05 + recency 0.7 |
| **0.5518** | **Periodic σ 0.05 + recency 0.5 + Huber 0.3** (0.5642 / 0.5394) |

A 50/50 blend of network and LightGBM scored 0.5604 / 0.5366, mean 0.5485. Their milk errors correlate
0.98.

**Review 2:**

- No leakage.
- `results.csv` was malformed: different kinds of run wrote different column counts. Fixed and converted.
- History features were distributed differently in training and validation:
  - training rows could see an earlier calving in the same year;
  - scored years have 3–4 earlier lactations that training rows almost never have.
- A herd-cluster bootstrap puts the standard deviation of config-to-config differences at about
  0.0008–0.0009.
- The network has plateaued: its configs correlate 0.998 with each other.
- Suggested blending, or distillation.

### Round 3: corrected history features and distillation

**Fix:** cow history now uses only earlier calendar years, also for training rows, with the lactation
count capped at 2. This is also realistic, because a lactation from the same year is usually not
complete.

| Run | 2023 | 2024 | Mean |
|---|---|---|---|
| LightGBM | 0.5638 | 0.5407 | 0.5522 |
| Best round-2 network | 0.5639 | 0.5398 | 0.5519 |
| Same without recency weighting | 0.5640 | 0.5418 | 0.5529 |
| Network base | 0.5654 | 0.5429 | 0.5542 |
| Distilled, weight 0.5, 5 seeds | 0.5615 | 0.5379 | 0.5497 |
| Distilled, weight 0.7 / 0.9 | | | 0.5499 / 0.5504 |
| **Distilled, weight 0.5, 10 seeds (final choice)** | **0.5608** | **0.5378** | **0.5493** |
| Not distilled, 10 seeds | 0.5624 | 0.5396 | 0.5510 |
| Blend, non-distilled network + LightGBM | 0.5599 | 0.5371 | 0.5485 |

**Review 3** (just before the final run):

- **No leak.** The only validation-year information that reaches the network is the teacher's tree
  counts. Replacing them with counts not chosen on validation changes the score by ±0.0003.
- **The fair distillation gain is 0.0017,** not the 0.0022 I first measured against a 5-seed run. It is
  still real:
  - the sign holds in all 4 seed replicates;
  - each fold is 2.5–3.5 bootstrap standard deviations;
  - it comes from milk and fat in cows with history.
- **The 2023 fold scores history patterns its training rows almost never contain.** The final training
  rows look like the 2024 fold, so 2024 is the more trustworthy guide.
- **Recommendations, both done:**
  - blend the *non-distilled* network if a blend is reported;
  - report a herd-bootstrap interval for the 2025 comparison.

### Why the search stopped

The rule agreed beforehand was to stop when two review-and-adjust rounds in a row bring no gain above
0.002.

- Round 3 gained 0.0017.
- Review 3 found nothing left worth more than 0.002:
  - 10 seeds gain 0.0004 and are already in;
  - blending gains 0.0008 and is not a pure network;
  - a year-trend correction is a gamble, because the shifts are erratic;
  - the largest remaining error is herd-by-year effects, which no input predicts.

---

## 12. Final results on 2025, and how good they are

### 12.1 Final run

The notebook was run end to end in about 13 minutes on the GPU. It:

1. refits LightGBM on 2021–2024, using the tree counts from the 2024 fold;
2. builds the out-of-fold teacher on 2021–2024;
3. trains 10 distilled networks and 10 non-distilled ones;
4. scores 2025 once.

It was run a second time with identical settings, only to remove a pandas warning from the output. The
numbers were identical, and nothing was chosen based on the test.

| Model | Score | Milk MAE | Milk RMSE | Milk R² | Milk bias | Fat % MAE | Fat % R² | Fat % bias | Protein % MAE | Protein % R² | Protein % bias |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline | 0.6346 | 1,741 | | 0.331 | −113 | 0.347 | 0.316 | −0.120 | 0.142 | 0.383 | +0.008 |
| LightGBM | 0.5386 | 1,204 | | 0.643 | +114 | 0.329 | 0.384 | −0.112 | 0.130 | 0.484 | −0.009 |
| **Network (distilled)** | **0.5370** | 1,210 | 1,628 | 0.638 | +199 | 0.326 | 0.394 | −0.118 | 0.129 | 0.486 | −0.009 |
| Network, no distillation | 0.5386 | 1,219 | | 0.633 | +251 | 0.326 | 0.395 | −0.116 | 0.130 | 0.487 | −0.006 |
| Blend (non-distilled network + LightGBM) | 0.5355 | 1,203 | | 0.642 | +182 | 0.326 | 0.395 | −0.114 | 0.129 | 0.490 | −0.007 |

Bias is predicted minus actual. From the delivered network's predictions, fat and protein in kg are off
by 50 kg on average (R² 0.59) and 38 kg (R² 0.63).

**Herd bootstrap** (2,000 resamples of herds; difference in score from the delivered network; positive
means worse than the network):

| Model | Difference | 95% interval |
|---|---|---|
| Baseline | +0.098 | +0.091 to +0.104 |
| LightGBM | +0.0016 | −0.0007 to +0.0041 (statistically tied) |
| Network, no distillation | +0.0016 | −0.0001 to +0.0034 |
| Blend | −0.0014 | −0.0029 to +0.0001 |

**By group (delivered network):**

| Group | Rows | Milk MAE | Milk bias | Fat % MAE | Fat % bias | Protein % MAE |
|---|---|---|---|---|---|---|
| First lactation | 21,576 | 1,171 | +2 | 0.372 | −0.135 | 0.164 |
| Previous lactation in the data | 41,955 | 1,230 | +301 | 0.302 | −0.109 | 0.111 |
| Later lactation, no history in the data | 42 | 1,306 | −481 | 0.402 | −0.187 | 0.155 |

Validation on 2024 (0.5378) predicted the 2025 result (0.5370) closely.

### 12.2 What the score means

The score is the average error measured in units of each target's natural spread (training standard
deviation: 2,666 kg milk, 0.535 points fat %, 0.236 points protein %). Reference points:

- **0** would be perfect.
- **0.82** is what you get by predicting the training average for every cow.
- **0.635** is the simple baseline.
- **0.537** is the network.

The network removes about 34% of the error left by guessing the average, and about 15% of the error left
by the simple baseline.

Per target:

**Milk** (normalized error 0.45):

- Typical error 1,210 kg, about 10% of the 2025 average of 11,589 kg.
- The median cow is off by 939 kg, 80% of cows are within 1,883 kg, and 59% are within ±10%.
- Correlation between predicted and actual is 0.80 (R² 0.64).
- For cows with a previous lactation, using that lactation's milk as the prediction would be off by
  1,857 kg; the network is off by 1,230 kg on the same cows.

**Fat %** (normalized error 0.61; the weakest target):

- Typical error 0.33 points on an average of 4.04%. 70% of cows are within ±10%.
- R² 0.39.
- Part of this is the 2025 jump: removing the −0.12 bias in hindsight would bring the error to 0.315.

**Protein %** (normalized error 0.55):

- Typical error 0.13 points on 3.41%. 95% of cows are within ±10%.
- R² 0.49.

### 12.3 How good is it?

- **Against reasonable alternatives it is good.** It clearly beats simple rules and every single-input
  predictor, and it matches a strong gradient-boosted trees model. Several network designs tried in
  round 2 landed in a narrow band, and they correlate 0.998 with each other, so the network is not the
  bottleneck.
- **In absolute terms it is solid for milk and modest for fat %.** The prediction is made at calving,
  before any of the lactation is observed. A cow's own previous lactation is a much worse predictor
  (1,857 kg error) than the model (1,230 kg on the same cows), so a 10% typical error is reasonable. For
  decisions about individual cows, ±1,000 kg is still a wide margin. For herd-level planning, much of
  the cow-level error averages out.
- **Most of what is left can't be learned from these inputs.** With hindsight:
  - removing the overall 2025 shift (milk +199 kg, fat −0.12 points) would improve the score from 0.537
    to 0.530;
  - also removing each herd's 2025 average error would bring it to 0.503.

  So even perfect knowledge of herd-by-year swings leaves about 0.50, which is individual cow variation
  that nothing known at calving explains. Real further gains need new information, for example sire or
  dam data, breeding values for heifers (all first lactations lack SPAV), or early test-day records
  from the new lactation.

---

## 13. Follow-up: other machine-learning approaches

After the final run, you asked whether another approach, for example a tree-based one, would do better.
I compared the main gradient-boosted tree libraries on the same features and the same two validation
folds. The 2025 test was not used.

- Script: `experiments/tree_bakeoff.py`.
- Results: one row per fold in `experiments/results.csv`, plus a summary at the end of
  `experiments/EXPERIMENTS.md`.
- Validation predictions: `experiments/histories/{model}_{fold}_preds.npy`.

### 13.1 Setup

Every model gets the same inputs as the network:

- the 29 continuous features and 8 flags;
- herd and breed as categorical features;
- one model per target.

Every tree model stops early on the validation year, as the LightGBM benchmark already did. This slightly
flatters the trees, because the network trains on a fixed schedule.

| Model | Settings |
|---|---|
| LightGBM, slow | Learning rate 0.02, 127 leaves, at least 100 rows per leaf, 60% of columns per tree, λ 5 |
| LightGBM, big | Learning rate 0.02, 255 leaves, at least 200 rows per leaf, 60% of columns, λ 10 |
| LightGBM, small | Learning rate 0.03, 31 leaves, at least 100 rows per leaf, 70% of columns, λ 1 |
| XGBoost | Absolute-error objective, depth 8, learning rate 0.03, minimum child weight 50, 0.8 row and column sampling, native categorical splits, on the GPU |
| CatBoost | Depth 8, learning rate 0.06, L2 3, herd and breed as CatBoost categories; run once with MAE loss (CPU) and once with RMSE loss (GPU); stops after 300 rounds without improvement |

All other LightGBM settings are as in the benchmark (section 10). Combinations are equal-weight averages
of the saved validation predictions.

### 13.2 Results

| Model | 2023 | 2024 | Mean |
|---|---|---|---|
| **Network, distilled, 10 seeds (the delivered model)** | 0.5608 | 0.5378 | **0.5493** |
| Network, distilled, 5 seeds | 0.5615 | 0.5379 | 0.5497 |
| LightGBM, slow | 0.5623 | 0.5394 | 0.5509 |
| LightGBM, big | 0.5627 | 0.5394 | 0.5510 |
| LightGBM benchmark (as delivered) | 0.5638 | 0.5407 | 0.5522 |
| LightGBM, small | 0.5645 | 0.5409 | 0.5527 |
| XGBoost | 0.5649 | 0.5421 | 0.5535 |
| CatBoost, MAE loss | 0.5692 | 0.5449 | 0.5570 |
| CatBoost, RMSE loss | 0.5704 | 0.5446 | 0.5575 |
| Non-distilled network + LightGBM slow | 0.5601 | 0.5368 | 0.5485 |
| **Non-distilled network + LightGBM slow + XGBoost** | 0.5598 | 0.5369 | **0.5483** |
| Non-distilled network + all 7 tree models | 0.5606 | 0.5370 | 0.5488 |

### 13.3 What it shows

- **No tree model beats the network.**
  - The best single tree model is the slow LightGBM at 0.5509: 0.0016 behind the delivered network.
  - Tuning LightGBM gained 0.0013 over the benchmark.
  - XGBoost and CatBoost are both worse than LightGBM on this data.
- **Combining models helps little.**
  - The best combination (non-distilled network + slow LightGBM + XGBoost) scores 0.5483. That is 0.001
    better than the delivered network, which is within noise: the herd-bootstrap standard deviation is
    about 0.0008–0.0009 per fold.
  - Averaging in all seven tree models is worse (0.5488).
- **The models make almost the same mistakes.** Per target and fold, the delivered network's errors
  correlate:
  - 0.976–0.991 with each tree model's errors;
  - 0.994–0.996 with the non-distilled network's errors.

  Averaging only helps where errors differ, so there is little left to gain.
- **Conclusion: the algorithm is not the limit.** Together with the hindsight ceilings in section 12.3,
  this means the remaining error is mostly information that isn't in the inputs. The delivered model is
  unchanged. Further gains need new data (section 17).

CatBoost writes a `catboost_info/` log folder into the working directory. I deleted it after the run.

---

## 14. Files

### Created

| Path | Content |
|---|---|
| `milk_production_predicting/` | The extracted archive (the zip is unchanged) |
| `rebuilt_raw/train.csv`, `rebuilt_raw/test.csv` | Rebuilt raw inputs, verified to reproduce `processed/` exactly |
| `processed_v2/val2023_{train,valid}.csv`, `val2024_{train,valid}.csv`, `final_{train,test}.csv` | Feature files from the new notebook (49 columns) |
| `milk_nn_pipeline.ipynb` | **The new notebook,** executed with outputs: features, leakage check, validation tables, learning curves, final 2025 evaluation, bootstrap interval, error breakdown and scatter plots |
| `predictions_2025.csv` | 2025 predictions with lactation and cow IDs: actuals, the network's milk / fat % / protein %, implied fat and protein kg, and the blend's predictions |
| `models/milknet_final.pt` | The 10 final networks' weights, the config, the preprocessor's fitted state and feature lists. Loading instructions are in the notebook. |
| `experiments/milk_nn_lib.py` | Shared code: preprocessing, metrics, baseline, LightGBM, out-of-fold teacher, network and training. The notebook includes this same code. |
| `experiments/run_experiment.py` | Runs benchmarks or a network config on both folds and logs to `results.csv` |
| `experiments/distill_experiment.py` | Runs distillation experiments |
| `experiments/tree_bakeoff.py` | The tree-model comparison in section 13: LightGBM variants, XGBoost, CatBoost and averages |
| `experiments/results.csv` | Rounds 2–3 and the tree-model comparison, one row per fold, with a consistent column layout |
| `experiments/results_round1.csv`, `results_round2_raw.csv` | The round-1 log and the malformed round-2 log before conversion |
| `experiments/histories/` | Learning curves per seed and saved validation predictions per run; `round1/` holds round 1. `experiments/preds_lightgbm_dev.npy` is a leftover from round 1. |
| `experiments/EXPERIMENTS.md` | The compact experiment log |
| `SESSION_REPORT.md` | This report |

### Modified

| Path | Change |
|---|---|
| `modeling_pipeline.ipynb` | Fixes for problems 1, 4 and 5, the time split and updated markdown; outputs cleared. Never run in its edited form. The new notebook replaces it. The original is in the zip. |
| `data-cleaning-pipeline.md` | Section 9: the parity rule in step 1, plus a paragraph on fat and protein and on not grouping by cow |

### Unchanged

- `processed/`: the original outputs, including the leaking and mislabeled columns.
- `milk_production_predicting.zip`.

### Outside the project (temporary scratchpad, may be cleared)

- The Python environment used: uv venv with Python 3.14, pandas, numpy, torch 2.11 with CUDA 12.8,
  LightGBM 4.7, XGBoost 3.4, CatBoost 1.2, matplotlib, scikit-learn, nbclient and jupytext.
- The percent-format notebook sources, the reviewers' analysis scripts and backups of the original
  notebook and guide.
- Nothing there is needed to use the deliverables.

---

## 15. How to rerun

1. Install Python packages: `pandas`, `numpy`, `torch` (with CUDA if available), `lightgbm` and
   `matplotlib`.
2. Open `milk_nn_pipeline.ipynb` with `milk_production_predicting/` as the working directory and run all
   cells. It takes about 13 minutes on the RTX 5080 laptop GPU. It falls back to the CPU without one,
   much more slowly.
3. To use the real raw files, change `RAW_TRAIN_PATH` and `RAW_TEST_PATH` in the first code cell.
4. Experiments, from the project folder:
   - `python experiments/run_experiment.py benchmarks`
   - `python experiments/run_experiment.py nn --name NAME --config '{...}'`
   - `python experiments/distill_experiment.py NAME '{...}'`
   - `python experiments/tree_bakeoff.py lightgbm` (or `xgboost`, `catboost`, then `ensembles`). This
     also needs the `xgboost` and `catboost` packages.

   These read `processed_v2/`, so run the notebook's part 1 first.

---

## 16. Assumptions, limitations and open points

- **Rebuilt data.** The raw inputs were rebuilt, not original. The rebuild reproduces your processed files
  exactly, so every column the pipeline uses matches. Columns that existed only in the raw files, if
  any, would be lost.
- **Herd columns.** They are assumed to be known at calving. The data check strongly supports this (see
  section 8), but the source definition was not confirmed.
- **When the prediction is made.** At calving, using what is known then. The cow-history features use the
  final 305-day results of earlier lactations from earlier calendar years.
- **One test year.** The network-versus-LightGBM gap on 2025 is within noise. Year-level shifts were
  large and unpredictable:
  - milk was over-predicted by 199 kg;
  - fat % was under-predicted by 0.12 points.
- **`hist_mean_*` is not capped.** 2025 rows can average up to 4 earlier lactations; training rows
  average at most 3. This is minor and known.
- **Extreme target % rows** (35 in 2025) are flagged but kept in training and scoring.
- **First-lactation fill.** For first lactations in the training rows, the herd-mean fill of previous
  values uses the whole training period, including later years. A review measured the effect as within
  noise.
- **Late-2025 calvings.** The 2025 file runs to 2025-11-20. Whether the 305-day targets of late-2025
  calvings are complete records or projections could not be checked.
- **Leftover warnings.** Six LightGBM deprecation warnings (`eval_set`) remain in the notebook output.
  The old argument still works and is kept for compatibility with older LightGBM versions.
- **The 2025 test was run twice,** with identical settings and identical results (see section 12.1).

---

## 17. Possible next steps

1. **More information about each cow.** Sire or dam records, or breeding values for first lactations,
   would help more than any change of network or algorithm (section 13). First lactations are a third of
   rows and have no SPAV.
2. **Early-lactation data.** If the first test-day records of the new lactation can be used, re-predicting
   after them would sharply cut the error, at the cost of predicting later.
3. **Year-level correction.** If a herd or national signal for the coming year exists (for example milk
   prices or feed changes), it could address the year-level bias, which was +199 kg milk and −0.12 fat %
   in 2025.
4. **Blending.** If a pure network isn't required, the 50/50 blend with LightGBM is slightly better
   (0.5355 against 0.5370 on 2025), though the 95% interval is borderline (−0.0029 to +0.0001). On
   validation, adding XGBoost to that blend gained only another 0.0002 (section 13).
5. **Housekeeping.** Revert or delete the superseded `modeling_pipeline.ipynb` edits if you'd rather keep
   the original. Regenerate `processed/` from the new pipeline if other code still reads it.
