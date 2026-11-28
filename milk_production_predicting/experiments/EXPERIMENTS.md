# Experiment log: milk, fat % and protein % network

Every run is in `results.csv`, one row per validation fold. Learning curves and predictions are in
`histories/`. Round 1 used an earlier protocol; its rows are in `results_round1.csv` and
`histories/round1/`.

## Protocol

- **Folds.**
  - Train 2021–2022, validate on 2023.
  - Train 2021–2023, validate on 2024.
  - The 2025 test set was used once, at the end, with the settings fixed beforehand.
- **Score.** For each target (milk kg, fat %, protein %), divide the validation MAE by the training
  standard deviation, then take the mean over the three targets. Lower is better. The headline number is
  the mean of the two folds.
- **Noise level.** Two sources:
  - **Herds:** a herd-cluster bootstrap (review 2) puts the standard deviation of config-to-config
    differences at about 0.0008–0.0009 per fold.
  - **Seeds:** two different sets of 5 seeds for the same config differ by up to about 0.0015 (review 3).

  Differences below about 0.002 are treated as noise. Close calls are compared on paired seed replicates.
- **Networks.** Each network is an average over seeds trained on a fixed one-cycle schedule, keeping the
  last epoch. From round 2 on, no epoch is ever picked on validation.

## Round 1: first pipeline, single validation year (2024)

| Model | 2024 score | Notes |
|---|---|---|
| Baseline (herd average; previous lactation's %) | 0.6375 | |
| LightGBM (squared error) | 0.5492 | |
| Network, 1 seed | 0.5549 | |
| Network, 3 seeds | 0.5490 | |
| Hyperparameter sweep, 20 settings | 0.547–0.550 | Width, depth, dropout, learning rate, batch size, epochs, loss and embedding size made no real difference |
| + cow-history features (LightGBM) | 0.5417 | Biggest real gain |
| + cow-history features (network, 5 seeds, early stopping) | 0.5402 | Optimistic: epochs were picked on 2024 |
| Same, fixed 15-epoch schedule, no selection | 0.5440 | Unbiased |

Error analysis on 2024:

- Herd-wide shifts explain only about 7% of the remaining milk error.
- Removing the overall bias would save only 9 kg.
- First lactations are under-predicted by about 300 kg; heifer yields rose every year up to 2024.

**Review 1** (independent agent):

- Confirmed that epoch selection on 2024 flattered the network.
- Found that the one-cycle schedule never reached its low-learning-rate phase.
- Found that history features were the main lever, and that raw `prev_milk_305` differs from the previous
  lactation's actual target (178 kg lower on average).
- Showed that LightGBM with an L1 objective is a stronger benchmark.
- Suggested a second validation fold.

## Round 2: both folds, honest training, stronger benchmark

| Model | 2023 | 2024 | Mean |
|---|---|---|---|
| Baseline | 0.6487 | 0.6375 | 0.6431 |
| LightGBM (L1, with history) | 0.5633 | 0.5403 | 0.5518 |
| Network, base, 5 seeds, 12 epochs | 0.5662 | 0.5430 | 0.5546 |
| + periodic numeric embeddings (σ 0.05), recency weight 0.5, Huber δ 0.3 | 0.5642 | 0.5394 | 0.5518 |

These options were within noise of the base network:

- targets relative to the herd average;
- separate output heads;
- 20 epochs;
- a wider network with more dropout;
- milk loss weight 2;
- Huber δ 0.1;
- periodic embedding σ 0.5 (worse).

**Review 2** (independent agent):

- Found no leakage.
- Found `results.csv` malformed; fixed.
- Found the history features distributed differently in training and validation: training rows could see
  same-year earlier calvings, and later years have up to 3–4 earlier lactations. Fixed by using earlier
  calendar years only and capping the lactation count at 2.
- Judged that the network had plateaued: its configs correlate 0.998 with each other.
- Suggested blending with LightGBM, or distillation.

## Round 3: corrected history features, distillation

| Model | 2023 | 2024 | Mean |
|---|---|---|---|
| LightGBM | 0.5638 | 0.5407 | 0.5522 |
| Best round-2 network | 0.5639 | 0.5398 | 0.5519 |
| Same without recency weighting | 0.5640 | 0.5418 | 0.5529 |
| Network distilled from LightGBM, weight 0.5, 5 seeds | 0.5615 | 0.5379 | 0.5497 |
| Distilled, weight 0.7 / 0.9 | | | 0.5499 / 0.5504 |
| Not distilled, 10 seeds | | | 0.5510 |
| **Distilled, weight 0.5, 10 seeds (final choice)** | **0.5608** | **0.5378** | **0.5493** |
| 50/50 blend, non-distilled network + LightGBM, 10 seeds | | | 0.5485 |
| 50/50 blend, distilled network + LightGBM | 0.5605 | 0.5371 | 0.5488 |

The fair distillation gain (10 seeds against 10) is about **0.0017**, not the 0.0022 first measured against
a 5-seed run. It is real: the sign holds in all four seed replicates, and each fold is 2.5–3.5 bootstrap
standard deviations. The gain comes from milk and fat in cows with history. It is about zero for first
lactations and for protein. The distilled network beats LightGBM by 0.0030 (2023) and 0.0029 (2024).

**Distillation:** the network's loss mixes the real targets 50/50 with LightGBM's out-of-fold predictions
for the training rows. Those come from 5 cow-grouped folds, so no row is predicted by a model that saw
that cow. At prediction time the network runs alone.

**Review 3** (independent agent, before the final run):

- Found no leak. The only validation-year information that reaches the network is the teacher's tree
  counts. Replacing them with counts not chosen on validation changes the score by ±0.0003.
- Corrected the distillation gain to 0.0017.
- Noted that the 2023 fold scores history patterns its training rows almost never contain. The final
  training rows look like the 2024 fold, so 2024 is the more trustworthy guide.
- Advised blending the *non-distilled* network if a blend is reported, and adding a herd-bootstrap
  interval to the 2025 comparison. Both are done.
- Agreed the network has plateaued.

**Why the search stopped.** The rule agreed beforehand was to stop when two review-and-adjust rounds in
a row bring no meaningful gain (more than 0.002).

- Round 3 (after review 2) gained 0.0017.
- Review 3 found nothing left worth more than 0.002:
  - 10 seeds gain 0.0004 and are already in.
  - Blending gains 0.0008 and is not a pure network.
  - A year-trend correction is a gamble: the yearly shifts are erratic.
  - The largest remaining error is herd-by-year effects, which no input predicts.

Known limitation, not fixed: `hist_mean_*` is not capped. 2025 rows can average up to 4 earlier
lactations, while training rows average at most 3.

## Final settings (fixed before the 2025 test)

```json
{"hidden": [256, 256, 128], "dropout": 0.1, "herd_dim": 8, "breed_dim": 4,
 "num_embedding": "periodic", "n_frequencies": 16, "embedding_dim": 16, "frequency_sigma": 0.05,
 "recency_decay": 0.5, "huber_delta": 0.3, "distill_weight": 0.5,
 "lr": 0.002, "weight_decay": 0.0001, "batch_size": 1024, "epochs": 12, "cat_dropout": 0.02}
```

The final model is an average of 10 seeds. LightGBM and the teacher use the tree counts from the 2024 fold.

## 2025 test (trained on 2021–2024, settings fixed beforehand)

| Model | Score | Milk MAE (kg) | Milk R² | Fat % MAE | Fat % R² | Protein % MAE | Protein % R² |
|---|---|---|---|---|---|---|---|
| Baseline | 0.6346 | 1,741 | 0.331 | 0.347 | 0.316 | 0.142 | 0.383 |
| LightGBM | 0.5386 | 1,204 | 0.643 | 0.329 | 0.384 | 0.130 | 0.484 |
| **Network (distilled, 10 seeds), the deliverable** | **0.5370** | 1,210 | 0.638 | **0.326** | 0.394 | **0.129** | 0.486 |
| Network, no distillation | 0.5386 | 1,219 | 0.633 | 0.326 | 0.395 | 0.130 | 0.487 |
| 50/50 blend, non-distilled network + LightGBM | 0.5355 | 1,203 | 0.642 | 0.326 | 0.395 | 0.129 | 0.490 |

- **Validation predicted the test well:** 0.5378 on 2024 against 0.5370 on 2025.
- **Network against LightGBM:** the network is better by 0.0016, but a herd bootstrap gives a 95% interval
  of −0.0007 to +0.0041, so the two are statistically tied.
- **Network against the baseline:** better by 0.098 (interval 0.091 to 0.104).
- **Biases in 2025:**
  - Milk is over-predicted by 199 kg (301 kg for cows with history). Milk rose 360 kg in 2024, then
    barely at all into 2025.
  - Fat % is under-predicted by 0.12 points: 2025 fat % jumped to 4.04, from 3.92–3.95 in every earlier
    year.
  - Neither shift could be seen in the inputs.
- **Implied kg:** fat kg MAE 50 kg (R² 0.59) and protein kg MAE 38 kg (R² 0.63).

The notebook was run twice on 2025 with identical settings. The second run only removed a pandas warning
and gave identical numbers.

## Follow-up: other tree models (validation folds only, after the final run)

This used `tree_bakeoff.py`; the rows are in `results.csv`. All models use the same features and stop early
on the validation year. The networks are 5-seed versions; the delivered 10-seed network scores 0.5493.

| Model | 2023 | 2024 | Mean |
|---|---|---|---|
| Network, distilled (5 seeds) | 0.5615 | 0.5379 | **0.5497** |
| LightGBM, tuned (learning rate 0.02, 127 leaves, ≥100 rows per leaf, 60% of columns, λ 5) | 0.5623 | 0.5394 | 0.5509 |
| LightGBM, tuned (255 leaves, ≥200 rows per leaf, λ 10) | 0.5627 | 0.5394 | 0.5510 |
| LightGBM benchmark (as delivered) | 0.5638 | 0.5407 | 0.5522 |
| LightGBM, small (31 leaves) | 0.5645 | 0.5409 | 0.5527 |
| XGBoost, absolute-error objective, depth 8 | 0.5649 | 0.5421 | 0.5535 |
| CatBoost, MAE loss, depth 8 | 0.5692 | 0.5449 | 0.5570 |
| CatBoost, RMSE loss, depth 8 | 0.5704 | 0.5446 | 0.5575 |
| Non-distilled network + tuned LightGBM | 0.5601 | 0.5368 | 0.5485 |
| Non-distilled network + tuned LightGBM + XGBoost | 0.5598 | 0.5369 | **0.5483** |
| Non-distilled network + all 7 tree models | 0.5606 | 0.5370 | 0.5488 |

- No tree model beats the network on its own. Tuning LightGBM gains 0.0013, and CatBoost and XGBoost are
  worse.
- The best combination is 0.001 better than the distilled network alone, which is within noise.
- Adding more tree models doesn't help.
