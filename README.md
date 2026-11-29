# Predicting the milk production of dairy cows

**Authors:** Keit Getter Gortfelder, Pärtel Laurits Lamp, Artur Reitalu
**Course:** Introduction to Data Science, 2026

## Motivation and goal
Farmers need to know how much milk their cows will produce, so they can plan feeding and milk sales and notice cows that produce less than expected. Our goal is to predict each cow's milk yield (kg), fat % and protein % for the first 305 days of her lactation, on the day she calves.

## Files
| File | Contents |
|---|---|
| `milk_nn_pipeline.ipynb` | Main notebook: data preparation, leakage check, validation on 2023 and 2024, final model and 2025 test |
| `modeling_pipeline.ipynb` | Our first data preparation, replaced by the main notebook |
| `data-cleaning-pipeline.md` | Rules for cleaning the data and filling missing values |
| `SESSION_REPORT.md` | Summary of the work and decisions |
| `experiments/` | Scripts and results for the network settings and model comparisons |
| `models/milknet_final.pt` | The trained final model |

## How to repeat the analysis
1. The data belongs to EPJ and is not included. Request access from EPJ and place the files at `rebuilt_raw/train.csv` (calvings 2021–2024) and `rebuilt_raw/test.csv` (calvings 2025).
2. Install the packages: `pip install numpy pandas torch lightgbm matplotlib`
3. Run all cells in `milk_nn_pipeline.ipynb`.
4. The notebook saves the processed data in `processed_v2/`, the 2025 predictions in `predictions_2025.csv` and the model in `models/milknet_final.pt`.
