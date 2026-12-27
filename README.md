# Vehicles: predicting used-car asking prices (FEE308 Data Mining)

Presentation video: https://youtu.be/QeRlXohbNWk

**Question.** How accurately can the asking price of a used car or truck listed on Craigslist be predicted from its age, mileage, make and model, condition, technical specifications and location?

**Answer.** HistGradientBoosting on the full feature set predicts the asking price with a test MAE of $3,392 (dummy model: $9,717) and R² = 0.772.

| Member | Student no. | Feature-selection path | Models |
|---|---|---|---|
| Buse Nur Demir | 23040102052 | Lasso (embedded) | Ridge, k-NN, random forest, bagging |
| Umut Ay | 23040102048 | Mutual information (filter) | linear regression, decision tree, HistGradientBoosting, stacking |

## Get the data
1. Download `vehicles.csv` (about 1.1 GB) from <https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data> (CC0). We used the version of November 2026 with 295,451 rows and 41 columns; Kaggle replaces the file from time to time, and another version gives other numbers.
2. Put it in this folder. It is not in the repository because of its size and because the listing texts contain phone numbers.

The cleaned dataset that all models use is in the repository: `data/clean.parquet` (163,715 cars, 25 columns, no listing texts). Notebooks 2, 3, 4 and 6 run with it alone; notebooks 1 and 5 also need `vehicles.csv`.

## Run
Python 3.14, about 8 GB of free memory.

```
pip install -r requirements.txt
python run_all.py
```

or open the notebooks and run them in this order:

| # | Notebook | Content | Time |
|---|---|---|---|
| 1 | `BuseNurDemir_23040102052_Vehicles_FEE308_1.ipynb` | dataset, data dictionary, cleaning, split | < 1 min |
| 2 | `UmutAy_23040102048_Vehicles_FEE308_2.ipynb` | exploratory data analysis | < 1 min |
| 3 | `BuseNurDemir_23040102052_Vehicles_FEE308_3.ipynb` | Lasso path | about 20 min |
| 4 | `UmutAy_23040102048_Vehicles_FEE308_4.ipynb` | mutual-information path | about 16 min |
| 5 | `BuseNurDemir_23040102052_Vehicles_FEE308_5.ipynb` | team comparison, success criteria, effect of repeated listings | about 3 min |
| 6 | `UmutAy_23040102048_Vehicles_FEE308_6.ipynb` | error analysis, feature importance | about 1 min |

Times are for a laptop with an Intel Core i5-1145G7 (8 threads), with notebooks 3 and 4 running side by side on 4 threads each. The number of threads for the forests is set by the environment variable `FEE308_N_JOBS` (default 4).

## Files
- `UmutAy_23040102048_Vehicles_FEE308_ProjectReport.pdf`: report. `UmutAy_23040102048_Vehicles_FEE308_Presentation.pptx` and `.mp4`: slides and video.
- `src/common.py`: shared cleaning, features, encoding, folds, metrics. `src/build_dataset.py`: writes the cleaned data and the split.
- `data/split_indices.csv.gz`: fold of every listing (−1 = test). All seeds are 42.
- `results/`: data dictionary, scores of all models, chosen settings. `figures/`: all figures.
