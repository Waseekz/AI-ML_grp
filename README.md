# Predicting GB National Electricity Demand (NESO 2026)

LDS7003M Applied Artificial Intelligence and Machine Learning, Group Assignment Component 2, York St John University London.

We predict **National Demand (ND, in MW)** for every half-hour settlement period in Great Britain, using supervised regression on the NESO Historic Demand Data 2026.

## Team

| Name | Student ID | Task |
|---|---|---|
| Prabin Shrestha | 260239220 | Task 1: data exploration and preprocessing (`01_preprocessing_eda.ipynb`) |
| Diyorbek Ziyodullaev | 250306949 | Task 2: model development (`02_model_development.ipynb`) |
| Apsara GC | 260054173 | Task 3: model evaluation (`03_model_evaluation.ipynb`) |
| Washeek Mohamed Lareef | 260014421 | Task 4: domain, ethics and risks; forecast app (`app.py`) |

## Dataset

- Source: NESO Historic Demand Data 2026, https://www.neso.energy/data-portal/historic-demand-data/historic_demand_data_2026
- File: `data/demanddataupdate_2026.csv` (already in this repository)
- Half-hourly settlement periods, all values in MW
- Licence: NESO Open Licence, *Supported by National Energy SO Open Data*

The CSV in this repository goes up to 22 November 2026 because the app uses the newest days. **The notebooks use data up to 6 November 2026** (notebook 01 filters the rest out), so the results match our slides.

## Repository structure

```
AI-ML_grp/
├── data/
│   ├── demanddataupdate_2026.csv        # raw NESO data
│   └── processed/
│       ├── model_ready_data.csv         # made by notebook 01 (22 inputs + ND)
│       └── holdout_test_data.csv        # made by notebook 02 (7 Sep - 6 Nov 2026)
├── notebooks/
│   ├── 01_preprocessing_eda.ipynb       # Task 1: cleaning, EDA, feature engineering
│   ├── 02_model_development.ipynb       # Task 2: four models + 5-fold cross-validation
│   └── 03_model_evaluation.ipynb        # Task 3: feature selection, tuning, hold-out test
├── results/                             # CSV tables made by notebooks 02 and 03
├── figures/                             # charts made by notebooks 02 and 03
├── app.py, forecaster.py, train.py      # Streamlit forecast app
├── models/                              # trained models for the app
└── requirements.txt
```

## How to run the analysis

1. Clone the repository:
   ```
   git clone https://github.com/Waseekz/AI-ML_grp.git
   cd AI-ML_grp
   ```
2. Install the packages (Python 3.12):
   ```
   pip install -r requirements.txt
   ```
3. Start Jupyter and open the `notebooks` folder:
   ```
   jupyter notebook
   ```
4. Run the notebooks **in order**, each with *Kernel → Restart & Run All*:
   - `01_preprocessing_eda.ipynb` → writes `data/processed/model_ready_data.csv`
   - `02_model_development.ipynb` → writes the hold-out test file and `results/cv_results_*.csv` (about 3 minutes)
   - `03_model_evaluation.ipynb` → feature selection, GridSearchCV and the final test (about 10-15 minutes)

`model_ready_data.csv` and the `results/` files are already in the repository, so notebook 02 or 03 can also be run on its own.

## Main results (hold-out test, 7 Sep - 6 Nov 2026)

| Tuned model | RMSE (MW) | MAE (MW) | R² | MAPE |
|---|---|---|---|---|
| **SVR (final model)** | **1,077** | **853** | **0.950** | **3.4%** |
| Gradient Boosting | 1,190 | 928 | 0.939 | 3.8% |
| MLR (degree 2 + Ridge) | 1,272 | 991 | 0.930 | 3.9% |
| Random Forest | 1,309 | 976 | 0.926 | 3.8% |
| Persistence ("same as yesterday") | 2,827 | 1,970 | 0.654 | 8.0% |

The tuned SVR has 62% lower RMSE than the persistence benchmark.

## Forecast app

```
python train.py              # trains the four tuned models and saves them in models/
streamlit run app.py         # opens the app in the browser
```
