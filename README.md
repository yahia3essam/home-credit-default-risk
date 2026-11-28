# Home Credit Default Risk: Probability-of-Default Model

Predicting whether a loan applicant will default, built for the **GCI Global 2026 in-class competition** (based on Kaggle's [Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)).

**Result:** 5-fold cross-validated **ROC-AUC 0.7635**, up from **0.669** for the course's 5-feature baseline. Ranked **1,085 of 5,157** on the public leaderboard (top 21%).

| Stage | OOF ROC-AUC |
|---|---|
| Course baseline (5 features, random forest, holdout) | 0.669 |
| LightGBM on all cleaned features | 0.7504 |
| + engineered features | 0.7590 |
| + Optuna tuning, 5-seed average | 0.7626 |
| CatBoost, 3-seed average | 0.7619 |
| **Final: rank blend, 0.55 LightGBM + 0.45 CatBoost** | **0.7635** |

## Data

171,202 training and 61,500 test applications with 32 features (income, loan amounts, employment, family, external credit scores, credit-bureau enquiries) and a binary `TARGET` (8.07% defaults). Evaluation metric: ROC-AUC.

The data is **not included** in this repository. It is a subset of the Kaggle Home Credit `application_train` table provided by the course. To run the notebook, place `train.csv`, `test.csv` and `sample_submission.csv` in an `input/` folder next to it.

## Approach

**1. EDA and data cleaning.** The most valuable step was finding values that look normal but are really codes:

| Issue | Evidence | Treatment |
|---|---|---|
| `DAYS_EMPLOYED = 365243` (18% of rows) | ~1,000 years; exactly the pensioner group; default rate 5.4% vs 8.7% | flag, then NaN |
| `DAYS_LAST_PHONE_CHANGE = 0` (12%) | 20,971 zeros vs 1,555 at day −1 | flag, then NaN |
| `OCCUPATION_TYPE = "Other"` (31%) | mixes 30,897 pensioners with 22,848 workers of unknown occupation | split into two categories |
| `OWN_CAR_AGE = 64 / 65` | isolated spike after a smooth tail; riskier than other car owners | flag, then NaN |

Each placeholder became an explicit flag, so its information was kept instead of silently deleted.

**2. Feature engineering.** Credit term (credit ÷ annuity), payment burden, the gap between loan and goods price, stability relative to age, and aggregates of the three external credit scores (`EXT_MEAN` became the most important feature).

**3. Models.** LightGBM (Optuna-tuned, 5 seeds) and CatBoost (3 seeds), all on the same stratified 5 folds, so their out-of-fold predictions give an honest score and a fair blend.

**4. Ensemble.** Rank averaging (AUC depends only on ordering), with the weight chosen on out-of-fold predictions.

## What didn't work (experiment log)

Every idea was tested on the same folds. Seed-to-seed noise is about ±0.0005, so smaller differences were treated as no change.

| Experiment | Result |
|---|---|
| Monotonic constraints on external scores and age | −0.0014 |
| Second round of features (peer-group ratios, score interactions) | −0.0003 to −0.0014 |
| Keeping only the top 40 / 30 / 20 features | −0.0010 / −0.0022 / −0.0100 |
| Deeper CatBoost | −0.0005 |
| Logistic regression in the blend | weight 0 (too weak) |
| XGBoost in the blend | weight 0 (0.98 correlated with LightGBM) |

Main lessons: feature engineering mattered about three times more than tuning; low feature importance is not the same as no value (removing the low-importance flags hurt); and a model only helps a blend if it is both accurate and different from the others.

## Repository structure

```
notebooks/home_credit_default_risk.ipynb   full analysis with outputs: EDA, cleaning, models, ensemble, experiment log
requirements.txt
```

## How to run

1. Install the dependencies: `pip install -r requirements.txt` (or open the notebook in Google Colab).
2. Put the data files in `input/` and adjust the path in the setup cells.
3. Run all cells. With `RUN_TUNING = False` and `RUN_EXPERIMENTS = False` (the defaults), a full run takes about 45–60 minutes on CPU; set them to `True` to repeat the Optuna search and the experiment log.

## Acknowledgments

Competition, data subset and notebook template provided by the GCI Global 2026 course. Original data from Home Credit via Kaggle.
