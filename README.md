# fraud-model

Which card transactions should a fraud team review, and what does that choice cost?

## Problem

Fraud is rare (0.58% of training rows, 0.39% of test rows), so accuracy is useless: flagging nothing is 99.6% accurate on test. I compare models on PR-AUC, then choose the review threshold in dollars.

## Data

Simulated credit card transactions (Sparkov) from [Kaggle](https://www.kaggle.com/datasets/kartik2112/fraud-detection). No real customers.

| File | Rows | Frauds | Dates |
|---|---|---|---|
| fraudTrain.csv | 1,296,675 | 7,506 | Jan 2019 to Jun 2020 |
| fraudTest.csv | 555,719 | 2,145 | Jun to Dec 2020 |

The split is by time: the model is tested on transactions that come after the ones it learned from.

## Features

- Amount, hour of day, merchant category
- Velocity: seconds since the card's previous transaction, a first-transaction flag, and the card's transaction count in the last hour (all look backwards only)

## Model comparison (test set)

| Model | PR-AUC | Recall in top 0.5% of scores |
|---|---|---|
| Logistic regression (class weights) | 0.138 | 34% |
| XGBoost without velocity features | 0.782 | 78% |
| XGBoost with velocity features | 0.824 | 81% |

A random ranking would score about 0.004 PR-AUC.

## Threshold in dollars

Cost = dollars of fraud missed + $5 x transactions reviewed.

For this step XGBoost is retrained on data before April 2020. The threshold is chosen on April to June 2020 (198,982 rows, 1,163 frauds), and test is used only for the final check.

| Test set | No model | Threshold 0.5 | Threshold 0.19 |
|---|---|---|---|
| Transactions reviewed | 0 | 5,384 | 7,863 |
| Frauds caught (of 2,145) | 0 | 1,915 | 1,984 |
| Fraud dollars missed | $1,133,325 | $54,260 | $32,285 |
| Review cost | $0 | $26,920 | $39,315 |
| **Total cost** | $1,133,325 | $81,180 | **$71,600** |

The chosen threshold (0.19) costs $9,580 (12%) less than 0.5, with 46% more reviews (about 41 a day instead of 28).

## Why a transaction was flagged (SHAP)

Pushes are from XGBoost's built-in TreeSHAP, in log-odds. Positive raises the score, negative lowers it.

| Case | Score | Main reasons |
|---|---|---|
| Caught fraud, $337 at 1 a.m. | 1.00 | Amount (+7.4), in-store grocery purchase (+5.2) |
| Missed fraud, $8 at 10 p.m. | 0.007 | Looked normal: time since last purchase (-4.2) and small amount (-2.1) outweighed late hour (+1.5) |
| False alarm, $797 at 4 p.m. | 0.998 | Almost entirely the large amount (+7.4) |

## Limitations

- The data is simulated, so real-world results would likely be worse.
- The $5 review cost is an assumption. A reviewed fraud is assumed to be stopped, and customer friction from false alarms is not counted.
- Class weighting inflates scores. 0.19 is a cutoff for this model, not a 19% chance of fraud.
- The logistic regression baseline uses unscaled features, so it is probably weaker than it could be.
- Test velocity features are computed within the test file, so each card's history restarts there.
- One validation window only.

## What production would add

- A rolling backtest over several time windows
- Drift checks on features, scores and fraud rate
- Score calibration
- Amount compared with the card's usual spend, using past transactions only
- Handling of label delay (fraud is often confirmed weeks later)

## Run it

1. Download the two CSV files into a `data/` folder.
2. With Python 3.9: `pip install pandas==2.3.3 numpy==2.0.2 scikit-learn==1.6.1 xgboost==2.1.4 matplotlib==3.9.4 jupyter` (on a Mac also `brew install libomp`).
3. Open `01_explore.ipynb` and run all cells.
