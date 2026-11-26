# 📉 Customer Churn Prediction

A machine learning project that predicts which telecom customers are likely to **leave (churn)**, so the company can step in and keep them before they go. It includes data analysis, two trained models, and an interactive web app.

## Problem statement

Telecom companies lose a lot of revenue when customers cancel, and keeping an existing customer costs much less than winning a new one. The goal: **given a customer's account details, predict how likely they are to leave.**

## Dataset

- **IBM Telco Customer Churn** dataset: 7,043 customers, 21 columns
- Source: [IBM sample data](https://github.com/IBM/telco-customer-churn-on-icp4d) (also on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn))
- Target column: `Churn` (Yes/No). **26.5%** of customers left.
- Inputs: demographics (gender, senior citizen, partner, dependents), account (tenure, contract, billing, payment method, charges), and services (phone, internet, security, backup, tech support, streaming).

## Key findings from the data

| Factor | Churn rate |
|---|---|
| Month-to-month contract | **42.7%** (vs 11.3% one-year, 2.8% two-year) |
| Pays by electronic check | **45.3%** (vs 15–19% for other methods) |
| Fiber optic internet | **41.9%** (vs 19.0% DSL) |
| Customer for under 12 months | **48.3%** (vs 17.5% for longer) |

## Results

Tested on 1,409 customers (20%) that the models never saw during training:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| **Random Forest** | **0.751** | **0.520** | **0.786** | **0.626** | **0.842** |

The models are tuned to favour **recall**: they catch about **79% of customers who actually leave**. Missing a leaving customer costs more than sending an offer to someone who would have stayed.

## Tech stack

Python · pandas · scikit-learn · matplotlib · Streamlit · joblib

## Project structure

```
churn-prediction/
├── app.py                      # Streamlit web app
├── src/
│   └── train.py                # cleaning, charts, training, evaluation
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   └── churn_model.joblib      # saved trained model (created by train.py)
├── reports/
│   ├── metrics.txt             # model scores
│   └── figures/                # 8 charts for the report
├── CODE_EXPLAINED.md           # plain-language walkthrough of the code
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Install the libraries
pip install -r requirements.txt

# 2. Train the model (also redraws the charts)
python src/train.py

# 3. Start the web app; it opens in your browser
streamlit run app.py
```

## Screenshots

| Churn by contract | What drives churn |
|---|---|
| ![](reports/figures/02_churn_by_contract.png) | ![](reports/figures/08_feature_importance.png) |

## Future scope

- Try XGBoost / LightGBM and hyperparameter tuning
- Add SHAP explanations for each individual prediction
- Batch prediction: upload a CSV of customers, download risk scores
- Deploy on Streamlit Community Cloud

## Acknowledgements

Dataset: IBM Telco Customer Churn sample data.
