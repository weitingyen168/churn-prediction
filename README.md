# churn-prediction

[![CI](https://github.com/weitingyen168/churn-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/weitingyen168/churn-prediction/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3110/)

> Predicts subscription customer churn and explains what drives it — a fully
> reproducible, offline ML project with a tested `src/` package and a narrative notebook.

A **notebook-forward supervised ML project** that predicts customer churn for a
subscription (SaaS / telecom) business and, just as importantly, explains *what
drives* it. The analysis lives in a narrative notebook; all the reusable logic
lives in a small, fully tested `src/` package.

> Why this repo stands out: it is **reproducible end to end with no external
> downloads**. A deterministic generator produces a realistic dataset with a
> known signal-plus-noise structure, so the model lands at a believable
> **~0.83 ROC AUC** (not a suspicious 1.0), every chart regenerates from code,
> and CI executes the whole notebook headless on every push.

## How it fits together

```mermaid
flowchart LR
    GEN["data/generate_data.py<br/>deterministic synthetic data"] --> CSV["data/customers.csv"]
    CSV --> FE["src/features.py<br/>derived features + encoding"]
    FE --> MODEL["src/model.py<br/>Pipeline + GradientBoosting"]
    MODEL --> EVAL["src/evaluate.py<br/>ROC AUC · PR AUC · F1"]
    EVAL --> NB["notebooks/churn_analysis.ipynb<br/>EDA · training · charts"]
    NB --> PNG["assets/*.png"]
```

The `src/` functions are pure and deterministic, so the notebook, the tests,
and any future serving code all share the exact same feature engineering and
training path.

## Dataset

The dataset is **synthetic** — generated locally by `data/generate_data.py`
with a fixed seed, so there is nothing to download and results are identical on
every machine. It contains ~5,000 customers with a churn rate around 31%.

| column | meaning |
| --- | --- |
| `tenure_months` | months the customer has been subscribed |
| `monthly_charges` | current monthly bill |
| `total_charges` | lifetime spend (roughly tenure × monthly) |
| `contract_type` | month-to-month / one-year / two-year |
| `payment_method` | electronic check / mailed check / bank transfer / credit card |
| `internet_type` | fiber / dsl / none |
| `num_support_tickets` | support tickets raised |
| `avg_monthly_gb` | average monthly data usage |
| `login_frequency` | logins per month (engagement) |
| `num_addon_services` | number of add-on services |
| `is_senior`, `paperless_billing` | binary flags |
| `churn` | **target** — 1 if the customer churned |

The label is drawn from a logistic function of these features **plus an
unobserved noise term**, which is what caps achievable performance in a
realistic band instead of allowing perfect separation.

## EDA highlights

Churn concentrates in flexible contracts and electronic-check payers:

![Churn rate by segment](assets/churn_by_segment.png)

Churners skew toward short tenure, higher charges, and more support tickets:

![Feature distributions by churn outcome](assets/distributions.png)

## Modeling approach

- **Preprocessing** (`ColumnTransformer`): `StandardScaler` on numeric columns,
  `OneHotEncoder(handle_unknown="ignore")` on categoricals.
- **Feature engineering**: derived `avg_charges_per_month`,
  `tickets_per_tenure`, `is_new_customer`, and `high_value` features.
- **Model**: `GradientBoostingClassifier` inside a scikit-learn `Pipeline`.
- **Split**: stratified 75/25 with a fixed `random_state`.
- **Baseline**: majority-class `DummyClassifier` for an honest comparison.

## Results

Holdout test set (25% of 5,000 customers), fixed seed:

| model | ROC AUC | PR AUC | F1 |
| --- | --- | --- | --- |
| baseline (majority class) | 0.500 | 0.310 | 0.000 |
| **gradient boosting** | **0.826** | **0.677** | **0.605** |

The model's ROC and precision-recall curves and its top churn drivers:

![ROC and PR curves](assets/roc_pr_curves.png)

![Feature importance](assets/feature_importance.png)

**What drives churn:** contract type is the dominant lever (month-to-month
churns far more than longer terms), short-tenure customers are the danger zone,
and higher support load and monthly charges push risk up while engagement
(logins, add-ons) protects against it.

## Quick start

```bash
# 1. Install dependencies (requirements-dev adds Jupyter for the notebook)
pip install -r requirements.txt -r requirements-dev.txt

# 2. Generate the dataset (deterministic, offline)
python data/generate_data.py

# 3. Open the analysis notebook
jupyter notebook notebooks/churn_analysis.ipynb
```

## Tests

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

Tests are fully offline and cover generator determinism, feature-engineering
shapes/values, and a model-training smoke test that asserts holdout ROC AUC
beats the baseline. `pytest.ini` enables coverage by default
(`--cov=src --cov-report=term-missing`), so a per-module coverage summary prints
after every run and in CI.

## Project layout

```
data/
  generate_data.py   deterministic synthetic data generator
  customers.csv       generated dataset (committed)
src/
  data.py             dataset loading + X/y split
  features.py         derived features and column groups
  model.py            preprocessing + GradientBoosting pipeline, baseline
  evaluate.py         ROC AUC / PR AUC / F1 / confusion matrix / report
notebooks/
  churn_analysis.ipynb  problem framing -> EDA -> modeling -> conclusion
assets/               charts saved by the notebook (used in this README)
tests/                offline unit tests
```

## Roadmap

- Probability calibration and a cost-based decision threshold from the PR curve.
- Model comparison (logistic regression, random forest) with cross-validation.
- SHAP values for per-customer explanations alongside global importances.
- A thin batch-scoring CLI that writes churn-risk scores for a customer CSV.

## License

MIT © 2026 Wei-Ting Yen
