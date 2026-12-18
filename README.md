# Loan Repayment Prediction

Predicts whether a borrower will pay back their loan, using 594K loan records from [Kaggle Playground Series S5E11](https://www.kaggle.com/competitions/playground-series-s5e11).

## Results (20% hold-out, 118,799 loans)

| Model | ROC-AUC | Accuracy | Default precision | Default recall |
| --- | --- | --- | --- | --- |
| Baseline logistic regression ([first submission](01_baseline_colab.ipynb)) | 0.910 | 90.1% | 85.9% | 60.6% |
| Logistic regression, engineered features | 0.910 | 90.1% | 85.9% | 60.6% |
| **XGBoost (tuned)** | **0.922** | **90.6%** | **88.1%** | **61.7%** |

- Flagging the **riskiest 25% of applications catches 79.5% of all defaults**. The default rate among flagged loans is 64%, against 20% overall.
- Top drivers by **SHAP** are debt-to-income ratio, employment status, credit score and loan grade.

![EDA](figures/eda.png)
![ROC and precision-recall](figures/roc_pr.png)
![SHAP](figures/shap_summary.png)

## Notebooks

- [`01_baseline_colab.ipynb`](01_baseline_colab.ipynb) is the first version and produced the Kaggle submission (~0.91): a logistic regression in a scikit-learn pipeline.
- [`02_improved_model.ipynb`](02_improved_model.ipynb) is the improved version. It adds:
  - data-quality checks and EDA
  - feature engineering: an ordinal grade rank, loan-to-income and interest-burden ratios
  - a stratified hold-out split and model comparison
  - XGBoost tuning with early stopping, plus precision and recall on defaulters
  - a review-policy threshold
  - logistic regression coefficients and SHAP explanations
  - a refit on all rows and a new submission file

## Run it

1. Download `train.csv` and `test.csv` from the [competition page](https://www.kaggle.com/competitions/playground-series-s5e11/data) into `data/`. Kaggle's rules mean the data isn't redistributed here.
2. Install the requirements and open the notebook:

```bash
pip install -r requirements.txt
jupyter notebook 02_improved_model.ipynb
```

## Tech

Python, pandas, NumPy, scikit-learn, XGBoost, SHAP, matplotlib, seaborn
