# Case Study 5: Bias Audit of a Loan Approval Algorithm

An end-to-end fairness audit and explainability case study examining demographic disparities in a synthetic loan underwriting classifier using **IBM AI Fairness 360 (AIF360)**, **scikit-learn**, and **SHAP**.

## Objectives
1. Generate a synthetic loan approval dataset (`n = 2,500`) with realistic financial features (`annual_income_k`, `credit_score`, `debt_to_income`, `employment_years`, `loan_amount_k`, `collateral`) and an intentionally injected `gender` bias term (`0` = female / unprivileged, `1` = male / privileged).
2. Train a baseline `RandomForestClassifier` and evaluate group disparities using AIF360 `ClassificationMetric`:
   - **Demographic Parity Difference** (`statistical_parity_difference`)
   - **Equalized Odds Difference** (`equalized_odds_difference`)
   - **Disparate Impact**, **TPR Difference**, and **FPR Difference**
3. Mitigate bias across two stages:
   - **Pre-processing:** AIF360 `Reweighing` (rebalances training instance weights without altering ground-truth labels)
   - **Post-processing:** AIF360 `EqOddsPostprocessing` (fitted on a dedicated validation split to align TPR and FPR across groups)
4. Explain individual approval and denial decisions to stakeholders using **SHAP** (`TreeExplainer` waterfall plots and feature-contribution breakdowns).

## Measured Results (Executed Run)

| Model | Accuracy | Demographic Parity Diff | Equalized Odds Diff | Disparate Impact | TPR Diff | FPR Diff |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | 0.7160 | -0.2525 | 0.1912 | 0.6466 | -0.1688 | -0.1912 |
| **Reweighing** | 0.7060 | -0.0314 | 0.1178 | 0.9471 | 0.0055 | 0.1178 |
| **Baseline + EqOdds post-processing** | 0.6560 | -0.0027 | 0.1208 | 0.9945 | 0.1208 | -0.0231 |
| **Reweighing + EqOdds post-processing** | 0.6860 | -0.0062 | 0.0900 | 0.9891 | 0.0537 | 0.0900 |

## Repository Contents
- `Case_Study_5_Loan_Bias_Audit.ipynb` — Complete, executed Jupyter notebook with outputs, fairness comparison charts, and SHAP waterfall plots.
- `requirements.txt` — Python dependencies (`aif360`, `shap`, `scikit-learn`, `pandas`, `numpy`, `matplotlib`).

## Quick Start
```bash
pip install -r requirements.txt
jupyter notebook Case_Study_5_Loan_Bias_Audit.ipynb
```

> **Note:** The dataset is synthetic and intentionally biased for educational auditing purposes. Results should not be generalized to real-world lending decisions.
