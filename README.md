# Predicting Premium HDB Resale Flats

NUS MSc Business Analytics · DBA5106 Foundations of Business Analytics · Group Project 2

## Problem statement
A property agency in Singapore gets a steady stream of new HDB resale listings. It has limited senior agents and marketing budget, so it needs to decide **at listing time, before the sale price is known**, which flats should get the premium treatment: a senior agent and a paid marketing package.

This project builds a model that predicts whether a resale flat will **sell above the median price of comparable flats** (same town, same flat type, same quarter). It then turns that prediction into a decision rule that keeps the agency's business cost as low as possible.

A missed premium flat and a wrongly flagged flat don't cost the same:
- **Missed premium flat (false negative):** the agency loses commission on a high-value sale. Cost = 5.
- **Wrongly flagged flat (false positive):** the agency wastes some marketing spend. Cost = 1.

The models are therefore judged on **cost per listing**, `(5·FN + 1·FP) / n`, not just accuracy. The 5:1 ratio is the team's assumption.

## Data
- **Source:** HDB resale flat prices, Jan 2017 to Nov 2026, from [data.gov.sg](https://beta.data.gov.sg/datasets) (`resaleprice.csv`), 239,015 transactions
- **Target:** `premium = 1` if the flat sold above the median price of comparable flats, otherwise 0. About 49% of flats are positive. Comparing against similar flats keeps the classes balanced and stays meaningful as prices rise over time.
- **Preparation:** no missing values. The only processing was parsing remaining lease and storey range.
- **Split by time,** to mimic predicting future listings: train 2017–2023, validation 2024, test 2025–2026.

## Approach
1. **Compare an interpretable model with a high-performance one**
   - LASSO logistic regression (glassbox): sparse, readable coefficients
   - Gradient boosting (blackbox): captures non-linear effects and interactions
2. **Test two training losses for each model,** L2 (squared error) and binomial deviance (log loss). Each version is tuned separately on validation AUC.
3. **Select the final model** by validation AUC.
4. **Set the decision threshold** at the probability cut-off that minimises cost per listing, instead of the default 0.5.
5. **Check calibration** with reliability diagrams and expected calibration error (ECE), so the predicted probabilities can be trusted as probabilities. Apply Platt scaling where needed.
6. **Explain the predictions** with Tree SHAP: global feature effects plus local explanations for individual listings.

## Results

| Model | Type | Train AUC | Valid AUC | Test AUC | Test ECE (raw) | Test ECE (after Platt) |
|---|---|---|---|---|---|---|
| LASSO, L2 loss | Glassbox | 0.817 | 0.841 | 0.850 | 0.050 | 0.017 |
| LASSO logistic, deviance | Glassbox | 0.820 | 0.844 | 0.852 | 0.027 | 0.016 |
| Gradient boost, L2 loss | Blackbox | 0.922 | 0.906 | 0.895 | 0.018 | 0.030 |
| **Gradient boost, deviance (final)** | Blackbox | 0.921 | **0.907** | **0.896** | 0.017 | 0.015 |

**Key findings**
- **Gradient boosting with deviance loss** gave the best ranking performance (validation AUC 0.907, test AUC 0.896). Its raw scores were already well calibrated (validation ECE 0.015), so it needed no Platt scaling.
- **Flagging at a 0.16 threshold** instead of 0.5 cut the cost per listing on the test set from 0.600 to **0.361, about 40% lower**. That is close to the theoretical optimum of 1/(1+5) ≈ 0.167 for a 5:1 cost ratio.
- **The glassbox LASSO** scored around 0.05 lower on AUC. It is still a readable alternative when the agency needs to explain why a listing was flagged.

## Reproducing
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python project2_analysis.py
```
The script takes about two minutes. It writes charts to `figures/` and tables to `results/`. `summary.json` holds every number quoted above.
