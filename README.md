# Insurance Claim Prediction

Predicts which customers are likely to file an insurance claim, so the marketing team can
decide whom to target and how to price. Capstone project (PRCP-1010), Certified Data
Scientist program.

## Dataset
595,212 customers, 59 anonymized features, only 3.6% positive class.
Download: https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1010-InsClaimPred.zip
Place `train.csv` in the same folder as the notebook before running.

## Approach
- Light EDA, cleaning (hidden -1 missing values, imputation, leakage-safe split)
- Feature engineering (frequency encoding, one-hot, missing count, binary sum)
- Compared Logistic Regression, Decision Tree, Random Forest, XGBoost, LightGBM
- Tuned LightGBM with random search

## Results
| Model | ROC-AUC | Gini |
|---|---|---|
| LightGBM (tuned) | 0.6451 | 0.2901 |
| LightGBM | 0.6448 | 0.2896 |
| XGBoost | 0.6443 | 0.2887 |
| Random Forest | 0.6349 | 0.2698 |
| Logistic Regression | 0.6333 | 0.2665 |
| Decision Tree | 0.6073 | 0.2146 |

Top 10% of scored customers have a 2.27x higher claim rate than average.
Risk tiers: high 6.72%, medium 3.51%, low 1.83% claim rate.

## Tech
Python, pandas, scikit-learn, LightGBM, XGBoost, matplotlib, seaborn

## Files
- `PRCP-1010-InsClaimPred.ipynb`: full analysis, Model Comparison Report,
  Report on Challenges Faced, and business recommendations
