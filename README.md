# DATA230GroupProject
For Group Project

https://www.kaggle.com/datasets/datascikhan/e-commerce-sales-and-customer-analytics?select=product_catalog.csv

## Project question
*Can we spot orders that will disappoint customers, and what should the business do about it?*

Dataset: 138,116 orders × 46 original columns (55 after cleaning), 24,911 customers, 2021–2025.

## Final presentation — what is where

| Requirement | Where |
|---|---|
| Cleaning + EDA recap | `dataset.ipynb` Parts 1–3, `eda_figures/` |
| Predictive analysis | `ml_pipeline.py` (also run from `dataset.ipynb` Part 4) |
| ≥ 6 ML visuals, feature importance, explainability | `streamlit_app.py` (about 12 ML charts across 4 pages) |
| Interactive dashboard, not Tableau (Tableau = mid-presentation) | `streamlit_app.py` (Streamlit) |

### ML results
| Model | Type | Result | Takeaway |
|---|---|---|---|
| Delay classifier (LogReg, Gradient Boosting; 23 checkout features) | Classification | ROC-AUC ≈ 0.50 | Delays can't be predicted at checkout: the delay rate is ~15% in every group |
| Rating model (Gradient Boosting vs Linear vs baseline) | Regression | R² 0.22, MAE 0.34 stars (baseline 0.39) | Delivery status is the #1 driver: a delay costs ~0.5 stars |
| Customer segmentation (K-Means, k=5 by silhouette) | Clustering | 5 segments, silhouette 0.15 | High-Value Loyalists = 31% of customers, 52% of revenue. Runs in `ml_pipeline.py`; not shown in the dashboard |

Leakage note: returns and cancellations *look* predictable (AUC 0.96) only because those orders have
delivery, discount and loyalty fields blanked or zeroed after the fact. Without those fields AUC = 0.57, so they were not used as targets.

## How to run

```bash
pip install -r requirements.txt
```

```bash
streamlit run streamlit_app.py   # opens http://localhost:8501
```

`outputs/` and `models/` are committed, so the dashboard runs without the dataset.
To regenerate them, put `data/ecommerce_clean.csv` in place and run `python ml_pipeline.py`. To get the CSV:
- extract it from `Dashboard.twbx` (it is a zip: `Data/DATA230GroupProject/ecommerce_clean.csv`), or
- run `dataset.ipynb` through Part 4, which saves it and runs the pipeline.

## Dashboard — Streamlit: "Delivery and Ratings Analytics"
1. Overview: KPIs, rating by delivery outcome, monthly delay rate vs rating, 3-step story
2. Can we predict delays? Metrics, ROC curves, lift by risk decile, delay-rate range per feature, confusion matrix
3. What drives ratings? Model comparison, permutation importance, linear coefficients, partial dependence (selectable), actual vs predicted, residuals (filterable)
4. What-if simulator: change order details, see the predicted rating and how much a delay would cost