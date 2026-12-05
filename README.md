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
| ≥ 6 ML visuals, feature importance, explainability | `streamlit_app.py` (about 25 ML charts across 6 pages) |
| Interactive dashboard, (Tableau = mid-presentation) | `streamlit_app.py` (Streamlit) |

### ML results
All splits and cross-validation are **grouped by customer** (no customer in both train and test).

| Model | Type | Result | Takeaway |
|---|---|---|---|
| Delay classifier (Logistic Regression, Random Forest, Gradient Boosting; same 24 checkout features) | Classification | Best ROC-AUC 0.502 (Gradient Boosting; 95% CI 0.491–0.513); 5-fold CV 0.492–0.499 across the three models; permutation test p = 1.0; 0 of 24 features significant after Bonferroni (max Cramér's V 0.012) | Delays can't be predicted at checkout. Under the cost scenario, acting on the model saves $0.00 per order vs. doing nothing |
| Rating model (tuned Gradient Boosting vs Linear vs status-only vs baseline) | Regression | R² 0.217, MAE 0.34 stars; CV R² 0.218 ± 0.002; 2025 time holdout R² 0.217 | Delivery status alone already gives R² 0.18. Being late costs ~0.5 stars, and *how* late does not matter (+0.003 stars per extra day). VIP customers lose slightly more (0.53 stars) |
| Disappointment classifier (rating < 3.5, 31% of orders) | Classification | ROC-AUC 0.58 at checkout → 0.71 after delivery | The 20% of orders with the highest risk after delivery are 63% disappointed (2× the base rate): a usable list of customers for service recovery |
| Customer segmentation (K-Means on log-scaled, shrunk rates; k=6) | Clustering | Silhouette 0.13; stability ARI 0.97 ± 0.01 over 80% subsamples | Clusters overlap but are very reproducible. High-Value Loyalists = 28% of customers, 39% of revenue. Delay-Hit & Unhappy (19% of customers, 23% of revenue) were unlucky, not a type of customer: target them for recovery. Dashboard page 5 |

Data quality: 511 orders are labelled "Early" but have a delay gap of 0 days (`summary.json → data_quality`).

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
1. Overview: KPIs, rating by delivery outcome, monthly delay rate vs rating, 4-step story
2. Can we predict delays? Significance tiles (AUC 95% CI, CV, permutation p, Bonferroni), metrics, ROC, lift by risk decile, delay-rate range + chi-square per feature, permutation null, cost per threshold, confusion matrix
3. What drives ratings? Model comparison (incl. status-only), CV and 2025-holdout table, grouped permutation importance, linear coefficients, partial dependence (selectable), rating by days late, delay penalty by segment, actual vs predicted, residuals (filterable)
4. Who will be disappointed? Checkout vs after-delivery ROC, lift by decile, feature importance, precision-recall
5. Customer segments: customer vs revenue share, z-score heatmap, PCA scatter, choosing k (silhouette + stability), profiles
6. What-if simulator: change order details, see the predicted rating and how much a delay would cost
