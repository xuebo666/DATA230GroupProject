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
| ≥ 6 ML visuals, feature importance, explainability | `streamlit_app.py` (5 pages, each with a slider or selector) |
| Interactive dashboard, (Tableau = mid-presentation) | `streamlit_app.py` (Streamlit) |

### ML results
All splits and cross-validation are **grouped by customer** (no customer in both train and test).

| Model | Type | Result | Takeaway |
|---|---|---|---|
| Delay classifier (Logistic Regression, Random Forest, Gradient Boosting; same 24 checkout features) | Classification | Best ROC-AUC 0.502 (Gradient Boosting; 95% CI 0.491–0.513); 5-fold CV 0.492–0.499 across the three models; permutation test p = 1.0; 0 of 24 features significant after Bonferroni (max Cramér's V 0.012) | Delays can't be predicted at checkout. Under the cost scenario, acting on the model saves $0.00 per order vs. doing nothing |
| Rating model (tuned Gradient Boosting vs Linear vs status-only vs baseline) | Regression | R² 0.217, MAE 0.34 stars; CV R² 0.218 ± 0.002; 2025 time holdout R² 0.217 | Delivery status alone already gives R² 0.18. Being late costs ~0.5 stars, and *how* late does not matter (+0.003 stars per extra day). VIP customers lose slightly more (0.53 stars) |
| Disappointment classifier (rating < 3.5, 31% of orders) | Classification | ROC-AUC 0.58 at checkout → 0.71 after delivery | The 20% of orders with the highest risk after delivery are 63% disappointed (2× the base rate): a usable list of customers for service recovery |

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
1. Overview: KPIs, rating by delivery outcome (segment selector), monthly delay rate vs rating (year slider)
2. Can we predict delays? AUC, permutation test and Bonferroni tiles, ROC curve, delay rate by risk decile, cost per order (threshold slider)
3. What drives ratings? R² and MAE vs baseline, permutation importance (number-of-features slider), partial dependence (feature selector)
4. Who should we contact? Checkout vs after-delivery toggle, "contact the riskiest X%" slider, disappointed rate by risk decile
5. What-if simulator: days late, segment, order value and discount controls; predicted-rating gauge and rating for each delivery day
