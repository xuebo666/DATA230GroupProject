"""
ML pipeline for the final presentation.

  1. Delay classifier (checkout-time features only)   -> null result, backed by statistical tests
  2. Customer-rating regressor (satisfaction drivers)  -> explainable model + what-if
  3. Disappointment classifier (rating < 3.5)          -> who to contact, at checkout vs after delivery
  4. Customer segmentation (K-Means clustering)        -> actionable customer groups

Validation rules used everywhere:
  * Train/test splits and cross-validation are grouped by customer_id, so no customer appears in both
    the training and the test data (customers place ~4.6 orders each).
  * Results are reported as cross-validation mean +/- std, not just one split.
  * The rating models are also checked on a time holdout (train 2021-2024, test 2025).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, average_precision_score, brier_score_loss,
    confusion_matrix, f1_score, get_scorer, mean_absolute_error, precision_recall_curve,
    precision_score, r2_score, recall_score, roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, RandomizedSearchCV, cross_validate, permutation_test_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
SEED = 42
N_JOBS = -1

DATA_CANDIDATES = [ROOT / "data" / "ecommerce_clean.csv", ROOT / "ecommerce_clean.csv"]

# Statistical-test settings
N_PERMUTATIONS = 30      # label-shuffling refits for the delay permutation test
N_BOOTSTRAP = 1000       # resamples for the test-set AUC confidence interval

# Business-cost scenario for the delay threshold (illustrative, per order, in dollars).
COST_MISSED_DELAY = 10.0   # expected lost future margin when a delay reaches the customer unhandled
COST_INTERVENTION = 2.0    # proactive action on a flagged order (upgrade, notice, coupon)
INTERVENTION_SAVES = 0.5   # share of the delay damage avoided when the order was flagged

DISAPPOINTED_BELOW = 3.5   # rating < 3.5 = not "Positive" in review_sentiment
PRIOR_ORDERS = 5           # pseudo-orders for shrinking per-customer rates (empirical Bayes)

# The 24 features known when the order is placed (same list and leakage rules as dataset.ipynb).
# Amounts are used as-is: every currency has a median order of about 1,000, so values are comparable.
CHECKOUT_CAT = [
    "shipping_method", "warehouse", "customer_country", "region", "order_month_name",
    "order_weekday", "payment_method", "gender", "customer_segment", "sales_channel",
    "marketing_channel",
]
CHECKOUT_NUM = [
    "estimated_delivery_days", "shipping_cost", "order_hour", "is_weekend", "quantity",
    "gross_sales", "discount_pct", "profit_margin_percentage", "customer_age", "has_coupon",
    "has_campaign", "loyalty_points_earned", "loyalty_points_redeemed",
]

# Satisfaction model: checkout features + what happened during delivery.
RATING_CAT = ["delivery_status", "customer_segment", "shipping_method", "sales_channel",
              "region", "payment_method", "marketing_channel", "gender"]
RATING_NUM = ["delay_gap_days", "estimated_delivery_days", "discount_pct", "gross_sales",
              "quantity", "shipping_cost", "customer_age", "order_hour", "has_coupon"]

# delivery_status is fully determined by the sign of delay_gap_days, so the two are measured
# together; shuffling only one of them would understate their importance.
DELIVERY_GROUP = ["delivery_status", "delay_gap_days"]

CLUSTER_FEATURES = ["orders", "avg_order_value", "total_net_sales", "avg_discount_pct",
                    "return_rate", "cancel_rate", "delay_rate", "avg_rating", "recency_days"]
LOG_FEATURES = ["orders", "avg_order_value", "total_net_sales"]  # skewed: log before scaling

FEATURE_LABELS = {
    "delivery_status": "Delivery status", "delay_gap_days": "Days late vs. promise",
    "customer_segment": "Customer segment", "discount_pct": "Discount %",
    "gross_sales": "Order value", "quantity": "Quantity", "shipping_cost": "Shipping cost",
    "customer_age": "Customer age", "order_hour": "Order hour", "has_coupon": "Used coupon",
    "estimated_delivery_days": "Promised delivery days", "shipping_method": "Shipping method",
    "sales_channel": "Sales channel", "region": "Region", "payment_method": "Payment method",
    "marketing_channel": "Marketing channel", "gender": "Gender", "warehouse": "Warehouse",
    "customer_country": "Country", "order_month_name": "Order month",
    "order_weekday": "Order weekday", "is_weekend": "Weekend order", "has_campaign": "Campaign",
    "loyalty_points_earned": "Loyalty pts earned", "loyalty_points_redeemed": "Loyalty pts redeemed",
    "profit_margin_percentage": "Profit margin %",
}
DELIVERY_LABEL = "Delivery outcome (status + days late)"


#  data
def load_data(path: str | Path | None = None) -> pd.DataFrame:
    if path is None:
        path = next((p for p in DATA_CANDIDATES if p.exists()), None)
        if path is None:
            raise FileNotFoundError(
                "ecommerce_clean.csv not found. Put it in ./data/ (it is inside Dashboard.twbx, "
                "or run df_clean.to_csv('data/ecommerce_clean.csv', index=False) in dataset.ipynb)."
            )
    df = pd.read_csv(path)
    df["order_datetime"] = pd.to_datetime(df["order_datetime"], errors="coerce")
    df["is_weekend"] = df["is_weekend"].astype(int)
    df["has_coupon"] = (df["coupon_code"].fillna("No Coupon") != "No Coupon").astype(int)
    df["has_campaign"] = (~df["campaign_name"].fillna("No Campaign")
                          .isin(["No Campaign", "Default_Campaign"])).astype(int)
    gross = df["gross_sales"].where(df["gross_sales"] > 0)
    df["discount_pct"] = (df["discount_amount"] / gross * 100).fillna(0)
    df["delay_gap_days"] = df["delivery_days"] - df["estimated_delivery_days"]
    return df


def completed_orders(df: pd.DataFrame) -> pd.DataFrame:
    m = df[(df["order_status"] == "Completed")
           & df["delivery_status"].isin(["On Time", "Early", "Delayed"])].copy()
    m["Delayed_Flag"] = (m["delivery_status"] == "Delayed").astype(int)
    return m


def data_quality(model_df: pd.DataFrame) -> dict:
    """Rows whose delivery_status disagrees with the sign of delay_gap_days."""
    gap = model_df["delay_gap_days"]
    st = model_df["delivery_status"]
    return {
        "early_with_zero_gap": int(((st == "Early") & (gap == 0)).sum()),
        "delayed_without_positive_gap": int(((st == "Delayed") & (gap <= 0)).sum()),
        "on_time_with_nonzero_gap": int(((st == "On Time") & (gap != 0)).sum()),
    }


#  shared helpers
def group_split(n_rows: int, groups: pd.Series, test_size: float = 0.2):
    """Train/test indices with every customer entirely on one side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    return next(gss.split(np.zeros(n_rows), groups=groups))


def group_folds(n_rows: int, groups: pd.Series, k: int = 5) -> list:
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=SEED)
                .split(np.zeros(n_rows), groups=groups))


def linear_prep(cat, num):
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                              ("num", StandardScaler(), num)])


def tree_prep(cat, num):
    return ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
        ("num", "passthrough", num)])


def classifiers(cat, num) -> dict:
    """Unweighted models, so predicted probabilities stay calibrated for thresholds and costs."""
    return {
        "Logistic Regression": Pipeline([("prep", linear_prep(cat, num)),
                                         ("model", LogisticRegression(max_iter=2000))]),
        "Gradient Boosting": Pipeline([("prep", tree_prep(cat, num)),
                                       ("model", HistGradientBoostingClassifier(
                                           categorical_features=list(range(len(cat))),
                                           max_iter=200, random_state=SEED))]),
    }


def classification_row(name, y, p, threshold) -> dict:
    pred = (p >= threshold).astype(int)
    return {"Model": name, "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0), "F1": f1_score(y, pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "Brier": brier_score_loss(y, p)}


def roc_frame(name, y, p) -> pd.DataFrame:
    fpr, tpr, _ = roc_curve(y, p)
    idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
    return pd.DataFrame({"Model": name, "FPR": fpr[idx], "TPR": tpr[idx]})


def pr_frame(name, y, p) -> pd.DataFrame:
    prec, rec, _ = precision_recall_curve(y, p)
    idx = np.linspace(0, len(prec) - 1, min(200, len(prec))).astype(int)
    return pd.DataFrame({"Model": name, "Recall": rec[idx], "Precision": prec[idx]})


def lift_table(y, p, col="Rate") -> pd.DataFrame:
    dec = pd.DataFrame({"risk": p, "y": np.asarray(y)})
    dec["Risk decile"] = pd.qcut(dec["risk"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    lift = dec.groupby("Risk decile").agg(Orders=("y", "size"), **{col: ("y", "mean")}).reset_index()
    lift[col] *= 100
    return lift


def bootstrap_auc_ci(y, p, n=N_BOOTSTRAP) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    y, p = np.asarray(y), np.asarray(p)
    aucs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            aucs.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def grouped_permutation_importance(model, X, y, groups: dict, scoring: str,
                                   n_repeats: int = 5) -> pd.DataFrame:
    """Permutation importance where each group of columns is shuffled together (same row order)."""
    scorer = get_scorer(scoring)
    rng = np.random.default_rng(SEED)
    base = scorer(model, X, y)
    rows = []
    for label, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            for c in cols:
                Xp[c] = X[c].to_numpy()[perm]
            drops.append(base - scorer(model, Xp, y))
        rows.append({"Feature": label, "Raw": "+".join(cols),
                     "Importance": float(np.mean(drops)), "Std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("Importance", ascending=False)


def feature_groups(feats: list[str]) -> dict:
    groups = {}
    if all(f in feats for f in DELIVERY_GROUP):
        groups[DELIVERY_LABEL] = DELIVERY_GROUP
    for f in feats:
        if f not in DELIVERY_GROUP or DELIVERY_LABEL not in groups:
            groups[FEATURE_LABELS.get(f, f)] = [f]
    return groups


# 1. delay model
def delay_classifiers() -> dict:
    """The three delay models from dataset.ipynb, all on the same 24 checkout features."""
    lr_gb = classifiers(CHECKOUT_CAT, CHECKOUT_NUM)
    rf = Pipeline([("prep", tree_prep(CHECKOUT_CAT, CHECKOUT_NUM)),
                   ("model", RandomForestClassifier(n_estimators=200, max_depth=12,
                                                    min_samples_leaf=20, n_jobs=N_JOBS,
                                                    random_state=SEED))])
    return {"Logistic Regression": lr_gb["Logistic Regression"], "Random Forest": rf,
            "Gradient Boosting": lr_gb["Gradient Boosting"]}


def delay_cost_curve(y, p) -> pd.DataFrame:
    """Expected cost per order for each threshold, plus the flag-nobody / flag-everyone policies."""
    y = np.asarray(y)
    rows = []
    for t in np.round(np.linspace(0.0, 1.0, 101), 2):
        flag = p >= t
        caught, missed = (flag & (y == 1)).sum(), (~flag & (y == 1)).sum()
        cost = (flag.sum() * COST_INTERVENTION + missed * COST_MISSED_DELAY
                + caught * COST_MISSED_DELAY * (1 - INTERVENTION_SAVES))
        rows.append({"Threshold": t, "Flagged %": flag.mean() * 100,
                     "Cost per order": cost / len(y)})
    return pd.DataFrame(rows)


def delay_feature_tests(model_df: pd.DataFrame) -> pd.DataFrame:
    """Delay-rate spread and chi-square test per feature (numerics binned into quintiles)."""
    n_tests = len(CHECKOUT_CAT) + len(CHECKOUT_NUM)
    rows = []
    for f in CHECKOUT_CAT + CHECKOUT_NUM:
        col = model_df[f]
        if f in CHECKOUT_NUM and col.nunique() > 5:
            col = pd.qcut(col, 5, duplicates="drop")
        tab = pd.crosstab(col, model_df["Delayed_Flag"])
        chi2, p, dof, _ = chi2_contingency(tab)
        r = tab[1] / tab.sum(axis=1) * 100
        rows.append({"Feature": FEATURE_LABELS.get(f, f), "Min rate": r.min(), "Max rate": r.max(),
                     "Spread (pp)": r.max() - r.min(), "Chi2": chi2, "p-value": p,
                     "p (Bonferroni)": min(1.0, p * n_tests),
                     "Cramer's V": float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))})
    return pd.DataFrame(rows).sort_values("Spread (pp)")


def run_delay_model(model_df: pd.DataFrame) -> dict:
    model_df = model_df.reset_index(drop=True)
    X = model_df[CHECKOUT_CAT + CHECKOUT_NUM]
    y = model_df["Delayed_Flag"]
    groups = model_df["customer_id"]
    base_rate = float(y.mean())
    tr, te = group_split(len(X), groups)
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]

    models = delay_classifiers()
    rows, roc_rows, pr_rows, probs = [], [], [], {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        probs[name] = p
        # Flag orders whose predicted risk is above the average risk (base rate)
        rows.append(classification_row(name, y_te, p, base_rate))
        roc_rows.append(roc_frame(name, y_te, p))
        pr_rows.append(pr_frame(name, y_te, p))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "delay_metrics.csv", index=False)
    pd.concat(roc_rows).to_csv(OUT / "delay_roc.csv", index=False)
    pd.concat(pr_rows).to_csv(OUT / "delay_pr.csv", index=False)

    best = metrics.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    lift_table(y_te, probs[best], "Delay_rate").to_csv(OUT / "delay_lift.csv", index=False)
    cm = confusion_matrix(y_te, (probs[best] >= base_rate).astype(int))
    pd.DataFrame(cm, index=["Actual On Time/Early", "Actual Delayed"],
                 columns=["Predicted On Time/Early", "Predicted Delayed"]).to_csv(
        OUT / "delay_confusion.csv")

    # Cross-validated AUC (grouped by customer) for all three models
    folds = group_folds(len(X), groups)
    cv_rows = []
    for name, pipe in models.items():
        s = cross_validate(clone(pipe), X, y, cv=folds, scoring=["roc_auc", "average_precision"],
                           n_jobs=N_JOBS)
        cv_rows.append({"Model": name, "ROC-AUC mean": s["test_roc_auc"].mean(),
                        "ROC-AUC std": s["test_roc_auc"].std(),
                        "PR-AUC mean": s["test_average_precision"].mean(),
                        "PR-AUC std": s["test_average_precision"].std()})
    pd.DataFrame(cv_rows).to_csv(OUT / "delay_cv.csv", index=False)

    # Is AUC distinguishable from chance? (1) bootstrap CI on the test set, (2) permutation test.
    ci = bootstrap_auc_ci(y_te, probs[best])
    perm_folds = group_folds(len(X), groups, k=3)
    score, perm_scores, p_value = permutation_test_score(
        clone(models["Logistic Regression"]), X, y, cv=perm_folds, scoring="roc_auc",
        n_permutations=N_PERMUTATIONS, random_state=SEED, n_jobs=N_JOBS)
    pd.DataFrame({"Permuted AUC": perm_scores}).to_csv(OUT / "delay_permutation_null.csv",
                                                       index=False)

    # Business cost of acting on the model vs. simple policies
    cost = delay_cost_curve(y_te, probs[best])
    cost.to_csv(OUT / "delay_threshold_cost.csv", index=False)
    best_t = cost.loc[cost["Cost per order"].idxmin()]
    test_rate = float(y_te.mean())
    flag_none = test_rate * COST_MISSED_DELAY
    flag_all = COST_INTERVENTION + test_rate * COST_MISSED_DELAY * (1 - INTERVENTION_SAVES)

    tests = delay_feature_tests(model_df)
    tests.to_csv(OUT / "delay_feature_spread.csv", index=False)

    return {"best": best, "auc": float(metrics["ROC-AUC"].max()), "auc_ci95": ci,
            "cv_auc": {r["Model"]: [round(r["ROC-AUC mean"], 4), round(r["ROC-AUC std"], 4)]
                       for r in cv_rows},
            "permutation_test": {"model": "Logistic Regression", "auc": float(score),
                                 "null_mean": float(perm_scores.mean()), "p_value": float(p_value),
                                 "n_permutations": N_PERMUTATIONS},
            "features_significant_bonferroni": int((tests["p (Bonferroni)"] < 0.05).sum()),
            "max_cramers_v": float(tests["Cramer's V"].max()),
            "cost": {"best_threshold": float(best_t["Threshold"]),
                     "best_cost": float(best_t["Cost per order"]),
                     "flag_none": float(flag_none), "flag_all": float(flag_all),
                     "assumptions": {"missed_delay": COST_MISSED_DELAY,
                                     "intervention": COST_INTERVENTION,
                                     "saves": INTERVENTION_SAVES}},
            "base_rate": base_rate, "n_test": int(len(y_te))}


#  2. rating model
def rating_regressor_pipe(**params) -> Pipeline:
    return Pipeline([
        ("prep", tree_prep(RATING_CAT, RATING_NUM)),
        ("model", HistGradientBoostingRegressor(categorical_features=list(range(len(RATING_CAT))),
                                                random_state=SEED, **params)),
    ])


def tune_rating_model(X, y, groups) -> tuple[Pipeline, pd.DataFrame]:
    search = RandomizedSearchCV(
        rating_regressor_pipe(),
        {"model__learning_rate": [0.03, 0.05, 0.08, 0.12],
         "model__max_iter": [200, 400, 700],
         "model__max_leaf_nodes": [7, 15, 31, 63],
         "model__min_samples_leaf": [20, 50, 100, 200],
         "model__l2_regularization": [0.0, 0.1, 1.0]},
        n_iter=12, scoring="r2", cv=group_folds(len(X), groups, k=3), random_state=SEED,
        n_jobs=N_JOBS, refit=False)
    search.fit(X, y)
    res = pd.DataFrame(search.cv_results_)
    cols = [c for c in res.columns if c.startswith("param_")] + ["mean_test_score", "std_test_score"]
    res = res[cols].sort_values("mean_test_score", ascending=False)
    res.columns = [c.replace("param_model__", "") for c in res.columns]
    best = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
    return rating_regressor_pipe(**best), res


def run_rating_model(model_df: pd.DataFrame) -> dict:
    d = model_df.dropna(subset=["customer_rating"]).reset_index(drop=True)
    feats = RATING_CAT + RATING_NUM
    X, y, groups = d[feats], d["customer_rating"], d["customer_id"]
    tr, te = group_split(len(X), groups)
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]

    # Tune only on the training customers
    hgb, tuning = tune_rating_model(X_tr, y_tr, groups.iloc[tr])
    tuning.to_csv(OUT / "rating_tuning.csv", index=False)

    lin = Pipeline([("prep", linear_prep(RATING_CAT, RATING_NUM)), ("model", LinearRegression())])
    status_only = Pipeline([("prep", linear_prep(["delivery_status"], [])),
                            ("model", LinearRegression())])
    candidates = [("Baseline (average rating)", DummyRegressor(strategy="mean")),
                  ("Delivery status only", status_only),
                  ("Linear Regression", lin), ("Gradient Boosting", hgb)]

    rows = []
    for name, m in candidates:
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        rows.append({"Model": name, "R2": r2_score(y_te, p), "MAE": mean_absolute_error(y_te, p),
                     "RMSE": float(np.sqrt(np.mean((y_te - p) ** 2)))})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "rating_metrics.csv", index=False)

    # Robustness: grouped 5-fold CV, and a time holdout (train before 2025, test on 2025)
    folds = group_folds(len(X), groups)
    is_2025 = (d["order_datetime"].dt.year == 2025).to_numpy()
    cv_rows = []
    for name, m in candidates:
        s = cross_validate(clone(m), X, y, cv=folds, scoring=["r2", "neg_mean_absolute_error"],
                           n_jobs=N_JOBS)
        tm = clone(m).fit(X[~is_2025], y[~is_2025])
        pt = tm.predict(X[is_2025])
        cv_rows.append({"Model": name, "CV R2 mean": s["test_r2"].mean(), "CV R2 std": s["test_r2"].std(),
                        "CV MAE mean": -s["test_neg_mean_absolute_error"].mean(),
                        "Time holdout R2 (2025)": r2_score(y[is_2025], pt),
                        "Time holdout MAE (2025)": mean_absolute_error(y[is_2025], pt)})
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(OUT / "rating_cv.csv", index=False)

    pred = hgb.predict(X_te)
    test = X_te.copy()
    test["actual_rating"] = y_te.values
    test["predicted_rating"] = pred
    test["residual"] = test["actual_rating"] - test["predicted_rating"]
    test.sample(min(8000, len(test)), random_state=SEED).to_csv(OUT / "rating_predictions.csv",
                                                                 index=False)

    # Permutation importance with delivery status + days late shuffled together
    sample = X_te.sample(min(8000, len(X_te)), random_state=SEED)
    imp = grouped_permutation_importance(hgb, sample, y_te.loc[sample.index], feature_groups(feats),
                                         scoring="r2")
    imp.to_csv(OUT / "rating_importance.csv", index=False)

    # Linear coefficients (direction of effect, standardized numerics)
    names = [n.split("__", 1)[1] for n in lin.named_steps["prep"].get_feature_names_out()]
    coefs = pd.DataFrame({"Term": names, "Coefficient": lin.named_steps["model"].coef_})
    coefs["Abs"] = coefs["Coefficient"].abs()
    coefs.sort_values("Abs", ascending=False).head(20).drop(columns="Abs").to_csv(
        OUT / "rating_coefficients.csv", index=False)

    # Does *how* late matter? Observed rating by days late.
    sev = d.groupby(["delivery_status", "delay_gap_days"]).agg(
        Orders=("customer_rating", "size"), Avg_rating=("customer_rating", "mean")).reset_index()
    sev.to_csv(OUT / "rating_severity.csv", index=False)
    late = d[d["delivery_status"] == "Delayed"]
    severity_slope = float(np.polyfit(late["delay_gap_days"], late["customer_rating"], 1)[0])

    # Typical days-late value for each status, used whenever a status is set by hand
    status_gap = d.groupby("delivery_status")["delay_gap_days"].median().round().astype(int).to_dict()

    # Partial dependence (average predicted rating as one feature changes)
    pd_sample = X_te.sample(min(3000, len(X_te)), random_state=SEED)
    pdp_rows = []
    grids = {
        "delivery_status": ["Early", "On Time", "Delayed"],
        "customer_segment": sorted(d["customer_segment"].unique()),
        "delay_gap_days": list(range(int(d["delay_gap_days"].quantile(0.01)),
                                     int(d["delay_gap_days"].quantile(0.99)) + 1)),
        "discount_pct": list(np.linspace(0, d["discount_pct"].quantile(0.98), 15).round(1)),
    }
    for f, grid in grids.items():
        for v in grid:
            tmp = pd_sample.copy()
            tmp[f] = v
            if f == "delay_gap_days":  # keep delivery status consistent with the gap
                tmp["delivery_status"] = np.where(v > 0, "Delayed", np.where(v < 0, "Early", "On Time"))
            if f == "delivery_status":
                tmp["delay_gap_days"] = status_gap[v]
            pdp_rows.append({"Feature": f, "Value": str(v), "Order": len(pdp_rows),
                             "Predicted rating": float(hgb.predict(tmp).mean())})
    pd.DataFrame(pdp_rows).to_csv(OUT / "rating_pdp.csv", index=False)

    # Interaction: does a delay cost some customer segments more than others?
    inter = []
    for seg in sorted(d["customer_segment"].unique()):
        for stt in ["Early", "On Time", "Delayed"]:
            tmp = pd_sample.copy()
            tmp["customer_segment"], tmp["delivery_status"] = seg, stt
            tmp["delay_gap_days"] = status_gap[stt]
            obs = d[(d["customer_segment"] == seg) & (d["delivery_status"] == stt)]["customer_rating"]
            inter.append({"customer_segment": seg, "delivery_status": stt,
                          "Predicted rating": float(hgb.predict(tmp).mean()),
                          "Observed rating": float(obs.mean()), "Orders": int(len(obs))})
    inter = pd.DataFrame(inter)
    inter.to_csv(OUT / "rating_interaction.csv", index=False)
    wide = inter.pivot(index="customer_segment", columns="delivery_status", values="Predicted rating")
    delay_cost_by_segment = (wide["On Time"] - wide["Delayed"]).round(3).to_dict()

    # Defaults/choices for the dashboards' what-if simulator
    choices = {c: sorted(d[c].dropna().unique().tolist()) for c in RATING_CAT}
    defaults = {c: d[c].mode()[0] for c in RATING_CAT}
    defaults.update({c: float(d[c].median()) for c in RATING_NUM})
    ranges = {c: [float(d[c].quantile(0.01)), float(d[c].quantile(0.99))] for c in RATING_NUM}
    joblib.dump({"model": hgb, "features": feats, "cat": RATING_CAT, "num": RATING_NUM,
                 "choices": choices, "defaults": defaults, "ranges": ranges,
                 "status_gap": status_gap},
                MODELS / "rating_model.joblib")

    by_status = d.groupby("delivery_status")["customer_rating"].mean()
    m = metrics.set_index("Model")
    c = cv.set_index("Model")
    return {"r2": float(m.loc["Gradient Boosting", "R2"]),
            "mae": float(m.loc["Gradient Boosting", "MAE"]),
            "r2_status_only": float(m.loc["Delivery status only", "R2"]),
            "cv_r2": [round(float(c.loc["Gradient Boosting", "CV R2 mean"]), 4),
                      round(float(c.loc["Gradient Boosting", "CV R2 std"]), 4)],
            "time_holdout_r2": float(c.loc["Gradient Boosting", "Time holdout R2 (2025)"]),
            "best_params": tuning.iloc[0].drop(["mean_test_score", "std_test_score"]).to_dict(),
            "rating_by_status": by_status.round(3).to_dict(),
            "severity_slope_per_day_late": severity_slope,
            "delay_cost_by_segment": delay_cost_by_segment,
            "status_gap": status_gap,
            "top_driver": imp.iloc[0]["Feature"]}


#  3. disappointment classifier
def run_disappointment_model(model_df: pd.DataFrame) -> dict:
    """Predict a disappointing rating (< 3.5) with checkout-only vs. after-delivery information."""
    d = model_df.dropna(subset=["customer_rating"]).reset_index(drop=True)
    y = (d["customer_rating"] < DISAPPOINTED_BELOW).astype(int)
    groups = d["customer_id"]
    tr, te = group_split(len(d), groups)
    base_rate = float(y.mean())

    stages = {
        "At checkout": (CHECKOUT_CAT, CHECKOUT_NUM),
        "After delivery": (CHECKOUT_CAT + ["delivery_status"], CHECKOUT_NUM + ["delay_gap_days"]),
    }
    rows, roc_rows, pr_rows, fitted = [], [], [], {}
    for stage, (cat, num) in stages.items():
        X = d[cat + num]
        for name, pipe in classifiers(cat, num).items():
            label = f"{name} · {stage}"
            pipe.fit(X.iloc[tr], y.iloc[tr])
            p = pipe.predict_proba(X.iloc[te])[:, 1]
            fitted[label] = (pipe, X.iloc[te], p, cat + num)
            row = classification_row(label, y.iloc[te], p, base_rate)
            row.update({"Stage": stage, "Algorithm": name})
            rows.append(row)
            roc_rows.append(roc_frame(label, y.iloc[te], p))
            pr_rows.append(pr_frame(label, y.iloc[te], p))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "disappoint_metrics.csv", index=False)
    pd.concat(roc_rows).to_csv(OUT / "disappoint_roc.csv", index=False)
    pd.concat(pr_rows).to_csv(OUT / "disappoint_pr.csv", index=False)

    best_by_stage = metrics.sort_values("ROC-AUC", ascending=False).groupby("Stage").first()
    lifts = []
    for stage, r in best_by_stage.iterrows():
        lt = lift_table(y.iloc[te], fitted[r["Model"]][2], "Disappointed_rate")
        lt["Stage"] = stage
        lifts.append(lt)
    lifts = pd.concat(lifts)
    lifts.to_csv(OUT / "disappoint_lift.csv", index=False)

    best_after = best_by_stage.loc["After delivery", "Model"]
    pipe, X_te, _, feats = fitted[best_after]
    sample = X_te.sample(min(8000, len(X_te)), random_state=SEED)
    imp = grouped_permutation_importance(pipe, sample, y.iloc[te].loc[sample.index],
                                         feature_groups(feats), scoring="roc_auc")
    imp.to_csv(OUT / "disappoint_importance.csv", index=False)

    top = lifts[(lifts["Stage"] == "After delivery") & (lifts["Risk decile"] >= 9)]
    return {"threshold": DISAPPOINTED_BELOW, "base_rate": base_rate,
            "auc": {s: float(r["ROC-AUC"]) for s, r in best_by_stage.iterrows()},
            "pr_auc": {s: float(r["PR-AUC"]) for s, r in best_by_stage.iterrows()},
            "best_model": best_by_stage["Model"].to_dict(),
            "top20pct_disappointed_rate": float(np.average(top["Disappointed_rate"],
                                                           weights=top["Orders"])),
            "top_driver": imp.iloc[0]["Feature"]}


#  4. customer clusters
def shrink(rate: pd.Series, n: pd.Series, prior: float, m: float = PRIOR_ORDERS) -> pd.Series:
    """Empirical-Bayes style shrinkage: customers with few orders are pulled toward the average."""
    return (rate * n + prior * m) / (n + m)


def build_customer_table(df: pd.DataFrame) -> pd.DataFrame:
    ref = df["order_datetime"].max()
    comp = df[df["order_status"] == "Completed"]
    g = df.groupby("customer_id")
    cust = pd.DataFrame({
        "orders": g["order_id"].count(),
        "raw_return_rate": g["order_status"].apply(lambda s: (s == "Returned").mean()),
        "raw_cancel_rate": g["order_status"].apply(lambda s: (s == "Cancelled").mean()),
        "recency_days": (ref - g["order_datetime"].max()).dt.days,
        "customer_segment": g["customer_segment"].first(),
        "customer_country": g["customer_country"].first(),
        "region": g["region"].first(),
        "customer_age": g["customer_age"].first(),
    })
    gc = comp.groupby("customer_id")
    cust["completed_orders"] = gc["order_id"].count()
    cust["total_net_sales"] = gc["net_sales"].sum()
    cust["avg_order_value"] = gc["gross_sales"].mean()
    cust["avg_discount_pct"] = gc["discount_pct"].mean()
    cust["raw_delay_rate"] = gc["delivery_status"].apply(lambda s: (s == "Delayed").mean())
    cust["raw_avg_rating"] = gc["customer_rating"].mean()
    cust["rated_orders"] = gc["customer_rating"].count()
    cust["total_profit"] = gc["profit"].sum()
    cust = cust.dropna(subset=["avg_order_value"])  # need at least one completed order

    # Rates from 1-5 orders are very noisy; shrink them toward the overall average.
    all_status = df["order_status"]
    cust["return_rate"] = shrink(cust["raw_return_rate"], cust["orders"],
                                 (all_status == "Returned").mean())
    cust["cancel_rate"] = shrink(cust["raw_cancel_rate"], cust["orders"],
                                 (all_status == "Cancelled").mean())
    cust["delay_rate"] = shrink(cust["raw_delay_rate"], cust["completed_orders"],
                                (comp["delivery_status"] == "Delayed").mean())
    cust["avg_rating"] = shrink(cust["raw_avg_rating"].fillna(comp["customer_rating"].mean()),
                                cust["rated_orders"], comp["customer_rating"].mean())
    return cust.reset_index()


def cluster_matrix(cust: pd.DataFrame) -> np.ndarray:
    X = cust[CLUSTER_FEATURES].copy()
    for f in LOG_FEATURES:
        X[f] = np.log1p(X[f].clip(lower=0))
    return StandardScaler().fit_transform(X)


def cluster_stability(Xs: np.ndarray, k: int, n_boot: int = 10) -> tuple[float, float]:
    """Refit on 80% subsamples and compare labels with the full fit (adjusted Rand index)."""
    ref = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs).labels_
    rng = np.random.default_rng(SEED)
    aris = []
    for b in range(n_boot):
        idx = rng.choice(len(Xs), size=int(0.8 * len(Xs)), replace=False)
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED + b + 1).fit(Xs[idx])
        aris.append(adjusted_rand_score(ref, km.predict(Xs)))
    return float(np.mean(aris)), float(np.std(aris))


def name_clusters(profile: pd.DataFrame) -> dict:
    """Give each cluster a short business name from its standout traits (z-scores)."""
    z = (profile - profile.mean()) / profile.std(ddof=0)
    names, used = {}, set()
    rules = [  # (feature, direction, name)
        ("total_net_sales", 1, "High-Value Loyalists"), ("return_rate", 1, "Frequent Returners"),
        ("cancel_rate", 1, "Frequent Cancellers"), ("delay_rate", 1, "Delay-Hit & Unhappy"),
        ("recency_days", 1, "Lapsing Customers"), ("avg_discount_pct", 1, "Discount Seekers"),
        ("orders", -1, "Occasional Buyers"), ("avg_rating", 1, "Happy Regulars"),
    ]
    for c in z.index:
        best = max(rules, key=lambda r: z.loc[c, r[0]] * r[1])
        name = best[2]
        if name in used:
            name = f"{name} ({c})"
        used.add(name)
        names[c] = name
    return names


def run_clustering(df: pd.DataFrame) -> dict:
    cust = build_customer_table(df)
    Xs = cluster_matrix(cust)

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xs), size=min(8000, len(Xs)), replace=False)
    sel = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        row = {"k": k, "Inertia": km.inertia_,
               "Silhouette": silhouette_score(Xs[idx], km.labels_[idx])}
        if 4 <= k <= 6:
            row["Stability ARI mean"], row["Stability ARI std"] = cluster_stability(Xs, k)
        sel.append(row)
    sel = pd.DataFrame(sel)
    sel.to_csv(OUT / "cluster_selection.csv", index=False)
    # Business-usable range: best silhouette among 4-6 segments
    k = int(sel[sel["k"].between(4, 6)].sort_values("Silhouette", ascending=False).iloc[0]["k"])

    km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(Xs)
    cust["cluster_id"] = km.labels_
    profile = cust.groupby("cluster_id")[CLUSTER_FEATURES].mean()
    names = name_clusters(profile)
    cust["cluster"] = cust["cluster_id"].map(names)

    pca = PCA(n_components=2, random_state=SEED).fit(Xs)
    pcs = pca.transform(Xs)
    cust["PC1"], cust["PC2"] = pcs[:, 0], pcs[:, 1]
    cust.to_csv(OUT / "customer_clusters.csv", index=False)

    prof = cust.groupby("cluster").agg(
        Customers=("customer_id", "count"), **{f: (f, "mean") for f in CLUSTER_FEATURES},
        total_profit=("total_profit", "sum"), revenue=("total_net_sales", "sum")).reset_index()
    prof["Share of customers %"] = prof["Customers"] / prof["Customers"].sum() * 100
    prof["Share of revenue %"] = prof["revenue"] / prof["revenue"].sum() * 100
    prof.to_csv(OUT / "cluster_profiles.csv", index=False)

    zprof = (profile - profile.mean()) / profile.std(ddof=0)
    zprof.index = zprof.index.map(names)
    zprof.to_csv(OUT / "cluster_zscores.csv")

    loadings = pd.DataFrame(pca.components_.T, index=CLUSTER_FEATURES, columns=["PC1", "PC2"])
    loadings.to_csv(OUT / "cluster_pca_loadings.csv")
    s = sel.set_index("k").loc[k]
    return {"k": k, "silhouette": float(s["Silhouette"]),
            "stability_ari": [round(float(s["Stability ARI mean"]), 3),
                              round(float(s["Stability ARI std"]), 3)],
            "names": list(names.values()), "n_customers": int(len(cust)),
            "revenue_share": prof.set_index("cluster")["Share of revenue %"].round(1).to_dict(),
            "customer_share": prof.set_index("cluster")["Share of customers %"].round(1).to_dict(),
            "pca_var": pca.explained_variance_ratio_.round(3).tolist()}


# main
def main(path: str | None = None) -> dict:
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    df = load_data(path)
    model_df = completed_orders(df)
    print(f"Loaded {len(df):,} orders; {len(model_df):,} completed with delivery outcome.")

    summary = {"n_orders": int(len(df)), "n_completed": int(len(model_df)),
               "n_customers": int(df["customer_id"].nunique()),
               "date_min": str(df["order_datetime"].min().date()),
               "date_max": str(df["order_datetime"].max().date()),
               "data_quality": data_quality(model_df),
               "validation": "train/test split and CV grouped by customer_id"}
    print("1/4 Delay classifier ...")
    summary["delay"] = run_delay_model(model_df)
    print("   ", summary["delay"])
    print("2/4 Rating regressor ...")
    summary["rating"] = run_rating_model(model_df)
    print("   ", summary["rating"])
    print("3/4 Disappointment classifier ...")
    summary["disappointment"] = run_disappointment_model(model_df)
    print("   ", summary["disappointment"])
    print("4/4 Customer clustering ...")
    summary["clusters"] = run_clustering(df)
    print("   ", summary["clusters"])

    # Monthly KPIs for context charts
    monthly = model_df.assign(month=model_df["order_datetime"].dt.to_period("M").dt.to_timestamp()) \
        .groupby("month").agg(Orders=("order_id", "count"), Delay_rate=("Delayed_Flag", "mean"),
                              Avg_rating=("customer_rating", "mean")).reset_index()
    monthly["Delay_rate"] *= 100
    monthly.to_csv(OUT / "monthly_kpis.csv", index=False)

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Done. Results in {OUT}")
    return summary


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
