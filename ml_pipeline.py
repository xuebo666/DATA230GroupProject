"""
ML pipeline for the final presentation.

  1. Delay classifier (checkout-time features only)  -> honest null result
  2. Customer-rating regressor (satisfaction drivers) -> explainable model + what-if
  3. Customer segmentation (K-Means clustering)       -> actionable customer groups

"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, mean_absolute_error, precision_score,
    r2_score, recall_score, roc_auc_score, roc_curve, silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
MODELS = ROOT / "models"
SEED = 42

DATA_CANDIDATES = [ROOT / "data" / "ecommerce_clean.csv", ROOT / "ecommerce_clean.csv"]

# Features known when the order is placed (same leakage rules as the notebook).
# Amounts are used as-is: every currency has a median order of about 1,000, so values are comparable.
CHECKOUT_CAT = [
    "shipping_method", "warehouse", "customer_country", "region", "order_month_name",
    "order_weekday", "payment_method", "gender", "customer_segment", "sales_channel",
    "marketing_channel",
]
CHECKOUT_NUM = [
    "estimated_delivery_days", "shipping_cost", "order_hour", "is_weekend", "quantity",
    "gross_sales", "discount_pct", "customer_age", "has_coupon", "has_campaign",
    "loyalty_points_earned", "loyalty_points_redeemed",
]

# Satisfaction model: checkout features + what happened during delivery.
RATING_CAT = ["delivery_status", "customer_segment", "shipping_method", "sales_channel",
              "region", "payment_method", "marketing_channel", "gender"]
RATING_NUM = ["delay_gap_days", "estimated_delivery_days", "discount_pct", "gross_sales",
              "quantity", "shipping_cost", "customer_age", "order_hour", "has_coupon"]

CLUSTER_FEATURES = ["orders", "avg_order_value", "total_net_sales", "avg_discount_pct",
                    "return_rate", "cancel_rate", "delay_rate", "avg_rating", "recency_days"]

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
}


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


# 1. delay model
def run_delay_model(model_df: pd.DataFrame) -> dict:
    X = model_df[CHECKOUT_CAT + CHECKOUT_NUM]
    y = model_df["Delayed_Flag"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CHECKOUT_CAT),
        ("num", StandardScaler(), CHECKOUT_NUM),
    ])
    hgb_prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CHECKOUT_CAT),
        ("num", "passthrough", CHECKOUT_NUM),
    ])
    models = {
        "Logistic Regression": Pipeline([("prep", prep), ("model", LogisticRegression(
            max_iter=2000, class_weight="balanced"))]),
        "Gradient Boosting": Pipeline([("prep", hgb_prep), ("model", HistGradientBoostingClassifier(
            categorical_features=list(range(len(CHECKOUT_CAT))), class_weight="balanced",
            max_iter=200, random_state=SEED))]),
    }

    rows, roc_rows, probs = [], [], {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        probs[name] = p
        pred = (p >= 0.5).astype(int)
        rows.append({"Model": name, "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred, zero_division=0),
                     "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred),
                     "ROC-AUC": roc_auc_score(y_te, p)})
        fpr, tpr, _ = roc_curve(y_te, p)
        idx = np.linspace(0, len(fpr) - 1, min(200, len(fpr))).astype(int)
        roc_rows.append(pd.DataFrame({"Model": name, "FPR": fpr[idx], "TPR": tpr[idx]}))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "delay_metrics.csv", index=False)
    pd.concat(roc_rows).to_csv(OUT / "delay_roc.csv", index=False)

    # Lift by risk decile: a useful model would put far more delays in the top decile.
    best = metrics.sort_values("ROC-AUC", ascending=False).iloc[0]["Model"]
    dec = pd.DataFrame({"risk": probs[best], "delayed": y_te.values})
    dec["Risk decile"] = pd.qcut(dec["risk"].rank(method="first"), 10, labels=range(1, 11)).astype(int)
    lift = dec.groupby("Risk decile").agg(Orders=("delayed", "size"),
                                          Delay_rate=("delayed", "mean")).reset_index()
    lift["Delay_rate"] *= 100
    lift.to_csv(OUT / "delay_lift.csv", index=False)

    cm = confusion_matrix(y_te, (probs[best] >= 0.5).astype(int))
    pd.DataFrame(cm, index=["Actual On Time/Early", "Actual Delayed"],
                 columns=["Predicted On Time/Early", "Predicted Delayed"]).to_csv(
        OUT / "delay_confusion.csv")

    # Spread of delay rate across every checkout feature (shows why AUC ~ 0.5)
    spread = []
    for f in CHECKOUT_CAT + ["is_weekend", "has_coupon", "has_campaign"]:
        r = model_df.groupby(f)["Delayed_Flag"].mean() * 100
        spread.append({"Feature": FEATURE_LABELS.get(f, f), "Min rate": r.min(),
                       "Max rate": r.max(), "Spread (pp)": r.max() - r.min()})
    pd.DataFrame(spread).sort_values("Spread (pp)").to_csv(OUT / "delay_feature_spread.csv",
                                                            index=False)
    return {"best": best, "auc": float(metrics["ROC-AUC"].max()),
            "base_rate": float(y.mean()), "n_test": int(len(y_te))}


#  2. rating model
def run_rating_model(model_df: pd.DataFrame) -> dict:
    d = model_df.dropna(subset=["customer_rating"]).copy()
    feats = RATING_CAT + RATING_NUM
    X, y = d[feats], d["customer_rating"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)

    hgb = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), RATING_CAT),
            ("num", "passthrough", RATING_NUM)])),
        ("model", HistGradientBoostingRegressor(categorical_features=list(range(len(RATING_CAT))),
                                                max_iter=300, learning_rate=0.08,
                                                random_state=SEED)),
    ])
    lin = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), RATING_CAT),
                                    ("num", StandardScaler(), RATING_NUM)])),
        ("model", LinearRegression()),
    ])
    base = DummyRegressor(strategy="mean")

    rows = []
    for name, m in [("Baseline (average rating)", base), ("Linear Regression", lin),
                    ("Gradient Boosting", hgb)]:
        m.fit(X_tr, y_tr)
        p = m.predict(X_te)
        rows.append({"Model": name, "R2": r2_score(y_te, p), "MAE": mean_absolute_error(y_te, p),
                     "RMSE": float(np.sqrt(np.mean((y_te - p) ** 2)))})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "rating_metrics.csv", index=False)

    pred = hgb.predict(X_te)
    test = X_te.copy()
    test["actual_rating"] = y_te.values
    test["predicted_rating"] = pred
    test["residual"] = test["actual_rating"] - test["predicted_rating"]
    test.sample(min(8000, len(test)), random_state=SEED).to_csv(OUT / "rating_predictions.csv",
                                                                 index=False)

    # Permutation importance (drop in R2 when a feature is shuffled)
    sample = X_te.sample(min(8000, len(X_te)), random_state=SEED)
    perm = permutation_importance(hgb, sample, y_te.loc[sample.index], scoring="r2",
                                  n_repeats=5, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"Feature": [FEATURE_LABELS.get(f, f) for f in feats], "Raw": feats,
                        "Importance": perm.importances_mean, "Std": perm.importances_std})
    imp.sort_values("Importance", ascending=False).to_csv(OUT / "rating_importance.csv", index=False)

    # Linear coefficients (direction of effect, standardized numerics)
    names = [n.split("__", 1)[1] for n in lin.named_steps["prep"].get_feature_names_out()]
    coefs = pd.DataFrame({"Term": names, "Coefficient": lin.named_steps["model"].coef_})
    coefs["Abs"] = coefs["Coefficient"].abs()
    coefs.sort_values("Abs", ascending=False).head(20).drop(columns="Abs").to_csv(
        OUT / "rating_coefficients.csv", index=False)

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
                tmp["delay_gap_days"] = {"Early": -1, "On Time": 0, "Delayed": 2}[v]
            pdp_rows.append({"Feature": f, "Value": str(v), "Order": len(pdp_rows),
                             "Predicted rating": float(hgb.predict(tmp).mean())})
    pd.DataFrame(pdp_rows).to_csv(OUT / "rating_pdp.csv", index=False)

    # Defaults/choices for the dashboards' what-if simulator
    choices = {c: sorted(d[c].dropna().unique().tolist()) for c in RATING_CAT}
    defaults = {c: d[c].mode()[0] for c in RATING_CAT}
    defaults.update({c: float(d[c].median()) for c in RATING_NUM})
    ranges = {c: [float(d[c].quantile(0.01)), float(d[c].quantile(0.99))] for c in RATING_NUM}
    joblib.dump({"model": hgb, "features": feats, "cat": RATING_CAT, "num": RATING_NUM,
                 "choices": choices, "defaults": defaults, "ranges": ranges},
                MODELS / "rating_model.joblib")

    by_status = d.groupby("delivery_status")["customer_rating"].mean()
    return {"r2": float(metrics.set_index("Model").loc["Gradient Boosting", "R2"]),
            "mae": float(metrics.set_index("Model").loc["Gradient Boosting", "MAE"]),
            "rating_by_status": by_status.round(3).to_dict(),
            "top_driver": imp.sort_values("Importance", ascending=False).iloc[0]["Feature"]}


#  3. customer clusters
def build_customer_table(df: pd.DataFrame) -> pd.DataFrame:
    ref = df["order_datetime"].max()
    comp = df[df["order_status"] == "Completed"]
    g = df.groupby("customer_id")
    cust = pd.DataFrame({
        "orders": g["order_id"].count(),
        "return_rate": g["order_status"].apply(lambda s: (s == "Returned").mean()),
        "cancel_rate": g["order_status"].apply(lambda s: (s == "Cancelled").mean()),
        "recency_days": (ref - g["order_datetime"].max()).dt.days,
        "customer_segment": g["customer_segment"].first(),
        "customer_country": g["customer_country"].first(),
        "region": g["region"].first(),
        "customer_age": g["customer_age"].first(),
    })
    gc = comp.groupby("customer_id")
    cust["total_net_sales"] = gc["net_sales"].sum()
    cust["avg_order_value"] = gc["gross_sales"].mean()
    cust["avg_discount_pct"] = gc["discount_pct"].mean()
    cust["delay_rate"] = gc["delivery_status"].apply(lambda s: (s == "Delayed").mean())
    cust["avg_rating"] = gc["customer_rating"].mean()
    cust["total_profit"] = gc["profit"].sum()
    cust = cust.dropna(subset=["avg_order_value"])  # need at least one completed order
    cust["avg_rating"] = cust["avg_rating"].fillna(cust["avg_rating"].median())
    return cust.reset_index()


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
    Xs = StandardScaler().fit_transform(cust[CLUSTER_FEATURES])

    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xs), size=min(8000, len(Xs)), replace=False)
    sel = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        sel.append({"k": k, "Inertia": km.inertia_,
                    "Silhouette": silhouette_score(Xs[idx], km.labels_[idx])})
    sel = pd.DataFrame(sel)
    sel.to_csv(OUT / "cluster_selection.csv", index=False)
    # Business-usable range: pick the best silhouette among 4-6 segments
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
    return {"k": k, "silhouette": float(sel.set_index("k").loc[k, "Silhouette"]),
            "names": list(names.values()), "n_customers": int(len(cust)),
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
               "date_max": str(df["order_datetime"].max().date())}
    print("1/3 Delay classifier ...")
    summary["delay"] = run_delay_model(model_df)
    print("   ", summary["delay"])
    print("2/3 Rating regressor ...")
    summary["rating"] = run_rating_model(model_df)
    print("   ", summary["rating"])
    print("3/3 Customer clustering ...")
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
