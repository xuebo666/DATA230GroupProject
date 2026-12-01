"""
Dashboard 1 (Streamlit) — Customer Satisfaction: Predict & Explain
Run:  streamlit run streamlit_app.py
Needs the outputs from:  python ml_pipeline.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
OUT, MODELS = ROOT / "outputs", ROOT / "models"

BLUE, RED, GREEN, GREY, AMBER = "#1f4e79", "#c0504d", "#2f7d32", "#8c959f", "#d98c00"
STATUS_COLORS = {"Early": GREEN, "On Time": BLUE, "Delayed": RED}
MODEL_COLORS = {"Baseline (average rating)": GREY, "Linear Regression": "#4f81bd",
                "Gradient Boosting": BLUE, "Logistic Regression": "#4f81bd"}

st.set_page_config(page_title="Delivery and Ratings Analytics", layout="wide")

if not (OUT / "summary.json").exists():
    st.error("ML outputs not found. Run `python ml_pipeline.py` first.")
    st.stop()


@st.cache_data
def load(name):
    return pd.read_csv(OUT / name)


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "rating_model.joblib")


S = json.loads((OUT / "summary.json").read_text())


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      font=dict(size=13), title_font=dict(size=16), legend_title_text="")
    return fig


# sidebar
st.sidebar.title("Delivery and Ratings")
page = st.sidebar.radio("Section", ["1 · Overview", "2 · Can we predict delays?",
                                     "3 · What drives ratings?", "4 · What-if simulator"])
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Data: Kaggle e-commerce sales & customer analytics · {S['n_orders']:,} orders · "
    f"{S['n_customers']:,} customers · {S['date_min']} → {S['date_max']}")
st.sidebar.caption("Models trained with scikit-learn on an 80/20 split; all charts use the held-out test set.")

#  1 OVERVIEW
if page.startswith("1"):
    st.title("Delivery and Ratings Analytics")
    st.markdown("**Project question:** *Can we spot orders that will disappoint customers, and what "
                "should the business do about it?*")
    rbs = S["rating"]["rating_by_status"]
    c = st.columns(5)
    c[0].metric("Completed orders", f"{S['n_completed']:,}")
    c[1].metric("Delay rate", f"{S['delay']['base_rate']:.1%}")
    c[2].metric("Delay model ROC-AUC", f"{S['delay']['auc']:.2f}", "≈ random (0.50)", delta_color="off", delta_arrow="off")
    c[3].metric("Rating model R²", f"{S['rating']['r2']:.2f}", f"MAE {S['rating']['mae']:.2f}★",
                delta_color="off", delta_arrow="off")
    c[4].metric("Stars lost when delayed", f"{rbs['On Time'] - rbs['Delayed']:.2f}★",
                "vs. on-time", delta_color="off", delta_arrow="off")

    left, right = st.columns([1, 1.4])
    with left:
        df = pd.DataFrame({"Delivery status": list(rbs), "Avg rating": list(rbs.values())})
        df = df.set_index("Delivery status").loc[["Early", "On Time", "Delayed"]].reset_index()
        fig = px.bar(df, x="Delivery status", y="Avg rating", color="Delivery status", text_auto=".2f",
                     color_discrete_map=STATUS_COLORS, title="Average rating by delivery outcome")
        fig.update_yaxes(range=[0, 5]).update_layout(showlegend=False)
        st.plotly_chart(style(fig), use_container_width=True)
    with right:
        m = load("monthly_kpis.csv")
        m["month"] = pd.to_datetime(m["month"])
        fig = go.Figure()
        fig.add_scatter(x=m["month"], y=m["Delay_rate"], name="Delay rate (%)", line=dict(color=RED))
        fig.add_scatter(x=m["month"], y=m["Avg_rating"], name="Avg rating", yaxis="y2",
                        line=dict(color=BLUE))
        fig.update_layout(title="Monthly delay rate vs. average rating",
                          yaxis=dict(title="Delay rate (%)", range=[0, 30]),
                          yaxis2=dict(title="Avg rating", overlaying="y", side="right", range=[3, 4]))
        st.plotly_chart(style(fig), use_container_width=True)

    st.subheader("Story in three steps")
    a, b, cc = st.columns(3)
    a.info("**1 · Delays hurt ratings.** Delayed orders average "
           f"**{rbs['Delayed']:.2f}★** vs **{rbs['On Time']:.2f}★** on time and **{rbs['Early']:.2f}★** early.")
    b.warning("**2 · Delays can't be predicted at checkout.** Two models score ROC-AUC ≈ 0.50 — the "
              "delay rate is ~15% for every shipping method, warehouse, country and channel.")
    cc.success("**3 · So act *after* shipping.** The rating model shows delivery status is the #1 driver; "
               "monitor shipments in transit and run service recovery as soon as an order runs late.")

# 2 DELAY MODEL
elif page.startswith("2"):
    st.title("Can we predict delays at checkout?")
    st.markdown("Classification: **Delayed (1) vs On Time/Early (0)** using 23 features known when the "
                "order is placed. Class weights balance the 15% minority class.")
    met = load("delay_metrics.csv")
    left, right = st.columns(2)
    with left:
        long = met.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", text_auto=".2f",
                     color_discrete_map=MODEL_COLORS, title="Test-set metrics (threshold 0.5)")
        fig.update_yaxes(range=[0, 1])
        st.plotly_chart(style(fig), use_container_width=True)
    with right:
        roc = load("delay_roc.csv")
        fig = px.line(roc, x="FPR", y="TPR", color="Model", color_discrete_map=MODEL_COLORS,
                      title="ROC curves — hugging the random-guess line")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(dash="dash", color=GREY))
        fig.update_xaxes(title="False positive rate").update_yaxes(title="True positive rate")
        st.plotly_chart(style(fig), use_container_width=True)

    left, right = st.columns(2)
    with left:
        lift = load("delay_lift.csv")
        fig = px.bar(lift, x="Risk decile", y="Delay_rate", text_auto=".1f",
                     title="Actual delay rate by predicted-risk decile (10 = riskiest)",
                     color_discrete_sequence=[BLUE])
        fig.add_hline(y=S["delay"]["base_rate"] * 100, line_dash="dash", line_color=RED,
                      annotation_text="overall rate")
        fig.update_yaxes(title="Delayed (%)", range=[0, 25]).update_xaxes(dtick=1)
        st.plotly_chart(style(fig), use_container_width=True)
    with right:
        sp = load("delay_feature_spread.csv")
        fig = go.Figure()
        for _, r in sp.iterrows():
            fig.add_scatter(x=[r["Min rate"], r["Max rate"]], y=[r["Feature"]] * 2, mode="lines+markers",
                            line=dict(color=BLUE, width=4), marker=dict(size=9), showlegend=False)
        fig.add_vline(x=S["delay"]["base_rate"] * 100, line_dash="dash", line_color=RED)
        fig.update_layout(title="Delay-rate range across categories of each feature")
        fig.update_xaxes(title="Delayed (%)", range=[10, 20])
        st.plotly_chart(style(fig, 420), use_container_width=True)

    cm = load("delay_confusion.csv").set_index(load("delay_confusion.csv").columns[0])
    with st.expander("Confusion matrix (best model)"):
        st.plotly_chart(style(px.imshow(cm, text_auto=",", color_continuous_scale="Blues"), 330),
                        use_container_width=True)
    st.error("**Interpretation:** every risk decile has the same ~15% delay rate and no feature moves the "
             "rate by more than ~1.5 points. Delays here are driven by events *after* checkout (carrier, "
             "weather, warehouse load) that the dataset does not record. **Decision:** don't build a "
             "checkout risk score — invest in in-transit tracking instead.")

# 3 RATING MODEL
elif page.startswith("3"):
    st.title("What drives customer ratings?")
    st.markdown("Regression on 113K completed orders: predict the **1–5★ rating** from order details "
                "plus the delivery outcome. Gradient boosting vs linear regression vs a naive average.")
    met = load("rating_metrics.csv")
    c = st.columns(3)
    for col, (_, r) in zip(c, met.iterrows()):
        col.metric(r["Model"], f"R² {max(r['R2'], 0):.3f}", f"MAE {r['MAE']:.3f}★", delta_color="off", delta_arrow="off")

    imp = load("rating_importance.csv").head(10).sort_values("Importance")
    pdp = load("rating_pdp.csv")
    left, right = st.columns(2)
    with left:
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", error_x="Std",
                     color_discrete_sequence=[BLUE],
                     title="Feature importance (drop in R² when shuffled)")
        st.plotly_chart(style(fig, 420), use_container_width=True)
    with right:
        coefs = load("rating_coefficients.csv").head(12).iloc[::-1]
        coefs["Term"] = coefs["Term"].str.replace("_", " ").str.replace("delivery status", "Delivery:") \
            .str.replace("customer segment", "Segment:").str.replace("marketing channel", "Marketing:")
        coefs["Effect"] = coefs["Coefficient"].map(lambda v: "Raises rating" if v > 0 else "Lowers rating")
        fig = px.bar(coefs, x="Coefficient", y="Term", orientation="h", color="Effect",
                     color_discrete_map={"Raises rating": GREEN, "Lowers rating": RED},
                     title="Linear model: direction of the 12 largest effects")
        st.plotly_chart(style(fig, 420), use_container_width=True)

    st.subheader("Explainability — partial dependence")
    st.caption("Average predicted rating when we set one feature to each value for 3,000 test orders and "
               "keep everything else as observed.")
    feat = st.selectbox("Feature", ["delivery_status", "delay_gap_days", "customer_segment", "discount_pct"],
                        format_func=lambda f: {"delivery_status": "Delivery status",
                                               "delay_gap_days": "Days late vs. promise",
                                               "customer_segment": "Customer segment",
                                               "discount_pct": "Discount %"}[f])
    sub = pdp[pdp["Feature"] == feat].sort_values("Order")
    if feat in ("delivery_status", "customer_segment"):
        fig = px.bar(sub, x="Value", y="Predicted rating", text_auto=".2f",
                     color="Value", color_discrete_map=STATUS_COLORS if feat == "delivery_status" else None)
        fig.update_yaxes(range=[3, 4.2]).update_layout(showlegend=False)
    else:
        sub = sub.assign(Value=sub["Value"].astype(float))
        fig = px.line(sub, x="Value", y="Predicted rating", markers=True, color_discrete_sequence=[BLUE])
    st.plotly_chart(style(fig, 340), use_container_width=True)

    pr = load("rating_predictions.csv")
    seg = st.multiselect("Filter test orders by delivery status", ["Early", "On Time", "Delayed"],
                         default=["Early", "On Time", "Delayed"])
    pr = pr[pr["delivery_status"].isin(seg)]
    left, right = st.columns(2)
    with left:
        fig = px.scatter(pr.sample(min(3000, len(pr)), random_state=1), x="predicted_rating",
                         y="actual_rating", color="delivery_status", opacity=0.45,
                         color_discrete_map=STATUS_COLORS, title="Actual vs predicted rating (test set)")
        fig.add_scatter(x=[2.5, 4.5], y=[2.5, 4.5], mode="lines", name="Perfect",
                        line=dict(dash="dash", color=GREY))
        st.plotly_chart(style(fig), use_container_width=True)
    with right:
        fig = px.histogram(pr, x="residual", color="delivery_status", nbins=60, barmode="overlay",
                           opacity=0.6, color_discrete_map=STATUS_COLORS,
                           title="Prediction errors (actual − predicted)")
        st.plotly_chart(style(fig), use_container_width=True)

    st.success("**Insight:** delivery status explains most of what the model can explain (R² drop 0.36 "
               "when shuffled — 10× the next feature). Being late costs ~0.5★ no matter *how* late. "
               "VIP and Premium customers rate higher; larger orders and heavier discounts matter little. "
               "R² ≈ 0.22 means personal taste still drives most rating variation, so use the model to "
               "rank risk, not to promise an exact score.")

# 4 WHAT-IF
else:
    st.title("What-if simulator")
    st.markdown("Change an order's details and see the **predicted rating** from the gradient-boosting "
                "model. Try switching *Delivery status* to see the impact of a delay.")
    M = load_model()
    ch, dft, rg = M["choices"], M["defaults"], M["ranges"]
    left, right = st.columns([1, 1.2])
    with left:
        vals = {}
        status_pick = st.radio("Delivery status", ["Early", "On Time", "Delayed"], index=1,
                               horizontal=True)
        gap_default = {"Early": -1, "On Time": 0, "Delayed": 2}[status_pick]
        vals["delay_gap_days"] = st.slider("Days late vs. promise", -3, 7, gap_default)
        vals["delivery_status"] = ("Delayed" if vals["delay_gap_days"] > 0
                                   else "Early" if vals["delay_gap_days"] < 0 else "On Time")
        vals["customer_segment"] = st.selectbox("Customer segment", ch["customer_segment"],
                                                index=ch["customer_segment"].index(dft["customer_segment"]))
        vals["gross_sales"] = st.slider("Order value", int(rg["gross_sales"][0]), int(rg["gross_sales"][1]),
                                        int(dft["gross_sales"]), step=50)
        vals["discount_pct"] = st.slider("Discount %", 0.0, float(round(rg["discount_pct"][1])),
                                         float(round(dft["discount_pct"])))
        with st.expander("More order details"):
            for c in ["shipping_method", "sales_channel", "region", "payment_method",
                      "marketing_channel", "gender"]:
                vals[c] = st.selectbox(c.replace("_", " ").title(), ch[c], index=ch[c].index(dft[c]))
            vals["quantity"] = st.slider("Quantity", 1, 20, int(dft["quantity"]))
            vals["customer_age"] = st.slider("Customer age", 18, 80, int(dft["customer_age"]))
            vals["estimated_delivery_days"] = st.slider("Promised delivery days", 1, 15,
                                                        int(dft["estimated_delivery_days"]))
    for c in M["features"]:
        vals.setdefault(c, dft[c])
    row = pd.DataFrame([vals])[M["features"]]
    pred = float(M["model"].predict(row)[0])

    # Same order under each delivery outcome
    alt = pd.concat([row] * 3, ignore_index=True)
    alt["delivery_status"] = ["Early", "On Time", "Delayed"]
    alt["delay_gap_days"] = [-1, 0, 2]
    alt_pred = M["model"].predict(alt)

    with right:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pred, number=dict(suffix=" ★", valueformat=".2f"),
            title=dict(text="Predicted rating"),
            gauge=dict(axis=dict(range=[1, 5]), bar=dict(color=BLUE),
                       steps=[dict(range=[1, 3], color="#f4c7c3"), dict(range=[3, 3.7], color="#fde8b5"),
                              dict(range=[3.7, 5], color="#cfe8cf")])))
        st.plotly_chart(style(fig, 300), use_container_width=True)
        fig = px.bar(x=["Early", "On Time", "Delayed"], y=alt_pred, text=[f"{v:.2f}★" for v in alt_pred],
                     color=["Early", "On Time", "Delayed"], color_discrete_map=STATUS_COLORS,
                     title="Same order — rating under each delivery outcome")
        fig.update_yaxes(range=[1, 5], title="Predicted rating").update_xaxes(title="")
        fig.update_layout(showlegend=False)
        st.plotly_chart(style(fig, 300), use_container_width=True)
        loss = alt_pred[1] - alt_pred[2]
        if pred < 3.4:
            st.error(f" At-risk order — trigger service recovery (apology + coupon). A delay costs "
                     f"this order {loss:.2f}★.")
        else:
            st.info(f"A delay would cost this order about {loss:.2f}★ compared with on-time delivery.")
