"""
Streamlit dashboard: Delivery and Ratings Analytics (simplified, interactive)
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
LIGHT_BLUE = "#4f81bd"
STATUS_COLORS = {"Early": GREEN, "On Time": BLUE, "Delayed": RED}
MODEL_COLORS = {"Baseline (average rating)": GREY, "Delivery status only": AMBER,
                "Linear Regression": LIGHT_BLUE, "Gradient Boosting": BLUE,
                "Logistic Regression": LIGHT_BLUE}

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
D, R = S["delay"], S["rating"]
DIS = S.get("disappointment")
rbs = R["rating_by_status"]
stars_lost = rbs["On Time"] - rbs["Delayed"]


def show(fig, h=360):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      font=dict(size=13), title_font=dict(size=16), legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def metric(col, label, value, sub=None):
    col.metric(label, value, sub, delta_color="off", delta_arrow="off")


# ------------------------------------------------------------------ sidebar
PAGES = ["1 · Overview", "2 · Can we predict delays?", "3 · What drives ratings?",
         "4 · Who should we contact?", "5 · What-if simulator"]
st.sidebar.title("Delivery and Ratings")
page = st.sidebar.radio("Section", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption(f"Kaggle e-commerce data · {S['n_orders']:,} orders · {S['n_customers']:,} customers · "
                   f"{S['date_min'][:4]}–{S['date_max'][:4]}")
st.sidebar.caption("All results come from held-out test data (80/20 split by customer).")

# ============================================================== 1 OVERVIEW
if page == PAGES[0]:
    st.title("Delivery and Ratings Analytics")
    st.markdown("**Question:** can we spot orders that will disappoint customers, and what should we do?")
    c = st.columns(4)
    metric(c[0], "Completed orders", f"{S['n_completed']:,}")
    metric(c[1], "Delay rate", f"{D['base_rate']:.1%}")
    metric(c[2], "Average rating", f"{rbs['On Time']:.2f}★", "when on time")
    metric(c[3], "Stars lost when late", f"{stars_lost:.2f}★")

    left, right = st.columns(2)
    with left:
        inter = load("rating_interaction.csv")
        seg = st.selectbox("Customer segment", ["All customers"] + sorted(inter["customer_segment"].unique()))
        if seg == "All customers":
            df = pd.DataFrame({"Delivery status": list(rbs), "Avg rating": list(rbs.values())})
        else:
            df = inter[inter["customer_segment"] == seg].rename(
                columns={"delivery_status": "Delivery status", "Observed rating": "Avg rating"})
        df = df.set_index("Delivery status").loc[["Early", "On Time", "Delayed"]].reset_index()
        fig = px.bar(df, x="Delivery status", y="Avg rating", color="Delivery status", text_auto=".2f",
                     color_discrete_map=STATUS_COLORS, title=f"Average rating by delivery outcome: {seg}")
        fig.update_yaxes(range=[0, 5]).update_layout(showlegend=False)
        show(fig)
    with right:
        m = load("monthly_kpis.csv")
        m["month"] = pd.to_datetime(m["month"])
        years = st.slider("Years", int(m["month"].dt.year.min()), int(m["month"].dt.year.max()),
                          (int(m["month"].dt.year.min()), int(m["month"].dt.year.max())))
        m = m[m["month"].dt.year.between(*years)]
        fig = go.Figure()
        fig.add_scatter(x=m["month"], y=m["Delay_rate"], name="Delay rate (%)", line=dict(color=RED))
        fig.add_scatter(x=m["month"], y=m["Avg_rating"], name="Avg rating", yaxis="y2",
                        line=dict(color=BLUE))
        fig.update_layout(title="Monthly delay rate and average rating",
                          yaxis=dict(title="Delay rate (%)", range=[0, 30]),
                          yaxis2=dict(title="Avg rating", overlaying="y", side="right", range=[3, 4]),
                          legend=dict(orientation="h", y=-0.2))
        show(fig)

    st.info(f"**The story:** late orders lose about **{stars_lost:.1f} stars**. Delays can't be predicted at "
            "checkout (page 2), but they are the main driver of ratings (page 3), so the business should "
            "act *after* an order runs late (page 4).")

# ========================================================= 2 DELAY MODEL
elif page == PAGES[1]:
    st.title("Can we predict delays at checkout?")
    st.markdown("**Classification:** Delayed (1) vs On Time/Early (0), using 23 features known when the "
                "order is placed. Models: Logistic Regression and Gradient Boosting.")
    lo, hi = D["auc_ci95"]
    c = st.columns(3)
    metric(c[0], "Best ROC-AUC", f"{D['auc']:.3f}", f"95% CI {lo:.3f}–{hi:.3f}")
    metric(c[1], "Permutation test p-value", f"{D['permutation_test']['p_value']:.2f}",
           "1.0 = no better than chance")
    metric(c[2], "Features with a real effect", f"{D['features_significant_bonferroni']} of 23")

    left, right = st.columns(2)
    with left:
        roc = load("delay_roc.csv")
        fig = px.line(roc, x="FPR", y="TPR", color="Model", color_discrete_map=MODEL_COLORS,
                      title="ROC curve: on the random-guess line")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(dash="dash", color=GREY))
        fig.update_xaxes(title="False alarms (share of on-time orders flagged)")
        fig.update_yaxes(title="Delays caught (share of delayed orders flagged)")
        show(fig)
    with right:
        lift = load("delay_lift.csv")
        fig = px.bar(lift, x="Risk decile", y="Delay_rate", text_auto=".1f",
                     title="Actual delay rate by predicted risk (10 = riskiest 10%)",
                     color_discrete_sequence=[BLUE])
        fig.add_hline(y=D["base_rate"] * 100, line_dash="dash", line_color=RED,
                      annotation_text="overall rate")
        fig.update_yaxes(title="Delayed (%)", range=[0, 25]).update_xaxes(dtick=1)
        show(fig)

    st.subheader("Would acting on this model save money?")
    cost = load("delay_threshold_cost.csv")
    a = D["cost"]["assumptions"]
    st.caption(f"Assumptions: a missed delay costs ${a['missed_delay']:.0f}, contacting a customer costs "
               f"${a['intervention']:.0f} and prevents {a['saves']:.0%} of the harm.")
    cost = cost[cost["Threshold"].between(0.10, 0.30)]
    t = st.slider("Flag an order when its predicted risk is above", 0.10, 0.30, 0.15, 0.01)
    row = cost.iloc[(cost["Threshold"] - t).abs().argmin()]
    c = st.columns(3)
    metric(c[0], "Orders flagged", f"{row['Flagged %']:.0f}%")
    metric(c[1], "Cost per order with the model", f"${row['Cost per order']:.3f}")
    metric(c[2], "Cost per order doing nothing", f"${D['cost']['flag_none']:.3f}")
    fig = px.line(cost, x="Threshold", y="Cost per order", color_discrete_sequence=[BLUE],
                  title="Expected cost per order at each threshold")
    fig.add_hline(y=D["cost"]["flag_none"], line_dash="dash", line_color=GREEN,
                  annotation_text="do nothing")
    fig.add_vline(x=t, line_dash="dot", line_color=RED)
    show(fig, 300)
    st.error("**Takeaway:** every model is at chance level (AUC ≈ 0.50), and no threshold costs less than "
             "doing nothing. Don't build a checkout risk score.")

# ========================================================= 3 RATING MODEL
elif page == PAGES[2]:
    st.title("What drives customer ratings?")
    st.markdown("**Regression:** predict the 1–5★ rating from order details plus the delivery outcome.")
    met = load("rating_metrics.csv")
    base = met[met["Model"].str.startswith("Baseline")].iloc[0]
    best = met[met["Model"] == "Gradient Boosting"].iloc[0]
    c = st.columns(3)
    metric(c[0], "Gradient Boosting R²", f"{best['R2']:.2f}", "baseline 0.00")
    metric(c[1], "Average error (MAE)", f"{best['MAE']:.2f}★", f"baseline {base['MAE']:.2f}★")
    metric(c[2], "Improvement over baseline", f"{(base['MAE'] - best['MAE']) / base['MAE']:.0%}")

    left, right = st.columns(2)
    with left:
        imp = load("rating_importance.csv")
        n = st.slider("Number of features to show", 3, min(12, len(imp)), 6)
        top = imp.head(n).sort_values("Importance")
        fig = px.bar(top, x="Importance", y="Feature", orientation="h", color_discrete_sequence=[BLUE],
                     title="Feature importance (drop in R² when shuffled)")
        fig.update_yaxes(title="")
        show(fig, 380)
    with right:
        pdp = load("rating_pdp.csv")
        labels = {"delivery_status": "Delivery status", "delay_gap_days": "Days late vs. promise",
                  "customer_segment": "Customer segment", "discount_pct": "Discount %"}
        feat = st.selectbox("Explain one feature (partial dependence)",
                            [f for f in labels if f in set(pdp["Feature"])], format_func=labels.get)
        sub = pdp[pdp["Feature"] == feat].sort_values("Order")
        if feat in ("delivery_status", "customer_segment"):
            fig = px.bar(sub, x="Value", y="Predicted rating", text_auto=".2f", color="Value",
                         color_discrete_map=STATUS_COLORS if feat == "delivery_status" else None)
            fig.update_yaxes(range=[3, 4.2]).update_layout(showlegend=False)
        else:
            sub = sub.assign(Value=sub["Value"].astype(float))
            fig = px.line(sub, x="Value", y="Predicted rating", markers=True, color_discrete_sequence=[BLUE])
        fig.update_layout(title=f"Average predicted rating as {labels[feat].lower()} changes")
        fig.update_xaxes(title=labels[feat])
        show(fig, 380)

    st.success(f"**Takeaway:** delivery outcome is by far the #1 driver. Being late costs about "
               f"**{stars_lost:.1f}★** in every segment, and each extra day late adds almost nothing "
               f"({R['severity_slope_per_day_late']:.3f}★/day): being late at all is what hurts.")

# ===================================================== 4 WHO TO CONTACT
elif page == PAGES[3]:
    st.title("Who should we contact?")
    if not DIS:
        st.warning("Disappointment outputs missing. Re-run `python ml_pipeline.py`.")
        st.stop()
    st.markdown(f"**Classification:** will the customer rate the order below **{DIS['threshold']}★**? "
                f"({DIS['base_rate']:.0%} of orders are disappointing.)")
    stage = st.radio("When do we predict?", ["After delivery", "At checkout"], horizontal=True)
    lift = load("disappoint_lift.csv")
    lift = lift[lift["Stage"] == stage].sort_values("Risk decile")
    pct = st.slider("Contact the riskiest … % of orders", 10, 100, 20, 10)
    k = pct // 10
    chosen = lift[lift["Risk decile"] > 10 - k]
    disappointed = (lift["Orders"] * lift["Disappointed_rate"] / 100)
    hit_rate = (chosen["Orders"] * chosen["Disappointed_rate"]).sum() / chosen["Orders"].sum()
    captured = disappointed[lift["Risk decile"] > 10 - k].sum() / disappointed.sum() * 100

    c = st.columns(3)
    metric(c[0], "Model ROC-AUC", f"{DIS['auc'][stage]:.2f}")
    metric(c[1], "Disappointed among contacted", f"{hit_rate:.0f}%", f"vs {DIS['base_rate']:.0%} at random")
    metric(c[2], "Share of all disappointed reached", f"{captured:.0f}%")

    lift = lift.assign(Contacted=lift["Risk decile"] > 10 - k)
    fig = px.bar(lift, x="Risk decile", y="Disappointed_rate", color="Contacted", text_auto=".0f",
                 color_discrete_map={True: BLUE, False: "#c9d3de"},
                 title=f"Disappointed rate by predicted risk ({stage.lower()})")
    fig.add_hline(y=DIS["base_rate"] * 100, line_dash="dash", line_color=RED, annotation_text="average")
    fig.update_yaxes(title="Disappointed (%)", range=[0, 100]).update_xaxes(dtick=1)
    fig.update_layout(showlegend=False)
    show(fig, 400)
    st.success("**Takeaway:** after delivery, the model finds disappointed customers far better than chance. "
               "Contact the riskiest orders first with an apology and a coupon.")

# ======================================================= 5 WHAT-IF SIMULATOR
else:
    st.title("What-if simulator")
    st.markdown("Move the sliders to change an order and see the **predicted rating** from the "
                "gradient-boosting model.")
    M = load_model()
    ch, dft, rg = M["choices"], M["defaults"], M["ranges"]
    left, right = st.columns([1, 1.2])
    with left:
        vals = {}
        vals["delay_gap_days"] = st.slider("Days late vs. promise (negative = early)", -3, 7, 0)
        vals["delivery_status"] = ("Delayed" if vals["delay_gap_days"] > 0
                                   else "Early" if vals["delay_gap_days"] < 0 else "On Time")
        st.caption(f"Delivery status: **{vals['delivery_status']}**")
        vals["customer_segment"] = st.selectbox("Customer segment", ch["customer_segment"],
                                                index=ch["customer_segment"].index(dft["customer_segment"]))
        vals["gross_sales"] = st.slider("Order value", int(rg["gross_sales"][0]), int(rg["gross_sales"][1]),
                                        int(dft["gross_sales"]), step=50)
        vals["discount_pct"] = st.slider("Discount %", 0, int(rg["discount_pct"][1]), int(dft["discount_pct"]))
    for col in M["features"]:
        vals.setdefault(col, dft[col])
    row = pd.DataFrame([vals])[M["features"]]
    pred = float(M["model"].predict(row)[0])

    gaps = list(range(-3, 8))
    alt = pd.concat([row] * len(gaps), ignore_index=True)
    alt["delay_gap_days"] = gaps
    alt["delivery_status"] = ["Delayed" if g > 0 else "Early" if g < 0 else "On Time" for g in gaps]
    curve = pd.DataFrame({"Days late": gaps, "Predicted rating": M["model"].predict(alt),
                          "Status": alt["delivery_status"]})

    with right:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pred, number=dict(suffix=" ★", valueformat=".2f"),
            title=dict(text="Predicted rating"),
            gauge=dict(axis=dict(range=[1, 5]), bar=dict(color=BLUE),
                       steps=[dict(range=[1, 3], color="#f4c7c3"), dict(range=[3, 3.5], color="#fde8b5"),
                              dict(range=[3.5, 5], color="#cfe8cf")])))
        show(fig, 260)
        fig = px.bar(curve, x="Days late", y="Predicted rating", color="Status",
                     color_discrete_map=STATUS_COLORS, text_auto=".2f",
                     title="This order's predicted rating for each delivery day")
        fig.add_vline(x=vals["delay_gap_days"], line_dash="dot", line_color="#444")
        fig.update_yaxes(range=[1, 5]).update_xaxes(dtick=1)
        show(fig, 300)
    threshold = DIS["threshold"] if DIS else 3.5
    if pred < threshold:
        st.error(f"At-risk order: predicted below {threshold}★, so contact the customer (apology + coupon).")
    else:
        st.info(f"Predicted rating is above {threshold}★. No action needed.")
