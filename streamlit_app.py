"""
Streamlit dashboard — Delivery and Ratings Analytics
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
                "Logistic Regression": LIGHT_BLUE, "Random Forest": GREEN}
STAGE_COLORS = {"At checkout": GREY, "After delivery": BLUE}
WIDE = "stretch"

st.set_page_config(page_title="Delivery and Ratings Analytics", layout="wide")

if not (OUT / "summary.json").exists():
    st.error("ML outputs not found. Run `python ml_pipeline.py` first.")
    st.stop()


@st.cache_data
def load(name, usecols=None):
    return pd.read_csv(OUT / name, usecols=usecols)


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "rating_model.joblib")


S = json.loads((OUT / "summary.json").read_text())
D, R = S["delay"], S["rating"]
DIS, CL = S.get("disappointment"), S.get("clusters")


def style(fig, h=380):
    fig.update_layout(height=h, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      font=dict(size=13), title_font=dict(size=16), legend_title_text="")
    return fig


def show(fig, h=380):
    st.plotly_chart(style(fig, h), width=WIDE)


def note(col, label, value, sub=None):
    col.metric(label, value, sub, delta_color="off", delta_arrow="off")


def needs(key, what):
    if not S.get(key):
        st.warning(f"{what} outputs are missing. Re-run `python ml_pipeline.py`.")
        st.stop()


# sidebar
PAGES = ["1 · Overview", "2 · Can we predict delays?", "3 · What drives ratings?",
         "4 · Who will be disappointed?", "5 · Customer segments", "6 · What-if simulator"]
st.sidebar.title("Delivery and Ratings")
page = st.sidebar.radio("Section", PAGES)
st.sidebar.markdown("---")
st.sidebar.caption(
    f"Data: Kaggle e-commerce sales & customer analytics · {S['n_orders']:,} orders · "
    f"{S['n_customers']:,} customers · {S['date_min']} → {S['date_max']}")
st.sidebar.caption("Models trained with scikit-learn on an 80/20 split grouped by customer (no customer "
                   "in both sets); charts use the held-out test set, and results are checked with "
                   "5-fold grouped cross-validation.")

rbs = R["rating_by_status"]
stars_lost = rbs["On Time"] - rbs["Delayed"]

#  1 OVERVIEW
if page == PAGES[0]:
    st.title("Delivery and Ratings Analytics")
    st.markdown("**Project question:** *Can we spot orders that will disappoint customers, and what "
                "should the business do about it?*")
    c = st.columns(5)
    note(c[0], "Completed orders", f"{S['n_completed']:,}")
    note(c[1], "Delay rate", f"{D['base_rate']:.1%}")
    note(c[2], "Delay model ROC-AUC", f"{D['auc']:.2f}", "≈ random (0.50)")
    note(c[3], "Rating model R²", f"{R['r2']:.2f}", f"MAE {R['mae']:.2f}★")
    note(c[4], "Stars lost when delayed", f"{stars_lost:.2f}★", "vs. on-time")

    left, right = st.columns([1, 1.4])
    with left:
        df = pd.DataFrame({"Delivery status": list(rbs), "Avg rating": list(rbs.values())})
        df = df.set_index("Delivery status").loc[["Early", "On Time", "Delayed"]].reset_index()
        fig = px.bar(df, x="Delivery status", y="Avg rating", color="Delivery status", text_auto=".2f",
                     color_discrete_map=STATUS_COLORS, title="Average rating by delivery outcome")
        fig.update_yaxes(range=[0, 5]).update_layout(showlegend=False)
        show(fig)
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
        show(fig)

    st.subheader("Story in four steps")
    a, b, cc, dd = st.columns(4)
    a.info("**1 · Delays hurt ratings.** Delayed orders average "
           f"**{rbs['Delayed']:.2f}★** vs **{rbs['On Time']:.2f}★** on time and **{rbs['Early']:.2f}★** "
           "early. How late doesn't matter: once late, every extra day costs only "
           f"{R.get('severity_slope_per_day_late', 0):+.3f}★.")
    b.warning(f"**2 · Delays can't be predicted at checkout.** ROC-AUC {D['auc']:.2f} "
              + (f"(95% CI {D['auc_ci95'][0]:.3f}–{D['auc_ci95'][1]:.3f}, permutation p = "
                 f"{D['permutation_test']['p_value']:.2f})" if "auc_ci95" in D else "")
              + ". The delay rate is ~15% in every group.")
    if DIS:
        cc.success(f"**3 · Disappointment *can* be flagged after delivery.** ROC-AUC rises from "
                   f"{DIS['auc']['At checkout']:.2f} at checkout to {DIS['auc']['After delivery']:.2f} "
                   f"after delivery; the riskiest 20% of orders are {DIS['top20pct_disappointed_rate']:.0f}% "
                   f"disappointed (base {DIS['base_rate']:.0%}).")
    dd.error("**4 · So act *after* shipping.** Track orders in transit and send an apology and coupon "
             "the moment one runs late. Arriving a day sooner won't win the stars back.")

# 2 DELAY MODEL
elif page == PAGES[1]:
    st.title("Can we predict delays at checkout?")
    st.markdown("Classification: **Delayed (1) vs On Time/Early (0)** using 24 features known when the "
                f"order is placed. An order is flagged when its predicted risk is above the "
                f"{D['base_rate']:.0%} base rate.")
    if "auc_ci95" in D:
        pt = D["permutation_test"]
        c = st.columns(4)
        note(c[0], "Test ROC-AUC (95% CI)", f"{D['auc']:.3f}",
             f"{D['auc_ci95'][0]:.3f} – {D['auc_ci95'][1]:.3f}")
        cv = D["cv_auc"][D["best"]]
        note(c[1], "5-fold CV ROC-AUC", f"{cv[0]:.3f}", f"± {cv[1]:.3f}")
        note(c[2], "Permutation test p-value", f"{pt['p_value']:.2f}",
             f"{pt['n_permutations']} label shuffles")
        note(c[3], "Features significant (Bonferroni)", f"{D['features_significant_bonferroni']} / 24",
             f"max Cramér's V {D['max_cramers_v']:.3f}")

    met = load("delay_metrics.csv")
    left, right = st.columns(2)
    with left:
        long = met.melt(id_vars="Model", var_name="Metric", value_name="Score")
        fig = px.bar(long, x="Metric", y="Score", color="Model", barmode="group", text_auto=".2f",
                     color_discrete_map=MODEL_COLORS, title="Test-set metrics (threshold = base rate)")
        fig.update_yaxes(range=[0, 1])
        show(fig)
    with right:
        roc = load("delay_roc.csv")
        fig = px.line(roc, x="FPR", y="TPR", color="Model", color_discrete_map=MODEL_COLORS,
                      title="ROC curves: hugging the random-guess line")
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(dash="dash", color=GREY))
        fig.update_xaxes(title="False positive rate").update_yaxes(title="True positive rate")
        show(fig)

    left, right = st.columns(2)
    with left:
        lift = load("delay_lift.csv")
        fig = px.bar(lift, x="Risk decile", y="Delay_rate", text_auto=".1f",
                     title="Actual delay rate by predicted-risk decile (10 = riskiest)",
                     color_discrete_sequence=[BLUE])
        fig.add_hline(y=D["base_rate"] * 100, line_dash="dash", line_color=RED,
                      annotation_text="overall rate")
        fig.update_yaxes(title="Delayed (%)", range=[0, 25]).update_xaxes(dtick=1)
        show(fig)
    with right:
        sp = load("delay_feature_spread.csv")
        has_p = "p (Bonferroni)" in sp
        fig = go.Figure()
        for _, r in sp.iterrows():
            hover = (f"{r['Feature']}<br>{r['Min rate']:.1f}% – {r['Max rate']:.1f}%"
                     + (f"<br>χ² p = {r['p-value']:.3f} (Bonferroni {r['p (Bonferroni)']:.2f})"
                        if has_p else ""))
            fig.add_scatter(x=[r["Min rate"], r["Max rate"]], y=[r["Feature"]] * 2, mode="lines+markers",
                            line=dict(color=BLUE, width=4), marker=dict(size=9), showlegend=False,
                            hovertext=hover, hoverinfo="text")
        fig.add_vline(x=D["base_rate"] * 100, line_dash="dash", line_color=RED)
        fig.update_layout(title="Delay-rate range across each feature's categories / quintiles")
        fig.update_xaxes(title="Delayed (%)", range=[10, 20])
        show(fig, 560 if len(sp) > 14 else 420)

    if (OUT / "delay_permutation_null.csv").exists():
        left, right = st.columns(2)
        with left:
            null = load("delay_permutation_null.csv")
            fig = px.histogram(null, x="Permuted AUC", nbins=15, color_discrete_sequence=[GREY],
                               title="Permutation test: real AUC vs AUC with shuffled labels")
            fig.add_vline(x=D["permutation_test"]["auc"], line_color=RED, line_width=3,
                          annotation_text="real labels")
            fig.update_yaxes(title="Shuffles")
            show(fig)
        with right:
            cost = load("delay_threshold_cost.csv")
            c_ = D["cost"]
            fig = px.line(cost, x="Threshold", y="Cost per order", color_discrete_sequence=[BLUE],
                          title="Expected cost per order if we act on the model")
            fig.add_hline(y=c_["flag_none"], line_dash="dash", line_color=GREEN,
                          annotation_text="flag nobody")
            fig.add_hline(y=c_["flag_all"], line_dash="dash", line_color=RED,
                          annotation_text="flag everyone", annotation_position="bottom right")
            fig.update_yaxes(title="$ per order")
            show(fig)
            a = c_["assumptions"]
            st.caption(f"Assumptions: a delay reaching the customer unhandled costs ${a['missed_delay']:.0f}; "
                       f"acting on a flagged order costs ${a['intervention']:.0f} and avoids "
                       f"{a['saves']:.0%} of the damage. Best threshold saves "
                       f"${c_['flag_none'] - c_['best_cost']:.2f} per order vs flagging nobody.")

    cm = load("delay_confusion.csv")
    cm = cm.set_index(cm.columns[0])
    with st.expander("Confusion matrix (best model)"):
        show(px.imshow(cm, text_auto=",", color_continuous_scale="Blues"), 330)
    st.error("**Interpretation:** every risk decile has the same ~15% delay rate, the model does no "
             "better than shuffled labels, and no feature is significant after correcting for multiple "
             "tests. Delays here are driven by events *after* checkout (carrier, weather, warehouse load) "
             "that the dataset does not record. **Decision:** don't build a checkout risk score. "
             "Invest in in-transit tracking instead.")

# 3 RATING MODEL
elif page == PAGES[2]:
    st.title("What drives customer ratings?")
    st.markdown(f"Regression on {S['n_completed'] // 1000}K completed orders: predict the **1–5★ rating** "
                "from order details plus the delivery outcome. Tuned gradient boosting vs linear "
                "regression vs delivery status alone vs a naive average.")
    met = load("rating_metrics.csv")
    c = st.columns(len(met))
    for col, (_, r) in zip(c, met.iterrows()):
        note(col, r["Model"], f"R² {max(r['R2'], 0):.3f}", f"MAE {r['MAE']:.3f}★")
    if (OUT / "rating_cv.csv").exists():
        with st.expander("Validation: grouped 5-fold CV and 2025 time holdout"):
            st.dataframe(load("rating_cv.csv").round(3), hide_index=True, width=WIDE)
            st.caption("Results barely move between folds or on the unseen year 2025, so R² ≈ 0.22 is "
                       "stable. Delivery status alone already reaches "
                       f"{R.get('r2_status_only', 0):.2f}.")

    imp = load("rating_importance.csv").head(10).sort_values("Importance")
    left, right = st.columns(2)
    with left:
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", error_x="Std",
                     color_discrete_sequence=[BLUE],
                     title="Feature importance (drop in R² when shuffled)")
        show(fig, 420)
        st.caption("Delivery status and days late are shuffled together, since one is the sign of the other.")
    with right:
        coefs = load("rating_coefficients.csv").head(12).iloc[::-1]
        coefs["Term"] = coefs["Term"].str.replace("_", " ").str.replace("delivery status", "Delivery:") \
            .str.replace("customer segment", "Segment:").str.replace("marketing channel", "Marketing:")
        coefs["Effect"] = coefs["Coefficient"].map(lambda v: "Raises rating" if v > 0 else "Lowers rating")
        fig = px.bar(coefs, x="Coefficient", y="Term", orientation="h", color="Effect",
                     color_discrete_map={"Raises rating": GREEN, "Lowers rating": RED},
                     title="Linear model: direction of the 12 largest effects")
        show(fig, 420)

    st.subheader("Explainability: partial dependence")
    st.caption("Average predicted rating when we set one feature to each value for 3,000 test orders and "
               "keep everything else as observed.")
    pdp = load("rating_pdp.csv")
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
    show(fig, 340)

    if (OUT / "rating_severity.csv").exists():
        left, right = st.columns(2)
        with left:
            sev = load("rating_severity.csv")
            sev = sev[sev["Orders"] >= 100]
            fig = px.bar(sev, x="delay_gap_days", y="Avg_rating", color="delivery_status",
                         text_auto=".2f", color_discrete_map=STATUS_COLORS, hover_data=["Orders"],
                         title="Does *how* late matter? Observed rating by days late")
            fig.update_yaxes(range=[3, 4.2], title="Avg rating").update_xaxes(
                title="Days late vs. promise (negative = early)", dtick=1)
            show(fig)
        with right:
            inter = load("rating_interaction.csv")
            fig = px.bar(inter, x="customer_segment", y="Predicted rating", color="delivery_status",
                         barmode="group", color_discrete_map=STATUS_COLORS, text_auto=".2f",
                         category_orders={"delivery_status": ["Early", "On Time", "Delayed"]},
                         title="Delay penalty by customer segment (model)")
            fig.update_yaxes(range=[3, 4.3]).update_xaxes(title="")
            show(fig)
        cost_seg = R.get("delay_cost_by_segment", {})
        if cost_seg:
            worst = max(cost_seg, key=cost_seg.get)
            st.caption("A delay costs " + ", ".join(f"{k} {v:.2f}★" for k, v in cost_seg.items())
                       + f". {worst} customers lose the most.")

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
        show(fig)
    with right:
        fig = px.histogram(pr, x="residual", color="delivery_status", nbins=60, barmode="overlay",
                           opacity=0.6, color_discrete_map=STATUS_COLORS,
                           title="Prediction errors (actual − predicted)")
        show(fig)

    full = load("rating_importance.csv")
    top, second = full.iloc[0], full.iloc[1]
    st.success(f"**Insight:** {top['Feature'].lower()} explains most of what the model can explain "
               f"(R² drop {top['Importance']:.2f} when shuffled, "
               f"{top['Importance'] / max(second['Importance'], 1e-9):.0f}× the next feature). Being late "
               f"costs ~{stars_lost:.1f}★ no matter *how* late. Customer segment is the only other real "
               f"driver. R² ≈ {R['r2']:.2f} means personal taste still drives most rating variation, so "
               "use the model to rank risk, not to promise an exact score.")

# 4 DISAPPOINTMENT
elif page == PAGES[3]:
    needs("disappointment", "Disappointment model")
    st.title("Who will be disappointed?")
    st.markdown(f"Classification: will the customer rate the order **below {DIS['threshold']}★** "
                f"(not a positive review)? That happens on **{DIS['base_rate']:.0%}** of orders. "
                "We compare what we can know **at checkout** with what we know **after delivery**.")
    c = st.columns(4)
    note(c[0], "ROC-AUC at checkout", f"{DIS['auc']['At checkout']:.2f}",
         f"PR-AUC {DIS['pr_auc']['At checkout']:.2f}")
    note(c[1], "ROC-AUC after delivery", f"{DIS['auc']['After delivery']:.2f}",
         f"PR-AUC {DIS['pr_auc']['After delivery']:.2f}")
    note(c[2], "Disappointed in riskiest 20%", f"{DIS['top20pct_disappointed_rate']:.0f}%",
         f"vs {DIS['base_rate']:.0%} overall")
    note(c[3], "Top driver", DIS["top_driver"].split(" (")[0])

    met = load("disappoint_metrics.csv")
    left, right = st.columns(2)
    with left:
        roc = load("disappoint_roc.csv")
        fig = px.line(roc, x="FPR", y="TPR", color="Model", title="ROC curves: checkout vs after delivery",
                      color_discrete_sequence=[GREY, "#b9bec4", BLUE, LIGHT_BLUE])
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(dash="dot", color=GREY))
        fig.update_xaxes(title="False positive rate").update_yaxes(title="True positive rate")
        show(fig, 420)
    with right:
        lift = load("disappoint_lift.csv")
        fig = px.bar(lift, x="Risk decile", y="Disappointed_rate", color="Stage", barmode="group",
                     color_discrete_map=STAGE_COLORS, text_auto=".0f",
                     title="Actual disappointment rate by risk decile (10 = riskiest)")
        fig.add_hline(y=DIS["base_rate"] * 100, line_dash="dash", line_color=RED,
                      annotation_text="overall rate")
        fig.update_yaxes(title="Disappointed (%)").update_xaxes(dtick=1)
        show(fig, 420)

    left, right = st.columns(2)
    with left:
        imp = load("disappoint_importance.csv").head(10).sort_values("Importance")
        fig = px.bar(imp, x="Importance", y="Feature", orientation="h", error_x="Std",
                     color_discrete_sequence=[BLUE],
                     title="Feature importance after delivery (drop in ROC-AUC)")
        show(fig, 420)
    with right:
        prc = load("disappoint_pr.csv")
        fig = px.line(prc, x="Recall", y="Precision", color="Model",
                      color_discrete_sequence=[GREY, "#b9bec4", BLUE, LIGHT_BLUE],
                      title="Precision-recall: how clean is the call list?")
        fig.add_hline(y=DIS["base_rate"], line_dash="dot", line_color=GREY,
                      annotation_text="random")
        show(fig, 420)

    with st.expander("All metrics (threshold = base rate)"):
        st.dataframe(met.drop(columns=["Stage", "Algorithm"]).round(3), hide_index=True, width=WIDE)
    st.success("**Use:** score every order as soon as it is delivered and contact the top-risk decile "
               "first. Delivery outcome is the signal; at checkout only customer segment and order value "
               "help, which is why checkout-time accuracy stays close to random.")

# 5 CLUSTERS
elif page == PAGES[4]:
    needs("clusters", "Clustering")
    st.title("Customer segments")
    st.markdown(f"K-Means on {CL['n_customers']:,} customers with 9 behaviour features (order count, "
                "value, discount, return/cancel/delay rate, rating, recency). Rates from few orders are "
                "shrunk toward the average, and money values are log-scaled.")
    c = st.columns(4)
    note(c[0], "Segments (k)", f"{CL['k']}")
    note(c[1], "Silhouette", f"{CL['silhouette']:.2f}", "clusters overlap")
    if "stability_ari" in CL:
        note(c[2], "Stability (ARI)", f"{CL['stability_ari'][0]:.2f}", "80% subsamples, 1 = identical")
    note(c[3], "PCA variance (2 PCs)", f"{sum(CL['pca_var']):.0%}")

    prof = load("cluster_profiles.csv")
    left, right = st.columns(2)
    with left:
        share = prof.melt(id_vars="cluster", value_vars=["Share of customers %", "Share of revenue %"],
                          var_name="Share", value_name="%")
        fig = px.bar(share, x="%", y="cluster", color="Share", orientation="h", barmode="group",
                     text_auto=".0f", color_discrete_sequence=[GREY, BLUE],
                     title="Share of customers vs share of revenue")
        fig.update_yaxes(title="", categoryorder="total ascending")
        show(fig, 420)
    with right:
        z = pd.read_csv(OUT / "cluster_zscores.csv", index_col=0)
        z.columns = [col.replace("_", " ") for col in z.columns]
        fig = px.imshow(z, text_auto=".1f", color_continuous_scale="RdBu_r", zmin=-2.5, zmax=2.5,
                        aspect="auto", title="What makes each segment different (z-scores)")
        fig.update_yaxes(title="").update_xaxes(title="")
        show(fig, 420)

    left, right = st.columns(2)
    with left:
        pts = load("customer_clusters.csv", usecols=["cluster", "PC1", "PC2"])
        pts = pts.sample(min(4000, len(pts)), random_state=1)
        fig = px.scatter(pts, x="PC1", y="PC2", color="cluster", opacity=0.5,
                         title="Customers on the first two principal components (4,000 sample)")
        show(fig, 420)
    with right:
        sel = load("cluster_selection.csv")
        fig = go.Figure()
        fig.add_scatter(x=sel["k"], y=sel["Silhouette"], name="Silhouette", mode="lines+markers",
                        line=dict(color=BLUE))
        if "Stability ARI mean" in sel:
            s2 = sel.dropna(subset=["Stability ARI mean"])
            fig.add_scatter(x=s2["k"], y=s2["Stability ARI mean"], name="Stability (ARI)", yaxis="y2",
                            mode="lines+markers", line=dict(color=AMBER),
                            error_y=dict(type="data", array=s2["Stability ARI std"]))
        fig.add_vline(x=CL["k"], line_dash="dash", line_color=RED, annotation_text="chosen k")
        fig.update_layout(title="Choosing k (searched 4–6 for business use)",
                          xaxis=dict(title="k", dtick=1), yaxis=dict(title="Silhouette"),
                          yaxis2=dict(title="ARI", overlaying="y", side="right", range=[0, 1]))
        show(fig, 420)

    with st.expander("Segment profiles"):
        cols = ["cluster", "Customers", "orders", "avg_order_value", "total_net_sales", "avg_discount_pct",
                "return_rate", "cancel_rate", "delay_rate", "avg_rating", "recency_days",
                "Share of revenue %"]
        st.dataframe(prof[cols].round(3), hide_index=True, width=WIDE)
    st.success("**Actions:** protect *High-Value Loyalists* (largest revenue share). *Delay-Hit & Unhappy* "
               "customers had bad luck with delays, which can't be predicted, so they are the best target "
               "for a recovery offer. Win back *Lapsing Customers*, and look into why orders are returned "
               "or cancelled for those segments.")

# 6 WHAT-IF
else:
    st.title("What-if simulator")
    st.markdown("Change an order's details and see the **predicted rating** from the gradient-boosting "
                "model. Try switching *Delivery status* to see the impact of a delay.")
    M = load_model()
    ch, dft, rg = M["choices"], M["defaults"], M["ranges"]
    sg = M.get("status_gap", {"Early": -1, "On Time": 0, "Delayed": 2})
    left, right = st.columns([1, 1.2])
    with left:
        vals = {}
        status_pick = st.radio("Delivery status", ["Early", "On Time", "Delayed"], index=1,
                               horizontal=True)
        vals["delay_gap_days"] = st.slider("Days late vs. promise", -3, 7, int(sg[status_pick]))
        vals["delivery_status"] = ("Delayed" if vals["delay_gap_days"] > 0
                                   else "Early" if vals["delay_gap_days"] < 0 else "On Time")
        if vals["delivery_status"] != status_pick:
            st.caption(f"The days-late value makes this order **{vals['delivery_status']}**.")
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
    alt["delay_gap_days"] = [sg["Early"], sg["On Time"], sg["Delayed"]]
    alt_pred = M["model"].predict(alt)

    with right:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pred, number=dict(suffix=" ★", valueformat=".2f"),
            title=dict(text="Predicted rating"),
            gauge=dict(axis=dict(range=[1, 5]), bar=dict(color=BLUE),
                       steps=[dict(range=[1, 3], color="#f4c7c3"), dict(range=[3, 3.5], color="#fde8b5"),
                              dict(range=[3.5, 5], color="#cfe8cf")])))
        show(fig, 300)
        fig = px.bar(x=["Early", "On Time", "Delayed"], y=alt_pred, text=[f"{v:.2f}★" for v in alt_pred],
                     color=["Early", "On Time", "Delayed"], color_discrete_map=STATUS_COLORS,
                     title="Same order: rating under each delivery outcome")
        fig.update_yaxes(range=[1, 5], title="Predicted rating").update_xaxes(title="")
        fig.update_layout(showlegend=False)
        show(fig, 300)
        loss = alt_pred[1] - alt_pred[2]
        threshold = DIS["threshold"] if DIS else 3.5
        if pred < threshold:
            st.error(f"At-risk order: predicted below {threshold}★, so trigger service recovery "
                     f"(apology + coupon). A delay costs this order {loss:.2f}★.")
        else:
            st.info(f"A delay would cost this order about {loss:.2f}★ compared with on-time delivery.")
