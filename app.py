"""
PixelPro — Data Analytics Individual Project
Streamlit dashboard: synthetic SaaS data, cleaning, and exploratory analysis.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="PixelPro Analytics", page_icon="📊", layout="wide")

# ----------------------------------------------------------------------
# DATA LOADING
# ----------------------------------------------------------------------
@st.cache_data
def load_data():
    clean = pd.read_csv("pixelpro_clean.csv")
    dirty = pd.read_csv("pixelpro_dirty.csv")
    return clean, dirty

clean_df, dirty_df = load_data()

# ----------------------------------------------------------------------
# LIVE CLEANING (demonstrates Step 2 inside the app)
# ----------------------------------------------------------------------
@st.cache_data
def clean_pipeline(raw: pd.DataFrame):
    df = raw.copy()
    log = []

    n0 = len(df)
    df = df.drop_duplicates()
    log.append(f"Removed {n0 - len(df)} duplicate rows.")

    channel_map = {
        "google ads": "Google Ads", "googleads": "Google Ads", "google": "Google Ads",
        "facebook ads": "Facebook Ads", "fb ads": "Facebook Ads", "facebook": "Facebook Ads",
        "organic search": "Organic Search", "organic": "Organic Search", "seo": "Organic Search",
        "referral": "Referral", "refferal": "Referral", "ref": "Referral",
        "email campaign": "Email Campaign", "email": "Email Campaign", "email camp": "Email Campaign",
    }
    df["AcquisitionChannel"] = (df["AcquisitionChannel"].astype(str).str.strip().str.lower()
                                .map(channel_map).fillna(df["AcquisitionChannel"]))
    log.append("Standardised inconsistent channel names (e.g. 'google', 'GoogleAds' → 'Google Ads').")

    yn = {"yes": "Yes", "y": "Yes", "no": "No", "n": "No"}
    for col in ["Converted", "Churned"]:
        df[col] = df[col].astype(str).str.strip().str.lower().map(yn).fillna(df[col])
    log.append("Standardised Yes/No values in Converted and Churned.")

    # Fix impossible values
    df.loc[df["CSAT_Score"] > 5, "CSAT_Score"] = np.nan
    df.loc[df["CSAT_Score"] < 1, "CSAT_Score"] = np.nan
    df.loc[df["MonthlyUsageHours"] > 80, "MonthlyUsageHours"] = np.nan
    df.loc[df["TenureMonths"] < 0, "TenureMonths"] = np.nan
    df.loc[df["SupportTickets"] > 20, "SupportTickets"] = np.nan
    df.loc[df["MarketingSpend_USD"] < 0, "MarketingSpend_USD"] = np.nan
    log.append("Set impossible values to blank (CSAT>5, usage>80, negative tenure/spend, tickets>20).")

    # Fill numeric blanks with median
    for col in ["CSAT_Score", "MonthlyUsageHours", "TenureMonths", "SupportTickets", "MarketingSpend_USD"]:
        n_missing = df[col].isna().sum()
        if n_missing:
            df[col] = df[col].fillna(df[col].median())
    log.append("Filled remaining blank numeric cells with the column median.")

    # Derived column: approximate lifetime value
    df["Approx_LTV_USD"] = df["MonthlyRevenue_USD"] * df["TenureMonths"]
    log.append("Created a new column: Approx_LTV_USD = MonthlyRevenue × TenureMonths.")

    return df.reset_index(drop=True), log

cleaned_df, clean_log = clean_pipeline(dirty_df)

# ----------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------
st.sidebar.title("PixelPro Analytics")
st.sidebar.caption("Data Analytics Individual Project")
regions = ["All"] + sorted(clean_df["Region"].unique().tolist())
region_pick = st.sidebar.selectbox("Filter by region", regions)

def apply_filter(df):
    return df if region_pick == "All" else df[df["Region"] == region_pick]

view = apply_filter(clean_df)
st.sidebar.metric("Customers in view", len(view))
st.sidebar.markdown("---")
st.sidebar.info("Built for the MGB Data Analytics module. Use the tabs to move through the analysis.")

# ----------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------
st.title("📊 PixelPro — SaaS Customer Analytics")
st.markdown(
    "**Business question:** *Should we launch and scale PixelPro — and what does the data "
    "tell us about acquiring and retaining customers profitably?*"
)

tabs = st.tabs(["🏠 Overview", "🗂️ Raw Data", "🧹 Data Cleaning",
                "📈 Descriptive Stats", "🔍 EDA & Insights", "✅ Conclusion"])

# ----------------------------------------------------------------------
# TAB 1 — OVERVIEW
# ----------------------------------------------------------------------
with tabs[0]:
    st.header("The Business")
    st.write(
        "PixelPro is a subscription (SaaS) design tool for freelance creators and small "
        "businesses. Customers sign up for a trial, some convert to a paid plan "
        "(Basic \\$12, Pro \\$29, Enterprise \\$79 / month), and some churn. This app uses "
        "**synthetic data** to validate the idea before launch."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", len(clean_df))
    conv = (clean_df["Converted"].eq("Yes").mean()) * 100
    churn = (clean_df["Churned"].eq("Yes").mean()) * 100
    c2.metric("Conversion rate", f"{conv:.0f}%")
    c3.metric("Churn rate", f"{churn:.0f}%")
    c4.metric("Avg CSAT", f"{clean_df['CSAT_Score'].mean():.1f} / 5")

    st.subheader("What is synthetic data, and why use it here?")
    st.write(
        "Synthetic data is artificially generated data that mimics real-world patterns. "
        "Because PixelPro has not launched, there is no real customer data yet — so we model "
        "what its customer base would plausibly look like. Realistic relationships are built "
        "in (for example, customers who raise more support tickets are more likely to churn), "
        "so the dataset behaves like a genuine SaaS funnel and lets us test the business idea."
    )
    st.info("✍️ **YOUR SLOT:** Rewrite the paragraph above in your own words for your report — "
            "explain synthetic data and why it fits a pre-launch startup. (This covers the "
            "Step 1 / 10 marks.)")

# ----------------------------------------------------------------------
# TAB 2 — RAW DATA
# ----------------------------------------------------------------------
with tabs[1]:
    st.header("Raw (Uncleaned) Data")
    st.write("This is the raw export, as it would arrive from a real system — with the kinds "
             "of problems found in practice. Scroll through and notice the issues.")
    st.dataframe(dirty_df, use_container_width=True, height=360)
    st.warning(
        "Problems deliberately present: inconsistent channel names ('google', 'GoogleAds'), "
        "blank cells, duplicate rows, impossible values (CSAT of 9, usage of 999, negative "
        "tenure), and mixed Yes/No formats."
    )

# ----------------------------------------------------------------------
# TAB 3 — CLEANING
# ----------------------------------------------------------------------
with tabs[2]:
    st.header("Data Cleaning & Transformation")
    st.write("The app applies a cleaning pipeline to the raw data. Here is what it did:")
    for item in clean_log:
        st.markdown(f"- {item}")

    a, b = st.columns(2)
    a.metric("Rows before", len(dirty_df))
    b.metric("Rows after", len(cleaned_df))

    st.subheader("Cleaned data")
    st.dataframe(cleaned_df, use_container_width=True, height=340)

    st.info("✍️ **YOUR SLOT:** In your report, present this as your cleaning log — for each "
            "issue, state what you found, how you fixed it, and why you chose that fix. "
            "(This covers Step 2 / 10 marks.)")

# ----------------------------------------------------------------------
# TAB 4 — DESCRIPTIVE STATS
# ----------------------------------------------------------------------
with tabs[3]:
    st.header("Descriptive Statistics")
    num_cols = ["TenureMonths", "MonthlyUsageHours", "SupportTickets",
                "CSAT_Score", "MarketingSpend_USD", "MonthlyRevenue_USD"]
    desc = view[num_cols].describe().T[["mean", "50%", "min", "max", "std"]]
    desc.columns = ["Mean", "Median", "Min", "Max", "Std Dev"]
    st.dataframe(desc.style.format("{:.2f}"), use_container_width=True)

    st.subheader("Distributions")
    pick = st.selectbox("Choose a variable to see its distribution", num_cols)
    fig = px.histogram(view, x=pick, nbins=30, color_discrete_sequence=["#1F4E78"])
    fig.update_layout(bargap=0.05, height=380)
    st.plotly_chart(fig, use_container_width=True)

    st.info("✍️ **YOUR SLOT:** Write 2–3 sentences on what the summary table shows — "
            "which averages stand out, how spread out (Std Dev) each variable is.")

# ----------------------------------------------------------------------
# TAB 5 — EDA
# ----------------------------------------------------------------------
with tabs[4]:
    st.header("Exploratory Data Analysis")
    st.caption("The heart of the project (30 marks). Each chart answers a business question. "
               "Write your interpretation in the slot beneath it.")

    # Chart 1: Support tickets vs churn
    st.subheader("1 · Support Tickets vs Churn")
    tmp = view.copy()
    tmp["Ticket Band"] = pd.cut(tmp["SupportTickets"], [-1, 1, 3, 6, 100],
                                labels=["0–1", "2–3", "4–6", "7+"])
    g = tmp.groupby("Ticket Band", observed=True)["Churned"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
    g.columns = ["Ticket Band", "Churn Rate (%)"]
    fig1 = px.bar(g, x="Ticket Band", y="Churn Rate (%)", text_auto=".0f",
                  color="Churn Rate (%)", color_continuous_scale="Reds")
    fig1.update_layout(height=380)
    st.plotly_chart(fig1, use_container_width=True)
    st.info("✍️ **YOUR INTERPRETATION (Chart 1):** What does the rising churn tell PixelPro "
            "about its support experience? What should the business do?")

    # Chart 2: CSAT vs churn
    st.subheader("2 · Satisfaction (CSAT) vs Churn")
    g2 = view.groupby("Churned")["CSAT_Score"].mean().reset_index()
    fig2 = px.bar(g2, x="Churned", y="CSAT_Score", text_auto=".2f",
                  color="Churned", color_discrete_map={"Yes": "#C0392B", "No": "#27AE60"})
    fig2.update_layout(height=360, yaxis_title="Average CSAT", showlegend=False)
    st.plotly_chart(fig2, use_container_width=True)
    st.info("✍️ **YOUR INTERPRETATION (Chart 2):** Why do satisfied customers stay? "
            "How could PixelPro lift CSAT?")

    # Chart 3 & 4: channel conversion + cost
    colA, colB = st.columns(2)
    with colA:
        st.subheader("3 · Conversion by Channel")
        g3 = view.groupby("AcquisitionChannel")["Converted"].apply(lambda s: (s == "Yes").mean() * 100).reset_index()
        g3.columns = ["Channel", "Conversion (%)"]
        g3 = g3.sort_values("Conversion (%)", ascending=False)
        fig3 = px.bar(g3, x="Conversion (%)", y="Channel", orientation="h", text_auto=".0f",
                      color="Conversion (%)", color_continuous_scale="Greens")
        fig3.update_layout(height=360, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig3, use_container_width=True)
    with colB:
        st.subheader("4 · Acquisition Cost by Channel")
        g4 = view.groupby("AcquisitionChannel")["MarketingSpend_USD"].mean().reset_index()
        g4.columns = ["Channel", "Avg Spend ($)"]
        g4 = g4.sort_values("Avg Spend ($)", ascending=False)
        fig4 = px.bar(g4, x="Avg Spend ($)", y="Channel", orientation="h", text_auto=".0f",
                      color="Avg Spend ($)", color_continuous_scale="Blues")
        fig4.update_layout(height=360, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig4, use_container_width=True)
    st.info("✍️ **YOUR INTERPRETATION (Charts 3 & 4):** Which channels give the best "
            "conversion for the lowest cost? Where should the marketing budget go?")

    # Chart 5: usage vs CSAT scatter
    st.subheader("5 · Engagement (Usage) vs Satisfaction")
    fig5 = px.scatter(view, x="MonthlyUsageHours", y="CSAT_Score", color="Churned",
                      color_discrete_map={"Yes": "#C0392B", "No": "#27AE60"},
                      trendline="ols", opacity=0.6)
    fig5.update_layout(height=400)
    st.plotly_chart(fig5, use_container_width=True)
    st.info("✍️ **YOUR INTERPRETATION (Chart 5):** Does higher usage go with higher "
            "satisfaction and lower churn? What does that mean for onboarding?")

    # Chart 6: plan revenue mix
    st.subheader("6 · Revenue by Plan Tier")
    g6 = view[view["Converted"] == "Yes"].groupby("PlanTier")["MonthlyRevenue_USD"].sum().reset_index()
    fig6 = px.pie(g6, names="PlanTier", values="MonthlyRevenue_USD", hole=0.45,
                  color_discrete_sequence=px.colors.sequential.Blues_r)
    fig6.update_layout(height=380)
    st.plotly_chart(fig6, use_container_width=True)
    st.info("✍️ **YOUR INTERPRETATION (Chart 6):** Which tier drives revenue? "
            "Is there an upsell opportunity?")

    # Correlation heatmap
    st.subheader("7 · Correlation Matrix")
    corr_df = view.copy()
    corr_df["Converted_num"] = (corr_df["Converted"] == "Yes").astype(int)
    corr_df["Churned_num"] = (corr_df["Churned"] == "Yes").astype(int)
    cols = ["TenureMonths", "MonthlyUsageHours", "SupportTickets", "CSAT_Score",
            "MarketingSpend_USD", "MonthlyRevenue_USD", "Converted_num", "Churned_num"]
    corr = corr_df[cols].corr()
    fig7 = px.imshow(corr, text_auto=".2f", aspect="auto",
                     color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
    fig7.update_layout(height=520)
    st.plotly_chart(fig7, use_container_width=True)
    st.info("✍️ **YOUR INTERPRETATION (Chart 7):** Point out the strongest positive and "
            "negative correlations (e.g. tickets vs CSAT) and what they mean.")

# ----------------------------------------------------------------------
# TAB 6 — CONCLUSION
# ----------------------------------------------------------------------
with tabs[5]:
    st.header("Conclusion & Recommendation")
    st.write("Bring the story together: based on the data, should PixelPro launch and scale, "
             "and what are the top priorities?")
    st.success(
        "The data points to three levers: reduce support friction (tickets drive churn), "
        "shift budget toward high-converting low-cost channels (referral, organic), and "
        "drive product engagement (usage supports satisfaction and retention)."
    )
    st.info("✍️ **YOUR SLOT:** Write your final recommendation in your own words — this is "
            "your strategic conclusion as the analyst. Make it decisive.")
    st.markdown("---")
    st.caption("PixelPro Analytics · Individual Project · MGB Data Analytics")
