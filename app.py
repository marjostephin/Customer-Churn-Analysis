
import streamlit as st
import textwrap
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.data_cleaning import prepare_dataset


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. COLOR PALETTE
# ============================================================

COLORS = {
    "background": "#061329",
    "sidebar": "#091A35",
    "panel": "#0D2441",
    "panel_inner": "#102B4C",
    "border": "#168BCB",
    "text": "#F4F7FB",
    "muted": "#B9C9DA",
    "cyan": "#18D5E7",
    "blue": "#39A9F5",
    "teal": "#13CDA5",
    "coral": "#F17891",
    "purple": "#B58AF0",
    "yellow": "#F0D34F",
}

CHURN_COLORS = {
    "Retained": COLORS["teal"],
    "Churned": COLORS["coral"],
}


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    .stApp {
        background: #061329;
        color: #F4F7FB;
    }

    [data-testid="stHeader"] {
        background: rgba(6, 19, 41, 0.96);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #091A35 0%, #0A1B38 72%, #0A2147 100%);
        border-right: 1px solid #1766A0;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.25rem;
    }

    [data-testid="stSidebar"] * {
        color: #EAF2FA;
    }

    /* Sidebar separators and section headings */
    [data-testid="stSidebar"] hr {
        border-color: #36516F;
        margin: .72rem 0;
    }

    .sidebar-section {
        color: #EAF2FA;
        font-size: 12px;
        font-weight: 800;
        letter-spacing: .4px;
        margin: 2px 0 6px 0;
    }

    /* Full-width sidebar navigation buttons */
    [data-testid="stSidebar"] [data-testid="stButton"] {
        width: 100%;
        margin: 0 !important;
        padding: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] > div {
        margin: 0 !important;
        padding: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button {
        width: 100%;
        min-height: 30px;
        height: 30px;
        display: flex;
        align-items: center;
        justify-content: flex-start !important;
        text-align: left;
        padding: 2px 10px;
        border-radius: 8px;
        border: 1px solid transparent;
        background: transparent;
        color: #EAF2FA;
        font-size: 13px;
        font-weight: 600;
        line-height: 1.15;
        transition: background .15s ease, border-color .15s ease;
    }

    /* Keep each navigation icon and its label on one shared left edge. */
    [data-testid="stSidebar"] [data-testid="stButton"] button > div {
        width: 100%;
        display: flex;
        align-items: center;
        justify-content: flex-start !important;
        gap: 11px;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button [data-testid="stIcon"],
    [data-testid="stSidebar"] [data-testid="stButton"] button svg {
        flex: 0 0 20px;
        width: 20px;
        height: 20px;
        margin: 0;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        flex: 1;
        text-align: left !important;
        margin: 0 !important;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        border-color: #267EAE;
        background: rgba(24, 119, 177, .20);
        color: #FFFFFF;
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(100deg, #08BBD0 0%, #087DD5 55%, #3937C9 100%);
        border: 1px solid #42C9F1;
        color: #FFFFFF;
        font-weight: 800;
        box-shadow: 0 3px 10px rgba(0, 137, 221, .20);
    }

    [data-testid="stSidebar"] [data-testid="stButton"] button p {
        color: inherit !important;
        font-size: 14px;
        font-weight: inherit;
        margin: 0;
    }

    /* Project feature checklist */
    .feature-list {
        display: flex;
        flex-direction: column;
        gap: 6px;
        margin: 2px 0 1px 0;
    }

    .feature-item {
        display: flex;
        align-items: center;
        gap: 8px;
        color: #E5EDF7;
        font-size: 11px;
        line-height: 1.2;
    }

    .feature-check {
        color: #28D5E5;
        font-size: 16px;
        font-weight: 900;
        width: 15px;
        flex: 0 0 15px;
    }

    .feature-item:nth-child(3n + 2) .feature-check { color: #75C8F5; }
    .feature-item:nth-child(3n) .feature-check { color: #A9A6FF; }

    /* Dataset information cards */
    .dataset-card {
        background: linear-gradient(145deg, #172B49 0%, #14243D 100%);
        border: 1px solid #314C6C;
        border-radius: 13px;
        padding: 10px 12px 9px 12px;
        margin: 6px 0;
        min-height: 66px;
        box-shadow: 0 3px 10px rgba(0,0,0,.10);
    }

    .dataset-card-label {
        color: #D4DFEB;
        font-size: 11px;
        margin-bottom: 4px;
    }

    .dataset-card-value {
        color: #F4F7FB;
        font-size: 22px;
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: .1px;
    }

    .sidebar-wave {
        position: relative;
        height: 88px;
        margin-top: 18px;
        overflow: hidden;
    }

    .sidebar-wave svg {
        position: absolute;
        width: 130%;
        height: 100%;
        left: -12%;
        bottom: 0;
    }

    .block-container {
        max-width: 1680px;
        padding-top: 0.8rem;
        padding-bottom: 1.5rem;
        padding-left: 1.6rem;
        padding-right: 1.6rem;
    }

    h1, h2, h3, h4 {
        color: #F4F7FB !important;
        letter-spacing: -0.35px;
    }

    p, label {
        color: #D2DDE9;
    }

    /* Header */
    .dashboard-header {
        position: relative;
        overflow: hidden;
        background: linear-gradient(
            108deg,
            #075B9C 0%,
            #073A83 37%,
            #123C9C 70%,
            #292080 100%
        );
        border: 1px solid #138DD1;
        border-radius: 15px;
        padding: 13px 25px;
        margin-bottom: 20px;
        min-height: 88px;
        box-shadow: 0 5px 18px rgba(0, 72, 145, 0.15);
    }

    .dashboard-header:after {
        content: "";
        position: absolute;
        width: 46%;
        height: 88px;
        right: -2%;
        bottom: -53px;
        border-top: 3px solid rgba(25, 207, 241, 0.72);
        border-radius: 50%;
        box-shadow: 0 -8px 0 -6px rgba(112, 76, 245, 0.65);
        transform: rotate(-10deg);
        pointer-events: none;
    }

    .dashboard-title {
        color: #FFFFFF;
        font-size: 33px;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 6px 0;
        letter-spacing: -0.65px;
    }

    /* Page headings stay visually secondary to the main dashboard title. */
    [data-testid="stTitle"] h1 {
        font-size: 28px !important;
        line-height: 1.16 !important;
        font-weight: 800 !important;
        letter-spacing: -0.35px !important;
        margin-top: 0.15rem !important;
        margin-bottom: 0.35rem !important;
    }

    @media (max-width: 900px) {
        [data-testid="stTitle"] h1 {
            font-size: 24px !important;
        }
    }
    .header-brand { display:flex; align-items:center; gap:22px; position:relative; z-index:1; }
    .header-logo { width:62px; height:62px; flex:0 0 62px; }

    .dashboard-subtitle {
        color: #E8EFF8;
        font-size: 14px;
        line-height: 1.4;
        margin: 0;
    }

    /* Sidebar brand and decorative elements */
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 22px;
        font-weight: 800;
        color: #F4F7FB;
        line-height: 1.25;
    }
    .brand-icon { width: 43px; height: 43px; color: #20D5E7; flex: 0 0 43px; }

    .sidebar-subtitle {
        font-size: 13px;
        color: #B9C9DA;
        line-height: 1.5;
        margin-top: 5px;
    }

    .sidebar-section {
        color: #EAF2FA;
        font-size: 13px;
        font-weight: 800;
        letter-spacing: 0.5px;
        margin: 4px 0 10px 0;
    }

    /* KPI cards */
    .kpi-card {
        border: 1px solid var(--accent);
        background: var(--card-bg);
        border-radius: 12px;
        min-height: 100px;
        padding: 8px 6px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        box-sizing: border-box;
    }

    .kpi-icon {
        width: 37px;
        height: 37px;
        margin-bottom: 4px;
        color: var(--accent);
    }
    .kpi-icon svg, .summary-icon svg, .takeaway-icon svg, .brand-icon svg {
        width: 100%;
        height: 100%;
        display: block;
    }

    .kpi-label {
        color: #EAF1F8;
        font-size: 11px;
        line-height: 1.3;
        margin-bottom: 4px;
    }

    .kpi-value {
        color: #F7FAFD;
        font-size: 23px;
        line-height: 1.2;
        font-weight: 800;
        white-space: nowrap;
    }

    /* Thin separators between major sections */
    .section-divider {
        height: 1px;
        width: 100%;
        background: linear-gradient(
            90deg,
            rgba(19, 157, 222, 0.10),
            rgba(63, 157, 221, 0.85),
            rgba(19, 157, 222, 0.10)
        );
        margin: 18px 0 20px 0;
    }

    /* Main content panels */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(145deg, #0D294A 0%, #0A1E38 100%);
        border: 1px solid #167DB8 !important;
        border-radius: 13px !important;
        padding: 12px 13px 10px 13px;
        box-shadow: 0 4px 13px rgba(0, 70, 130, 0.08);
    }

    .panel-heading {
        color: #F4F7FB;
        font-size: 21px;
        font-weight: 800;
        line-height: 1.25;
        margin: 0 0 2px 0;
    }

    .panel-subheading {
        color: #C1D0DF;
        font-size: 12px;
        margin-bottom: 3px;
    }

    .panel-heading-flex { display:flex; align-items:center; gap:12px; }
    .heading-icon { display:inline-flex; width:38px; height:38px; flex:0 0 38px; }
    .heading-icon svg { width:100%; height:100%; }
    .heading-icon.cyan { color:#19D5E6; }
    .distribution-layout { display:grid; grid-template-columns:minmax(0, 1.25fr) minmax(120px, .75fr); align-items:center; gap:6px; }
    .distribution-legend { border-left:1px solid #54718E; padding:8px 0 8px 18px; }
    .legend-item { display:flex; align-items:flex-start; gap:9px; margin:12px 0 20px 0; color:#F4F7FB; font-size:13px; font-weight:700; }
    .legend-dot { width:16px; height:16px; border-radius:50%; margin-top:2px; flex:0 0 16px; }
    .legend-sub { color:#D3DFEB; font-size:11px; font-weight:400; margin-top:2px; }
    .panel-heading-flex { margin-bottom:3px; }
    .summary-content { min-width:0; }

    /* Business summary rows */
    .summary-row {
        display: flex;
        align-items: center;
        gap: 11px;
        background: linear-gradient(110deg, #112D50, #102743);
        border: 1px solid #2779B5;
        border-radius: 10px;
        min-height: 69px;
        padding: 8px 10px;
        margin: 8px 0;
        box-sizing: border-box;
    }

    .summary-icon {
        width: 58px;
        min-width: 58px;
        height: 62px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: linear-gradient(145deg, #1A3D70, #112C50);
        padding: 12px;
        box-sizing: border-box;
    }
    .summary-icon svg { width: 100%; height: 100%; }
    .summary-row:nth-of-type(2) .summary-icon { background: linear-gradient(145deg,#24366C,#17284E); }
    .summary-row:nth-of-type(3) .summary-icon { background: linear-gradient(145deg,#0B4B4A,#103B49); }

    .summary-title {
        font-size: 13px;
        font-weight: 800;
        margin-bottom: 2px;
    }

    .summary-text {
        color: #E4ECF5;
        font-size: 11px;
        line-height: 1.4;
    }

    /* Takeaways */
    .takeaway-card {
        display: flex;
        align-items: center;
        gap: 11px;
        min-height: 70px;
        padding: 10px 12px;
        border: 1px solid #1599C9;
        border-radius: 10px;
        background: linear-gradient(145deg, #0F3155, #0B2442);
        box-sizing: border-box;
    }

    .takeaway-icon {
        width: 40px;
        min-width: 40px;
        height: 40px;
        color: #20D5E7;
    }

    .takeaway-text {
        color: #F0F4F8;
        font-size: 12px;
        line-height: 1.4;
    }

    .takeaway-heading {
        display:flex;
        align-items:center;
        gap:12px;
        font-size: 22px;
        font-weight: 800;
        color: #F4F7FB;
        margin: 0 0 10px 0;
    }
    .takeaway-heading-icon { width:36px; height:36px; color:#9CCBFF; }
    .sidebar-wave { position:relative; height:90px; margin-top:26px; overflow:hidden; }
    .sidebar-wave svg { position:absolute; width:125%; height:100%; left:-10%; bottom:0; }

    .section-kicker {
        color: #76C6DE;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 1.8px;
        margin-bottom: 3px;
    }

    .section-description {
        color: #AFC0D1;
        font-size: 13px;
        margin-top: -7px;
        margin-bottom: 15px;
    }

    .footer {
        color: #8298AE;
        font-size: 11px;
        text-align: center;
        padding: 15px 0 2px 0;
        border-top: 1px solid #1B4770;
        margin-top: 20px;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #365675;
        border-radius: 9px;
    }

    [data-testid="stMetric"] {
        background: #102A49;
        border: 1px solid #28577D;
        padding: 11px;
        border-radius: 9px;
    }

    div[data-testid="stRadio"] label {
        font-size: 14px;
    }


    /* Data Explorer page */
    .explorer-kpi {
        display:flex;
        align-items:center;
        gap:12px;
        min-height:82px;
        padding:12px 14px;
        border:1px solid var(--accent);
        border-radius:12px;
        background:var(--card-bg);
        box-sizing:border-box;
    }
    .explorer-kpi-icon {
        width:38px;
        min-width:38px;
        height:38px;
        display:flex;
        align-items:center;
        justify-content:center;
        border-right:1px solid var(--accent);
        padding-right:10px;
        color:var(--accent);
        font-size:27px;
    }
    .explorer-kpi-label {
        color:#DCE8F5;
        font-size:12px;
        line-height:1.3;
        margin-bottom:3px;
    }
    .explorer-kpi-value {
        color:#FFFFFF;
        font-size:25px;
        font-weight:800;
        line-height:1.1;
    }
    .explorer-section-title {
        display:flex;
        align-items:center;
        gap:10px;
        color:#F4F7FB;
        font-size:18px;
        font-weight:800;
        line-height:1.25;
        min-height:28px;
        margin:0 0 3px 0;
    }
    .explorer-section-icon {
        color:#F4F7FB !important;
        flex:0 0 auto;
    }
    .explorer-section-subtitle {
        color:#B9C9DA;
        font-size:11px;
        line-height:1.35;
        min-height:30px;
        margin:0 0 8px 0;
    }
    /* Consistent Streamlit bordered cards for the three EDA panels. */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background:#0B1428;
        border:1px solid #3B4558 !important;
        border-radius:13px !important;
        padding:12px !important;
        box-shadow:0 4px 13px rgba(0,70,130,.08);
    }
    .explorer-panel {
        width:100%;
        box-sizing:border-box;
    }
    .explorer-table-note {
        color:#B9C9DA;
        font-size:11px;
        margin:0 0 8px 0;
    }

    @media (max-width: 1000px) {
        .dashboard-title { font-size: 26px; }
        .panel-heading { font-size: 18px; }
        .kpi-value { font-size: 19px; }
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. LOAD AND VALIDATE DATA
# ============================================================

@st.cache_data
def load_data():
    return prepare_dataset("data/customer_churn.csv")


try:
    df = load_data()
except Exception as error:
    st.error(f"Unable to load the customer dataset: {error}")
    st.info("Check that data/customer_churn.csv exists and is readable.")
    st.stop()

if df.empty:
    st.error("The dataset is empty.")
    st.stop()

required_columns = [
    "customerID", "Churn", "Churn_Flag", "Contract",
    "PaymentMethod", "tenure", "MonthlyCharges", "TotalCharges"
]
missing_columns = [column for column in required_columns if column not in df.columns]

if missing_columns:
    st.error(f"Required columns are missing: {', '.join(missing_columns)}")
    st.stop()

for column in ["Churn_Flag", "tenure", "MonthlyCharges", "TotalCharges"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")


# ============================================================
# 5. CALCULATE METRICS AND BUSINESS FINDINGS
# ============================================================

total_customers = len(df)
churned_customers = int(df["Churn"].eq("Yes").sum())
retained_customers = int(df["Churn"].eq("No").sum())

churn_rate = churned_customers / total_customers * 100 if total_customers else 0
retention_rate = retained_customers / total_customers * 100 if total_customers else 0

average_tenure = df["tenure"].mean()
average_monthly_charges = df["MonthlyCharges"].mean()

contract_summary = (
    df.groupby("Contract", dropna=False)
      .agg(
          Total_Customers=("customerID", "count"),
          Churned_Customers=("Churn_Flag", "sum")
      )
      .reset_index()
)
contract_summary["Churn_Rate"] = (
    contract_summary["Churned_Customers"]
    / contract_summary["Total_Customers"].replace(0, pd.NA) * 100
)
contract_summary = contract_summary.dropna(subset=["Churn_Rate"])

payment_summary = (
    df.groupby("PaymentMethod", dropna=False)
      .agg(
          Total_Customers=("customerID", "count"),
          Churned_Customers=("Churn_Flag", "sum")
      )
      .reset_index()
)
payment_summary["Churn_Rate"] = (
    payment_summary["Churned_Customers"]
    / payment_summary["Total_Customers"].replace(0, pd.NA) * 100
)
payment_summary = payment_summary.dropna(subset=["Churn_Rate"])

highest_contract = (
    contract_summary.sort_values("Churn_Rate", ascending=False).iloc[0]
    if not contract_summary.empty else None
)
highest_payment = (
    payment_summary.sort_values("Churn_Rate", ascending=False).iloc[0]
    if not payment_summary.empty else None
)

churned_avg_tenure = df.loc[df["Churn"].eq("Yes"), "tenure"].mean()
retained_avg_tenure = df.loc[df["Churn"].eq("No"), "tenure"].mean()


# ============================================================
# 6. HELPER FUNCTIONS
# ============================================================

def style_chart(fig, height=330):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Arial", color="#E7EEF6", size=11),
        margin=dict(l=10, r=10, t=20, b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )
    fig.update_xaxes(showgrid=False, zeroline=False, color="#B5C4D4")
    fig.update_yaxes(
        gridcolor="rgba(100,160,205,0.16)",
        zeroline=False,
        color="#B5C4D4"
    )
    return fig


# Inline SVG icons keep the look consistent in Chrome, Edge and Streamlit Cloud.
ICON = {
    "logo": '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="5" y="36" width="13" height="23" rx="3" fill="#17D7C6"/><rect x="25" y="20" width="13" height="39" rx="3" fill="#F4D84E"/><rect x="45" y="5" width="13" height="54" rx="3" fill="#F17CA5"/></svg>',
    "people": '<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="24" cy="19" r="10" fill="currentColor"/><circle cx="44" cy="23" r="8" fill="currentColor" opacity=".9"/><path d="M5 52c1-12 8-19 19-19s18 7 19 19v3H5z" fill="currentColor"/><path d="M39 36c11-3 20 4 21 16v3H46v-3c0-7-2-12-7-16z" fill="currentColor" opacity=".9"/></svg>',
    "churn": '<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="25" cy="18" r="10" fill="currentColor"/><path d="M6 53c1-12 8-19 19-19s18 7 19 19v2H6z" fill="currentColor"/><path d="m45 17 13 13m0-13L45 30" stroke="currentColor" stroke-width="5" stroke-linecap="round"/></svg>',
    "retention": '<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="25" cy="18" r="10" fill="currentColor"/><path d="M6 53c1-12 8-19 19-19s18 7 19 19v2H6z" fill="currentColor"/><circle cx="48" cy="43" r="13" fill="currentColor"/><path d="m42 43 4 4 8-9" stroke="#07304A" stroke-width="3.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "calendar": '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="9" y="13" width="46" height="43" rx="6" fill="none" stroke="currentColor" stroke-width="5"/><path d="M20 7v13M44 7v13M10 27h44" stroke="currentColor" stroke-width="5" stroke-linecap="round"/><path d="M21 36h6m9 0h6m-21 10h6m9 0h6" stroke="currentColor" stroke-width="4" stroke-linecap="round"/></svg>',
    "coins": '<svg viewBox="0 0 64 64" aria-hidden="true"><ellipse cx="30" cy="14" rx="17" ry="7" fill="currentColor"/><path d="M13 14v9c0 4 8 7 17 7s17-3 17-7v-9M13 29v9c0 4 8 7 17 7 4 0 8-.6 11-2" fill="currentColor"/><path d="M13 29c0 4 8 7 17 7s17-3 17-7M13 44v7c0 4 8 7 17 7 4 0 8-.6 11-2" fill="none" stroke="currentColor" stroke-width="4"/><ellipse cx="48" cy="42" rx="12" ry="5" fill="currentColor"/><path d="M36 42v10c0 3 5 5 12 5s12-2 12-5V42" fill="currentColor"/></svg>',
    "pie": '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M29 5a27 27 0 1 0 30 30H29z" fill="currentColor"/><path d="M36 5v23h23A27 27 0 0 0 36 5z" fill="currentColor" opacity=".85"/></svg>',
    "briefcase": '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="5" y="20" width="54" height="37" rx="6" fill="currentColor"/><path d="M22 20v-7a4 4 0 0 1 4-4h12a4 4 0 0 1 4 4v7" fill="none" stroke="currentColor" stroke-width="6"/><path d="M5 34h54M27 32v7h10v-7" fill="none" stroke="#07304A" stroke-width="4"/></svg>',
    "insight": '<svg viewBox="0 0 64 64" aria-hidden="true"><rect x="7" y="39" width="11" height="19" rx="2" fill="currentColor"/><rect x="25" y="25" width="11" height="33" rx="2" fill="currentColor"/><rect x="43" y="8" width="11" height="50" rx="2" fill="currentColor"/></svg>',
    "target": '<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="28" cy="36" r="22" fill="none" stroke="currentColor" stroke-width="5"/><circle cx="28" cy="36" r="12" fill="none" stroke="currentColor" stroke-width="5"/><circle cx="28" cy="36" r="3" fill="currentColor"/><path d="m27 37 27-27m-12 1h12v12" fill="none" stroke="currentColor" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "bulb": '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M32 5a19 19 0 0 0-11 35c4 3 5 7 5 10h12c0-3 1-7 5-10A19 19 0 0 0 32 5z" fill="none" stroke="currentColor" stroke-width="5"/><path d="M25 55h14M27 61h10" stroke="currentColor" stroke-width="4" stroke-linecap="round"/></svg>',
    "trend": '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M7 49 25 31l11 10L57 16M40 16h17v17" fill="none" stroke="currentColor" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    "users": '<svg viewBox="0 0 64 64" aria-hidden="true"><circle cx="22" cy="20" r="10" fill="currentColor"/><circle cx="44" cy="22" r="9" fill="currentColor"/><path d="M3 54c1-12 8-19 19-19s18 7 19 19v3H3zM37 38c12-4 23 4 24 16v3H43v-3c0-7-2-12-6-16z" fill="currentColor"/></svg>',
    "rocket": '<svg viewBox="0 0 64 64" aria-hidden="true"><path d="M38 7c10-5 19-4 19-4s1 9-4 19L34 45 19 30z" fill="currentColor"/><circle cx="43" cy="17" r="6" fill="#07304A"/><path d="m19 30-9 3-6 13 16-2m14 1-3 9-13 6 2-16" fill="currentColor"/><path d="M10 54c-3 4-3 7-3 7s5 0 8-3" fill="none" stroke="currentColor" stroke-width="4" stroke-linecap="round"/></svg>',
}


def render_kpi(icon, label, value, accent, background):
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent:{accent}; --card-bg:{background};">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_summary(icon, title, description, title_color):
    st.markdown(
        f"""
        <div class="summary-row">
            <div class="summary-icon" style="color:{title_color};">{icon}</div>
            <div class="summary-content">
                <div class="summary-title" style="color:{title_color};">{title}</div>
                <div class="summary-text">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_takeaway(icon, text, icon_color="#20D5E7"):
    st.markdown(
        f"""
        <div class="takeaway-card">
            <div class="takeaway-icon" style="color:{icon_color};">{icon}</div>
            <div class="takeaway-text">{text}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_divider():
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


# ============================================================
# 7. SIDEBAR
# ============================================================

with st.sidebar:
    # Brand block
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <span class="brand-icon">{ICON['logo']}</span>
            <span>Churn Analytics</span>
        </div>
        <div class="sidebar-subtitle">
            Customer Intelligence<br>Platform
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-section">NAVIGATION</div>',
        unsafe_allow_html=True
    )

    # Full-width navigation with Material icons matching the reference:
    # home, database, analytics chart and people.
    nav_items = [
        ("Overview", ":material/home:"),
        ("Data Explorer", ":material/database:"),
        ("Churn Analysis", ":material/bar_chart:"),
        ("Customer Insights", ":material/groups:"),
    ]

    if "dashboard_page" not in st.session_state:
        st.session_state["dashboard_page"] = "Overview"

    for nav_label, nav_icon in nav_items:
        is_active = st.session_state["dashboard_page"] == nav_label
        if st.button(
            nav_label,
            key=f"nav_button_{nav_label.lower().replace(' ', '_')}",
            type="primary" if is_active else "secondary",
            icon=nav_icon,
            use_container_width=True
        ):
            st.session_state["dashboard_page"] = nav_label
            st.rerun()

    page = st.session_state["dashboard_page"]

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-section">PROJECT FEATURES</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        """
        <div class="feature-list">
            <div class="feature-item"><span class="feature-check">✓</span><span>EDA &amp; Data Exploration</span></div>
            <div class="feature-item"><span class="feature-check">✓</span><span>Churn Pattern Analysis</span></div>
            <div class="feature-item"><span class="feature-check">✓</span><span>Customer Segmentation</span></div>
            <div class="feature-item"><span class="feature-check">✓</span><span>Interactive Visualizations</span></div>
            <div class="feature-item"><span class="feature-check">✓</span><span>Business Recommendations</span></div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.markdown(
        '<div class="sidebar-section">DATASET INFORMATION</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f"""
        <div class="dataset-card">
            <div class="dataset-card-label">Total Records</div>
            <div class="dataset-card-value">{total_customers:,}</div>
        </div>
        <div class="dataset-card">
            <div class="dataset-card-label">Total Columns</div>
            <div class="dataset-card-value">{len(df.columns)}</div>
        </div>
        <div class="sidebar-wave">
            <svg viewBox="0 0 300 90" preserveAspectRatio="none" aria-hidden="true">
                <path d="M-8 76 C48 22 98 26 148 54 S238 82 310 8"
                      fill="none" stroke="#0879D8" stroke-width="3" opacity=".9"/>
                <path d="M-8 88 C55 40 108 43 160 66 S245 83 310 22"
                      fill="none" stroke="#3436C2" stroke-width="2" opacity=".9"/>
                <path d="M-8 91 C55 54 110 54 166 74 S246 88 310 39"
                      fill="none" stroke="#12C6E8" stroke-width="1.5" opacity=".65"/>
            </svg>
        </div>
        """,
        unsafe_allow_html=True
    )


# 8. HEADER
# ============================================================

st.markdown(
    f"""
    <div class="dashboard-header">
        <div class="header-brand">
            <div class="header-logo">{ICON['logo']}</div>
            <div>
                <div class="dashboard-title">Customer Churn Analytics</div>
                <div class="dashboard-subtitle">
                    Understand customer behavior &nbsp; | &nbsp;
                    Discover churn patterns &nbsp; | &nbsp;
                    Improve customer retention
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 9. OVERVIEW PAGE
# ============================================================

if page == "Overview":

    # KPI cards
    kpi_columns = st.columns(5, gap="small")
    kpi_data = [
        (ICON["people"], "Total Customers", f"{total_customers:,}", "#42C6E7", "linear-gradient(145deg,#103B60,#0B2A49)"),
        (ICON["churn"], "Churned Customers", f"{churned_customers:,}", "#F17D95", "linear-gradient(145deg,#47283F,#2D243D)"),
        (ICON["retention"], "Retention Rate", f"{retention_rate:.1f}%", "#1BD5AE", "linear-gradient(145deg,#104C4A,#103842)"),
        (ICON["calendar"], "Average Tenure", f"{average_tenure:.1f} months" if pd.notna(average_tenure) else "N/A", "#B69AEF", "linear-gradient(145deg,#302B59,#202B4B)"),
        (ICON["coins"], "Avg. Monthly Charges", f"${average_monthly_charges:.2f}" if pd.notna(average_monthly_charges) else "N/A", "#E8CB60", "linear-gradient(145deg,#49412A,#292F3B)"),
    ]

    for column, item in zip(kpi_columns, kpi_data):
        with column:
            render_kpi(*item)

    # Separator between KPI row and analysis panels
    render_divider()

    # Distribution and business summary
    distribution_col, summary_col = st.columns([0.95, 1.22], gap="medium")

    with distribution_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-heading panel-heading-flex"><span class="heading-icon cyan">{ICON["pie"]}</span>Customer Distribution</div>
                <div class="panel-subheading">
                    Overall customer base: Retained vs Churned
                </div>
                """,
                unsafe_allow_html=True
            )

            chart_col, legend_col = st.columns([1.22, 0.78], gap="small")

            with chart_col:
                donut = go.Figure(
                    data=[
                        go.Pie(
                            labels=["Retained", "Churned"],
                            values=[retained_customers, churned_customers],
                            hole=0.58,
                            sort=False,
                            direction="clockwise",
                            marker=dict(
                                colors=[CHURN_COLORS["Retained"], CHURN_COLORS["Churned"]],
                                line=dict(color="#0D2441", width=2)
                            ),
                            textinfo="percent",
                            textposition="inside",
                            textfont=dict(color="#FFFFFF", size=14),
                            hovertemplate="%{label}: %{value:,} customers (%{percent})<extra></extra>"
                        )
                    ]
                )
                donut.update_layout(
                    template="plotly_dark",
                    height=250,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    showlegend=False,
                    margin=dict(l=0, r=0, t=0, b=0),
                    annotations=[dict(
                        text=f"<b>{total_customers:,}</b><br>Customers",
                        x=0.5, y=0.5, showarrow=False,
                        font=dict(size=17, color="#F4F7FB")
                    )]
                )
                st.plotly_chart(donut, use_container_width=True, config={"displayModeBar": False})

            with legend_col:
                st.markdown(
                    f"""
                    <div class="distribution-legend">
                        <div class="legend-item">
                            <span class="legend-dot" style="background:#13CDA5;"></span>
                            <div>Retained Customers<div class="legend-sub">{retained_customers:,} ({retention_rate:.1f}%)</div></div>
                        </div>
                        <div class="legend-item">
                            <span class="legend-dot" style="background:#F17891;"></span>
                            <div>Churned Customers<div class="legend-sub">{churned_customers:,} ({churn_rate:.1f}%)</div></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    with summary_col:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="panel-heading panel-heading-flex"><span class="heading-icon cyan">{ICON["briefcase"]}</span>Business Summary</div>
                <div class="panel-subheading">
                    Key findings and recommended business actions
                </div>
                """,
                unsafe_allow_html=True
            )

            render_summary(
                ICON["insight"],
                "Key Insight",
                f"A significant portion of customers ({churn_rate:.1f}%) are churning, "
                "indicating opportunities to improve retention.",
                "#39D0E5"
            )

            if highest_contract is not None and highest_payment is not None:
                drivers_text = (
                    f"Higher churn is observed among {highest_contract['Contract']} "
                    f"customers ({highest_contract['Churn_Rate']:.1f}%) and "
                    f"{highest_payment['PaymentMethod']} users "
                    f"({highest_payment['Churn_Rate']:.1f}%)."
                )
            else:
                drivers_text = (
                    "Compare churn across contract types and payment methods "
                    "to identify customer groups that may need attention."
                )

            render_summary(
                ICON["target"],
                "Possible Drivers",
                drivers_text,
                "#C49AF0"
            )

            render_summary(
                ICON["bulb"],
                "Recommendation",
                "Strengthen early engagement, promote longer-term contracts "
                "and review pricing/service experience.",
                "#53DDC5"
            )

    # Clear separation before takeaways
    render_divider()

    st.markdown(
        f'<div class="takeaway-heading"><span class="takeaway-heading-icon">{ICON["insight"]}</span>Key Takeaways</div>',
        unsafe_allow_html=True
    )

    if pd.notna(churned_avg_tenure) and pd.notna(retained_avg_tenure):
        tenure_takeaway = (
            "Retention is higher among longer-tenure customers. "
            f"Average tenure is {retained_avg_tenure:.1f} months for retained "
            f"customers and {churned_avg_tenure:.1f} months for churned customers."
        )
    else:
        tenure_takeaway = (
            "Review tenure patterns to identify when customers are most likely to leave."
        )

    takeaway_columns = st.columns(3, gap="medium")

    with takeaway_columns[0]:
        render_takeaway(ICON["trend"], tenure_takeaway, "#18D5E7")

    with takeaway_columns[1]:
        render_takeaway(
            ICON["users"],
            "Contract type and payment method influence observed churn behavior.",
            "#F1D64F"
        )

    with takeaway_columns[2]:
        render_takeaway(
            ICON["rocket"],
            "Focus on proactive retention and customer engagement.",
            "#15D4C1"
        )


# ============================================================
# 10. DATA EXPLORER PAGE
# ============================================================

elif page == "Data Explorer":

    st.markdown('<div class="section-kicker">DATA EXPLORATION</div>', unsafe_allow_html=True)
    st.title("Customer Data Explorer")
    st.markdown(
        '<div class="section-description">Inspect customer records and review dataset quality.</div>',
        unsafe_allow_html=True
    )

    # Dataset quality metrics are calculated from the currently loaded dataframe.
    total_rows = len(df)
    total_columns = len(df.columns)
    missing_total = int(df.isna().sum().sum())
    duplicate_total = int(df.duplicated().sum())

    explorer_kpis = [
        (ICON["people"], "Total Rows", f"{total_rows:,}", "#42C6E7",
         "linear-gradient(145deg,#103B60,#0B2A49)"),
        (ICON["pie"], "Total Columns", f"{total_columns:,}", "#B69AEF",
         "linear-gradient(145deg,#302B59,#202B4B)"),
        (ICON["retention"], "Missing Values", f"{missing_total:,}", "#1BD5AE",
         "linear-gradient(145deg,#104C4A,#103842)"),
        (ICON["coins"], "Duplicate Records", f"{duplicate_total:,}", "#E8CB60",
         "linear-gradient(145deg,#49412A,#292F3B)"),
    ]

    metric_columns = st.columns(4, gap="small")
    for metric_col, metric in zip(metric_columns, explorer_kpis):
        with metric_col:
            render_kpi(*metric)

    render_divider()

    # Dataset preview with customer ID search.
    st.markdown(
        '<div class="explorer-section-title">▦ &nbsp; Dataset Preview</div>',
        unsafe_allow_html=True
    )
    search_value = st.text_input(
        "Search by customer ID",
        placeholder="Enter a customer ID...",
        key="explorer_customer_search"
    )

    display_df = df.copy()
    if search_value:
        display_df = display_df[
            display_df["customerID"].astype(str).str.contains(
                search_value, case=False, na=False, regex=False
            )
        ]

    st.markdown(
        f'<div class="explorer-table-note">Showing {min(100, len(display_df)):,} of {len(display_df):,} matching records.</div>',
        unsafe_allow_html=True
    )
    st.dataframe(
        display_df.head(100),
        use_container_width=True,
        height=300,
        hide_index=False
    )

    render_divider()

    # Data Explorer analysis layout:
    # 1. Column Information (full width)
    # 2. Numerical and Categorical Columns Summary (side by side)
    # 3. Missing Values and Duplicate Value Analysis (side by side)

    column_info = pd.DataFrame({
        "Column Name": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Non-Null Count": df.notna().sum().values,
        "Unique Values": df.nunique(dropna=True).values
    })

    # Separate true measurements from numeric-coded categorical fields.
    numeric_df = df.select_dtypes(include="number").copy()
    numeric_exclusions = [
        column for column in ["SeniorCitizen", "Churn_Flag"]
        if column in numeric_df.columns
    ]
    numeric_df = numeric_df.drop(columns=numeric_exclusions, errors="ignore")
    numeric_columns = numeric_df.columns.tolist()

    if not numeric_df.empty:
        statistical_summary = numeric_df.describe().T
        statistical_summary["Median"] = numeric_df.median()
        statistical_summary = statistical_summary[
            ["count", "mean", "std", "min", "Median", "max"]
        ].reset_index().rename(columns={
            "index": "Column",
            "count": "Count",
            "mean": "Mean",
            "std": "Std",
            "min": "Min",
            "max": "Max"
        })
    else:
        statistical_summary = pd.DataFrame(
            columns=["Column", "Count", "Mean", "Std", "Min", "Median", "Max"]
        )

    # Include pandas StringDtype columns and numeric-coded categories.
    categorical_columns = df.select_dtypes(
        include=["object", "string", "category", "bool"]
    ).columns.tolist()

    for categorical_column in ["SeniorCitizen"]:
        if categorical_column in df.columns and categorical_column not in categorical_columns:
            categorical_columns.append(categorical_column)

    categorical_columns = [
        column for column in categorical_columns
        if column.lower() not in ["customerid", "customer_id", "id", "churn_flag"]
    ]

    def get_category_series(column):
        """Return display-friendly values for categorical analysis."""
        values = df[column].copy()
        if column == "SeniorCitizen":
            values = values.map({0: "No", 1: "Yes"}).fillna(values.astype("string"))
        return values.astype("string").fillna("Missing")

    categorical_summary_rows = []
    for column in categorical_columns:
        category_values = get_category_series(column)
        value_counts = category_values.value_counts()
        if not value_counts.empty:
            categorical_summary_rows.append({
                "Column": column,
                "Unique Values": int(category_values.nunique(dropna=True)),
                "Top Category": str(value_counts.index[0]),
                "Frequency": int(value_counts.iloc[0]),
                "Percentage": f"{(value_counts.iloc[0] / total_rows) * 100:.1f}%"
            })
    categorical_summary = pd.DataFrame(categorical_summary_rows)

    missing_by_column = (
        df.isna().sum()
        .rename("Missing Values")
        .reset_index()
    )
    missing_by_column.columns = ["Column", "Missing Values"]
    missing_by_column = missing_by_column[
        missing_by_column["Missing Values"] > 0
    ].sort_values("Missing Values", ascending=False)

    # Distinguish fully duplicated rows from repeated customer identifiers.
    duplicate_rows = int(df.duplicated().sum())
    duplicate_customer_ids = (
        int(df["customerID"].duplicated().sum())
        if "customerID" in df.columns else None
    )
    unique_records = total_rows - duplicate_rows

    # 1. Column Information - full-width table.
    with st.container(border=True):
        st.markdown(
            '<div class="explorer-section-title"><span class="explorer-section-icon">ⓘ</span> Column Information</div>'
            '<div class="explorer-section-subtitle">Data type, non-null count and unique values.</div>',
            unsafe_allow_html=True
        )
        st.dataframe(
            column_info,
            use_container_width=True,
            height=250,
            hide_index=True
        )

    # 2. Numerical and Categorical summaries - side by side.
    numerical_panel, categorical_panel = st.columns([1, 1], gap="medium")

    with numerical_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="explorer-section-title"><span class="explorer-section-icon">▥</span> Numerical Columns Summary</div>'
                '<div class="explorer-section-subtitle">Statistical measures and distribution of numerical features.</div>',
                unsafe_allow_html=True
            )
            if statistical_summary.empty:
                st.info("No numerical measurement columns are available.")
            else:
                st.dataframe(
                    statistical_summary.round(2),
                    use_container_width=True,
                    height=190,
                    hide_index=True
                )

                selected_numeric_column = st.selectbox(
                    "Select numerical feature",
                    options=["All"] + numeric_columns,
                    index=0,
                    key="explorer_numeric_feature"
                )

                numeric_display_columns = (
                    numeric_columns if selected_numeric_column == "All"
                    else [selected_numeric_column]
                )
                # Each numerical distribution gets its own bordered card.
                # Charts are stacked vertically rather than sharing one row.
                for numeric_feature in numeric_display_columns:
                    with st.container(border=True):
                        st.markdown(
                            f'<div style="font-size:14px;font-weight:700;'
                            f'color:#E7EEF6;margin:2px 0 4px 2px;">'
                            f'{numeric_feature.replace("_", " ").title()}</div>',
                            unsafe_allow_html=True
                        )
                        distribution_fig = px.histogram(
                            df,
                            x=numeric_feature,
                            nbins=18,
                            color_discrete_sequence=["#78C9D9"],
                            labels={numeric_feature: numeric_feature.replace("_", " ").title()}
                        )
                        distribution_fig.update_traces(
                            marker_line_color="rgba(255,255,255,0.25)",
                            marker_line_width=0.5
                        )
                        distribution_fig.update_layout(
                            template="plotly_dark",
                            height=300,
                            paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(family="Arial", color="#E7EEF6", size=11),
                            margin=dict(l=12, r=12, t=8, b=42),
                            showlegend=False,
                            xaxis_title=numeric_feature.replace("_", " ").title(),
                            yaxis_title="Customer Count"
                        )
                        distribution_fig.update_xaxes(showgrid=True, gridcolor="rgba(100,160,205,0.16)")
                        distribution_fig.update_yaxes(showgrid=True, gridcolor="rgba(100,160,205,0.16)")
                        st.plotly_chart(distribution_fig, use_container_width=True, config={"displayModeBar": False})

    with categorical_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="explorer-section-title"><span class="explorer-section-icon">♟</span> Categorical Columns Summary</div>'
                '<div class="explorer-section-subtitle">Unique values, most frequent category and distribution.</div>',
                unsafe_allow_html=True
            )
            if categorical_summary.empty:
                st.info("No categorical columns are available for summary.")
            else:
                st.dataframe(
                    categorical_summary,
                    use_container_width=True,
                    height=190,
                    hide_index=True
                )

                default_category = (
                    "InternetService" if "InternetService" in categorical_columns
                    else categorical_columns[0]
                )
                selected_categorical_column = st.selectbox(
                    "Select categorical feature",
                    options=["All"] + categorical_columns,
                    index=0,
                    key="explorer_categorical_feature"
                )

                # All mode: four compact, equally sized chart cards in a 2x2 grid.
                # Donuts are kept large on the left; legends stay vertically aligned
                # on the right within a fixed-height Plotly canvas.
                if selected_categorical_column == "All":
                    all_category_columns = [
                        column for column in [
                            "Contract", "PaymentMethod",
                            "InternetService", "gender"
                        ] if column in categorical_columns
                    ]

                    category_palette = [
                        "#78C9D9", "#A855E8", "#E8C85B",
                        "#D9799B", "#538DE0", "#34D399", "#FB923C"
                    ]

                    for row_start in range(0, len(all_category_columns), 2):
                        chart_columns = st.columns(2, gap="medium")
                        for column_index, category_feature in enumerate(
                            all_category_columns[row_start:row_start + 2]
                        ):
                            with chart_columns[column_index]:
                                with st.container(border=True):
                                    st.markdown(
                                        f'<div style="font-size:14px;font-weight:800;'
                                        f'color:#F4F7FB;margin:0 0 2px 0;">'
                                        f'{category_feature.replace("_", " ").title()}</div>',
                                        unsafe_allow_html=True
                                    )

                                    category_counts = (
                                        get_category_series(category_feature)
                                        .value_counts()
                                        .rename_axis("Category")
                                        .reset_index(name="Customers")
                                    )

                                    category_fig = px.pie(
                                        category_counts, names="Category", values="Customers",
                                        hole=0.56, color_discrete_sequence=category_palette
                                    )
                                    category_fig.update_traces(
                                        textposition="inside", texttemplate="%{percent:.1%}",
                                        textfont=dict(size=12, color="#102039"),
                                        marker=dict(line=dict(color="#0B1428", width=2)),
                                        hovertemplate=("%{label}<br>Customers: %{value:,}"
                                                       "<br>Share: %{percent:.1%}<extra></extra>"),
                                        sort=False
                                    )
                                    category_fig.update_layout(
                                        template="plotly_dark", height=300, autosize=True,
                                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                                        font=dict(family="Arial", color="#E7EEF6", size=11),
                                        margin=dict(l=12, r=12, t=2, b=2), showlegend=False
                                    )
                                    st.plotly_chart(
                                        category_fig, use_container_width=True,
                                        config={"displayModeBar": False, "responsive": True}
                                    )

                                    # Left-aligned category labels below each larger donut.
                                    legend_html = ('<div style="display:flex;flex-direction:column;'
                                                   'align-items:flex-start;gap:8px;margin:0 8px 10px 8px;">')
                                    category_total = category_counts["Customers"].sum()
                                    for legend_index, legend_row in category_counts.iterrows():
                                        legend_color = category_palette[legend_index % len(category_palette)]
                                        legend_share = legend_row["Customers"] / category_total * 100 if category_total else 0
                                        legend_html += (
                                            '<div style="display:flex;align-items:center;gap:9px;'
                                            'font-size:12px;color:#DCE7F2;line-height:1.25;text-align:left;">'
                                            f'<span style="display:inline-block;width:10px;height:10px;'
                                            f'border-radius:2px;background:{legend_color};flex:0 0 10px;"></span>'
                                            f'<span>{legend_row["Category"]}</span>'
                                            f'<span style="color:#91A7BD;margin-left:4px;">'
                                            f'{int(legend_row["Customers"]):,} ({legend_share:.1f}%)</span></div>'
                                        )
                                    legend_html += '</div>'
                                    st.markdown(legend_html, unsafe_allow_html=True)

                    st.caption(
                        "Showing the four key categorical distributions. Select an "
                        "individual feature from the dropdown to explore other columns."
                    )
                else:
                    category_counts = (
                        get_category_series(selected_categorical_column)
                        .value_counts()
                        .rename_axis("Category")
                        .reset_index(name="Customers")
                    )
                    category_fig = px.pie(
                        category_counts,
                        names="Category",
                        values="Customers",
                        hole=0.58,
                        color_discrete_sequence=[
                            "#18D5E7", "#A855F7", "#F5C542",
                            "#F47291", "#60A5FA", "#34D399",
                            "#FB923C"
                        ]
                    )
                    category_fig.update_traces(
                        textposition="inside",
                        textinfo="percent"
                    )
                    category_palette = [
                        "#18D5E7", "#A855F7", "#F5C542",
                        "#F47291", "#60A5FA", "#34D399", "#FB923C"
                    ]
                    category_fig.update_layout(
                        template="plotly_dark",
                        height=330,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(family="Arial", color="#E7EEF6", size=10),
                        margin=dict(l=8, r=8, t=18, b=4),
                        showlegend=False
                    )
                    category_fig.update_traces(
                        textposition="inside",
                        textinfo="percent",
                        textfont=dict(size=11),
                        hole=0.55,
                        domain=dict(x=[0.18, 0.82], y=[0, 1])
                    )
                    st.plotly_chart(
                        category_fig,
                        use_container_width=True,
                        config={"displayModeBar": False}
                    )
                    legend_items = []
                    for legend_index, (_, legend_row) in enumerate(category_counts.iterrows()):
                        legend_color = category_palette[legend_index % len(category_palette)]
                        legend_items.append(
                            f'<span style="display:inline-flex;align-items:center;'
                            f'gap:6px;margin:3px 12px 4px 0;font-size:12px;color:#E7EEF6;">'
                            f'<span style="width:11px;height:11px;display:inline-block;'
                            f'background:{legend_color};"></span>'
                            f'{legend_row["Category"]}</span>'
                        )
                    st.markdown(
                        '<div style="display:flex;flex-wrap:wrap;justify-content:center;'
                        'align-items:center;padding:0 4px 8px;">'
                        + "".join(legend_items) + '</div>',
                        unsafe_allow_html=True
                    )

    # 3. Missing Values and Duplicate Value Analysis - side by side.
    missing_panel, duplicate_panel = st.columns([1, 1], gap="medium")

    with missing_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="explorer-section-title"><span class="explorer-section-icon">▥</span> Missing Value Analysis</div>'
                '<div class="explorer-section-subtitle">Number and percentage of missing values by column.</div>',
                unsafe_allow_html=True
            )
            if missing_by_column.empty:
                st.success("No missing values found in the dataset.")
            else:
                missing_table = missing_by_column.rename(
                    columns={"Column": "Column Name"}
                ).copy()
                missing_table["Missing (%)"] = (
                    missing_table["Missing Values"] / total_rows * 100
                ).map(lambda value: f"{value:.2f}%")
                st.dataframe(
                    missing_table[
                        ["Column Name", "Missing Values", "Missing (%)"]
                    ],
                    use_container_width=True,
                    height=150,
                    hide_index=True
                )
                st.caption(
                    f"Total missing values: {missing_total:,}  |  "
                    f"Columns with missing values: {len(missing_table):,}  |  "
                    f"Total records: {total_rows:,}"
                )

    with duplicate_panel:
        with st.container(border=True):
            st.markdown(
                '<div class="explorer-section-title"><span class="explorer-section-icon">▣</span> Duplicate Value Analysis</div>'
                '<div class="explorer-section-subtitle">Check for duplicate records in the dataset.</div>',
                unsafe_allow_html=True
            )
            duplicate_table_data = [
                {"Metric": "Total Records", "Count": f"{total_rows:,}"},
                {"Metric": "Duplicate Records (All Columns)", "Count": f"{duplicate_rows:,}"},
                {"Metric": "Unique Records", "Count": f"{unique_records:,}"}
            ]
            if duplicate_customer_ids is not None:
                duplicate_table_data.append({
                    "Metric": "Repeated Customer IDs",
                    "Count": f"{duplicate_customer_ids:,}"
                })

            st.dataframe(
                pd.DataFrame(duplicate_table_data),
                use_container_width=True,
                height=150,
                hide_index=True
            )
            if duplicate_rows == 0:
                st.success("No duplicate records found in the dataset.")
            else:
                st.warning(f"{duplicate_rows:,} duplicate rows found.")


# ============================================================
# 11. CHURN ANALYSIS PAGE
# ============================================================

elif page == "Churn Analysis":

    st.markdown('<div class="section-kicker">CHURN ANALYSIS</div>', unsafe_allow_html=True)
    st.title("Churn Analysis")
    st.markdown(
        '<div class="section-description">Analyze churn patterns and identify key factors driving customer attrition.</div>',
        unsafe_allow_html=True
    )

    # Reference dashboard palette: cyan = retained, purple = churned.
    RETAINED_COLOR = "#16CDE2"
    CHURNED_COLOR = "#A64FF0"
    PANEL_BORDER = "#456487"

    churn_df = df.copy()
    churn_df["Churn_Status"] = churn_df["Churn"].map({
        "No": "Retained",
        "Yes": "Churned"
    })
    churn_df["Churn_Status"] = pd.Categorical(
        churn_df["Churn_Status"],
        categories=["Retained", "Churned"],
        ordered=True
    )

    def churn_group_summary(column):
        """Customer counts and churn rate for a selected category."""
        work = churn_df[[column, "Churn_Flag"]].copy()
        work[column] = work[column].astype("string").fillna("Missing")
        result = (
            work.groupby(column, observed=False, dropna=False)
            .agg(
                Total_Customers=("Churn_Flag", "size"),
                Churned_Customers=("Churn_Flag", "sum")
            )
            .reset_index()
        )
        result["Retained_Customers"] = (
            result["Total_Customers"] - result["Churned_Customers"]
        )
        result["Churn_Rate"] = (
            result["Churned_Customers"]
            / result["Total_Customers"].replace(0, pd.NA) * 100
        )
        return result

    def reference_chart_layout(fig, height=250, **kwargs):
        fig.update_layout(
            template="plotly_dark",
            height=height,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Arial", color="#F1F5FA", size=10),
            margin=dict(l=12, r=12, t=24, b=32),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="right",
                x=1,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=9)
            ),
            **kwargs
        )
        fig.update_xaxes(
            showgrid=False,
            zeroline=False,
            color="#D5DFEA",
            linecolor="#60758E"
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor="rgba(110,145,180,0.16)",
            zeroline=False,
            color="#D5DFEA"
        )
        return fig

    def panel_heading(icon, title):
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:9px;'
            f'font-size:17px;font-weight:800;color:#F4F7FB;'
            f'margin:0 0 8px 0;"><span style="color:#EAF4FF;font-size:20px;">'
            f'{icon}</span>{title}</div>',
            unsafe_allow_html=True
        )

    def stacked_category_chart(column, title, horizontal=False, height=230):
        summary = churn_group_summary(column)
        if summary.empty:
            st.info(f"{title} is unavailable.")
            return

        # Put highest churn-rate category first for horizontal payment chart.
        if horizontal:
            summary = summary.sort_values("Churn_Rate", ascending=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=summary[column].astype(str),
                x=summary["Retained_Customers"],
                name="Retained",
                orientation="h",
                marker_color=RETAINED_COLOR,
                hovertemplate="%{y}<br>Retained: %{x:,}<extra></extra>"
            ))
            fig.add_trace(go.Bar(
                y=summary[column].astype(str),
                x=summary["Churned_Customers"],
                name="Churned",
                orientation="h",
                marker_color=CHURNED_COLOR,
                text=[f"{rate:.1f}%" for rate in summary["Churn_Rate"]],
                textposition="outside",
                textfont=dict(color="#FFFFFF", size=10),
                cliponaxis=False,
                hovertemplate="%{y}<br>Churned: %{x:,}<extra></extra>"
            ))
            fig.update_layout(
                barmode="stack",
                xaxis_title="Customers",
                yaxis_title="",
                margin=dict(l=8, r=48, t=24, b=30)
            )
        else:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=summary[column].astype(str),
                y=summary["Retained_Customers"],
                name="Retained",
                marker_color=RETAINED_COLOR,
                hovertemplate="%{x}<br>Retained: %{y:,}<extra></extra>"
            ))
            fig.add_trace(go.Bar(
                x=summary[column].astype(str),
                y=summary["Churned_Customers"],
                name="Churned",
                marker_color=CHURNED_COLOR,
                text=[f"{rate:.1f}%" for rate in summary["Churn_Rate"]],
                textposition="outside",
                textfont=dict(color="#FFFFFF", size=10),
                cliponaxis=False,
                hovertemplate="%{x}<br>Churned: %{y:,}<extra></extra>"
            ))
            fig.update_layout(
                barmode="stack",
                xaxis_title="",
                yaxis_title="Customers",
                margin=dict(l=12, r=18, t=34, b=38)
            )

        reference_chart_layout(fig, height=height)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    # KPI row matching the supplied reference image.
    churn_kpi_cols = st.columns(4, gap="small")
    churn_kpis = [
        (ICON["people"], "Total Customers", f"{total_customers:,}",
         "#25D6E8", "linear-gradient(110deg,#073D63,#075C83)"),
        (ICON["churn"], "Total Churned Customers", f"{churned_customers:,}",
         "#E05BEA", "linear-gradient(110deg,#54206C,#35124D)"),
        (ICON["retention"], "Overall Churn Rate", f"{churn_rate:.1f}%",
         "#20D6C6", "linear-gradient(110deg,#064D58,#073B4A)"),
        (ICON["people"], "Retained Customers", f"{retained_customers:,}",
         "#F1D323", "linear-gradient(110deg,#514514,#302D10)")
    ]
    for metric_col, metric in zip(churn_kpi_cols, churn_kpis):
        with metric_col:
            render_kpi(*metric)

    render_divider()

    # Two compact analysis selectors keep the page focused and reduce scrolling.
    category_options = {
        "Churn by Contract Type": ("Contract", "vertical"),
        "Churn by Payment Method": ("PaymentMethod", "horizontal"),
        "Churn by Internet Service": ("InternetService", "vertical"),
        "Churn by Tenure Groups": ("TenureGroup", "tenure")
    }

    with st.container(border=True):
        category_header, category_selector = st.columns([1.5, 1], gap="medium")
        with category_header:
            panel_heading("▥", "Category Analysis")
            st.caption("Explore churn across contract, payment, internet service and tenure.")
        with category_selector:
            selected_category_analysis = st.selectbox(
                "Select category analysis",
                options=["All"] + list(category_options.keys()),
                index=0,
                key="churn_category_analysis"
            )

        if selected_category_analysis == "All":
            all_category_specs = [
                ("Contract", "Churn by Contract Type", False),
                ("PaymentMethod", "Churn by Payment Method", True),
                ("InternetService", "Churn by Internet Service", False),
                ("TenureGroup", "Churn by Tenure Groups", False)
            ]
            all_category_panels = st.columns(2, gap="medium")
            for chart_index, (category_column, chart_title, is_horizontal) in enumerate(all_category_specs):
                with all_category_panels[chart_index % 2]:
                    with st.container(border=True):
                        panel_heading("▥", chart_title)
                        if category_column in churn_df.columns:
                            stacked_category_chart(
                                category_column, chart_title,
                                horizontal=is_horizontal, height=270
                            )
                        else:
                            st.info(f"{category_column} is not available in the dataset.")
        else:
            selected_column, chart_kind = category_options[selected_category_analysis]
            if selected_column not in churn_df.columns:
                st.info(f"{selected_column} is not available in the dataset.")
            elif chart_kind in ["vertical", "horizontal"]:
                stacked_category_chart(
                    selected_column,
                    selected_category_analysis,
                    horizontal=(chart_kind == "horizontal"),
                    height=330
                )
            else:
                tenure_summary = churn_group_summary("TenureGroup")
                if tenure_summary.empty:
                    st.info("TenureGroup is unavailable. Check the feature-engineering step.")
                else:
                    tenure_order = [
                        "0-12 Months", "13-24 Months", "25-48 Months",
                        "49-60 Months", "60+ Months"
                    ]
                    tenure_summary["Order"] = tenure_summary["TenureGroup"].astype(str).map(
                        {name: index for index, name in enumerate(tenure_order)}
                    )
                    tenure_summary = tenure_summary.sort_values("Order")
                    tenure_fig = go.Figure()
                    tenure_fig.add_trace(go.Bar(
                        x=tenure_summary["TenureGroup"].astype(str),
                        y=tenure_summary["Total_Customers"],
                        name="Customers",
                        marker_color=RETAINED_COLOR,
                        yaxis="y"
                    ))
                    tenure_fig.add_trace(go.Scatter(
                        x=tenure_summary["TenureGroup"].astype(str),
                        y=tenure_summary["Churn_Rate"],
                        name="Churn Rate",
                        mode="lines+markers+text",
                        text=[f"{value:.1f}%" for value in tenure_summary["Churn_Rate"]],
                        textposition="top center",
                        line=dict(color="#D36AF2", width=3),
                        marker=dict(color="#D36AF2", size=8),
                        yaxis="y2"
                    ))
                    tenure_fig.update_layout(
                        template="plotly_dark", height=340,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#F1F5FA", size=11),
                        margin=dict(l=12, r=42, t=30, b=48),
                        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=10)),
                        xaxis=dict(showgrid=False, color="#D5DFEA"),
                        yaxis=dict(title="Customers", gridcolor="rgba(110,145,180,0.16)"),
                        yaxis2=dict(
                            title="Churn Rate (%)", overlaying="y", side="right",
                            range=[0, max(50, float(tenure_summary["Churn_Rate"].max()) * 1.2)],
                            ticksuffix="%", showgrid=False
                        )
                    )
                    st.plotly_chart(
                        tenure_fig, use_container_width=True,
                        config={"displayModeBar": False}
                    )


    with st.container(border=True):
        detail_header, detail_selector = st.columns([1.5, 1], gap="medium")
        with detail_header:
            panel_heading("▥", "Detailed Analysis")
            st.caption("Compare customer charges and demographic groups against churn.")
        with detail_selector:
            selected_detail_analysis = st.selectbox(
                "Select detailed analysis",
                options=[
                    "All",
                    "Monthly Charges vs Churn",
                    "Total Charges vs Churn",
                    "Customer Demographics vs Churn"
                ],
                index=0,
                key="churn_detailed_analysis"
            )

        if selected_detail_analysis == "All":
            all_charge_cols = st.columns(2, gap="medium")
            for charge_index, (target_col, chart_title) in enumerate([
                ("MonthlyCharges", "Monthly Charges vs Churn"),
                ("TotalCharges", "Total Charges vs Churn")
            ]):
                with all_charge_cols[charge_index]:
                    with st.container(border=True):
                        panel_heading("▥", chart_title)
                        all_box_data = churn_df[[target_col, "Churn_Status"]].copy()
                        all_box_data[target_col] = pd.to_numeric(
                            all_box_data[target_col], errors="coerce"
                        )
                        all_box_data = all_box_data.dropna()
                        if all_box_data.empty:
                            st.info(f"{chart_title} data is unavailable.")
                        else:
                            all_box_fig = px.box(
                                all_box_data, x="Churn_Status", y=target_col,
                                color="Churn_Status",
                                category_orders={"Churn_Status": ["Retained", "Churned"]},
                                color_discrete_map={
                                    "Retained": RETAINED_COLOR,
                                    "Churned": CHURNED_COLOR
                                },
                                points=False,
                                labels={
                                    "Churn_Status": "",
                                    target_col: "Monthly Charges ($)"
                                    if target_col == "MonthlyCharges"
                                    else "Total Charges ($)"
                                }
                            )
                            all_box_fig.update_layout(showlegend=False)
                            reference_chart_layout(all_box_fig, height=300)
                            st.plotly_chart(
                                all_box_fig, use_container_width=True,
                                config={"displayModeBar": False}
                            )
            # Show demographics below the two charge comparisons.
            selected_detail_analysis = "Customer Demographics vs Churn"

        if selected_detail_analysis in [
            "Monthly Charges vs Churn", "Total Charges vs Churn"
        ]:
            target_col = (
                "MonthlyCharges"
                if selected_detail_analysis == "Monthly Charges vs Churn"
                else "TotalCharges"
            )
            box_data = churn_df[[target_col, "Churn_Status"]].copy()
            box_data[target_col] = pd.to_numeric(
                box_data[target_col], errors="coerce"
            )
            box_data = box_data.dropna()

            if box_data.empty:
                st.info(f"{selected_detail_analysis} data is unavailable.")
            else:
                box_fig = px.box(
                    box_data,
                    x="Churn_Status",
                    y=target_col,
                    color="Churn_Status",
                    category_orders={"Churn_Status": ["Retained", "Churned"]},
                    color_discrete_map={
                        "Retained": RETAINED_COLOR,
                        "Churned": CHURNED_COLOR
                    },
                    points=False,
                    labels={
                        "Churn_Status": "",
                        target_col: "Monthly Charges ($)"
                        if target_col == "MonthlyCharges"
                        else "Total Charges ($)"
                    }
                )
                box_fig.update_layout(showlegend=False)
                reference_chart_layout(box_fig, height=350)
                st.plotly_chart(
                    box_fig, use_container_width=True,
                    config={"displayModeBar": False}
                )
        else:
            panel_heading("♟", "Customer Demographics vs Churn")
            st.caption(
                "Compare retained and churned customers across gender, senior citizen, "
                "partner and dependent groups."
            )
            demographic_columns = [
                col for col in ["gender", "SeniorCitizen", "Partner", "Dependents"]
                if col in churn_df.columns
            ]
            demographic_rows = []
            display_names = {
                "gender": "Gender",
                "SeniorCitizen": "Senior Citizen",
                "Partner": "Partner",
                "Dependents": "Dependents"
            }

            for demographic in demographic_columns:
                values = churn_df[demographic].copy()
                if demographic == "SeniorCitizen":
                    values = values.map({0: "No", 1: "Yes"}).fillna("Missing")
                values = values.astype("string").fillna("Missing")

                for group_name in values.unique():
                    group_mask = values.eq(group_name)
                    group_total = int(group_mask.sum())
                    if group_total == 0:
                        continue
                    group_churned = int(churn_df.loc[group_mask, "Churn_Flag"].sum())
                    group_retained = group_total - group_churned
                    demographic_rows.append({
                        "Display": f"{display_names[demographic]} ({group_name})",
                        "Retained": group_retained,
                        "Churned": group_churned,
                        "Total": group_total
                    })

            if demographic_rows:
                demographic_data = pd.DataFrame(demographic_rows)
                demographic_data["Retained %"] = (
                    demographic_data["Retained"] / demographic_data["Total"] * 100
                )
                demographic_data["Churned %"] = (
                    demographic_data["Churned"] / demographic_data["Total"] * 100
                )

                demographic_fig = go.Figure()
                demographic_fig.add_trace(go.Bar(
                    y=demographic_data["Display"],
                    x=demographic_data["Retained %"],
                    name="Retained",
                    orientation="h",
                    marker_color=RETAINED_COLOR,
                    hovertemplate="%{y}<br>Retained: %{x:.1f}%<extra></extra>"
                ))
                demographic_fig.add_trace(go.Bar(
                    y=demographic_data["Display"],
                    x=demographic_data["Churned %"],
                    name="Churned",
                    orientation="h",
                    marker_color=CHURNED_COLOR,
                    text=[f"{value:.1f}%" for value in demographic_data["Churned %"]],
                    textposition="inside",
                    insidetextanchor="middle",
                    hovertemplate="%{y}<br>Churned: %{x:.1f}%<extra></extra>"
                ))
                demographic_fig.update_layout(
                    barmode="stack",
                    height=max(330, 48 * len(demographic_data) + 90),
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font=dict(color="#F1F5FA", size=10),
                    margin=dict(l=12, r=12, t=25, b=35),
                    legend=dict(orientation="h", y=1.1, x=0, font=dict(size=10)),
                    xaxis=dict(
                        title="", range=[0, 100], ticksuffix="%",
                        gridcolor="rgba(110,145,180,0.16)"
                    ),
                    yaxis=dict(title="", showgrid=False, autorange="reversed")
                )
                st.plotly_chart(
                    demographic_fig, use_container_width=True,
                    config={"displayModeBar": False}
                )
            else:
                st.info("Demographic columns are not available.")

    # Keep tenure summary available for the dynamic takeaways below.
    tenure_summary = churn_group_summary("TenureGroup")
    if not tenure_summary.empty:
        tenure_order = [
            "0-12 Months", "13-24 Months", "25-48 Months",
            "49-60 Months", "60+ Months"
        ]
        tenure_summary["Order"] = tenure_summary["TenureGroup"].astype(str).map(
            {name: index for index, name in enumerate(tenure_order)}
        )
        tenure_summary = tenure_summary.sort_values("Order")

    row_three = st.columns([1], gap="small")

    with row_three[0]:
        with st.container(border=True):
            panel_heading("♧", "Key Takeaways – Why Customers are Leaving?")
            takeaways = []

            contract_summary = churn_group_summary("Contract")
            if not contract_summary.empty:
                top = contract_summary.loc[contract_summary["Churn_Rate"].idxmax()]
                takeaways.append(
                    f"Higher churn in {top['Contract']} contracts "
                    f"({top['Churn_Rate']:.1f}%)."
                )

            payment_summary = churn_group_summary("PaymentMethod")
            if not payment_summary.empty:
                top = payment_summary.loc[payment_summary["Churn_Rate"].idxmax()]
                takeaways.append(
                    f"{top['PaymentMethod']} users show the highest payment-method "
                    f"churn rate ({top['Churn_Rate']:.1f}%)."
                )

            internet_summary = churn_group_summary("InternetService")
            if not internet_summary.empty:
                top = internet_summary.loc[internet_summary["Churn_Rate"].idxmax()]
                takeaways.append(
                    f"{top['InternetService']} customers have the highest internet-service "
                    f"churn rate ({top['Churn_Rate']:.1f}%)."
                )

            if not tenure_summary.empty:
                top = tenure_summary.loc[tenure_summary["Churn_Rate"].idxmax()]
                takeaways.append(
                    f"Customers in the {top['TenureGroup']} tenure group have the highest "
                    f"churn rate ({top['Churn_Rate']:.1f}%)."
                )

            churned_monthly_avg = churn_df.loc[
                churn_df["Churn"].eq("Yes"), "MonthlyCharges"
            ].mean()
            retained_monthly_avg = churn_df.loc[
                churn_df["Churn"].eq("No"), "MonthlyCharges"
            ].mean()
            if pd.notna(churned_monthly_avg) and pd.notna(retained_monthly_avg):
                if churned_monthly_avg > retained_monthly_avg:
                    takeaways.append(
                        "Customers with higher average monthly charges are more likely to leave."
                    )
                else:
                    takeaways.append(
                        "Churned customers have lower average monthly charges in this dataset."
                    )

            senior_summary = churn_group_summary("SeniorCitizen") if "SeniorCitizen" in churn_df.columns else pd.DataFrame()
            if not senior_summary.empty:
                senior_values = churn_df["SeniorCitizen"].map({0: "No", 1: "Yes"}).fillna("Missing")
                senior_work = pd.DataFrame({
                    "SeniorGroup": senior_values.astype(str),
                    "Churn_Flag": churn_df["Churn_Flag"]
                })
                senior_summary = (
                    senior_work.groupby("SeniorGroup")
                    .agg(Total=("Churn_Flag", "size"), Churned=("Churn_Flag", "sum"))
                    .reset_index()
                )
                senior_summary["Rate"] = senior_summary["Churned"] / senior_summary["Total"] * 100
                top_senior = senior_summary.loc[senior_summary["Rate"].idxmax()]
                takeaways.append(
                    f"Highest senior-citizen group churn: {top_senior['SeniorGroup']} "
                    f"({top_senior['Rate']:.1f}%)."
                )

            if takeaways:
                for takeaway in takeaways:
                    st.markdown(
                        f'<div style="display:flex;gap:9px;align-items:flex-start;'
                        f'margin:7px 0;color:#F1F5FA;font-size:12px;line-height:1.35;">'
                        f'<span style="color:#18D5E7;font-weight:900;">✓</span>'
                        f'<span>{takeaway}</span></div>',
                        unsafe_allow_html=True
                    )
            else:
                st.info("Not enough data is available to generate churn insights.")


# ============================================================
# 12. CUSTOMER INSIGHTS PAGE
# ============================================================

elif page == "Customer Insights":

    st.markdown('<div class="section-kicker">CUSTOMER BEHAVIOR</div>', unsafe_allow_html=True)
    st.title("Customer Insights")
    st.markdown(
        '<div class="section-description">Identify customer groups that need attention and turn customer data into retention actions.</div>',
        unsafe_allow_html=True
    )

    insights_df = df.copy()
    insights_df["Churn_Flag"] = pd.to_numeric(
        insights_df["Churn_Flag"], errors="coerce"
    ).fillna(0).astype(int)

    total_customers = len(insights_df)
    churned_customers = int(insights_df["Churn_Flag"].sum())
    retained_customers = total_customers - churned_customers
    churn_rate = churned_customers / total_customers * 100 if total_customers else 0

    tenure_values = pd.to_numeric(insights_df["tenure"], errors="coerce")
    charge_values = pd.to_numeric(insights_df["MonthlyCharges"], errors="coerce")

    low_tenure_mask = tenure_values.le(12).fillna(False)
    high_charge_mask = charge_values.ge(80).fillna(False)
    month_contract_mask = (
        insights_df["Contract"].astype("string").str.strip().str.lower()
        .eq("month-to-month").fillna(False)
        if "Contract" in insights_df.columns
        else pd.Series(False, index=insights_df.index)
    )

    service_columns = [
        col for col in [
            "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV",
            "StreamingMovies"
        ] if col in insights_df.columns
    ]
    if service_columns:
        service_yes_count = pd.DataFrame({
            col: insights_df[col].astype("string").str.strip().str.lower().eq("yes")
            for col in service_columns
        }).sum(axis=1)
        multiple_services_mask = service_yes_count.ge(3)
    else:
        multiple_services_mask = pd.Series(False, index=insights_df.index)

    RETAINED_INSIGHT = "#78C9D9"
    CHURNED_INSIGHT = "#A855E8"
    YELLOW_INSIGHT = "#E8C85B"
    PINK_INSIGHT = "#D9799B"
    GRID_INSIGHT = "rgba(110,145,180,0.18)"

    def panel_heading(icon, title):
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:9px;'
            f'font-size:17px;font-weight:800;color:#F4F7FB;'
            f'margin:0 0 5px 0;"><span style="color:#EAF4FF;font-size:19px;">'
            f'{icon}</span><span>{title}</span></div>',
            unsafe_allow_html=True
        )

    def insight_chart_layout(fig, height=300):
        fig.update_layout(
            template="plotly_dark",
            height=height,
            autosize=True,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Arial", color="#E7EEF6", size=10),
            margin=dict(l=12, r=18, t=18, b=42),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=9)
            )
        )
        fig.update_xaxes(
            showgrid=True,
            gridcolor=GRID_INSIGHT,
            zeroline=False,
            color="#D5DFEA",
            automargin=True
        )
        fig.update_yaxes(
            showgrid=True,
            gridcolor=GRID_INSIGHT,
            zeroline=False,
            color="#D5DFEA",
            automargin=True
        )
        return fig

    # Use the same KPI component and exact gradient palette as the Overview page.
    insight_kpi_columns = st.columns(6, gap="small")
    insight_kpi_data = [
        # Same card gradient palette as Overview: coral, purple, blue, yellow, teal.
        (ICON["churn"], "High-Risk Customers", f"{churned_customers:,}", "#F17D95",
         "linear-gradient(145deg,#47283F,#2D243D)"),
        (ICON["calendar"], "Low-Tenure Customers", f"{int(low_tenure_mask.sum()):,}", "#B69AEF",
         "linear-gradient(145deg,#302B59,#202B4B)"),
        (ICON["people"], "High Monthly Charges", f"{int(high_charge_mask.sum()):,}", "#42C6E7",
         "linear-gradient(145deg,#103B60,#0B2A49)"),
        (ICON["coins"], "Month-to-Month Contract", f"{int(month_contract_mask.sum()):,}", "#E8CB60",
         "linear-gradient(145deg,#49412A,#292F3B)"),
        (ICON["retention"], "Multiple Services", f"{int(multiple_services_mask.sum()):,}", "#1BD5AE",
         "linear-gradient(145deg,#104C4A,#103842)"),
        (ICON["pie"], "Customer Segments", "4", "#B69AEF",
         "linear-gradient(145deg,#302B59,#202B4B)")
    ]

    for column, item in zip(insight_kpi_columns, insight_kpi_data):
        with column:
            render_kpi(*item)
            label_note = {
                "High-Risk Customers": f"{churn_rate:.1f}% historically churned",
                "Low-Tenure Customers": "Tenure ≤ 12 months",
                "High Monthly Charges": "Monthly charges ≥ $80",
                "Month-to-Month Contract": "Month-to-month plan",
                "Multiple Services": "3+ selected service indicators",
                "Customer Segments": "Tenure / charge-based groups"
            }[item[1]]
            st.markdown(
                f'<div style="font-size:9px;color:#B9C9DA;text-align:center;'
                f'margin-top:-3px;line-height:1.2;">{label_note}</div>',
                unsafe_allow_html=True
            )

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # Customer segments use median tenure and median monthly charges.
    tenure_median = float(tenure_values.median()) if tenure_values.notna().any() else 0
    charge_median = float(charge_values.median()) if charge_values.notna().any() else 0

    segment_df = pd.DataFrame({
        "Tenure": tenure_values,
        "Monthly Charges": charge_values,
        "Churn": insights_df["Churn"],
        "Customer ID": insights_df["customerID"] if "customerID" in insights_df.columns else ""
    })

    def assign_segment(row):
        if pd.isna(row["Tenure"]) or pd.isna(row["Monthly Charges"]):
            return "Unclassified"
        if row["Tenure"] < tenure_median and row["Monthly Charges"] >= charge_median:
            return "High Risk"
        if row["Tenure"] >= tenure_median and row["Monthly Charges"] < charge_median:
            return "Value Customers"
        if row["Tenure"] < tenure_median and row["Monthly Charges"] < charge_median:
            return "Growth Potential"
        return "Established Customers"

    segment_df["Customer Segment"] = segment_df.apply(assign_segment, axis=1)
    segment_colors = {
        "High Risk": CHURNED_INSIGHT,
        "Value Customers": RETAINED_INSIGHT,
        "Growth Potential": YELLOW_INSIGHT,
        "Established Customers": "#538DE0",
        "Unclassified": "#94A3B8"
    }

    # ROW 1 — risk distribution and risk segments
    risk_col, high_risk_col = st.columns(2, gap="medium")

    with risk_col:
        with st.container(border=True):
            panel_heading("◉", "Customer Risk Distribution")
            st.caption("Historical churn outcome across the customer base.")
            risk_data = pd.DataFrame({
                "Customer Status": ["Retained", "Churned"],
                "Customers": [retained_customers, churned_customers]
            })
            risk_fig = px.pie(
                risk_data,
                names="Customer Status",
                values="Customers",
                hole=0.60,
                color="Customer Status",
                color_discrete_map={
                    "Retained": RETAINED_INSIGHT,
                    "Churned": CHURNED_INSIGHT
                },
                category_orders={"Customer Status": ["Retained", "Churned"]}
            )
            risk_fig.update_traces(
                textposition="inside",
                texttemplate="%{percent:.1%}",
                textfont=dict(size=11, color="#102039"),
                marker=dict(line=dict(color="#0B1730", width=2)),
                sort=False,
                hovertemplate="%{label}<br>Customers: %{value:,}<br>Share: %{percent:.1%}<extra></extra>"
            )
            risk_fig.add_annotation(
                x=0.5, y=0.5,
                text=f"<b>{total_customers:,}</b><br><span style='font-size:10px'>Customers</span>",
                showarrow=False,
                font=dict(size=16, color="#F4F7FB")
            )
            insight_chart_layout(risk_fig, height=300)
            risk_fig.update_layout(
                showlegend=True,
                margin=dict(l=12, r=12, t=10, b=72),
                legend=dict(
                    orientation="h", yanchor="top", y=-0.20,
                    xanchor="center", x=0.5, font=dict(size=10)
                )
            )
            st.plotly_chart(
                risk_fig, use_container_width=True,
                config={"displayModeBar": False, "responsive": True}
            )

    with high_risk_col:
        with st.container(border=True):
            panel_heading("⚑", "High-Risk Customer Segments")
            st.caption("Historical churn rate within selected customer groups.")
            risk_specs = [
                ("Month-to-month contract", month_contract_mask),
                ("Low tenure (≤ 12 months)", low_tenure_mask),
                ("High charges (≥ $80)", high_charge_mask)
            ]
            if "OnlineSecurity" in insights_df.columns:
                risk_specs.append((
                    "No online security",
                    insights_df["OnlineSecurity"].astype("string").str.strip().str.lower().eq("no")
                ))
            if "TechSupport" in insights_df.columns:
                risk_specs.append((
                    "No tech support",
                    insights_df["TechSupport"].astype("string").str.strip().str.lower().eq("no")
                ))

            risk_rows = []
            for label, mask in risk_specs:
                count = int(mask.sum())
                churned = int(insights_df.loc[mask, "Churn_Flag"].sum())
                if count:
                    risk_rows.append({
                        "Segment": label,
                        "Churn Rate": churned / count * 100,
                        "Customers": count
                    })
            risk_segment_data = pd.DataFrame(risk_rows).sort_values(
                "Churn Rate", ascending=True
            )
            if not risk_segment_data.empty:
                risk_fig2 = px.bar(
                    risk_segment_data,
                    x="Churn Rate",
                    y="Segment",
                    orientation="h",
                    text=risk_segment_data["Churn Rate"].map(lambda value: f"{value:.1f}%"),
                    color_discrete_sequence=[CHURNED_INSIGHT],
                    custom_data=["Customers"]
                )
                risk_fig2.update_traces(
                    textposition="inside",
                    insidetextanchor="middle",
                    textfont=dict(size=10, color="#FFFFFF"),
                    cliponaxis=False,
                    hovertemplate=(
                        "%{y}<br>Churn rate: %{x:.1f}%"
                        "<br>Customers in group: %{customdata[0]:,}<extra></extra>"
                    )
                )
                insight_chart_layout(risk_fig2, height=300)
                max_rate = float(risk_segment_data["Churn Rate"].max())
                risk_fig2.update_layout(
                    showlegend=False,
                    margin=dict(l=12, r=15, t=10, b=45),
                    xaxis=dict(
                        title="Churn Rate (%)",
                        ticksuffix="%",
                        range=[0, max(55, max_rate * 1.12)],
                        dtick=10
                    ),
                    yaxis=dict(
                        title="",
                        showgrid=False,
                        automargin=True,
                        tickfont=dict(size=9)
                    )
                )
                st.plotly_chart(
                    risk_fig2, use_container_width=True,
                    config={"displayModeBar": False, "responsive": True}
                )
            else:
                st.info("Not enough segment data is available.")

    # ROW 2 — tenure and contract segmentation
    tenure_col, contract_col = st.columns(2, gap="medium")

    with tenure_col:
        with st.container(border=True):
            panel_heading("◷", "Tenure-Based Segmentation")
            st.caption("Customer count and churn rate across tenure groups.")
            tenure_bins = [-1, 12, 24, 48, 60, float("inf")]
            tenure_labels = [
                "0–12 months", "13–24 months", "25–48 months",
                "49–60 months", "60+ months"
            ]
            tenure_groups = pd.cut(
                tenure_values, bins=tenure_bins, labels=tenure_labels,
                include_lowest=True
            )
            tenure_work = pd.DataFrame({
                "Tenure Group": tenure_groups,
                "Churn_Flag": insights_df["Churn_Flag"]
            }).dropna(subset=["Tenure Group"])
            tenure_dist = (
                tenure_work.groupby("Tenure Group", observed=False)
                .agg(
                    Customers=("Churn_Flag", "size"),
                    Churned=("Churn_Flag", "sum")
                ).reset_index()
            )
            tenure_dist["Churn Rate"] = (
                tenure_dist["Churned"] / tenure_dist["Customers"].replace(0, np.nan) * 100
            ).fillna(0)
            tenure_fig = go.Figure()
            tenure_fig.add_trace(go.Bar(
                x=tenure_dist["Tenure Group"].astype(str),
                y=tenure_dist["Customers"],
                name="Customers",
                marker_color=RETAINED_INSIGHT,
                text=tenure_dist["Customers"].map(lambda value: f"{value:,}"),
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{x}<br>Customers: %{y:,}<extra></extra>"
            ))
            tenure_fig.add_trace(go.Scatter(
                x=tenure_dist["Tenure Group"].astype(str),
                y=tenure_dist["Churn Rate"],
                name="Churn Rate",
                mode="lines+markers+text",
                text=tenure_dist["Churn Rate"].map(lambda value: f"{value:.1f}%"),
                textposition="bottom center",
                textfont=dict(size=9, color="#F0B7FF"),
                line=dict(color=CHURNED_INSIGHT, width=2.5),
                marker=dict(size=7, color=CHURNED_INSIGHT),
                yaxis="y2",
                hovertemplate="%{x}<br>Churn rate: %{y:.1f}%<extra></extra>"
            ))
            insight_chart_layout(tenure_fig, height=320)
            tenure_fig.update_layout(
                margin=dict(l=12, r=48, t=18, b=88),
                legend=dict(
                    orientation="h", yanchor="top", y=-0.28,
                    xanchor="center", x=0.5, font=dict(size=9)
                ),
                xaxis=dict(
                    title="Tenure Group",
                    tickmode="array",
                    tickvals=tenure_labels,
                    ticktext=[
                        "0–12<br>months",
                        "13–24<br>months",
                        "25–48<br>months",
                        "49–60<br>months",
                        "60+<br>months"
                    ],
                    tickangle=0,
                    showgrid=False,
                    automargin=True
                ),
                yaxis=dict(title="Customers", rangemode="tozero"),
                yaxis2=dict(
                    title="Churn Rate (%)",
                    overlaying="y",
                    side="right",
                    range=[0, max(50, float(tenure_dist["Churn Rate"].max()) * 1.25)],
                    ticksuffix="%",
                    showgrid=False,
                    zeroline=False
                )
            )
            st.plotly_chart(
                tenure_fig, use_container_width=True,
                config={"displayModeBar": False, "responsive": True}
            )

    with contract_col:
        with st.container(border=True):
            panel_heading("▣", "Contract-Based Segmentation")
            st.caption("Customer distribution by contract type.")
            if "Contract" in insights_df.columns:
                contract_counts = (
                    insights_df["Contract"].astype("string").fillna("Missing")
                    .value_counts().rename_axis("Contract").reset_index(name="Customers")
                )
                contract_fig = px.pie(
                    contract_counts,
                    names="Contract",
                    values="Customers",
                    hole=0.58,
                    color_discrete_sequence=[
                        RETAINED_INSIGHT, CHURNED_INSIGHT,
                        YELLOW_INSIGHT, PINK_INSIGHT
                    ]
                )
                contract_fig.update_traces(
                    textposition="inside",
                    texttemplate="%{percent:.1%}",
                    textfont=dict(size=11, color="#102039"),
                    marker=dict(line=dict(color="#0B1730", width=2)),
                    hovertemplate="%{label}<br>Customers: %{value:,}<br>Share: %{percent:.1%}<extra></extra>"
                )
                insight_chart_layout(contract_fig, height=320)
                contract_fig.update_layout(
                    margin=dict(l=12, r=12, t=10, b=72),
                    legend=dict(
                        orientation="h", yanchor="top", y=-0.20,
                        xanchor="center", x=0.5, font=dict(size=10)
                    )
                )
                st.plotly_chart(
                    contract_fig, use_container_width=True,
                    config={"displayModeBar": False, "responsive": True}
                )
            else:
                st.info("Contract information is unavailable.")

    # CUSTOMER SEGMENTATION — chart on the left, thresholds and definitions on the right.
    with st.container(border=True):
        panel_heading("◈", "Customer Segmentation")
        st.caption(
            "Customers grouped by tenure and monthly charges to identify key segments."
        )

        segment_plot = segment_df.dropna(
            subset=["Tenure", "Monthly Charges"]
        ).copy()

        if not segment_plot.empty:
            segmentation_chart_col, segmentation_info_col = st.columns(
                [1.18, 1], gap="medium"
            )

            # LEFT: scatter plot and legend.
            with segmentation_chart_col:
                scatter_sample = segment_plot.sample(
                    min(len(segment_plot), 1200), random_state=42
                )
                segment_fig = px.scatter(
                    scatter_sample,
                    x="Tenure",
                    y="Monthly Charges",
                    color="Customer Segment",
                    color_discrete_map=segment_colors,
                    hover_data={
                        "Customer ID": True,
                        "Tenure": ":.0f",
                        "Monthly Charges": ":.2f"
                    },
                    opacity=0.68
                )
                insight_chart_layout(segment_fig, height=510)
                segment_fig.update_layout(
                    margin=dict(l=12, r=8, t=12, b=88),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.28,
                        xanchor="left",
                        x=0.02,
                        font=dict(size=9),
                        title=dict(text="Customer Segment")
                    )
                )
                segment_fig.update_xaxes(
                    title=dict(
                        text="Tenure (Months)",
                        font=dict(size=12, color="#D5DFEA")
                    ),
                    rangemode="tozero",
                    showticklabels=True,
                    tickfont=dict(size=10, color="#B9C7D8"),
                    tickmode="linear",
                    dtick=10,
                    showgrid=True,
                    gridcolor="rgba(148,163,184,0.18)",
                    zeroline=False
                )
                segment_fig.update_yaxes(
                    title=dict(
                        text="Monthly Charges ($)",
                        font=dict(size=12, color="#D5DFEA")
                    ),
                    rangemode="tozero",
                    range=[
                        0,
                        max(150, float(segment_plot["Monthly Charges"].max()) * 1.05)
                    ],
                    showticklabels=True,
                    tickfont=dict(size=10, color="#B9C7D8"),
                    tickmode="linear",
                    dtick=25,
                    tickprefix="$",
                    showgrid=True,
                    gridcolor="rgba(148,163,184,0.18)",
                    zeroline=False
                )
                st.plotly_chart(
                    segment_fig,
                    use_container_width=True,
                    config={"displayModeBar": False, "responsive": True}
                )

            # RIGHT: segmentation thresholds followed by four definitions.
            with segmentation_info_col:
                st.markdown(
                    """
                    <div style="display:flex;align-items:center;gap:9px;
                        font-size:16px;font-weight:800;color:#F4F7FB;
                        margin:4px 0 12px 0;">
                        Segmentation Thresholds
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <div style="display:flex;gap:8px;margin-bottom:8px;">
                        <div style="flex:1;min-width:0;padding:11px 10px;
                            border:1px solid #78C9D988;border-radius:9px;
                            background:linear-gradient(145deg,rgba(16,59,96,.75),rgba(11,42,73,.75));">
                            <div style="font-size:11px;color:#B9C7D8;margin-bottom:5px;">
                                <span style="color:#78C9D9;">◷</span> Tenure (Median)
                            </div>
                            <div style="font-size:19px;font-weight:800;color:#F4F7FB;">
                                {tenure_median:.0f} months
                            </div>
                        </div>
                        <div style="flex:1;min-width:0;padding:11px 10px;
                            border:1px solid #E8C85B88;border-radius:9px;
                            background:linear-gradient(145deg,rgba(73,65,42,.72),rgba(41,47,59,.75));">
                            <div style="font-size:11px;color:#B9C7D8;margin-bottom:5px;">
                                <span style="color:#E8C85B;">▤</span> Monthly Charges
                            </div>
                            <div style="font-size:19px;font-weight:800;color:#F4F7FB;">
                                ${charge_median:.2f}
                            </div>
                        </div>
                    </div>
                    <div style="font-size:10px;line-height:1.45;color:#AFC0D2;
                        margin:0 0 14px 0;">
                        Median values are the cut-off points used to form the four
                        descriptive customer groups. They are not predicted churn probabilities.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown(
                    """
                    <div style="display:flex;align-items:center;gap:9px;
                        font-size:16px;font-weight:800;color:#F4F7FB;
                        margin:2px 0 10px 0;padding-top:10px;
                        border-top:1px solid #42536B;">
                        Segment Definitions
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                segment_definition_items = [
                    (
                        "shield",
                        "High Risk",
                        "Lower tenure + higher monthly charges",
                        "#B85BE8"
                    ),
                    (
                        "growth",
                        "Growth Potential",
                        "Lower tenure + lower monthly charges",
                        "#F0C94F"
                    ),
                    (
                        "people",
                        "Established Customers",
                        "Higher tenure + higher monthly charges",
                        "#63A9F2"
                    ),
                    (
                        "diamond",
                        "Value Customers",
                        "Higher tenure + lower monthly charges",
                        "#69D8C1"
                    )
                ]

                segment_icon_svgs = {
                    "shield": (
                        '<svg viewBox="0 0 48 48" width="24" height="24" '
                        'fill="none" stroke="{color}" stroke-width="2.8" '
                        'stroke-linecap="round" stroke-linejoin="round">'
                        '<path d="M24 4 39 10v12c0 10-6.5 17-15 22C15.5 39 9 32 9 22V10L24 4Z"/>'
                        '<path d="M24 15v12"/><circle cx="24" cy="33" r="1.5" fill="{color}" stroke="none"/>'
                        '</svg>'
                    ),
                    "growth": (
                        '<svg viewBox="0 0 48 48" width="24" height="24" '
                        'fill="none" stroke="{color}" stroke-width="2.8" '
                        'stroke-linecap="round" stroke-linejoin="round">'
                        '<path d="M6 40h36"/><path d="M10 35V27h6v8M22 35V20h6v15M34 35V12h6v23"/>'
                        '<path d="m8 20 10-8 8 3L40 4"/><path d="M32 4h8v8"/>'
                        '</svg>'
                    ),
                    "people": (
                        '<svg viewBox="0 0 48 48" width="24" height="24" '
                        'fill="none" stroke="{color}" stroke-width="2.8" '
                        'stroke-linecap="round" stroke-linejoin="round">'
                        '<circle cx="18" cy="15" r="7"/><circle cx="34" cy="18" r="5"/>'
                        '<path d="M4 40c0-8 6-13 14-13s14 5 14 13v2H4v-2Z"/>'
                        '<path d="M31 29c7 0 12 4 13 10v3H35"/>'
                        '</svg>'
                    ),
                    "diamond": (
                        '<svg viewBox="0 0 48 48" width="24" height="24" '
                        'fill="none" stroke="{color}" stroke-width="2.8" '
                        'stroke-linecap="round" stroke-linejoin="round">'
                        '<path d="M14 5h20l11 12-21 26L3 17 14 5Z"/>'
                        '<path d="M3 17h42M14 5l10 38L34 5M14 5l-1 12m21-12 1 12"/>'
                        '</svg>'
                    )
                }

                for icon_key, segment_name, segment_definition, accent in segment_definition_items:
                    segment_icon_svg = segment_icon_svgs[icon_key].format(color=accent)
                    st.markdown(
                        f"""
                        <div style="display:flex;align-items:center;gap:10px;
                            padding:10px 9px;margin:0 0 7px 0;
                            border:1px solid {accent}66;border-left:4px solid {accent};
                            border-radius:8px;
                            background:linear-gradient(100deg,{accent}18,rgba(20,34,57,.72));">
                            <div style="display:flex;align-items:center;justify-content:center;
                                width:26px;min-width:26px;height:28px;">
                                {segment_icon_svg}
                            </div>
                            <div style="min-width:0;">
                                <div style="font-size:11px;font-weight:800;color:#F4F7FB;
                                    margin-bottom:3px;">{segment_name}</div>
                                <div style="font-size:10px;line-height:1.35;color:#C6D2E0;">
                                    {segment_definition}
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
        else:
            st.info("Tenure and monthly charge data are unavailable.")

    # CUSTOMER PROFILE ANALYSIS
    with st.container(border=True):
        panel_heading("♟", "Customer Profile Analysis")
        st.caption("Compare the size and historical churn rate of key customer groups.")
        profile_specs = [
            ("Multiple services (3+)", multiple_services_mask),
            ("High monthly charges (≥ $80)", high_charge_mask),
            ("Low tenure (≤ 12 months)", low_tenure_mask),
            ("Month-to-month contract", month_contract_mask)
        ]
        profile_rows = []
        for label, mask in profile_specs:
            count = int(mask.sum())
            churned = int(insights_df.loc[mask, "Churn_Flag"].sum())
            profile_rows.append({
                "Customer Profile": label,
                "Customers": f"{count:,}",
                "Churned": f"{churned:,}",
                "Churn Rate": f"{(churned / count * 100):.1f}%" if count else "—"
            })
        profile_table = pd.DataFrame(profile_rows).rename(
            columns={"Customer Profile": "Customer Profile"}
        )
        st.dataframe(
            profile_table,
            use_container_width=True,
            hide_index=True,
            height=245,
            column_config={
                "Customer Profile": st.column_config.TextColumn(
                    "Customer Profile", width="large"
                ),
                "Customers": st.column_config.TextColumn(
                    "Customers", width="medium"
                ),
                "Churned": st.column_config.TextColumn(
                    "Churned", width="medium"
                ),
                "Churn Rate": st.column_config.TextColumn(
                    "Churn Rate", width="medium"
                )
            }
        )


    # Recommended actions based on the identified customer groups.
    with st.container(border=True):
        panel_heading("◎", "Recommended Retention Actions")
        st.caption("Suggested actions based on the customer groups identified above.")

        action_cols = st.columns(4, gap="small")
        actions = [
            (
                "♟", "Engage At-Risk Groups",
                f"Review {churned_customers:,} customers with a recorded churn outcome and investigate common reasons.",
                "#B85BE8",
                "linear-gradient(145deg, #30205E 0%, #191D43 100%)"
            ),
            (
                "↗", "Improve Early Experience",
                f"Offer onboarding and proactive support to {int(low_tenure_mask.sum()):,} customers with 12 months or less tenure.",
                "#39A9F5",
                "linear-gradient(145deg, #123F70 0%, #142541 100%)"
            ),
            (
                "▱", "Review Service Bundles",
                f"Check service adoption and value for {int(multiple_services_mask.sum()):,} customers with 3+ selected services.",
                "#2DD4BF",
                "linear-gradient(145deg, #10534F 0%, #142D3D 100%)"
            ),
            (
                "★", "Encourage Longer Contracts",
                f"Consider suitable annual-plan options for {int(month_contract_mask.sum()):,} month-to-month customers.",
                "#F0C94F",
                "linear-gradient(145deg, #51451D 0%, #292B30 100%)"
            )
        ]

        for action_col, (icon, title, description, accent, card_background) in zip(action_cols, actions):
            with action_col:
                # Keep the HTML compact with no blank lines or Markdown-indented blocks.
                # This prevents Streamlit from displaying inner HTML as a code block.
                card_html = (
                    f'<div style="min-height:145px;box-sizing:border-box;'
                    f'padding:10px 12px;border:1px solid {accent}99;'
                    f'border-top:3px solid {accent};border-radius:13px;'
                    f'background:{card_background};box-shadow:0 4px 14px rgba(0,0,0,.16);">'
                    f'<div style="display:flex;align-items:center;gap:9px;min-height:34px;'
                    f'margin-bottom:10px;white-space:nowrap;">'
                    f'<span style="display:inline-flex;align-items:center;justify-content:center;'
                    f'flex:0 0 25px;width:25px;height:25px;color:{accent};font-size:22px;line-height:1;">'
                    f'{icon}</span>'
                    f'<span style="min-width:0;color:#F8FAFC;font-size:12px;line-height:1.25;'
                    f'font-weight:800;">{title}</span></div>'
                    f'<div style="border-top:1px solid rgba(190,210,235,.40);margin-bottom:8px;"></div>'
                    f'<div style="color:#E2E8F0;font-size:11px;line-height:1.45;">'
                    f'{description}</div></div>'
                )
                st.html(card_html)



    st.caption(
        "Definitions: historically churned customers are shown as a retrospective risk proxy, "
        "not a predictive risk score. Low tenure = 12 months or less; high monthly charges = "
        "$80 or more; multiple services = at least three 'Yes' responses across the available "
        "service indicators. Customer segments are based on median tenure and monthly charges."
    )


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        Customer Churn Analytics &nbsp; | &nbsp;
        Built with Python, Pandas, Plotly and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
