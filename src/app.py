from pathlib import Path
from textwrap import dedent
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = BASE_DIR / "models" / "customer_churn_model.pkl"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
CSS_PATH = Path(__file__).with_name("styles.css")

st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# 2. STYLING
# ---------------------------------------------------------
def load_css():
    if CSS_PATH.exists():
        st.markdown(
            f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )
    else:
        st.warning("styles.css was not found in the src folder.")

load_css()

# ---------------------------------------------------------
# 3. LOAD MODEL, DATA AND METRICS
# ---------------------------------------------------------
@st.cache_resource
def load_model_artifact():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}\n"
            "Place customer_churn_model.pkl inside the models folder."
        )
    # The model was exported with scikit-learn 1.6.1.
    # Run this app with the same version to avoid pickle incompatibility.
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_dataset():
    candidates = (
        list(DATA_DIR.glob("*.csv"))
        + list(DATA_DIR.glob("*.xlsx"))
        + list(DATA_DIR.glob("*.xls"))
    )
    if not candidates:
        raise FileNotFoundError(
            "No CSV or Excel dataset found. Add the Telco churn dataset to data/."
        )
    file_path = candidates[0]
    if file_path.suffix.lower() == ".csv":
        data = pd.read_csv(file_path)
    else:
        data = pd.read_excel(file_path)

    required = {
        "Churn Value", "Churn Label", "Monthly Charges",
        "Tenure Months", "Contract", "Payment Method",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return data

@st.cache_data
def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH, "r", encoding="utf-8") as file:
        return json.load(file)

try:
    artifact = load_model_artifact()
    model = artifact["model"]
    threshold = float(artifact["threshold"])
    df = load_dataset()
    metrics = load_metrics()
except Exception as exc:
    st.error("The application could not load its required files.")
    st.exception(exc)
    st.stop()

# ---------------------------------------------------------
# 4. CONSTANTS AND HELPERS
# ---------------------------------------------------------
COLORS = ["#8B9CF6", "#20C997", "#F6B84A", "#F07178", "#38BDF8"]
BG = "#0B1220"

def style_chart(fig, height=360):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#D7DFEC", size=12),
        margin=dict(l=18, r=18, t=48, b=24),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        title=dict(font=dict(size=16, color="#F4F7FC")),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.13)", zeroline=False)
    return fig

def metric_card(label, value, note):
    # dedent is important: Streamlit must receive HTML starting at column zero.
    html = dedent(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """).strip()
    st.markdown(html, unsafe_allow_html=True)

def section_heading(title, subtitle=None):
    st.markdown(f'<div class="section-heading">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.caption(subtitle)

def safe_rate(series):
    return float(series.mean() * 100) if len(series) else 0.0

total_customers = len(df)
churned = int((df["Churn Value"] == 1).sum())
retained = int((df["Churn Value"] == 0).sum())
churn_rate = (churned / total_customers * 100) if total_customers else 0
retention_rate = (retained / total_customers * 100) if total_customers else 0
average_charges = float(df["Monthly Charges"].mean())
average_tenure = float(df["Tenure Months"].mean())

# ---------------------------------------------------------
# 5. SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        dedent("""
        <div class="brand">
            <div class="brand-icon">◈</div>
            <div class="brand-name">CHURN<br>INTELLIGENCE</div>
            <div class="brand-caption">CUSTOMER ANALYTICS PLATFORM</div>
        </div>
        """),
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        [
            "Dashboard Overview",
            "Customer Prediction",
            "Business Analytics",
            "Model Performance",
        ],
        label_visibility="collapsed",
    )
    st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">MODEL</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="model-pill"><span class="status-dot"></span>'
        'Random Forest Classifier</div>',
        unsafe_allow_html=True,
    )
    st.caption(f"Decision threshold · {threshold:.4f}")
    st.markdown('<div class="sidebar-bottom">TELCO CUSTOMER CHURN<br>DATA SCIENCE PORTFOLIO</div>',
                unsafe_allow_html=True)

# ---------------------------------------------------------
# 6. DASHBOARD OVERVIEW
# ---------------------------------------------------------
if page == "Dashboard Overview":
    st.markdown('<div class="eyebrow">CUSTOMER RETENTION ANALYTICS</div>', unsafe_allow_html=True)
    st.title("Customer Churn Intelligence")
    st.markdown(
        '<p class="page-subtitle">A data-driven view of customer retention, churn behaviour, '
        'and subscription performance.</p>',
        unsafe_allow_html=True,
    )

    section_heading("Business overview", "Key indicators across the customer base.")
    cols = st.columns(4)
    cards = [
        ("TOTAL CUSTOMERS", f"{total_customers:,}", "Customer records analysed"),
        ("CHURNED CUSTOMERS", f"{churned:,}", "Customers who discontinued"),
        ("CHURN RATE", f"{churn_rate:.2f}%", "Historical churn percentage"),
        ("RETENTION RATE", f"{retention_rate:.2f}%", "Customers retained"),
    ]
    for col, (label, value, note) in zip(cols, cards):
        with col:
            metric_card(label, value, note)

    st.write("")
    left, right = st.columns(2)
    with left:
        section_heading("Customer distribution")
        dist = df["Churn Label"].value_counts().reindex(["No", "Yes"]).dropna()
        fig = px.pie(
            values=dist.values,
            names=dist.index,
            hole=0.68,
            color=dist.index,
            color_discrete_map={"No": "#8294F4", "Yes": "#20C997"},
        )
        fig.update_traces(textinfo="percent+label", marker=dict(line=dict(color=BG, width=3)))
        st.plotly_chart(style_chart(fig, 340), use_container_width=True)

    with right:
        section_heading("Churn rate by contract")
        contract_data = (
            df.groupby("Contract", observed=False)["Churn Value"]
            .mean().mul(100).reset_index(name="Churn Rate")
        )
        fig = px.bar(
            contract_data, x="Contract", y="Churn Rate", color="Contract",
            text_auto=".1f", color_discrete_sequence=COLORS,
        )
        fig.update_layout(showlegend=False, yaxis_title="Churn rate (%)", xaxis_title="")
        st.plotly_chart(style_chart(fig, 340), use_container_width=True)

    st.markdown('<div class="content-divider"></div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        section_heading("Tenure distribution")
        fig = px.histogram(
            df, x="Tenure Months", color="Churn Label", nbins=28,
            color_discrete_map={"No": "#8294F4", "Yes": "#20C997"},
            barmode="overlay", opacity=0.82,
        )
        st.plotly_chart(style_chart(fig, 340), use_container_width=True)
    with right:
        section_heading("Monthly charges by customer status")
        fig = px.box(
            df, x="Churn Label", y="Monthly Charges", color="Churn Label",
            color_discrete_map={"No": "#8294F4", "Yes": "#20C997"},
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Monthly charges ($)")
        st.plotly_chart(style_chart(fig, 340), use_container_width=True)

    section_heading("Business snapshot")
    a, b = st.columns(2)
    with a:
        metric_card("AVERAGE MONTHLY CHARGES", f"${average_charges:.2f}",
                    "Average monthly customer subscription")
    with b:
        metric_card("AVERAGE CUSTOMER TENURE", f"{average_tenure:.1f} months",
                    "Average customer relationship duration")

# ---------------------------------------------------------
# 7. CUSTOMER PREDICTION
# ---------------------------------------------------------
elif page == "Customer Prediction":
    st.markdown('<div class="eyebrow">PREDICTIVE RISK ASSESSMENT</div>', unsafe_allow_html=True)
    st.title("Customer Churn Prediction")
    st.markdown(
        '<p class="page-subtitle">Enter a customer profile to estimate their probability of churn.</p>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        section_heading("Personal information")
        a, b, c = st.columns(3)
        with a:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with b:
            senior = st.selectbox("Senior citizen", ["No", "Yes"])
        with c:
            partner = st.selectbox("Partner", ["No", "Yes"])
        a, b = st.columns(2)
        with a:
            dependents = st.selectbox("Dependents", ["No", "Yes"])
        with b:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12)

        st.markdown('<div class="form-divider"></div>', unsafe_allow_html=True)
        section_heading("Subscription information")
        a, b, c = st.columns(3)
        with a:
            phone = st.selectbox("Phone service", ["Yes", "No"])
            multiple = st.selectbox("Multiple lines", ["No", "Yes", "No phone service"])
        with b:
            internet = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        with c:
            paperless = st.selectbox("Paperless billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)",
                 "Credit card (automatic)"],
            )

        st.markdown('<div class="form-divider"></div>', unsafe_allow_html=True)
        section_heading("Additional services")
        service_options = ["No", "Yes", "No internet service"]
        a, b, c = st.columns(3)
        with a:
            security = st.selectbox("Online security", service_options)
            backup = st.selectbox("Online backup", service_options)
        with b:
            protection = st.selectbox("Device protection", service_options)
            support = st.selectbox("Tech support", service_options)
        with c:
            tv = st.selectbox("Streaming TV", service_options)
            movies = st.selectbox("Streaming movies", service_options)

        st.markdown('<div class="form-divider"></div>', unsafe_allow_html=True)
        section_heading("Financial information")
        a, b = st.columns(2)
        with a:
            monthly = st.number_input("Monthly charges ($)", min_value=0.0, value=70.0, step=1.0)
        with b:
            total = st.number_input("Total charges ($)", min_value=0.0, value=840.0, step=10.0)

        submitted = st.form_submit_button("ANALYSE CUSTOMER RISK", use_container_width=True)

    if submitted:
        if tenure == 0 and total > 0:
            st.error("A customer with zero tenure should not have positive total charges.")
        else:
            customer = pd.DataFrame([{
                "Gender": gender,
                "Senior Citizen": senior,
                "Partner": partner,
                "Dependents": dependents,
                "Tenure Months": tenure,
                "Phone Service": phone,
                "Multiple Lines": multiple,
                "Internet Service": internet,
                "Online Security": security,
                "Online Backup": backup,
                "Device Protection": protection,
                "Tech Support": support,
                "Streaming TV": tv,
                "Streaming Movies": movies,
                "Contract": contract,
                "Paperless Billing": paperless,
                "Payment Method": payment,
                "Monthly Charges": monthly,
                "Total Charges": total,
            }])

            try:
                probability = float(model.predict_proba(customer)[0][1])
            except Exception as exc:
                st.error("The model could not process this customer profile. Check that the input "
                         "columns match the training pipeline.")
                st.exception(exc)
                st.stop()

            prediction = int(probability >= threshold)
            st.markdown('<div class="content-divider"></div>', unsafe_allow_html=True)
            section_heading("Prediction results")
            left, right = st.columns([1, 1.15])

            with left:
                gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%", "font": {"color": "#F4F7FC", "size": 38}},
                    title={"text": "Estimated churn probability",
                           "font": {"color": "#CBD5E1", "size": 14}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": "#94A3B8"},
                        "bar": {"color": "#8B9CF6"},
                        "bgcolor": "#172338",
                        "borderwidth": 0,
                        "steps": [
                            {"range": [0, 30], "color": "#123B36"},
                            {"range": [30, 60], "color": "#4A3820"},
                            {"range": [60, 100], "color": "#4A252E"},
                        ],
                    },
                ))
                st.plotly_chart(style_chart(gauge, 300), use_container_width=True)

            with right:
                if probability >= 0.60:
                    st.markdown('<div class="risk-banner risk-high">HIGH CHURN RISK</div>',
                                unsafe_allow_html=True)
                    actions = [
                        "Prioritise a retention conversation.",
                        "Review contract and pricing options.",
                        "Investigate possible service dissatisfaction.",
                    ]
                elif probability >= 0.30:
                    st.markdown('<div class="risk-banner risk-medium">MEDIUM CHURN RISK</div>',
                                unsafe_allow_html=True)
                    actions = [
                        "Monitor customer engagement.",
                        "Review service usage and satisfaction.",
                        "Consider relevant personalised incentives.",
                    ]
                else:
                    st.markdown('<div class="risk-banner risk-low">LOW CHURN RISK</div>',
                                unsafe_allow_html=True)
                    actions = [
                        "Maintain regular customer engagement.",
                        "Monitor satisfaction over time.",
                        "Explore relevant service upgrades.",
                    ]

                st.markdown("#### Recommended retention actions")
                for action in actions:
                    st.markdown(f'<div class="action-item">↗ &nbsp; {action}</div>',
                                unsafe_allow_html=True)

                label = "Predicted to churn" if prediction else "Predicted to stay"
                st.markdown(
                    f'<div class="prediction-outcome"><span>MODEL CLASSIFICATION</span>'
                    f'<strong>{label.upper()}</strong></div>',
                    unsafe_allow_html=True,
                )
                st.caption(f"Decision threshold: {threshold:.4f}. Model output is an estimate, "
                           "not a guarantee.")

# ---------------------------------------------------------
# 8. BUSINESS ANALYTICS
# ---------------------------------------------------------
elif page == "Business Analytics":
    st.markdown('<div class="eyebrow">CUSTOMER BEHAVIOUR EXPLORER</div>', unsafe_allow_html=True)
    st.title("Business Analytics")
    st.markdown(
        '<p class="page-subtitle">Explore churn patterns across contracts, payment methods, '
        'tenure and customer spending.</p>',
        unsafe_allow_html=True,
    )

    a, b = st.columns(2)
    with a:
        section_heading("Churn rate by contract")
        contract_data = df.groupby("Contract", observed=False)["Churn Value"].mean().mul(100).reset_index()
        contract_data.columns = ["Contract", "Churn Rate"]
        fig = px.bar(contract_data, x="Contract", y="Churn Rate", color="Contract",
                     text_auto=".1f", color_discrete_sequence=COLORS)
        fig.update_layout(showlegend=False, yaxis_title="Churn rate (%)", xaxis_title="")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with b:
        section_heading("Churn rate by payment method")
        payment_data = df.groupby("Payment Method", observed=False)["Churn Value"].mean().mul(100).reset_index()
        payment_data.columns = ["Payment Method", "Churn Rate"]
        fig = px.bar(payment_data, x="Churn Rate", y="Payment Method", orientation="h",
                     text_auto=".1f", color="Churn Rate", color_continuous_scale="Teal")
        fig.update_layout(yaxis_title="", xaxis_title="Churn rate (%)")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    a, b = st.columns(2)
    with a:
        section_heading("Churn behaviour by tenure")
        tenure_data = df.groupby("Tenure Months", observed=False)["Churn Value"].mean().mul(100).reset_index()
        tenure_data.columns = ["Tenure Months", "Churn Rate"]
        fig = px.line(tenure_data, x="Tenure Months", y="Churn Rate", markers=True)
        fig.update_traces(line_color="#8B9CF6", line_width=3)
        fig.update_layout(yaxis_title="Churn rate (%)")
        st.plotly_chart(style_chart(fig), use_container_width=True)
    with b:
        section_heading("Monthly charges by churn status")
        fig = px.box(df, x="Churn Label", y="Monthly Charges", color="Churn Label",
                     color_discrete_map={"No": "#8294F4", "Yes": "#20C997"})
        fig.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(style_chart(fig), use_container_width=True)

    st.markdown('<div class="content-divider"></div>', unsafe_allow_html=True)
    section_heading("Customer data explorer", "Filter the historical customer records and export the result.")
    status = st.selectbox("Filter customer status", ["All", "Churned", "Retained"])
    if status == "Churned":
        filtered = df[df["Churn Value"] == 1]
    elif status == "Retained":
        filtered = df[df["Churn Value"] == 0]
    else:
        filtered = df

    display_cols = [
        col for col in [
            "Gender", "Tenure Months", "Contract", "Payment Method",
            "Monthly Charges", "Churn Label",
        ] if col in filtered.columns
    ]
    st.caption(f"{len(filtered):,} customer records")
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
    st.download_button(
        "Download filtered customer data",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="customer_churn_data.csv",
        mime="text/csv",
    )

# ---------------------------------------------------------
# 9. MODEL PERFORMANCE
# ---------------------------------------------------------
elif page == "Model Performance":
    st.markdown('<div class="eyebrow">MODEL EVALUATION</div>', unsafe_allow_html=True)
    st.title("Model Performance")
    st.markdown(
        '<p class="page-subtitle">Evaluation results from the held-out test dataset.</p>',
        unsafe_allow_html=True,
    )

    if not metrics:
        st.warning("model_metrics.json was not found. Add it to the models folder.")
    else:
        required_metric_keys = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        missing = [key for key in required_metric_keys if key not in metrics]
        if missing:
            st.error(f"Metrics file is missing these keys: {', '.join(missing)}")
        else:
            section_heading("Classification metrics")
            vals = [
                ("ACCURACY", f"{metrics['accuracy'] * 100:.2f}%", "Overall correct predictions"),
                ("PRECISION", f"{metrics['precision'] * 100:.2f}%", "Positive predictions that were correct"),
                ("RECALL", f"{metrics['recall'] * 100:.2f}%", "Actual churners identified"),
                ("F1 SCORE", f"{metrics['f1_score']:.4f}", "Balance of precision and recall"),
                ("ROC-AUC", f"{metrics['roc_auc']:.4f}", "Ability to distinguish the classes"),
            ]
            top = st.columns(3)
            for col, item in zip(top, vals[:3]):
                with col:
                    metric_card(*item)
            bottom = st.columns(2)
            for col, item in zip(bottom, vals[3:]):
                with col:
                    metric_card(*item)

            if "confusion_matrix" in metrics:
                st.markdown('<div class="content-divider"></div>', unsafe_allow_html=True)
                section_heading("Confusion matrix")
                cm = np.asarray(metrics["confusion_matrix"])
                if cm.shape == (2, 2):
                    fig = go.Figure(data=go.Heatmap(
                        z=cm,
                        x=["Predicted stay", "Predicted churn"],
                        y=["Actual stay", "Actual churn"],
                        text=cm,
                        texttemplate="%{text}",
                        colorscale=[[0, "#172338"], [1, "#8294F4"]],
                        showscale=False,
                        textfont={"size": 18, "color": "#FFFFFF"},
                    ))
                    fig.update_layout(xaxis_title="Predicted class", yaxis_title="Actual class")
                    st.plotly_chart(style_chart(fig, 420), use_container_width=True)
                else:
                    st.warning("The confusion matrix in model_metrics.json is not 2 × 2.")

            st.markdown('<div class="content-divider"></div>', unsafe_allow_html=True)
            section_heading("Model information")
            x, y = st.columns(2)
            with x:
                st.markdown("**Algorithm**  \nRandom Forest Classifier")
                st.markdown(f"**Classification threshold**  \n{threshold:.4f}")
            with y:
                st.markdown("**Evaluation**  \nHeld-out test dataset")
                st.markdown("**Target variable**  \nCustomer churn")

# ---------------------------------------------------------
# 10. FOOTER
# ---------------------------------------------------------
st.markdown(
    dedent("""
    <div class="app-footer">
        <div class="footer-title">CHURN INTELLIGENCE</div>
        <div>Built with Python · Scikit-learn · Streamlit · Plotly</div>
        <div class="footer-subtitle">DATA SCIENCE PORTFOLIO PROJECT</div>
    </div>
    """).strip(),
    unsafe_allow_html=True,
)
