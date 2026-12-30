import pandas as pd
import plotly.express as px
import streamlit as st

from model import generate_network_data, predict_flows, train_nids_model

st.set_page_config(
    page_title="AI NIDS & SOC Dashboard",
    page_icon="🛡️",
    layout="wide",
)

# Cache model training so UI interactions stay instantaneous
@st.cache_resource
def get_trained_engine():
    train_df = generate_network_data(n_samples=3000, attack_ratio=0.35, seed=42)
    return train_nids_model(train_df)


clf, encoder, model_acc, class_report, feat_imp_df = get_trained_engine()

# Header
st.title("🛡️ AI Network Intrusion Detection System (NIDS) & SOC Dashboard")
st.caption("Real-time network flow anomaly classification powered by Random Forest & Plotly")

# Sidebar Controls
st.sidebar.header("⚙️ SOC Control Panel")
mode = st.sidebar.radio(
    "Traffic Ingestion Mode",
    ["Simulate Live Network Traffic", "Upload CSV Traffic Logs"],
)

if mode == "Simulate Live Network Traffic":
    n_flows = st.sidebar.slider("Number of Network Flows", min_value=50, max_value=500, value=200, step=25)
    attack_pct = st.sidebar.slider("Simulated Attack Ratio (%)", min_value=5, max_value=60, value=25, step=5)
    sim_seed = st.sidebar.number_input("Traffic Capture Seed", min_value=1, max_value=9999, value=101)
    raw_df = generate_network_data(n_samples=n_flows, attack_ratio=attack_pct / 100.0, seed=int(sim_seed))
else:
    st.sidebar.info(
        "Required CSV columns: `duration`, `protocol_type`, `src_bytes`, `dst_bytes`, "
        "`packet_rate`, `syn_error_rate`, `failed_logins`, `dst_port`"
    )
    uploaded_file = st.sidebar.file_uploader("Upload Network Flow CSV", type=["csv"])
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        st.warning("No CSV uploaded yet — displaying 150 sample flows below.")
        raw_df = generate_network_data(n_samples=150, attack_ratio=0.25, seed=7)

# Run NIDS Inference
analyzed_df = predict_flows(raw_df, clf, encoder)

# Top KPI Cards
total_flows = len(analyzed_df)
threats_df = analyzed_df[analyzed_df["predicted_label"] != "Normal"]
total_threats = len(threats_df)
critical_alerts = len(analyzed_df[analyzed_df["severity"] == "CRITICAL"])

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Flows Analyzed", f"{total_flows:,}")
col2.metric("Threats Detected", f"{total_threats:,}", delta=f"{(total_threats / total_flows) * 100:.1f}% of traffic", delta_color="inverse")
col3.metric("Critical SOC Alerts", f"{critical_alerts:,}", delta="Immediate Action" if critical_alerts > 0 else "0 Critical", delta_color="inverse")
col4.metric("Random Forest Accuracy", f"{model_acc * 100:.2f}%")

st.divider()

# Row 1: Scatter Plot & Donut Chart
chart_col1, chart_col2 = st.columns([3, 2])

color_map = {
    "Normal": "#2ecc71",
    "Port Scan": "#f1c40f",
    "Brute Force": "#e67e22",
    "DoS Flood": "#e74c3c",
}

with chart_col1:
    st.subheader("📡 Network Anomaly Scatter (Source Bytes vs. Packet Rate)")
    fig_scatter = px.scatter(
        analyzed_df,
        x="src_bytes",
        y="packet_rate",
        color="predicted_label",
        color_discrete_map=color_map,
        hover_data=["protocol_type", "dst_port", "syn_error_rate", "failed_logins", "severity"],
        log_x=True,
        log_y=True,
        labels={
            "src_bytes": "Source Bytes (Log Scale)",
            "packet_rate": "Packet Rate / sec (Log Scale)",
            "predicted_label": "Traffic Class",
        },
        template="plotly_dark",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with chart_col2:
    st.subheader("📊 Traffic Threat Distribution")
    dist_df = analyzed_df["predicted_label"].value_counts().reset_index()
    dist_df.columns = ["Traffic Class", "Count"]
    fig_pie = px.pie(
        dist_df,
        names="Traffic Class",
        values="Count",
        hole=0.45,
        color="Traffic Class",
        color_discrete_map=color_map,
        template="plotly_dark",
    )
    st.plotly_chart(fig_pie, use_container_width=True)

# Row 2: Feature Importance & SOC Alert Table
bottom_col1, bottom_col2 = st.columns([2, 3])

with bottom_col1:
    st.subheader("🧠 Model Feature Importance")
    fig_imp = px.bar(
        feat_imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
        template="plotly_dark",
    )
    fig_imp.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

with bottom_col2:
    st.subheader("🚨 Live SOC Incident & Threat Alert Log")
    severity_filter = st.multiselect(
        "Filter by Severity Level",
        options=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
        default=["CRITICAL", "HIGH", "MEDIUM"],
    )
    filtered_logs = analyzed_df[analyzed_df["severity"].isin(severity_filter)]

    display_cols = [
        "predicted_label",
        "severity",
        "protocol_type",
        "dst_port",
        "packet_rate",
        "syn_error_rate",
        "failed_logins",
        "mitigation_action",
    ]
    st.dataframe(filtered_logs[display_cols], use_container_width=True, height=320)

    csv_export = analyzed_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="⬇️ Download Full SOC Threat Report (CSV)",
        data=csv_export,
        file_name="nids_soc_threat_report.csv",
        mime="text/csv",
    )
