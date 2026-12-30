# 🛡️ AI Network Intrusion Detection System (NIDS) & SOC Dashboard

A real-time network anomaly detection and Security Operations Center (SOC) dashboard built with **Python, Pure NumPy, Pandas, Streamlit, and Plotly**. 

Instead of relying on black-box ML wrappers, this project implements a **60-Tree CART Random Forest Classifier from scratch in NumPy** (using Gini Impurity, bootstrap aggregating, and majority voting) to classify network flows and generate prioritized SOC mitigation actions.

### 📡 Live Network Traffic Simulation Mode
![AI NIDS Live Simulation Dashboard](demo.png)

### 📂 Custom CSV Log Ingestion & Threat Triage
![AI NIDS Custom CSV Log Analysis](csv_demo.png)



## 🚀 Key Features
- **Pure-NumPy Random Forest Engine (`model.py`):** Custom CART decision tree builder using Gini Impurity ($1 - \sum p_i^2$) and random feature subsampling ($\sqrt{d}$), achieving **~98–100% test accuracy** on NSL-KDD/CIC-IDS2017-modeled network flow features.
- **Multi-Class Attack Detection:** Classifies traffic into **Normal**, **DoS Flood**, **Port Scan**, and **Brute Force** attacks based on `duration`, `protocol_type`, `src_bytes`, `dst_bytes`, `packet_rate`, `syn_error_rate`, `failed_logins`, and `dst_port`.
- **Automated SOC Severity & Mitigation Tagger:** Assigns `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL` risk levels alongside actionable defense recommendations (e.g., `ufw` IP blocking, SYN cookies, Fail2Ban rate-limiting).
- **Dual Ingestion Modes (`app.py`):** Supports both an interactive **Live Network Traffic Simulator** and **Custom CSV Log Uploads** with downloadable incident reports.
- **Explainable Visual Analytics:** Log-scale anomaly scatter plot, threat distribution donut chart, and Gini-based Feature Importance ranking.

## 🛠️ Tech Stack
- **Language:** Python 3
- **ML & Data Processing:** NumPy, Pandas
- **Web Dashboard & Visualization:** Streamlit, Plotly

## ⚙️ Quick Start
```bash
git clone https://github.com
cd ai-nids-dashboard
pip install -r requirements.txt
streamlit run app.py
```
