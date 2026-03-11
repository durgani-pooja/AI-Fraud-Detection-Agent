import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import joblib
from datetime import datetime
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_PATH    = os.path.join(BASE_DIR, "dataset", "creditcard.csv")
MODEL_PATH   = os.path.join(BASE_DIR, "..", "model", "fraud_model.pkl")
RESULTS_PATH = os.path.join(BASE_DIR, "..", "model", "model_results.csv")
DB_PATH      = os.path.join(BASE_DIR, "..", "data", "fraud_history.csv")
os.makedirs(os.path.join(BASE_DIR, "..", "data"), exist_ok=True)

# ── Page Config ────────────────────────────────────────────────
st.set_page_config(
    page_title = "FraudShield AI",
    page_icon  = "🛡️",
    layout     = "wide"
)

# ── Global Dark Theme CSS ──────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=DM+Mono:wght@300;400;500&display=swap');

* { font-family: 'Syne', sans-serif; }
code, .mono { font-family: 'DM Mono', monospace; }

/* Background */
.stApp {
    background: #080c14;
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #0d1117 !important;
    border-right: 1px solid #1e2d40;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #00d4ff, #0066ff) !important;
    color: #000 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 1.5rem !important;
    font-family: 'Syne', sans-serif !important;
    letter-spacing: 0.05em !important;
    transition: all 0.3s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(0, 212, 255, 0.4) !important;
}

/* Inputs */
.stTextInput > div > div > input {
    background: #0d1117 !important;
    border: 1px solid #1e2d40 !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
    font-family: 'DM Mono', monospace !important;
}
.stTextInput > div > div > input:focus {
    border-color: #00d4ff !important;
    box-shadow: 0 0 0 2px rgba(0, 212, 255, 0.2) !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background: #0d1117;
    border: 1px solid #1e2d40;
    border-radius: 12px;
    padding: 1rem;
}

/* Radio buttons */
.stRadio > div { gap: 0.5rem; }

/* Divider */
hr { border-color: #1e2d40 !important; }

/* Cards */
.fraud-card {
    background: linear-gradient(135deg, #1a0a0a, #2d0f0f);
    border: 1px solid #ff4444;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
}
.normal-card {
    background: linear-gradient(135deg, #0a1a0a, #0f2d0f);
    border: 1px solid #00cc66;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
}
.info-card {
    background: #0d1117;
    border: 1px solid #1e2d40;
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
}

/* Profile avatar */
.avatar {
    width: 80px; height: 80px;
    border-radius: 50%;
    background: linear-gradient(135deg, #00d4ff, #0066ff);
    display: flex; align-items: center; justify-content: center;
    font-size: 2rem; font-weight: 800;
    margin: 0 auto 1rem auto;
    text-align: center;
}

/* Login page */
.login-container {
    max-width: 420px;
    margin: 5vh auto;
    background: #0d1117;
    border: 1px solid #1e2d40;
    border-radius: 20px;
    padding: 3rem 2.5rem;
    box-shadow: 0 25px 60px rgba(0,0,0,0.5);
}
.login-logo {
    font-size: 3.5rem;
    text-align: center;
    margin-bottom: 0.5rem;
}
.login-title {
    font-size: 1.8rem;
    font-weight: 800;
    text-align: center;
    color: #ffffff;
    letter-spacing: -0.02em;
    margin-bottom: 0.25rem;
}
.login-subtitle {
    font-size: 0.85rem;
    text-align: center;
    color: #4a6080;
    font-family: 'DM Mono', monospace;
    margin-bottom: 2rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}
.scan-line {
    height: 2px;
    background: linear-gradient(90deg, transparent, #00d4ff, transparent);
    animation: scan 2s infinite;
    margin-bottom: 2rem;
}
@keyframes scan {
    0%   { opacity: 0.3; }
    50%  { opacity: 1; }
    100% { opacity: 0.3; }
}
.credential-hint {
    background: #0a1628;
    border: 1px solid #1e2d40;
    border-radius: 10px;
    padding: 1rem;
    margin-top: 1rem;
    font-family: 'DM Mono', monospace;
    font-size: 0.8rem;
    color: #4a6080;
}
.credential-hint span { color: #00d4ff; }
</style>
""", unsafe_allow_html=True)

# ── User Database ──────────────────────────────────────────────
USERS = {
    "admin": {
        "password": "fraud123",
        "role":     "Administrator",
        "email":    "admin@fraudshield.ai",
        "joined":   "Jan 2026",
        "avatar":   "A"
    },
    "analyst": {
        "password": "detect456",
        "role":     "Fraud Analyst",
        "email":    "analyst@fraudshield.ai",
        "joined":   "Feb 2026",
        "avatar":   "B"
    },
    "manager": {
        "password": "manager789",
        "role":     "Risk Manager",
        "email":    "manager@fraudshield.ai",
        "joined":   "Mar 2026",
        "avatar":   "C"
    },
}

# ── Session State Defaults ─────────────────────────────────────
if "logged_in"   not in st.session_state: st.session_state.logged_in   = False
if "username"    not in st.session_state: st.session_state.username    = ""
if "login_error" not in st.session_state: st.session_state.login_error = ""

# ══════════════════════════════════════════════════════════════
# LOGIN PAGE
# ══════════════════════════════════════════════════════════════
if not st.session_state.logged_in:

    _, center, _ = st.columns([1, 1.2, 1])
    with center:
        st.markdown("""
        <div class="login-container">
            <div class="login-logo">🛡️</div>
            <div class="login-title">FraudShield AI</div>
            <div class="login-subtitle">SECURE ACCESS PORTAL</div>
            <div class="scan-line"></div>
        </div>
        """, unsafe_allow_html=True)

        username = st.text_input("", placeholder="👤  Enter username", label_visibility="collapsed")
        password = st.text_input("", placeholder="🔑  Enter password", type="password", label_visibility="collapsed")

        st.markdown("<br>", unsafe_allow_html=True)

        if st.button("ACCESS SYSTEM →", use_container_width=True):
            if username in USERS and USERS[username]["password"] == password:
                st.session_state.logged_in = True
                st.session_state.username  = username
                st.session_state.login_time = datetime.now().strftime("%d %b %Y, %H:%M")
                st.rerun()
            else:
                st.error("❌ Invalid credentials. Please try again.")

        st.markdown("""
        <div class="credential-hint">
            <b style="color:#e2e8f0;">Demo Credentials</b><br><br>
            👤 <span>admin</span> / <span>fraud123</span><br>
            👤 <span>analyst</span> / <span>detect456</span><br>
            👤 <span>manager</span> / <span>manager789</span>
        </div>
        """, unsafe_allow_html=True)

    st.stop()

# ── Load Data & Model ──────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip()
    return df

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

data  = load_data()
model = load_model()

user  = USERS[st.session_state.username]

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style="text-align:center; padding:1rem 0;">
        <div class="avatar">{user['avatar']}</div>
        <div style="font-weight:700; font-size:1rem; color:#e2e8f0;">
            {st.session_state.username}
        </div>
        <div style="font-size:0.75rem; color:#00d4ff; font-family:'DM Mono',monospace;
                    text-transform:uppercase; letter-spacing:0.1em;">
            {user['role']}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio("", [
        "📊  Overview",
        "🔮  Predict Transaction",
        "📋  Transaction History",
        "📈  Model Performance",
        "👤  My Profile",
    ], label_visibility="collapsed")

    st.markdown("---")

    # Quick stats in sidebar
    if os.path.exists(DB_PATH):
        hist = pd.read_csv(DB_PATH)
        st.markdown(f"""
        <div style="font-family:'DM Mono',monospace; font-size:0.75rem; color:#4a6080;">
            SESSION STATS<br><br>
            <span style="color:#e2e8f0;">Predictions: </span>
            <span style="color:#00d4ff;">{len(hist)}</span><br>
            <span style="color:#e2e8f0;">Frauds Found: </span>
            <span style="color:#ff4444;">{(hist['Prediction']=='FRAUD').sum()}</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

    if st.button("🚪  Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.rerun()

# ══════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════
if "Overview" in page:
    st.markdown("# 📊 Transaction Overview")
    st.markdown("---")

    fraud_counts  = data["Class"].value_counts()
    total         = len(data)
    fraud_count   = int(fraud_counts.get(1, 0))
    normal_count  = int(fraud_counts.get(0, 0))
    fraud_percent = (fraud_count / total) * 100

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("📋 Total Transactions", f"{total:,}")
    col2.metric("✅ Normal",             f"{normal_count:,}")
    col3.metric("🚨 Fraud",              f"{fraud_count:,}")
    col4.metric("⚠️ Fraud Rate",        f"{fraud_percent:.3f}%")
    st.markdown("---")

    col5, col6 = st.columns(2)
    with col5:
        st.subheader("Fraud vs Normal")
        fig1 = px.pie(
            values=[normal_count, fraud_count],
            names=["Normal", "Fraud"],
            color_discrete_map={"Normal": "#00cc66", "Fraud": "#ff4444"},
            hole=0.5
        )
        fig1.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(0,0,0,0)",
            font_color   ="#e2e8f0"
        )
        st.plotly_chart(fig1, use_container_width=True)

    with col6:
        st.subheader("Transaction Amount Distribution")
        fig2 = px.histogram(
            data, x="Amount", nbins=50,
            color_discrete_sequence=["#00d4ff"]
        )
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(0,0,0,0)",
            font_color   ="#e2e8f0"
        )
        st.plotly_chart(fig2, use_container_width=True)

    col7, col8 = st.columns(2)
    with col7:
        st.subheader("Fraud Over Time")
        fraud_data = data[data["Class"] == 1].copy()
        time_col   = [c for c in fraud_data.columns if "Time" in c][0]
        fig3 = px.scatter(
            fraud_data, x=time_col, y="Amount",
            color_discrete_sequence=["#ff4444"],
            opacity=0.6
        )
        fig3.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(0,0,0,0)",
            font_color   ="#e2e8f0"
        )
        st.plotly_chart(fig3, use_container_width=True)

    with col8:
        st.subheader("Amount: Fraud vs Normal")
        fig4 = px.box(
            data, x="Class", y="Amount",
            color="Class",
            color_discrete_map={0: "#00cc66", 1: "#ff4444"}
        )
        fig4.update_xaxes(tickvals=[0, 1], ticktext=["Normal", "Fraud"])
        fig4.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor ="rgba(0,0,0,0)",
            font_color   ="#e2e8f0"
        )
        st.plotly_chart(fig4, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 2 — PREDICT
# ══════════════════════════════════════════════════════════════
elif "Predict" in page:
    st.markdown("# 🔮 Predict a Transaction")
    st.info("💡 Enter transaction details — AI will instantly tell you if it's fraud!")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Transaction Details")
        amount = st.number_input("💵 Amount ($)", min_value=0.0, value=100.0, step=10.0)
        time   = st.number_input("⏱️ Time (seconds)", min_value=0.0, value=0.0)
        st.caption("V features are anonymized PCA values from the bank")
        v1 = st.slider("V1", -5.0, 5.0, 0.0, 0.1)
        v2 = st.slider("V2", -5.0, 5.0, 0.0, 0.1)
        v3 = st.slider("V3", -5.0, 5.0, 0.0, 0.1)
        v4 = st.slider("V4", -5.0, 5.0, 0.0, 0.1)
        v5 = st.slider("V5", -5.0, 5.0, 0.0, 0.1)

    with col2:
        st.subheader("AI Result")
        if st.button("🔍 ANALYZE TRANSACTION", use_container_width=True):
            n_features     = model.n_features_in_
            input_data     = np.zeros(n_features)
            input_data[0]  = time
            input_data[1]  = v1
            input_data[2]  = v2
            input_data[3]  = v3
            input_data[4]  = v4
            input_data[5]  = v5
            input_data[-1] = amount

            prediction  = model.predict([input_data])[0]
            probability = model.predict_proba([input_data])[0]

            if prediction == 1:
                st.markdown(f"""
                <div class="fraud-card">
                    <h2 style="color:#ff4444; margin:0;">🚨 FRAUD DETECTED</h2>
                    <p style="color:#ff8888; font-family:'DM Mono',monospace; margin:0.5rem 0 0 0;">
                        Confidence: {probability[1]*100:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="normal-card">
                    <h2 style="color:#00cc66; margin:0;">✅ TRANSACTION NORMAL</h2>
                    <p style="color:#66ff99; font-family:'DM Mono',monospace; margin:0.5rem 0 0 0;">
                        Confidence: {probability[0]*100:.2f}%
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # Gauge
            fig5 = go.Figure(go.Indicator(
                mode  = "gauge+number",
                value = probability[1] * 100,
                title = {"text": "Fraud Risk %", "font": {"color": "#e2e8f0"}},
                number= {"font": {"color": "#e2e8f0"}},
                gauge = {
                    "axis": {"range": [0, 100],
                             "tickcolor": "#4a6080"},
                    "bar":  {"color": "#ff4444" if prediction == 1 else "#00cc66"},
                    "bgcolor": "#0d1117",
                    "steps": [
                        {"range": [0,  40], "color": "#0a1a0a"},
                        {"range": [40, 70], "color": "#1a1a0a"},
                        {"range": [70, 100],"color": "#1a0a0a"},
                    ]
                }
            ))
            fig5.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=280
            )
            st.plotly_chart(fig5, use_container_width=True)

            # Save to history
            new_row = pd.DataFrame([{
                "Timestamp":  datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "User":       st.session_state.username,
                "Amount":     amount,
                "Prediction": "FRAUD" if prediction == 1 else "NORMAL",
                "Confidence": f"{probability[1]*100:.2f}%"
            }])
            if os.path.exists(DB_PATH):
                history = pd.read_csv(DB_PATH)
                history = pd.concat([history, new_row], ignore_index=True)
            else:
                history = new_row
            history.to_csv(DB_PATH, index=False)
            st.caption("✅ Saved to transaction history!")

# ══════════════════════════════════════════════════════════════
# PAGE 3 — HISTORY
# ══════════════════════════════════════════════════════════════
elif "History" in page:
    st.markdown("# 📋 Transaction History")
    st.info("Every prediction is automatically logged here!")
    st.markdown("---")

    if os.path.exists(DB_PATH):
        df     = pd.read_csv(DB_PATH)
        total  = len(df)
        frauds = int((df["Prediction"] == "FRAUD").sum())
        normal = int((df["Prediction"] == "NORMAL").sum())

        col1, col2, col3 = st.columns(3)
        col1.metric("Total Predictions", total)
        col2.metric("✅ Normal",          normal)
        col3.metric("🚨 Fraud",           frauds)
        st.markdown("---")

        def color_rows(row):
            color = "background-color: #1a0a0a; color: #ff8888" \
                    if row["Prediction"] == "FRAUD" \
                    else "background-color: #0a1a0a; color: #66ff99"
            return [color] * len(row)

        st.dataframe(
            df.style.apply(color_rows, axis=1),
            use_container_width=True,
            height=400
        )

        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download as CSV", csv, "history.csv", "text/csv")
    else:
        st.warning("No history yet! Go to 🔮 Predict Transaction first.")

# ══════════════════════════════════════════════════════════════
# PAGE 4 — MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════
elif "Performance" in page:
    st.markdown("# 📈 Model Performance")
    st.markdown("---")

    X = data.drop("Class", axis=1)
    y = data["Class"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔲 Confusion Matrix")
        cm   = confusion_matrix(y_test, y_pred)
        fig6 = px.imshow(
            cm, text_auto=True,
            labels=dict(x="Predicted", y="Actual"),
            x=["Normal", "Fraud"],
            y=["Normal", "Fraud"],
            color_continuous_scale="Blues"
        )
        fig6.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color   ="#e2e8f0"
        )
        st.plotly_chart(fig6, use_container_width=True)

    with col2:
        if hasattr(model, "feature_importances_"):
            st.subheader("🎯 Top 10 Features")
            importances   = model.feature_importances_
            feature_names = X.columns
            indices = np.argsort(importances)[::-1][:10]
            fig7 = px.bar(
                x=[importances[i] for i in indices],
                y=[feature_names[i] for i in indices],
                orientation="h",
                color=[importances[i] for i in indices],
                color_continuous_scale="Teal"
            )
            fig7.update_layout(
                yaxis={"autorange": "reversed"},
                paper_bgcolor="rgba(0,0,0,0)",
                font_color   ="#e2e8f0"
            )
            st.plotly_chart(fig7, use_container_width=True)

    if os.path.exists(RESULTS_PATH):
        st.subheader("🏆 Model Comparison")
        results_df = pd.read_csv(RESULTS_PATH)
        fig8 = px.bar(
            results_df.sort_values("F1 Score"),
            x="F1 Score", y="Model",
            orientation="h",
            color="F1 Score",
            color_continuous_scale="RdYlGn",
            text="F1 Score"
        )
        fig8.update_traces(texttemplate="%{text:.4f}", textposition="outside")
        fig8.update_layout(
            xaxis_range=[0, 1],
            paper_bgcolor="rgba(0,0,0,0)",
            font_color   ="#e2e8f0"
        )
        st.plotly_chart(fig8, use_container_width=True)

# ══════════════════════════════════════════════════════════════
# PAGE 5 — USER PROFILE
# ══════════════════════════════════════════════════════════════
elif "Profile" in page:
    st.markdown("# 👤 My Profile")
    st.markdown("---")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"""
        <div class="info-card" style="text-align:center;">
            <div class="avatar">{user['avatar']}</div>
            <div style="font-size:1.4rem; font-weight:800;
                        color:#ffffff; margin-bottom:0.25rem;">
                {st.session_state.username}
            </div>
            <div style="font-size:0.8rem; color:#00d4ff;
                        font-family:'DM Mono',monospace;
                        text-transform:uppercase; letter-spacing:0.1em;">
                {user['role']}
            </div>
            <hr style="border-color:#1e2d40; margin:1rem 0;">
            <div style="font-size:0.8rem; color:#4a6080;
                        font-family:'DM Mono',monospace; text-align:left;">
                📧 {user['email']}<br><br>
                📅 Joined: {user['joined']}<br><br>
                🕐 Last login:<br>
                {st.session_state.get('login_time', 'This session')}
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.subheader("📊 My Activity")

        if os.path.exists(DB_PATH):
            df       = pd.read_csv(DB_PATH)
            # Filter by current user if User column exists
            if "User" in df.columns:
                my_df = df[df["User"] == st.session_state.username]
            else:
                my_df = df

            total_pred  = len(my_df)
            total_fraud = int((my_df["Prediction"] == "FRAUD").sum()) if total_pred > 0 else 0
            total_norm  = int((my_df["Prediction"] == "NORMAL").sum()) if total_pred > 0 else 0

            c1, c2, c3 = st.columns(3)
            c1.metric("My Predictions", total_pred)
            c2.metric("Frauds Found",   total_fraud)
            c3.metric("Normal",         total_norm)

            if total_pred > 0:
                st.markdown("<br>", unsafe_allow_html=True)
                fig9 = px.pie(
                    values=[total_norm, total_fraud],
                    names=["Normal", "Fraud"],
                    color_discrete_map={"Normal": "#00cc66", "Fraud": "#ff4444"},
                    hole=0.5,
                    title="My Prediction Breakdown"
                )
                fig9.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color   ="#e2e8f0",
                    height=300
                )
                st.plotly_chart(fig9, use_container_width=True)
            else:
                st.info("No predictions yet! Go to 🔮 Predict Transaction to get started.")
        else:
            st.info("No activity yet! Go to 🔮 Predict Transaction to get started.")

        st.markdown("---")
        st.subheader("🔑 Account Details")
        st.markdown(f"""
        <div class="info-card">
            <table style="width:100%; font-family:'DM Mono',monospace;
                          font-size:0.85rem; color:#e2e8f0;">
                <tr>
                    <td style="color:#4a6080; padding:0.4rem 0;">Username</td>
                    <td style="color:#00d4ff;">{st.session_state.username}</td>
                </tr>
                <tr>
                    <td style="color:#4a6080; padding:0.4rem 0;">Role</td>
                    <td>{user['role']}</td>
                </tr>
                <tr>
                    <td style="color:#4a6080; padding:0.4rem 0;">Email</td>
                    <td>{user['email']}</td>
                </tr>
                <tr>
                    <td style="color:#4a6080; padding:0.4rem 0;">Member Since</td>
                    <td>{user['joined']}</td>
                </tr>
                <tr>
                    <td style="color:#4a6080; padding:0.4rem 0;">Access Level</td>
                    <td style="color:#00cc66;">● Active</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)