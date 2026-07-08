# =============================================================================
# AI-Based Employee Insider Threat Detection - Streamlit Application
# Author: Final Year B.Tech IT Project
# Description: Complete ML-powered insider threat detection web application
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import warnings
import time
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
                               ExtraTreesClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve,
                              precision_recall_curve)
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import mutual_info_classif

warnings.filterwarnings('ignore')

# ─── PAGE CONFIGURATION ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Insider Threat Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── GLOBAL STYLES ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* ── Import Fonts ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

    /* ── Root Variables ── */
    :root {
        --primary: #6C63FF;
        --secondary: #FF6584;
        --success: #00C9A7;
        --warning: #FFD93D;
        --danger: #FF6B6B;
        --dark: #0D0D1A;
        --card-bg: rgba(255,255,255,0.05);
        --border: rgba(108,99,255,0.3);
    }

    /* ── Main Background ── */
    .stApp {
        background: linear-gradient(135deg, #0D0D1A 0%, #1A1A2E 50%, #16213E 100%);
        font-family: 'Inter', sans-serif;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1A1A2E 0%, #16213E 100%);
        border-right: 1px solid rgba(108,99,255,0.3);
    }
    [data-testid="stSidebar"] .stRadio label {
        color: #A0AEC0 !important;
        font-size: 0.95rem;
    }

    /* ── Metric Cards ── */
    [data-testid="stMetric"] {
        background: rgba(108,99,255,0.1);
        border: 1px solid rgba(108,99,255,0.3);
        border-radius: 12px;
        padding: 1rem;
    }
    [data-testid="stMetricLabel"] { color: #A0AEC0 !important; }
    [data-testid="stMetricValue"] { color: #FFFFFF !important; font-weight: 700 !important; }

    /* ── Custom Cards ── */
    .hero-card {
        background: linear-gradient(135deg, rgba(108,99,255,0.2), rgba(255,101,132,0.1));
        border: 1px solid rgba(108,99,255,0.4);
        border-radius: 20px;
        padding: 2.5rem;
        margin: 1rem 0;
        text-align: center;
    }
    .hero-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .hero-subtitle {
        color: #A0AEC0;
        font-size: 1.1rem;
        margin-bottom: 1.5rem;
    }

    /* ── Section Headers ── */
    .section-header {
        font-family: 'Outfit', sans-serif;
        font-size: 1.6rem;
        font-weight: 700;
        color: #FFFFFF;
        padding: 0.5rem 0;
        border-bottom: 2px solid #6C63FF;
        margin-bottom: 1.5rem;
    }

    /* ── Status Cards ── */
    .status-normal {
        background: linear-gradient(135deg, rgba(0,201,167,0.2), rgba(0,201,167,0.05));
        border: 2px solid #00C9A7;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .status-warning {
        background: linear-gradient(135deg, rgba(255,217,61,0.2), rgba(255,217,61,0.05));
        border: 2px solid #FFD93D;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }
    .status-threat {
        background: linear-gradient(135deg, rgba(255,107,107,0.2), rgba(255,107,107,0.05));
        border: 2px solid #FF6B6B;
        border-radius: 16px;
        padding: 1.5rem;
        text-align: center;
    }

    /* ── Feature Cards ── */
    .feature-card {
        background: rgba(255,255,255,0.04);
        border: 1px solid rgba(108,99,255,0.25);
        border-radius: 14px;
        padding: 1.2rem 1.5rem;
        margin: 0.5rem 0;
        transition: all 0.3s ease;
    }

    /* ── Info Box ── */
    .info-box {
        background: rgba(108,99,255,0.1);
        border-left: 4px solid #6C63FF;
        border-radius: 0 8px 8px 0;
        padding: 1rem 1.5rem;
        margin: 0.8rem 0;
        color: #E2E8F0;
    }

    /* ── Table Styles ── */
    .dataframe { color: #E2E8F0 !important; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #6C63FF, #FF6584);
        color: white;
        border: none;
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
        padding: 0.6rem 2rem;
        transition: all 0.3s ease;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(108,99,255,0.4);
    }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #1A1A2E; }
    ::-webkit-scrollbar-thumb { background: #6C63FF; border-radius: 3px; }

    /* ── Plotly ── */
    .js-plotly-plot .plotly { border-radius: 12px; }

    /* ── Risk Meter ── */
    .risk-label {
        font-size: 1.1rem;
        font-weight: 600;
        text-align: center;
        padding: 0.5rem;
        border-radius: 8px;
        margin-top: 0.5rem;
    }

    /* ── Badge ── */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-purple { background: rgba(108,99,255,0.2); color: #6C63FF; border: 1px solid #6C63FF; }
    .badge-green  { background: rgba(0,201,167,0.2);  color: #00C9A7; border: 1px solid #00C9A7; }
    .badge-red    { background: rgba(255,107,107,0.2); color: #FF6B6B; border: 1px solid #FF6B6B; }

    h1, h2, h3, h4 { color: #FFFFFF !important; }
    p, li { color: #CBD5E0; }
    .stMarkdown p { color: #CBD5E0; }
</style>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════════════
#  DATA LOADING & PREPROCESSING
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data
def load_data():
    """Load and return the raw dataset."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "dataset", "employee_threat_dataset_100_rows.csv")
    if not os.path.exists(path):
        path = os.path.join(base, "employee_threat_dataset_100_rows.csv")
    df = pd.read_csv(path)
    return df


@st.cache_data
def preprocess_data(df_raw):
    """
    Full preprocessing pipeline:
      1. Clean data
      2. Feature engineering
      3. Encoding & scaling
    Returns processed df and helper objects.
    """
    df = df_raw.copy()

    # ── 1. Drop duplicates & fix missing values for all columns ──
    df.drop_duplicates(inplace=True)
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            median_val = df[col].median()
            if pd.isna(median_val):
                median_val = 0
            df[col] = df[col].fillna(median_val)
        else:
            if not df[col].empty:
                mode_series = df[col].mode()
                mode_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                df[col] = df[col].fillna(mode_val)

    # ── 2. Remove outliers via IQR (numerical cols only, only from normal class) ──
    num_cols = ['Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
                'Sensitive_File_Access', 'Confidential_File_Downloads',
                'Email_Attachments_Sent', 'External_Website_Visits',
                'Behavior_Risk_Score']
    df_normal = df[df['Threat_Status'] == 0]
    df_threat = df[df['Threat_Status'] == 1]
    
    Q1_norm = df_normal[num_cols].quantile(0.25)
    Q3_norm = df_normal[num_cols].quantile(0.75)
    IQR_norm = Q3_norm - Q1_norm
    
    normal_mask = ~((df_normal[num_cols] < (Q1_norm - 1.5 * IQR_norm)) | (df_normal[num_cols] > (Q3_norm + 1.5 * IQR_norm))).any(axis=1)
    df_normal_cleaned = df_normal[normal_mask]
    
    df = pd.concat([df_normal_cleaned, df_threat], ignore_index=True)

    # ── 3. Feature Engineering ──
    df['Activity_Score'] = (df['Daily_Login_Count'] +
                            df['USB_Device_Usage'] +
                            df['Sensitive_File_Access'])
    df['Security_Risk_Index'] = (df['Behavior_Risk_Score'] +
                                  df['Failed_Login_Attempts'] +
                                  df['Previous_Warnings'])

    # ── 4. Label Encoding ──
    le_dept  = LabelEncoder()
    le_priv  = LabelEncoder()
    df['Department_enc']    = le_dept.fit_transform(df['Department'])
    df['Remote_Work_enc']   = (df['Remote_Work'] == 'Yes').astype(int)
    df['After_Hours_enc']   = (df['After_Hours_Login'] == 'Yes').astype(int)
    df['VPN_Usage_enc']     = (df['VPN_Usage'] == 'Yes').astype(int)
    df['Privilege_Level_enc'] = le_priv.fit_transform(df['Privilege_Level'])

    # ── 5. Feature matrix ──
    feature_cols = [
        'Department_enc', 'Years_of_Experience', 'Remote_Work_enc',
        'Daily_Login_Count', 'Failed_Login_Attempts', 'USB_Device_Usage',
        'Sensitive_File_Access', 'Confidential_File_Downloads',
        'After_Hours_enc', 'VPN_Usage_enc', 'Email_Attachments_Sent',
        'External_Website_Visits', 'Privilege_Level_enc',
        'Previous_Warnings', 'Behavior_Risk_Score',
        'Activity_Score', 'Security_Risk_Index'
    ]
    X = df[feature_cols]
    y = df['Threat_Status']

    # Safety net: fill any remaining NaNs in feature matrix with 0
    X = X.fillna(0)

    # ── 6. Scaling ──
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=feature_cols)

    return df, X_scaled, y, scaler, le_dept, le_priv, feature_cols


@st.cache_data
def train_models(X_scaled, y):
    """Train all 8 classifiers with SMOTE + GridSearchCV tuning."""
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

    # ── Base models ──
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree':       DecisionTreeClassifier(random_state=42),
        'Random Forest':       RandomForestClassifier(random_state=42),
        'KNN':                 KNeighborsClassifier(),
        'SVM':                 SVC(probability=True, random_state=42),
        'Naive Bayes':         GaussianNB(),
        'Gradient Boosting':   GradientBoostingClassifier(random_state=42),
        'Extra Trees':         ExtraTreesClassifier(random_state=42),
    }

    # ── GridSearch configs ──
    grid_params = {
        'Random Forest':     {'n_estimators': [50, 100], 'max_depth': [None, 5, 10]},
        'Decision Tree':     {'max_depth': [None, 3, 5, 10], 'min_samples_split': [2, 5]},
        'Gradient Boosting': {'n_estimators': [50, 100], 'learning_rate': [0.05, 0.1]},
    }

    results   = {}
    trained   = {}
    best_model_name = None
    best_f1 = -1

    for name, model in models.items():
        t0 = time.time()
        if name in grid_params:
            gs = GridSearchCV(model, grid_params[name], cv=3,
                              scoring='f1', n_jobs=-1)
            gs.fit(X_train_sm, y_train_sm)
            clf = gs.best_estimator_
        else:
            clf = model
            clf.fit(X_train_sm, y_train_sm)
        train_time = time.time() - t0

        t1 = time.time()
        y_pred  = clf.predict(X_test)
        pred_time = time.time() - t1
        y_prob  = clf.predict_proba(X_test)[:, 1]

        cv_scores = cross_val_score(clf, X_scaled, y, cv=5, scoring='accuracy')

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        auc  = roc_auc_score(y_test, y_prob)
        cm   = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec_c, rec_c, _ = precision_recall_curve(y_test, y_prob)

        results[name] = {
            'Accuracy': round(acc, 4),
            'Precision': round(prec, 4),
            'Recall': round(rec, 4),
            'F1 Score': round(f1, 4),
            'ROC-AUC': round(auc, 4),
            'CV Mean': round(cv_scores.mean(), 4),
            'CV Std': round(cv_scores.std(), 4),
            'Train Time': round(train_time, 4),
            'Predict Time': round(pred_time, 6),
            'Confusion Matrix': cm,
            'FPR': fpr, 'TPR': tpr,
            'Precision Curve': prec_c,
            'Recall Curve': rec_c,
        }
        trained[name] = clf

        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name

    return results, trained, best_model_name, X_test, y_test


def get_feature_importance(trained_models, feature_cols):
    """Extract feature importance from Random Forest."""
    rf = trained_models.get('Random Forest')
    if rf and hasattr(rf, 'feature_importances_'):
        imp = pd.Series(rf.feature_importances_, index=feature_cols)
        return imp.sort_values(ascending=False)
    return None


def save_best_model(trained_models, best_model_name, scaler, le_dept, le_priv, feature_cols):
    """Persist the best model + preprocessing objects."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "models", "best_model.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({
        'model': trained_models[best_model_name],
        'scaler': scaler,
        'le_dept': le_dept,
        'le_priv': le_priv,
        'feature_cols': feature_cols,
        'model_name': best_model_name,
    }, path)
    return path


def load_best_model():
    """Load persisted best model bundle."""
    base = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base, "models", "best_model.pkl")
    if os.path.exists(path):
        return joblib.load(path)
    return None


# ─── PLOT HELPERS ─────────────────────────────────────────────────────────────

DARK_BG    = "#0D0D1A"
CARD_BG    = "#1A1A2E"
GRID_COLOR = "rgba(255,255,255,0.07)"
TEXT_COLOR = "#E2E8F0"
PALETTE    = ['#6C63FF', '#FF6584', '#00C9A7', '#FFD93D', '#A855F7', '#3B82F6']

def plotly_layout(title="", xlab="", ylab=""):
    return dict(
        title=dict(text=title, font=dict(color=TEXT_COLOR, size=16, family="Outfit")),
        paper_bgcolor=CARD_BG,
        plot_bgcolor=CARD_BG,
        font=dict(color=TEXT_COLOR, family="Inter"),
        xaxis=dict(title=xlab, gridcolor=GRID_COLOR, color=TEXT_COLOR,
                   zerolinecolor=GRID_COLOR),
        yaxis=dict(title=ylab, gridcolor=GRID_COLOR, color=TEXT_COLOR,
                   zerolinecolor=GRID_COLOR),
        legend=dict(bgcolor="rgba(0,0,0,0.3)", bordercolor=GRID_COLOR),
        margin=dict(l=40, r=20, t=50, b=40),
    )


# ═════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════

page = "🏠 Home"


# ═════════════════════════════════════════════════════════════════════════════
#  LOAD & PROCESS DATA (shared across pages)
# ═════════════════════════════════════════════════════════════════════════════

df_raw = load_data()
df, X_scaled, y, scaler, le_dept, le_priv, feature_cols = preprocess_data(df_raw)


# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: HOME
# ═════════════════════════════════════════════════════════════════════════════

if page == "🏠 Home":

    st.markdown('<div class="section-header">📊 Dataset Overview</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["📋 Data Preview", "🔢 Statistics"])

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**First 10 Rows**")
            st.dataframe(df_raw.head(10), use_container_width=True)
        with col2:
            st.markdown("**Last 10 Rows**")
            st.dataframe(df_raw.tail(10), use_container_width=True)

        st.markdown(f"""
        <div class="info-box">
            📐 <b>Dataset Shape:</b> {df_raw.shape[0]} rows × {df_raw.shape[1]} columns
        </div>
        """, unsafe_allow_html=True)

    with tab2:
        st.markdown("**Statistical Summary**")
        st.dataframe(df_raw.describe().round(3), use_container_width=True)


    st.markdown('<div class="section-header">🔮 Real-Time Threat Prediction</div>',
                unsafe_allow_html=True)


    # ── Input Form ──
    with st.form("prediction_form", clear_on_submit=False):
        st.markdown("### 👤 Employee Profile")
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**🏢 Basic Information**")
            department = st.selectbox("Department",
                                       ["IT", "HR", "Finance", "Sales", "Operations"],
                                       key="dept")
            years_exp  = st.slider("Years of Experience", 0, 30, 5, key="yoe")
            remote_work = st.selectbox("Remote Work", ["No", "Yes"], key="rw")
            privilege_level = st.selectbox("Privilege Level",
                                            ["Low", "Medium", "High"], key="pl")

        with col2:
            st.markdown("**🔐 Login & Access Activity**")
            daily_login      = st.slider("Daily Login Count", 0, 30, 5, key="dlc")
            failed_login     = st.slider("Failed Login Attempts", 0, 15, 1, key="fla")
            after_hours      = st.selectbox("After Hours Login", ["No", "Yes"], key="ahl")
            vpn_usage        = st.selectbox("VPN Usage", ["Yes", "No"], key="vpn")

        with col3:
            st.markdown("**📁 File & Device Activity**")
            usb_usage        = st.slider("USB Device Usage", 0, 10, 1, key="usb")
            sensitive_access = st.slider("Sensitive File Access", 0, 120, 10, key="sfa")
            conf_downloads   = st.slider("Confidential Downloads", 0, 20, 2, key="cfd")
            prev_warnings    = st.slider("Previous Warnings", 0, 10, 0, key="pw")

        st.markdown("### 📡 Network & Communication Activity")
        col4, col5, col6 = st.columns(3)
        with col4:
            email_attachments = st.slider("Email Attachments Sent", 0, 70, 10, key="eas")
        with col5:
            ext_visits = st.slider("External Website Visits", 0, 100, 20, key="evv")
        with col6:
            behavior_risk = st.slider("Behavior Risk Score", 0, 100, 30, key="brs")

        submitted = st.form_submit_button("🔮 Predict Threat Status", use_container_width=True)

    if submitted:
        # ── Encode inputs ──
        dept_map  = {"IT": 1, "HR": 0, "Finance": 2, "Sales": 3, "Operations": 4}
        priv_map  = {"Low": 1, "Medium": 2, "High": 0}
        dept_enc  = dept_map.get(department, 0)
        priv_enc  = priv_map.get(privilege_level, 0)
        rw_enc    = 1 if remote_work == "Yes" else 0
        ahl_enc   = 1 if after_hours == "Yes" else 0
        vpn_enc   = 1 if vpn_usage == "Yes" else 0

        activity_score     = daily_login + usb_usage + sensitive_access
        security_risk_idx  = behavior_risk + failed_login + prev_warnings

        input_data = pd.DataFrame([[
            dept_enc, years_exp, rw_enc, daily_login, failed_login, usb_usage,
            sensitive_access, conf_downloads, ahl_enc, vpn_enc,
            email_attachments, ext_visits, priv_enc, prev_warnings,
            behavior_risk, activity_score, security_risk_idx
        ]], columns=feature_cols)

        # Scale
        input_scaled = pd.DataFrame(scaler.transform(input_data), columns=feature_cols)

        # Load or use best model
        bundle = load_best_model()
        if bundle:
            model = bundle['model']
            model_name = bundle['model_name']
        else:
            # Fallback: train inline
            with st.spinner("Training model..."):
                _, trained_models, best_model_name, _, _ = train_models(X_scaled, y)
            model = trained_models[best_model_name]
            model_name = best_model_name

        prediction = model.predict(input_scaled)[0]
        prob       = model.predict_proba(input_scaled)[0]
        threat_prob    = prob[1]
        normal_prob    = prob[0]
        confidence = max(prob)

        st.divider()
        st.markdown("## 📊 Prediction Results")

        # ── Status Cards ──
        col1, col2, col3 = st.columns(3)
        with col1:
            if prediction == 0:
                st.markdown(f"""
                <div class="status-normal">
                    <div style="font-size:3rem;">✅</div>
                    <div style="color:#00C9A7; font-size:1.4rem; font-weight:700; margin:0.5rem 0;">
                        NORMAL EMPLOYEE
                    </div>
                    <div style="color:#E2E8F0;">No Insider Threat Detected</div>
                </div>
                """, unsafe_allow_html=True)
            elif threat_prob < 0.65:
                st.markdown(f"""
                <div class="status-warning">
                    <div style="font-size:3rem;">⚠️</div>
                    <div style="color:#FFD93D; font-size:1.4rem; font-weight:700; margin:0.5rem 0;">
                        MODERATE RISK
                    </div>
                    <div style="color:#E2E8F0;">Monitor this Employee</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="status-threat">
                    <div style="font-size:3rem;">🚨</div>
                    <div style="color:#FF6B6B; font-size:1.4rem; font-weight:700; margin:0.5rem 0;">
                        INSIDER THREAT
                    </div>
                    <div style="color:#E2E8F0;">Immediate Action Required</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(108,99,255,0.3);
                        border-radius:16px; padding:1.5rem; text-align:center;">
                <div style="color:#A0AEC0; font-size:0.9rem; margin-bottom:0.5rem;">
                    Threat Probability
                </div>
                <div style="font-size:2.8rem; font-weight:700;
                            color:{'#FF6B6B' if threat_prob>0.5 else '#00C9A7'};">
                    {threat_prob:.1%}
                </div>
                <div style="color:#A0AEC0; font-size:0.85rem; margin-top:0.5rem;">
                    Normal: {normal_prob:.1%}
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col3:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.04); border:1px solid rgba(108,99,255,0.3);
                        border-radius:16px; padding:1.5rem; text-align:center;">
                <div style="color:#A0AEC0; font-size:0.9rem; margin-bottom:0.5rem;">
                    Model Confidence
                </div>
                <div style="font-size:2.8rem; font-weight:700; color:#6C63FF;">
                    {confidence:.1%}
                </div>
                <div style="color:#A0AEC0; font-size:0.85rem; margin-top:0.5rem;">
                    Using: {model_name}
                </div>
            </div>
            """, unsafe_allow_html=True)





# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: ABOUT
# ═════════════════════════════════════════════════════════════════════════════

# ═════════════════════════════════════════════════════════════════════════════
#  PAGE: DATASET OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════