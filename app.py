import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import hashlib

import os, urllib.request

MODEL_URL = "https://github.com/Abeeradev/AgriYield/releases/download/v1.0/model.pkl"
if not os.path.exists("model.pkl"):
    urllib.request.urlretrieve(MODEL_URL, "model.pkl")
    
st.set_page_config(
    page_title="AgriYield",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ============================================
# AGRIYIELD — CLEAN PROFESSIONAL THEME
# Palette: #132A13 #31572C #4F772D #90A955 #ECF39E
# ============================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #132A13 !important;
    }

    .stApp {
        background-color: #F4F8F0 !important;
    }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {background: transparent !important;}

    /* Remove top padding so header sits right at top */
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 2rem !important;
    }

    /* ===== LABELS & INPUT TEXT ===== */
    label, label p, .stTextInput label, .stNumberInput label, .stSelectbox label,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
        color: #132A13 !important;
        font-weight: 600 !important;
        font-size: 0.94rem !important;
        opacity: 1 !important;
        margin-bottom: 6px !important;
    }

    .stTextInput input, .stNumberInput input {
        background-color: #FFFFFF !important;
        color: #132A13 !important;
        -webkit-text-fill-color: #132A13 !important;
        border: 1.5px solid #90A955 !important;
        border-radius: 9px !important;
        padding: 12px 16px !important;
        font-weight: 500 !important;
        font-size: 0.96rem !important;
        margin-bottom: 8px !important;
        transition: all 0.15s ease !important;
    }
    .stTextInput input::placeholder, .stNumberInput input::placeholder {
        color: #6b7f5e !important;
        -webkit-text-fill-color: #6b7f5e !important;
        opacity: 1 !important;
    }
    .stTextInput input:focus, .stNumberInput input:focus {
        border-color: #132A13 !important;
        box-shadow: 0 0 0 3px rgba(79,119,45,0.22) !important;
        outline: none !important;
    }

    .stSelectbox div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #132A13 !important;
        border: 1.5px solid #90A955 !important;
        border-radius: 9px !important;
        padding: 4px 8px !important;
        font-weight: 500 !important;
        min-height: 44px !important;
    }
    .stSelectbox div[data-baseweb="select"] span {
        color: #132A13 !important;
    }

    /* ===== TABS (NO BOXES, BOLD ACTIVE, COLOR CHANGE) ===== */
    .stTabs [data-baseweb="tab-list"] {
        gap: 28px;
        border-bottom: 2px solid #90A955;
        background: transparent !important;
        padding: 4px 0 0 0;
        margin-bottom: 22px;
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-radius: 0 !important;
        padding: 10px 4px 12px 4px !important;
        font-weight: 500 !important;
        font-size: 0.98rem !important;
        color: #31572C !important;
        transition: color 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: #132A13 !important;
    }
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        color: #132A13 !important;
        font-weight: 800 !important;
        border-bottom: 3px solid #132A13 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #132A13 !important;
        height: 3px !important;
    }

    /* ===== BUTTONS ===== */
    .stButton > button[kind="primary"] {
        background-color: #132A13 !important;
        color: #ECF39E !important;
        border: 2px solid #132A13 !important;
        border-radius: 10px !important;
        padding: 13px 26px !important;
        margin: 10px 0 !important;
        font-weight: 700 !important;
        font-size: 0.98rem !important;
        letter-spacing: 0.3px;
        box-shadow: 0 4px 14px rgba(19,42,19,0.18) !important;
        transition: all 0.2s ease !important;
        cursor: pointer !important;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #4F772D !important;
        border-color: #31572C !important;
        color: #ECF39E !important;
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(19,42,19,0.28) !important;
    }
    .stButton > button[kind="primary"]:active {
        transform: translateY(0);
    }

    .stButton > button:not([kind="primary"]) {
        background-color: #FFFFFF !important;
        color: #132A13 !important;
        border: 2px solid #4F772D !important;
        border-radius: 10px !important;
        padding: 11px 22px !important;
        margin: 8px 0 !important;
        font-weight: 600 !important;
        font-size: 0.94rem !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button:not([kind="primary"]):hover {
        background-color: #ECF39E !important;
        border-color: #132A13 !important;
        color: #132A13 !important;
        transform: translateY(-1px);
    }

    .stDownloadButton > button {
        background-color: #FFFFFF !important;
        color: #132A13 !important;
        border: 2px solid #4F772D !important;
        border-radius: 10px !important;
        padding: 12px 24px !important;
        margin: 10px 0 !important;
        font-weight: 600 !important;
        font-size: 0.94rem !important;
        transition: all 0.18s ease !important;
    }
    .stDownloadButton > button:hover {
        background-color: #ECF39E !important;
        border-color: #132A13 !important;
        color: #132A13 !important;
        transform: translateY(-1px);
    }

    /* ===== TOP HEADER ===== */
    .app-header {
        background: linear-gradient(135deg, #132A13 0%, #31572C 100%);
        border-radius: 12px;
        padding: 22px 32px;
        margin-bottom: 24px;
        border: 1.5px solid #4F772D;
        box-shadow: 0 6px 22px rgba(19, 42, 19, 0.18);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .app-title {
        font-family: 'DM Serif Display', serif;
        font-size: 1.9rem;
        color: #ECF39E;
        margin: 0;
    }
    .app-subtitle {
        color: #90A955;
        font-size: 0.94rem;
        margin-top: 5px;
        font-weight: 500;
    }

    /* ===== SECTION HEADINGS ===== */
    h3 {
        font-weight: 700;
        font-size: 1.16rem;
        color: #132A13 !important;
        padding-bottom: 8px;
        border-bottom: 2px solid #90A955;
        margin-bottom: 18px;
    }

    /* ===== CARDS ===== */
    .stat-card {
        background: #FFFFFF;
        border: 1.5px solid #90A955;
        border-radius: 12px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 3px 10px rgba(19, 42, 19, 0.05);
    }
    .stat-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.9px;
        color: #4F772D;
        font-weight: 700;
        margin-bottom: 8px;
    }
    .stat-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #132A13;
        line-height: 1.1;
    }
    .stat-unit {
        font-size: 0.9rem;
        color: #4F772D;
        font-weight: 600;
        margin-left: 6px;
    }
    .stat-meta {
        font-size: 0.9rem;
        color: #31572C;
        margin-top: 12px;
        padding-top: 12px;
        border-top: 1px dashed #90A955;
    }

    /* ===== PILLS ===== */
    .pill-good {
        display: inline-block;
        background: #ECF39E;
        color: #132A13;
        border: 1.5px solid #4F772D;
        padding: 6px 16px;
        border-radius: 8px;
        font-size: 0.86rem;
        font-weight: 700;
        margin: 6px 0 12px 0;
    }
    .pill-warn {
        display: inline-block;
        background: #E5EE9D;
        color: #132A13;
        border: 1.5px solid #31572C;
        padding: 6px 16px;
        border-radius: 8px;
        font-size: 0.86rem;
        font-weight: 700;
        margin: 6px 0 12px 0;
    }
    .pill-alert {
        display: inline-block;
        background: #31572C;
        color: #ECF39E;
        border: 1.5px solid #132A13;
        padding: 6px 16px;
        border-radius: 8px;
        font-size: 0.86rem;
        font-weight: 700;
        margin: 6px 0 12px 0;
    }

    /* ===== CONTAINERS (Login cards only, clean) ===== */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #90A955 !important;
        border-radius: 14px !important;
        padding: 22px !important;
        box-shadow: 0 4px 18px rgba(19,42,19,0.06) !important;
    }

    /* ===== EXPANDERS ===== */
    .streamlit-expanderHeader {
        background: #FFFFFF !important;
        border: 1.5px solid #90A955 !important;
        border-radius: 10px !important;
        padding: 10px 14px !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
        color: #132A13 !important;
    }
    .streamlit-expanderHeader p {
        color: #132A13 !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# AUTHENTICATION
# ============================================
USERS_FILE = "users.json"

def load_users():
    try:
        with open(USERS_FILE, "r") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f, indent=2)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(username, password, name, email):
    users = load_users()
    if username in users:
        return False, "Username already exists"
    if len(password) < 6:
        return False, "Password must be at least 6 characters"
    users[username] = {
        "password": hash_password(password),
        "name": name,
        "email": email
    }
    save_users(users)
    return True, "Account created successfully"

def login_user(username, password):
    users = load_users()
    if username not in users:
        return False, "Username not found"
    if users[username]["password"] != hash_password(password):
        return False, "Incorrect password"
    st.session_state["logged_in"] = True
    st.session_state["username"] = username
    st.session_state["name"] = users[username]["name"]
    return True, "Login successful"

def logout_user():
    for key in ["logged_in", "username", "name"]:
        if key in st.session_state:
            del st.session_state[key]

def is_logged_in():
    return st.session_state.get("logged_in", False)

# ============================================
# HISTORY
# ============================================
HISTORY_FILE = "history.json"

def load_all_history():
    try:
        with open(HISTORY_FILE, "r") as f:
            data = json.load(f)
            if isinstance(data, list):
                return {"legacy": data}
            return data
    except (FileNotFoundError, json.JSONDecodeError):
        return {}

def load_history(username):
    return load_all_history().get(username, [])

def save_history(username, history):
    all_history = load_all_history()
    all_history[username] = history[:20]
    with open(HISTORY_FILE, "w") as f:
        json.dump(all_history, f, indent=2)

def add_to_history(username, entry):
    history = load_history(username)
    history.insert(0, entry)
    save_history(username, history)

# ============================================
# PDF REPORT (Latin-1 safe, no em-dash)
# ============================================
def generate_pdf(entry):
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Times", "B", 18)
    pdf.set_text_color(19, 42, 19)
    pdf.cell(0, 12, "AgriYield - Crop Yield Prediction Report", ln=True, align="C")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(79, 119, 45)
    pdf.cell(0, 6, "Machine Learning Decision Support System", ln=True, align="C")
    pdf.ln(6)
    pdf.set_draw_color(144, 169, 85)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(49, 87, 44)
    pdf.cell(0, 6, f"Generated: {entry['timestamp']}    |    Account: {entry.get('user', 'N/A')}", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(19, 42, 19)
    pdf.cell(0, 8, "1. Input Parameters", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(49, 87, 44)
    pdf.cell(0, 6, f"Country / Region: {entry['area']}", ln=True)
    pdf.cell(0, 6, f"Crop Type: {entry['crop']}", ln=True)
    pdf.cell(0, 6, f"Year: {entry['year']}", ln=True)
    pdf.cell(0, 6, f"Average Rainfall: {entry['rainfall']} mm/year", ln=True)
    pdf.cell(0, 6, f"Pesticides Used: {entry['pesticides']} tonnes", ln=True)
    pdf.cell(0, 6, f"Average Temperature: {entry['temp']} C", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(19, 42, 19)
    pdf.cell(0, 8, "2. Prediction Output", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(49, 87, 44)
    pdf.cell(0, 6, f"Estimated Yield: {entry['prediction']:,.0f} hg/ha", ln=True)
    pdf.cell(0, 6, f"90% Confidence Interval: {entry['ci_lower']:,.0f} - {entry['ci_upper']:,.0f} hg/ha", ln=True)
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(19, 42, 19)
    pdf.cell(0, 8, "3. Model Information", ln=True)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(49, 87, 44)
    pdf.cell(0, 6, "Algorithm: Random Forest Regressor (100 trees)", ln=True)
    pdf.cell(0, 6, "Test R2: 0.9876 | Standard CV R2: 0.7017 | Group CV R2: 0.5157", ln=True)
    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(79, 119, 45)
    pdf.multi_cell(0, 5, "Note: This prediction is based on historical averages (1990-2016) and may not reflect current-year conditions. Always consult local agriculture extension officers for region-specific advice.")
    return bytes(pdf.output())

# ============================================
# LOAD ARTIFACTS
# ============================================
@st.cache_resource
def load_artifacts():
    model = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    with open("features.json") as f:
        feature_names = json.load(f)
    with open("categories.json") as f:
        categories = json.load(f)
    with open("season_lookup_year.json") as f:
        year_lookup = json.load(f)
    with open("season_lookup_avg.json") as f:
        avg_lookup = json.load(f)
    return model, preprocessor, feature_names, categories, year_lookup, avg_lookup

model, preprocessor, feature_names, categories, year_lookup, avg_lookup = load_artifacts()

# ============================================
# LOGIN / REGISTER VIEW
# ============================================
if not is_logged_in():
    st.markdown("""
    <div class="app-header">
        <div>
            <div class="app-title">AgriYield</div>
            <div class="app-subtitle">Intelligent Crop Yield Prediction & Farmer Decision Support</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    _, mid, _ = st.columns([1, 1.3, 1])
    with mid:
        tab_login, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            username = st.text_input("Username", key="login_username", placeholder="Enter username")
            password = st.text_input("Password", type="password", key="login_password", placeholder="Enter password")
            if st.button("Sign In", type="primary", use_container_width=True, key="btn_login"):
                success, msg = login_user(username, password)
                if success:
                    st.rerun()
                else:
                    st.error(msg)

        with tab_register:
            new_username = st.text_input("Username", key="reg_username", placeholder="Choose a username")
            new_name = st.text_input("Full Name", key="reg_name", placeholder="Enter your full name")
            new_email = st.text_input("Email", key="reg_email", placeholder="name@example.com")
            new_password = st.text_input("Password", type="password", key="reg_password", placeholder="Minimum 6 characters")
            confirm_password = st.text_input("Confirm Password", type="password", key="reg_confirm", placeholder="Re-enter password")
            if st.button("Create Account", type="primary", use_container_width=True, key="btn_register"):
                if new_password != confirm_password:
                    st.error("Passwords do not match")
                elif not new_username or not new_name:
                    st.error("Username and Full Name are required")
                else:
                    success, msg = register_user(new_username, new_password, new_name, new_email)
                    if success:
                        st.success(msg + ". Please sign in.")
                    else:
                        st.error(msg)
    st.stop()

# ============================================
# SIDEBAR
# ============================================
username = st.session_state["username"]
name = st.session_state.get("name", username)

with st.sidebar:
    st.markdown(f"### {name}")
    st.caption(f"@{username}")
    if st.button("Sign Out", use_container_width=True, key="btn_logout"):
        logout_user()
        st.rerun()

    st.markdown("---")
    st.markdown("#### Prediction History")
    history = load_history(username)

    if len(history) == 0:
        st.caption("No predictions recorded yet.")
    else:
        for entry in history[:5]:
            with st.expander(f"{entry['crop']} - {entry['area']} ({entry['year']})", expanded=False):
                st.markdown(f"""
                **Yield:** {entry['prediction']:,.0f} hg/ha  
                **90% CI:** {entry['ci_lower']:,.0f} - {entry['ci_upper']:,.0f}  
                **Rainfall:** {entry['rainfall']} mm  
                **Temp:** {entry['temp']} C  
                **Time:** {entry['timestamp']}
                """)
        if st.button("Clear History", use_container_width=True, key="clear_history"):
            save_history(username, [])
            st.rerun()

# ============================================
# TOP HEADER (Welcome + Username, No R2 badge)
# ============================================
st.markdown(f"""
<div class="app-header">
    <div>
        <div class="app-title">AgriYield</div>
        <div class="app-subtitle">Welcome, {name} — Intelligent Crop Yield Prediction System</div>
    </div>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Predict Yield", "Recommend Crop", "Explain Prediction"])

# ============================================
# TAB 1: PREDICT YIELD
# ============================================
with tab1:
    left, right = st.columns([1.1, 1], gap="large")

    with left:
        st.markdown("### Input Parameters")
        col1, col2 = st.columns(2)
        with col1:
            area = st.selectbox("Country / Region", sorted(categories["Area"]), key="t1_area")
            crop = st.selectbox("Crop Type", sorted(categories["Item"]), key="t1_crop")
            year = st.number_input("Year", min_value=1990, max_value=2030, value=2016, step=1, key="t1_year")
        with col2:
            year_key = f"{area}||{crop}||{int(year)}"
            avg_key = f"{area}||{crop}"
            if year_key in year_lookup:
                default_rain = year_lookup[year_key]["rainfall"]
                default_temp = year_lookup[year_key]["temp"]
                lookup_found = True
                lookup_type = "year-specific record"
            elif avg_key in avg_lookup:
                default_rain = avg_lookup[avg_key]["rainfall"]
                default_temp = avg_lookup[avg_key]["temp"]
                lookup_found = True
                lookup_type = "historical average"
            else:
                default_rain = 1000.0
                default_temp = 25.0
                lookup_found = False
                lookup_type = "default values"

            rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, max_value=5000.0, value=float(default_rain), step=10.0, key=f"t1_rain_{area}_{crop}_{year}")
            pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, max_value=1000000.0, value=50000.0, step=1000.0, key="t1_pesticides")
            temp = st.number_input("Average Temperature (C)", min_value=-10.0, max_value=50.0, value=float(default_temp), step=0.5, key=f"t1_temp_{area}_{crop}_{year}")

        if lookup_found:
            st.caption(f"Auto-filled from {lookup_type} for {crop} in {area} ({int(year)}). Values can be adjusted manually.")

        predict_clicked = st.button("Run Prediction", type="primary", use_container_width=True, key="t1_predict")

    with right:
        if predict_clicked:
            input_df = pd.DataFrame([{
                "Area": area,
                "Item": crop,
                "Year": year,
                "average_rain_fall_mm_per_year": rainfall,
                "pesticides_tonnes": pesticides,
                "avg_temp": temp
            }])
            input_encoded = preprocessor.transform(input_df)
            prediction = model.predict(input_encoded)[0]
            tree_preds = np.array([tree.predict(input_encoded)[0] for tree in model.estimators_])
            lower = np.percentile(tree_preds, 5)
            upper = np.percentile(tree_preds, 95)

            add_to_history(username, {
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "user": name,
                "area": area,
                "crop": crop,
                "year": int(year),
                "rainfall": round(rainfall, 1),
                "pesticides": round(pesticides, 1),
                "temp": round(temp, 1),
                "prediction": round(prediction, 0),
                "ci_lower": round(lower, 0),
                "ci_upper": round(upper, 0)
            })

            st.markdown("### Prediction Output")
            st.markdown(f"""
            <div class="stat-card">
                <div class="stat-label">Estimated Crop Yield</div>
                <div class="stat-value">{prediction:,.0f}<span class="stat-unit">hg/ha</span></div>
                <div class="stat-meta">
                    <b>90% Confidence Interval:</b> {lower:,.0f} - {upper:,.0f} hg/ha
                </div>
            </div>
            """, unsafe_allow_html=True)

            if prediction > 100000:
                st.markdown('<span class="pill-good">High yield - above average</span>', unsafe_allow_html=True)
            elif prediction > 50000:
                st.markdown('<span class="pill-warn">Moderate yield - around average</span>', unsafe_allow_html=True)
            else:
                st.markdown('<span class="pill-alert">Low yield - below average</span>', unsafe_allow_html=True)

            st.progress(min(int((prediction / 500000) * 100), 100))

            pdf_bytes = generate_pdf({
                "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                "user": name,
                "area": area,
                "crop": crop,
                "year": int(year),
                "rainfall": round(rainfall, 1),
                "pesticides": round(pesticides, 1),
                "temp": round(temp, 1),
                "prediction": round(prediction, 0),
                "ci_lower": round(lower, 0),
                "ci_upper": round(upper, 0)
            })
            st.download_button(
                label="Download PDF Report",
                data=pdf_bytes,
                file_name=f"AgriYield_Report_{area}_{crop}_{year}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="pdf_download"
            )

            st.markdown("### Analysis & Recommendations")
            hist_rain = default_rain
            hist_temp = default_temp
            rain_diff_pct = ((rainfall - hist_rain) / hist_rain) * 100 if hist_rain > 0 else 0
            temp_diff = temp - hist_temp

            if rain_diff_pct < -20:
                st.warning(f"Low rainfall: {abs(rain_diff_pct):.0f}% below historical average ({hist_rain:.0f} mm). Supplemental irrigation or drought-resistant varieties recommended.")
            elif rain_diff_pct > 30:
                st.warning(f"High rainfall: {rain_diff_pct:.0f}% above historical average ({hist_rain:.0f} mm). Ensure proper drainage to prevent waterlogging.")
            else:
                st.success(f"Rainfall is near historical average ({hist_rain:.0f} mm). Favorable conditions.")

            if temp_diff > 3:
                st.warning(f"High temperature: {temp_diff:.1f} C above average ({hist_temp:.1f} C). Heat-tolerant varieties or adjusted planting dates advised.")
            elif temp_diff < -3:
                st.warning(f"Low temperature: {abs(temp_diff):.1f} C below average ({hist_temp:.1f} C). Delayed planting may be beneficial.")
            else:
                st.success(f"Temperature is near historical average ({hist_temp:.1f} C). Favorable conditions.")

            if prediction > 100000:
                st.info("High yield potential. Maintain current agricultural practices and consider periodic soil testing for optimization.")
            elif prediction > 50000:
                st.info("Moderate yield potential. Certified seeds, balanced NPK fertilizer, timely pest control, and proper irrigation scheduling are recommended.")
            else:
                st.info("Low yield potential. Soil testing, improved varieties, adequate irrigation, and consultation with local agriculture extension officers are advised.")
        else:
            st.markdown("### Prediction Output")
            st.markdown("""
            <div class="stat-card" style="text-align:center; padding: 52px 26px;">
                <div class="stat-label">Awaiting Input</div>
                <div style="color:#31572C; font-size:0.96rem; margin-top:10px; font-weight:500;">
                    Configure the parameters on the left and click <b>Run Prediction</b>.
                </div>
            </div>
            """, unsafe_allow_html=True)

# ============================================
# TAB 2: RECOMMEND CROP
# ============================================
with tab2:
    st.markdown("### Crop Recommendation")
    st.markdown("Compare predicted yield across all supported crops for your region and climate conditions.")

    col1, col2, col3 = st.columns(3)
    with col1:
        rec_area = st.selectbox("Country / Region", sorted(categories["Area"]), key="t2_area")
        rec_year = st.number_input("Year", min_value=1990, max_value=2030, value=2016, step=1, key="t2_year")
    with col2:
        rec_rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, max_value=5000.0, value=1000.0, step=10.0, key="t2_rain")
        rec_temp = st.number_input("Average Temperature (C)", min_value=-10.0, max_value=50.0, value=25.0, step=0.5, key="t2_temp")
    with col3:
        rec_pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, max_value=1000000.0, value=50000.0, step=1000.0, key="t2_pesticides")

    if st.button("Generate Recommendation", type="primary", use_container_width=True, key="t2_recommend"):
        crops = sorted(categories["Item"])
        crop_results = []
        for c in crops:
            input_df = pd.DataFrame([{
                "Area": rec_area,
                "Item": c,
                "Year": rec_year,
                "average_rain_fall_mm_per_year": rec_rainfall,
                "pesticides_tonnes": rec_pesticides,
                "avg_temp": rec_temp
            }])
            input_encoded = preprocessor.transform(input_df)
            pred = model.predict(input_encoded)[0]
            tree_preds = np.array([tree.predict(input_encoded)[0] for tree in model.estimators_])
            crop_results.append({
                "Rank": 0,
                "Crop": c,
                "Predicted Yield (hg/ha)": round(pred, 0),
                "90% CI Lower": round(np.percentile(tree_preds, 5), 0),
                "90% CI Upper": round(np.percentile(tree_preds, 95), 0)
            })
        result_df = pd.DataFrame(crop_results).sort_values("Predicted Yield (hg/ha)", ascending=False).reset_index(drop=True)
        result_df["Rank"] = result_df.index + 1

        st.markdown("### Top Recommended Crops")
        c1, c2, c3 = st.columns(3)
        cols = [c1, c2, c3]
        for i in range(min(3, len(result_df))):
            row = result_df.iloc[i]
            with cols[i]:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-label">Rank {int(row['Rank'])}</div>
                    <div style="font-size:1.15rem; font-weight:700; color:#132A13; margin-bottom:6px;">{row['Crop']}</div>
                    <div class="stat-value" style="font-size:1.55rem;">{row['Predicted Yield (hg/ha)']:,.0f}<span class="stat-unit">hg/ha</span></div>
                    <div class="stat-meta">90% CI: {row['90% CI Lower']:,.0f} - {row['90% CI Upper']:,.0f}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("### Full Comparison")
        st.dataframe(result_df, use_container_width=True, hide_index=True)

# ============================================
# TAB 3: EXPLAIN PREDICTION
# ============================================
with tab3:
    st.markdown("### Explainable Prediction")
    st.markdown("Inspect which input features contributed positively or negatively to the prediction.")

    col1, col2, col3 = st.columns(3)
    with col1:
        exp_area = st.selectbox("Country / Region", sorted(categories["Area"]), key="t3_area")
        exp_year = st.number_input("Year", min_value=1990, max_value=2030, value=2016, step=1, key="t3_year")
    with col2:
        exp_crop = st.selectbox("Crop Type", sorted(categories["Item"]), key="t3_crop")
        exp_rainfall = st.number_input("Average Rainfall (mm/year)", min_value=0.0, max_value=5000.0, value=1000.0, step=10.0, key="t3_rain")
    with col3:
        exp_pesticides = st.number_input("Pesticides Used (tonnes)", min_value=0.0, max_value=1000000.0, value=50000.0, step=1000.0, key="t3_pesticides")
        exp_temp = st.number_input("Average Temperature (C)", min_value=-10.0, max_value=50.0, value=25.0, step=0.5, key="t3_temp")

    if st.button("Generate Explanation", type="primary", use_container_width=True, key="t3_explain"):
        input_df = pd.DataFrame([{
            "Area": exp_area,
            "Item": exp_crop,
            "Year": exp_year,
            "average_rain_fall_mm_per_year": exp_rainfall,
            "pesticides_tonnes": exp_pesticides,
            "avg_temp": exp_temp
        }])
        input_encoded = preprocessor.transform(input_df)
        prediction = model.predict(input_encoded)[0]

        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-label">Predicted Yield - {exp_crop}, {exp_area} ({int(exp_year)})</div>
            <div class="stat-value">{prediction:,.0f}<span class="stat-unit">hg/ha</span></div>
        </div>
        """, unsafe_allow_html=True)

        try:
            import shap
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(input_encoded)
            shap_df = pd.DataFrame({"Feature": feature_names, "SHAP Value": shap_values[0]})
            shap_df["Abs"] = shap_df["SHAP Value"].abs()
            top_features = shap_df.sort_values("Abs", ascending=False).head(10)

            chart_df = top_features.copy()
            chart_df["Feature_Label"] = chart_df["Feature"].apply(
                lambda f: f.replace("cat__", "").replace("num__", "").replace("_", " ")
            )
            chart_df = chart_df.sort_values("SHAP Value", ascending=True)

            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(9, 4.5))
            fig.patch.set_facecolor("#FFFFFF")
            ax.set_facecolor("#FFFFFF")
            colors = ["#4F772D" if v > 0 else "#90A955" for v in chart_df["SHAP Value"]]
            ax.barh(chart_df["Feature_Label"], chart_df["SHAP Value"], color=colors, height=0.62)
            ax.axvline(0, color="#132A13", linewidth=0.9)
            ax.set_xlabel("Impact on predicted yield (hg/ha)", color="#31572C", fontsize=10, fontweight=600)
            ax.set_title("Feature Contributions (SHAP)", color="#132A13", fontweight="bold", fontsize=12, pad=12)
            ax.tick_params(colors="#31572C", labelsize=9)
            for spine in ["top", "right"]:
                ax.spines[spine].set_visible(False)
            for spine in ["left", "bottom"]:
                ax.spines[spine].set_color("#90A955")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            st.caption("Dark green bars indicate positive impact on yield. Light green bars indicate negative impact.")
        except ImportError:
            st.warning("SHAP library not installed. Run: pip install shap")
        except Exception as e:
            st.warning(f"SHAP explanation unavailable: {e}")