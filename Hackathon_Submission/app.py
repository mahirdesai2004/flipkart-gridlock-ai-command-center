import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from folium.plugins import HeatMap
import streamlit.components.v1 as components
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
import shap
import matplotlib.pyplot as plt
import os
from PIL import Image

# ----------------- PAGE CONFIG -----------------
st.set_page_config(page_title="ASTraM AI Command Center", layout="wide", initial_sidebar_state="expanded")

# ----------------- CLEAN NATIVE CSS -----------------
# We only style the metric cards and purpose box here. 
# We DO NOT touch the main backgrounds to let Streamlit's native Light/Dark theme work perfectly!
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    
    /* Purpose Box */
    .purpose-box {
        background-color: rgba(0, 191, 255, 0.1);
        color: inherit;
        border-left: 5px solid #00BFFF;
        padding: 15px; 
        border-radius: 5px; 
        margin-bottom: 20px;
        font-size: 16px;
    }
    
    /* Vibrant Metrics Styling */
    div[data-testid="metric-container"] {
        background-color: rgba(128, 128, 128, 0.05);
        border: 1px solid rgba(128, 128, 128, 0.2);
        border-left: 5px solid #00BFFF;
        border-radius: 8px;
        padding: 15px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        transition: transform 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: scale(1.02);
        border-left: 5px solid #FF9800;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- DATA LOADING -----------------
DATA_PATH = "Astram event data_anonymized - Astram event data_anonymizedb40ac87.csv"
CENTER_LAT = 12.9716
CENTER_LON = 77.5946

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    datetime_cols = ["start_datetime", "end_datetime", "closed_datetime", "resolved_datetime"]
    for col in datetime_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
            
    df["closure_minutes"] = (df["closed_datetime"] - df["start_datetime"]).dt.total_seconds() / 60
    df["hour"] = df["start_datetime"].dt.hour
    df["dayofweek"] = df["start_datetime"].dt.dayofweek
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    df["day_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7.0)
    df["day_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7.0)
    df["dist_from_center_km"] = np.sqrt((df["latitude"] - CENTER_LAT)**2 + (df["longitude"] - CENTER_LON)**2) * 111.0
    
    df['event_cause'] = df['event_cause'].fillna('unknown').astype(str)
    df['priority'] = df['priority'].fillna('Low').astype(str)
    
    df_clean = df.dropna(subset=['closure_minutes', 'latitude', 'longitude', 'hour']).copy()
    
    def rule_severity(minutes):
        if pd.isna(minutes): return "UNKNOWN"
        if minutes <= 30: return 0 
        elif minutes <= 120: return 1 
        elif minutes <= 360: return 2 
        else: return 3 
        
    df_clean["severity_level_encoded"] = df_clean["closure_minutes"].apply(rule_severity)
    return df, df_clean

@st.cache_resource
def train_models(df_clean):
    features = ['latitude', 'longitude', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_weekend', 'dist_from_center_km', 'event_cause', 'priority']
    X = df_clean[features].copy()
    
    le_cause = LabelEncoder()
    le_priority = LabelEncoder()
    X['event_cause_encoded'] = le_cause.fit_transform(X['event_cause'])
    X['priority_encoded'] = le_priority.fit_transform(X['priority'])
    
    train_cols = ['latitude', 'longitude', 'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'is_weekend', 'dist_from_center_km', 'event_cause_encoded', 'priority_encoded']
    X_train = X[train_cols]
    
    y_reg = df_clean['closure_minutes'].fillna(df_clean['closure_minutes'].median())
    reg_model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42)
    reg_model.fit(X_train, y_reg)
    
    y_clf = df_clean['severity_level_encoded']
    clf_model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6, random_state=42, objective='multi:softmax', num_class=4)
    clf_model.fit(X_train, y_clf)
    
    return reg_model, clf_model, {'cause': le_cause, 'priority': le_priority}, train_cols

df_raw, df = load_data()
reg_model, clf_model, encoders, train_cols = train_models(df)
sev_map_decode = {0: "LOW", 1: "MEDIUM", 2: "HIGH", 3: "CRITICAL"}

def get_resources(severity_str):
    return {"LOW": (2, 1), "MEDIUM": (4, 2), "HIGH": (8, 4), "CRITICAL": (15, 8)}.get(severity_str, (2, 1))

# ----------------- SIDEBAR SETTINGS -----------------
with st.sidebar:
    if os.path.exists("logo.png"):
        st.image("logo.png", width=150)
    st.markdown("### ⚙️ Platform Settings")
    
    st.info("💡 **Tip:** To switch between Light/Dark mode, click the three dots (⋮) in the top right corner of the page, select **Settings**, and change the **Theme**!")
    
    map_theme = st.radio("Map Style:", ["Dark Map", "Light Map"], horizontal=True)
    map_tiles = "CartoDB dark_matter" if map_theme == "Dark Map" else "CartoDB positron"

# ----------------- MAIN UI -----------------
st.title("Bengaluru Traffic Police (ASTraM) Command Center")

st.markdown("""
<div class="purpose-box">
    <strong>🎯 PLATFORM OBJECTIVE:</strong><br>
    During unplanned events (rallies, accidents, water-logging), Bengaluru Traffic Police currently deploy resources reactively based on experience. 
    This AI Command Center solves that by using historical data to <b>predict exactly how long gridlock will last</b> and automatically <b>recommends the precise number of Police Officers and Barricades</b> to dispatch before the city chokes.
</div>
""", unsafe_allow_html=True)

# ----------------- TABS -----------------
tab1, tab2, tab3 = st.tabs([
    "📍 Historical Hotspot Map", 
    "📈 Congestion Analytics", 
    "🔮 AI Dispatch Simulator"
])

# Tab 1: Map
with tab1:
    st.write("**Historical Incident Density** - This map plots congestion points across Bengaluru to identify structural choke points.")
    
    m = folium.Map(location=[CENTER_LAT, CENTER_LON], zoom_start=11, tiles=map_tiles)
    heat_data = [[row['latitude'], row['longitude']] for index, row in df.dropna(subset=['latitude', 'longitude']).head(5000).iterrows()]
    HeatMap(heat_data, radius=15, blur=20, max_zoom=1).add_to(m)
    
    components.html(m._repr_html_(), width=1000, height=550)

# Tab 2: Analytics
with tab2:
    st.write("**City Congestion Telemetry**")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Events Logged", f"{len(df):,}")
    c2.metric("Critical Threat Level", len(df[df['severity_level_encoded'] == 3]))
    c3.metric("Avg Clearance Time", f"{round(df['closure_minutes'].mean(), 1)} min")
    c4.metric("Active Regions", df['police_station'].nunique())
    
    st.markdown("<br>", unsafe_allow_html=True)
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        cause_counts = df['event_cause'].value_counts().head(7).reset_index()
        # Remove theme=None to let Streamlit's native theme engine style the Plotly chart beautifully in BOTH modes
        fig_cause = px.bar(cause_counts, x='event_cause', y='count', title="Primary Causes of Gridlock")
        st.plotly_chart(fig_cause, use_container_width=True)
        
    with c_chart2:
        df['sev_label'] = df['severity_level_encoded'].map(sev_map_decode)
        sev_counts = df['sev_label'].value_counts().reset_index()
        fig_sev = px.pie(sev_counts, names='sev_label', values='count', title="Severity Distribution", hole=0.4)
        st.plotly_chart(fig_sev, use_container_width=True)

# Tab 3: Simulator
with tab3:
    st.write("**Simulate a Future Incident** - Input the details of an event below to forecast its impact and generate a dispatch plan.")
    
    sim_c1, sim_c2, sim_c3, sim_c4 = st.columns(4)
    with sim_c1: sim_cause = st.selectbox("Trigger Event", df['event_cause'].unique())
    with sim_c2: sim_priority = st.selectbox("Priority Level", ["Low", "Medium", "High"])
    with sim_c3: sim_hour = st.slider("Time of Day (24hr)", 0, 23, 17)
    with sim_c4: sim_day = st.selectbox("Day of Week", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    
    if st.button("🚀 Run AI Dispatch Prediction", use_container_width=True):
        with st.spinner("AI Models Calculating Impact..."):
            day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2, "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
            d_val = day_map[sim_day]
            is_weekend = 1 if d_val >= 5 else 0
            
            input_dict = {
                'latitude': CENTER_LAT, 'longitude': CENTER_LON,
                'hour_sin': np.sin(2 * np.pi * sim_hour / 24.0), 'hour_cos': np.cos(2 * np.pi * sim_hour / 24.0),
                'day_sin': np.sin(2 * np.pi * d_val / 7.0), 'day_cos': np.cos(2 * np.pi * d_val / 7.0),
                'is_weekend': is_weekend, 'dist_from_center_km': 0.0,
                'event_cause_encoded': encoders['cause'].transform([sim_cause])[0] if sim_cause in encoders['cause'].classes_ else 0,
                'priority_encoded': encoders['priority'].transform([sim_priority])[0] if sim_priority in encoders['priority'].classes_ else 0
            }
            
            input_features = pd.DataFrame([input_dict])[train_cols]
            
            pred_time = max(0, reg_model.predict(input_features)[0])
            pred_sev_idx = clf_model.predict(input_features)[0]
            pred_sev = sev_map_decode.get(pred_sev_idx, "UNKNOWN")
            
            police, barricades = get_resources(pred_sev)
            radius_km = min(10.0, max(0.5, (pred_time / 60.0) * (pred_sev_idx + 1)))
            
            st.success("✅ **AI Prediction Complete. Dispatch Plan Generated:**")
            
            rc1, rc2, rc3, rc4 = st.columns(4)
            rc1.metric("Predicted Gridlock Duration", f"{int(pred_time)} mins")
            rc2.metric("Severity Classification", pred_sev)
            rc3.metric("Required Traffic Officers", f"{police} Units")
            rc4.metric("Barricades Required", f"{barricades} Units")
            
            st.markdown("---")
            c_map, c_shap = st.columns(2)
            
            with c_map:
                st.write("**Forecasted Ripple Radius (Blast Zone)**")
                sim_map = folium.Map(location=[CENTER_LAT, CENTER_LON], zoom_start=13, tiles=map_tiles)
                folium.Marker([CENTER_LAT, CENTER_LON], popup="Event Epicenter", icon=folium.Icon(color="red")).add_to(sim_map)
                folium.Circle(location=[CENTER_LAT, CENTER_LON], radius=radius_km * 1000, color="#FF4500", fill=True, fill_opacity=0.3).add_to(sim_map)
                components.html(sim_map._repr_html_(), width=500, height=400)
                
            with c_shap:
                st.write("**Explainable AI (Why did the model predict this?)**")
                explainer = shap.TreeExplainer(reg_model)
                shap_values = explainer(input_features)
                
                # Make figure transparent so it perfectly matches native Streamlit light/dark mode
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_alpha(0.0)
                ax.patch.set_alpha(0.0)
                
                # Use a neutral style that looks good anywhere
                plt.style.use('default')
                ax.tick_params(colors='gray')
                for spine in ax.spines.values(): spine.set_edgecolor('gray')
                    
                shap.plots.waterfall(shap_values[0], show=False)
                plt.tight_layout()
                st.pyplot(fig)
