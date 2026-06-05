import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Page config
st.set_page_config(
    page_title="Hierarchical Clustering App",
    page_icon="🌸",
    layout="wide"
)

# Soft Light Periwinkle Theme CSS (Dropdown safe)
st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background-color: #f5f3ff;
}
[data-testid="stSidebar"] {
    background-color: #ede9fe;
    border-right: 1px solid #ddd6fe;
}
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #0f172a !important;
    font-family: 'Segoe UI', system-ui, sans-serif;
}
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #f5f3ff 100%);
    padding: 35px;
    border-radius: 16px;
    border: 1px solid #ddd6fe;
    border-bottom: 4px solid #7c3aed;
    box-shadow: 0px 10px 30px rgba(124, 58, 237, 0.05);
    margin-bottom: 30px;
    text-align: center;
}
.hero-banner h1 {
    color: #5b21b6 !important;
    font-family: 'Playfair Display', Georgia, serif;
    font-size: 36px;
    font-weight: 700;
    margin-bottom: 5px;
}
.hero-banner p {
    color: #6d28d9 !important;
    font-size: 15px;
}
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 1px solid #ddd6fe;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
}
.input-card {
    background-color: #ffffff;
    border: 1px solid #ddd6fe;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 20px;
}
.stDataFrame {
    background-color: white !important;
    border-radius: 8px;
}
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #6d28d9);
    color: white !important;
    font-weight: 700;
    border-radius: 8px;
    padding: 12px 30px;
    border: none;
    cursor: pointer;
    box-shadow: 0px 4px 15px rgba(124, 58, 237, 0.2);
    transition: all 0.2s ease;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #6d28d9, #5b21b6);
    transform: translateY(-1px);
}
</style>
""", unsafe_allow_html=True)

# Hero Banner
st.markdown("""
<div class="hero-banner">
    <h1>AGGLOMERATIVE HIERARCHICAL CLUSTERING</h1>
    <p>Mall Customer Segmentation Suite • Optimal Dendrogram Partitioning</p>
</div>
""", unsafe_allow_html=True)

# Dynamic path resolution to prevent FileNotFoundError on Streamlit Cloud
DIR_PATH = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(DIR_PATH, "models", "hc_proxy_model.pkl")
scaler_path = os.path.join(DIR_PATH, "models", "scaler.pkl")

# Load Model & Scaler safely
try:
    proxy = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
except FileNotFoundError:
    st.error(f"Model artifacts not found. Expected paths:\n- {model_path}\n- {scaler_path}")
    st.stop()

# Dynamic file resolver for dataset path safety on the cloud
file_path = None
possible_names = [
    os.path.join(DIR_PATH, "data", "Mall_Customers .csv"),
    os.path.join(DIR_PATH, "data", "Mall_Customers.csv"),
    os.path.join(DIR_PATH, "data", "Mall_customers.csv")
]
for name in possible_names:
    if os.path.exists(name):
        file_path = name
        break

if file_path is None and os.path.exists(os.path.join(DIR_PATH, "data")):
    for f in os.listdir(os.path.join(DIR_PATH, "data")):
        if "Mall_Customers" in f or "Mall_customers" in f:
            file_path = os.path.join(DIR_PATH, "data", f)
            break

if file_path is None:
    st.error("Could not locate Mall Customers CSV file in the 'data/' folder.")
    st.stop()

df = pd.read_csv(file_path)

# Preprocess dataset to find true cluster mappings for visuals
df_processed = df.drop("CustomerID", axis=1)
df_processed["Gender"] = df_processed["Gender"].map({"Female": 0, "Male": 1})
X_scaled = scaler.transform(df_processed)
labels = proxy.predict(X_scaled)
num_clusters = len(np.unique(labels))

# Sidebar details
with st.sidebar:
    st.markdown("### Model Configuration")
    st.info(f"**Optimal Clusters (K):** {num_clusters}")
    st.info(f"**Linkage Method:** Ward")
    st.info(f"**Distance Metric:** Euclidean")

# Top horizontal navigation tabs
tab_dashboard, tab_analytics, tab_calculator = st.tabs([
    "📊 Dataset Overview", 
    "🔎 Dendrogram & Cluster Projections", 
    "🔮 Real-Time Profiler"
])

# ========================================
# TAB 1: DATASET OVERVIEW
# ========================================
with tab_dashboard:
    st.subheader("Structure Statistics")

    col1, col2, col3 = st.columns(3)
    col1.metric("Analyzed Customers", f"{df.shape[0]:,}")
    col2.metric("Continuous Dimensions", df.shape[1] - 2)
    col3.metric("Auto-Selected Clusters", num_clusters)

    st.markdown("---")
    
    st.subheader("Data Matrix Preview")
    st.dataframe(df.head(10), use_container_width=True)

    st.subheader("Statistical Variance Summary")
    st.dataframe(df.describe(), use_container_width=True)

# ========================================
# TAB 2: DENDROGRAM & CLUSTER PROJECTIONS
# ========================================
with tab_analytics:
    st.subheader("Cluster Projections")
    
    col_axis, col_plot = st.columns([1, 2])
    
    with col_axis:
        st.markdown("Customize your visual projection coordinates below.")
        x_axis = st.selectbox("X-Axis Feature", ["Age", "Annual Income (k$)", "Spending Score (1-100)"], index=1)
        y_axis = st.selectbox("Y-Axis Feature", ["Age", "Annual Income (k$)", "Spending Score (1-100)"], index=2)
        
        st.markdown("---")
        st.write("""
        **Unsupervised Segmentation Logic:**
        * **Dendrogram Tree:** Visualizes the progressive merger of individual elements as distance thresholds scale.
        * **Agglomerative Linking:** Individual data points are progressively paired based on ward linkage minimizations.
        """)
        
    with col_plot:
        X_scaled = scaler.transform(df_processed)
        labels = proxy.predict(X_scaled)
        
        fig, ax = plt.subplots(figsize=(8, 4.5), facecolor="#f5f3ff")
        ax.set_facecolor("#ffffff")
        
        scatter = ax.scatter(
            df[x_axis], df[y_axis], 
            c=labels, cmap="rainbow", 
            edgecolors='k', alpha=0.8, s=70
        )
        ax.set_xlabel(x_axis, color='#0f172a')
        ax.set_ylabel(y_axis, color='#0f172a')
        ax.tick_params(colors='#0f172a')
        ax.legend(*scatter.legend_elements(), title="Assigned Segment", facecolor="#ffffff", edgecolor="#ddd6fe")
        
        st.pyplot(fig)

# ========================================
# TAB 3: REAL-TIME PROFILER
# ========================================
with tab_calculator:
    st.subheader("Profile New Customer Profile")
    st.write("Provide client attributes below to determine their marketing segment placement.")
    st.markdown("<br>", unsafe_allow_html=True)

    col_dem, col_fin, col_beh = st.columns(3)

    with col_dem:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>👥 Demographics</h3>", unsafe_allow_html=True)
        age = st.slider("Age (Years)", 18, 70, 30)
        gender = st.selectbox("Gender", ["Female", "Male"])
        st.markdown('</div>', unsafe_allow_html=True)

    with col_fin:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>💵 Financial Profile</h3>", unsafe_allow_html=True)
        annual_income = st.slider("Annual Income (k$)", 15, 137, 60)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_beh:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("<h3 style='color: #0f172a !important;'>🛍️ Behavioral Profile</h3>", unsafe_allow_html=True)
        spending_score = st.slider("Spending Score (1-100)", 1, 100, 50)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    # Process inputs on click
    if st.button("RUN HIERARCHICAL SEGMENTATION", use_container_width=True):
        gender_encoded = 0 if gender == "Female" else 1
        raw_row = np.array([[gender_encoded, age, annual_income, spending_score]])
        
        scaled_row = scaler.transform(raw_row)
        cluster_assignment = proxy.predict(scaled_row)[0]

        # Use distinct styling based on predicted cluster
        if cluster_assignment == 0:
            color_theme = "linear-gradient(90deg, #7c3aed, #6d28d9)"
            status_tag = "CUSTOMER SEGMENT 0"
        elif cluster_assignment == 1:
            color_theme = "linear-gradient(90deg, #ec4899, #db2777)"
            status_tag = "CUSTOMER SEGMENT 1"
        elif cluster_assignment == 2:
            color_theme = "linear-gradient(90deg, #06b6d4, #0891b2)"
            status_tag = "CUSTOMER SEGMENT 2"
        else:
            color_theme = "linear-gradient(90deg, #10b981, #059669)"
            status_tag = f"CUSTOMER SEGMENT {cluster_assignment}"

        st.markdown(f"""
        <div style="
            background: {color_theme};
            padding: 30px;
            border-radius: 12px;
            text-align: center;
            font-size: 26px;
            font-weight: 700;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
            color: white;">
            Segmentation Result: {status_tag}<br>
            <span style='font-size: 16px; font-weight: 400;'>This customer profile has been programmatically routed to group {cluster_assignment}.</span>
        </div>
        """, unsafe_allow_html=True)
        
    