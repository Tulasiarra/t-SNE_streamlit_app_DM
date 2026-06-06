import os
import sys
import warnings

# 1. SILENCE WINDOWS PARALLEL PROCESSING AND DEPRECATION WARNINGS
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

# Set page structure configurations
st.set_page_config(
    page_title="Advanced t-SNE Embedding Engine",
    page_icon="🍷",
    layout="wide"
)

# Soft Pink/Berry Corporate Aesthetics Styling
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background-color: #fdf2f8; }
[data-testid="stSidebar"] { background-color: #fce7f3; border-right: 1px solid #fbcfe8; }
h1, h2, h3, h4, h5, h6, .stMarkdown p, label, .stMetricValue, [data-testid="stHeader"] {
    color: #0f172a !important; font-family: 'Segoe UI', system-ui, sans-serif;
}
.hero-banner {
    background: linear-gradient(135deg, #ffffff 0%, #fdf2f8 100%);
    padding: 35px; border-radius: 16px; border: 1px solid #fbcfe8; border-bottom: 4px solid #db2777;
    box-shadow: 0px 10px 30px rgba(219, 39, 119, 0.05); margin-bottom: 30px; text-align: center;
}
.hero-banner h1 { color: #9d174d !important; font-size: 34px; font-weight: 700; margin: 0; }
.hero-banner p { color: #be185d !important; font-size: 14px; margin-top: 4px; }
div[data-testid="metric-container"] {
    background-color: #ffffff; border: 1px solid #fbcfe8; padding: 20px; border-radius: 12px;
}
.input-card { background-color: #ffffff; border: 1px solid #fbcfe8; border-radius: 12px; padding: 20px; margin-bottom: 16px; }
.stButton > button {
    background: linear-gradient(135deg, #db2777, #be185d); color: white !important; font-weight: 700;
    border-radius: 8px; padding: 12px 30px; border: none; width: 100%;
}
</style>
""", unsafe_allow_html=True)

# Main Banner Title
st.markdown("""
<div class="hero-banner">
    <h1>NON-LINEAR MANIFOLD REDUCTION WORKSPACE (t-SNE)</h1>
    <p>Stochastic Neighbor Embeddings • Local Probabilistic Proximity Cluster Maps</p>
</div>
""", unsafe_allow_html=True)

# Verify local binary model pipeline logs are complete
try:
    scaler = joblib.load("models/scaler.pkl")
    df = pd.read_csv("data/wine_clustering.csv")
    features = list(df.columns)
except FileNotFoundError:
    st.error("🚨 Missing System Pipelines! Please execute 'python src/model_training.py' first.")
    st.stop()

# ==============================================================================
# SIDEBAR CONTROL PANEL
# ==============================================================================
with st.sidebar:
    st.markdown("### 🎛️ Manifold Hyperparameters")
    st.write("Tune probability variance constraints to optimize neighborhood structures.")
    
    selected_perplexity = st.slider(
        label="Embedding Perplexity Balance",
        min_value=5, max_value=50, value=30, step=1,
        help="Controls the balance between local and global aspects of your data."
    )
    
    selected_iterations = st.slider(
        label="Maximum Learning Optimization Steps",
        min_value=250, max_value=1500, value=1000, step=250,
        help="The number of gradient descent iterations required for the spatial layout to stabilize."
    )
    
    st.markdown("---")
    st.markdown("### ⚙️ Boundary Grouping Settings")
    proxy_k = st.slider("Proxy K-Means Boundary Slices", min_value=2, max_value=5, value=3,
                        help="Partitions the map space into distinct visual boundaries.")

# Execute dynamic t-SNE space transformation matching modern max_iter criteria
X_scaled = scaler.transform(df)
tsne_engine = TSNE(
    n_components=2, 
    perplexity=selected_perplexity, 
    max_iter=selected_iterations, 
    random_state=42
)
X_tsne = tsne_engine.fit_transform(X_scaled)

# Partition map projections with a localized K-Means layout engine
clusterer_proxy = KMeans(n_clusters=proxy_k, init='k-means++', random_state=42, n_init=10)
cluster_labels = clusterer_proxy.fit_predict(X_tsne)

# Assemble results into a structured data coordinate matrix table
tsne_df = pd.DataFrame(X_tsne, columns=["t-SNE Dimension 1", "t-SNE Dimension 2"])
tsne_df['Assigned Cluster'] = cluster_labels

# Add labels back onto preview dataframe structure
df_display = df.copy()
df_display['Cluster Allocation'] = cluster_labels

# ==============================================================================
# MAIN PAGE USER INTERFACE NAVIGATION ARCHITECTURE
# ==============================================================================
tab_data, tab_projection, tab_calculator = st.tabs([
    "📋 Base Feature Registry Matrix", 
    "📊 Non-Linear Space Manifold Projections",
    "🔮 Real-Time Profiler Prediction"
])

# ---- TAB 1: BASE RAW REGISTRY DATA VIEW ----
with tab_data:
    st.subheader("High-Dimensional Chemical Profiles Summary")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Registered Rows Checked", f"{df.shape[0]} Lines")
    col_m2.metric("Input Variable Vector Features", f"{len(features)} Dimensions")
    col_m3.metric("Gradient Descent Divergence Fit", f"{tsne_engine.kl_divergence_:.4f}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.dataframe(df_display.head(10), use_container_width=True)

# ---- TAB 2: T-SNE GRAPH EMBEDDING COORDINATES MAP ----
with tab_projection:
    st.subheader("Stochastic Neighborhood Similarity Projections")
    
    col_select, col_plot = st.columns([1, 2])
    with col_select:
        st.markdown("**Current Mapping Configuration:**")
        st.write(f"• Target Perplexity Setting: **{selected_perplexity}**")
        st.write(f"• Maximum Steps Executed: **{selected_iterations}**")
        st.markdown("---")
        st.markdown("""
        **About Boundary Proxy Colors:**
        Because t-SNE does not generate fixed category vectors on its own, we overlay an active **K-Means model** on top of the transformed coordinates. 
        This establishes stable partitions across the stochastic visual workspace.
        """)
        
    with col_plot:
        fig_scatter, ax_scatter = plt.subplots(figsize=(8, 4.2), facecolor="#fdf2f8")
        ax_scatter.set_facecolor("#ffffff")
        
        sns.scatterplot(
            data=tsne_df, x="t-SNE Dimension 1", y="t-SNE Dimension 2",
            hue="Assigned Cluster", palette="Set1", s=60, edgecolor="k", alpha=0.8, ax=ax_scatter
        )
        
        ax_scatter.set_title(f"t-SNE Subspace Map (Perplexity={selected_perplexity} | KL Divergence={tsne_engine.kl_divergence_:.3f})", fontsize=11, weight='bold')
        ax_scatter.set_xlabel("Embedded Axis Spatial Coordinate Vector 1")
        ax_scatter.set_ylabel("Embedded Axis Spatial Coordinate Vector 2")
        ax_scatter.spines['top'].set_visible(False)
        ax_scatter.spines['right'].set_visible(False)
        ax_scatter.grid(True, linestyle=':', alpha=0.4)
        st.pyplot(fig_scatter)

# ---- TAB 3: REAL-TIME INFERENCE VIA MANIFOLD 1-NN PROXY PROFILER ----
with tab_calculator:
    st.subheader("Run Real-Time Boundary Map Classification")
    st.write("Input custom chemical configurations below. The pipeline will project your sample vector down to the neighborhood map space using a high-speed proximity calculation.")
    st.markdown("<br>", unsafe_allow_html=True)

    col_comp, col_phenols, col_color = st.columns(3)
    with col_comp:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("⚙️ **Basic Composition**")
        alcohol = st.slider("Alcohol (%)", float(df["alcohol"].min()), float(df["alcohol"].max()), float(df["alcohol"].mean()))
        malic_acid = st.slider("Malic Acid", float(df["malic_acid"].min()), float(df["malic_acid"].max()), float(df["malic_acid"].mean()))
        ash = st.slider("Ash", float(df["ash"].min()), float(df["ash"].max()), float(df["ash"].mean()))
        alcalinity_of_ash = st.slider("Alcalinity of Ash", float(df["alcalinity_of_ash"].min()), float(df["alcalinity_of_ash"].max()), float(df["alcalinity_of_ash"].mean()))
        st.markdown('</div>', unsafe_allow_html=True)

    with col_phenols:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("🧪 **Phenols & Minerals**")
        magnesium = st.slider("Magnesium", float(df["magnesium"].min()), float(df["magnesium"].max()), float(df["magnesium"].mean()))
        total_phenols = st.slider("Total Phenols", float(df["total_phenols"].min()), float(df["total_phenols"].max()), float(df["total_phenols"].mean()))
        flavanoids = st.slider("Flavanoids", float(df["flavanoids"].min()), float(df["flavanoids"].max()), float(df["flavanoids"].mean()))
        nonflavanoid_phenols = st.slider("Nonflavanoid Phenols", float(df["nonflavanoid_phenols"].min()), float(df["nonflavanoid_phenols"].max()), float(df["nonflavanoid_phenols"].mean()))
        proanthocyanins = st.slider("Proanthocyanins", float(df["proanthocyanins"].min()), float(df["proanthocyanins"].max()), float(df["proanthocyanins"].mean()))
        st.markdown('</div>', unsafe_allow_html=True)

    with col_color:
        st.markdown('<div class="input-card">', unsafe_allow_html=True)
        st.markdown("🎨 **Color & Intensity**")
        color_intensity = st.slider("Color Intensity", float(df["color_intensity"].min()), float(df["color_intensity"].max()), float(df["color_intensity"].mean()))
        hue = st.slider("Hue", float(df["hue"].min()), float(df["hue"].max()), float(df["hue"].mean()))
        od280 = st.slider("OD280/OD315", float(df["od280/od315_of_diluted_wines"].min()), float(df["od280/od315_of_diluted_wines"].max()), float(df["od280/od315_of_diluted_wines"].mean()))
        proline = st.slider("Proline", float(df["proline"].min()), float(df["proline"].max()), float(df["proline"].mean()))
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("RUN STOCHASTIC BOUNDARY CLASSIFICATION"):
        raw_row = np.array([[
            alcohol, malic_acid, ash, alcalinity_of_ash, magnesium,
            total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins,
            color_intensity, hue, od280, proline
        ]])
        
        # 1. Scale input vector to match baseline feature parameters
        scaled_row = scaler.transform(raw_row)
        
        # 2. Proxy Mapping: Locate the closest geometric profile sample row
        distances = np.linalg.norm(X_scaled - scaled_row, axis=1)
        closest_sample_index = np.argmin(distances)
        
        # 3. Pull matching coordinate anchors out of the current t-SNE layout state
        assigned_2d_coordinate = X_tsne[closest_sample_index]
        predicted_cluster_id = cluster_labels[closest_sample_index]

        st.markdown(f"""
        <div style="
            background: linear-gradient(90deg, #db2777, #be185d); padding: 25px; border-radius: 12px;
            text-align: center; box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); color: white;">
            <span style='font-size: 13px; text-transform: uppercase; letter-spacing: 1px; opacity: 0.85;'>Dynamic Manifold Proximity Match Complete</span>
            <h3 style='color: #ffffff !important; margin: 6px 0 0 0; font-size: 26px;'>Predicted Map Cohort: Boundary Group {predicted_cluster_id}</h3>
            <p style='color: #fce7f3 !important; font-size: 13px; margin: 4px 0 0 0;'>Mapped 2D Coordinates -> Dim 1: {assigned_2d_coordinate[0]:.3f} | Dim 2: {assigned_2d_coordinate[1]:.3f}</p>
        </div>
        """, unsafe_allow_html=True)