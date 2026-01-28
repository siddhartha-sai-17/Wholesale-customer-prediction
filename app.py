import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. CACHED DATA LOADING
@st.cache_data
def load_data():
    try:
        data = pd.read_csv("Wholesale customers data.csv")
        return data
    except FileNotFoundError:
        st.error("Error: 'Wholesale customers data.csv' not found. Please ensure the file is in the same directory.")
        return None

# 3. MAIN APP LOGIC
def main():
    # --- HEADER SECTION ---
    st.title("Customer Segmentation Dashboard")
    st.markdown("""
    This system uses **K-Means Clustering** to group customers based on their purchasing behavior and similarities.
    
    *Discover hidden customer groups without predefined labels.*
    """)
    st.markdown("---")

    # --- DATA MODEL ---
    df = load_data()
    if df is None:
        return

    # Relevant features for clustering as per requirements
    feature_cols = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

    # --- SIDEBAR CONTROLS ---
    st.sidebar.title("Clustering Controls")
    
    selected_features = st.sidebar.multiselect(
        "Select Features for Clustering (min 2)",
        options=feature_cols,
        default=feature_cols[:3] # Default selection
    )

    k_clusters = st.sidebar.slider( 
        "Select Number of Clusters (K)",
        min_value=2,
        max_value=10,
        value=3
    )

    random_state = st.sidebar.number_input(
        "Random State (Optional)",
        min_value=0,
        value=42,
        step=1
    )

    run_clustering = st.sidebar.button("Run Clustering")

    # --- MAIN EXECUTION ---
    if run_clustering:
        if len(selected_features) < 2:
            st.warning("⚠️ Please select at least two features to run clustering.")
        else:
            with st.spinner("Running Clustering Algorithm..."):
                # Data Preparation
                X = df[selected_features]
                
                # Scaling
                scaler = StandardScaler()
                X_scaled = scaler.fit_transform(X)

                # KMeans Clustering
                kmeans = KMeans(n_clusters=k_clusters, init='k-means++', n_init=10, random_state=random_state)
                cluster_labels = kmeans.fit_predict(X_scaled)
                
                # Add labels to original data for analysis
                results_df = X.copy()
                results_df['Cluster'] = cluster_labels

                # --- VISUALIZATION SECTION ---
                st.subheader("Cluster Visualization")
                
                # Dimensionality Reduction for Visualization (if needed)
                plot_data = X_scaled
                x_label = selected_features[0]
                y_label = selected_features[1]
                
                is_pca = False
                if len(selected_features) > 2:
                    pca = PCA(n_components=2)
                    plot_data = pca.fit_transform(X_scaled)
                    x_label = "Principal Component 1"
                    y_label = "Principal Component 2"
                    is_pca = True

                # Plotting
                fig, ax = plt.subplots(figsize=(10, 6))
                
                # Scatter plot
                scatter = ax.scatter(
                    plot_data[:, 0], 
                    plot_data[:, 1], 
                    c=cluster_labels, 
                    cmap='viridis', 
                    alpha=0.6,
                    edgecolors='w',
                    s=80
                )
                
                # Plot Centers
                centers = kmeans.cluster_centers_
                if is_pca:
                    # If PCA was used, transform centers too
                    centers = pca.transform(centers)
                else:
                    # If 2D, centers are already in correct space (but unscaled? No, kmeans trained on scalad)
                    # Kmeans centers are in scaled space, plot_data is in scaled space. Matches.
                    pass

                ax.scatter(
                    centers[:, 0], 
                    centers[:, 1], 
                    c='red', 
                    marker='X', 
                    s=200, 
                    label='Cluster Centers'
                )

                ax.set_title(f"Customer Clusters (K={k_clusters})", fontsize=15)
                ax.set_xlabel(x_label, fontsize=12)
                ax.set_ylabel(y_label, fontsize=12)
                ax.legend(*scatter.legend_elements(), title="Clusters")
                ax.grid(True, linestyle='--', alpha=0.5)
                
                st.pyplot(fig)

                # --- CLUSTER SUMMARY SECTION ---
                st.subheader("Cluster Summary")
                
                # Calculate mean values
                cluster_summary = results_df.groupby('Cluster').mean().reset_index()
                
                # Add count of customers
                cluster_counts = results_df['Cluster'].value_counts().sort_index()
                cluster_summary['Customer Count'] = cluster_counts.values

                # Reorder columns to put Count next to Cluster ID
                cols = ['Cluster', 'Customer Count'] + [c for c in cluster_summary.columns if c not in ['Cluster', 'Customer Count']]
                cluster_summary = cluster_summary[cols]

                st.dataframe(cluster_summary.style.background_gradient(cmap='Blues', subset=selected_features), use_container_width=True)

                # --- BUSINESS INTERPRETATION SECTION ---
                st.subheader("Business Interpretation")
                
                for idx, row in cluster_summary.iterrows():
                    cluster_id = int(row['Cluster'])
                    # Find top spending categories (highest mean values relative to others in this specific analysis)
                    # A simple heuristic: check which features are above the overall mean for that feature
                    
                    desc_parts = []
                    for feature in selected_features:
                        overall_mean = df[feature].mean()
                        feat_mean = row[feature]
                        
                        if feat_mean > overall_mean * 1.2: # Significantly higher
                            desc_parts.append(f"High {feature}")
                        elif feat_mean < overall_mean * 0.8: # Significantly lower
                            desc_parts.append(f"Low {feature}")
                    
                    if desc_parts:
                        behavior = ", ".join(desc_parts)
                        interp = f"Cluster {cluster_id} represents customers with **{behavior}**."
                    else:
                        interp = f"Cluster {cluster_id} represents customers with **average purchasing behavior** across selected categories."
                        
                    st.write(f"- {interp}")

                # --- INSIGHT / INFO BOX ---
                st.info("💡 Customers in the same cluster exhibit similar purchasing behaviour and can be targeted with similar business strategies.")

if __name__ == "__main__":
    main()
