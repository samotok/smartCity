import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.clusteringModel import clusterCitizenLifestyles
from src.dataAnalysis import analyzeActivityPatterns

st.set_page_config(
    page_title="Smart City Lifestyle Dashboard",
    page_icon="🏙️",
    layout="wide"
)

@st.cache_data
def loadData():
    path = "data/cleaned/smart_city_citizen_activity_cleaned.csv"
    data = pd.read_csv(path)
    return data

# --- Load Data ---
data = loadData()

st.title("🏙️ Smart City Lifestyle Insights Dashboard")
st.markdown("""
This dashboard provides analytical insights into citizen activities, energy consumption, 
and environmental impact. It also identifies lifestyle clusters based on behavioral patterns.
""")

# --- Sidebar controls ---
st.sidebar.header("Dashboard Controls")
numClusters = st.sidebar.slider("Number of Clusters", 2, 8, 4)
showRawData = st.sidebar.checkbox("Show Raw Data")

if showRawData:
    st.subheader("Raw Data Preview")
    st.dataframe(data.head())

# --- Data Overview ---
st.subheader("📊 Dataset Overview")
st.write(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")

# --- Basic Analysis ---
st.subheader("🏃 Average Activity Duration")
activityDuration = analyzeActivityPatterns(data)
st.bar_chart(activityDuration)

# --- Clustering Section ---
st.subheader("🤖 Lifestyle Clustering")
st.markdown("The following analysis groups citizens based on their activity duration, energy use, and CO2 emissions.")

if st.button("Run Clustering Model"):
    clusteredData, clusterSummary = clusterCitizenLifestyles(data, numClusters=numClusters)
    
    st.success("✅ Clustering completed successfully!")
    st.subheader("📋 Cluster Summary")
    st.dataframe(clusterSummary)

    # Visualize clusters
    st.subheader("🌐 Cluster Visualization (PCA)")
    clusterPlot = plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=clusteredData,
        x='durationMinutes',
        y='energyConsumedKWh',
        hue='cluster',
        palette='viridis',
        alpha=0.6
    )
    plt.title("Clusters by Duration vs Energy Consumption")
    st.pyplot(clusterPlot)

    # Boxplot comparisons
    st.subheader("📦 Energy Consumption per Cluster")
    fig1, ax1 = plt.subplots()
    sns.boxplot(data=clusteredData, x='cluster', y='energyConsumedKWh', ax=ax1)
    st.pyplot(fig1)

    st.subheader("📦 Activity Duration per Cluster")
    fig2, ax2 = plt.subplots()
    sns.boxplot(data=clusteredData, x='cluster', y='durationMinutes', ax=ax2)
    st.pyplot(fig2)
else:
    st.info("👆 Click the button above to perform lifestyle clustering.")

st.markdown("---")
st.caption("Developed by Vadim Malshakov | Smart City Lifestyle Analytics Project")
