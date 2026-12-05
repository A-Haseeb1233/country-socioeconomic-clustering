from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Country Grouping", layout="wide")
st.title("Country Grouping by Development Indicators")
st.caption("Unsupervised learning with Spectral Clustering")

FEATURES = ["child_mort", "exports", "health", "imports",
            "income", "inflation", "life_expec", "total_fer", "gdpp"]


@st.cache_data
def load_data():
    here = Path(__file__).parent
    for p in [here / "data" / "Country-data.csv", here / "Country-data.csv"]:
        if p.exists():
            return pd.read_csv(p)
    st.error("Country-data.csv nahi mili (data/ folder ya app.py ke saath rakho).")
    st.stop()


df = load_data()

# Sidebar controls
st.sidebar.header("Settings")
k = st.sidebar.slider("Number of clusters (k)", 2, 8, 3)
n_neighbors = st.sidebar.slider("n_neighbors", 5, 30, 10)
selected = st.sidebar.multiselect("Features", FEATURES, default=FEATURES)

if len(selected) < 2:
    st.warning("Kam az kam 2 features select karo.")
    st.stop()

# Scale + cluster
X = StandardScaler().fit_transform(df[selected])
model = SpectralClustering(
    n_clusters=k,
    affinity="nearest_neighbors",
    n_neighbors=n_neighbors,
    assign_labels="kmeans",
    random_state=42,
)
labels = model.fit_predict(X)
df["cluster"] = labels

# Rank clusters by mean gdpp so names make sense (0 = lowest)
order = df.groupby("cluster")["gdpp"].mean().sort_values().index.tolist()
rank = {c: i for i, c in enumerate(order)}
df["group"] = df["cluster"].map(rank)
if k == 3:
    names = {0: "Low development", 1: "Middle development", 2: "High development"}
    df["group_name"] = df["group"].map(names)
else:
    df["group_name"] = "Group " + (df["group"] + 1).astype(str)

# Metrics
c1, c2, c3 = st.columns(3)
c1.metric("Countries", len(df))
c2.metric("Davies-Bouldin (lower is better)", f"{davies_bouldin_score(X, labels):.3f}")
c3.metric("Silhouette (higher is better)", f"{silhouette_score(X, labels):.3f}")

tab1, tab2, tab3, tab4 = st.tabs(["PCA plot", "World map", "Cluster profile", "Countries"])

with tab1:
    pcs = PCA(n_components=2, random_state=42).fit_transform(X)
    plot_df = pd.DataFrame(pcs, columns=["PC1", "PC2"])
    plot_df["country"] = df["country"]
    plot_df["group"] = df["group_name"]
    fig = px.scatter(plot_df, x="PC1", y="PC2", color="group",
                     hover_name="country", height=550)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig = px.choropleth(df, locations="country", locationmode="country names",
                        color="group_name", hover_name="country", height=550)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    profile = df.groupby("group_name")[selected].mean().round(2)
    profile["count"] = df.groupby("group_name").size()
    st.dataframe(profile, use_container_width=True)

with tab4:
    choice = st.selectbox("Group", sorted(df["group_name"].unique()))
    st.dataframe(df.loc[df["group_name"] == choice, ["country"] + selected],
                 use_container_width=True)
    st.download_button("Download results (CSV)",
                       df.drop(columns=["cluster"]).to_csv(index=False),
                       "country_clusters.csv", "text/csv")
