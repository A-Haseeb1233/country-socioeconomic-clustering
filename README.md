# Country Grouping by Development Indicators
 
An unsupervised learning project that groups countries by socio-economic and health indicators using **Spectral Clustering**, with an interactive **Streamlit** app.
 
**Live app:** <paste-your-streamlit-link-here>
 
## Problem
 
Given development indicators for 167 countries (child mortality, income, GDP per capita, life expectancy, etc.), group similar countries together without using any labels.
 
## Method
 
1. Load and inspect the dataset
2. Scale features with `StandardScaler`
3. Cluster with `SpectralClustering` (nearest-neighbors affinity)
4. Choose k = 3 using the eigengap and Davies-Bouldin score
5. Visualize with PCA, a world map and per-cluster profiles
 
## Dataset
 
Kaggle: *Unsupervised Learning on Country Data*
Files: `data/Country-data.csv`, `data/data-dictionary.csv`
 
## Project structure
 
```
country_project/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── Country-data.csv
│   └── data-dictionary.csv
└── notebooks/
    └── notebook.ipynb
```
 
## Run locally
 
```bash
pip install -r requirements.txt
streamlit run app.py
```
 
The app opens at `http://localhost:8501`.
 
## App features
 
- Choose the number of clusters (k) and `n_neighbors` from the sidebar
- Davies-Bouldin and Silhouette scores
- PCA scatter plot, world map, cluster profile table
- Download clustered results as CSV
 
## Tech stack
 
Python, pandas, scikit-learn, Plotly, Streamlit
 
## Author
 
Haseeb (FalconH)

**Live App:** [Launch Interactive Streamlit App](https://country-socioeconomic-clustering-fnkculhabourpdxwvpyym3.streamlit.app/) 