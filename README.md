# Real Estate Buyer Segmentation & Investment Profiling

A reproducible machine-learning prototype that groups real-estate buyers using demographic, geographic, acquisition, financing, satisfaction, and property-transaction features.

## Public demo data and privacy
The `data/` folder contains **synthetic demonstration records generated for this public repository**. They do not represent real clients or transactions. Do not replace them with personal or confidential client records in a public repository.

## Run locally (Windows PowerShell)
```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe src_pipeline.py
.venv\Scripts\python.exe -m streamlit run dashboard.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to GitHub.
2. Create an app at https://share.streamlit.io/ .
3. Select this repository, branch `main`, and file `dashboard.py`.
4. Deploy. The app trains from the included synthetic data when it starts.

## Method
1. Clean and deduplicate buyer records; derive age from date of birth.
2. Aggregate sold property records by buyer reference.
3. Exclude identifiers and names from model features.
4. Impute missing values, one-hot encode categorical variables, and scale numeric features.
5. Evaluate K-Means candidates with silhouette score and select the best-scoring k.
6. Compare with an agglomerative clustering sample and inspect cluster profiles.

## Outputs
Running `src_pipeline.py` creates `outputs/` containing segmented buyers, cluster profiles, model evaluation, PCA coordinates, model artifact, and metrics.

## Limitations
Clustering is exploratory and does not predict investment returns or buyer wealth. Silhouette scores and segment profiles should be interpreted cautiously. Synthetic demo results are illustrative only.
