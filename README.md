# Real Estate Buyer Segmentation & Investment Profiling

A reproducible machine-learning project using buyer records and property transactions.

## Included data
- `data/clients.csv`: the supplied 2,000-row client dataset.
- `data/properties_sample.csv`: the 11 property rows pasted in chat. Transaction dates were masked as `########`, so they are intentionally blank.
- If you have the complete property dataset, save it as `data/properties.csv`. The pipeline automatically prefers this file over the sample.

## Run on Windows
1. Install Python 3.10 or newer.
2. Open Command Prompt in this project folder.
3. Create an environment: `python -m venv .venv`
4. Activate it: `.venv\\Scripts\\activate`
5. Install packages: `pip install -r requirements.txt`
6. Train the model: `python src_pipeline.py`
7. Launch dashboard: `streamlit run dashboard.py`

## Method
- Clean client identifiers and categorical text; deduplicate by client_id.
- Parse date of birth and derive age.
- Aggregate sold property records by client_ref and merge to client_id.
- One-hot encode categorical variables; median-impute and standard-scale numeric variables.
- Evaluate K-Means for k=2..6 with silhouette score; select the highest-scoring k.
- Fit Agglomerative clustering on a sample as a comparison.
- Export segmented data, cluster profiles, model metrics and PCA projection to `outputs/`.

## Important analytical safeguards
- IDs and names are excluded from model features.
- Clusters are not automatically named "global", "luxury", or "first-time" buyers. These labels require evidence in cluster profiles.
- The supplied client data does not contain income, nationality/citizenship, first-time-buyer status, or number of units purchased as an explicit attribute.
- Property features are only as complete as the properties file. The included 11-row sample is not a substitute for the complete property dataset.
- Transaction dates in the pasted sample were masked; no date-based conclusions should be drawn.
- The PRD asks for four segments, but the pipeline selects k using the silhouette score rather than forcing four. If a four-cluster deliverable is mandatory, compare k=4 as a business-specified alternative and document the trade-off.

## Outputs
Generated after training in `outputs/`:
- `segmented_clients.csv`
- `cluster_profiles.csv`
- `cluster_evaluation.csv`
- `cluster_projection.csv`
- `buyer_segmentation_model.joblib`
- `model_metrics.txt`
