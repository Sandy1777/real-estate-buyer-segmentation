from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def load_data():
    clients_path = DATA / "clients.csv"
    if not clients_path.exists():
        raise FileNotFoundError("Place clients.csv inside the data folder.")
    clients = pd.read_csv(clients_path)
    prop_path = DATA / "properties.csv"
    if not prop_path.exists():
        prop_path = DATA / "properties_sample.csv"
    properties = pd.read_csv(prop_path) if prop_path.exists() else pd.DataFrame()
    return clients, properties

def prepare_clients(clients, properties):
    df = clients.copy()
    df.columns = df.columns.str.strip().str.lower()
    df = df.drop_duplicates(subset=["client_id"]).copy()
    for c in df.select_dtypes(include="object"):
        df[c] = df[c].astype("string").str.strip()
        df[c] = df[c].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    dob = pd.to_datetime(df.get("date_of_birth"), errors="coerce", dayfirst=True)
    # Mixed formats: retry unresolved values using pandas' mixed parser where supported.
    try:
        mixed = pd.to_datetime(df["date_of_birth"], errors="coerce", format="mixed")
        dob = dob.fillna(mixed)
    except (TypeError, ValueError):
        pass
    today = pd.Timestamp.today().normalize()
    df["age"] = ((today - dob).dt.days / 365.25).round(1)
    df.loc[~df["age"].between(18, 100), "age"] = np.nan
    df["satisfaction_score"] = pd.to_numeric(df["satisfaction_score"], errors="coerce")
    df["loan_applied"] = df["loan_applied"].str.lower().map({"yes": "Yes", "no": "No"}).fillna(df["loan_applied"])
    if not properties.empty and {"client_ref","sale_price","floor_area_sqft"}.issubset(properties.columns):
        p = properties.copy()
        p.columns = p.columns.str.strip().str.lower()
        p["sale_price_num"] = pd.to_numeric(p["sale_price"].astype(str).str.replace(r"[$,]", "", regex=True), errors="coerce")
        p["floor_area_sqft"] = pd.to_numeric(p["floor_area_sqft"], errors="coerce")
        if "listing_status" in p:
            p = p[p["listing_status"].astype(str).str.lower().eq("sold")]
        agg = p.groupby("client_ref").agg(
            property_count=("listing_id","nunique") if "listing_id" in p else ("client_ref","size"),
            total_property_value=("sale_price_num","sum"),
            average_sale_price=("sale_price_num","mean"),
            average_floor_area=("floor_area_sqft","mean")
        ).reset_index().rename(columns={"client_ref":"client_id"})
        df = df.merge(agg, on="client_id", how="left")
    else:
        for c in ["property_count","total_property_value","average_sale_price","average_floor_area"]:
            df[c] = np.nan
    for c in ["property_count","total_property_value","average_sale_price","average_floor_area"]:
        if c not in df: df[c] = np.nan
    return df

def train_model(df):
    # Exclude identifiers and names: they do not describe buyer behaviour.
    features = ["client_type","gender","country","region","acquisition_purpose",
                "loan_applied","referral_channel","age","satisfaction_score",
                "property_count","total_property_value","average_sale_price","average_floor_area"]
    X = df[features].copy()
    cat = X.select_dtypes(include=["object","string"]).columns.tolist()
    num = [c for c in features if c not in cat]
    pre = ColumnTransformer([
        ("categorical", Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                                  ("onehot",OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("numeric", Pipeline([("imputer",SimpleImputer(strategy="median")),
                              ("scale",StandardScaler())]), num)
    ])
    Xt = pre.fit_transform(X)
    if hasattr(Xt, "toarray"): Xt = Xt.toarray()
    scores=[]
    for k in range(2, min(7, len(df))):
        labels=KMeans(n_clusters=k, random_state=42, n_init=20).fit_predict(Xt)
        if len(set(labels)) > 1:
            scores.append((k, silhouette_score(Xt,labels)))
    best_k=max(scores,key=lambda z:z[1])[0] if scores else 2
    km=KMeans(n_clusters=best_k,random_state=42,n_init=20)
    labels=km.fit_predict(Xt)
    df=df.copy()
    df["cluster"]=labels
    # Hierarchical validation; same k, sample only if dataset is large.
    sample_idx=np.arange(len(Xt))
    if len(sample_idx)>1500:
        rng=np.random.default_rng(42); sample_idx=rng.choice(sample_idx,1500,replace=False)
    hier=AgglomerativeClustering(n_clusters=best_k)
    hier_labels=hier.fit_predict(Xt[sample_idx])
    hier_sil=silhouette_score(Xt[sample_idx],hier_labels) if len(set(hier_labels))>1 else np.nan
    metrics=pd.DataFrame(scores,columns=["k","silhouette_score"])
    metrics.to_csv(OUT/"cluster_evaluation.csv",index=False)
    df.to_csv(OUT/"segmented_clients.csv",index=False)
    joblib.dump({"preprocessor":pre,"kmeans":km,"features":features,"best_k":best_k},OUT/"buyer_segmentation_model.joblib")
    pca=PCA(n_components=2,random_state=42)
    coords=pca.fit_transform(Xt)
    pd.DataFrame({"pca_1":coords[:,0],"pca_2":coords[:,1],"cluster":labels}).to_csv(OUT/"cluster_projection.csv",index=False)
    summary=df.groupby("cluster").agg(
        buyers=("client_id","count"),
        average_age=("age","mean"),
        investment_share=("acquisition_purpose",lambda s:(s.astype(str).str.lower()=="investment").mean()),
        loan_share=("loan_applied",lambda s:(s.astype(str).str.lower()=="yes").mean()),
        average_satisfaction=("satisfaction_score","mean"),
        average_sale_price=("average_sale_price","mean"),
        average_floor_area=("average_floor_area","mean")
    ).reset_index()
    summary.to_csv(OUT/"cluster_profiles.csv",index=False)
    with open(OUT/"model_metrics.txt","w") as f:
        f.write(f"Selected K: {best_k}\\n")
        f.write(f"Hierarchical sample silhouette: {hier_sil:.4f}\\n")
    return df, metrics, summary, best_k, hier_sil

if __name__=="__main__":
    clients, properties=load_data()
    prepared=prepare_clients(clients,properties)
    segmented,metrics,summary,k,hier_sil=train_model(prepared)
    print(f"Training complete. Selected k={k}; hierarchical silhouette={hier_sil:.3f}")
    print(summary.to_string(index=False))
