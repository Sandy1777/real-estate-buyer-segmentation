import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from src_pipeline import load_data, prepare_clients, train_model

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title="Real Estate Buyer Intelligence",page_icon="🏙️",layout="wide")
st.title("Real Estate Buyer Segmentation & Investment Profiling")
st.caption("Demonstration dashboard using synthetic, generated data")

@st.cache_data
def get_segmented():
    clients,props=load_data()
    prepared=prepare_clients(clients,props)
    return train_model(prepared)[0]

try:
    df=get_segmented()
except Exception as e:
    st.error(f"Could not load/train data: {e}")
    st.stop()

with st.sidebar:
    st.header("Filters")
    def options(col):
        return sorted(df[col].dropna().astype(str).unique().tolist())
    country=st.multiselect("Country",options("country"),default=options("country"))
    region=st.multiselect("Region",options("region"),default=options("region"))
    purpose=st.multiselect("Acquisition purpose",options("acquisition_purpose"),default=options("acquisition_purpose"))
    ctype=st.multiselect("Client type",options("client_type"),default=options("client_type"))
    d=df[df.country.astype(str).isin(country)&df.region.astype(str).isin(region)&
         df.acquisition_purpose.astype(str).isin(purpose)&df.client_type.astype(str).isin(ctype)]

if d.empty:
    st.warning("No records match the selected filters.")
    st.stop()

a,b,c=st.columns(3)
a.metric("Buyers",f"{len(d):,}")
b.metric("Buyer segments",d.cluster.nunique())
c.metric("Investment-purpose share",f"{(d.acquisition_purpose.astype(str).str.lower()=='investment').mean():.1%}")

st.subheader("Buyer segmentation overview")
counts=d.cluster.value_counts().sort_index().rename_axis("Cluster").reset_index(name="Buyers")
fig=px.bar(counts,x="Cluster",y="Buyers",color="Cluster",title="Buyers by cluster")
st.plotly_chart(fig,use_container_width=True)

left,right=st.columns(2)
with left:
    st.subheader("Investment behaviour")
    f=px.histogram(d,x="cluster",color="acquisition_purpose",barmode="group",title="Acquisition purpose by cluster")
    st.plotly_chart(f,use_container_width=True)
with right:
    st.subheader("Financing patterns")
    f=px.histogram(d,x="cluster",color="loan_applied",barmode="group",title="Loan application by cluster")
    st.plotly_chart(f,use_container_width=True)

st.subheader("Geographic buyer analysis")
geo=d.groupby(["country","region","cluster"]).size().reset_index(name="buyers")
st.dataframe(geo.sort_values("buyers",ascending=False),use_container_width=True)

st.subheader("Segment insights")
profile=d.groupby("cluster").agg(
    buyers=("client_id","count"),average_age=("age","mean"),
    average_satisfaction=("satisfaction_score","mean"),
    investment_share=("acquisition_purpose",lambda s:(s.astype(str).str.lower()=="investment").mean()),
    loan_share=("loan_applied",lambda s:(s.astype(str).str.lower()=="yes").mean()),
    average_sale_price=("average_sale_price","mean"),
    average_floor_area=("average_floor_area","mean")
).reset_index()
st.dataframe(profile.round(2),use_container_width=True)
st.download_button("Download filtered buyer data",d.to_csv(index=False).encode("utf-8"),
                   "filtered_buyer_segments.csv","text/csv")
st.info("This public demonstration uses synthetic data. Cluster numbers are algorithmic labels, not predefined buyer identities. Results are illustrative and are not investment advice.")
