import streamlit as st, pandas as pd
st.set_page_config(page_title="FraudLens", layout="wide")
st.title("FraudLens - Fraud Detection Dashboard")
df = pd.read_csv("reports/scored_transactions.csv", parse_dates=["ts"])
c1,c2,c3 = st.columns(3)
c1.metric("Transactions", f"{len(df):,}"); c2.metric("Flagged suspicious", int((df.label=="suspicious").sum()))
c3.metric("High-risk", int((df.risk_band=="High").sum()))
band = st.multiselect("Risk band", ["Low","Medium","High"], default=["High","Medium"])
st.dataframe(df[df.risk_band.isin(band)].sort_values("risk_score", ascending=False)
             [["txn_id","card_id","ts","amount","category","channel","risk_score","risk_band","label"]].head(500))
for img in ["risk_distribution","fraud_by_hour","fraud_patterns","amount_vs_risk","geo_map"]:
    st.image(f"reports/{img}.png")
