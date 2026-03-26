import streamlit as st
import pandas as pd
import numpy as np
import re
import ipaddress
from sklearn.ensemble import IsolationForest
import plotly.express as px

st.set_page_config(page_title="Fraud Analytics Dashboard", layout="wide", page_icon="🛡️")

st.title("🛡️ Transaction Analytics Dashboard")
st.markdown("Upload your transaction dataset below to automatically run the AI anomaly detection model and view interactive reports.")

# Cache the data processing so sorting and filtering is lightning fast
@st.cache_data
def load_and_process_data(file_buffer):
    df = pd.read_csv(file_buffer)
    
    # ---------------------------
    # DATA CLEANING
    # ---------------------------
    def clean_amount(x):
        if pd.isna(x): return None
        x = str(x)
        x = re.sub(r"[^\d.]", "", x)
        return float(x) if x else None
        
    df["transaction_amount"] = df["transaction_amount"].apply(clean_amount)
    df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
    
    df["user_location"] = df["user_location"].str.lower().str.strip()
    df["merchant_location"] = df["merchant_location"].str.lower().str.strip()
    df["user_location"] = df["user_location"].replace({"bom": "mumbai", "bombay": "mumbai"})
    
    df = df.drop_duplicates()
    if "transaction_id" in df.columns:
        df = df.drop_duplicates(subset=["transaction_id"], keep="first")
    
    df["transaction_amount"] = df["transaction_amount"].fillna(df["transaction_amount"].median())
    if "account_balance" in df.columns:
        df["account_balance"] = df["account_balance"].fillna(0)
    
    def valid_ip(ip):
        try:
            ipaddress.ip_address(str(ip))
            return 1
        except:
            return 0
    if "ip_address" in df.columns:
        df["valid_ip"] = df["ip_address"].apply(valid_ip)
    else:
        df["valid_ip"] = 1
    
    # ---------------------------
    # FEATURE ENGINEERING
    # ---------------------------
    if "user_id" in df.columns and "transaction_id" in df.columns:
        df["user_txn_count"] = df.groupby("user_id")["transaction_id"].transform("count")
        df["user_avg_amount"] = df.groupby("user_id")["transaction_amount"].transform("mean")
        
        df = df.sort_values(by=["user_id", "transaction_timestamp"])
        df["time_diff"] = df.groupby("user_id")["transaction_timestamp"].diff().dt.total_seconds()
        df["rapid_txn"] = (df["time_diff"] < 60).astype(int)
        df["location_mismatch"] = (df["user_location"] != df["merchant_location"]).astype(int)
        if "device_id" in df.columns:
            df["device_change"] = df.groupby("user_id")["device_id"].transform(
                lambda x: (x != x.shift()) & x.shift().notna()
            ).astype(int)
        else:
            df["device_change"] = 0
    else:
        df["user_txn_count"] = 1
        df["user_avg_amount"] = df["transaction_amount"]
        df["rapid_txn"] = 0
        df["location_mismatch"] = 0
        df["device_change"] = 0

    # ---------------------------
    # MODEL (ISOLATION FOREST)
    # ---------------------------
    features_for_if = ["transaction_amount", "user_txn_count", "rapid_txn", "device_change", "location_mismatch"]
    
    # Fill any remaining NaNs safely for the model
    X_if = df[features_for_if].fillna(0)
    
    iso = IsolationForest(contamination=0.05, random_state=42)
    df["fraud"] = iso.fit_predict(X_if)
    df["fraud"] = df["fraud"].map({1: 0, -1: 1})
    
    # ---------------------------
    # FLAGGING REASONS
    # ---------------------------
    total_txn = len(df)
    avg_txn_amt_global = df["transaction_amount"].mean() if total_txn > 0 else 0

    def get_risk_reasons(row):
        reasons = []
        if row.get("rapid_txn", 0) == 1: reasons.append("Rapid Txn")
        if row.get("location_mismatch", 0) == 1: reasons.append("Loc Mismatch")
        if row.get("device_change", 0) == 1: reasons.append("New Device")
        if row.get("valid_ip", 1) == 0: reasons.append("Invalid IP")
            
        user_avg = row.get("user_avg_amount", 0)
        amt = row.get("transaction_amount", 0)
        # Flag high amount if it's 3x user's personal average AND 2x global average
        if amt > (user_avg * 3) and amt > (avg_txn_amt_global * 2):
            reasons.append("High Amt")
            
        if row.get("fraud", 0) == 1 and not reasons:
            reasons.append("AI Anomaly")
            
        return " | ".join(reasons)

    df["reasons"] = df.apply(get_risk_reasons, axis=1)
    
    return df

# Upload Widget
uploaded_file = st.file_uploader("Upload your dataset (.csv) to begin:", type=["csv"])

if uploaded_file is not None:
    with st.spinner("Processing Data & Running AI Models..."):
        df = load_and_process_data(uploaded_file)
    
    st.success("Analysis Complete!")
    
    # Create Sub-Dataframes
    total_txn = len(df)
    fraud_df = df[df["fraud"] == 1].copy()
    flagged_df = df[(df["fraud"] == 0) & (df["reasons"] != "")].copy()
    
    fraud_txn = len(fraud_df)
    fraud_pct = (fraud_txn / total_txn) * 100 if total_txn > 0 else 0
    flagged_txn = len(flagged_df)
    flagged_pct = (flagged_txn / total_txn) * 100 if total_txn > 0 else 0
    safe_txn = total_txn - fraud_txn - flagged_txn
    
    # --- KPIs ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Transactions", f"{total_txn:,}")
    col2.metric("Safe Transactions", f"{safe_txn:,}")
    col3.metric("Flagged (Warnings)", f"{flagged_txn:,}", f"{flagged_pct:.1f}%", delta_color="off")
    col4.metric("Fraudulent (Anomalies)", f"{fraud_txn:,}", f"{fraud_pct:.1f}%", delta_color="inverse")
    
    st.markdown("---")
    
    # --- VISUALIZATIONS ---
    st.subheader("📊 Analytics Overview")
    
    col_chart1, col_chart2 = st.columns(2)
    
    with col_chart1:
        # Pie chart of statuses
        status_df = pd.DataFrame({
            "Status": ["Safe", "Flagged", "Fraudulent"],
            "Count": [safe_txn, flagged_txn, fraud_txn]
        })
        fig_pie = px.pie(status_df, names="Status", values="Count", title="Distribution of Transactions",
                         color="Status", color_discrete_map={"Safe":"#00CC96", "Flagged":"#FFA15A", "Fraudulent":"#EF553B"},
                         hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)
        
    with col_chart2:
        # Scatter of transactions over time
        df_sorted = df.dropna(subset=['transaction_timestamp']).sort_values('transaction_timestamp')
        
        # Cap size for plotly performance
        if len(df_sorted) > 5000:
            df_sorted = df_sorted.sample(5000, random_state=42)
            
        def categorize(row):
            if row['fraud'] == 1: return "Fraudulent"
            if row['reasons'] != "": return "Flagged"
            return "Safe"
            
        df_sorted['Category'] = df_sorted.apply(categorize, axis=1)
        
        fig_scatter = px.scatter(
            df_sorted, 
            x="transaction_timestamp", 
            y="transaction_amount", 
            color="Category",
            title="Transaction Amounts Over Time",
            color_discrete_map={"Safe":"#00CC96", "Flagged":"#FFA15A", "Fraudulent":"#EF553B"},
            hover_data={"transaction_id": True, "reasons": True, "Category": False, "transaction_timestamp": False}
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
        
    st.markdown("---")
    
    # --- DETAILED TABLES ---
    st.subheader("🚨 Fraudulent Transactions List")
    st.markdown("These transactions were inherently detected as extreme anomalies by the AI Isolation Forest.")
    if not fraud_df.empty:
        # Format the table nicely
        display_df = fraud_df[["transaction_id", "user_id", "transaction_timestamp", "transaction_amount", "reasons"]].copy()
        display_df = display_df.sort_values("transaction_amount", ascending=False)
        display_df.rename(columns={
            "transaction_id": "Txn ID",
            "user_id": "User",
            "transaction_timestamp": "Timestamp",
            "transaction_amount": "Amount (₹)",
            "reasons": "AI & Rules Flags"
        }, inplace=True)
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.success("No fraudulent transactions detected!")
        
    st.subheader("⚠️ Flagged (Non-Fraudulent) Transactions")
    st.markdown("These transactions passed the explicit AI checks, but triggered internal warning heuristics (like location mismatch).")
    if not flagged_df.empty:
        display_df2 = flagged_df[["transaction_id", "user_id", "transaction_timestamp", "transaction_amount", "reasons"]].copy()
        display_df2 = display_df2.sort_values("transaction_amount", ascending=False)
        display_df2.rename(columns={
            "transaction_id": "Txn ID",
            "user_id": "User",
            "transaction_timestamp": "Timestamp",
            "transaction_amount": "Amount (₹)",
            "reasons": "Warning Rules"
        }, inplace=True)
        st.dataframe(display_df2, use_container_width=True, hide_index=True)
    else:
        st.success("No flagged transactions detected!")

else:
    st.info("👆 Please upload a CSV file inside the box above to generate the dashboard. You can use your `data/sample.csv`.")
