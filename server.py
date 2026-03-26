import os
from flask import Flask, render_template, request, redirect, url_for
import pandas as pd
import numpy as np
import re
import ipaddress
import json
from sklearn.ensemble import IsolationForest

app = Flask(__name__)

def process_fraud_data(df):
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

    features_for_if = ["transaction_amount", "user_txn_count", "rapid_txn", "device_change", "location_mismatch"]
    X_if = df[features_for_if].fillna(0)
    iso = IsolationForest(contamination=0.05, random_state=42)
    df["fraud"] = iso.fit_predict(X_if)
    df["fraud"] = df["fraud"].map({1: 0, -1: 1})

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
        if amt > (user_avg * 3) and amt > (avg_txn_amt_global * 2):
            reasons.append("High Amt")
            
        if row.get("fraud", 0) == 1 and not reasons:
            reasons.append("AI Anomaly")
            
        return reasons

    df["reasons_list"] = df.apply(get_risk_reasons, axis=1)
    df["reasons_str"] = df["reasons_list"].apply(lambda x: ", ".join(x))

    return df

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/analyze", methods=["POST"])
def analyze():
    import io
    if "datafile" not in request.files:
        return redirect(url_for("index"))
    
    file = request.files["datafile"]
    if file.filename == "":
        return redirect(url_for("index"))
        
    if file:
        file_buffer = io.BytesIO(file.read())
        df = pd.read_csv(file_buffer)
        processed_df = process_fraud_data(df)
        
        # Prepare Context Data
        total_txn = len(processed_df)
        
        processed_df['Category'] = np.where(processed_df['fraud'] == 1, 'Fraudulent',
                                np.where(processed_df['reasons_list'].apply(len) > 0, 'Flagged', 'Safe'))
        
        fraud_df = processed_df[processed_df["Category"] == 'Fraudulent']
        flagged_df = processed_df[processed_df["Category"] == 'Flagged']
        safe_df = processed_df[processed_df["Category"] == 'Safe']
        safe_txn = len(safe_df)
        
        safe_avg = safe_df['transaction_amount'].mean() if len(safe_df) > 0 else 0
        fraud_avg = fraud_df['transaction_amount'].mean() if len(fraud_df) > 0 else 0

        kpis = {
            "total": f"{total_txn:,}",
            "fraud": f"{len(fraud_df):,}",
            "fraud_pct": f"{(len(fraud_df)/total_txn)*100:.1f}" if total_txn > 0 else "0.0",
            "flagged": f"{len(flagged_df):,}",
            "flagged_pct": f"{(len(flagged_df)/total_txn)*100:.1f}" if total_txn > 0 else "0.0",
            "safe": f"{safe_txn:,}",
            "safe_avg": f"₹{safe_avg:,.2f}",
            "fraud_avg": f"₹{fraud_avg:,.2f}"
        }
        
        processed_df['hour'] = processed_df['transaction_timestamp'].dt.hour
        hourly_stats = processed_df.groupby(['hour', 'Category']).size().unstack(fill_value=0).reindex(range(24), fill_value=0)
        timeline_data = {
            "labels": [f"{h}:00" for h in range(24)],
            "safe": hourly_stats.get('Safe', pd.Series(0, index=range(24))).tolist(),
            "flagged": hourly_stats.get('Flagged', pd.Series(0, index=range(24))).tolist(),
            "fraud": hourly_stats.get('Fraudulent', pd.Series(0, index=range(24))).tolist()
        }
        
        dist_data = {
            "labels": ["Safe", "Flagged", "Fraudulent"],
            "data": [safe_txn, len(flagged_df), len(fraud_df)]
        }
        
        risky_df = processed_df[processed_df['Category'] != 'Safe']
        if not risky_df.empty:
            loc_counts = risky_df['merchant_location'].value_counts().head(5)
            location_data = {
                "labels": loc_counts.index.tolist(),
                "data": loc_counts.values.tolist()
            }
            user_counts = risky_df['user_id'].value_counts().head(5)
            targeted_users = [{"user": u, "count": int(c)} for u, c in user_counts.items()]
        else:
            location_data = {"labels": [], "data": []}
            targeted_users = []
            
        all_reasons = processed_df["reasons_list"].explode().dropna()
        if not all_reasons.empty:
            rule_counts = all_reasons.value_counts().head(6)
            rules_data = {
                "labels": rule_counts.index.tolist(),
                "data": rule_counts.values.tolist()
            }
        else:
            rules_data = {"labels": [], "data": []}
        
        def format_df_for_table(sub_df):
            table_data = []
            small_df = sub_df.sort_values(by="transaction_amount", ascending=False).head(100)
            for _, row in small_df.iterrows():
                table_data.append({
                    "txn": row.get("transaction_id", "N/A"),
                    "user": row.get("user_id", "N/A"),
                    "amt": f"{row.get('transaction_amount', 0):,.2f}",
                    "flags": row.get("reasons_str", "")
                })
            return table_data

        fraud_table = format_df_for_table(fraud_df)
        flagged_table = format_df_for_table(flagged_df)
        
        return render_template("dashboard.html", 
                               kpis=kpis, 
                               timeline_data=json.dumps(timeline_data),
                               dist_data=json.dumps(dist_data),
                               location_data=json.dumps(location_data),
                               rules_data=json.dumps(rules_data),
                               targeted_users=targeted_users,
                               fraud_table=json.dumps(fraud_table),
                               flagged_table=json.dumps(flagged_table))

if __name__ == "__main__":
    # Get port from environment or default to 8080
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port, debug=False)
