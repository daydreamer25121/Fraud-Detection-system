import pandas as pd
import numpy as np
import re
import ipaddress
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest
from xgboost import XGBClassifier
from sklearn.metrics import classification_report

# LOAD DATA
df = pd.read_csv("data/sample.csv")

# ---------------------------
# DATA CLEANING
# ---------------------------

# Clean Amount
def clean_amount(x):
    if pd.isna(x):
        return None
    x = str(x)
    x = re.sub(r"[^\d.]", "", x)
    return float(x) if x else None

df["transaction_amount"] = df["transaction_amount"].apply(clean_amount)

# Fix timestamp
df["transaction_timestamp"] = pd.to_datetime(
    df["transaction_timestamp"], errors="coerce"
)

# Normalize locations
df["user_location"] = df["user_location"].str.lower().str.strip()
df["merchant_location"] = df["merchant_location"].str.lower().str.strip()

df["user_location"] = df["user_location"].replace({"bom": "mumbai", "bombay": "mumbai"})

# Remove duplicates
df = df.drop_duplicates()
df = df.drop_duplicates(subset=["transaction_id"], keep="first")

# Missing values
df["transaction_amount"] = df["transaction_amount"].fillna(df["transaction_amount"].median())
df["account_balance"] = df["account_balance"].fillna(0)

# Validate IP
def valid_ip(ip):
    try:
        ipaddress.ip_address(str(ip))
        return 1
    except:
        return 0

df["valid_ip"] = df["ip_address"].apply(valid_ip)

# ---------------------------
# FEATURE ENGINEERING
# ---------------------------

df["hour"] = df["transaction_timestamp"].dt.hour

df["user_txn_count"] = df.groupby("user_id")["transaction_id"].transform("count")
df["user_avg_amount"] = df.groupby("user_id")["transaction_amount"].transform("mean")

df = df.sort_values(by=["user_id", "transaction_timestamp"])
df["time_diff"] = df.groupby("user_id")["transaction_timestamp"].diff().dt.total_seconds()
df["rapid_txn"] = (df["time_diff"] < 60).astype(int)

df["location_mismatch"] = (df["user_location"] != df["merchant_location"]).astype(int)

df["device_change"] = df.groupby("user_id")["device_id"].transform(lambda x: (x != x.shift()) & x.shift().notna())
df["device_change"] = df["device_change"].astype(int)

# ---------------------------
# LABEL (if not present)
# ---------------------------

features_for_if = ["transaction_amount", "user_txn_count", "rapid_txn", "device_change", "location_mismatch"]

iso = IsolationForest(contamination=0.05)
df["fraud"] = iso.fit_predict(df[features_for_if])
df["fraud"] = df["fraud"].map({1: 0, -1: 1})

# ---------------------------
# MODEL
# ---------------------------

features = [
    "transaction_amount",
    "user_txn_count",
    "user_avg_amount",
    "rapid_txn",
    "location_mismatch",
    "device_change",
    "valid_ip"
]

X = df[features]
y = df["fraud"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = XGBClassifier()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n" + "="*60)
print("                    MODEL REPORT")
print("="*60)
print(classification_report(y_test, y_pred))

# Calculate risks for all transactions
total_txn = len(df)
avg_txn_amt_global = df["transaction_amount"].mean() if total_txn > 0 else 0

def get_risk_reasons(row):
    reasons = []
    if row.get("rapid_txn", 0) == 1:
        reasons.append("Rapid Txn")
    if row.get("location_mismatch", 0) == 1:
        reasons.append("Loc Mismatch")
    if row.get("device_change", 0) == 1:
        reasons.append("New Device")
    if row.get("valid_ip", 1) == 0:
        reasons.append("Invalid IP")
        
    user_avg = row.get("user_avg_amount", 0)
    amt = row.get("transaction_amount", 0)
    # Flag high amount if it's 3x user's personal average AND 2x global average
    if amt > (user_avg * 3) and amt > (avg_txn_amt_global * 2):
        reasons.append("High Amt")
        
    if row.get("fraud", 0) == 1 and not reasons:
        reasons.append("AI Anomaly")
        
    return " | ".join(reasons)

df["reasons"] = df.apply(get_risk_reasons, axis=1)

# Categorize
fraud_df = df[df["fraud"] == 1].copy()
flagged_df = df[(df["fraud"] == 0) & (df["reasons"] != "")].copy()

fraud_txn = len(fraud_df)
fraud_pct = (fraud_txn / total_txn) * 100 if total_txn > 0 else 0
flagged_txn = len(flagged_df)
flagged_pct = (flagged_txn / total_txn) * 100 if total_txn > 0 else 0

# ----------------- SECTION 1: SUMMARY -----------------

print("="*60)
print("                TRANSACTION SUMMARY")
print("="*60)
print(f"Total Transactions Processed   : {total_txn:,}")
print(f"Total Fraudulent Transactions  : {fraud_txn:,} ({fraud_pct:.2f}%)")
print(f"Total Non-Fraud But Flagged    : {flagged_txn:,} ({flagged_pct:.2f}%)")
print("="*60)

# ----------------- SECTION 2: FRAUDULENT -----------------

print("\n" + "="*60)
print("           TOP 10 FRAUDULENT TRANSACTIONS")
print("="*60)

if not fraud_df.empty:
    top_10_fraud = fraud_df.sort_values(by="transaction_amount", ascending=False).head(10)
    for _, row in top_10_fraud.iterrows():
        txn_id = row.get("transaction_id", "N/A")
        user = row.get("user_id", "N/A")
        amt = row.get("transaction_amount", 0.0)
        reasons = row.get("reasons", "")
        
        print(f"Txn ID: {txn_id} | User: {user} | Amount: ₹{amt:,.2f}")
        print(f"   └─ Risks Detected: {reasons}")
        print("-" * 60)
else:
    print("No fraudulent transactions detected.")
print("="*60)

# ----------------- SECTION 3: FLAGGED (NON-FRAUD) -----------------

print("\n" + "="*60)
print("    TOP 10 FLAGGED (NON-FRAUDULENT) TRANSACTIONS")
print("="*60)

if not flagged_df.empty:
    top_10_flagged = flagged_df.sort_values(by="transaction_amount", ascending=False).head(10)
    for _, row in top_10_flagged.iterrows():
        txn_id = row.get("transaction_id", "N/A")
        user = row.get("user_id", "N/A")
        amt = row.get("transaction_amount", 0.0)
        reasons = row.get("reasons", "")
        
        print(f"Txn ID: {txn_id} | User: {user} | Amount: ₹{amt:,.2f}")
        print(f"   └─ Flagged For   : {reasons}")
        print("-" * 60)
else:
    print("No flagged non-fraud transactions detected.")
print("="*60 + "\n")