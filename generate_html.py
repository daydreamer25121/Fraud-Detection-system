import pandas as pd
import numpy as np
import re
import ipaddress
import json
import webbrowser
import os
from sklearn.ensemble import IsolationForest

print("Analyzing data & computing ML models...")
df = pd.read_csv("data/sample.csv")

# 1. Data Cleaning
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
df["valid_ip"] = df["ip_address"].apply(valid_ip) if "ip_address" in df.columns else 1

# 2. Feature Engineering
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

# 3. ML Model (Isolation Forest)
features_for_if = ["transaction_amount", "user_txn_count", "rapid_txn", "device_change", "location_mismatch"]
X_if = df[features_for_if].fillna(0)
iso = IsolationForest(contamination=0.05, random_state=42)
df["fraud"] = iso.fit_predict(X_if)
df["fraud"] = df["fraud"].map({1: 0, -1: 1})

# 4. Rules & Flags
total_txn = len(df)
avg_txn_amt_global = df["transaction_amount"].mean() if total_txn > 0 else 0

def get_risk_reasons(row):
    reasons = []
    if row.get("rapid_txn", 0) == 1: reasons.append("Rapid Txn")
    if row.get("location_mismatch", 0) == 1: reasons.append("Loc Mismatch")
    if row.get("device_change", 0) == 1: reasons.append("New Device")
    if row.get("valid_ip", 1) == 0: reasons.append("Invalid IP")
        
    amt = row.get("transaction_amount", 0)
    user_avg = row.get("user_avg_amount", 0)
    if amt > (user_avg * 3) and amt > (avg_txn_amt_global * 2):
        reasons.append("High Amt")
        
    if row.get("fraud", 0) == 1 and not reasons:
        reasons.append("AI Anomaly")
        
    return reasons

df["reasons_list"] = df.apply(get_risk_reasons, axis=1)
df["reasons_str"] = df["reasons_list"].apply(lambda x: ", ".join(x))

fraud_df = df[df["fraud"] == 1].copy()
flagged_df = df[(df["fraud"] == 0) & (df["reasons_list"].apply(len) > 0)].copy()

safe_txn = total_txn - len(fraud_df) - len(flagged_df)

# Prepare Data for UI Injection (JSON)
kpis = {
    "total": f"{total_txn:,}",
    "fraud": f"{len(fraud_df):,}",
    "flagged": f"{len(flagged_df):,}",
    "safe": f"{safe_txn:,}",
}

# Time series data (transactions by hour)
df['hour'] = df['transaction_timestamp'].dt.hour
timeline = df.groupby('hour').size().reset_index(name='counts')
timeline_data = {
    "labels": timeline["hour"].astype(str).tolist(),
    "data": timeline["counts"].tolist()
}

# Distribution data
dist_data = {
    "labels": ["Safe", "Flagged", "Fraudulent"],
    "data": [safe_txn, len(flagged_df), len(fraud_df)]
}

# Detailed Table Data
def format_df_for_table(sub_df):
    table_data = []
    # top 100 max to keep html file small
    small_df = sub_df.sort_values(by="transaction_amount", ascending=False).head(100)
    for _, row in small_df.iterrows():
        table_data.append({
            "txn": row.get("transaction_id", "N/A"),
            "user": row.get("user_id", "N/A"),
            "amt": f"₹{row.get('transaction_amount', 0):,.2f}",
            "flags": row.get("reasons_str", "")
        })
    return table_data

table_data_json = json.dumps({
    "fraud": format_df_for_table(fraud_df),
    "flagged": format_df_for_table(flagged_df)
})

timeline_json = json.dumps(timeline_data)
dist_json = json.dumps(dist_data)
kpi_json = json.dumps(kpis)

# -------------------------------------------------------------
# HTML TEMPLATE with Embedded CSS & JS
# -------------------------------------------------------------
html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Enterprise Security Dashboard</title>
    
    <!-- Google Fonts -->
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
    
    <!-- DataTables & jQuery -->
    <link rel="stylesheet" href="https://cdn.datatables.net/1.13.6/css/jquery.dataTables.min.css">
    <script src="https://code.jquery.com/jquery-3.7.0.min.js"></script>
    <script src="https://cdn.datatables.net/1.13.6/js/jquery.dataTables.min.js"></script>
    
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>

    <style>
        :root {{
            --bg: #0b0f19;
            --card-bg: rgba(26, 31, 53, 0.6);
            --card-border: rgba(255, 255, 255, 0.08);
            --text-main: #f1f5f9;
            --text-muted: #94a3b8;
            --primary: #3b82f6;
            --success: #10b981;
            --warning: #f59e0b;
            --danger: #ef4444;
        }}

        body {{
            background: radial-gradient(circle at top right, #1d2b4f 0%, var(--bg) 40%);
            background-attachment: fixed;
            color: var(--text-main);
            font-family: 'Plus Jakarta Sans', sans-serif;
            margin: 0;
            padding: 30px 40px;
        }}

        h1 {{
            font-size: 2.2rem;
            margin-bottom: 5px;
            font-weight: 800;
            background: linear-gradient(90deg, #60a5fa, #a78bfa);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}
        
        .subtitle {{
            color: var(--text-muted);
            margin-bottom: 40px;
            font-size: 1.1rem;
        }}

        .grid-kpi {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 20px;
            margin-bottom: 30px;
        }}

        .card {{
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            backdrop-filter: blur(12px);
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }}

        .kpi-title {{ font-size: 0.9rem; color: var(--text-muted); font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }}
        .kpi-value {{ font-size: 2.2rem; font-weight: 800; margin-top: 10px; }}
        
        .grid-charts {{
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }}

        .chart-container {{ height: 300px; position: relative; width: 100%; }}

        /* DataTables overrides for dark UI */
        .dataTables_wrapper .dataTables_length, .dataTables_wrapper .dataTables_filter, 
        .dataTables_wrapper .dataTables_info, .dataTables_wrapper .dataTables_processing, 
        .dataTables_wrapper .dataTables_paginate {{ color: var(--text-muted); margin-bottom: 15px; }}
        
        table.dataTable {{ border-collapse: collapse; width: 100%; }}
        table.dataTable thead th, table.dataTable thead td {{
            border-bottom: 1px solid var(--card-border);
            color: var(--text-muted);
            font-weight: 600;
            padding: 15px 10px;
        }}
        table.dataTable tbody tr {{ background-color: transparent !important; }}
        table.dataTable tbody tr:hover {{ background-color: rgba(255,255,255,0.03) !important; }}
        table.dataTable tbody td {{ padding: 15px 10px; border-top: 1px solid rgba(255,255,255,0.03); color: var(--text-main); }}
        
        .dataTables_wrapper .dataTables_filter input {{
            background: rgba(0,0,0,0.2);
            border: 1px solid var(--card-border);
            color: #fff;
            padding: 5px 10px;
            border-radius: 6px;
            margin-left: 10px;
        }}

        .badge-danger {{ color: var(--danger); background: rgba(239, 68, 68, 0.1); padding: 5px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem; border: 1px solid rgba(239, 68, 68, 0.3); }}
        .badge-warning {{ color: var(--warning); background: rgba(245, 158, 11, 0.1); padding: 5px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem; border: 1px solid rgba(245, 158, 11, 0.3); }}

        h2 {{ margin-top: 0; font-size: 1.3rem; border-bottom: 1px solid var(--card-border); padding-bottom: 15px; margin-bottom: 20px; }}

        /* TABS for tables */
        .tabs {{ display: flex; gap: 15px; margin-bottom: 20px; }}
        .tab-btn {{ background: transparent; color: var(--text-muted); border: 1px solid var(--card-border); padding: 10px 20px; border-radius: 8px; cursor: pointer; font-family: inherit; font-size: 1rem; font-weight: 600; transition: 0.2s; }}
        .tab-btn.active {{ background: rgba(255,255,255,0.1); color: #fff; border-color: rgba(255,255,255,0.2); }}
        .tab-content {{ display: none; }}
        .tab-content.active {{ display: block; }}
    </style>
</head>
<body>

    <h1>Global Anti-Fraud Console</h1>
    <div class="subtitle">Highly interactive, static HTML dashboard. Designed to scale without APIs.</div>

    <div class="grid-kpi">
        <div class="card">
            <div class="kpi-title">Total Records</div>
            <div class="kpi-value" style="color: var(--primary)">{kpis['total']}</div>
        </div>
        <div class="card">
            <div class="kpi-title">Safe Transactions</div>
            <div class="kpi-value" style="color: var(--success)">{kpis['safe']}</div>
        </div>
        <div class="card">
            <div class="kpi-title">Warning Flags</div>
            <div class="kpi-value" style="color: var(--warning)">{kpis['flagged']}</div>
        </div>
        <div class="card">
            <div class="kpi-title">Critical Fraud</div>
            <div class="kpi-value" style="color: var(--danger)">{kpis['fraud']}</div>
        </div>
    </div>

    <div class="grid-charts">
        <div class="card">
            <h2>Transaction Volume over Time</h2>
            <div class="chart-container">
                <canvas id="timelineChart"></canvas>
            </div>
        </div>
        <div class="card">
            <h2>Risk Distribution</h2>
            <div class="chart-container">
                <canvas id="distChart"></canvas>
            </div>
        </div>
    </div>

    <div class="card">
        <div class="tabs">
            <button class="tab-btn active" onclick="openTab('fraud-tab', this)">🚨 Fraudulent Assets</button>
            <button class="tab-btn" onclick="openTab('flagged-tab', this)">⚠️ Flagged Alerts</button>
        </div>
        
        <div id="fraud-tab" class="tab-content active">
            <table id="fraudTable" class="display" style="width:100%">
                <thead>
                    <tr>
                        <th>Transaction ID</th>
                        <th>User ID</th>
                        <th>Amount</th>
                        <th>AI Rules Triggered</th>
                    </tr>
                </thead>
                <tbody id="fraudTBody"></tbody>
            </table>
        </div>

        <div id="flagged-tab" class="tab-content">
            <table id="flaggedTable" class="display" style="width:100%">
                <thead>
                    <tr>
                        <th>Transaction ID</th>
                        <th>User ID</th>
                        <th>Amount</th>
                        <th>Warning Hooks</th>
                    </tr>
                </thead>
                <tbody id="flaggedTBody"></tbody>
            </table>
        </div>
    </div>

    <!-- Injecting Data payload perfectly into JS -->
    <script>
        const tableData = {table_data_json};
        const timelineData = {timeline_json};
        const distData = {dist_json};

        // Populate HTML Table bodies using JS
        function populateTable(tbodyId, data, isFraud) {{
            const tbody = document.getElementById(tbodyId);
            const badgeClass = isFraud ? 'badge-danger' : 'badge-warning';
            let html = "";
            
            data.forEach(row => {{
                // create nice span pills out of the comma separated string
                let flagsHtml = "";
                if(row.flags) {{
                    let parts = row.flags.split(",");
                    parts.forEach(p => {{
                        flagsHtml += `<span class="${{badgeClass}}">${{p.trim()}}</span> `;
                    }});
                }}
                
                html += `<tr>
                    <td>${{row.txn}}</td>
                    <td><b>${{row.user}}</b></td>
                    <td>${{row.amt}}</td>
                    <td>${{flagsHtml}}</td>
                </tr>`;
            }});
            tbody.innerHTML = html;
        }}

        populateTable('fraudTBody', tableData.fraud, true);
        populateTable('flaggedTBody', tableData.flagged, false);

        // Initialize libraries after DOM is built
        $(document).ready(function() {{
            $('#fraudTable').DataTable({{ pageLength: 5 }});
            $('#flaggedTable').DataTable({{ pageLength: 5 }});
        }});

        // Tab Switcher
        function openTab(tabName, btn) {{
            // Hide all contents
            let i, tabcontent, tablinks;
            tabcontent = document.getElementsByClassName("tab-content");
            for (i = 0; i < tabcontent.length; i++) {{ tabcontent[i].style.display = "none"; }}
            
            // Remove active classes
            tablinks = document.getElementsByClassName("tab-btn");
            for (i = 0; i < tablinks.length; i++) {{ tablinks[i].className = tablinks[i].className.replace(" active", ""); }}
            
            // Show the current tab
            document.getElementById(tabName).style.display = "block";
            btn.className += " active";
        }}

        // Setup Chart.js
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.font.family = '"Plus Jakarta Sans", sans-serif';

        new Chart(document.getElementById('timelineChart'), {{
            type: 'line',
            data: {{
                labels: timelineData.labels.map(x => x + ":00"),
                datasets: [{{
                    label: '# of Transactions',
                    data: timelineData.data,
                    borderColor: '#3b82f6',
                    backgroundColor: 'rgba(59, 130, 246, 0.1)',
                    borderWidth: 2,
                    tension: 0.4,
                    fill: true,
                    pointBackgroundColor: '#3b82f6'
                }}]
            }},
            options: {{ responsive: true, maintainAspectRatio: false }}
        }});

        new Chart(document.getElementById('distChart'), {{
            type: 'doughnut',
            data: {{
                labels: distData.labels,
                datasets: [{{
                    data: distData.data,
                    backgroundColor: ['#10b981', '#f59e0b', '#ef4444'],
                    borderWidth: 0,
                    hoverOffset: 4
                }}]
            }},
            options: {{ responsive: true, maintainAspectRatio: false, cutout: '70%', plugins: {{ legend: {{position: 'bottom'}} }} }}
        }});
    </script>
</body>
</html>
"""

print("Writing HTML CSS JS Template to disk...")

output_path = os.path.abspath("advanced_dashboard.html")
with open(output_path, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"Generated successfully at: {{output_path}}")

try:
    webbrowser.open(f"file://{{output_path}}")
    print("Opening HTML Dashboard in your default web browser...")
except:
    print("Could not automatically open browser. Double-click advanced_dashboard.html")
