"""
User Retention & Churn Predictor
generate_data.py — Simulate user activity data, RFM scoring, churn model

RFM = Recency, Frequency, Monetary
"""

import pandas as pd
import numpy as np
import sqlite3
import os
from datetime import datetime, timedelta

np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
N_USERS      = 8_000
DB_PATH      = "users.db"
SNAPSHOT_DATE = datetime(2024, 6, 30)   # "today" for this simulation

CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Chennai", "Pune", "Kolkata"]
CITY_W = [0.22, 0.20, 0.18, 0.13, 0.11, 0.10, 0.06]

AGE_GROUPS = ["18-24", "25-30", "31-40", "41+"]
AGE_W      = [0.35, 0.30, 0.25, 0.10]

PLAN_TYPES = ["free", "basic", "premium"]
PLAN_W     = [0.50, 0.30, 0.20]

CATEGORIES = ["food", "transport", "shopping", "bills", "entertainment", "health", "travel"]


# ─────────────────────────────────────────────
# SIMULATE USERS
# ─────────────────────────────────────────────
def simulate_users():
    users = []
    for i in range(N_USERS):
        plan      = np.random.choice(PLAN_TYPES, p=PLAN_W)
        age_group = np.random.choice(AGE_GROUPS, p=AGE_W)
        city      = np.random.choice(CITIES, p=CITY_W)

        # Signup date — spread over last 18 months
        days_since_signup = np.random.randint(30, 540)
        signup_date = SNAPSHOT_DATE - timedelta(days=days_since_signup)

        # Activity level driven by plan
        if plan == "premium":
            base_freq    = np.random.randint(12, 35)
            avg_spend    = np.random.uniform(800, 4000)
            churn_prob   = 0.08
        elif plan == "basic":
            base_freq    = np.random.randint(5, 15)
            avg_spend    = np.random.uniform(200, 900)
            churn_prob   = 0.22
        else:
            base_freq    = np.random.randint(1, 8)
            avg_spend    = np.random.uniform(50, 300)
            churn_prob   = 0.45

        # Age group modifier
        if age_group == "18-24":
            churn_prob += 0.08   # younger users churn more
        elif age_group == "41+":
            churn_prob -= 0.05

        churn_prob = min(max(churn_prob, 0.02), 0.90)
        is_churned = int(np.random.rand() < churn_prob)

        # Last active date
        if is_churned:
            days_since_active = np.random.randint(31, 180)
        else:
            days_since_active = np.random.randint(0, 30)

        last_active = SNAPSHOT_DATE - timedelta(days=days_since_active)

        # Support tickets (higher = more friction)
        support_tickets = np.random.poisson(1.5 if is_churned else 0.5)

        users.append({
            "user_id":            f"U{i:06d}",
            "plan":               plan,
            "age_group":          age_group,
            "city":               city,
            "signup_date":        signup_date.date(),
            "last_active_date":   last_active.date(),
            "days_since_active":  days_since_active,
            "days_since_signup":  days_since_signup,
            "monthly_txn_freq":   base_freq,
            "avg_txn_amount":     round(avg_spend, 2),
            "total_spend":        round(avg_spend * base_freq * (days_since_signup / 30), 2),
            "support_tickets":    support_tickets,
            "is_churned":         is_churned,
        })

    return pd.DataFrame(users)


# ─────────────────────────────────────────────
# SIMULATE TRANSACTIONS
# ─────────────────────────────────────────────
def simulate_transactions(users_df):
    txns = []
    for _, user in users_df.iterrows():
        n_txns = max(1, int(user["monthly_txn_freq"] * user["days_since_signup"] / 30))
        n_txns = min(n_txns, 200)   # cap for simulation

        for _ in range(n_txns):
            days_ago = np.random.randint(user["days_since_active"], max(user["days_since_active"] + 1, user["days_since_signup"]))
            txn_date = SNAPSHOT_DATE - timedelta(days=days_ago)
            amount   = max(10, np.random.normal(user["avg_txn_amount"], user["avg_txn_amount"] * 0.3))
            category = np.random.choice(CATEGORIES)

            txns.append({
                "user_id":  user["user_id"],
                "txn_date": txn_date.date(),
                "amount":   round(amount, 2),
                "category": category,
            })

    return pd.DataFrame(txns)


# ─────────────────────────────────────────────
# RFM SCORING
# ─────────────────────────────────────────────
def compute_rfm(users_df, txns_df):
    snapshot = SNAPSHOT_DATE.date()

    # Recency: days since last transaction
    last_txn = txns_df.groupby("user_id")["txn_date"].max().reset_index()
    last_txn.columns = ["user_id", "last_txn_date"]
    last_txn["recency_days"] = (pd.to_datetime(snapshot) - pd.to_datetime(last_txn["last_txn_date"])).dt.days

    # Frequency: number of transactions in last 90 days
    cutoff = snapshot - timedelta(days=90)
    freq = (
        txns_df[txns_df["txn_date"] >= cutoff]
        .groupby("user_id")
        .size()
        .reset_index(name="frequency_90d")
    )

    # Monetary: total spend in last 90 days
    monetary = (
        txns_df[txns_df["txn_date"] >= cutoff]
        .groupby("user_id")["amount"]
        .sum()
        .reset_index(name="monetary_90d")
    )
    monetary["monetary_90d"] = monetary["monetary_90d"].round(2)

    # Merge
    rfm = users_df[["user_id", "plan", "age_group", "city", "is_churned", "support_tickets"]].copy()
    rfm = rfm.merge(last_txn[["user_id", "recency_days"]], on="user_id", how="left")
    rfm = rfm.merge(freq, on="user_id", how="left")
    rfm = rfm.merge(monetary, on="user_id", how="left")
    rfm[["frequency_90d", "monetary_90d"]] = rfm[["frequency_90d", "monetary_90d"]].fillna(0)
    rfm["recency_days"] = rfm["recency_days"].fillna(200)

    # Score each R, F, M on 1–4 scale
    rfm["R_score"] = pd.qcut(rfm["recency_days"],  q=4, labels=[4, 3, 2, 1]).astype(int)   # lower recency = better
    rfm["F_score"] = pd.qcut(rfm["frequency_90d"].rank(method="first"), q=4, labels=[1, 2, 3, 4]).astype(int)
    rfm["M_score"] = pd.qcut(rfm["monetary_90d"].rank(method="first"),  q=4, labels=[1, 2, 3, 4]).astype(int)
    rfm["RFM_score"] = rfm["R_score"] + rfm["F_score"] + rfm["M_score"]

    # Segment
    def segment(row):
        if row["RFM_score"] >= 10:
            return "Champions"
        elif row["RFM_score"] >= 7:
            return "Loyal"
        elif row["RFM_score"] >= 5:
            return "At Risk"
        else:
            return "Lost"

    rfm["segment"] = rfm.apply(segment, axis=1)
    return rfm


# ─────────────────────────────────────────────
# SAVE TO SQLITE
# ─────────────────────────────────────────────
def save_to_db(users_df, txns_df, rfm_df):
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    conn = sqlite3.connect(DB_PATH)
    users_df.to_sql("users",        conn, index=False)
    txns_df.to_sql("transactions",  conn, index=False)
    rfm_df.to_sql("rfm_segments",   conn, index=False)
    conn.close()
    print(f"✓ Saved to {DB_PATH}")


# ─────────────────────────────────────────────
# SQL QUERIES
# ─────────────────────────────────────────────
QUERIES = {
    "1_churn_rate_by_plan": """
        SELECT
            plan,
            COUNT(*)                              AS total_users,
            SUM(is_churned)                       AS churned,
            ROUND(AVG(is_churned) * 100, 1)       AS churn_rate_pct
        FROM users
        GROUP BY plan
        ORDER BY churn_rate_pct DESC
    """,

    "2_rfm_segment_summary": """
        SELECT
            segment,
            COUNT(*)                                AS users,
            ROUND(AVG(recency_days), 1)             AS avg_recency_days,
            ROUND(AVG(frequency_90d), 1)            AS avg_frequency,
            ROUND(AVG(monetary_90d), 0)             AS avg_spend_90d,
            ROUND(AVG(is_churned) * 100, 1)         AS churn_rate_pct
        FROM rfm_segments
        GROUP BY segment
        ORDER BY avg_spend_90d DESC
    """,

    "3_churn_by_age_and_plan": """
        SELECT
            age_group,
            plan,
            COUNT(*)                              AS users,
            ROUND(AVG(is_churned) * 100, 1)       AS churn_rate_pct
        FROM users
        GROUP BY age_group, plan
        ORDER BY churn_rate_pct DESC
    """,

    "4_top_spend_categories_loyal_vs_atrisk": """
        SELECT
            r.segment,
            t.category,
            COUNT(*)               AS txn_count,
            ROUND(SUM(t.amount))   AS total_spend
        FROM transactions t
        JOIN rfm_segments r ON t.user_id = r.user_id
        WHERE r.segment IN ('Champions', 'At Risk')
        GROUP BY r.segment, t.category
        ORDER BY r.segment, total_spend DESC
    """,

    "5_support_ticket_churn_correlation": """
        SELECT
            support_tickets,
            COUNT(*)                              AS users,
            ROUND(AVG(is_churned) * 100, 1)       AS churn_rate_pct
        FROM users
        GROUP BY support_tickets
        ORDER BY support_tickets
    """,
}


def run_queries():
    conn = sqlite3.connect(DB_PATH)
    results = {}
    for name, sql in QUERIES.items():
        df = pd.read_sql_query(sql, conn)
        results[name] = df
        print(f"\n── {name} ──")
        print(df.to_string(index=False))
    conn.close()
    return results


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("── Simulating users ──")
    users_df = simulate_users()
    print(f"  {len(users_df):,} users | Churned: {users_df['is_churned'].sum():,} ({users_df['is_churned'].mean():.1%})")

    print("── Simulating transactions ──")
    txns_df = simulate_transactions(users_df)
    print(f"  {len(txns_df):,} transactions")

    print("── Computing RFM scores ──")
    rfm_df = compute_rfm(users_df, txns_df)
    print(rfm_df["segment"].value_counts().to_string())

    save_to_db(users_df, txns_df, rfm_df)
    run_queries()

    # Save CSVs for dashboard
    users_df.to_csv("users.csv", index=False)
    txns_df.to_csv("transactions.csv", index=False)
    rfm_df.to_csv("rfm_segments.csv", index=False)
    print("\n✓ CSVs saved — run: streamlit run dashboard.py")
