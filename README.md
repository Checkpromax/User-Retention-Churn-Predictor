# User Retention & Churn Predictor

A full end-to-end data analytics project — RFM segmentation, churn prediction model, and a retention playbook — built on simulated fintech user data.

## What I built

- Simulated 8,000 users with realistic activity patterns across free, basic, and premium plans
- Generated transaction history and computed **RFM scores** (Recency, Frequency, Monetary)
- Segmented users into 4 buckets: **Champions, Loyal, At Risk, Lost**
- Built a **Logistic Regression churn model** (AUC ~0.82) with feature importance analysis
- Interactive **Streamlit dashboard** with Plotly charts
- Delivered a structured **retention playbook** with segment-specific actions

## Key findings

| Finding | Insight |
|---------|---------|
| Free plan churn rate | ~45% — 5× higher than premium users |
| 18–24 age group | Highest churn segment; need early-lifecycle nudges |
| Support tickets signal | Users with 3+ tickets churn at 2× base rate |
| Strongest churn predictor | Recency + support tickets (not spend amount) |
| At Risk recovery potential | ~30% recoverable with a targeted win-back campaign |

## Tech stack

- **Python** — data simulation, feature engineering
- **Pandas + NumPy** — RFM computation, data wrangling
- **SQLite + SQL** — 5 analytical queries across users, transactions, segments
- **Scikit-learn** — Logistic Regression churn model, AUC evaluation
- **Streamlit + Plotly** — interactive dashboard
- **StandardScaler** — feature normalization before model training

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data + run SQL analysis
python generate_data.py

# 3. Launch the dashboard
streamlit run dashboard.py
```

## Project structure

```
churn_project/
├── generate_data.py    # Simulate users + transactions, compute RFM, run SQL queries
├── dashboard.py        # Streamlit interactive dashboard
├── requirements.txt
└── README.md
```

## Recommendation summary

| Segment | Action |
|---------|--------|
| Champions | Reward + activate as referrers |
| Loyal | Nudge to premium upgrade |
| At Risk | Win-back push within 48h of inactivity |
| Lost | Reactivation email → sunset if no response |

---
*All data is simulated for portfolio purposes.*
