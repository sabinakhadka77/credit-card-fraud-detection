"""
tests/data_factories.py

Small synthetic dataset builders shared by the newer test files. Unlike the
'obvious outlier' frames in older tests, these have genuinely OVERLAPPING
fraud/legitimate distributions, so metrics are not trivially 1.0 and the
validation/threshold/calibration code is exercised on realistic scores.
"""

import numpy as np
import pandas as pd


def bank_df(n=800, fraud_ratio=0.10, seed=0, overlap=0.35) -> pd.DataFrame:
    """bank_transactions schema. `overlap` = share of fraud that looks like
    normal behaviour (and of legit that looks unusual)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = int(rng.random() < fraud_ratio)
        looks_odd = (rng.random() > overlap) if is_fraud else (rng.random() < overlap * 0.4)
        if looks_odd:
            amount = rng.lognormal(10.3, 0.7)
            hour = int(rng.choice([0, 1, 2, 3, 23]))
            device, location = "Web Browser", "Janakpur"
            category = rng.choice(["Electronics", "Jewelry", "Online Retail"])
        else:
            amount = rng.lognormal(7.6, 0.9)
            hour = int(rng.integers(8, 21))
            device, location = "Mobile App", "Kathmandu"
            category = rng.choice(["Grocery", "Restaurant", "Fuel", "Electronics"])
        rows.append({
            "amount": float(amount),
            "transaction_time": f"2026-01-{(i % 28) + 1:02d} {hour:02d}:{i % 60:02d}:00",
            "merchant_category": str(category),
            "location": location,
            "device": device,
            "transaction_type": str(rng.choice(["POS", "Online"])),
            "is_fraud": is_fraud,
        })
    return pd.DataFrame(rows)


def engineered_df(n=800, fraud_ratio=0.08, seed=0) -> pd.DataFrame:
    """engineered_transactions schema (an evaluation-only, non-live schema)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        is_fraud = int(rng.random() < fraud_ratio)
        rows.append({
            "Transaction_ID": f"TXN{i:07d}",
            "Amount": float(rng.lognormal(6.5 + 1.2 * is_fraud, 1.0)),
            "Hour": int(rng.integers(0, 24)),
            "Merchant_Category": str(rng.choice(["grocery", "fuel", "travel", "online"])),
            "Transaction_Type": str(rng.choice(["POS", "Online", "ATM"])),
            "Country_Type": str(rng.choice(["Domestic", "International"], p=[0.7, 0.3] if is_fraud else [0.95, 0.05])),
            "Card_Present": int(rng.random() < (0.3 if is_fraud else 0.7)),
            "Distance_From_Home_km": float(rng.exponential(60 if is_fraud else 15)),
            "Transactions_Last_24h": int(rng.poisson(4 if is_fraud else 2)),
            "Failed_Attempts": int(rng.poisson(1.0 if is_fraud else 0.2)),
            "Device_Trust_Score": float(np.clip(rng.normal(0.35 if is_fraud else 0.7, 0.2), 0, 1)),
            "Account_Age_Days": int(rng.integers(10, 4000)),
            "Previous_Fraud_Count": int(rng.poisson(0.5 if is_fraud else 0.05)),
            "Merchant_Risk_Score": float(np.clip(rng.normal(0.5 if is_fraud else 0.25, 0.2), 0, 1)),
            "Is_Fraud": is_fraud,
        })
    return pd.DataFrame(rows)
