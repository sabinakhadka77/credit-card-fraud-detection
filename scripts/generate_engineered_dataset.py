"""
scripts/generate_engineered_dataset.py

Generates a SYNTHETIC evaluation dataset in the `engineered_transactions`
schema (Transaction_ID, Amount, Hour, Merchant_Category, Transaction_Type,
Country_Type, Card_Present, Distance_From_Home_km, Transactions_Last_24h,
Failed_Attempts, Device_Trust_Score, Account_Age_Days, Previous_Fraud_Count,
Merchant_Risk_Score, Is_Fraud).

Why this exists
---------------
The public-style 100,000-row file shipped in data/raw/ has almost no learnable
signal: no feature correlates with the label above ~0.03 and the best model
reaches ROC-AUC ~0.72 (Decision Tree ~0.52, i.e. a coin flip). That is useful as
a "what happens when the data carries no signal" negative control, but it cannot
be used to compare models. This generator produces a dataset where fraud is
driven by a documented, noisy risk process, so a model comparison is meaningful.

How the label is produced (all assumptions, none measured from a real bank)
---------------------------------------------------------------------------
1. Features are sampled from plausible distributions (log-normal amounts,
   daytime-weighted hours, ~3-9% international, card-present for POS/ATM, etc.).
2. Each transaction gets a latent risk score from THRESHOLD RULES that mirror
   real fraud scenarios — large amount, night time, card-not-present,
   international, far from home, velocity bursts, failed attempts, low device
   trust, very new account, previous fraud, risky merchant.
3. Four scenario INTERACTIONS add extra risk (foreign card-not-present spend;
   brute-forcing from an untrusted device; night-time remote purchase; a new
   account making a large online purchase).
4. Random noise stands in for hidden factors the dataset does not capture.
5. The intercept is solved by bisection so the overall fraud rate hits
   `--fraud-rate`, and the label is drawn as Bernoulli(sigmoid(risk)).

Because the label is a random draw from a probability, even a perfect model
cannot reach 100% — that irreducible noise is intentional and realistic.
Scores on this file show the pipeline works; they are NOT a claim about how the
models would perform on real bank data.

Usage:
    python scripts/generate_engineered_dataset.py
    python scripts/generate_engineered_dataset.py --rows 20000 --fraud-rate 0.02 --seed 7
    python scripts/generate_engineered_dataset.py --out data/raw/my_dataset.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from config.settings import SYNTHETIC_ENGINEERED_DATASET_PATH

CATEGORIES = ["electronics", "fuel", "grocery", "healthcare", "online", "other", "restaurant", "travel"]
CATEGORY_PROBS = [0.10, 0.12, 0.22, 0.06, 0.18, 0.10, 0.16, 0.06]
TRANSACTION_TYPES = ["ATM", "Contactless", "Online", "POS"]
TRANSACTION_TYPE_PROBS = [0.10, 0.22, 0.30, 0.38]
# Hour-of-day weights: quiet overnight, busy 08:00-20:00
HOUR_WEIGHTS = np.array([1, 1, 1, 1, 1, 2, 3, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 6, 5, 3, 2], dtype=float)
# Some merchant categories are intrinsically riskier
CATEGORY_RISK_SHIFT = {
    "electronics": 0.12, "online": 0.10, "travel": 0.08, "other": 0.03,
    "fuel": 0.0, "grocery": -0.03, "healthcare": -0.02, "restaurant": -0.02,
}

DEFAULT_ROWS = 40_000
DEFAULT_FRAUD_RATE = 0.025
DEFAULT_NOISE = 1.0     # std-dev of the hidden-factor noise added to the risk score
DEFAULT_SIGNAL = 2.6    # how strongly the rules drive the risk score (higher = easier)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def generate_engineered_dataset(
    n_rows: int = DEFAULT_ROWS,
    fraud_rate: float = DEFAULT_FRAUD_RATE,
    seed: int = 42,
    noise: float = DEFAULT_NOISE,
    signal: float = DEFAULT_SIGNAL,
) -> pd.DataFrame:
    if n_rows < 1000:
        raise ValueError("n_rows must be at least 1000 to contain a meaningful number of fraud cases.")
    if not (0.001 <= fraud_rate <= 0.30):
        raise ValueError("fraud_rate must be between 0.001 and 0.30.")

    rng = np.random.default_rng(seed)
    n = n_rows

    hour = rng.choice(24, size=n, p=HOUR_WEIGHTS / HOUR_WEIGHTS.sum())
    category = rng.choice(CATEGORIES, size=n, p=CATEGORY_PROBS)
    txn_type = rng.choice(TRANSACTION_TYPES, size=n, p=TRANSACTION_TYPE_PROBS)
    txn_type = np.where(category == "online", np.where(rng.random(n) < 0.9, "Online", txn_type), txn_type)

    international = rng.random(n) < np.where(txn_type == "Online", 0.09, 0.03)
    card_present = np.where(txn_type == "Online", 0, (rng.random(n) < 0.985).astype(int))

    amount = np.round(
        rng.lognormal(4.2, 1.15, n) * np.where(category == "travel", 2.5, 1.0) * np.where(category == "electronics", 1.8, 1.0),
        2,
    )
    distance = np.round(rng.exponential(18, n) * np.where(international, 8, 1) + rng.exponential(3, n), 2)
    tx_last_24h = rng.poisson(2.0, n) + (rng.random(n) < 0.04) * rng.integers(3, 9, n)
    failed = rng.poisson(0.15, n) + (rng.random(n) < 0.02) * rng.integers(1, 4, n)
    trust = np.round(np.clip(rng.beta(5, 2, n) - 0.1 * failed, 0, 1), 3)
    account_age = np.clip(rng.gamma(1.6, 900, n).astype(int), 5, 6000)
    prev_fraud = rng.poisson(0.05, n)
    merchant_risk = np.round(
        np.clip(rng.beta(2, 6, n) + np.array([CATEGORY_RISK_SHIFT[c] for c in category]), 0, 1), 3
    )

    night = hour <= 4
    card_not_present = card_present == 0
    is_online = txn_type == "Online"

    # --- latent risk: threshold rules that mirror real fraud scenarios ----------
    z = (
        0.35 * (np.log1p(amount) - 4.5)
        + 0.9 * (amount > 500) + 0.8 * (amount > 1500)
        + 0.9 * night + 1.0 * card_not_present + 0.9 * international
        + 0.8 * (distance > 100) + 0.7 * (distance > 400)
        + 0.9 * (tx_last_24h >= 5) + 0.6 * (tx_last_24h >= 8)
        + 0.8 * (failed >= 2) + 0.7 * (failed >= 3)
        + 1.0 * (trust < 0.45) + 0.6 * (trust < 0.25)
        + 0.8 * (account_age < 90)
        + 0.9 * (prev_fraud >= 1)
        + 1.0 * (merchant_risk > 0.45)
        - 0.5 * (trust > 0.85)
    )
    # --- scenario interactions ----------------------------------------------------
    z += 1.6 * (is_online & international & (amount > 300))         # foreign card-not-present spend
    z += 1.4 * ((failed >= 2) & (trust < 0.5))                      # brute-forcing from an untrusted device
    z += 1.2 * (night & card_not_present & (distance > 60))         # night-time remote purchase
    z += 1.2 * ((account_age < 90) & (amount > 500) & card_not_present)  # new account, big online spend
    # --- hidden factors -------------------------------------------------------------
    z = signal * z + rng.normal(0, noise, n)

    # solve the intercept so the overall fraud rate matches the request
    low, high = -40.0, 15.0
    for _ in range(60):
        mid = (low + high) / 2
        if _sigmoid(z + mid).mean() > fraud_rate:
            high = mid
        else:
            low = mid
    label = (rng.random(n) < _sigmoid(z + (low + high) / 2)).astype(int)

    return pd.DataFrame({
        "Transaction_ID": [f"TXN{i:07d}" for i in range(1, n + 1)],
        "Amount": amount,
        "Hour": hour,
        "Merchant_Category": category,
        "Transaction_Type": txn_type,
        "Country_Type": np.where(international, "International", "Domestic"),
        "Card_Present": card_present,
        "Distance_From_Home_km": distance,
        "Transactions_Last_24h": tx_last_24h,
        "Failed_Attempts": failed,
        "Device_Trust_Score": trust,
        "Account_Age_Days": account_age,
        "Previous_Fraud_Count": prev_fraud,
        "Merchant_Risk_Score": merchant_risk,
        "Is_Fraud": label,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a synthetic engineered_transactions dataset.")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--fraud-rate", type=float, default=DEFAULT_FRAUD_RATE)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--noise", type=float, default=DEFAULT_NOISE, help="Hidden-factor noise (higher = harder).")
    parser.add_argument("--signal", type=float, default=DEFAULT_SIGNAL, help="Rule strength (lower = harder).")
    parser.add_argument("--out", type=Path, default=SYNTHETIC_ENGINEERED_DATASET_PATH)
    args = parser.parse_args()

    df = generate_engineered_dataset(args.rows, args.fraud_rate, args.seed, args.noise, args.signal)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    print("=" * 60)
    print("Synthetic engineered dataset written")
    print("=" * 60)
    print(f"File        : {args.out}")
    print(f"Rows        : {len(df):,}")
    print(f"Fraud rows  : {int(df.Is_Fraud.sum()):,} ({df.Is_Fraud.mean() * 100:.2f}%)")
    print(f"Seed        : {args.seed}   noise={args.noise}   signal={args.signal}")


if __name__ == "__main__":
    main()
