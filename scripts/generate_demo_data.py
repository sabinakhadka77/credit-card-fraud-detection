"""
scripts/generate_demo_data.py

Generates synthetic/demo bank data for the application (Section 12):
  - 20-50 customers -> inserted into the `customers` table
  - 1-3 cards per customer -> inserted into the `cards` table
  - ~1,000 transactions (~900 legitimate / ~100 fraud) -> written to
    data/sample/demo_transactions.csv (NOT inserted into `transactions`
    directly — the Offline Simulator / manual replay is what feeds these
    through the real fraud-detection engine and inserts them, keeping one
    single code path for "a transaction enters the system", per Section 15).

This is clearly synthetic data: names, emails, phone numbers, and account
numbers are all generated, never real. Never described as real bank data
anywhere in the app.

Realism / difficulty
--------------------
Fraud in the real world is NOT always a huge purchase at 3 a.m. from another
city. If every fraud row is an obvious outlier, every model scores ~100% and a
"model comparison" shows nothing. `--difficulty` controls how much fraud and
legitimate behaviour overlap:

  easy       every fraud row is an extreme outlier (the original behaviour).
             Kept for quick demos and for regression tests.
  realistic  (default) fraud comes in four typologies and ~15% of LEGITIMATE
             transactions are unusual-but-innocent (a big purchase, a late-night
             order, travel, an international web order, a large ATM withdrawal):
               takeover      ~40%  large amount, odd hour, new city + new device
               card_testing  ~15%  small online charges from an unfamiliar device
               moderate      ~15%  2.5-6x the customer's usual amount, evening/night
               stealth       ~30%  looks like normal spending; only a new city or
                                   device gives it away. A global model cannot see
                                   that (it has no per-customer context); only the
                                   behaviour-profile rules can notice it. Measured
                                   result (src/evaluation/system_evaluation.py): the
                                   rules DO fire on most stealth fraud, but their
                                   project-defined weights are small, so most of it
                                   still stays below the review threshold
  hard       more stealth fraud and more unusual-but-legitimate behaviour.

All values are synthetic assumptions, not measurements of real fraud; scores
on this data show the PIPELINE works, not how it would fare on real bank data.

Usage:
    python scripts/generate_demo_data.py
    python scripts/generate_demo_data.py --reset
    python scripts/generate_demo_data.py --customers 40 --transactions 1000 --seed 7
    python scripts/generate_demo_data.py --difficulty hard
"""

from __future__ import annotations

import argparse
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

# Allow running as `python scripts/generate_demo_data.py` directly.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from config.settings import (
    DEMO_CUSTOMER_COUNT,
    DEMO_FRAUD_RATIO,
    DEMO_TRANSACTIONS_PATH,
    DEMO_TRANSACTION_COUNT,
)
from src.database import crud
from src.database.connection import get_connection
from src.database.schema import initialize_schema
from src.preprocessing.cleaning import validate_demo_transactions
from src.utils.formatting import mask_account_number, mask_card_number
from src.utils.logging_setup import get_logger

logger = get_logger()

# ---------------------------------------------------------------------------
# Reference data pools (synthetic, Nepal-flavored to match the bank's demo
# setting — never real people or accounts)
# ---------------------------------------------------------------------------

FIRST_NAMES = [
    "Ram", "Sita", "Hari", "Anita", "Bikash", "Gita", "Suresh", "Kabita",
    "Prakash", "Sunita", "Dipesh", "Nisha", "Rajesh", "Puja", "Sanjay",
    "Rita", "Ashok", "Manisha", "Bishnu", "Sarita", "Krishna", "Laxmi",
    "Deepak", "Sabina", "Naresh", "Kamala", "Rabin", "Shanti", "Ganesh",
    "Renuka", "Bimal", "Radha", "Yubraj", "Sushila", "Milan", "Sabitri",
    "Kiran", "Menuka", "Pramod", "Kalpana", "Roshan", "Bandana", "Nabin",
    "Sarmila", "Diwas", "Anjali", "Santosh", "Bina", "Ramesh", "Sushmita",
    "Arjun",
]

LAST_NAMES = [
    "Sharma", "Thapa", "KC", "Rai", "Gurung", "Adhikari", "Shrestha",
    "Poudel", "Bhattarai", "Karki", "Magar", "Tamang", "Basnet", "Khadka",
    "Chhetri", "Lama", "Subedi", "Acharya", "Neupane", "Bista",
]

CITIES = [
    "Kathmandu", "Lalitpur", "Bhaktapur", "Pokhara", "Biratnagar",
    "Birgunj", "Dharan", "Butwal", "Hetauda", "Nepalgunj", "Itahari",
    "Janakpur", "Bharatpur", "Dhangadhi",
]

MERCHANT_CATEGORIES = [
    "Grocery", "Restaurant", "Electronics", "Fuel", "Pharmacy",
    "Clothing & Apparel", "Travel", "Utilities", "Entertainment",
    "Jewelry", "Online Retail", "Home Goods", "Education", "Healthcare",
]

MERCHANTS_BY_CATEGORY = {
    "Grocery": ["Bhatbhateni Supermarket", "Big Mart", "Salesberry"],
    "Restaurant": ["Bajeko Sekuwa", "Himalayan Java", "OR2K"],
    "Electronics": ["CG Digital", "Neoteric Solution", "Electronics Store"],
    "Fuel": ["Nepal Oil Corporation Pump", "Sajha Fuel Station"],
    "Pharmacy": ["Alpha Pharmacy", "Nepal Chemist"],
    "Clothing & Apparel": ["Yeti Fashion", "United Colors Outlet"],
    "Travel": ["Buddha Air", "Yeti Airlines", "Pokhara Travels"],
    "Utilities": ["Nepal Electricity Authority", "NTC Recharge"],
    "Entertainment": ["QFX Cinemas", "Fun World"],
    "Jewelry": ["Sagarmatha Jewellers", "Annapurna Gold House"],
    "Online Retail": ["Daraz Nepal", "SastoDeal", "Foodmandu"],
    "Home Goods": ["Living Style", "Home Decor Nepal"],
    "Education": ["Kathmandu University Fees", "British Council"],
    "Healthcare": ["Norvic Hospital", "Grande Hospital"],
}

DEVICES = ["POS Terminal", "Mobile App", "Web Browser", "ATM", "Card Terminal"]
TRANSACTION_TYPES = ["POS", "Online", "ATM Withdrawal", "Mobile Payment", "International"]
CARD_TYPES = ["Visa", "Mastercard", "RuPay", "Amex"]


def _make_id(prefix: str, number: int, width: int = 3) -> str:
    return f"{prefix}{str(number).zfill(width)}"


def _random_phone(rng: random.Random) -> str:
    return f"98{rng.randint(10000000, 49999999)}"


def _random_account_number(rng: random.Random) -> str:
    return "".join(str(rng.randint(0, 9)) for _ in range(12))


def _random_card_last4(rng: random.Random) -> str:
    return f"{rng.randint(0, 9999):04d}"


# ---------------------------------------------------------------------------
# Customer / card generation
# ---------------------------------------------------------------------------

def generate_customers(n: int, rng: random.Random) -> list[dict]:
    customers = []
    used_names: set[str] = set()

    for i in range(1, n + 1):
        # Avoid exact duplicate full names where the pool allows it
        for _ in range(20):
            name = f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}"
            if name not in used_names:
                used_names.add(name)
                break

        customer_id = _make_id("CUST", i)
        email_local = name.lower().replace(" ", ".")
        customers.append(
            {
                "customer_id": customer_id,
                "full_name": name,
                "email": f"{email_local}@example.com",
                "phone": _random_phone(rng),
                "address": f"{rng.choice(CITIES)}, Nepal",
                "account_number_masked": mask_account_number(_random_account_number(rng)),
                "status": "active",
                # behavioral profile used only during generation, not stored in DB
                "_home_cities": rng.sample(CITIES, k=rng.randint(1, 2)),
                "_avg_amount": rng.choice([800, 1500, 2400, 4000, 6500, 9000]),
                "_typical_hour_start": rng.randint(6, 10),
                "_typical_hour_end": rng.randint(18, 22),
                "_preferred_categories": rng.sample(MERCHANT_CATEGORIES, k=rng.randint(2, 4)),
                "_preferred_device": rng.choice(DEVICES),
            }
        )
    return customers


def generate_cards(customers: list[dict], rng: random.Random) -> list[dict]:
    cards = []
    card_counter = 1
    for customer in customers:
        n_cards = rng.randint(1, 3)
        for _ in range(n_cards):
            issue_year = rng.randint(2021, 2025)
            issue_date = f"{issue_year}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            expiry_date = f"{issue_year + 4}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
            card = {
                "card_id": _make_id("CARD", card_counter, width=4),
                "customer_id": customer["customer_id"],
                "last_four_digits": _random_card_last4(rng),
                "card_type": rng.choice(CARD_TYPES),
                "issue_date": issue_date,
                "expiry_date": expiry_date,
                "status": "active",
            }
            cards.append(card)
            card_counter += 1
    return cards


# ---------------------------------------------------------------------------
# Transaction generation
# ---------------------------------------------------------------------------

def _random_recent_datetime(rng: random.Random, hour_start: int, hour_end: int, days_back: int = 60) -> datetime:
    day_offset = rng.randint(0, days_back)
    hour_start = max(0, min(23, hour_start))
    hour_end = max(0, min(23, hour_end))
    if hour_end < hour_start:
        hour_start, hour_end = hour_end, hour_start
    hour = rng.randint(hour_start, hour_end)
    minute = rng.randint(0, 59)
    second = rng.randint(0, 59)
    base = datetime.now() - timedelta(days=day_offset)
    return base.replace(hour=hour, minute=minute, second=second, microsecond=0)


def _odd_hour(rng: random.Random) -> int:
    return rng.choice([0, 1, 2, 3, 4, 23])


# ---------------------------------------------------------------------------
# Difficulty profiles and fraud/legitimate "typologies"
# ---------------------------------------------------------------------------

DIFFICULTY_LEVELS = ("easy", "realistic", "hard")
DEFAULT_DIFFICULTY = "realistic"

# fraud_mix: share of each fraud typology among fraud rows.
# legit_unusual: share of LEGITIMATE rows that look unusual (but are innocent).
_DIFFICULTY_PROFILES = {
    "easy": {"fraud_mix": None, "legit_unusual": 0.0},
    "realistic": {
        "fraud_mix": {"takeover": 0.40, "card_testing": 0.15, "stealth": 0.30, "moderate": 0.15},
        "legit_unusual": 0.15,
    },
    "hard": {
        "fraud_mix": {"takeover": 0.25, "card_testing": 0.15, "stealth": 0.45, "moderate": 0.15},
        "legit_unusual": 0.25,
    },
}


def _hour_between(rng: random.Random, low: int, high: int) -> int:
    return rng.randint(max(0, min(low, high)), min(23, max(low, high)))


def _datetime_at_hour(rng: random.Random, hour: int, days_back: int = 60) -> datetime:
    base = datetime.now() - timedelta(days=rng.randint(0, days_back))
    return base.replace(hour=hour % 24, minute=rng.randint(0, 59), second=rng.randint(0, 59), microsecond=0)


def _unfamiliar_city(rng: random.Random, customer: dict) -> str:
    others = [c for c in CITIES if c not in customer["_home_cities"]]
    return rng.choice(others or CITIES)


def _unfamiliar_device(rng: random.Random, customer: dict) -> str:
    return rng.choice([d for d in DEVICES if d != customer["_preferred_device"]])


def _fraud_fields(customer: dict, kind: str, rng: random.Random) -> dict:
    """Field values for ONE fraudulent transaction of the given typology."""
    avg = customer["_avg_amount"]
    if kind == "takeover":
        return {
            "amount": avg * rng.uniform(4, 25) + rng.uniform(0, 3000),
            "hour": rng.choice([0, 1, 2, 3, 4, 23]) if rng.random() < 0.7 else rng.randint(20, 22),
            "location": _unfamiliar_city(rng, customer) if rng.random() < 0.85 else rng.choice(customer["_home_cities"]),
            "category": rng.choice(["Electronics", "Jewelry", "Online Retail", "Travel"]),
            "device": _unfamiliar_device(rng, customer),
            "txn_type": rng.choice(["Online", "International", "ATM Withdrawal"]),
        }
    if kind == "card_testing":
        return {
            "amount": rng.uniform(40, 450),
            "hour": rng.randint(0, 23),
            "location": rng.choice(CITIES),
            "category": rng.choice(["Online Retail", "Entertainment", "Electronics", "Education"]),
            "device": rng.choice(["Web Browser", "Mobile App"]),
            "txn_type": "Online",
        }
    if kind == "moderate":
        return {
            "amount": avg * rng.uniform(2.5, 6),
            "hour": rng.randint(19, 23) if rng.random() < 0.6 else rng.randint(0, 5),
            "location": _unfamiliar_city(rng, customer) if rng.random() < 0.7 else rng.choice(customer["_home_cities"]),
            "category": rng.choice(["Electronics", "Jewelry", "Online Retail", "Travel", "Clothing & Apparel"]),
            "device": _unfamiliar_device(rng, customer) if rng.random() < 0.7 else customer["_preferred_device"],
            "txn_type": rng.choice(["Online", "International", "Mobile Payment"]),
        }
    # "stealth": ordinary amount, hour and category; only a new city and/or device is off
    new_city = rng.random() < 0.6
    new_device = (not new_city) or rng.random() < 0.4
    return {
        "amount": avg * rng.uniform(0.6, 1.8),
        "hour": rng.randint(customer["_typical_hour_start"] - 1, customer["_typical_hour_end"] + 2),
        "location": _unfamiliar_city(rng, customer) if new_city else rng.choice(customer["_home_cities"]),
        "category": rng.choice(customer["_preferred_categories"] + ["Online Retail", "Electronics"]),
        "device": _unfamiliar_device(rng, customer) if new_device else customer["_preferred_device"],
        "txn_type": rng.choice(["Online", "Mobile Payment", "POS"]),
    }


def _legit_fields(customer: dict, unusual_rate: float, rng: random.Random) -> dict:
    """Field values for ONE legitimate transaction; a fraction are unusual
    (but innocent) so that 'unusual' alone is not proof of fraud."""
    avg = customer["_avg_amount"]
    fields = {
        "amount": max(50, rng.gauss(avg, avg * 0.35)),
        "hour": _hour_between(rng, customer["_typical_hour_start"], customer["_typical_hour_end"]),
        "location": rng.choice(customer["_home_cities"]),
        "category": rng.choice(customer["_preferred_categories"]),
        "device": customer["_preferred_device"] if rng.random() < 0.8 else rng.choice(DEVICES),
        "txn_type": rng.choice(["POS", "Mobile Payment", "Online"]),
    }
    if rng.random() >= unusual_rate:
        return fields
    kind = rng.choice(["big_purchase", "night_owl", "travelling", "intl_online", "atm"])
    if kind == "big_purchase":
        fields.update(amount=avg * rng.uniform(2.5, 8),
                      category=rng.choice(["Electronics", "Jewelry", "Travel", "Home Goods", "Education"]))
    elif kind == "night_owl":
        fields.update(hour=rng.choice([22, 23, 0, 1, 2]), txn_type=rng.choice(["Online", "Mobile Payment"]))
    elif kind == "travelling":
        fields.update(location=_unfamiliar_city(rng, customer), txn_type=rng.choice(["POS", "Mobile Payment"]))
    elif kind == "intl_online":
        fields.update(txn_type="International", category="Online Retail", device=rng.choice(["Web Browser", "Mobile App"]))
    else:
        fields.update(txn_type="ATM Withdrawal", device="ATM", amount=rng.choice([2000, 5000, 10000, 20000]))
    return fields


def generate_transactions(
    customers: list[dict],
    cards: list[dict],
    total: int,
    fraud_ratio: float,
    rng: random.Random,
    difficulty: str = DEFAULT_DIFFICULTY,
) -> list[dict]:
    if difficulty not in _DIFFICULTY_PROFILES:
        raise ValueError(f"difficulty must be one of {DIFFICULTY_LEVELS}, got {difficulty!r}.")
    profile = _DIFFICULTY_PROFILES[difficulty]
    fraud_kinds = list((profile["fraud_mix"] or {}).keys())
    fraud_weights = list((profile["fraud_mix"] or {}).values())

    cards_by_customer: dict[str, list[dict]] = {}
    for card in cards:
        cards_by_customer.setdefault(card["customer_id"], []).append(card)

    # Distribute transaction counts across customers with some variance
    # (a few "heavy" customers, most "typical") rather than a flat split.
    weights = [rng.uniform(0.5, 2.5) for _ in customers]
    weight_sum = sum(weights)
    counts = [max(1, round(total * w / weight_sum)) for w in weights]

    # Adjust rounding drift so the sum matches `total` exactly.
    drift = total - sum(counts)
    i = 0
    while drift != 0:
        idx = i % len(counts)
        if drift > 0:
            counts[idx] += 1
            drift -= 1
        elif counts[idx] > 1:
            counts[idx] -= 1
            drift += 1
        i += 1

    transactions = []
    txn_counter = 1

    for customer, n_txn in zip(customers, counts):
        my_cards = cards_by_customer[customer["customer_id"]]

        for _ in range(n_txn):
            is_fraud = 1 if rng.random() < fraud_ratio else 0
            card = rng.choice(my_cards)

            fraud_type = ""
            if profile["fraud_mix"] is not None:
                # realistic / hard: typology mix + unusual-but-innocent legitimate rows
                fraud_type = rng.choices(fraud_kinds, fraud_weights)[0] if is_fraud else ""
                f = _fraud_fields(customer, fraud_type, rng) if is_fraud else _legit_fields(
                    customer, profile["legit_unusual"], rng)
                amount, location, category = round(f["amount"], 2), f["location"], f["category"]
                merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
                device, txn_type = f["device"], f["txn_type"]
                when = _datetime_at_hour(rng, f["hour"])
            elif is_fraud:
                fraud_type = "takeover"
                # Anomalous: large amount, odd hour, unfamiliar location/device,
                # higher-risk transaction type/category.
                amount = round(customer["_avg_amount"] * rng.uniform(8, 40) + rng.uniform(0, 5000), 2)
                other_cities = [c for c in CITIES if c not in customer["_home_cities"]]
                location = rng.choice(other_cities) if other_cities else rng.choice(CITIES)
                category = rng.choice(["Electronics", "Jewelry", "Online Retail", "Travel"])
                merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
                device = rng.choice([d for d in DEVICES if d != customer["_preferred_device"]])
                txn_type = rng.choice(["Online", "International", "ATM Withdrawal"])
                when = _random_recent_datetime(rng, _odd_hour(rng), _odd_hour(rng) + 1)
            else:
                amount = round(max(50, rng.gauss(customer["_avg_amount"], customer["_avg_amount"] * 0.35)), 2)
                location = rng.choice(customer["_home_cities"])
                category = rng.choice(customer["_preferred_categories"])
                merchant = rng.choice(MERCHANTS_BY_CATEGORY[category])
                device = customer["_preferred_device"] if rng.random() < 0.8 else rng.choice(DEVICES)
                txn_type = rng.choice(["POS", "Mobile Payment", "Online"])
                when = _random_recent_datetime(
                    rng, customer["_typical_hour_start"], customer["_typical_hour_end"]
                )

            transactions.append(
                {
                    "transaction_id": _make_id("TXN", txn_counter, width=5),
                    "customer_id": customer["customer_id"],
                    "customer_name": customer["full_name"],
                    "card_last4": card["last_four_digits"],
                    "amount": amount,
                    "transaction_time": when.strftime("%Y-%m-%d %H:%M:%S"),
                    "merchant": merchant,
                    "merchant_category": category,
                    "location": location,
                    "transaction_type": txn_type,
                    "device": device,
                    "is_fraud": is_fraud,
                    "fraud_type": fraud_type,  # analysis only; not written to the CSV by default
                }
            )
            txn_counter += 1

    # Shuffle so fraud rows aren't clustered by customer order (more
    # realistic for the simulator's sequential replay).
    rng.shuffle(transactions)
    return transactions


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def reset_generated_data(db_path=None) -> None:
    """Clear previously generated customers/cards (and, via ON DELETE CASCADE,
    any cards/transactions/predictions/cases that reference them) so the demo
    can be regenerated cleanly without unique-constraint failures (Section 39).
    """
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM customers")  # cascades to cards, transactions, predictions, cases
        conn.execute("DELETE FROM sqlite_sequence WHERE name IN "
                      "('fraud_predictions','fraud_cases','fraud_case_notes')")
        conn.commit()
        logger.info("Reset: cleared all customers and cascaded dependent rows.")
    finally:
        conn.close()


def persist_customers_and_cards(customers: list[dict], cards: list[dict], db_path=None) -> None:
    for c in customers:
        crud.create_customer(
            customer_id=c["customer_id"],
            full_name=c["full_name"],
            email=c["email"],
            phone=c["phone"],
            address=c["address"],
            account_number_masked=c["account_number_masked"],
            status=c["status"],
            db_path=db_path,
        )
    for card in cards:
        crud.create_card(
            card_id=card["card_id"],
            customer_id=card["customer_id"],
            last_four_digits=card["last_four_digits"],
            card_type=card["card_type"],
            issue_date=card["issue_date"],
            expiry_date=card["expiry_date"],
            status=card["status"],
            db_path=db_path,
        )


def write_transactions_csv(transactions: list[dict], out_path: Path, include_fraud_type: bool = False) -> None:
    """`fraud_type` is generator bookkeeping (which typology a fraud row came
    from). It is NOT part of the bank-transaction schema, so it is left out of
    the CSV unless explicitly requested for analysis."""
    df = pd.DataFrame(transactions)
    if not include_fraud_type and "fraud_type" in df.columns:
        df = df.drop(columns=["fraud_type"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def run(
    n_customers: int = DEMO_CUSTOMER_COUNT,
    n_transactions: int = DEMO_TRANSACTION_COUNT,
    fraud_ratio: float = DEMO_FRAUD_RATIO,
    seed: int = 42,
    reset: bool = False,
    db_path=None,
    out_path: Path = DEMO_TRANSACTIONS_PATH,
    difficulty: str = DEFAULT_DIFFICULTY,
    include_fraud_type: bool = False,
) -> dict:
    if difficulty not in _DIFFICULTY_PROFILES:
        raise ValueError(f"difficulty must be one of {DIFFICULTY_LEVELS}, got {difficulty!r}.")
    if not (20 <= n_customers <= 50):
        raise ValueError("n_customers must be between 20 and 50 per project specification.")

    initialize_schema(db_path)

    if reset:
        reset_generated_data(db_path)

    rng = random.Random(seed)

    customers = generate_customers(n_customers, rng)
    cards = generate_cards(customers, rng)
    transactions = generate_transactions(customers, cards, n_transactions, fraud_ratio, rng, difficulty=difficulty)

    persist_customers_and_cards(customers, cards, db_path)
    write_transactions_csv(transactions, out_path, include_fraud_type=include_fraud_type)

    known_customer_ids = {c["customer_id"] for c in customers}
    known_card_last4_by_customer: dict[str, set[str]] = {}
    for card in cards:
        known_card_last4_by_customer.setdefault(card["customer_id"], set()).add(card["last_four_digits"])

    validation = validate_demo_transactions(
        out_path,
        known_customer_ids=known_customer_ids,
        known_card_last4_by_customer=known_card_last4_by_customer,
    )

    fraud_count = sum(t["is_fraud"] for t in transactions)
    result = {
        "customers": len(customers),
        "cards": len(cards),
        "transactions": len(transactions),
        "fraud_count": fraud_count,
        "legitimate_count": len(transactions) - fraud_count,
        "csv_path": str(out_path),
        "validation": validation,
        "difficulty": difficulty,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic bank demo data.")
    parser.add_argument("--customers", type=int, default=DEMO_CUSTOMER_COUNT, help="Number of demo customers (20-50).")
    parser.add_argument("--transactions", type=int, default=DEMO_TRANSACTION_COUNT, help="Number of demo transactions.")
    parser.add_argument("--fraud-ratio", type=float, default=DEMO_FRAUD_RATIO, help="Approximate fraud fraction (e.g. 0.10).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--difficulty", choices=DIFFICULTY_LEVELS, default=DEFAULT_DIFFICULTY,
                        help="How much fraud and legitimate behaviour overlap (default: realistic).")
    parser.add_argument("--reset", action="store_true", help="Clear previously generated customers/cards before regenerating.")
    args = parser.parse_args()

    result = run(
        n_customers=args.customers,
        n_transactions=args.transactions,
        fraud_ratio=args.fraud_ratio,
        seed=args.seed,
        reset=args.reset,
        difficulty=args.difficulty,
    )

    v = result["validation"]
    print("=" * 60)
    print("Demo Data Generation Complete")
    print("=" * 60)
    print(f"Customers generated : {result['customers']}")
    print(f"Cards generated     : {result['cards']}")
    print(f"Difficulty          : {result['difficulty']}")
    print(f"Transactions        : {result['transactions']}")
    print(f"  Legitimate        : {result['legitimate_count']}")
    print(f"  Fraud/Suspicious  : {result['fraud_count']}")
    print(f"CSV written to      : {result['csv_path']}")
    print()
    print(v.summary())
    if v.invalid_count:
        print(f"\n{v.invalid_count} invalid row(s) — first 5 shown:")
        for row in v.invalid_rows[:5]:
            print(f"  row {row['row_index']} ({row['transaction_id']}): {', '.join(row['reasons'])}")


if __name__ == "__main__":
    main()
