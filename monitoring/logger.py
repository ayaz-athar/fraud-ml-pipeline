"""
Inference Logger for Drift Analysis.
Persists every prediction request (inputs, outputs, latency, timestamps)
to SQLite database and appends to CSV for downstream monitoring.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import sqlite3
import threading
from typing import Dict, Any, List
import pandas as pd

IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("AWS_LAMBDA_FUNCTION_NAME"))
if IS_VERCEL:
    DB_PATH = Path("/tmp/prediction_logs.db")
    CSV_PATH = Path("/tmp/logs.csv")
else:
    DB_PATH = PROJECT_ROOT / "monitoring" / "prediction_logs.db"
    CSV_PATH = PROJECT_ROOT / "monitoring" / "logs.csv"

_lock = threading.Lock()


def init_db(db_path: Path = DB_PATH):
    """Initialize SQLite database and create logs table if not exists."""
    try:
        os.makedirs(db_path.parent, exist_ok=True)
    except Exception:
        pass
    with _lock:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS prediction_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                amount REAL,
                distance_from_home REAL,
                distance_from_last_transaction REAL,
                ratio_to_median_amount REAL,
                transactions_last_24h INTEGER,
                device_trust_score REAL,
                merchant_category TEXT,
                card_type TEXT,
                is_online_order INTEGER,
                fraud_probability REAL,
                is_fraud INTEGER,
                decision TEXT,
                risk_tier TEXT,
                latency_ms REAL
            )
        """)
        conn.commit()
        conn.close()


def log_prediction(
    request_id: str,
    timestamp: str,
    inputs: Dict[str, Any],
    outputs: Dict[str, Any],
    latency_ms: float,
    db_path: Path = DB_PATH,
    csv_path: Path = CSV_PATH
):
    """
    Log a single prediction event to SQLite and CSV.
    """
    record = {
        "request_id": request_id,
        "timestamp": timestamp,
        "amount": inputs.get("amount"),
        "distance_from_home": inputs.get("distance_from_home"),
        "distance_from_last_transaction": inputs.get("distance_from_last_transaction"),
        "ratio_to_median_amount": inputs.get("ratio_to_median_amount"),
        "transactions_last_24h": inputs.get("transactions_last_24h"),
        "device_trust_score": inputs.get("device_trust_score"),
        "merchant_category": inputs.get("merchant_category"),
        "card_type": inputs.get("card_type"),
        "is_online_order": inputs.get("is_online_order"),
        "fraud_probability": outputs.get("fraud_probability"),
        "is_fraud": outputs.get("is_fraud"),
        "decision": outputs.get("decision"),
        "risk_tier": outputs.get("risk_tier"),
        "latency_ms": round(latency_ms, 2)
    }

    with _lock:
        # 1. Insert into SQLite
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO prediction_logs (
                request_id, timestamp, amount, distance_from_home,
                distance_from_last_transaction, ratio_to_median_amount,
                transactions_last_24h, device_trust_score, merchant_category,
                card_type, is_online_order, fraud_probability, is_fraud,
                decision, risk_tier, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            record["request_id"],
            record["timestamp"],
            record["amount"],
            record["distance_from_home"],
            record["distance_from_last_transaction"],
            record["ratio_to_median_amount"],
            record["transactions_last_24h"],
            record["device_trust_score"],
            record["merchant_category"],
            record["card_type"],
            record["is_online_order"],
            record["fraud_probability"],
            record["is_fraud"],
            record["decision"],
            record["risk_tier"],
            record["latency_ms"]
        ))
        conn.commit()
        conn.close()

        # 2. Append to CSV
        df_row = pd.DataFrame([record])
        file_exists = os.path.isfile(str(csv_path))
        df_row.to_csv(str(csv_path), mode="a", index=False, header=not file_exists)


def get_logs_dataframe(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Retrieve logged predictions as a pandas DataFrame."""
    if not os.path.exists(str(db_path)):
        return pd.DataFrame()
    with _lock:
        conn = sqlite3.connect(str(db_path))
        df = pd.read_sql_query("SELECT * FROM prediction_logs", conn)
        conn.close()
    return df
