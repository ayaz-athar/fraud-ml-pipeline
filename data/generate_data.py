"""
Synthetic Fraud Detection Dataset Generator.
Generates realistic financial transaction data with class imbalance (~1.5% fraud rate),
complex multi-modal distributions, realistic feature correlations, and noise.
"""

import os
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

def generate_fraud_dataset(
    n_samples: int = 15000,
    fraud_ratio: float = 0.018,
    random_state: int = 42,
    output_path: str = "data/raw/transactions.csv"
) -> pd.DataFrame:
    """
    Generate synthetic transactions with realistic fraud patterns.
    """
    np.random.seed(random_state)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud
    
    # 1. Transaction IDs & Timestamps
    start_date = datetime(2026, 1, 1, 0, 0, 0)
    timestamps = [start_date + timedelta(minutes=int(m)) for m in np.sort(np.random.uniform(0, 90 * 24 * 60, n_samples))]
    
    # 2. Categorical Features
    merchant_cats = ['grocery', 'electronics', 'travel', 'dining', 'crypto_gaming', 'retail', 'entertainment']
    card_types = ['visa', 'mastercard', 'amex', 'discover']
    
    # Legit transactions distribution
    legit_merchants = np.random.choice(
        merchant_cats, 
        size=n_legit, 
        p=[0.30, 0.10, 0.08, 0.25, 0.02, 0.18, 0.07]
    )
    legit_cards = np.random.choice(card_types, size=n_legit, p=[0.45, 0.35, 0.15, 0.05])
    legit_online = np.random.binomial(n=1, p=0.35, size=n_legit)
    
    # Fraud transactions distribution (higher electronics, travel, crypto_gaming, online)
    fraud_merchants = np.random.choice(
        merchant_cats, 
        size=n_fraud, 
        p=[0.05, 0.35, 0.25, 0.05, 0.20, 0.08, 0.02]
    )
    fraud_cards = np.random.choice(card_types, size=n_fraud, p=[0.40, 0.38, 0.18, 0.04])
    fraud_online = np.random.binomial(n=1, p=0.85, size=n_fraud)
    
    # 3. Numerical Features
    # Amount (log-normal)
    legit_amount = np.random.lognormal(mean=3.5, sigma=0.8, size=n_legit)
    fraud_amount = np.random.lognormal(mean=5.2, sigma=1.1, size=n_fraud)
    
    # Distance from home (km)
    legit_dist_home = np.random.exponential(scale=12.0, size=n_legit)
    fraud_dist_home = np.random.exponential(scale=120.0, size=n_fraud) + 20.0
    
    # Distance from last transaction (km)
    legit_dist_last = np.random.exponential(scale=5.0, size=n_legit)
    fraud_dist_last = np.random.exponential(scale=85.0, size=n_fraud) + 15.0
    
    # Ratio to median amount
    legit_ratio = np.clip(np.random.lognormal(mean=0.0, sigma=0.4, size=n_legit), 0.1, 15.0)
    fraud_ratio_arr = np.clip(np.random.lognormal(mean=1.5, sigma=0.9, size=n_fraud), 0.5, 50.0)
    
    # Transactions in last 24h (Velocity)
    legit_velocity = np.random.poisson(lam=2.5, size=n_legit)
    fraud_velocity = np.random.poisson(lam=8.0, size=n_fraud)
    
    # Device trust score (0.0 - 1.0)
    legit_device_score = np.clip(np.random.beta(a=8, b=2, size=n_legit), 0.01, 0.99)
    fraud_device_score = np.clip(np.random.beta(a=2, b=7, size=n_fraud), 0.01, 0.99)
    
    # 4. Construct DataFrames
    df_legit = pd.DataFrame({
        'amount': legit_amount,
        'distance_from_home': legit_dist_home,
        'distance_from_last_transaction': legit_dist_last,
        'ratio_to_median_amount': legit_ratio,
        'transactions_last_24h': legit_velocity,
        'device_trust_score': legit_device_score,
        'merchant_category': legit_merchants,
        'card_type': legit_cards,
        'is_online_order': legit_online,
        'is_fraud': 0
    })
    
    df_fraud = pd.DataFrame({
        'amount': fraud_amount,
        'distance_from_home': fraud_dist_home,
        'distance_from_last_transaction': fraud_dist_last,
        'ratio_to_median_amount': fraud_ratio_arr,
        'transactions_last_24h': fraud_velocity,
        'device_trust_score': fraud_device_score,
        'merchant_category': fraud_merchants,
        'card_type': fraud_cards,
        'is_online_order': fraud_online,
        'is_fraud': 1
    })
    
    df = pd.concat([df_legit, df_fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    
    # Add IDs and timestamps
    df.insert(0, 'transaction_id', [f"TXN_{i:07d}" for i in range(len(df))])
    df.insert(1, 'timestamp', timestamps[:len(df)])
    
    # Round numericals for realism
    df['amount'] = df['amount'].round(2)
    df['distance_from_home'] = df['distance_from_home'].round(2)
    df['distance_from_last_transaction'] = df['distance_from_last_transaction'].round(2)
    df['ratio_to_median_amount'] = df['ratio_to_median_amount'].round(2)
    df['device_trust_score'] = df['device_trust_score'].round(4)
    
    df.to_csv(output_path, index=False)
    
    fraud_pct = (df['is_fraud'].sum() / len(df)) * 100
    print(f"Generated {len(df)} transactions -> Saved to '{output_path}'")
    print(f"Total Fraud Cases: {df['is_fraud'].sum()} ({fraud_pct:.2f}%) | Legitimate: {len(df) - df['is_fraud'].sum()}")
    return df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic transaction fraud data.")
    parser.add_argument("--samples", type=int, default=15000, help="Number of records to generate")
    parser.add_argument("--fraud_ratio", type=float, default=0.018, help="Target fraud ratio (default: 0.018)")
    parser.add_argument("--output", type=str, default="data/raw/transactions.csv", help="Output CSV path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()
    
    generate_fraud_dataset(
        n_samples=args.samples,
        fraud_ratio=args.fraud_ratio,
        random_state=args.seed,
        output_path=args.output
    )
