"""
Inference and Prediction Engine for Fraud Detection.
Loads pre-trained model and preprocessor artifacts from models/ directory
to generate real-time single-sample or batch inference with risk scoring.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import argparse
from typing import Dict, Any, Union, List, Optional
import numpy as np
import pandas as pd
import joblib

from src.config import Config, load_config


class FraudPredictor:
    """
    Production-ready inference service for scoring transaction fraud risk.
    """

    def __init__(self, config: Optional[Config] = None, config_path: str = "config.yaml"):
        self.config = config or load_config(config_path)
        self.model = None
        self.preprocessor_artifact = None
        self.pipeline = None
        self.feature_names = []
        self._load_artifacts()

    def _load_artifacts(self):
        """Load fitted ColumnTransformer and XGBoost model from disk."""
        model_path = str(self.config.model_path)
        preproc_path = str(self.config.preprocessor_path)

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Trained model not found at '{model_path}'. Run src/train.py first.")
        if not os.path.exists(preproc_path):
            raise FileNotFoundError(f"Preprocessor not found at '{preproc_path}'. Run src/train.py first.")

        self.model = joblib.load(model_path)
        self.preprocessor_artifact = joblib.load(preproc_path)
        self.pipeline = self.preprocessor_artifact['pipeline']
        self.feature_names = self.preprocessor_artifact['feature_names']
        print(f"[Inference] Loaded model and preprocessor artifacts successfully.")

    def _assign_risk_tier(self, prob: float) -> str:
        """Assign risk tier based on calibrated thresholds."""
        low_max = self.config.risk_tiers.get("low_max", 0.30)
        med_max = self.config.risk_tiers.get("medium_max", 0.70)

        if prob < low_max:
            return "LOW"
        elif prob < med_max:
            return "MEDIUM"
        return "HIGH"

    def predict_single(
        self,
        transaction: Dict[str, Any],
        threshold: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Score a single transaction dictionary.
        """
        thresh = threshold if threshold is not None else self.config.default_threshold
        df_single = pd.DataFrame([transaction])
        
        # Transform features
        X_trans = self.pipeline.transform(df_single)
        
        # Predict probability
        prob = float(self.model.predict_proba(X_trans)[0, 1])
        is_fraud = int(prob >= thresh)
        risk_tier = self._assign_risk_tier(prob)

        result = {
            "fraud_probability": round(prob, 4),
            "is_fraud": is_fraud,
            "decision": "FRAUD_ALERT" if is_fraud else "APPROVED",
            "risk_tier": risk_tier,
            "threshold_applied": thresh
        }
        return result

    def predict_batch(
        self,
        df: pd.DataFrame,
        threshold: Optional[float] = None
    ) -> pd.DataFrame:
        """
        Score a batch DataFrame and return copy with predictions appended.
        """
        thresh = threshold if threshold is not None else self.config.default_threshold
        df_out = df.copy()

        # Transform features
        X_trans = self.pipeline.transform(df)
        
        # Probabilities
        probs = self.model.predict_proba(X_trans)[:, 1]
        preds = (probs >= thresh).astype(int)
        
        df_out["fraud_probability"] = np.round(probs, 4)
        df_out["is_fraud_prediction"] = preds
        df_out["decision"] = np.where(preds == 1, "FRAUD_ALERT", "APPROVED")
        df_out["risk_tier"] = [self._assign_risk_tier(p) for p in probs]

        return df_out

    def predict_from_csv(
        self,
        input_csv: str,
        output_csv: Optional[str] = None,
        threshold: Optional[float] = None
    ) -> pd.DataFrame:
        """Read CSV, score transactions, and optionally save results to disk."""
        if not os.path.exists(input_csv):
            raise FileNotFoundError(f"Input CSV not found: '{input_csv}'")

        df = pd.read_csv(input_csv)
        results = self.predict_batch(df, threshold=threshold)

        if output_csv:
            os.makedirs(os.path.dirname(os.path.abspath(output_csv)), exist_ok=True)
            results.to_csv(output_csv, index=False)
            print(f"[Inference] Predictions saved to: '{output_csv}'")

        return results


def main():
    parser = argparse.ArgumentParser(description="Generate predictions using trained fraud model.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--data", type=str, default=None, help="Path to input CSV for batch prediction")
    parser.add_argument("--output", type=str, default=None, help="Path to output CSV for batch prediction results")
    parser.add_argument("--threshold", type=float, default=None, help="Custom classification threshold override")
    parser.add_argument("--sample", type=str, default=None, help="JSON string representing a single transaction")
    args = parser.parse_args()

    predictor = FraudPredictor(config_path=args.config)

    if args.sample:
        sample_dict = json.loads(args.sample)
        result = predictor.predict_single(sample_dict, threshold=args.threshold)
        print("\nSingle Transaction Scoring Result:")
        print(json.dumps(result, indent=2))
    elif args.data:
        out_path = args.output or "data/processed/batch_predictions.csv"
        results_df = predictor.predict_from_csv(args.data, output_csv=out_path, threshold=args.threshold)
        
        fraud_count = int((results_df["is_fraud_prediction"] == 1).sum())
        total = len(results_df)
        print(f"\nBatch Scoring Summary:")
        print(f"  Total Scored:       {total}")
        print(f"  Flagged as Fraud:   {fraud_count} ({fraud_count/total*100:.2f}%)")
        print(f"  Approved:           {total - fraud_count}")
        print(f"  High Risk Cases:    {int((results_df['risk_tier'] == 'HIGH').sum())}")
        print(f"  Medium Risk Cases:  {int((results_df['risk_tier'] == 'MEDIUM').sum())}")
        print(f"  Low Risk Cases:     {int((results_df['risk_tier'] == 'LOW').sum())}")
    else:
        # Run demonstration on sample legitimate and fraudulent transactions
        print("\n--- Demonstration: Testing on Sample High-Risk vs Low-Risk Transactions ---")
        
        legit_sample = {
            "amount": 42.50,
            "distance_from_home": 3.2,
            "distance_from_last_transaction": 1.1,
            "ratio_to_median_amount": 0.95,
            "transactions_last_24h": 2,
            "device_trust_score": 0.92,
            "merchant_category": "grocery",
            "card_type": "visa",
            "is_online_order": 0
        }
        
        fraud_sample = {
            "amount": 1450.00,
            "distance_from_home": 380.0,
            "distance_from_last_transaction": 210.5,
            "ratio_to_median_amount": 12.5,
            "transactions_last_24h": 9,
            "device_trust_score": 0.08,
            "merchant_category": "electronics",
            "card_type": "mastercard",
            "is_online_order": 1
        }

        print("\nSample 1 (Typical Grocery In-Store Transaction):")
        print(json.dumps(predictor.predict_single(legit_sample), indent=2))

        print("\nSample 2 (High-Amount Electronics Foreign Online Transaction):")
        print(json.dumps(predictor.predict_single(fraud_sample), indent=2))


if __name__ == "__main__":
    main()
