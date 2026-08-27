"""
Model Training Pipeline for Fraud Detection with XGBoost.
Executes data preprocessing with SMOTE, model training with early stopping,
evaluation, feature importance extraction, and artifact persistence to models/.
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
from datetime import datetime
from typing import Dict, Any, Optional
import numpy as np
import xgboost as xgb
import joblib

from src.config import Config, load_config
from src.data_prep import DataPreprocessor
from src.evaluate import evaluate_model, print_evaluation_summary


class ModelTrainer:
    """
    Orchestrates end-to-end model training, evaluation, and artifact serialization.
    """

    def __init__(self, config: Config):
        self.config = config
        self.model: Optional[xgb.XGBClassifier] = None

    def build_model(self) -> xgb.XGBClassifier:
        """Initialize XGBClassifier with config hyperparameters."""
        params = self.config.xgboost_params.copy()
        
        # Extract early_stopping_rounds if present
        early_stopping_rounds = params.pop("early_stopping_rounds", 25)

        clf = xgb.XGBClassifier(
            **params,
            early_stopping_rounds=early_stopping_rounds
        )
        return clf

    def train(self) -> Dict[str, Any]:
        """
        Execute full data prep, train XGBoost model, evaluate on test set, and save artifacts.
        """
        print("\n" + "=" * 60)
        print("           STARTING FRAUD DETECTION TRAINING PIPELINE           ")
        print("=" * 60)

        # 1. Data Prep and SMOTE Oversampling
        preprocessor = DataPreprocessor(self.config)
        X_train_res, y_train_res, X_test_trans, y_test, feature_names = preprocessor.run()

        # 2. Build and Train Model
        print(f"\n[Training] Instantiating XGBoost Classifier with hyperparameters:")
        for k, v in self.config.xgboost_params.items():
            print(f"  - {k}: {v}")

        self.model = self.build_model()
        
        print("\n[Training] Fitting XGBoost on SMOTE-balanced training data...")
        self.model.fit(
            X_train_res,
            y_train_res,
            eval_set=[(X_train_res, y_train_res), (X_test_trans, y_test)],
            verbose=False
        )
        print(f"[Training] Model training completed. Best iteration: {self.model.best_iteration}")

        # 3. Model Evaluation on Test Set
        y_test_probs = self.model.predict_proba(X_test_trans)[:, 1]
        metrics = evaluate_model(
            y_true=y_test.values,
            y_probs=y_test_probs,
            threshold=self.config.default_threshold
        )
        print_evaluation_summary(metrics)

        # 4. Feature Importance Extraction
        feature_importances = {}
        if hasattr(self.model, "feature_importances_"):
            for name, score in zip(feature_names, self.model.feature_importances_):
                feature_importances[name] = float(score)
            # Sort descending
            feature_importances = dict(sorted(feature_importances.items(), key=lambda item: item[1], reverse=True))

        print("\nTop 5 Most Important Features (Gain):")
        for i, (feat, score) in enumerate(list(feature_importances.items())[:5], 1):
            print(f"  {i}. {feat:<30}: {score:.4f}")

        # 5. Save Model and Metadata Artifacts
        self.save_artifacts(metrics, feature_names, feature_importances, len(y_train_res), len(y_test))

        return {
            "metrics": metrics,
            "feature_importances": feature_importances,
            "best_iteration": self.model.best_iteration
        }

    def save_artifacts(
        self,
        metrics: Dict[str, Any],
        feature_names: list,
        feature_importances: dict,
        train_samples: int,
        test_samples: int
    ):
        """Save model (.joblib) and comprehensive metadata (.json) to models/ directory."""
        os.makedirs(str(self.config.model_dir), exist_ok=True)
        
        # Save model
        joblib.dump(self.model, str(self.config.model_path))
        print(f"\n[Artifacts] Model serialized to: '{self.config.model_path}'")

        # Save metadata
        metadata = {
            "created_at": datetime.now().isoformat(),
            "model_type": "XGBClassifier",
            "smote_applied": self.config.smote_enabled,
            "smote_strategy": self.config.smote_sampling_strategy,
            "train_samples_after_smote": train_samples,
            "test_samples": test_samples,
            "feature_names": feature_names,
            "feature_importances": feature_importances,
            "hyperparameters": self.config.xgboost_params,
            "evaluation_metrics": metrics
        }

        with open(str(self.config.metadata_path), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"[Artifacts] Model metadata saved to: '{self.config.metadata_path}'")


def run_training(config_path: str = "config.yaml"):
    config = load_config(config_path)
    trainer = ModelTrainer(config)
    return trainer.train()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train XGBoost fraud detection model.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    run_training(args.config)
