"""
Unit tests for model training and artifact generation.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import os
import json
import joblib
import pytest
from src.config import load_config
from src.train import ModelTrainer


def test_model_training_and_artifacts(tmp_path):
    config = load_config("config.yaml")
    
    # Run training
    trainer = ModelTrainer(config)
    results = trainer.train()

    assert "metrics" in results
    assert "feature_importances" in results
    
    metrics = results["metrics"]
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["f1_at_default_thresh"] <= 1.0

    # Verify model artifact exists on disk
    assert os.path.exists(str(config.model_path))
    assert os.path.exists(str(config.metadata_path))
    assert os.path.exists(str(config.preprocessor_path))

    # Verify loaded model can predict
    model = joblib.load(str(config.model_path))
    assert hasattr(model, "predict_proba")

    # Verify metadata content
    with open(str(config.metadata_path), "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["model_type"] == "XGBClassifier"
    assert "evaluation_metrics" in meta
