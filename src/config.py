"""
Configuration Loader and Validator.
Parses config.yaml and provides typed access and path resolution.
"""

import os
from pathlib import Path
from typing import Any, Dict, List
import yaml

class Config:
    """Configuration manager for ML pipeline."""
    
    def __init__(self, config_dict: Dict[str, Any], base_dir: Path):
        self._raw = config_dict
        self.base_dir = base_dir
        
        # Paths
        paths = config_dict.get("paths", {})
        self.raw_data_path = self._resolve_path(paths.get("raw_data_path", "data/raw/transactions.csv"))
        self.processed_train_data_path = self._resolve_path(paths.get("processed_train_data_path", "data/processed/train_features.csv"))
        self.processed_test_data_path = self._resolve_path(paths.get("processed_test_data_path", "data/processed/test_features.csv"))
        self.model_dir = self._resolve_path(paths.get("model_dir", "models"))
        self.model_path = self._resolve_path(paths.get("model_path", "models/xgb_fraud_model.joblib"))
        self.preprocessor_path = self._resolve_path(paths.get("preprocessor_path", "models/preprocessor.joblib"))
        self.metadata_path = self._resolve_path(paths.get("metadata_path", "models/model_metadata.json"))
        self.monitoring_report_dir = self._resolve_path(paths.get("monitoring_report_dir", "monitoring/reports"))
        
        # Dataset
        dataset = config_dict.get("dataset", {})
        self.target_col: str = dataset.get("target_col", "is_fraud")
        self.id_col: str = dataset.get("id_col", "transaction_id")
        self.test_size: float = float(dataset.get("test_size", 0.2))
        self.random_state: int = int(dataset.get("random_state", 42))
        self.stratify: bool = bool(dataset.get("stratify", True))
        self.numerical_features: List[str] = dataset.get("numerical_features", [])
        self.categorical_features: List[str] = dataset.get("categorical_features", [])
        
        # SMOTE
        smote = config_dict.get("smote", {})
        self.smote_enabled: bool = bool(smote.get("enabled", True))
        self.smote_sampling_strategy: float = float(smote.get("sampling_strategy", 0.25))
        self.smote_k_neighbors: int = int(smote.get("k_neighbors", 5))
        self.smote_random_state: int = int(smote.get("random_state", 42))
        
        # XGBoost
        self.xgboost_params: Dict[str, Any] = config_dict.get("xgboost", {})
        
        # Inference
        inference = config_dict.get("inference", {})
        self.default_threshold: float = float(inference.get("default_threshold", 0.5))
        self.risk_tiers: Dict[str, float] = inference.get("risk_tiers", {"low_max": 0.3, "medium_max": 0.7})
        
        # Monitoring
        self.monitoring_params: Dict[str, Any] = config_dict.get("monitoring", {})

        # Alerts
        alerts = config_dict.get("alerts", {})
        self.alert_params: Dict[str, Any] = alerts
        self.alert_log_path = self._resolve_path(alerts.get("log_path", "monitoring/alerts.log"))
        self.alert_webhook_url: str = os.getenv("ALERT_WEBHOOK_URL") or alerts.get("webhook_url")
        self.alert_thresholds: Dict[str, float] = alerts.get("thresholds", {
            "min_f1_score": 0.92,
            "min_recall": 0.90,
            "min_precision": 0.85,
            "min_roc_auc": 0.95,
            "max_feature_psi": 0.25,
            "max_dataset_drift_share": 0.33,
            "max_missing_rate_pct": 5.0
        })
        
    def _resolve_path(self, relative_or_absolute: str) -> Path:
        p = Path(relative_or_absolute)
        if p.is_absolute():
            return p
        return (self.base_dir / p).resolve()

    def get_all_feature_cols(self) -> List[str]:
        return self.numerical_features + self.categorical_features

    def as_dict(self) -> Dict[str, Any]:
        return self._raw


def load_config(config_path: str = "config.yaml") -> Config:
    """Load configuration from a YAML file."""
    path_obj = Path(config_path).resolve()
    if not path_obj.exists():
        candidates = [
            Path.cwd() / "config.yaml",
            Path(__file__).resolve().parent.parent / "config.yaml",
            Path("/var/task/config.yaml"),
            Path("/vercel/path0/config.yaml")
        ]
        found = False
        for cand in candidates:
            if cand.exists():
                path_obj = cand
                found = True
                break
        if not found:
            raise FileNotFoundError(f"Configuration file not found at: {config_path}")
            
    base_dir = path_obj.parent
    with open(path_obj, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        
    return Config(data, base_dir)
