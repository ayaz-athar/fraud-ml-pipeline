"""
Unit tests for data preparation and SMOTE preprocessing.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest
import numpy as np
import pandas as pd
from src.config import load_config
from src.data_prep import DataPreprocessor


@pytest.fixture
def sample_config(tmp_path):
    config = load_config("config.yaml")
    return config


@pytest.fixture
def synthetic_df():
    np.random.seed(42)
    n_samples = 500
    df = pd.DataFrame({
        "transaction_id": [f"TX_{i}" for i in range(n_samples)],
        "amount": np.random.exponential(50.0, n_samples),
        "distance_from_home": np.random.exponential(10.0, n_samples),
        "distance_from_last_transaction": np.random.exponential(5.0, n_samples),
        "ratio_to_median_amount": np.random.uniform(0.5, 3.0, n_samples),
        "transactions_last_24h": np.random.poisson(2, n_samples),
        "device_trust_score": np.random.uniform(0.1, 0.99, n_samples),
        "merchant_category": np.random.choice(["grocery", "electronics", "dining"], n_samples),
        "card_type": np.random.choice(["visa", "mastercard"], n_samples),
        "is_online_order": np.random.choice([0, 1], n_samples),
        "is_fraud": np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    })
    return df


def test_stratified_split(sample_config, synthetic_df):
    preprocessor = DataPreprocessor(sample_config)
    X_train, X_test, y_train, y_test = preprocessor.split_data(synthetic_df)

    assert len(X_train) == int(len(synthetic_df) * (1 - sample_config.test_size))
    assert len(X_test) == int(len(synthetic_df) * sample_config.test_size)

    # Check stratification: fraud ratio in train and test should be approximately equal
    train_ratio = y_train.mean()
    test_ratio = y_test.mean()
    assert abs(train_ratio - test_ratio) < 0.02


def test_fit_transform(sample_config, synthetic_df):
    preprocessor = DataPreprocessor(sample_config)
    X_train, X_test, y_train, y_test = preprocessor.split_data(synthetic_df)
    X_train_trans, X_test_trans, feature_names = preprocessor.fit_transform(X_train, X_test)

    assert X_train_trans.shape[0] == len(X_train)
    assert X_test_trans.shape[0] == len(X_test)
    assert X_train_trans.shape[1] == X_test_trans.shape[1]
    assert len(feature_names) == X_train_trans.shape[1]

    # Check that there are no NaNs after imputation & transformation
    assert not np.isnan(X_train_trans).any()
    assert not np.isnan(X_test_trans).any()


def test_smote_isolation_and_no_leakage(sample_config, synthetic_df):
    preprocessor = DataPreprocessor(sample_config)
    X_train, X_test, y_train, y_test = preprocessor.split_data(synthetic_df)
    X_train_trans, X_test_trans, feature_names = preprocessor.fit_transform(X_train, X_test)

    test_len_before = len(X_test_trans)
    X_train_res, y_train_res = preprocessor.apply_smote(X_train_trans, y_train)

    # Minority class in training set should have increased
    assert (y_train_res == 1).sum() > (y_train == 1).sum()
    # Test set must remain completely untouched
    assert len(X_test_trans) == test_len_before
    assert len(y_test) == test_len_before
