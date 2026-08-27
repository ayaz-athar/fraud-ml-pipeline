"""
Data Preparation and Preprocessing Pipeline with SMOTE.
Handles dataset ingestion, cleaning, stratified splitting, feature transformation,
and training set oversampling using SMOTE to combat class imbalance without leakage.
"""

import os
import sys
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import argparse
from typing import Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import joblib

from src.config import Config, load_config


class DataPreprocessor:
    """
    Modular preprocessing pipeline that encapsulates feature transformations
    and leakage-free SMOTE resamplers.
    """

    def __init__(self, config: Config):
        self.config = config
        self.pipeline: Optional[ColumnTransformer] = None
        self.feature_names_out: List[str] = []

    def build_transformer(self) -> ColumnTransformer:
        """
        Build scikit-learn ColumnTransformer for numerical scaling and categorical encoding.
        """
        num_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])

        cat_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])

        transformer = ColumnTransformer(
            transformers=[
                ('num', num_pipeline, self.config.numerical_features),
                ('cat', cat_pipeline, self.config.categorical_features)
            ],
            remainder='drop'
        )
        return transformer

    def load_data(self, path: Optional[str] = None) -> pd.DataFrame:
        """Load data from CSV path."""
        target_path = path or str(self.config.raw_data_path)
        if not os.path.exists(target_path):
            raise FileNotFoundError(f"Dataset not found at: {target_path}. Run generate_data.py first.")
        df = pd.read_csv(target_path)
        print(f"[Data Prep] Loaded {len(df)} records from '{target_path}'.")
        return df

    def split_data(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Perform stratified train-test split.
        """
        target_col = self.config.target_col
        feature_cols = self.config.get_all_feature_cols()

        missing_cols = [col for col in feature_cols + [target_col] if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns in dataset: {missing_cols}")

        X = df[feature_cols]
        y = df[target_col]

        stratify_y = y if self.config.stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=stratify_y
        )

        train_fraud_count = int(y_train.sum())
        test_fraud_count = int(y_test.sum())
        print(f"[Data Prep] Train split: {len(X_train)} samples ({train_fraud_count} fraud, {train_fraud_count/len(y_train)*100:.2f}%)")
        print(f"[Data Prep] Test split:  {len(X_test)} samples ({test_fraud_count} fraud, {test_fraud_count/len(y_test)*100:.2f}%)")

        return X_train, X_test, y_train, y_test

    def fit_transform(
        self, X_train: pd.DataFrame, X_test: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Fit ColumnTransformer on X_train only and transform both X_train and X_test.
        """
        self.pipeline = self.build_transformer()
        X_train_transformed = self.pipeline.fit_transform(X_train)
        X_test_transformed = self.pipeline.transform(X_test)

        # Extract generated feature names
        num_cols = self.config.numerical_features
        cat_encoder = self.pipeline.named_transformers_['cat'].named_steps['encoder']
        cat_cols = list(cat_encoder.get_feature_names_out(self.config.categorical_features))
        self.feature_names_out = num_cols + cat_cols

        return X_train_transformed, X_test_transformed, self.feature_names_out

    def apply_smote(
        self, X_train: np.ndarray, y_train: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply SMOTE to oversample minority class on the training set ONLY.
        """
        if not self.config.smote_enabled:
            print("[Data Prep] SMOTE is disabled in configuration. Skipping oversampling.")
            return X_train, y_train.values

        print(f"[Data Prep] Applying SMOTE (strategy={self.config.smote_sampling_strategy}, k_neighbors={self.config.smote_k_neighbors})...")
        smote = SMOTE(
            sampling_strategy=self.config.smote_sampling_strategy,
            k_neighbors=self.config.smote_k_neighbors,
            random_state=self.config.smote_random_state
        )

        X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

        fraud_before = int((y_train == 1).sum())
        legit_before = int((y_train == 0).sum())
        fraud_after = int((y_resampled == 1).sum())
        legit_after = int((y_resampled == 0).sum())

        print(f"[Data Prep] Before SMOTE: Legit={legit_before}, Fraud={fraud_before} (Ratio: {fraud_before/legit_before:.4f})")
        print(f"[Data Prep] After SMOTE:  Legit={legit_after}, Fraud={fraud_after} (Ratio: {fraud_after/legit_after:.4f})")

        return X_resampled, y_resampled

    def save_artifacts(self, output_path: Optional[str] = None):
        """Save fitted preprocessor pipeline to disk."""
        if self.pipeline is None:
            raise RuntimeError("Cannot save preprocessor before fitting.")
        save_path = output_path or str(self.config.preprocessor_path)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump({
            'pipeline': self.pipeline,
            'feature_names': self.feature_names_out,
            'numerical_features': self.config.numerical_features,
            'categorical_features': self.config.categorical_features
        }, save_path)
        print(f"[Data Prep] Saved preprocessor artifact to '{save_path}'.")

    def run(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series, List[str]]:
        """
        Execute full data preparation pipeline.
        """
        df = self.load_data()
        X_train, X_test, y_train, y_test = self.split_data(df)
        X_train_trans, X_test_trans, feature_names = self.fit_transform(X_train, X_test)
        X_train_res, y_train_res = self.apply_smote(X_train_trans, y_train)
        
        # Save preprocessor
        self.save_artifacts()

        # Save processed feature datasets for auditing/reproducibility
        os.makedirs(os.path.dirname(str(self.config.processed_train_data_path)), exist_ok=True)
        df_train_proc = pd.DataFrame(X_train_res, columns=feature_names)
        df_train_proc[self.config.target_col] = y_train_res
        df_train_proc.to_csv(self.config.processed_train_data_path, index=False)

        df_test_proc = pd.DataFrame(X_test_trans, columns=feature_names)
        df_test_proc[self.config.target_col] = y_test.values
        df_test_proc.to_csv(self.config.processed_test_data_path, index=False)
        print(f"[Data Prep] Exported processed datasets to '{self.config.processed_train_data_path}' and '{self.config.processed_test_data_path}'.")

        return X_train_res, y_train_res, X_test_trans, y_test, feature_names


def prepare_data(config_path: str = "config.yaml"):
    config = load_config(config_path)
    preprocessor = DataPreprocessor(config)
    return preprocessor.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare and preprocess fraud detection dataset with SMOTE.")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    prepare_data(args.config)
