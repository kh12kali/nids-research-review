"""
Data Preprocessing Pipeline for NIDS Benchmarks
Handles feature scaling, label encoding, and dataset partitioning.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder


class NIDSDataPreprocessor:
    def __init__(self, target_column: str = "Label"):
        self.target_column = target_column
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()

    def fit_transform(self, df: pd.DataFrame):
        """Preprocesses network flow data by encoding labels and scaling features."""
        # Clean infinite and NaN values common in network capture datasets
        df = df.replace([np.inf, -np.inf], np.nan).dropna()
        
        # Separate features and target label
        X = df.drop(columns=[self.target_column])
        y = df[self.target_column]

        # Encode categorical label strings (e.g., 'BENIGN', 'DDoS', 'PortScan')
        y_encoded = self.label_encoder.fit_transform(y)

        # Scale numerical flow features
        X_scaled = self.scaler.fit_transform(X)

        return X_scaled, y_encoded

    def split_data(self, X, y, test_size: float = 0.2, random_state: int = 42):
        """Splits processed data into training and evaluation sets."""
        return train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )


if __name__ == "__main__":
    print("NIDS Data Preprocessor module initialized.")
