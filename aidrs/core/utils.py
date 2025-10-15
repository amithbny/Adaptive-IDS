import joblib
import torch
import numpy as np
import pandas as pd  # <-- add this import

def save_scaler(scaler, path):
    joblib.dump(scaler, path)

def load_scaler(path):
    return joblib.load(path)

def to_tensor(np_array):
    return torch.tensor(np_array, dtype=torch.float32)

def preprocess_row(row, feature_cols, scaler):
    # Convert to a 2D DataFrame with column names
    X_df = pd.DataFrame([row[feature_cols].to_numpy()], columns=feature_cols)
    X_scaled = scaler.transform(X_df)
    return to_tensor(X_scaled)
