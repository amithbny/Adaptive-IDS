# aidrs/config.py
from pathlib import Path

# Paths
DATA_DIR = Path("data")
MODEL_DIR = Path("models")
LOG_DIR = Path("logs")

TRAIN_FILE = DATA_DIR / "processed" / "train_processed.csv"
TEST_FILE = DATA_DIR / "processed" / "test_processed.csv"
DATA_FILE = DATA_DIR/"training_data"/"combined_training_data.csv"

MODEL_PATH = MODEL_DIR /"ns3_ids_model.pth"
SCALER_PATH = MODEL_DIR  / "ns3_scaler.pkl"

# Features & labels
FEATURE_COLS_PATH = MODEL_DIR / "ns3_features.json"
LABEL_COL = "label"  # should be 0=normal, 1=attack

# Detection thresholds
ATTACK_THRESHOLD = 0.7      # Higher threshold for attacks
UNCERTAIN_THRESHOLD = 0.3   # Wider uncertainty range
ADAPTATION_THRESHOLD = 50   # Number of uncertain samples before retraining