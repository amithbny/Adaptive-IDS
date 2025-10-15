# aidrs/evaluate_model.py
import json
import torch
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns

# --- Configuration ---
from aidrs.config import MODEL_DIR, DATA_DIR, FEATURE_COLS_PATH
from aidrs.agents.detection_agent import CNNDetector

def plot_confusion_matrix(cm, save_path):
    """Plots and saves the confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Attack'],
                yticklabels=['Normal', 'Attack'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📈 Confusion matrix saved to {save_path}")
    plt.close()

def load_test_data(test_file_path, feature_cols, scaler):
    """Loads and preprocesses the test data for evaluation."""
    print(f"📂 Loading test data from {test_file_path}...")

    column_names = [
        'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
        'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
        'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
        'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
        'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
        'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
        'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
        'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
        'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
        'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
    ]

    with open(test_file_path, 'r') as f:
        first_line = f.readline().strip()
        has_header = 'duration' in first_line.lower() or 'protocol_type' in first_line.lower()

    if has_header:
        print("   ✓ Test data has a header.")
        df = pd.read_csv(test_file_path, low_memory=False)
    else:
        print("   ✓ Test data does not have a header, applying column names.")
        df = pd.read_csv(test_file_path, header=None, names=column_names[:len(first_line.split(','))])

    if 'difficulty' in df.columns:
        df = df.drop('difficulty', axis=1)

    # --- FIX: Check for 'labels' and rename it to 'label' for consistency ---
    if 'labels' in df.columns and 'label' not in df.columns:
        print("   ✓ Found 'labels' column, renaming to 'label'.")
        df.rename(columns={'labels': 'label'}, inplace=True)
    
    if df['label'].dtype == 'object':
        df['label'] = df['label'].apply(lambda x: 0 if str(x).lower() == 'normal' else 1)

    categorical_cols = ['protocol_type', 'service', 'flag']
    df_encoded = pd.get_dummies(df, columns=categorical_cols)

    df_aligned = df_encoded.reindex(columns=feature_cols, fill_value=0)

    X_df = df_aligned
    y_np = df['label'].to_numpy()

    X_scaled = scaler.transform(X_df)

    print("   ✅ Test data loaded and preprocessed.")
    return X_scaled, y_np


def perform_evaluation(model, X_test, y_test, device):
    """Performs evaluation and prints metrics."""
    print("\n" + "=" * 60)
    print("📊 Starting Model Evaluation")
    print("=" * 60)
    
    model.eval()
    model.to(device)
    
    X_test_tensor = torch.FloatTensor(X_test).to(device)
    y_test_tensor = torch.FloatTensor(y_test).view(-1, 1).to(device)
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        logits = model(X_test_tensor)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_test_tensor.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        
    all_preds = np.array(all_preds).flatten()
    all_labels = np.array(all_labels).flatten()
    all_probs = np.array(all_probs).flatten()
    
    accuracy = np.mean(all_preds == all_labels) * 100
    print(f"\n🎯 Overall Accuracy: {accuracy:.4f}%")
    
    # roc_auc = roc_auc_score(all_labels, all_probs)
    # print(f"🎯 ROC-AUC Score: {roc_auc:.4f}")
    
    print("\n📋 Classification Report:")
    print(classification_report(all_labels, all_preds, target_names=['Normal', 'Attack'], digits=4))
    
    cm = confusion_matrix(all_labels, all_preds)
    print("\n🔢 Confusion Matrix:")
    print(cm)
    
    plot_path = MODEL_DIR / 'evaluation_confusion_matrix.png'
    plot_confusion_matrix(cm, plot_path)
    
    print("\n" + "="*60)
    print("🎉 Evaluation Complete!")
    print("="*60)

def main():
    """Main function to run the evaluation."""
    
    model_path = MODEL_DIR / "ns3_ids_model_best.pth"
    scaler_path = MODEL_DIR / "ns3_scaler.pkl"
    feature_cols_path = FEATURE_COLS_PATH
    
    test_file_path = DATA_DIR / "raw" / "test.csv"
    if not test_file_path.exists():
        test_file_path = DATA_DIR / "KDDTest+.txt"

    if not all([model_path.exists(), scaler_path.exists(), feature_cols_path.exists(), test_file_path.exists()]):
        print("Error: One or more required files not found.")
        print(f"  - Model: {model_path} {'(found)' if model_path.exists() else '(not found)'}")
        print(f"  - Scaler: {scaler_path} {'(found)' if scaler_path.exists() else '(not found)'}")
        print(f"  - Features: {feature_cols_path} {'(found)' if feature_cols_path.exists() else '(not found)'}")
        print(f"  - Test Data: {test_file_path} {'(found)' if test_file_path.exists() else '(not found)'}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️  Using device: {device}")
    
    checkpoint = torch.load(model_path, map_location=device)
    input_dim = checkpoint['input_dim']
    model = CNNDetector(input_dim)
    model.load_state_dict(checkpoint['state_dict'])
    print(f" Model loaded from {model_path}")
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    print(f" Scaler loaded from {scaler_path}")

    with open(feature_cols_path, 'r') as f:
        feature_cols_with_label = json.load(f)
        feature_cols = [col for col in feature_cols_with_label if col != 'label']
    print(f" Feature list loaded from {feature_cols_path}")

    X_test, y_test = load_test_data(test_file_path, feature_cols, scaler)
    perform_evaluation(model, X_test, y_test, device)

if __name__ == "__main__":
    main()