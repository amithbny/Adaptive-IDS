# aidrs/train_model.py
import json
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import pickle
import matplotlib.pyplot as plt
import seaborn as sns 

from aidrs.config import DATA_DIR, MODEL_DIR, FEATURE_COLS_PATH, LABEL_COL
from aidrs.agents.detection_agent import CNNDetector

class NSLKDDModelTrainer:
    def __init__(self):
        self.model_dir = MODEL_DIR
        self.data_dir = DATA_DIR
        self.model_dir.mkdir(exist_ok=True, parents=True)
        self.data_dir.mkdir(exist_ok=True, parents=True)
        
        # NSL-KDD column names (41 features + 1 label)
        self.column_names = [
            'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
            'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
            'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
            'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
            'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
            'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
            'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
            'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
            'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
            'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label'
        ]
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f" Using device: {self.device}")
        
    def load_nsl_kdd(self, train_file, test_file):
        """Load and preprocess NSL-KDD dataset"""
        print("📂 Loading NSL-KDD dataset...")
        
        # Try to detect if file has headers by reading first line
        with open(train_file, 'r') as f:
            first_line = f.readline().strip()
            has_train_header = 'duration' in first_line.lower() or 'protocol_type' in first_line.lower()
        
        with open(test_file, 'r') as f:
            first_line = f.readline().strip()
            has_test_header = 'duration' in first_line.lower() or 'protocol_type' in first_line.lower()
        
        # If files have headers, don't specify column names (use existing headers)
        # Otherwise, use our predefined column names
        if has_train_header and has_test_header:
            print(" Dataset has headers, using existing column names")
            train_df = pd.read_csv(
                train_file,
                low_memory=False,
                na_values=['?', 'NA', ''],
                skipinitialspace=True,
                on_bad_lines='skip'
            )
            test_df = pd.read_csv(
                test_file,
                low_memory=False,
                na_values=['?', 'NA', ''],
                skipinitialspace=True,
                on_bad_lines='skip'
            )
            # Normalize label column name (could be 'label' or 'labels')
            if 'labels' in train_df.columns:
                train_df.rename(columns={'labels': 'label'}, inplace=True)
            if 'labels' in test_df.columns:
                test_df.rename(columns={'labels': 'label'}, inplace=True)
        else:
            # Load with predefined column names
            train_df = pd.read_csv(
                train_file, 
                names=self.column_names, 
                header=0 if has_train_header else None,
                low_memory=False,
                na_values=['?', 'NA', ''],
                skipinitialspace=True,
                on_bad_lines='skip'
            )
            test_df = pd.read_csv(
                test_file, 
                names=self.column_names, 
                header=0 if has_test_header else None,
                low_memory=False,
                na_values=['?', 'NA', ''],
                skipinitialspace=True,
                on_bad_lines='skip'
            )
        
        # Convert numeric columns to appropriate types
        numeric_cols = [col for col in train_df.columns if col not in ['protocol_type', 'service', 'flag', 'label', 'labels']]
        
        for col in numeric_cols:
            if col in train_df.columns:
                train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
            if col in test_df.columns:
                test_df[col] = pd.to_numeric(test_df[col], errors='coerce')
        
        # Check for NaN values before dropping
        train_nan_count = train_df.isnull().sum().sum()
        test_nan_count = test_df.isnull().sum().sum()
        
        if train_nan_count > 0:
            print(f" Found {train_nan_count} NaN values in training data, dropping affected rows...")
            train_df = train_df.dropna()
        
        if test_nan_count > 0:
            print(f"  Found {test_nan_count} NaN values in test data, dropping affected rows...")
            test_df = test_df.dropna()
        
        print(f"Training samples: {len(train_df)}")
        print(f"Testing samples: {len(test_df)}")
        
        if len(train_df) == 0 or len(test_df) == 0:
            print("\nERROR: No data loaded! Check your dataset files.")
            print(f"   Training file: {train_file}")
            print(f"   Test file: {test_file}")
            print("\n   Expected format: CSV with either:")
            print("   - No header, 42 columns (41 features + label)")
            print("   - Header row, then data rows")
            raise ValueError("Dataset loading failed - no valid data found")
        
        return train_df, test_df

    def preprocess_data(self, train_df, test_df):
        """Preprocess NSL-KDD data with a unified feature space."""
        print("Preprocessing data...")
        
        # --- KEY CHANGE: Combine train and test sets to create a unified feature space ---
        # Store original indices to split them back later
        train_len = len(train_df)
        combined_df = pd.concat([train_df, test_df], ignore_index=True)

        # Convert labels to binary (normal=0, attack=1) on the combined dataframe
        if combined_df['label'].dtype == 'object':
            combined_df['label'] = combined_df['label'].apply(lambda x: 0 if str(x).lower() == 'normal' else 1)
            
        print(f"Label distribution (train):")
        print(f"Normal: {(combined_df.iloc[:train_len]['label']==0).sum()}")
        print(f" Attack: {(combined_df.iloc[:train_len]['label']==1).sum()}")

        # --- KEY CHANGE: Perform one-hot encoding on the *combined* data ---
        # This ensures all categorical values from both train and test are included
        categorical_cols = ['protocol_type', 'service', 'flag']
        combined_df_encoded = pd.get_dummies(combined_df, columns=categorical_cols)

        # --- KEY CHANGE: Split the data back into train and test sets ---
        train_df_encoded = combined_df_encoded.iloc[:train_len]
        test_df_encoded = combined_df_encoded.iloc[train_len:]
        
        # Now, both dataframes have the exact same columns in the same order.

        # Separate features and labels
        X_train = train_df_encoded.drop('label', axis=1)
        y_train = train_df_encoded['label']
        X_test = test_df_encoded.drop('label', axis=1)
        y_test = test_df_encoded['label']
        
        # Ensure column order is identical (it should be, but this is a safeguard)
        X_test = X_test[X_train.columns]
        
        # Save the complete feature columns for later use in detection
        feature_cols = X_train.columns.tolist()
        with open(FEATURE_COLS_PATH, 'w') as f:
            json.dump(feature_cols, f)
        print(f"   ✅ Saved {len(feature_cols)} feature columns to {FEATURE_COLS_PATH}")
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Save scaler
        scaler_path = self.model_dir / "ns3_scaler.pkl"
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)
        print(f"   ✅ Saved scaler to {scaler_path}")
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values, feature_cols
    
    def create_data_loaders(self, X_train, X_test, y_train, y_test, batch_size=256):
        """Create PyTorch data loaders"""
        # Convert to tensors
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.FloatTensor(y_train).view(-1, 1)
        X_test_tensor = torch.FloatTensor(X_test)
        y_test_tensor = torch.FloatTensor(y_test).view(-1, 1)
        
        # Create datasets
        train_dataset = torch.utils.data.TensorDataset(X_train_tensor, y_train_tensor)
        test_dataset = torch.utils.data.TensorDataset(X_test_tensor, y_test_tensor)
        
        # Create data loaders
        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=batch_size, shuffle=True, num_workers=0
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        
        return train_loader, test_loader
    
    def train_model(self, train_loader, test_loader, input_dim, epochs=50, lr=1e-3):
        """Train the CNN detector model"""
        print(f"\nTraining CNN Detector (Input dim: {input_dim})...")
        
        # Initialize model
        model = CNNDetector(
            input_dim=input_dim,
            num_filters=32,
            kernel_size=3,
            dropout_rate=0.5
        ).to(self.device)
        
        # Loss and optimizer
        criterion = nn.BCEWithLogitsLoss()
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=5
        )
        
        # Training history
        history = {
            'train_loss': [],
            'test_loss': [],
            'train_acc': [],
            'test_acc': []
        }
        
        best_test_loss = float('inf')
        patience_counter = 0
        early_stop_patience = 10
        
        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                optimizer.zero_grad()
                logits = model(X_batch)
                loss = criterion(logits, y_batch)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                preds = (torch.sigmoid(logits) > 0.5).float()
                train_correct += (preds == y_batch).sum().item()
                train_total += y_batch.size(0)
            
            # Evaluation phase
            model.eval()
            test_loss = 0.0
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch = X_batch.to(self.device)
                    y_batch = y_batch.to(self.device)
                    
                    logits = model(X_batch)
                    loss = criterion(logits, y_batch)
                    
                    test_loss += loss.item()
                    preds = (torch.sigmoid(logits) > 0.5).float()
                    test_correct += (preds == y_batch).sum().item()
                    test_total += y_batch.size(0)
            
            # Calculate metrics
            avg_train_loss = train_loss / len(train_loader)
            avg_test_loss = test_loss / len(test_loader)
            train_acc = 100 * train_correct / train_total
            test_acc = 100 * test_correct / test_total
            
            history['train_loss'].append(avg_train_loss)
            history['test_loss'].append(avg_test_loss)
            history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            
            # Get current learning rate
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"Epoch {epoch+1}/{epochs} | "
                  f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                  f"Test Loss: {avg_test_loss:.4f} | Test Acc: {test_acc:.2f}% | "
                  f"LR: {current_lr:.6f}")
            
            # Learning rate scheduling
            old_lr = current_lr
            scheduler.step(avg_test_loss)
            new_lr = optimizer.param_groups[0]['lr']
            if new_lr != old_lr:
                print(f"Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
            
            # Early stopping
            if avg_test_loss < best_test_loss:
                best_test_loss = avg_test_loss
                patience_counter = 0
                # Save best model
                self.save_model(model, input_dim, 'best')
            else:
                patience_counter += 1
                if patience_counter >= early_stop_patience:
                    print(f"⏹️  Early stopping at epoch {epoch+1}")
                    break
        
        return model, history
    
    def save_model(self, model, input_dim, suffix=''):
        """Save model checkpoint"""
        checkpoint = {
            'state_dict': model.state_dict(),
            'input_dim': input_dim
        }
        
        filename = f"ns3_ids_model{'_' + suffix if suffix else ''}.pth"
        model_path = self.model_dir / filename
        
        torch.save(checkpoint, model_path)
        print(f"💾 Model saved to {model_path}")
    
    def evaluate_model(self, model, test_loader):
        """Detailed model evaluation"""
        print("\n📊 Evaluating model on test set...")
        
        model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = X_batch.to(self.device)
                logits = model(X_batch)
                probs = torch.sigmoid(logits)
                preds = (probs > 0.5).float()
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y_batch.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds).flatten()
        all_labels = np.array(all_labels).flatten()
        all_probs = np.array(all_probs).flatten()
        
        # Classification report
        print("\n📋 Classification Report:")
        print(classification_report(
            all_labels, all_preds,
            target_names=['Normal', 'Attack'],
            digits=4
        ))
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_preds)
        print("\n🔢 Confusion Matrix:")
        print(cm)
        
        # ROC-AUC
        roc_auc = roc_auc_score(all_labels, all_probs)
        print(f"\n🎯 ROC-AUC Score: {roc_auc:.4f}")
        
        # Plot confusion matrix
        self.plot_confusion_matrix(cm)
        
        return {
            'predictions': all_preds,
            'labels': all_labels,
            'probabilities': all_probs,
            'roc_auc': roc_auc
        }
    
    def plot_confusion_matrix(self, cm):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'Attack'],
                    yticklabels=['Normal', 'Attack'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plot_path = self.model_dir / 'confusion_matrix.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Confusion matrix saved to {plot_path}")
        plt.close()
    
    def plot_training_history(self, history):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(history['train_loss'], label='Train Loss')
        ax1.plot(history['test_loss'], label='Test Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training and Test Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(history['train_acc'], label='Train Accuracy')
        ax2.plot(history['test_acc'], label='Test Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title('Training and Test Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plot_path = self.model_dir / 'training_history.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 Training history saved to {plot_path}")
        plt.close()


def main():
    """Main training pipeline"""
    print("=" * 60)
    print("🚀 NSL-KDD Intrusion Detection Model Training")
    print("=" * 60)
    
    # Initialize trainer
    trainer = NSLKDDModelTrainer()
    
    # Define dataset paths (adjust these to your actual file paths)
    train_file = DATA_DIR / "raw" / "train.csv"
    test_file = DATA_DIR / "raw" / "test.csv"
    
    # Fallback to other common naming conventions
    if not train_file.exists():
        train_file = DATA_DIR / "KDDTrain+.txt"
    if not test_file.exists():
        test_file = DATA_DIR / "KDDTest+.txt"
    
    # Check if files exist
    if not train_file.exists() or not test_file.exists():
        print(f"\n Error: NSL-KDD dataset files not found!")
        print(f"   Expected training file: {train_file}")
        print(f"   Expected test file: {test_file}")
        print(f"\n Please download NSL-KDD dataset from:")
        print(f"   https://www.unb.ca/cic/datasets/nsl.html")
        return
    
    # Print file info for debugging
    print(f"\n📄 File Information:")
    print(f"   Training file: {train_file} ({train_file.stat().st_size / 1024 / 1024:.2f} MB)")
    print(f"   Test file: {test_file} ({test_file.stat().st_size / 1024 / 1024:.2f} MB)")
    
    # Show first few lines of training file
    print(f"\n🔍 First 3 lines of training file:")
    with open(train_file, 'r') as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            print(f"   Line {i+1}: {line[:100]}...")
    
    try:
        # Load data
        train_df, test_df = trainer.load_nsl_kdd(train_file, test_file)
        
        # Preprocess
        X_train, X_test, y_train, y_test, feature_cols = trainer.preprocess_data(
            train_df, test_df
        )
        
        # Create data loaders
        train_loader, test_loader = trainer.create_data_loaders(
            X_train, X_test, y_train, y_test, batch_size=256
        )
        
        # Train model
        input_dim = X_train.shape[1]
        model, history = trainer.train_model(
            train_loader, test_loader, input_dim, epochs=50, lr=1e-3
        )
        
        # Plot training history
        trainer.plot_training_history(history)
        
        # Load best model for final evaluation
        best_model_path = MODEL_DIR / "ns3_ids_model_best.pth"
        checkpoint = torch.load(best_model_path, map_location=trainer.device, weights_only=True)
        model = CNNDetector(input_dim).to(trainer.device)
        model.load_state_dict(checkpoint['state_dict'])
        
        # Final evaluation
        results = trainer.evaluate_model(model, test_loader)
        
        # Save final model (rename best to standard name)
        final_model_path = MODEL_DIR / "ns3_ids_model.pth"
        checkpoint = torch.load(best_model_path, map_location=trainer.device, weights_only=True)
        torch.save(checkpoint, final_model_path)
        print(f"\n✅ Final model saved to {final_model_path}")
        
        print("\n" + "=" * 60)
        print("🎉 Training complete!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == "__main__":
    main()