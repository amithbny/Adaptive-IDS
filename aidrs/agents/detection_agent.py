import json
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import random
from aidrs.config import ATTACK_THRESHOLD, UNCERTAIN_THRESHOLD, FEATURE_COLS_PATH, LABEL_COL, LOG_DIR
from aidrs.core.utils import to_tensor, load_scaler

class CNNDetector(nn.Module):
    def __init__(self, input_dim, num_filters=32, kernel_size=3, dropout_rate=0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(1, num_filters, kernel_size, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.input_fc = (input_dim // 2) * num_filters #Calculates the flattened size after pooling
        
        # Enhanced architecture with heavy regularization
        self.fc1 = nn.Linear(self.input_fc, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.dropout1 = nn.Dropout(dropout_rate)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.dropout2 = nn.Dropout(dropout_rate)
        
        self.fc3 = nn.Linear(64, 32)
        self.bn3 = nn.BatchNorm1d(32)
        self.dropout3 = nn.Dropout(dropout_rate) 
        
        self.fc4 = nn.Linear(32, 1)
        
    def forward(self, x): #(batch, channels, features)
        x = x.unsqueeze(1)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.dropout2(x)
        
        x = self.fc3(x)
        x = self.bn3(x)
        x = self.relu(x)
        x = self.dropout3(x)
        
        x = self.fc4(x)
        return x

class DetectionAgent:
    def __init__(self, model_path, scaler_path, response_callback=None, device=None, replay_size=500):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        with open(FEATURE_COLS_PATH, "r") as f:
            self.feature_cols = json.load(f)
            
        print(f"Loading model from checkpoint: {model_path}")
        
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
        except Exception as e:
            print(f"weights_only=True failed: {e}")
            print("Trying with weights_only=False (trusted source)...")
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        input_dim = checkpoint['input_dim']
        self.model = CNNDetector(input_dim).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()
        
        self.scaler = load_scaler(scaler_path)
        self.response_callback = response_callback
        self.criterion = nn.BCEWithLogitsLoss() #binary cross entropy with logits
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-3)
        self.replay_buffer = []
        self.replay_size = replay_size
        self.uncertain_log_path = LOG_DIR / "uncertain_samples.jsonl"

    def handle_batch(self, batch_df):
        if LABEL_COL not in batch_df.columns:
            batch_df[LABEL_COL] = 0

        categorical_cols = ['protocol_type', 'service', 'flag']
        cols_to_encode = [col for col in categorical_cols if col in batch_df.columns]
        live_df_encoded = pd.get_dummies(batch_df, columns=cols_to_encode)
        live_df_aligned = live_df_encoded.reindex(columns=self.feature_cols, fill_value=0)

        X_scaled = self.scaler.transform(live_df_aligned)

        X = to_tensor(X_scaled).to(self.device)

        scores = []
        for idx, row in batch_df.iterrows():
            src_ip = row.get("src_ip", "unknown")
            if self.response_callback and hasattr(self.response_callback, 'is_blocked') and self.response_callback.is_blocked(src_ip):
                print(f" Skipping blocked IP: {src_ip}")
                scores.append(0.0)
                continue
                
            single_X = X[idx:idx+1] if len(X) > 1 else X
            with torch.no_grad():
                logits = self.model(single_X).squeeze()
                probabilities = torch.sigmoid(logits / 1.5)
                score = probabilities.item() if probabilities.dim() == 0 else probabilities[0].item()
                scores.append(score)
                
            true_label = row[LABEL_COL]
            if self.response_callback:
                action = self.response_callback(row, score, true_label)
                
            if UNCERTAIN_THRESHOLD <= score < ATTACK_THRESHOLD:
                sample_data = {"row": row.to_dict(), "label": 1}
                with open(self.uncertain_log_path, 'a') as f:
                    f.write(json.dumps(sample_data) + '\n')
        
        return scores
        
    def load_uncertain_samples_from_log(self):
        """Reads all samples from the log file and returns them."""
        samples = []
        try:
            with open(self.uncertain_log_path, 'r') as f:
                for line in f:
                    data = json.loads(line)
                    samples.append((pd.Series(data['row']), data['label']))
            return samples
        except FileNotFoundError:
            return []

    def add_to_replay(self, row, label):
        self.replay_buffer.append((row, label))
        if len(self.replay_buffer) > self.replay_size:
            self.replay_buffer.pop(0)

    def incremental_train(self, new_samples):
        """Proper incremental training with logits"""
        replay_samples = random.sample(self.replay_buffer, min(len(self.replay_buffer), len(new_samples)))
        train_set = new_samples + replay_samples
        train_rows = [item[0] for item in train_set]
        train_labels = [item[1] for item in train_set]
        train_df = pd.DataFrame(train_rows).reset_index(drop=True)

        if LABEL_COL in train_df.columns:
            train_df = train_df.drop(columns=[LABEL_COL])

        categorical_cols = ['protocol_type', 'service', 'flag']
        cols_to_encode = [c for c in categorical_cols if c in train_df.columns]
        train_df_encoded = pd.get_dummies(train_df, columns=cols_to_encode) if cols_to_encode else train_df.copy()
        train_df_aligned = train_df_encoded.reindex(columns=self.feature_cols, fill_value=0)

        X_scaled = self.scaler.transform(train_df_aligned)
        X_batch = to_tensor(X_scaled).to(self.device)
        y_batch = torch.tensor(train_labels, dtype=torch.float32).view(-1, 1).to(self.device)

        self.model.train()
        self.optimizer.zero_grad()
        logits = self.model(X_batch)
        loss = self.criterion(logits, y_batch)
        loss.backward()
        self.optimizer.step()
        self.model.eval()

        print(f"🔄 Incremental training completed. Loss: {loss.item():.4f}")
        
    def expand_network(self, k_new_nodes=10):
        """Network expansion for the enhanced architecture"""
        print(f"🧠 Expanding network to learn new patterns...")
        
        # Expand fc1 (first fully connected layer)
        old_fc1 = self.model.fc1
        new_out_features_fc1 = old_fc1.out_features + k_new_nodes
        new_fc1 = nn.Linear(old_fc1.in_features, new_out_features_fc1).to(self.device)
        
        with torch.no_grad():
            new_fc1.weight[:old_fc1.out_features, :] = old_fc1.weight
            new_fc1.bias[:old_fc1.out_features] = old_fc1.bias
        
        self.model.fc1 = new_fc1
        
        # Expand bn1 to match new fc1 output size
        old_bn1 = self.model.bn1
        new_bn1 = nn.BatchNorm1d(new_out_features_fc1).to(self.device)
        
        with torch.no_grad():
            new_bn1.weight[:old_bn1.num_features] = old_bn1.weight
            new_bn1.bias[:old_bn1.num_features] = old_bn1.bias
            new_bn1.running_mean[:old_bn1.num_features] = old_bn1.running_mean
            new_bn1.running_var[:old_bn1.num_features] = old_bn1.running_var
        
        self.model.bn1 = new_bn1
        
        # Update fc2 to accept new input size from fc1
        old_fc2 = self.model.fc2
        new_in_features_fc2 = new_out_features_fc1
        new_fc2 = nn.Linear(new_in_features_fc2, old_fc2.out_features).to(self.device)
        
        with torch.no_grad():
            new_fc2.weight[:, :old_fc1.out_features] = old_fc2.weight
            new_fc2.bias.copy_(old_fc2.bias)
        
        self.model.fc2 = new_fc2
        
        print(f"✅ Network expanded. fc1 now has {new_out_features_fc1} output neurons.")
        
        # Update optimizer for all parameters with different learning rates
        self.optimizer = optim.Adam([
            {'params': self.model.fc1.parameters(), 'lr': 1e-4},
            {'params': self.model.bn1.parameters(), 'lr': 1e-4},
            {'params': self.model.fc2.parameters(), 'lr': 1e-3},
            {'params': self.model.fc3.parameters(), 'lr': 1e-3},
            {'params': self.model.fc4.parameters(), 'lr': 1e-3}
        ])
        