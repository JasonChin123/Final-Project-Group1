#exploratory_experiments.py

#This code contains Python codes used during the initial exploration of the project.

#part1loader.py contains how to deal with the origianl dataset.
#part2GLM.py  contains baseline model use logistics regression and random forenst.
#part3CNN.py contains simple CNN and LSTM model.
#part4trainCNN.py contains CNN model training.
#part4trainLSTM.py contains LSTM model training.

####################part1loader.py
import os
import ast
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
import wfdb
# Set your base path string, e.g., "." or "/content/"
Home_path =  os.getcwd()
DATA_DIR = Home_path + "Data/ptb_xl_1.0.3/"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

def load_ptbxl_metadata(data_dir=DATA_DIR):
  """Loads PTB-XL metadata and maps diagnostic SCP codes to the 5 superclasses."""
  df = pd.read_csv(data_dir + "ptbxl_database.csv", index_col="ecg_id")
  df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

  scp_df = pd.read_csv(data_dir + "scp_statements.csv", index_col=0)
  scp_df = scp_df[scp_df["diagnostic"] == 1].copy()
  scp_df["diagnostic_class"] = scp_df["diagnostic_class"].str.strip()
  diagnostic_mapping = scp_df["diagnostic_class"].dropna().to_dict()

  def has_target_class(codes):
    return any(
        diagnostic_mapping.get(code) in CLASSES and likelihood > 0
        for code, likelihood in codes.items()
    )

  df = df[df["scp_codes"].apply(has_target_class)].copy()
  return df, diagnostic_mapping

class PTBXLDataset(Dataset):
  """PyTorch Dataset returning 12-lead ECG signals (12, T) and multi-hot superclass labels (5,)."""

  def __init__(self, dataframe, data_dir, diagnostic_mapping, transform=None):
    self.df = dataframe.reset_index(drop=True)
    self.data_dir = data_dir
    self.diagnostic_mapping = diagnostic_mapping
    self.transform = transform
    self.class_to_idx = {cls: i for i, cls in enumerate(CLASSES)}

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    record_path = self.data_dir + row["filename_lr"]

    # Read waveform -> (samples, leads), then transpose to (leads, samples) -> (12, 1000)
    signal, _ = wfdb.rdsamp(record_path)
    signal = signal.T.astype(np.float32)

    # Build multi-hot target vector for [NORM, MI, STTC, CD, HYP]
    target = np.zeros(len(CLASSES), dtype=np.float32)
    for code, likelihood in row["scp_codes"].items():
      super_cls = self.diagnostic_mapping.get(code)
      if super_cls in self.class_to_idx and likelihood > 0:
        target[self.class_to_idx[super_cls]] = 1.0

    signal_tensor = torch.tensor(signal, dtype=torch.float32)
    if self.transform is not None:
      signal_tensor = self.transform(signal_tensor)

    return signal_tensor, torch.tensor(target, dtype=torch.float32)

def get_fold_dataloaders(
    data_dir=DATA_DIR,
    batch_size=32,
    num_workers=0,
    n_records=None,
):
  """Splits PTB-XL by patient-grouped strat_fold: 1-8 train, 9 val, 10 test."""
  df, diagnostic_mapping = load_ptbxl_metadata(data_dir)
  if n_records is not None:
    df = df.iloc[:n_records].copy()

  train_df = df[df["strat_fold"].isin(range(1, 9))].copy()
  val_df = df[df["strat_fold"] == 9].copy()
  test_df = df[df["strat_fold"] == 10].copy()

  train_dataset = PTBXLDataset(train_df, data_dir, diagnostic_mapping)
  val_dataset = PTBXLDataset(val_df, data_dir, diagnostic_mapping)
  test_dataset = PTBXLDataset(test_df, data_dir, diagnostic_mapping)

  train_loader = DataLoader(
      train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
  )
  val_loader = DataLoader(
      val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
  )
  test_loader = DataLoader(
      test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
  )

  return train_loader, val_loader, test_loader

if __name__ == "__main__":
  train_loader, val_loader, test_loader = get_fold_dataloaders(
      data_dir=DATA_DIR,
      batch_size=32,
      num_workers=0,
      n_records=200,  # remove or set to None for full dataset
  )
  print(
      "Sizes -> train:",
      len(train_loader.dataset),
      "| val:",
      len(val_loader.dataset),
      "| test:",
      len(test_loader.dataset),
  )

  signals, targets = next(iter(train_loader))
  print("Batch Signals Shape (Batch, Leads, Time):", signals.shape)
  print("Batch Targets Shape (Batch, Classes):", targets.shape)
  
  
####################part2GLM.py 
import ast
import os
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
import wfdb
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

HOME_PATH =  os.getcwd()
DATA_DIR = HOME_PATH + "Data/ptb_xl_1.0.3/"
CACHE_FILE = HOME_PATH + "ptbxl_180_draft_data.npz"
DF_CACHE_FILE = HOME_PATH + "ptbxl_filtered_df.pkl"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
BANDS = [(0.5, 5), (5, 15), (15, 40)]  # Hz: P/T waves, QRS, high-frequency content

def load_metadata_and_mapping(data_dir=DATA_DIR):
  df = pd.read_csv(data_dir + "ptbxl_database.csv", index_col="ecg_id")
  df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

  scp_df = pd.read_csv(data_dir + "scp_statements.csv", index_col=0)
  scp_df = scp_df[scp_df["diagnostic"] == 1].copy()
  scp_df["diagnostic_class"] = scp_df["diagnostic_class"].str.strip()
  diagnostic_mapping = scp_df["diagnostic_class"].dropna().to_dict()

  # Keep only records that have at least one target diagnostic superclass
  def has_target_class(codes):
    return any(
        diagnostic_mapping.get(code) in CLASSES and likelihood > 0
        for code, likelihood in codes.items()
    )

  df = df[df["scp_codes"].apply(has_target_class)].copy()
  return df, diagnostic_mapping

class PTBXLDataset(Dataset):

  def __init__(self, dataframe, data_dir, diagnostic_mapping):
    self.df = dataframe.reset_index(drop=True)
    self.data_dir = data_dir
    self.diagnostic_mapping = diagnostic_mapping
    self.class_to_idx = {cls: i for i, cls in enumerate(CLASSES)}

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    record_path = self.data_dir + row["filename_lr"]
    signal, _ = wfdb.rdsamp(record_path)
    signal = signal.T.astype(np.float32)  # (12, T)

    target = np.zeros(len(CLASSES), dtype=np.float32)
    for code, likelihood in row["scp_codes"].items():
      super_cls = self.diagnostic_mapping.get(code)
      if super_cls in self.class_to_idx and likelihood > 0:
        target[self.class_to_idx[super_cls]] = 1.0

    return torch.tensor(signal), torch.tensor(target)

#def extract_features(signal):
#  """signal shape: (12, 1000) -> [leads, time]
#  Returns a flat 1D numpy array of features.
#  """
#  features = []
#  for lead_idx in range(signal.shape[0]):
#    lead_data = signal[lead_idx]
#    mean_val = np.mean(lead_data)
#    std_val = np.std(lead_data)
#    min_val = np.min(lead_data)
#    max_val = np.max(lead_data)
#    median_val = np.median(lead_data)
#    rms_val = np.sqrt(np.mean(lead_data**2))
#    features.extend(
#        [mean_val, std_val, min_val, max_val, median_val, rms_val]
#    )
#  return np.array(features, dtype=np.float32)

def extract_features_batch(signals, fs=100):
  """Extracts 15 features per lead -> (N, 180) for signals of shape (N, 12, T)."""
  feats = [
      signals.mean(axis=-1),
      signals.std(axis=-1),
      signals.min(axis=-1),
      signals.max(axis=-1),
      np.ptp(signals, axis=-1),
      skew(signals, axis=-1),
      kurtosis(signals, axis=-1),
      *np.percentile(signals, [5, 25, 50, 75, 95], axis=-1),
  ]

  power = np.abs(np.fft.rfft(signals, axis=-1)) ** 2
  freqs = np.fft.rfftfreq(signals.shape[-1], d=1 / fs)
  for lo, hi in BANDS:
    feats.append(
        np.log1p(power[..., (freqs >= lo) & (freqs < hi)].sum(axis=-1))
    )

  X = np.concatenate(feats, axis=1)
  return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def build_and_save_splits(n_records=None, fs=100):
  """Step 1 (run once): extracts X, Y, folds, and train/eval splits and saves them to disk."""
  df, diagnostic_mapping = load_metadata_and_mapping()
  if n_records is not None:
    df = df.iloc[:n_records].copy()

  df.to_pickle(DF_CACHE_FILE)

  dataset = PTBXLDataset(df, DATA_DIR, diagnostic_mapping)
  signals_list, y_list = [], []

  print(f"Loading {len(dataset)} signals and labels...")
  for i in tqdm(range(len(dataset))):
    sig_t, y_t = dataset[i]
    signals_list.append(sig_t.numpy())
    y_list.append(y_t.numpy())

  signals = np.stack(signals_list, axis=0)  # (N, 12, T)
  Y = np.stack(y_list, axis=0)  # (N, 5)
  folds = df["strat_fold"].to_numpy()
  X = extract_features_batch(signals, fs=fs)

  train_mask = folds <= 9
  eval_mask = folds == 10

  X_train, y_train = X[train_mask], Y[train_mask]
  X_eval, y_eval = X[eval_mask], Y[eval_mask]

  np.savez(
      CACHE_FILE,
      X=X,
      Y=Y,
      folds=folds,
      X_train=X_train,
      y_train=y_train,
      X_eval=X_eval,
      y_eval=y_eval,
  )
  print(f"Saved {CACHE_FILE} and {DF_CACHE_FILE}")
  return df, X_train, y_train, X_eval, y_eval

def load_saved_splits():
  """Step 2: loads previously saved df, X_train, y_train, X_eval, y_eval."""
  df = pd.read_pickle(DF_CACHE_FILE) if os.path.exists(DF_CACHE_FILE) else None
  data = np.load(CACHE_FILE)
  return (
      df,
      data["X_train"],
      data["y_train"],
      data["X_eval"],
      data["y_eval"],
  )

def evaluate_and_report(model_name, y_true, y_prob, threshold=0.5):
  """Computes and prints Macro ROC-AUC, Macro PR-AUC, Macro F1, and per-class reports."""
  y_pred = (y_prob >= threshold).astype(int)

  macro_roc_auc = roc_auc_score(y_true, y_prob, average="macro")
  macro_pr_auc = average_precision_score(y_true, y_prob, average="macro")
  macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

  print(f"\n=== {model_name} (180 features) Fold-10 Summary ===")
  print(f"Macro ROC-AUC : {macro_roc_auc:.4f}")
  print(f"Macro PR-AUC  : {macro_pr_auc:.4f}")
  print(f"Macro F1 (@{threshold:.2f}): {macro_f1:.4f}")

  for idx, name in enumerate(CLASSES):
    print(f"\n--- {model_name} Classification Report for {name} (Fold 10) ---")
    print(classification_report(y_true[:, idx], y_pred[:, idx], zero_division=0))

  return {
      "macro_roc_auc": macro_roc_auc,
      "macro_pr_auc": macro_pr_auc,
      "macro_f1": macro_f1,
  }

def run_logreg(X_train, y_train, X_eval, y_eval):
  """Step 3a: runs Logistic Regression on Folds 1-9 train / Fold 10 eval."""
  clf = make_pipeline(
      StandardScaler(),
      OneVsRestClassifier(LogisticRegression(max_iter=2000)),
  )
  clf.fit(X_train, y_train)

  y_prob = clf.predict_proba(X_eval)
  metrics = evaluate_and_report("Logistic Regression", y_eval, y_prob)
  return clf, y_prob, metrics

def run_xgboost(X_train, y_train, X_eval, y_eval):
  """Step 3b: runs XGBoost on Folds 1-9 train / Fold 10 eval."""
  print("\nTraining XGBoost baseline...")
  xgb_clf = OneVsRestClassifier(
      XGBClassifier(
          n_estimators=300,
          max_depth=4,
          learning_rate=0.05,
          subsample=0.8,
          colsample_bytree=0.8,
          tree_method="hist",
          eval_metric="logloss",
          random_state=42,
          n_jobs=-1,
      )
  )
  xgb_clf.fit(X_train, y_train)

  xgb_prob = xgb_clf.predict_proba(X_eval)
  metrics = evaluate_and_report("XGBoost", y_eval, xgb_prob)
  return xgb_clf, xgb_prob, metrics

def run_lgbm(X_train, y_train, X_eval, y_eval):
  """Step 3c: runs LightGBM on Folds 1-9 train / Fold 10 eval."""
  print("\nTraining LightGBM baseline...")
  lgbm_clf = OneVsRestClassifier(
      LGBMClassifier(
          n_estimators=300,
          learning_rate=0.05,
          num_leaves=31,
          subsample=0.8,
          subsample_freq=1,
          colsample_bytree=0.8,
          random_state=42,
          n_jobs=-1,
          verbose=-1,
      )
  )
  lgbm_clf.fit(X_train, y_train)

  lgbm_prob = lgbm_clf.predict_proba(X_eval)
  metrics = evaluate_and_report("LightGBM", y_eval, lgbm_prob)
  return lgbm_clf, lgbm_prob, metrics

# Step 1 (extracts & saves once — keep commented after first run):
# df, X_train, y_train, X_eval, y_eval = build_and_save_splits()

# Step 2 (loads saved arrays fast):
df, X_train, y_train, X_eval, y_eval = load_saved_splits()

# Step 3a (run Logistic Regression):
logreg_clf, logreg_prob, logreg_metrics = run_logreg(X_train, y_train, X_eval, y_eval)
#=== Logistic Regression (180 features) Fold-10 Summary ===
#Macro ROC-AUC : 0.8605 #Macro PR-AUC  : 0.6886 #Macro F1 (@0.50): 0.5889

# Step 3b (run XGBoost):
xgb_clf, xgb_prob, xgb_metrics = run_xgboost(X_train, y_train, X_eval, y_eval)
#=== XGBoost (180 features) Fold-10 Summary ===
#Macro ROC-AUC : 0.8803 #Macro PR-AUC  : 0.7358 #Macro F1 (@0.50): 0.6330

# Step 3c (run LightGBM):
lgbm_clf, lgbm_prob, lgbm_metrics = run_lgbm(X_train, y_train, X_eval, y_eval)
#=== LightGBM (180 features) Fold-10 Summary ===
#Macro ROC-AUC : 0.8813 #Macro PR-AUC  : 0.7376 #Macro F1 (@0.50): 0.6391
  
#Logistic Regression (180 features) Fold-10 Macro ROC-AUC: 0.8605
#--- Classification Report for NORM (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.83      0.77      0.80      1194
#         1.0       0.74      0.81      0.77       963
#    accuracy                           0.79      2157
#   macro avg       0.79      0.79      0.79      2157
#weighted avg       0.79      0.79      0.79      2157
#--- Classification Report for MI (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.82      0.92      0.87      1607
#         1.0       0.64      0.42      0.51       550
#    accuracy                           0.79      2157
#   macro avg       0.73      0.67      0.69      2157
#weighted avg       0.78      0.79      0.78      2157
#--- Classification Report for STTC (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.85      0.94      0.89      1651
#         1.0       0.70      0.48      0.57       506
#    accuracy                           0.83      2157
#   macro avg       0.78      0.71      0.73      2157
#weighted avg       0.82      0.83      0.82      2157
#--- Classification Report for CD (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.88      0.96      0.92      1661
#         1.0       0.82      0.55      0.65       496
#    accuracy                           0.87      2157
#   macro avg       0.85      0.75      0.79      2157
#weighted avg       0.86      0.87      0.86      2157
#--- Classification Report for HYP (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.91      0.97      0.94      1895
#         1.0       0.63      0.34      0.44       262
#    accuracy                           0.90      2157
#   macro avg       0.77      0.66      0.69      2157
#weighted avg       0.88      0.90      0.88      2157
#--- XGBoost Classification Report for NORM (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.86      0.79      0.82      1194
#         1.0       0.76      0.84      0.80       963
#    accuracy                           0.81      2157
#   macro avg       0.81      0.81      0.81      2157
#weighted avg       0.82      0.81      0.81      2157
#--- XGBoost Classification Report for MI (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.83      0.94      0.88      1607
#         1.0       0.72      0.43      0.54       550
#    accuracy                           0.81      2157
#   macro avg       0.78      0.69      0.71      2157
#weighted avg       0.80      0.81      0.79      2157
#--- XGBoost Classification Report for STTC (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.86      0.94      0.90      1651
#         1.0       0.74      0.52      0.61       506
#    accuracy                           0.84      2157
#   macro avg       0.80      0.73      0.76      2157
#weighted avg       0.83      0.84      0.83      2157
#--- XGBoost Classification Report for CD (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.87      0.96      0.92      1661
#         1.0       0.82      0.54      0.65       496
#    accuracy                           0.87      2157
#   macro avg       0.85      0.75      0.78      2157
#weighted avg       0.86      0.87      0.86      2157
#--- XGBoost Classification Report for HYP (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.93      0.98      0.95      1895
#         1.0       0.73      0.47      0.57       262
#    accuracy                           0.91      2157
#   macro avg       0.83      0.72      0.76      2157
#weighted avg       0.91      0.91      0.91      2157
#--- LightGBM Classification Report for NORM (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.86      0.80      0.83      1194
#         1.0       0.77      0.84      0.80       963
#
#    accuracy                           0.82      2157
#   macro avg       0.81      0.82      0.81      2157
#weighted avg       0.82      0.82      0.82      2157
#--- LightGBM Classification Report for MI (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.84      0.94      0.89      1607
#         1.0       0.73      0.46      0.57       550
#    accuracy                           0.82      2157
#   macro avg       0.79      0.70      0.73      2157
#weighted avg       0.81      0.82      0.81      2157
#--- LightGBM Classification Report for STTC (Fold 10) ---
#              precision    recall  f1-score   support
#
#         0.0       0.87      0.93      0.90      1651
#         1.0       0.72      0.55      0.62       506
#    accuracy                           0.84      2157
#   macro avg       0.80      0.74      0.76      2157
#weighted avg       0.84      0.84      0.84      2157
#--- LightGBM Classification Report for CD (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.87      0.96      0.92      1661
#         1.0       0.81      0.54      0.64       496
#    accuracy                           0.86      2157
#   macro avg       0.84      0.75      0.78      2157
#weighted avg       0.86      0.86      0.85      2157
#--- LightGBM Classification Report for HYP (Fold 10) ---
#              precision    recall  f1-score   support
#         0.0       0.93      0.98      0.95      1895
#         1.0       0.72      0.46      0.56       262
#    accuracy                           0.91      2157
#   macro avg       0.82      0.72      0.76      2157
#weighted avg       0.90      0.91      0.90      2157


####################part3CNN.py 
import torch
import torch.nn as nn
 
class ECG1DCNN(nn.Module):
  def __init__(self, in_channels=12, num_classes=5):
    super(ECG1DCNN, self).__init__()

    # Feature extraction blocks
    self.feature_extractor = nn.Sequential(
        # Block 1
        nn.Conv1d(
            in_channels=in_channels, out_channels=32, kernel_size=5, padding=2
        ),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),  # Output length: 500
        # Block 2
        nn.Conv1d(
            in_channels=32, out_channels=64, kernel_size=5, padding=2
        ),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),  # Output length: 250
        # Block 3
        nn.Conv1d(
            in_channels=64, out_channels=128, kernel_size=3, padding=1
        ),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),  # Global pooling -> output shape: (batch, 128, 1)
    )
    # Classification head for multi-label output
    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(64, num_classes),
        # Note: We use Sigmoid during inference/loss calculation
        # because this is multi-label classification (multiple classes can be true).
    )
  def forward(self, x):
    # x shape: (batch_size, channels=12, length=1000)
    x = self.feature_extractor(x)
    x = self.classifier(x)
    return x
# --- Quick Test of the Model ---
model = ECG1DCNN()
dummy_input = torch.randn(32, 12, 1000)  # Batch of 32 samples
output = model(dummy_input)
print("Model Output Shape (Batch, Classes):", output.shape)
#Model Output Shape (Batch, Classes): torch.Size([32, 5])

class ECG1DCNNLSTM(nn.Module):
  """1D CNN feature extractor followed by an LSTM over temporal steps."""

  def __init__(
      self,
      in_channels=12,
      num_classes=5,
      lstm_hidden=128,
      lstm_layers=1,
      bidirectional=False,
      seq_out_len=125,
  ):
    super().__init__()
    self.feature_extractor = nn.Sequential(
        nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),  # 1000 -> 500
        nn.Conv1d(32, 64, kernel_size=5, padding=2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2, stride=2),  # 500 -> 250
        nn.Conv1d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(seq_out_len),  # -> (batch, 128, seq_out_len)
    )

    self.lstm = nn.LSTM(
        input_size=128,
        hidden_size=lstm_hidden,
        num_layers=lstm_layers,
        batch_first=True,
        bidirectional=bidirectional,
        dropout=0.3 if lstm_layers > 1 else 0.0,
    )

    lstm_out_dim = lstm_hidden * (2 if bidirectional else 1)
    self.classifier = nn.Sequential(
        nn.Linear(lstm_out_dim, 64),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(64, num_classes),
    )

  def forward(self, x):
    # x: (batch_size, 12, 1000)
    feat = self.feature_extractor(x)  # (batch_size, 128, seq_out_len)
    seq = feat.permute(0, 2, 1)  # (batch_size, seq_out_len, 128)
    lstm_out, _ = self.lstm(seq)  # (batch_size, seq_out_len, lstm_out_dim)
    pooled = lstm_out.mean(dim=1)  # mean across time steps -> (batch_size, lstm_out_dim)
    return self.classifier(pooled)

# --- Quick Test of the Model ---
model = ECG1DCNNLSTM()
dummy_input = torch.randn(32, 12, 1000)  # Batch of 32 samples
output = model(dummy_input)
print("Model Output Shape (Batch, Classes):", output.shape)
#Model Output Shape (Batch, Classes): torch.Size([32, 5])


####################part4trainCNN.py 
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm  # Optional: for a nice progress bar (`pip install tqdm`)

 # 1. Setup Device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Build Train (folds 1-8), Val (fold 9), and Test (fold 10) DataLoaders
# Uses load_ptbxl_metadata and PTBXLDataset from part1; if already imported from
# part1, you can also call get_fold_dataloaders(data_dir=DATA_DIR, batch_size=64).
df_all, diagnostic_mapping = load_ptbxl_metadata(DATA_DIR)

train_df = df_all[df_all["strat_fold"].isin(range(1, 9))].copy()
val_df = df_all[df_all["strat_fold"] == 9].copy()
test_df = df_all[df_all["strat_fold"] == 10].copy()

train_dataset = PTBXLDataset(train_df, DATA_DIR, diagnostic_mapping)
val_dataset = PTBXLDataset(val_df, DATA_DIR, diagnostic_mapping)
test_dataset = PTBXLDataset(test_df, DATA_DIR, diagnostic_mapping)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. Define the 1D-CNN Model
class ECG1DCNN(nn.Module):

  def __init__(self, in_channels=12, num_classes=5):
    super(ECG1DCNN, self).__init__()
    self.feature_extractor = nn.Sequential(
        nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
        nn.BatchNorm1d(32),
        nn.ReLU(),
        nn.MaxPool1d(2, 2),
        nn.Conv1d(32, 64, kernel_size=5, padding=2),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.MaxPool1d(2, 2),
        nn.Conv1d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(1),
    )
    self.classifier = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(64, num_classes),
    )

  def forward(self, x):
    return self.classifier(self.feature_extractor(x))

model = ECG1DCNN().to(device)

# 4. Loss Function and Optimizer
criterion = nn.BCEWithLogitsLoss()  # Multi-label loss
optimizer = optim.Adam(model.parameters(), lr=0.001)

def evaluate_loader(model, loader, device, threshold=0.5):
  model.eval()
  all_preds = []
  all_targets = []

  with torch.no_grad():
    for signals, targets in loader:
      signals = signals.to(device)
      probs = torch.sigmoid(model(signals))
      all_preds.append(probs.cpu().numpy())
      all_targets.append(targets.numpy())

  y_prob = np.vstack(all_preds)
  y_true = np.vstack(all_targets)
  y_pred = (y_prob >= threshold).astype(int)

  macro_roc_auc = roc_auc_score(y_true, y_prob, average="macro")
  macro_pr_auc = average_precision_score(y_true, y_prob, average="macro")
  macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
  return macro_roc_auc, macro_pr_auc, macro_f1

# 5. Training Loop with Early Stopping
num_epochs = 30
patience = 4
min_delta = 1e-4

best_val_auc = float("-inf")
epochs_without_improvement = 0
best_weights_path = "best_ecg1dcnn.pt"

print("\n--- Starting 1D-CNN Training ---")
for epoch in range(num_epochs):
  model.train()
  running_loss = 0.0

  loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]")
  for signals, targets in loop:
    signals, targets = signals.to(device), targets.to(device)

    optimizer.zero_grad()
    outputs = model(signals)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()

    running_loss += loss.item() * signals.size(0)
    loop.set_postfix(loss=f"{loss.item():.4f}")

  epoch_loss = running_loss / len(train_loader.dataset)

  # Validation Phase (Fold 9)
  model.eval()
  val_loss = 0.0
  with torch.no_grad():
    for signals, targets in val_loader:
      signals, targets = signals.to(device), targets.to(device)
      outputs = model(signals)
      loss = criterion(outputs, targets)
      val_loss += loss.item() * signals.size(0)

  epoch_val_loss = val_loss / len(val_loader.dataset)
  val_roc_auc, val_pr_auc, val_f1 = evaluate_loader(model, val_loader, device)

  print(
      f"Epoch [{epoch + 1}/{num_epochs}] | Train Loss: {epoch_loss:.4f} | Val"
      f" Loss: {epoch_val_loss:.4f} | Val ROC-AUC: {val_roc_auc:.4f} | Val"
      f" PR-AUC: {val_pr_auc:.4f} | Val F1: {val_f1:.4f}"
  )

  if val_roc_auc > best_val_auc + min_delta:
    best_val_auc = val_roc_auc
    epochs_without_improvement = 0
    torch.save(model.state_dict(), best_weights_path)
    print(f"  -> Saved new best checkpoint (Val ROC-AUC: {best_val_auc:.4f})")
  else:
    epochs_without_improvement += 1
    print(
        f"  -> No improvement for {epochs_without_improvement}/{patience} epoch(s)."
    )
    if epochs_without_improvement >= patience:
      print(f"Early stopping triggered at epoch {epoch + 1}.")
      break

# Restore best checkpoint before final evaluation
model.load_state_dict(torch.load(best_weights_path, map_location=device))

# 6. Final Evaluation on Fold 10 (Test Set) using best Fold-9 checkpoint
print("\n--- Evaluating Best Checkpoint on Fold 10 (Test) ---")
model.load_state_dict(torch.load(best_weights_path, map_location=device))
test_roc_auc, test_pr_auc, test_f1 = evaluate_loader(model, test_loader, device)

print(f"1D-CNN Test Macro ROC-AUC : {test_roc_auc:.4f}")
print(f"1D-CNN Test Macro PR-AUC  : {test_pr_auc:.4f}")
print(f"1D-CNN Test Macro F1 (@0.5): {test_f1:.4f}")
#--- Evaluating Best Checkpoint on Fold 10 (Test) ---
#1D-CNN Test Macro ROC-AUC : 0.9089
#1D-CNN Test Macro PR-AUC  : 0.7891
#1D-CNN Test Macro F1 (@0.5): 0.7098

####################part4trainLSTM.py
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# 1. Setup Device (GPU if available, else CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 2. Build Train (folds 1-8), Val (fold 9), and Test (fold 10) DataLoaders
# Assumes load_ptbxl_metadata, PTBXLDataset, DATA_DIR (from part1) and
# ECG1DCNNLSTM (from part3) are already defined or imported.
df_all, diagnostic_mapping = load_ptbxl_metadata(DATA_DIR)

train_df = df_all[df_all["strat_fold"].isin(range(1, 9))].copy()
val_df = df_all[df_all["strat_fold"] == 9].copy()
test_df = df_all[df_all["strat_fold"] == 10].copy()

train_dataset = PTBXLDataset(train_df, DATA_DIR, diagnostic_mapping)
val_dataset = PTBXLDataset(val_df, DATA_DIR, diagnostic_mapping)
test_dataset = PTBXLDataset(test_df, DATA_DIR, diagnostic_mapping)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. Instantiate the 1D-CNN + LSTM Model
model = ECG1DCNNLSTM(
    in_channels=12,
    num_classes=5,
    lstm_hidden=128,
    lstm_layers=1,
    bidirectional=False,
    seq_out_len=125,
).to(device)

# 4. Loss Function and Optimizer
criterion = nn.BCEWithLogitsLoss()  # Multi-label loss
optimizer = optim.Adam(model.parameters(), lr=0.001)

def evaluate_loader(model, loader, device, threshold=0.5):
  model.eval()
  all_preds = []
  all_targets = []

  with torch.no_grad():
    for signals, targets in loader:
      signals = signals.to(device)
      probs = torch.sigmoid(model(signals))
      all_preds.append(probs.cpu().numpy())
      all_targets.append(targets.numpy())

  y_prob = np.vstack(all_preds)
  y_true = np.vstack(all_targets)
  y_pred = (y_prob >= threshold).astype(int)

  macro_roc_auc = roc_auc_score(y_true, y_prob, average="macro")
  macro_pr_auc = average_precision_score(y_true, y_prob, average="macro")
  macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
  return macro_roc_auc, macro_pr_auc, macro_f1

# 5. Training Loop with Early Stopping
num_epochs = 30
patience = 4
min_delta = 1e-4
grad_clip = 1.0

best_val_auc = float("-inf")
epochs_without_improvement = 0
best_weights_path = "best_ecg1dcnn_lstm.pt"

print("\n--- Starting 1D-CNN + LSTM Training ---")
for epoch in range(num_epochs):
  model.train()
  running_loss = 0.0

  loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]")
  for signals, targets in loop:
    signals, targets = signals.to(device), targets.to(device)

    optimizer.zero_grad()
    outputs = model(signals)
    loss = criterion(outputs, targets)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()

    running_loss += loss.item() * signals.size(0)
    loop.set_postfix(loss=f"{loss.item():.4f}")

  epoch_loss = running_loss / len(train_loader.dataset)

  # Validation Phase (Fold 9)
  model.eval()
  val_loss = 0.0
  with torch.no_grad():
    for signals, targets in val_loader:
      signals, targets = signals.to(device), targets.to(device)
      outputs = model(signals)
      loss = criterion(outputs, targets)
      val_loss += loss.item() * signals.size(0)

  epoch_val_loss = val_loss / len(val_loader.dataset)
  val_roc_auc, val_pr_auc, val_f1 = evaluate_loader(model, val_loader, device)

  print(
      f"Epoch [{epoch + 1}/{num_epochs}] | Train Loss: {epoch_loss:.4f} | Val"
      f" Loss: {epoch_val_loss:.4f} | Val ROC-AUC: {val_roc_auc:.4f} | Val"
      f" PR-AUC: {val_pr_auc:.4f} | Val F1: {val_f1:.4f}"
  )

  if val_roc_auc > best_val_auc + min_delta:
    best_val_auc = val_roc_auc
    epochs_without_improvement = 0
    torch.save(model.state_dict(), best_weights_path)
    print(f"  -> Saved new best checkpoint (Val ROC-AUC: {best_val_auc:.4f})")
  else:
    epochs_without_improvement += 1
    print(
        f"  -> No improvement for {epochs_without_improvement}/{patience} epoch(s)."
    )
    if epochs_without_improvement >= patience:
      print(f"Early stopping triggered at epoch {epoch + 1}.")
      break

# Restore best checkpoint before final evaluation
model.load_state_dict(torch.load(best_weights_path, map_location=device))

# 6. Final Evaluation on Fold 10 (Test Set) using best Fold-9 checkpoint
print("\n--- Evaluating Best Checkpoint on Fold 10 (Test) ---")
test_roc_auc, test_pr_auc, test_f1 = evaluate_loader(model, test_loader, device)

print(f"1D-CNN + LSTM Test Macro ROC-AUC : {test_roc_auc:.4f}")
print(f"1D-CNN + LSTM Test Macro PR-AUC  : {test_pr_auc:.4f}")
print(f"1D-CNN + LSTM Test Macro F1 (@0.5): {test_f1:.4f}")
#--- Evaluating Best Checkpoint on Fold 10 (Test) ---
#1D-CNN + LSTM Test Macro ROC-AUC : 0.9228
#1D-CNN + LSTM Test Macro PR-AUC  : 0.8183
#1D-CNN + LSTM Test Macro F1 (@0.5): 0.7267  
