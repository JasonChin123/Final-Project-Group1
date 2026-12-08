#!/usr/bin/env python3
"""ECG model comparison on PTB-XL (converted from the TestModels notebook).

What it does, in order:
  1. setup    - pip install deps, clone the repo, download + unpack PTB-XL
  2. patch    - write fastvit_ecg.py / extra_models.py / extra_models2.py into the
                repo's Code/ folder and patch train.py, ml_baselines.py, dataloader.py
  3. train    - train every model (train.py / ml_baselines.py)
  4. compare  - reload each *_best.pt checkpoint, score on the test split, write
                model_comparison.csv and a bar chart

Usage:
  python test_models.py                      # everything
  python test_models.py --skip-setup         # repo + data already in place
  python test_models.py --only compare       # just the final comparison
  python test_models.py --base ~/ecg-work    # use a different working folder

Needs a CUDA GPU (train.py is patched to refuse to run on CPU).
"""
import argparse
import ast
import glob
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_URL = "https://github.com/JasonChin123/Final-Project-Group1.git"
PTBXL_NAME = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.1"
PTBXL_URL = f"https://physionet.org/static/published-projects/ptb-xl/{PTBXL_NAME}.zip"
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Filled in by main() from --base
BASE = None
REPO = None
CODE = None


# --------------------------------------------------------------------------- #
# Source for the extra model files (written into the repo's Code/ folder)
# --------------------------------------------------------------------------- #
FASTVIT_SRC = '''import timm
import torch.nn as nn
import torch.nn.functional as F


class FastViTECG(nn.Module):
  """Pretrained FastViT (timm) adapted to 12-lead ECG.

  Input:  (batch, 12, T)  raw ECG, leads as channels
  Output: (batch, num_classes) raw logits
  """
  def __init__(self, num_classes=5, variant="fastvit_t8", pretrained=True,
               img_size=224, drop_rate=0.1):
    super().__init__()
    self.img_size = img_size
    self.backbone = timm.create_model(
        variant, pretrained=pretrained, in_chans=12,
        num_classes=num_classes, drop_rate=drop_rate)

  def forward(self, x):
    x = x.unsqueeze(2)                      # (B, 12, T) -> (B, 12, 1, T)
    x = F.interpolate(x, size=(self.img_size, self.img_size),
                      mode="bilinear", align_corners=False)
    return self.backbone(x)
'''

EXTRA_MODELS_SRC = '''import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k, stride=1, dilation=1):
  pad = dilation * (k - 1) // 2
  return nn.Sequential(nn.Conv1d(cin, cout, k, stride, pad, dilation=dilation, bias=False),
                       nn.BatchNorm1d(cout))


class SE(nn.Module):
  """Squeeze-excitation: average each channel over time, learn a 0-1 weight per channel."""
  def __init__(self, ch, r=8):
    super().__init__()
    self.fc = nn.Sequential(nn.Linear(ch, ch // r), nn.ReLU(), nn.Linear(ch // r, ch), nn.Sigmoid())

  def forward(self, x):
    return x * self.fc(x.mean(-1)).unsqueeze(-1)


class Head(nn.Module):
  def __init__(self, ch, num_classes, dropout=0.3):
    super().__init__()
    self.net = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                             nn.Linear(ch, num_classes))

  def forward(self, x):
    return self.net(x)


class ResBlock(nn.Module):
  def __init__(self, cin, cout, k=7, stride=1, dilation=1):
    super().__init__()
    self.a = conv_bn(cin, cout, k, stride, dilation)
    self.b = conv_bn(cout, cout, k, 1, dilation)
    self.skip = nn.Identity() if (cin == cout and stride == 1) else conv_bn(cin, cout, 1, stride)

  def forward(self, x):
    return F.relu(self.b(F.relu(self.a(x))) + self.skip(x))   # skip connection: add the input back


class ResNet1D(nn.Module):
  def __init__(self, in_channels=12, num_classes=5):
    super().__init__()
    self.net = nn.Sequential(
        conv_bn(in_channels, 32, 7), nn.ReLU(),
        ResBlock(32, 32), ResBlock(32, 64, stride=2),
        ResBlock(64, 128, stride=2), ResBlock(128, 128, stride=2),
        Head(128, num_classes))

  def forward(self, x):
    return self.net(x)


class TCN1D(nn.Module):
  def __init__(self, in_channels=12, num_classes=5, ch=64, dilations=(1, 2, 4, 8, 16, 32)):
    super().__init__()
    self.net = nn.Sequential(
        conv_bn(in_channels, ch, 7, stride=2), nn.ReLU(),
        *[ResBlock(ch, ch, k=3, dilation=d) for d in dilations],
        Head(ch, num_classes))

  def forward(self, x):
    return self.net(x)


class SECNN1D(nn.Module):
  def __init__(self, in_channels=12, num_classes=5, channels=(32, 64, 128, 128)):
    super().__init__()
    layers, prev = [], in_channels
    for ch in channels:
      layers += [conv_bn(prev, ch, 7), nn.ReLU(), SE(ch), nn.MaxPool1d(2)]
      prev = ch
    self.net = nn.Sequential(*layers, Head(prev, num_classes))

  def forward(self, x):
    return self.net(x)


class InceptionBlock(nn.Module):
  def __init__(self, cin, cout, ks=(3, 7, 15)):
    super().__init__()
    b = cout // 4
    self.branches = nn.ModuleList([nn.Conv1d(cin, b, k, padding=k // 2, bias=False) for k in ks])
    self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, b, 1, bias=False))
    self.bn = nn.BatchNorm1d(b * 4)

  def forward(self, x):
    return F.relu(self.bn(torch.cat([br(x) for br in self.branches] + [self.pool(x)], dim=1)))


class Inception1D(nn.Module):
  def __init__(self, in_channels=12, num_classes=5):
    super().__init__()
    self.net = nn.Sequential(
        InceptionBlock(in_channels, 32), nn.MaxPool1d(2),
        InceptionBlock(32, 64), nn.MaxPool1d(2),
        InceptionBlock(64, 128), nn.MaxPool1d(2),
        InceptionBlock(128, 128),
        Head(128, num_classes))

  def forward(self, x):
    return self.net(x)


class CNNTransformer(nn.Module):
  def __init__(self, in_channels=12, num_classes=5, dim=128, depth=2, heads=4, dropout=0.1, max_len=1024):
    super().__init__()
    self.front = nn.Sequential(          # conv handles local shapes, shrinks time by 8
        conv_bn(in_channels, 64, 7), nn.ReLU(), nn.MaxPool1d(2),
        conv_bn(64, dim, 7), nn.ReLU(), nn.MaxPool1d(2),
        conv_bn(dim, dim, 7), nn.ReLU(), nn.MaxPool1d(2))
    self.pos = nn.Parameter(torch.zeros(1, max_len, dim))
    nn.init.trunc_normal_(self.pos, std=0.02)
    layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=dim * 2,
                                       dropout=dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
    self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, num_classes))

  def forward(self, x):
    x = self.front(x).permute(0, 2, 1)                 # (B, T', dim)
    x = self.encoder(x + self.pos[:, :x.size(1)])      # attention across the whole recording
    return self.head(x.mean(1))


class Spec2D(nn.Module):
  """ECG -> spectrogram per lead (STFT on the GPU) -> 2D CNN. Both image axes mean something now."""
  def __init__(self, in_channels=12, num_classes=5, backbone="small", n_fft=64, hop=8):
    super().__init__()
    self.n_fft, self.hop = n_fft, hop
    self.register_buffer("window", torch.hann_window(n_fft))
    self.norm = nn.BatchNorm2d(in_channels)
    if backbone == "small":
      def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                             nn.ReLU(), nn.MaxPool2d(2))
      self.net = nn.Sequential(blk(in_channels, 32), blk(32, 64), blk(64, 128),
                               nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
                               nn.Linear(128, num_classes))
    else:
      import timm
      self.net = timm.create_model(backbone, pretrained=True, in_chans=in_channels,
                                   num_classes=num_classes)

  def forward(self, x):
    B, C, T = x.shape
    s = torch.stft(x.reshape(B * C, T), self.n_fft, self.hop, window=self.window, return_complex=True)
    s = torch.log1p(s.abs()).reshape(B, C, s.size(-2), s.size(-1))   # (B, 12, freq, frames)
    return self.net(self.norm(s))


EXTRA = {
    "resnet": ResNet1D,
    "inception": Inception1D,
    "tcn": TCN1D,
    "secnn": SECNN1D,
    "cnntrans": CNNTransformer,
    "spec": Spec2D,
    "spec_r18": lambda: Spec2D(backbone="resnet18"),
}

if __name__ == "__main__":
  x = torch.randn(4, 12, 1000)
  for name, make in EXTRA.items():
    m = make()
    print(f"{name:10s} out {tuple(m(x).shape)}  {sum(p.numel() for p in m.parameters()):,} params")
'''

EXTRA_MODELS2_SRC = '''import torch
import torch.nn as nn
import torch.nn.functional as F
from extra_models import conv_bn, SE, Head, ResBlock, InceptionBlock, Spec2D


class SEResBlock(nn.Module):
    """ResBlock + squeeze-excitation on the residual branch."""
    def __init__(self, cin, cout, k=7, stride=1):
        super().__init__()
        self.a = conv_bn(cin, cout, k, stride)
        self.b = conv_bn(cout, cout, k)
        self.se = SE(cout)
        self.skip = nn.Identity() if (cin == cout and stride == 1) else conv_bn(cin, cout, 1, stride)

    def forward(self, x):
        return F.relu(self.se(self.b(F.relu(self.a(x)))) + self.skip(x))


class SEResNet1D(nn.Module):
    def __init__(self, in_channels=12, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn(in_channels, 32, 7), nn.ReLU(),
            SEResBlock(32, 32), SEResBlock(32, 64, stride=2),
            SEResBlock(64, 128, stride=2), SEResBlock(128, 128, stride=2),
            Head(128, num_classes))

    def forward(self, x):
        return self.net(x)


class InceptionRes(nn.Module):
    """Two inception blocks with a residual connection."""
    def __init__(self, cin, cout):
        super().__init__()
        self.b1 = InceptionBlock(cin, cout)
        self.b2 = InceptionBlock(cout, cout)
        self.skip = conv_bn(cin, cout, 1)

    def forward(self, x):
        return F.relu(self.b2(self.b1(x)) + self.skip(x))


class InceptionRes1D(nn.Module):
    def __init__(self, in_channels=12, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            InceptionRes(in_channels, 32), nn.MaxPool1d(2),
            InceptionRes(32, 64), nn.MaxPool1d(2),
            InceptionRes(64, 128), nn.MaxPool1d(2),
            Head(128, num_classes))

    def forward(self, x):
        return self.net(x)


class ConvBiRNN(nn.Module):
    """Conv front-end shrinks time by 4, then a bidirectional GRU/LSTM reads the sequence."""
    def __init__(self, in_channels=12, num_classes=5, rnn="gru", hidden=64, dropout=0.3):
        super().__init__()
        self.front = nn.Sequential(
            conv_bn(in_channels, 32, 7), nn.ReLU(), nn.MaxPool1d(2),
            conv_bn(32, 64, 7), nn.ReLU(), nn.MaxPool1d(2))
        cls = nn.GRU if rnn == "gru" else nn.LSTM
        self.rnn = cls(64, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 4, num_classes))

    def forward(self, x):
        x = self.front(x).permute(0, 2, 1)          # (B, T', 64)
        out, _ = self.rnn(x)                         # (B, T', 2*hidden)
        pooled = torch.cat([out.mean(1), out.max(1).values], dim=1)
        return self.head(pooled)


class ConvNeXtBlock(nn.Module):
    def __init__(self, ch, k=7):
        super().__init__()
        self.dw = nn.Conv1d(ch, ch, k, padding=k // 2, groups=ch, bias=False)
        self.bn = nn.BatchNorm1d(ch)
        self.pw1 = nn.Conv1d(ch, ch * 4, 1)
        self.pw2 = nn.Conv1d(ch * 4, ch, 1)

    def forward(self, x):
        return x + self.pw2(F.gelu(self.pw1(self.bn(self.dw(x)))))


class ConvNeXt1D(nn.Module):
    def __init__(self, in_channels=12, num_classes=5, dims=(48, 96, 192), depths=(2, 2, 2)):
        super().__init__()
        layers = [nn.Conv1d(in_channels, dims[0], 4, stride=4), nn.BatchNorm1d(dims[0])]
        for i, (d, n) in enumerate(zip(dims, depths)):
            if i > 0:
                layers += [nn.BatchNorm1d(dims[i - 1]), nn.Conv1d(dims[i - 1], d, 2, stride=2)]
            layers += [ConvNeXtBlock(d) for _ in range(n)]
        self.net = nn.Sequential(*layers, Head(dims[-1], num_classes))

    def forward(self, x):
        return self.net(x)


def dsconv(cin, cout, k=7, stride=1):
    return nn.Sequential(
        nn.Conv1d(cin, cin, k, stride, k // 2, groups=cin, bias=False),
        nn.Conv1d(cin, cout, 1, bias=False), nn.BatchNorm1d(cout), nn.ReLU())


class DSCNN1D(nn.Module):
    """Depthwise-separable CNN: very few params."""
    def __init__(self, in_channels=12, num_classes=5):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn(in_channels, 32, 7), nn.ReLU(),
            dsconv(32, 64, stride=2), dsconv(64, 64),
            dsconv(64, 128, stride=2), dsconv(128, 128),
            dsconv(128, 256, stride=2),
            Head(256, num_classes))

    def forward(self, x):
        return self.net(x)


EXTRA2 = {
    "seresnet": SEResNet1D,
    "inceptionres": InceptionRes1D,
    "bigru": lambda: ConvBiRNN(rnn="gru"),
    "bilstm": lambda: ConvBiRNN(rnn="lstm"),
    "convnext": ConvNeXt1D,
    "dscnn": DSCNN1D,
    "spec_eff": lambda: Spec2D(backbone="efficientnet_b0"),
}

if __name__ == "__main__":
    x = torch.randn(4, 12, 1000)
    for name, make in EXTRA2.items():
        m = make()
        print(f"{name:12s} out {tuple(m(x).shape)}  {sum(p.numel() for p in m.parameters()):,} params")
'''


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def sh(cmd, cwd=None, check=True):
    """Run a command, streaming its output."""
    print(f"$ {' '.join(cmd) if isinstance(cmd, list) else cmd}")
    return subprocess.run(cmd, cwd=cwd, check=check, shell=isinstance(cmd, str))


def read(path):
    return Path(path).read_text()


def write(path, text):
    Path(path).write_text(text)


# --------------------------------------------------------------------------- #
# 1. Setup
# --------------------------------------------------------------------------- #
def setup():
    sh([sys.executable, "-m", "pip", "install", "-q",
        "wfdb", "timm", "lightgbm", "scikit-learn", "scipy", "pandas",
        "numpy", "tqdm", "matplotlib"])

    if not REPO.exists():
        sh(["git", "clone", REPO_URL, str(REPO)])

    data_dir = REPO / "Data"
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir = data_dir / PTBXL_NAME
    if dataset_dir.exists():
        print("PTB-XL already present, skipping download")
        return

    zip_path = data_dir / f"{PTBXL_NAME}.zip"
    sh(["wget", "-c", "-q", "--show-progress", PTBXL_URL], cwd=data_dir)
    print("unzipping...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(data_dir)
    zip_path.unlink()
    print(sorted(p.name for p in data_dir.iterdir()))


# --------------------------------------------------------------------------- #
# 2. Patch the repo
# --------------------------------------------------------------------------- #
def patch_train_py():
    p = CODE / "train.py"
    s = read(p)

    # register FastViT
    if "fastvit_ecg" not in s:
        s = s.replace("from model import CNN1D, LSTMModel\n",
                      "from model import CNN1D, LSTMModel\nfrom fastvit_ecg import FastViTECG\n", 1)
        s = s.replace('MODELS = {"cnn": CNN1D, "lstm": LSTMModel}',
                      'MODELS = {"cnn": CNN1D, "lstm": LSTMModel, "fastvit": FastViTECG}', 1)

    # register the extra model families
    if "MODELS.update(EXTRA)" not in s:
        s = s.replace('MODELS = {"cnn": CNN1D, "lstm": LSTMModel, "fastvit": FastViTECG}',
                      'MODELS = {"cnn": CNN1D, "lstm": LSTMModel, "fastvit": FastViTECG}\n'
                      "from extra_models import EXTRA\nMODELS.update(EXTRA)", 1)
    if "MODELS.update(EXTRA2)" not in s:
        s = s.replace("MODELS.update(EXTRA)",
                      "MODELS.update(EXTRA)\nfrom extra_models2 import EXTRA2\nMODELS.update(EXTRA2)", 1)

    # force GPU
    if "No CUDA GPU" not in s:
        s = re.sub(r"def get_device\(\):.*?return torch\.device\(\"cpu\"\)\n",
                   'def get_device():\n    assert torch.cuda.is_available(), "No CUDA GPU"\n'
                   '    return torch.device("cuda")\n',
                   s, count=1, flags=re.S)
    write(p, s)


def patch_ml_baselines():
    p = CODE / "ml_baselines.py"
    s = read(p)
    if "np.nan_to_num" not in s:
        # keep the indentation of the original line
        s = re.sub(r"^([ \t]*)X = np\.concatenate\(feats, axis=1\)",
                   lambda m: f"{m.group(1)}X = np.nan_to_num(np.concatenate(feats, axis=1))\n"
                             f"{m.group(1)}return X",
                   s, count=1, flags=re.M)
    write(p, s)


def patch_dataloader():
    p = CODE / "dataloader.py"
    s = read(p)
    if "loading ECGs" not in s:
        old = re.compile(
            r"^([ \t]*)signals = np\.stack\(\[wfdb\.rdsamp\(str\(data_dir / f\)\)\[0\]\.astype\(np\.float32\) "
            r"for f in meta\[col\]\]\)", re.M)
        s = old.sub(
            lambda m: f"{m.group(1)}from tqdm import tqdm\n"
                      f"{m.group(1)}signals = np.stack([wfdb.rdsamp(str(data_dir / f))[0].astype(np.float32)\n"
                      f"{m.group(1)}                    for f in tqdm(meta[col], desc='loading ECGs')])",
            s, count=1)
    write(p, s)


def patch_repo():
    write(CODE / "fastvit_ecg.py", FASTVIT_SRC)
    write(CODE / "extra_models.py", EXTRA_MODELS_SRC)
    write(CODE / "extra_models2.py", EXTRA_MODELS2_SRC)
    patch_train_py()
    patch_ml_baselines()
    patch_dataloader()

    ok = True
    for f in ["train.py", "dataloader.py", "ml_baselines.py",
              "fastvit_ecg.py", "extra_models.py", "extra_models2.py"]:
        try:
            ast.parse(read(CODE / f))
            print(f, "OK")
        except SyntaxError as e:
            ok = False
            print(f, "BROKEN:", e)
    if not ok:
        sys.exit("A patched file does not parse; fix it before training.")

    # shape / param-count sanity checks for the new models
    sh([sys.executable, "extra_models.py"], cwd=CODE)
    sh([sys.executable, "extra_models2.py"], cwd=CODE)


# --------------------------------------------------------------------------- #
# 3. Train
# --------------------------------------------------------------------------- #
def run(model, extra=""):
    """Train one model, printing only the interesting log lines."""
    cmd = f"{sys.executable} train.py --model {model} --epochs 20 --eval-test {extra}"
    p = subprocess.Popen(cmd.split(), cwd=CODE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        if re.match(r"epoch\s+(5|10|15|20) ", line) or any(
                k in line for k in ("TEST", "best val", "Error", "Traceback", "device")):
            print(model, "|", line.strip()[:170])
    p.wait()


def train_all():
    # baselines (verbose output)
    sh([sys.executable, "train.py", "--model", "lstm", "--epochs", "20", "--eval-test"], cwd=CODE)
    sh([sys.executable, "train.py", "--model", "fastvit", "--epochs", "12",
        "--lr", "1e-4", "--eval-test"], cwd=CODE)
    sh([sys.executable, "ml_baselines.py", "--model", "logreg", "--eval-test"], cwd=CODE)

    # first batch of extra models, then the second batch
    # (cnn and spec_r18 had not been trained before, so they're included here)
    for m in ["resnet", "inception", "tcn", "secnn", "cnntrans", "spec"]:
        run(m)
    for m in ["cnn", "spec_r18", "seresnet", "inceptionres",
              "bigru", "bilstm", "convnext", "dscnn", "spec_eff"]:
        run(m)


# --------------------------------------------------------------------------- #
# 4. Final comparison on the test set
# --------------------------------------------------------------------------- #
def compare():
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(CODE))
    os.chdir(CODE)
    import train
    from dataloader import EKGDataset, load_ptbxl, split_by_fold

    assert torch.cuda.is_available(), "No CUDA GPU"
    dev = torch.device("cuda")

    # same calls train.py makes (load_ptbxl -> split_by_fold -> EKGDataset)
    signals, labels, folds = load_ptbxl(sampling_rate=100)
    (_, _), (_, _), (X_test, y_test) = split_by_fold(signals, labels, folds)
    print("test set:", len(X_test))
    loader = DataLoader(EKGDataset(X_test, y_test), batch_size=128, shuffle=False, num_workers=0)

    @torch.no_grad()
    def predict(model):
        model.eval()
        P, Y = [], []
        for x, y in loader:
            x = x.to(dev).float()
            if x.shape[1] != 12 and x.shape[2] == 12:   # (B,T,12) -> (B,12,T)
                x = x.transpose(1, 2)
            P.append(torch.sigmoid(model(x)).cpu())
            Y.append(y)
        return torch.cat(P).numpy(), torch.cat(Y).numpy()

    rows = []
    for ck in sorted(glob.glob(str(REPO / "checkpoints" / "*_best.pt"))):
        name = os.path.basename(ck).replace("_best.pt", "")
        if name not in train.MODELS:
            continue
        model = train.MODELS[name]().to(dev)
        state = torch.load(ck, map_location=dev)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        model.load_state_dict(state)

        P, Y = predict(model)
        pred = (P >= 0.5).astype(int)
        row = {
            "model": name,
            "params": sum(q.numel() for q in model.parameters()),
            "macro_AUC": roc_auc_score(Y, P, average="macro"),
            "macro_PR_AUC": average_precision_score(Y, P, average="macro"),
            "accuracy": (pred == Y).mean(),                 # per-label accuracy
            "exact_match_acc": (pred == Y).all(1).mean(),   # all 5 labels correct
            "macro_F1": f1_score(Y, pred, average="macro", zero_division=0),
        }
        for i, c in enumerate(CLASSES):
            row[f"AUC_{c}"] = roc_auc_score(Y[:, i], P[:, i])
        rows.append(row)
        print(f"{name:12s} test macro AUC {row['macro_AUC']:.3f}")   # should match the TEST line from training

    if not rows:
        sys.exit("No checkpoints found - run the train step first.")

    df = pd.DataFrame(rows).sort_values("macro_AUC", ascending=False).reset_index(drop=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(df.round(4).to_string())

    csv_path = BASE / "model_comparison.csv"
    df.to_csv(csv_path, index=False)
    print("saved", csv_path)

    import matplotlib
    matplotlib.use("Agg")           # no display needed; we save to a file
    import matplotlib.pyplot as plt
    ax = df.set_index("model")[["macro_AUC", "macro_PR_AUC", "accuracy", "macro_F1"]].plot.bar(figsize=(13, 5))
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Test-set comparison, all models")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    png_path = BASE / "model_comparison.png"
    plt.savefig(png_path, dpi=150)
    print("saved", png_path)


# --------------------------------------------------------------------------- #
def main():
    global BASE, REPO, CODE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="/content", help="working folder (default: /content)")
    ap.add_argument("--only", choices=["setup", "patch", "train", "compare"],
                    help="run just one stage")
    ap.add_argument("--skip-setup", action="store_true", help="skip pip/clone/download")
    ap.add_argument("--skip-train", action="store_true", help="skip training")
    args = ap.parse_args()

    BASE = Path(args.base).expanduser().resolve()
    REPO = BASE / "Final-Project-Group1"
    CODE = REPO / "Code"
    BASE.mkdir(parents=True, exist_ok=True)

    stages = {"setup": setup, "patch": patch_repo, "train": train_all, "compare": compare}
    if args.only:
        todo = [args.only]
    else:
        todo = ["setup", "patch", "train", "compare"]
        if args.skip_setup:
            todo.remove("setup")
        if args.skip_train:
            todo.remove("train")

    for name in todo:
        print(f"\n===== {name} =====")
        stages[name]()


if __name__ == "__main__":
    main()
