import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN1D(nn.Module):
  """Stack of Conv1d blocks -> global average pool -> linear head.

  Input:  (batch, 12, T)   leads as channels
  Output: (batch, num_classes) raw logits (use BCEWithLogitsLoss, sigmoid only for metrics)
  """

  def __init__(self, in_channels=12, num_classes=5, channels=(32, 64, 128, 128),
               kernel_size=7, dropout=0.3):
    super().__init__()
    layers = []
    prev = in_channels
    for ch in channels:
      layers += [
          nn.Conv1d(prev, ch, kernel_size, padding=kernel_size // 2, bias=False),  # padding keeps length
          nn.BatchNorm1d(ch),
          nn.ReLU(),
          nn.MaxPool1d(2),  # halves the time dimension
      ]
      prev = ch
    self.features = nn.Sequential(*layers)
    self.pool = nn.AdaptiveAvgPool1d(1)  # (batch, C, T') -> (batch, C, 1), works for any T
    self.head = nn.Sequential(
        nn.Flatten(),
        nn.Dropout(dropout),
        nn.Linear(prev, num_classes),
    )

  def forward(self, x):
    return self.head(self.pool(self.features(x)))


class LSTMModel(nn.Module):
  """Optional conv front-end (downsamples time by 4) -> (bi)LSTM -> mean over time -> linear head.

  Input:  (batch, 12, T)   same layout as the CNN, permuted internally
  Output: (batch, num_classes) raw logits
  """

  def __init__(self, in_channels=12, num_classes=5, hidden_size=128, num_layers=2,
               bidirectional=True, downsample=True, dropout=0.3):
    super().__init__()
    if downsample:
      self.frontend = nn.Sequential(
          nn.Conv1d(in_channels, 64, 7, padding=3, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
          nn.Conv1d(64, 64, 7, padding=3, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
      )
      lstm_in = 64
    else:
      self.frontend = nn.Identity()
      lstm_in = in_channels

    self.lstm = nn.LSTM(
        input_size=lstm_in,
        hidden_size=hidden_size,
        num_layers=num_layers,
        batch_first=True,
        bidirectional=bidirectional,
        dropout=dropout if num_layers > 1 else 0.0,
    )
    out_dim = hidden_size * (2 if bidirectional else 1)
    self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(out_dim, num_classes))

  def forward(self, x):
    x = self.frontend(x)      # (batch, C, T')
    x = x.permute(0, 2, 1)    # (batch, T', C): batch_first LSTM wants time before features
    out, _ = self.lstm(x)     # (batch, T', hidden * directions)
    return self.head(out.mean(dim=1))  # mean-pool over time instead of only the last step


# --------------------------------------------------------------------------- #
# InceptionRes1D: best model from the test_models.py comparison.
# Copied from its extra_models / extra_models2 source; attribute names are kept
# identical so checkpoints trained by that script load with load_state_dict.
# --------------------------------------------------------------------------- #
def conv_bn(cin, cout, k, stride=1, dilation=1):
  """Conv1d (no bias) + BatchNorm1d, padded so stride 1 keeps the length."""
  pad = dilation * (k - 1) // 2
  return nn.Sequential(nn.Conv1d(cin, cout, k, stride, pad, dilation=dilation, bias=False),
                       nn.BatchNorm1d(cout))


class Head(nn.Module):
  """Global average pool over time -> dropout -> linear to class logits."""

  def __init__(self, ch, num_classes, dropout=0.3):
    super().__init__()
    self.net = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                             nn.Linear(ch, num_classes))

  def forward(self, x):
    return self.net(x)


class InceptionBlock(nn.Module):
  """Parallel convs with different kernel sizes (+ a max-pool branch), concatenated.

  At 100 Hz, kernels 3 / 7 / 15 see 30 / 70 / 150 ms: roughly QRS-width up to P/T-wave-width
  features in the same layer. Each branch gets cout // 4 channels.
  """

  def __init__(self, cin, cout, ks=(3, 7, 15)):
    super().__init__()
    b = cout // 4
    self.branches = nn.ModuleList([nn.Conv1d(cin, b, k, padding=k // 2, bias=False) for k in ks])
    self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, b, 1, bias=False))
    self.bn = nn.BatchNorm1d(b * 4)

  def forward(self, x):
    return F.relu(self.bn(torch.cat([br(x) for br in self.branches] + [self.pool(x)], dim=1)))


class InceptionRes(nn.Module):
  """Two inception blocks with a residual (skip) connection around them."""

  def __init__(self, cin, cout):
    super().__init__()
    self.b1 = InceptionBlock(cin, cout)
    self.b2 = InceptionBlock(cout, cout)
    self.skip = conv_bn(cin, cout, 1)  # 1x1 conv so the input matches cout channels

  def forward(self, x):
    return F.relu(self.b2(self.b1(x)) + self.skip(x))


class InceptionRes1D(nn.Module):
  """

  InceptionRes1D model for prject.
  
  Three residual inception stages (each halves time) -> pooled linear head.

  Input:  (batch, 12, T)   leads as channels
  Output: (batch, num_classes) raw logits
  """

  def __init__(self, in_channels=12, num_classes=5):
    super().__init__()
    self.net = nn.Sequential(
        InceptionRes(in_channels, 32), nn.MaxPool1d(2),
        InceptionRes(32, 64), nn.MaxPool1d(2),
        InceptionRes(64, 128), nn.MaxPool1d(2),
        Head(128, num_classes))

  def forward(self, x):
    return self.net(x)


if __name__ == "__main__":
  x = torch.randn(8, 12, 1000) # Random batch to init and check
  for model in (CNN1D(), LSTMModel(), InceptionRes1D()):
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{type(model).__name__}: out {tuple(model(x).shape)}, {n_params:,} params")