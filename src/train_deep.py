# src/train_deep.py
from __future__ import annotations
import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.utils.class_weight import compute_class_weight

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LABELS = ["angry","happy","sad","neutral"]

# ------------ Data ------------
class DeepFeatDS(Dataset):
    def __init__(self, split_dir: Path, mean=None, std=None, fit_stats=False):
        X = np.load(split_dir/"deep_X.npy")       # (N, 120, T)
        y = pd.read_csv(split_dir/"deep_y.csv", header=None)[0].values
        # keep only target labels
        idx = [i for i,t in enumerate(y) if t in LABELS]
        self.X = X[idx].astype("float32")
        self.y = np.array([LABELS.index(y[i]) for i in idx], dtype=np.int64)

        # channel-wise standardization (shared across time)
        if fit_stats:
            self.mean = self.X.mean(axis=(0,2), keepdims=True)
            self.std  = self.X.std(axis=(0,2), keepdims=True) + 1e-6
        else:
            self.mean = mean
            self.std  = std
        self.X = (self.X - self.mean) / self.std

    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i])          # (120, T)
        return x, int(self.y[i])

# ------------ SpecAugment ------------
class SpecAugment(nn.Module):
    def __init__(self, freq_mask=8, time_mask=24, num_masks=2):
        super().__init__()
        self.freq_mask = freq_mask
        self.time_mask = time_mask
        self.num_masks = num_masks
    def forward(self, x):                         # x: (B, C, T)
        B, C, T = x.shape
        for b in range(B):
            for _ in range(self.num_masks):
                # freq mask
                f = np.random.randint(0, self.freq_mask+1)
                f0 = np.random.randint(0, max(1, C - f)) if C - f > 0 else 0
                x[b, f0:f0+f, :] = 0
                # time mask
                t = np.random.randint(0, self.time_mask+1)
                t0 = np.random.randint(0, max(1, T - t)) if T - t > 0 else 0
                x[b, :, t0:t0+t] = 0
        return x

# ------------ Model (compact 1D-CNN) ------------
class CNN1D(nn.Module):
    def __init__(self, in_ch=120, n_classes=4):
        super().__init__()
        self.augment = SpecAugment()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes)
        )
    def forward(self, x, train_mode=False):
        if train_mode: x = self.augment(x)
        z = self.net(x)
        return self.head(z)

# ------------ Train/Eval ------------
def epoch_loop(model, loader, crit, opt=None):
    train = opt is not None
    model.train(train)
    total, correct, loss_sum = 0, 0, 0.0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        logits = model(xb, train_mode=train)
        loss = crit(logits, yb)
        if train:
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            pred = logits.argmax(dim=1)
            correct += (pred == yb).sum().item()
            loss_sum += float(loss.item()) * len(yb)
            total += len(yb)
    return loss_sum/total, correct/total

def main():
    root = Path(".")
    train_dir = root/"data/processed/train"
    val_dir   = root/"data/processed/val"
    test_dir  = root/"data/processed/test"
    outdir    = root/"models"; outdir.mkdir(exist_ok=True)

    # Fit stats on train, reuse for val/test
    train_ds = DeepFeatDS(train_dir, fit_stats=True)
    mean, std = train_ds.mean, train_ds.std
    val_ds   = DeepFeatDS(val_dir, mean, std)
    test_ds  = DeepFeatDS(test_dir, mean, std)

    # Class weights (balanced)
    y_train = [y for _, y in DataLoader(train_ds, batch_size=len(train_ds))]
    y_train = torch.cat(y_train).numpy()
    weights = compute_class_weight("balanced", classes=np.arange(len(LABELS)), y=y_train)
    weights = torch.tensor(weights, dtype=torch.float32, device=DEVICE)

    train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, drop_last=False)
    val_dl   = DataLoader(val_ds, batch_size=64, shuffle=False)
    test_dl  = DataLoader(test_ds, batch_size=64, shuffle=False)

    model = CNN1D(in_ch=train_ds.X.shape[1], n_classes=len(LABELS)).to(DEVICE)
    crit  = nn.CrossEntropyLoss(weight=weights)
    opt   = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", patience=3, factor=0.5)

    best_val, best_path, patience, no_improve = 0.0, outdir/"deep_cnn.pt", 8, 0
    for epoch in range(1, 60+1):
        tr_loss, tr_acc = epoch_loop(model, train_dl, crit, opt)
        va_loss, va_acc = epoch_loop(model, val_dl, crit, opt=None)
        sched.step(va_loss)
        print(f"Epoch {epoch:02d} | train acc {tr_acc:.2f} loss {tr_loss:.4f} "
              f"| val acc {va_acc:.2f} loss {va_loss:.4f}")

        if va_acc > best_val:
            best_val = va_acc; no_improve = 0
            torch.save({"state_dict": model.state_dict(),
                        "labels": LABELS,
                        "mean": mean.squeeze().tolist(),
                        "std":  std.squeeze().tolist()}, best_path)
        else:
            no_improve += 1
            if no_improve >= patience: break

    # Final test with best checkpoint
    ckpt = torch.load(best_path, map_location=DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    te_loss, te_acc = epoch_loop(model, test_dl, crit, opt=None)
    print(f"\n✅ Best val acc: {best_val:.2f} | Test acc: {te_acc:.2f}")
    # Save a tiny metadata file too
    with (outdir/"deep_cnn.meta.json").open("w") as f:
        json.dump({"best_val_acc": round(best_val, 4), "test_acc": round(te_acc, 4)}, f)

if __name__ == "__main__":
    main()
