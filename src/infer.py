# src/infer.py
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn

from src.extract_features import load_mono, mfcc_stack
from src.train_deep import CNN1D

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_path: str):
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at: {model_path}")

    ckpt = torch.load(str(model_path), map_location=DEVICE)

    labels = ckpt["labels"]
    # Saved as flat lists in train_deep; reshape to (1, C, 1)
    mean = np.array(ckpt["mean"], dtype=np.float32).reshape(1, -1, 1)
    std  = np.array(ckpt["std"],  dtype=np.float32).reshape(1, -1, 1)

    in_ch = mean.shape[1]
    model = CNN1D(in_ch=in_ch, n_classes=len(labels)).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, labels, mean, std


def predict(wav_path: str, model_path: str = "models/deep_cnn.pt", topk: int = 4):
    # Resolve paths & validate
    wav_path = Path(wav_path).expanduser().resolve()
    if not wav_path.exists():
        raise FileNotFoundError(f"WAV not found at: {wav_path}")

    model, labels, mean, std = load_model(model_path)

    # ---- features (C, T) ----
    y = load_mono(str(wav_path))
    feat = mfcc_stack(y)                                # numpy (C, T)

    # standardize with training stats
    x = (feat - mean) / (std + 1e-6)                    # numpy broadcast

    # ---- to torch, FORCE shape (1, C, T) ----
    x = torch.from_numpy(x).float().to(DEVICE)
    if x.ndim == 2:
        # (C, T) -> (1, C, T)
        x = x.unsqueeze(0)
    elif x.ndim == 3 and x.shape[0] == 1:
        # already (1, C, T)
        pass
    elif x.ndim == 3 and x.shape[1] == 1:
        # (B, 1, C, T) shouldn't happen, but safeguard:
        x = x.squeeze(1)
    else:
        # fallback: force (1, C, T)
        x = x.view(1, x.shape[-2], x.shape[-1])

    with torch.no_grad():
        logits = model(x, train_mode=False)
        probs = torch.softmax(logits, dim=1).cpu().numpy().ravel()

    order = probs.argsort()[::-1][:topk]
    return [(labels[i], float(probs[i])) for i in order]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", required=True, help="Path to a .wav file")
    ap.add_argument("--model", default="models/deep_cnn.pt", help="Path to model .pt")
    args = ap.parse_args()

    preds = predict(args.wav, args.model)
    print(json.dumps(preds, indent=2))
