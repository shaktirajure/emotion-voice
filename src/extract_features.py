# src/extract_features.py
from __future__ import annotations
import os
from pathlib import Path
import numpy as np
import pandas as pd
import librosa, soundfile as sf
from tqdm import tqdm

CHICAGO_SR = 16000
N_MFCC = 40
WIN = int(0.025 * CHICAGO_SR)  # 25ms
HOP = int(0.010 * CHICAGO_SR)  # 10ms
MAX_FRAMES = 300               # pad/truncate time steps

def load_mono(path: str, sr: int = CHICAGO_SR):
    y, srx = librosa.load(path, sr=sr, mono=True)
    # trim silence
    yt, _ = librosa.effects.trim(y, top_db=30)
    return yt

def mfcc_stack(y: np.ndarray):
    mfcc = librosa.feature.mfcc(y=y, sr=CHICAGO_SR, n_mfcc=N_MFCC, n_fft=WIN, hop_length=HOP)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    feat = np.vstack([mfcc, delta, delta2])           # (120, T)
    # length normalize to MAX_FRAMES
    T = feat.shape[1]
    if T < MAX_FRAMES:
        pad = np.zeros((feat.shape[0], MAX_FRAMES - T), dtype=np.float32)
        feat = np.hstack([feat, pad])
    else:
        feat = feat[:, :MAX_FRAMES]
    return feat.astype(np.float32)

def stats_features(y: np.ndarray):
    mfcc = librosa.feature.mfcc(y=y, sr=CHICAGO_SR, n_mfcc=N_MFCC, n_fft=WIN, hop_length=HOP)
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=WIN, hop_length=HOP)
    cen = librosa.feature.spectral_centroid(y=y, sr=CHICAGO_SR, hop_length=HOP)
    bw  = librosa.feature.spectral_bandwidth(y=y, sr=CHICAGO_SR, hop_length=HOP)
    ro  = librosa.feature.spectral_rolloff(y=y, sr=CHICAGO_SR, hop_length=HOP)
    feats = [
        mfcc.mean(axis=1), mfcc.std(axis=1),
        zcr.mean(axis=1), zcr.std(axis=1),
        cen.mean(axis=1), cen.std(axis=1),
        bw.mean(axis=1),  bw.std(axis=1),
        ro.mean(axis=1),  ro.std(axis=1),
    ]
    v = np.concatenate(feats, axis=0)
    return v.astype(np.float32)  # ~ (40+40+2+2+1+1+1+1+1+1?) actually vectorized; fine.

def run(csv_file: str, out_dir: str):
    df = pd.read_csv(csv_file)
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    deep_X, deep_y = [], []
    base_X, base_y = [], []

    for path, label in tqdm(zip(df["path"], df["label"]), total=len(df)):
        y = load_mono(path)
        deep_X.append(mfcc_stack(y))
        deep_y.append(label)
        base_X.append(stats_features(y))
        base_y.append(label)

    np.save(out/"deep_X.npy", np.stack(deep_X))          # (N, 120, MAX_FRAMES)
    pd.Series(deep_y).to_csv(out/"deep_y.csv", index=False, header=False)

    np.save(out/"base_X.npy", np.stack(base_X))          # (N, D)
    pd.Series(base_y).to_csv(out/"base_y.csv", index=False, header=False)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--split_csv", required=True, help="e.g., data/interim/train.csv")
    ap.add_argument("--out_dir", required=True, help="e.g., data/processed/train/")
    args = ap.parse_args()
    run(args.split_csv, args.out_dir)
