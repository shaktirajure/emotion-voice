# src/dataset_utils.py
from __future__ import annotations
import re, os, random, csv
from pathlib import Path
from typing import List, Dict, Tuple

EMO_MAP_CREMA = {
    "ANG": "angry", "HAP": "happy", "SAD": "sad", "NEU": "neutral",
    # others exist (DIS, FEA); we ignore them for now
}
EMO_MAP_RAVDESS = {
    "01": "neutral", "03": "happy", "04": "sad", "05": "angry",
    # 02 calm, 06 fear, 07 disgust, 08 surprise (ignored now)
}

CHOSEN = {"angry","happy","sad","neutral"}

def parse_crema(path: Path) -> List[Tuple[str,str,str]]:
    """
    Returns list of (filepath, emotion, speaker_id)
    CREMA-D filenames look like: 1001_DFA_ANG_XX.wav or 1016_TIE_HAP_HI.wav
    """
    out = []
    for wav in path.rglob("*.wav"):
        name = wav.stem  # e.g., 1016_DFA_ANG_XX
        parts = name.split("_")
        if len(parts) < 3: continue
        speaker = parts[0]                     # 4-digit id
        emo_code = parts[2]                    # e.g., ANG, HAP, SAD, NEU
        emo = EMO_MAP_CREMA.get(emo_code)
        if emo in CHOSEN:
            out.append((str(wav), emo, speaker))
    return out

def parse_ravdess(path: Path) -> List[Tuple[str,str,str]]:
    """
    RAVDESS filenames: 03-01-05-01-02-01-12.wav
    Field 3 = emotion id. Last field = actor (speaker id).
    """
    out = []
    pat = re.compile(r"(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})")
    for wav in path.rglob("*.wav"):
        m = pat.search(wav.stem)
        if not m: continue
        emo_id = m.group(3)                    # '05' -> angry
        actor = m.group(7)                     # '12' -> speaker
        emo = EMO_MAP_RAVDESS.get(emo_id)
        if emo in CHOSEN:
            out.append((str(wav), emo, actor))
    return out

def make_splits(items: List[Tuple[str,str,str]], seed: int = 7, tvt=(0.7,0.15,0.15)):
    """
    Speaker-wise split: items are (path, label, speaker).
    """
    random.Random(seed).shuffle(items)
    speakers = sorted({s for _,_,s in items})
    random.Random(seed).shuffle(speakers)

    n = len(speakers)
    n_tr = int(tvt[0]*n); n_va = int(tvt[1]*n)
    train_spk = set(speakers[:n_tr])
    val_spk   = set(speakers[n_tr:n_tr+n_va])
    test_spk  = set(speakers[n_tr+n_va:])

    tr, va, te = [], [], []
    for p, y, s in items:
        if s in train_spk: tr.append((p,y,s))
        elif s in val_spk: va.append((p,y,s))
        else: te.append((p,y,s))
    return tr, va, te

def write_csv(rows: List[Tuple[str,str,str]], dest: Path):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path","label","speaker"])
        for r in rows: w.writerow(r)
