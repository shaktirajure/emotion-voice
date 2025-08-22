# make_splits_and_features.py  (place at project root)
from pathlib import Path
from src.dataset_utils import parse_crema, parse_ravdess, make_splits, write_csv
from src.extract_features import run as extract_run

RAW = Path("data/raw")
INTERIM = Path("data/interim")
PROC = Path("data/processed")

all_items = []
crema_dir = RAW / "CREMA-D"
rav_dir   = RAW / "RAVDESS"

if crema_dir.exists():
    all_items += parse_crema(crema_dir)
if rav_dir.exists():
    all_items += parse_ravdess(rav_dir)

assert len(all_items) > 0, "Put WAVs under data/raw/CREMA-D and/or data/raw/RAVDESS"

train, val, test = make_splits(all_items, seed=42)
write_csv(train, INTERIM/"train.csv")
write_csv(val,   INTERIM/"val.csv")
write_csv(test,  INTERIM/"test.csv")

# Features
extract_run(str(INTERIM/"train.csv"), str(PROC/"train"))
extract_run(str(INTERIM/"val.csv"),   str(PROC/"val"))
extract_run(str(INTERIM/"test.csv"),  str(PROC/"test"))
print("✅ Splits and features ready under data/processed/")
