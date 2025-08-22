# src/train_baseline.py
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump
import matplotlib.pyplot as plt
import seaborn as sns

LABELS = ["angry","happy","sad","neutral"]

def load_split(split_dir: Path):
    X = np.load(split_dir/"base_X.npy")
    y = pd.read_csv(split_dir/"base_y.csv", header=None)[0].values
    return X, y

def main():
    train_dir = Path("data/processed/train")
    val_dir   = Path("data/processed/val")
    test_dir  = Path("data/processed/test")

    Xtr, ytr = load_split(train_dir)
    Xva, yva = load_split(val_dir)
    Xte, yte = load_split(test_dir)

    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xva_s = scaler.transform(Xva)
    Xte_s = scaler.transform(Xte)

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", multi_class="auto", n_jobs=None)
    clf.fit(Xtr_s, ytr)

    def evalsplit(X, y, name):
        yhat = clf.predict(X)
        print(f"\n=== {name} ===")
        print(classification_report(y, yhat, target_names=LABELS, digits=2))
        cm = confusion_matrix(y, yhat, labels=LABELS, normalize="true")
        plt.figure()
        sns.heatmap(cm, annot=True, fmt=".2f", xticklabels=LABELS, yticklabels=LABELS)
        plt.title(f"Confusion Matrix - {name}")
        plt.xlabel("Predicted"); plt.ylabel("True")
        out = Path("models"); out.mkdir(exist_ok=True)
        plt.savefig(out/f"cm_{name}.png", bbox_inches="tight"); plt.close()

    evalsplit(Xva_s, yva, "val")
    evalsplit(Xte_s, yte, "test")

    Path("models").mkdir(exist_ok=True)
    dump({"scaler": scaler, "clf": clf, "labels": LABELS}, "models/baseline_logreg.joblib")
    print("✅ Saved models/baseline_logreg.joblib")

if __name__ == "__main__":
    main()
