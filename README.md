# 🎙️ Emotion Recognition from Voice

An end-to-end deep learning project that detects **human emotions from voice recordings**.  
Built with **PyTorch, Librosa, and Streamlit**, trained on the [RAVDESS dataset](https://zenodo.org/record/1188976).  

---

## 🚀 Features
- 🎤 **Record or upload** your own voice directly in the web app  
- 🧠 **Deep CNN** over MFCC features with SpecAugment (70% val / 66% test accuracy)  
- 📊 Baseline vs. Deep model comparisons  
- 📂 Modular code structure (data → features → model → app)  
- 🖥️ Interactive **Streamlit demo** with live mic recording  

---

## 📂 Project Structure
emotion-voice/
├── app/ # Streamlit app (UI)
│ └── streamlit_app.py
├── data/
│ ├── raw/ # raw datasets (RAVDESS/CREMA-D)
│ ├── interim/ # train/val/test CSV splits
│ └── processed/ # cached features (ignored in git)
├── models/ # saved models + confusion matrices
├── scripts/ # helper scripts (record voice, etc.)
├── src/ # core modules
│ ├── dataset_utils.py
│ ├── extract_features.py
│ ├── train_baseline.py
│ ├── train_deep.py
│ └── infer.py
├── requirements.txt
├── make_splits_and_features.py
└── README.md


---

## 🛠️ Setup

### 1. Clone repository
```bash
git clone https://github.com/<your-username>/emotion-voice.git
cd emotion-voice

### 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate      # Mac/Linux
# .venv\Scripts\activate       # Windows

### 3. Install dependencies
pip install -r requirements.txt

### 4. Download dataset

Download RAVDESS speech audio (Audio_Speech_Actors_01-24.zip) from Zenodo


Unzip into:

data/raw/RAVDESS/



### Usage
Step 1 — Preprocess & create splits
python make_splits_and_features.py


This generates:

data/interim/ → train/val/test CSVs

data/processed/ → cached MFCC features

###Step 2 — Train Baseline
python -m src.train_baseline


Outputs:

Accuracy & F1 per class

Confusion matrices in /models/

Logistic Regression model saved


###Step 3 — Train Deep Model
python -m src.train_deep

Outputs:

Deep CNN trained with SpecAugment

Best model checkpoint → models/deep_cnn.pt

Metrics summary → models/deep_cnn.meta.json

### Step 4 — Run Inference (CLI)
python -m src.infer --wav data/raw/RAVDESS/Actor_01/03-01-01-01-01-01-01.wav


Example output:

[
  ["neutral", 0.82],
  ["happy", 0.10],
  ["sad", 0.05],
  ["angry", 0.03]
]

###Step 5 — Run Streamlit App
streamlit run app/streamlit_app.py


Features:

📁 Upload .wav file → prediction + confidence chart

🎤 Record directly from browser → analyze instantly

💾 Save recordings to data/samples/ for reuse



### Record Your Own Voice

###Record with Python:

pip install sounddevice soundfile
python scripts/record_wav.py --out data/samples/myvoice.wav --secs 5
Then upload it in the Streamlit app.

Results
Model	                                   Val Acc	                      Test Acc
Logistic Regression (MFCC stats)	       ~0.51	                       ~0.58
CNN + SpecAugment (MFCC seq)	           ~0.70	                        ~0.66

Confusion matrices and training logs available in /models/.

Train/test split done by speaker to avoid identity leakage.

###Demo Screenshots
![alt text](image-1.png)



###Highlights for Recruiters

Built from scratch with audio ML pipeline (less common than text/image).

Implemented baseline → deep model → interactive demo.

Deployed Streamlit app with real-time mic recording + prediction.

Well-structured, reproducible codebase for portfolio & interviews.