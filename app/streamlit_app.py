# app/streamlit_app.py
import io, sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import soundfile as sf
import librosa

# ensure project root is importable
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.infer import predict
from streamlit_mic_recorder import mic_recorder  # <— new

st.set_page_config(page_title="🎙️ Emotion Recognition (Voice)", layout="centered")
st.title("🎙️ Emotion Recognition from Voice")

def _audio_bytes(y: np.ndarray, sr: int) -> io.BytesIO:
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    buf.seek(0)
    return buf

def _preview_and_predict(path: Path):
    # preview
    try:
        y, sr = sf.read(str(path), always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
    except Exception:
        y, sr = librosa.load(str(path), sr=None, mono=True)
    y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    st.audio(_audio_bytes(y16, 16000), format="audio/wav")

    # predict
    with st.spinner("Analyzing..."):
        preds = predict(str(path), model_path=str(ROOT / "models/deep_cnn.pt"), topk=4)

    st.subheader("Prediction")
    top, prob = preds[0]
    st.markdown(f"**Top:** `{top}` — **{prob*100:.1f}%`**")

    st.subheader("Confidence (all classes)")
    df = pd.DataFrame({"label": [p[0] for p in preds],
                       "confidence": [p[1] for p in preds]}).set_index("label")
    st.bar_chart(df)

tabs = st.tabs(["📁 Upload / Pick", "🎤 Record"])

# -------- Tab 1: Upload or pick saved file --------
with tabs[0]:
    st.write("Upload a **.wav** or pick one you saved in `data/samples/`.")
    samples_dir = ROOT / "data" / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Sidebar picker for saved files
    with st.sidebar:
        st.header("Saved recordings")
        wavs = sorted([p for p in samples_dir.glob("*.wav")])
        choice = st.selectbox("Pick a saved .wav", ["(none)"] + [p.name for p in wavs])
        use_saved = st.button("Analyze selected")

    uploaded = st.file_uploader("Choose a WAV file", type=["wav"])

    if uploaded:
        tmp = ROOT / "tmp_upload.wav"
        raw = uploaded.read()
        y, sr = sf.read(io.BytesIO(raw), always_2d=False)
        sf.write(str(tmp), y, sr)
        _preview_and_predict(tmp)
    elif use_saved and choice != "(none)":
        _preview_and_predict(samples_dir / choice)
    else:
        st.info("Tip: record your own with the **Record** tab, or upload any WAV.")

# -------- Tab 2: Record in browser --------
with tabs[1]:
    st.write("Click **Start recording**, speak for a few seconds, then **Stop** and **Analyze**.")

    # mic_recorder returns a dict when a recording is available:
    # {'bytes': b'WAVDATA...', 'sample_rate': 44100, 'sample_width': 2}
    rec = mic_recorder(
        start_prompt="Start recording",
        stop_prompt="Stop",
        just_once=False,                   # allow multiple takes
        format="wav"                       # get WAV bytes
    )

    if rec and isinstance(rec, dict) and rec.get("bytes"):
        st.success("Recording captured!")
        # Save to a temp path and (optionally) to data/samples
        temp_path = ROOT / "tmp_mic.wav"
        with open(temp_path, "wb") as f:
            f.write(rec["bytes"])

        # Optional save UI
        with st.expander("Save this recording to data/samples"):
            default_name = "myvoice_recorded.wav"
            save_name = st.text_input("Filename", value=default_name)
            if st.button("Save to data/samples"):
                out = (ROOT / "data" / "samples" / save_name)
                out.parent.mkdir(parents=True, exist_ok=True)
                with open(out, "wb") as f:
                    f.write(rec["bytes"])
                st.success(f"Saved: {out}")

        if st.button("Analyze recording"):
            _preview_and_predict(temp_path)
    else:
        st.info("Press **Start recording** to capture audio using your microphone.")
