import streamlit as st
import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf
import os
import joblib
import serial
import time

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="AI Pitch Accuracy Detector",
    layout="centered"
)

# ===============================
# GLOBAL STYLING (GLASS PANEL)
# ===============================
st.markdown("""
<style>

/* Hide Streamlit chrome */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* App background */
.stApp {
    background: linear-gradient(
        135deg,
        #040824 0%,
        #0b1460 40%,
        #1c2aa8 100%
    );
}

/* Centered glass container */
.block-container {
    max-width: 720px;
    margin-top: 10vh;
    padding: 3rem 3.2rem;
    background: rgba(20, 25, 70, 0.55);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-radius: 22px;
    box-shadow: 0 30px 90px rgba(0,0,0,0.45);
}

/* Typography */
h1 {
    font-size: 2.7rem !important;
    font-weight: 800 !important;
    color: white !important;
}

p, label, span {
    color: #d6dbff !important;
    font-size: 16px;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #7b61ff, #6a52e0);
    color: white;
    border-radius: 10px;
    padding: 10px 26px;
    font-weight: 600;
    border: none;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #8a72ff, #7a63f0);
}

/* Radio buttons */
div[role="radiogroup"] label {
    color: #d6dbff !important;
}

</style>
""", unsafe_allow_html=True)

# ===============================
# CONSTANTS
# ===============================
SAMPLE_RATE = 44100
RECORD_FILE = "recorded.wav"
ESP32_PORT = "COM3"      # 🔴 CHANGE IF NEEDED
ESP32_BAUD = 9600

# ===============================
# ESP32 SERIAL INIT
# ===============================
@st.cache_resource
def init_esp32():
    try:
        esp = serial.Serial(ESP32_PORT, ESP32_BAUD, timeout=1)
        time.sleep(2)
        return esp
    except:
        return None

esp32 = init_esp32()

def send_to_esp32(label):
    if esp32 is None:
        return
    if label == "in_tune":
        esp32.write(b"IN\n")
    elif label == "slightly_off":
        esp32.write(b"SLIGHT\n")
    else:
        esp32.write(b"OFF\n")

# ===============================
# LOAD MODEL (REFERENCE ONLY)
# ===============================
model = joblib.load("pitch_classifier_v2.pkl")

# ===============================
# HELPER FUNCTIONS
# ===============================
def normalize_pitch(freq):
    while freq > 400:
        freq /= 2
    while freq < 80:
        freq *= 2
    return freq

def freq_to_midi(freq):
    return 69 + 12 * np.log2(freq / 440.0)

def note_based_label(freq):
    midi = freq_to_midi(freq)
    nearest_c = round((midi - 60) / 12) * 12 + 60
    diff = abs(midi - nearest_c)

    if diff < 0.5:
        return "in_tune", diff
    elif diff <= 2.0:
        return "slightly_off", diff
    else:
        return "off_tune", diff

def extract_features(y, sr):
    f0 = librosa.yin(y, fmin=60, fmax=400, sr=sr)
    f0 = f0[~np.isnan(f0)]
    if len(f0) < 20:
        return None
    return np.array([[normalize_pitch(np.median(f0)), 0, np.std(f0)]])

# ===============================
# UI CONTENT
# ===============================
st.title("🎤 AI Pitch Accuracy Detector")

st.write(
    "Final classification uses **music-rule based note distance**.\n\n"
    "ML confidence is displayed for reference only."
)

if esp32 is None:
    st.warning("⚠️ ESP32 not detected (LEDs will not update)")

mode = st.radio(
    "Choose test mode:",
    ["🎧 Upload WAV file", "🎙️ Real-time Singing"]
)

# ===============================
# UPLOAD MODE
# ===============================
if mode == "🎧 Upload WAV file":
    uploaded_file = st.file_uploader("Upload a WAV file", type=["wav"])

    if uploaded_file:
        y, sr = librosa.load(uploaded_file, sr=SAMPLE_RATE)
        features = extract_features(y, sr)

        if features is None:
            st.error("❌ Pitch not detected")
            send_to_esp32("off_tune")
        else:
            label, dist = note_based_label(features[0][0])
            confidence = np.max(model.predict_proba(features)[0])

            send_to_esp32(label)

            st.success(f"🎵 Result: **{label}**")
            st.info(f"Distance from nearest C: {dist:.2f} semitones")
            st.info(f"ML confidence (reference only): {confidence:.2f}")

# ===============================
# REAL-TIME MODE
# ===============================
elif mode == "🎙️ Real-time Singing":
    duration = st.slider("Recording duration (seconds)", 2, 6, 3)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("🎙️ Start Recording"):
            recording = sd.rec(
                int(duration * SAMPLE_RATE),
                samplerate=SAMPLE_RATE,
                channels=1
            )
            sd.wait()

            sf.write(RECORD_FILE, recording, SAMPLE_RATE)
            y, sr = librosa.load(RECORD_FILE, sr=SAMPLE_RATE)
            features = extract_features(y, sr)

            if features is None:
                st.error("❌ Pitch not detected")
                send_to_esp32("off_tune")
            else:
                label, dist = note_based_label(features[0][0])
                confidence = np.max(model.predict_proba(features)[0])

                send_to_esp32(label)

                st.success(f"🎵 Result: **{label}**")
                st.info(f"Distance from nearest C: {dist:.2f} semitones")
                st.info(f"ML confidence (reference only): {confidence:.2f}")

    with col2:
        if st.button("🔁 Clear & Record Again"):
            if os.path.exists(RECORD_FILE):
                os.remove(RECORD_FILE)
            send_to_esp32("off_tune")
            st.rerun()
