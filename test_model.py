import librosa
import numpy as np
import joblib

# ===============================
# LOAD MODEL & ENCODER
# ===============================
model = joblib.load("pitch_classifier.pkl")
encoder = joblib.load("label_encoder.pkl")

EXPECTED_FREQ = 130.81  # C3
SAMPLE_RATE = 44100

# ===============================
# HELPER FUNCTIONS
# ===============================
def frequency_to_cents(freq, ref_freq):
    return 1200 * np.log2(freq / ref_freq)

def extract_features(audio_path):
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)

    f0 = librosa.yin(
        y,
        fmin=60,
        fmax=300,
        sr=sr,
        frame_length=2048,
        hop_length=256
    )

    f0 = f0[~np.isnan(f0)]
    if len(f0) == 0:
        return None

    mean_pitch = np.mean(f0)
    pitch_variation = np.std(f0)
    pitch_error_cents = frequency_to_cents(mean_pitch, EXPECTED_FREQ)

    return np.array([[mean_pitch, pitch_error_cents, pitch_variation]])

# ===============================
# TEST AUDIO
# ===============================
audio_file = input("Enter path to .wav file: ")

features = extract_features(audio_file)

if features is None:
    print("❌ Could not detect pitch")
else:
    prediction = model.predict(features)
    label = encoder.inverse_transform(prediction)
    print(f"\n🎵 Prediction: {label[0]}")
