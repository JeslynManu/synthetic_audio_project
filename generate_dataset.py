import numpy as np
from scipy.io.wavfile import write
import os
import random

# =========================
# CONFIGURATION
# =========================
SAMPLE_RATE = 44100       # CD quality
DURATION = 3.0            # seconds
AMPLITUDE = 0.5
NUM_FILES_PER_CLASS = 100

BASE_DIR = "synthetic_dataset"

# Frequencies (Hz)
C3 = 130.81
B3 = 246.94
D3 = 146.83

# =========================
# HELPER FUNCTIONS
# =========================
def generate_sine_wave(freq, duration, sr):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    return AMPLITUDE * np.sin(2 * np.pi * freq * t)

def save_audio(signal, filepath):
    write(filepath, SAMPLE_RATE, signal.astype(np.float32))

def ensure_dirs():
    for folder in ["in_tune", "slightly_off", "off_tune"]:
        os.makedirs(os.path.join(BASE_DIR, folder), exist_ok=True)

# =========================
# DATA GENERATION
# =========================
def generate_in_tune():
    folder = os.path.join(BASE_DIR, "in_tune")
    for i in range(NUM_FILES_PER_CLASS):
        signal = generate_sine_wave(C3, DURATION, SAMPLE_RATE)
        save_audio(signal, f"{folder}/in_tune_{i}.wav")

def generate_slightly_off():
    folder = os.path.join(BASE_DIR, "slightly_off")
    for i in range(NUM_FILES_PER_CLASS):
        freq = random.uniform(B3, D3)
        signal = generate_sine_wave(freq, DURATION, SAMPLE_RATE)
        save_audio(signal, f"{folder}/slightly_off_{i}.wav")

def generate_off_tune():
    folder = os.path.join(BASE_DIR, "off_tune")
    for i in range(NUM_FILES_PER_CLASS):
        # Either below B3 or above D3
        if random.random() < 0.5:
            freq = random.uniform(60, B3 - 1)
        else:
            freq = random.uniform(D3 + 1, 400)

        signal = generate_sine_wave(freq, DURATION, SAMPLE_RATE)
        save_audio(signal, f"{folder}/off_tune_{i}.wav")

# =========================
# MAIN
# =========================
if __name__ == "__main__":
    ensure_dirs()
    generate_in_tune()
    generate_slightly_off()
    generate_off_tune()
    print("✅ Synthetic audio dataset generated successfully!")