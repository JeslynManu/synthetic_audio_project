import os
import csv
import numpy as np
import librosa

DATASET_DIR = "synthetic_dataset"
OUTPUT_CSV = "features.csv"
SAMPLE_RATE = 44100
EXPECTED_FREQ = 130.81  # C3

def frequency_to_cents(freq, ref_freq):
    return 1200 * np.log2(freq / ref_freq)

def extract_pitch_features(audio_path):
    y, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    print(f"  Loaded audio: {audio_path}, len={len(y)}")

    f0 = librosa.yin(
        y,
        fmin=60,
        fmax=300,
        sr=sr,
        frame_length=2048,
        hop_length=256
    )

    print(f"  Raw f0 frames: {len(f0)}")

    f0 = f0[~np.isnan(f0)]
    print(f"  Voiced frames: {len(f0)}")

    if len(f0) == 0:
        return None

    mean_pitch = float(np.mean(f0))
    pitch_variation = float(np.std(f0))
    pitch_error_cents = float(frequency_to_cents(mean_pitch, EXPECTED_FREQ))

    print(f"  mean_pitch={mean_pitch:.2f} Hz, cents={pitch_error_cents:.2f}")
    return mean_pitch, pitch_error_cents, pitch_variation

def build_feature_csv():
    print("🚀 Starting feature extraction...")
    rows = []

    for label in ["in_tune", "slightly_off", "off_tune"]:
        label_path = os.path.join(DATASET_DIR, label)
        print(f"\n📂 Folder: {label_path}")

        if not os.path.exists(label_path):
            print("  ❌ Folder missing")
            continue

        files = [f for f in os.listdir(label_path) if f.endswith(".wav")]
        print(f"  🎧 WAV files found: {len(files)}")

        for file in files:
            file_path = os.path.join(label_path, file)
            features = extract_pitch_features(file_path)

            if features is None:
                print("  ⚠️ Pitch not detected, skipping\n")
                continue

            mean_pitch, pitch_error, pitch_var = features
            rows.append([file, mean_pitch, pitch_error, pitch_var, label])

    print(f"\n📊 Total rows collected: {len(rows)}")

    if not rows:
        print("❌ No features extracted — CSV NOT created")
        return

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename",
            "mean_pitch_hz",
            "pitch_error_cents",
            "pitch_variation",
            "label"
        ])
        writer.writerows(rows)

    print(f"✅ CSV created: {OUTPUT_CSV}")

if __name__ == "__main__":
    build_feature_csv()
