from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import librosa
import numpy as np
import joblib
import tempfile
import os

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# Load model once
model = joblib.load("pitch_classifier_v2.pkl")
label_encoder = joblib.load("label_encoder_v2.pkl")

EXPECTED_FREQ = 130.81  # C3
SAMPLE_RATE = 44100
IN_TUNE_CENTS_THRESHOLD = 120.0
SLIGHTLY_OFF_CENTS_THRESHOLD = 300.0
# Since this app targets C3 specifically, keep pitch search around that band
# to reduce octave/harmonic lock (e.g., ~245 Hz instead of ~130 Hz).
PITCH_FMIN = 80
PITCH_FMAX = 220

@app.route("/")
def index():
    """Serve the HTML file"""
    return send_file("code.html")

def hz_to_note(frequency):
    """Convert frequency to musical note name"""
    if frequency <= 0:
        return "N/A"
    
    # A4 = 440 Hz
    A4 = 440.0
    C0 = A4 * pow(2, -4.75)
    
    note_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    
    h = round(12 * np.log2(frequency / C0))
    octave = h // 12
    n = h % 12
    
    return note_names[n] + str(octave)

def frequency_to_cents(freq, ref_freq):
    """Calculate pitch deviation in cents"""
    return 1200 * np.log2(freq / ref_freq)

def normalize_pitch(freq):
    while freq > 400:
        freq /= 2
    while freq < 80:
        freq *= 2
    return freq

def note_based_label(freq):
    cents_diff = abs(float(frequency_to_cents(freq, EXPECTED_FREQ)))

    if cents_diff <= IN_TUNE_CENTS_THRESHOLD:
        return "in_tune", cents_diff
    elif cents_diff <= SLIGHTLY_OFF_CENTS_THRESHOLD:
        return "slightly_off", cents_diff
    return "off_tune", cents_diff

def rule_based_confidence(cents_diff):
    """
    Confidence derived from distance to target note C3 (EXPECTED_FREQ).
    Uses the same class buckets as note_based_label():
    - in_tune: diff <= IN_TUNE_CENTS_THRESHOLD
    - slightly_off: IN_TUNE_CENTS_THRESHOLD < diff <= SLIGHTLY_OFF_CENTS_THRESHOLD
    - off_tune: diff > SLIGHTLY_OFF_CENTS_THRESHOLD
    """
    diff = float(max(0.0, cents_diff))

    if diff <= IN_TUNE_CENTS_THRESHOLD:
        # 0 -> 100, threshold -> 80
        score = 100.0 - (diff / IN_TUNE_CENTS_THRESHOLD) * 20.0
    elif diff <= SLIGHTLY_OFF_CENTS_THRESHOLD:
        # in-tune boundary -> 79, slightly-off boundary -> 50
        width = SLIGHTLY_OFF_CENTS_THRESHOLD - IN_TUNE_CENTS_THRESHOLD
        score = 79.0 - ((diff - IN_TUNE_CENTS_THRESHOLD) / width) * 29.0
    else:
        # beyond slightly-off: decay from 49 toward 0 over next ~400 cents
        score = max(0.0, 49.0 - ((diff - SLIGHTLY_OFF_CENTS_THRESHOLD) / 400.0) * 49.0)

    return round(score, 1)

def extract_features(y, sr):
    """Extract pitch features for model prediction"""
    # Browser recordings often contain leading/trailing silence.
    # Trim first so pitch estimate tracks sung region, not silence/noise.
    y_trimmed, _ = librosa.effects.trim(y, top_db=25)
    if len(y_trimmed) > int(0.2 * sr):
        y = y_trimmed

    f0 = librosa.yin(
        y,
        fmin=PITCH_FMIN,
        fmax=PITCH_FMAX,
        sr=sr
    )

    # Keep only voiced/high-energy frames for stable pitch.
    rms = librosa.feature.rms(y=y).flatten()
    valid_len = min(len(f0), len(rms))
    f0 = f0[:valid_len]
    rms = rms[:valid_len]
    energy_threshold = 0.2 * float(np.max(rms)) if len(rms) else 0.0
    voiced_mask = (~np.isnan(f0)) & (rms >= energy_threshold)
    f0 = f0[voiced_mask]

    if len(f0) < 20:
        # Fallback: use all non-NaN frames if voiced mask became too strict.
        f0_all = librosa.yin(y, fmin=PITCH_FMIN, fmax=PITCH_FMAX, sr=sr)
        f0_all = f0_all[~np.isnan(f0_all)]
        if len(f0_all) < 20:
            return None, [], None, None
        f0 = f0_all

    mean_pitch = normalize_pitch(float(np.median(f0)))
    pitch_variation = np.std(f0)
    pitch_error_cents = frequency_to_cents(mean_pitch, EXPECTED_FREQ)

    # Keep a compact contour for frontend graph rendering.
    # Use interpolation instead of stride downsampling to avoid aliasing/distortion.
    contour = f0.astype(float)
    if len(contour) >= 2:
        target_points = 180
        old_x = np.linspace(0.0, 1.0, len(contour))
        new_x = np.linspace(0.0, 1.0, target_points)
        contour = np.interp(new_x, old_x, contour)
    contour = np.clip(contour, 60, 300)

    label, cents_diff = note_based_label(mean_pitch)
    return (
        np.array([[mean_pitch, pitch_error_cents, pitch_variation]]),
        contour.astype(float).tolist(),
        label,
        cents_diff,
    )

def classification_to_confidence(classification, probabilities):
    """
    Convert classification and model confidence to percentage score
    """
    max_prob = np.max(probabilities) * 100
    
    # Map classification to confidence ranges
    if classification == "in_tune":
        # in_tune: 80-100%
        confidence = 80 + (max_prob / 100) * 20
    elif classification == "slightly_off":
        # slightly_off: 50-79%
        confidence = 50 + (max_prob / 100) * 29
    else:  # off_tune
        # off_tune: 0-49%
        confidence = (max_prob / 100) * 49
    
    return round(confidence, 1)

@app.route("/analyze", methods=["POST"])
def analyze_audio():
    try:
        if "audio" not in request.files:
            return jsonify({"error": "No audio file received"}), 400

        audio = request.files["audio"]

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            audio.save(tmp.name)
            path = tmp.name

        # Load audio
        y, sr = librosa.load(path, sr=SAMPLE_RATE)
        
        # Extract features for model
        features, pitch_contour, classification, cents_diff = extract_features(y, sr)
        
        os.remove(path)

        if features is None:
            return jsonify({
                "average_pitch": 0,
                "note": "No pitch detected",
                "confidence_score": 0,
                "classification": "off_tune",
                "status": "No pitch detected",
                "pitch_contour": []
            })

        avg_pitch = float(features[0][0])
        
        # Get the note name from frequency
        note = hz_to_note(avg_pitch)
        
        # Rule-based confidence from semitone distance (same logic family as app_1.py).
        confidence = rule_based_confidence(cents_diff)
        
        # Create user-friendly status message
        status_map = {
            "in_tune": "In Tune",
            "slightly_off": "Slightly Off",
            "off_tune": "Off Tune"
        }
        status = status_map.get(classification, "Unknown")

        return jsonify({
            "average_pitch": round(avg_pitch, 2),
            "note": note,
            "confidence_score": confidence,
            "classification": classification,
            "status": status,
            "pitch_contour": pitch_contour,
            "distance_cents": round(float(cents_diff), 1)
        })

    except Exception as e:
        message = str(e).strip() or repr(e)
        return jsonify({"error": f"Audio decode/analysis failed: {message}"}), 500


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
