print("🔥 TRAINING SCRIPT STARTED 🔥")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

# ===============================
# LOAD DATA
# ===============================
print("📂 Loading features.csv...")
df = pd.read_csv("features.csv")

# Features and labels
X = df[["mean_pitch_hz", "pitch_error_cents", "pitch_variation"]]
y = df["label"]

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# ===============================
# TRAIN / TEST SPLIT
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

# ===============================
# TRAIN MODEL
# ===============================
print("🧠 Training Random Forest model...")
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

# ===============================
# EVALUATION
# ===============================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n✅ Accuracy: {accuracy:.4f}\n")

print("📊 Classification Report:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# ===============================
# SAVE MODEL & ENCODER
# ===============================
joblib.dump(model, "pitch_classifier.pkl")
joblib.dump(encoder, "label_encoder.pkl")

print("💾 Model saved as pitch_classifier.pkl")
print("💾 Label encoder saved as label_encoder.pkl")

print("\n🎉 TRAINING COMPLETE 🎉")
