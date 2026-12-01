# ==========================================================
# HAND GESTURE RECOGNITION USING ARTIFICIAL NEURAL NETWORK (ANN)
# Multi-Layer Perceptron (MLP) Classifier (5 Flex Sensors -> 25 Gestures)
# ==========================================================

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

# ==========================================================
# 1️⃣ LOAD DATASET
# ==========================================================

file_path = "gesture_dataset.csv"
df = pd.read_csv(file_path)

print("✅ Dataset loaded successfully\n")
print(df.head())

# ==========================================================
# 2️⃣ VERIFY COLUMNS
# ==========================================================

expected_columns = ["thumb", "index", "middle", "ring", "pinky", "label"]

for col in expected_columns:
    if col not in df.columns:
        raise Exception(f"Missing column: {col}")

# ==========================================================
# 3️⃣ FEATURES AND LABELS
# ==========================================================

X = df[["thumb", "index", "middle", "ring", "pinky"]]
y = df["label"]

# ==========================================================
# 4️⃣ TRAIN / TEST SPLIT & FEATURE SCALING
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# Neural networks require normalization
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save the fitted scaler for live testing
scaler_file = "scaler.pkl"
joblib.dump(scaler, scaler_file)
print(f"💾 Scaler saved → {scaler_file}")

# ==========================================================
# 5️⃣ BUILD & TRAIN THE NEURAL NETWORK (ANN)
# ==========================================================

print("\n🚀 Training Artificial Neural Network (MLP)...")

# Hidden layers: 128 neurons -> 64 neurons -> 32 neurons
ann_model = MLPClassifier(
    hidden_layer_sizes=(128, 64, 32),
    activation="relu",
    solver="adam",
    alpha=0.0001,
    batch_size=32,
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42,
    early_stopping=True,
    n_iter_no_change=15,
    verbose=True
)

ann_model.fit(X_train_scaled, y_train)

# ==========================================================
# 6️⃣ EVALUATION
# ==========================================================

y_pred = ann_model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)

print(f"\n🎯 ANN Accuracy: {round(acc * 100, 2)}%")

print("\n📋 Classification Report:\n")
print(classification_report(y_test, y_pred))

print("\n📊 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# ==========================================================
# 7️⃣ SAVE TRAINED MODEL
# ==========================================================

model_file = "gesture_ann_model.pkl"
joblib.dump(ann_model, model_file)
print(f"\n💾 Neural Network Model saved → {model_file}")

# ==========================================================
# 8️⃣ TEST PREDICTION FUNCTION
# ==========================================================

gesture_sentences = {
    1: "Hello, how are you?",
    2: "I need some water, please.",
    3: "Please help me.",
    4: "Thank you very much.",
    5: "Yes, I agree.",
    6: "No, I do not want that.",
    7: "I am hungry.",
    8: "Please call the doctor.",
    9: "I want to go to sleep.",
    10: "Where is the washroom?",
    11: "Good morning.",
    12: "Good night.",
    13: "I feel pain here.",
    14: "Please turn on the light.",
    15: "Please turn off the fan.",
    16: "What is the time?",
    17: "I am feeling cold.",
    18: "I am fine.",
    19: "Please wait a moment.",
    20: "Excuse me.",
    21: "I need my medicine.",
    22: "Come here, please.",
    23: "See you later.",
    24: "Please sit down.",
    25: "Have a great day."
}


def predict_gesture_ann(thumb_val, index_val, middle_val, ring_val, pinky_val):
    raw_sample = pd.DataFrame(
        [[thumb_val, index_val, middle_val, ring_val, pinky_val]],
        columns=X.columns
    )

    scaled_sample = scaler.transform(raw_sample)

    prediction = ann_model.predict(scaled_sample)[0]
    probabilities = ann_model.predict_proba(scaled_sample)[0]
    confidence = np.max(probabilities)
    sentence = gesture_sentences.get(prediction, f"Gesture #{prediction}")

    print(f"\n🖐️ Predicted Gesture: #{prediction} (Confidence: {confidence * 100:.2f}%)")
    print(f"🗣️ Mapped Sentence: '{sentence}'")


# ==========================================================
# 9️⃣ SAMPLE TEST
# ==========================================================

predict_gesture_ann(
    thumb_val=6,
    index_val=16,
    middle_val=66,
    ring_val=75,
    pinky_val=49
)
