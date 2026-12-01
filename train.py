# ==========================================================
# HAND GESTURE RECOGNITION USING RANDOM FOREST
# Based on 5 Flex Sensors (Thumb, Index, Middle, Ring, Pinky)
# ==========================================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib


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

expected_columns = [
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
    "label"
]

for col in expected_columns:
    if col not in df.columns:
        raise Exception(f"Missing column: {col}")


# ==========================================================
# 3️⃣ FEATURES AND LABEL
# ==========================================================

X = df[
    [
        "thumb",
        "index",
        "middle",
        "ring",
        "pinky"
    ]
]

y = df["label"]


# ==========================================================
# 4️⃣ TRAIN TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================================
# 5️⃣ TRAIN MODEL
# ==========================================================

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# ==========================================================
# 6️⃣ EVALUATION
# ==========================================================

y_pred = model.predict(X_test)

print("\n🎯 Accuracy:",
      round(accuracy_score(y_test, y_pred) * 100, 2), "%")

print("\n📋 Classification Report:\n")
print(classification_report(y_test, y_pred))

print("\n📊 Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# ==========================================================
# 7️⃣ SAVE MODEL
# ==========================================================

model_file = "gesture_randomforest_model.pkl"

joblib.dump(model, model_file)

print(f"\n💾 Model saved → {model_file}")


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


def predict_gesture(thumb_val, index_val, middle_val, ring_val, pinky_val):

    sample = pd.DataFrame(
        [[thumb_val, index_val, middle_val, ring_val, pinky_val]],
        columns=X.columns
    )

    prediction = model.predict(sample)[0]
    sentence = gesture_sentences.get(prediction, f"Gesture {prediction}")

    print(f"\n🖐️ Predicted Gesture: #{prediction}")
    print(f"🗣️ Mapped Sentence: '{sentence}'")


# ==========================================================
# 9️⃣ SAMPLE TEST
# ==========================================================

# Sample test with raw ADC values (0 to 1023 scale)
predict_gesture(
    thumb_val=12,
    index_val=17,
    middle_val=63,
    ring_val=82,
    pinky_val=48
)