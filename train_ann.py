# ==========================================================
# HAND GESTURE RECOGNITION USING ANN
# Improved MLP Training for 5 Flex Sensors / 25 Gestures
# ==========================================================

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================================
# 1. CONFIGURATION
# ==========================================================

DATASET_FILE = "gesture_dataset5.csv"
MODEL_FILE = "gesture_ann_model6.pkl"
SCALER_FILE = "gesture_scaler6.pkl"

RANDOM_STATE = 42
NUM_CLASSES = 25

BASE_FEATURES = [
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky"
]


# ==========================================================
# 2. LOAD DATASET
# ==========================================================

print("=" * 70)
print("       IMPROVED ANN TRAINING - 25 HAND GESTURES")
print("=" * 70)

df = pd.read_csv(DATASET_FILE)

print("\nDataset loaded successfully")
print("Dataset shape:", df.shape)

# ==========================================================
# 3. CHECK DATA
# ==========================================================

required_columns = BASE_FEATURES + ["label"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# Remove empty rows
df = df.dropna()

# Convert to numeric
for col in required_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna()

# Check labels
labels_present = sorted(df["label"].unique())

print("\nLabels present:")
print(labels_present)

if not all(1 <= int(x) <= 25 for x in labels_present):
    raise ValueError("Labels must be between 1 and 25")

print("\nSamples per gesture:")
print(df["label"].value_counts().sort_index())


# ==========================================================
# 4. RAW SENSOR DATA
# ==========================================================

X_raw = df[BASE_FEATURES].values.astype(np.float32)

# Convert labels 1-25 -> 0-24
y = df["label"].values.astype(int) - 1


# ==========================================================
# 5. FEATURE ENGINEERING
# ==========================================================

def create_features(X):
    """
    Create enhanced features from the five flex sensors.

    Input:
        X = [thumb, index, middle, ring, pinky]

    Output includes:
        - raw values
        - normalized values
        - neighboring finger differences
        - neighboring finger ratios
        - total bend
        - mean
        - standard deviation
        - max
        - min
    """

    X = np.asarray(X, dtype=np.float32)

    eps = 1e-6

    thumb = X[:, 0]
    index = X[:, 1]
    middle = X[:, 2]
    ring = X[:, 3]
    pinky = X[:, 4]

    # ------------------------------------------------------
    # Per-sample normalization
    # ------------------------------------------------------

    sample_min = np.min(X, axis=1, keepdims=True)
    sample_max = np.max(X, axis=1, keepdims=True)

    sample_range = sample_max - sample_min

    X_norm = (X - sample_min) / (sample_range + eps)

    # ------------------------------------------------------
    # Neighbor differences
    # ------------------------------------------------------

    d1 = thumb - index
    d2 = index - middle
    d3 = middle - ring
    d4 = ring - pinky

    # ------------------------------------------------------
    # Neighbor ratios
    # ------------------------------------------------------

    r1 = thumb / (index + eps)
    r2 = index / (middle + eps)
    r3 = middle / (ring + eps)
    r4 = ring / (pinky + eps)

    # Clip ratios so extreme values don't dominate
    r1 = np.clip(r1, -10, 10)
    r2 = np.clip(r2, -10, 10)
    r3 = np.clip(r3, -10, 10)
    r4 = np.clip(r4, -10, 10)

    # ------------------------------------------------------
    # Overall hand information
    # ------------------------------------------------------

    total_bend = np.sum(X, axis=1)

    mean_bend = np.mean(X, axis=1)
    std_bend = np.std(X, axis=1)
    max_bend = np.max(X, axis=1)
    min_bend = np.min(X, axis=1)

    # ------------------------------------------------------
    # Maximum and minimum finger relationships
    # ------------------------------------------------------

    max_index = np.argmax(X, axis=1)
    min_index = np.argmin(X, axis=1)

    # One-hot style representation of max/min finger
    max_onehot = np.zeros((len(X), 5), dtype=np.float32)
    min_onehot = np.zeros((len(X), 5), dtype=np.float32)

    rows = np.arange(len(X))

    max_onehot[rows, max_index] = 1.0
    min_onehot[rows, min_index] = 1.0

    # ------------------------------------------------------
    # Combine all features
    # ------------------------------------------------------

    features = np.column_stack([
        # Original sensors
        X,

        # Normalized sensors
        X_norm,

        # Differences
        d1,
        d2,
        d3,
        d4,

        # Ratios
        r1,
        r2,
        r3,
        r4,

        # Overall
        total_bend,
        mean_bend,
        std_bend,
        max_bend,
        min_bend,

        # Maximum finger
        max_onehot,

        # Minimum finger
        min_onehot
    ])

    return features.astype(np.float32)


X_features = create_features(X_raw)

print("\nOriginal features:", X_raw.shape[1])
print("Engineered features:", X_features.shape[1])


# ==========================================================
# 6. TRAIN / TEST SPLIT
# ==========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples :", len(X_test))


# ==========================================================
# 7. TRAINING DATA AUGMENTATION
# ==========================================================
#
# Add a small amount of sensor noise ONLY to training data.
# This helps the ANN handle small real-world sensor variation.
#

rng = np.random.default_rng(RANDOM_STATE)

augmentation_copies = 2

augmented_X = [X_train]
augmented_y = [y_train]

# Estimate feature scale
feature_std = np.std(X_train, axis=0)

# Avoid zero noise for constant features
feature_std[feature_std < 1e-6] = 1.0

for copy_num in range(augmentation_copies):

    noise = rng.normal(
        loc=0.0,
        scale=0.02 * feature_std,
        size=X_train.shape
    )

    X_aug = X_train + noise

    augmented_X.append(X_aug)
    augmented_y.append(y_train.copy())

X_train_aug = np.vstack(augmented_X)
y_train_aug = np.concatenate(augmented_y)

print("\nTraining samples after augmentation:", len(X_train_aug))


# ==========================================================
# 8. SCALE FEATURES
# ==========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train_aug)
X_test_scaled = scaler.transform(X_test)

# Save scaler
joblib.dump(scaler, SCALER_FILE)

print(f"\nScaler saved -> {SCALER_FILE}")


# ==========================================================
# 9. TRAIN MULTIPLE ANN CONFIGURATIONS
# ==========================================================

architectures = [

    (128, 64, 32),

    (256, 128, 64),

    (256, 128, 64, 32),

    (128, 128, 64),

    (256, 256, 128, 64)
]

best_model = None
best_accuracy = 0.0
best_architecture = None

print("\n")
print("=" * 70)
print("TRAINING MULTIPLE ANN ARCHITECTURES")
print("=" * 70)

for architecture in architectures:

    print("\n--------------------------------------------------")
    print("Architecture:", architecture)
    print("--------------------------------------------------")

    model = MLPClassifier(
        hidden_layer_sizes=architecture,

        activation="relu",

        solver="adam",

        alpha=0.0005,

        batch_size=64,

        learning_rate="adaptive",

        learning_rate_init=0.0005,

        max_iter=1000,

        early_stopping=True,

        validation_fraction=0.15,

        n_iter_no_change=30,

        tol=1e-5,

        random_state=RANDOM_STATE,

        verbose=False
    )

    model.fit(X_train_scaled, y_train_aug)

    predictions = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, predictions)

    print(f"Test Accuracy: {acc * 100:.2f}%")
    print("Iterations:", model.n_iter_)

    if acc > best_accuracy:

        best_accuracy = acc
        best_model = model
        best_architecture = architecture


# ==========================================================
# 10. BEST MODEL
# ==========================================================

print("\n")
print("=" * 70)
print("BEST ANN MODEL")
print("=" * 70)

print("Best architecture:", best_architecture)
print(f"Best test accuracy: {best_accuracy * 100:.2f}%")


# ==========================================================
# 11. FINAL PREDICTION
# ==========================================================

y_pred = best_model.predict(X_test_scaled)

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        labels=np.arange(NUM_CLASSES),
        target_names=[f"Pose {i}" for i in range(1, 26)],
        zero_division=0
    )
)


# ==========================================================
# 12. CONFUSION MATRIX
# ==========================================================

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=np.arange(NUM_CLASSES)
)

print("\nConfusion Matrix:\n")
print(cm)


# ==========================================================
# 13. PER-CLASS ACCURACY
# ==========================================================

print("\n")
print("=" * 70)
print("PER-GESTURE ACCURACY")
print("=" * 70)

for i in range(NUM_CLASSES):

    total = np.sum(y_test == i)

    if total == 0:
        continue

    correct = np.sum(
        (y_test == i) &
        (y_pred == i)
    )

    accuracy = correct / total * 100

    print(
        f"Gesture {i + 1:2d}: "
        f"{accuracy:6.2f}% "
        f"({correct}/{total})"
    )


# ==========================================================
# 14. SAVE BEST MODEL
# ==========================================================

joblib.dump(best_model, MODEL_FILE)

print("\n")
print("=" * 70)
print("MODEL SAVED")
print("=" * 70)

print(f"Model  -> {MODEL_FILE}")
print(f"Scaler -> {SCALER_FILE}")


# ==========================================================
# 15. TEST FUNCTION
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


def predict_gesture(
    thumb_val,
    index_val,
    middle_val,
    ring_val,
    pinky_val
):

    raw_sample = np.array([[
        thumb_val,
        index_val,
        middle_val,
        ring_val,
        pinky_val
    ]], dtype=np.float32)

    # Create EXACTLY the same features used during training
    feature_sample = create_features(raw_sample)

    # Scale using training scaler
    scaled_sample = scaler.transform(feature_sample)

    # Probability
    probabilities = best_model.predict_proba(scaled_sample)[0]

    predicted_index = int(np.argmax(probabilities))

    confidence = probabilities[predicted_index]

    gesture_id = predicted_index + 1

    sentence = gesture_sentences.get(
        gesture_id,
        f"Gesture {gesture_id}"
    )

    print("\n--------------------------------------------")
    print(f"Predicted Gesture : #{gesture_id}")
    print(f"Confidence        : {confidence * 100:.2f}%")
    print(f"Sentence          : {sentence}")
    print("--------------------------------------------")

    # Print top 3 predictions
    top_indices = np.argsort(probabilities)[::-1][:3]

    print("\nTop 3 Predictions:")

    for idx in top_indices:

        print(
            f"Gesture #{idx + 1:2d} -> "
            f"{probabilities[idx] * 100:.2f}%"
        )

    return gesture_id, confidence


# ==========================================================
# 16. SAMPLE TEST
# ==========================================================

predict_gesture(
    thumb_val=10,
    index_val=16,
    middle_val=66,
    ring_val=75,
    pinky_val=49
)

print("\nTraining complete.")