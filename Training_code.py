#!/usr/bin/env python3

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# SETTINGS
# ============================================================

CSV_FILE = "gesture_samples.csv"

MODEL_FILE = "gesture_model.pkl"

FEATURES = [
    "thumb",
    "index",
    "middle",
    "ring",
    "little"
]

TARGET = "gesture"


# ============================================================
# LOAD DATA
# ============================================================

print("\n========================================")
print(" FLEX GESTURE MODEL TRAINING")
print("========================================")

print("\nLoading dataset...")

data = pd.read_csv(CSV_FILE)

print("\nTotal samples:", len(data))

print("\nSamples per gesture:")
print(data[TARGET].value_counts())


# ============================================================
# REMOVE EMPTY / INVALID ROWS
# ============================================================

data = data.dropna()

X = data[FEATURES]

y = data[TARGET]


# ============================================================
# SPLIT TRAIN / TEST
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples :", len(X_train))
print("Testing samples  :", len(X_test))


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

print("\nTraining model...")

model = RandomForestClassifier(

    n_estimators=300,

    max_depth=None,

    min_samples_split=2,

    min_samples_leaf=1,

    random_state=42,

    n_jobs=-1,

    class_weight="balanced"
)


# ============================================================
# TRAIN
# ============================================================

model.fit(
    X_train,
    y_train
)


# ============================================================
# TEST MODEL
# ============================================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\n========================================")
print(" MODEL RESULT")
print("========================================")

print(
    f"\nAccuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        predictions
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\nConfusion Matrix:\n")

labels = sorted(
    y.unique()
)

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

print(cm_df)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print("\n========================================")
print(" SENSOR IMPORTANCE")
print("========================================")

importance = model.feature_importances_

for sensor, value in zip(
    FEATURES,
    importance
):

    print(
        f"{sensor:10} : {value * 100:.2f}%"
    )


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_FILE
)

print("\n========================================")

print(
    "Model saved:",
    MODEL_FILE
)

print("========================================")
