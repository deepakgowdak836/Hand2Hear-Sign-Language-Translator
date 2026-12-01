from collections import deque
import subprocess
import time
from gpiozero import MCP3008
import joblib
import numpy as np
import pandas as pd

# ==========================================================
# 1️⃣ GESTURE TO SENTENCE MAPPING
# ==========================================================
GESTURE_SENTENCES = {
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

# ==========================================================
# 2️⃣ AUDIO (BLUETOOTH SPEAKER) FUNCTION
# ==========================================================
def speak(text):
    # Streams espeak audio directly through PipeWire/ALSA to your default Bluetooth sink
    clean_text = text.replace('"', '').replace("'", "")
    cmd = f'espeak -s 140 --stdout "{clean_text}" | aplay -q'
    subprocess.run(cmd, shell=True)

# ==========================================================
# 3️⃣ HARDWARE & MODEL INITIALIZATION
# ==========================================================
thumb = MCP3008(channel=0)
index = MCP3008(channel=1)
middle = MCP3008(channel=2)
ring = MCP3008(channel=3)
pinky = MCP3008(channel=4)

feature_columns = ["thumb", "index", "middle", "ring", "pinky"]

print("Loading model...")
model = joblib.load("gesture_randomforest_model.pkl")
print("✅ Model loaded successfully!\n")

# Stability and debounce settings
CONFIDENCE_THRESHOLD = 0.70  # Minimum 70% confidence to trigger
HISTORY_LEN = 5              # Must hold pose for 5 consecutive frames (~250ms)
prediction_history = deque(maxlen=HISTORY_LEN)
last_printed_gesture = None

print("=" * 65)
print("🖐️  REAL-TIME GESTURE RECOGNITION WITH BLUETOOTH AUDIO")
print("=" * 65)
print("Hold any of your 25 hand poses to detect and speak...\n")

# ==========================================================
# 4️⃣ MAIN LOOP
# ==========================================================
try:
    while True:
        # Read live ADC values (0 to 1023 scale)
        r0 = int(round(thumb.value * 1023))
        r1 = int(round(index.value * 1023))
        r2 = int(round(middle.value * 1023))
        r3 = int(round(ring.value * 1023))
        r4 = int(round(pinky.value * 1023))

        # Format input dataframe matching model feature names
        sample = pd.DataFrame([[r0, r1, r2, r3, r4]], columns=feature_columns)

        # Get prediction and probabilities
        probabilities = model.predict_proba(sample)[0]
        max_prob = np.max(probabilities)
        pred_label = model.classes_[np.argmax(probabilities)]

        # Filter by confidence threshold
        if max_prob >= CONFIDENCE_THRESHOLD:
            prediction_history.append(pred_label)
        else:
            prediction_history.append(None)

        # Print and speak only when a stable gesture is recognized and has changed
        if len(prediction_history) == HISTORY_LEN and all(p == pred_label for p in prediction_history):
            if pred_label is not None and pred_label != last_printed_gesture:
                sentence = GESTURE_SENTENCES.get(pred_label, f"Gesture #{pred_label}")
                
                print(f"👉 Detected: Gesture #{pred_label:<2} | Confidence: {max_prob * 100:5.1f}%")
                print(f"   📊 Raw Values: [T:{r0:3d}, I:{r1:3d}, M:{r2:3d}, R:{r3:3d}, P:{r4:3d}]")
                print(f"   💬 Speaking: \"{sentence}\"\n")
                
                # Speak through the Bluetooth speaker
                speak(sentence)
                
                last_printed_gesture = pred_label
                prediction_history.clear()

        # Reset trigger lock when returning to neutral / transitioning
        if prediction_history.count(None) >= 3:
            last_printed_gesture = None

        time.sleep(0.05)

except KeyboardInterrupt:
    print("\nProgram stopped.")