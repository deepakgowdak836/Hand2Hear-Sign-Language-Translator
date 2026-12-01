#!/usr/bin/env python3

import spidev
import time
import joblib
import numpy as np
import pyttsx3

from collections import deque, Counter


# ============================================================
# SETTINGS
# ============================================================

MODEL_FILE = "gesture_model.pkl"

SPI_BUS = 0
SPI_DEVICE = 0

FLEX_CHANNELS = [
    0,
    1,
    2,
    3,
    4
]


# Minimum model probability required
CONFIDENCE_THRESHOLD = 0.75


# Number of ADC readings averaged
ADC_AVERAGE_SAMPLES = 5


# Store recent gesture predictions
PREDICTION_WINDOW = 10


# At least this many predictions must agree
MIN_MATCHES = 7


# Delay between predictions
LOOP_DELAY = 0.10


# Time before same gesture can speak again
VOICE_COOLDOWN = 2.0


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

print("\nLoading gesture model...")

model = joblib.load(
    MODEL_FILE
)

print("Model loaded successfully.")


# ============================================================
# SPI SETUP
# ============================================================

spi = spidev.SpiDev()

spi.open(
    SPI_BUS,
    SPI_DEVICE
)

spi.max_speed_hz = 1000000


# ============================================================
# VOICE INITIALIZATION
# ============================================================

engine = pyttsx3.init()

engine.setProperty(
    "rate",
    150
)

engine.setProperty(
    "volume",
    1.0
)


# ============================================================
# MCP3008 READ
# ============================================================

def read_adc(channel):

    adc = spi.xfer2([
        1,
        (8 + channel) << 4,
        0
    ])

    value = (
        ((adc[1] & 3) << 8)
        + adc[2]
    )

    return value


# ============================================================
# AVERAGE SENSOR READING
# ============================================================

def read_average(channel):

    readings = []

    for _ in range(
        ADC_AVERAGE_SAMPLES
    ):

        value = read_adc(channel)

        readings.append(value)

        time.sleep(0.002)

    return int(
        np.mean(readings)
    )


# ============================================================
# READ FIVE FLEX SENSORS
# ============================================================

def read_flex_sensors():

    values = []

    for channel in FLEX_CHANNELS:

        value = read_average(
            channel
        )

        values.append(value)

    return values


# ============================================================
# SPEAK GESTURE
# ============================================================

def speak_gesture(gesture):

    text = gesture.replace(
        "_",
        " "
    )

    print(
        "\nVOICE:",
        text
    )

    engine.say(text)

    engine.runAndWait()


# ============================================================
# MAIN
# ============================================================

def main():

    prediction_history = deque(
        maxlen=PREDICTION_WINDOW
    )

    last_spoken_gesture = None

    last_voice_time = 0

    print("\n========================================")
    print(" REAL-TIME HAND GESTURE RECOGNITION")
    print("========================================")

    print("\nPress CTRL+C to stop.\n")


    while True:

        # ------------------------------------------
        # READ FLEX SENSORS
        # ------------------------------------------

        sensor_values = read_flex_sensors()

        input_data = np.array(
            [sensor_values]
        )


        # ------------------------------------------
        # MODEL PREDICTION
        # ------------------------------------------

        predicted_gesture = model.predict(
            input_data
        )[0]


        # ------------------------------------------
        # PREDICTION PROBABILITY
        # ------------------------------------------

        probabilities = model.predict_proba(
            input_data
        )[0]

        max_probability = np.max(
            probabilities
        )


        # ------------------------------------------
        # PRINT SENSOR VALUES
        # ------------------------------------------

        print(
            f"Thumb:{sensor_values[0]:4} "
            f"Index:{sensor_values[1]:4} "
            f"Middle:{sensor_values[2]:4} "
            f"Ring:{sensor_values[3]:4} "
            f"Little:{sensor_values[4]:4}",
            end=""
        )


        # ------------------------------------------
        # CONFIDENCE CHECK
        # ------------------------------------------

        if max_probability >= CONFIDENCE_THRESHOLD:

            prediction_history.append(
                predicted_gesture
            )

            print(
                f"  -> {predicted_gesture} "
                f"{max_probability * 100:.1f}%"
            )

        else:

            prediction_history.append(
                "UNKNOWN"
            )

            print(
                f"  -> UNKNOWN "
                f"{max_probability * 100:.1f}%"
            )


        # ------------------------------------------
        # CHECK STABLE GESTURE
        # ------------------------------------------

        if len(prediction_history) == PREDICTION_WINDOW:

            counts = Counter(
                prediction_history
            )

            stable_gesture, count = counts.most_common(
                1
            )[0]


            # --------------------------------------
            # VALID GESTURE
            # --------------------------------------

            if (
                stable_gesture != "UNKNOWN"
                and
                count >= MIN_MATCHES
            ):

                current_time = time.time()


                # ----------------------------------
                # NEW GESTURE
                # ----------------------------------

                if stable_gesture != last_spoken_gesture:

                    print(
                        "\n================================"
                    )

                    print(
                        "GESTURE DETECTED:",
                        stable_gesture
                    )

                    print(
                        "Votes:",
                        count,
                        "/",
                        PREDICTION_WINDOW
                    )

                    print(
                        "================================"
                    )

                    speak_gesture(
                        stable_gesture
                    )

                    last_spoken_gesture = stable_gesture

                    last_voice_time = current_time


                # ----------------------------------
                # SAME GESTURE AFTER COOLDOWN
                # ----------------------------------

                elif (
                    current_time
                    - last_voice_time
                    > VOICE_COOLDOWN
                ):

                    # Do not repeatedly speak while
                    # user continuously holds gesture.
                    pass


            # --------------------------------------
            # RESET WHEN HAND POSITION CHANGES
            # --------------------------------------

            elif stable_gesture == "UNKNOWN":

                last_spoken_gesture = None


        time.sleep(
            LOOP_DELAY
        )


# ============================================================
# PROGRAM
# ============================================================

try:

    main()


except KeyboardInterrupt:

    print(
        "\n\nGesture recognition stopped."
    )


finally:

    spi.close()

    engine.stop()
