#!/usr/bin/env python3

import spidev
import csv
import os
import time

# ============================================================
# SETTINGS
# ============================================================

SPI_BUS = 0
SPI_DEVICE = 0

SAMPLE_FILE = "gesture_samples.csv"

# MCP3008 channels
FLEX_CHANNELS = [0, 1, 2, 3, 4]

# Number of samples for each gesture
DEFAULT_SAMPLES = 300

# Delay between samples
SAMPLE_DELAY = 0.05       # 20 samples/second


# ============================================================
# SPI INITIALIZATION
# ============================================================

spi = spidev.SpiDev()
spi.open(SPI_BUS, SPI_DEVICE)

# MCP3008 supports up to around 1.35 MHz at 2.7 V.
# 1 MHz works well with Raspberry Pi.
spi.max_speed_hz = 1000000


# ============================================================
# READ MCP3008
# ============================================================

def read_adc(channel):

    if channel < 0 or channel > 7:
        return 0

    # MCP3008 SPI command
    adc = spi.xfer2([
        1,
        (8 + channel) << 4,
        0
    ])

    value = ((adc[1] & 3) << 8) + adc[2]

    return value


# ============================================================
# READ ALL FIVE FLEX SENSORS
# ============================================================

def read_flex_sensors():

    values = []

    for channel in FLEX_CHANNELS:
        value = read_adc(channel)
        values.append(value)

    return values


# ============================================================
# CREATE CSV FILE
# ============================================================

def initialize_csv():

    if not os.path.exists(SAMPLE_FILE):

        with open(SAMPLE_FILE, "w", newline="") as file:

            writer = csv.writer(file)

            writer.writerow([
                "thumb",
                "index",
                "middle",
                "ring",
                "little",
                "gesture"
            ])

        print("Created:", SAMPLE_FILE)


# ============================================================
# RECORD A GESTURE
# ============================================================

def record_gesture(gesture_name, sample_count):

    print("\n====================================")
    print("GESTURE:", gesture_name)
    print("Samples :", sample_count)
    print("====================================")

    print("\nMake the gesture.")

    for i in range(3, 0, -1):

        print("Starting in", i)
        time.sleep(1)

    print("\nRecording...\n")

    with open(SAMPLE_FILE, "a", newline="") as file:

        writer = csv.writer(file)

        for sample in range(sample_count):

            values = read_flex_sensors()

            writer.writerow([
                values[0],
                values[1],
                values[2],
                values[3],
                values[4],
                gesture_name
            ])

            print(
                f"{sample + 1:03}/{sample_count}  "
                f"Thumb={values[0]:4}  "
                f"Index={values[1]:4}  "
                f"Middle={values[2]:4}  "
                f"Ring={values[3]:4}  "
                f"Little={values[4]:4}"
            )

            time.sleep(SAMPLE_DELAY)

    print("\nGesture recorded successfully.")
    print("Saved to:", SAMPLE_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    initialize_csv()

    print("\n========================================")
    print(" FLEX SENSOR GESTURE DATA COLLECTION")
    print("========================================")

    while True:

        print("\nEnter gesture name.")
        print("Example:")
        print("HELLO")
        print("YES")
        print("NO")
        print("HELP")
        print("THANK_YOU")
        print("STOP")
        print("\nType EXIT to finish.")

        gesture = input("\nGesture name: ").strip()

        if gesture.upper() == "EXIT":
            break

        if not gesture:
            print("Invalid gesture name.")
            continue

        gesture = gesture.upper().replace(" ", "_")

        samples_text = input(
            f"Number of samples [{DEFAULT_SAMPLES}]: "
        ).strip()

        if samples_text:

            try:
                sample_count = int(samples_text)

            except ValueError:
                sample_count = DEFAULT_SAMPLES

        else:
            sample_count = DEFAULT_SAMPLES

        record_gesture(
            gesture,
            sample_count
        )

    spi.close()

    print("\nData collection finished.")


# ============================================================

if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:

        print("\nStopped by user.")

    finally:

        spi.close()
