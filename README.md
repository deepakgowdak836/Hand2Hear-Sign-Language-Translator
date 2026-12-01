# Hand2Hear: A Sign Language Translator

A wearable assistive communication system built on a **Raspberry Pi 5** that translates **25 static hand poses** into spoken sentences in real time. The system combines five resistive flex sensors read via an **MCP3008 ADC** with machine learning classifiers (**Random Forest** & **ANN**) and a complementary **YOLO** camera detector, outputting clear voice audio via **eSpeak NG** and PulseAudio.

---

## Team & Guidance
* **Project Team:** Alka Ajesh V P, Aryan Surya, Deepak Gowda K, Keerthana K
* **Project Guide:** Dr. Nataraju A B, Associate Professor, Dept. of Electronics & Communication Engineering, Acharya Institute of Technology

---

## Hardware Prototype & System Architecture

### Wearable Smart Glove Prototype
![Smart Glove Prototype](images/Glove.jpeg)

### System Block Diagram
![System Block Diagram](images/Block_diagram.png)

### Operational Flowchart
![Operational Flowchart](images/Glove_Flowchart.png)

### 25 Supported Hand Poses Reference Chart
![25 Smart Glove Hand Poses](images/Hand_Poses_Chart.png)

---

## Hardware Components
* **Raspberry Pi 5** (Raspberry Pi OS, 32 GB microSD card, 5V power supply)
* **5 Resistive Flex Sensors** (2.2-inch) wired in 10kΩ voltage-divider configurations
* **MCP3008** 10-bit 8-channel SPI Analog-to-Digital Converter
* **Raspberry Pi CSI Camera Module** (640 × 480 resolution capture)
* **Bluetooth / External Speaker** for real-time speech output

---

## Repository Structure
* `images/` — Hardware prototype photo (`Glove.jpeg`), system block diagram (`Block_diagram.png`), software flowchart (`Glove_Flowchart.png`), and 25 hand poses reference chart (`Hand_Poses_Chart.png`).
* `rpi_final.py` / `raspi_test.py` / `Main_testing.py` — Raspberry Pi hardware interfacing and real-time gesture classification scripts.
* `recod_samples.py` — Data logging script for capturing 5-channel MCP3008 flex sensor voltages into CSV datasets.
* `train.py` / `train_ann.py` / `Training_code.py` — Model training and evaluation pipelines for Random Forest and Multi-Layer Perceptron (ANN) classifiers.
* `gesture_randomforest_model.pkl` — Trained Random Forest classifier (300 trees).
* `gesture_ann_model*.pkl` — Trained Artificial Neural Network models.
* `gesture_scaler6.pkl` / `scaler.pkl` / `scaler5.pkl` — Saved `StandardScaler` feature normalizers.
* `gesture_dataset.csv` (`2`, `3`, `5`) — Recorded 5-channel flex sensor datasets across 25 hand poses.
* `classes.txt` — Class labels for the 25 supported hand poses (`pose_1` to `pose_25`).

---

## Installation & Usage
1. **Install required Python libraries and audio tools on Raspberry Pi OS:**
   ```bash
   pip install ultralytics opencv-python numpy pandas scikit-learn joblib gpiozero spidev
   sudo apt-get install espeak-ng pulseaudio-utils
   ```
2. **Wire the MCP3008 ADC** to SPI0 (`CE0=GPIO8`, `MOSI=GPIO10`, `MISO=GPIO9`, `SCLK=GPIO11`) and connect the 5 flex sensor voltage dividers to analog channels `CH0–CH4`.
3. **Run the real-time inference script:**
   ```bash
   python3 rpi_final.py
   ```
4. Press **`Q`** to safely stop the camera feed and exit the program.
