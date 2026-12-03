# Darwin-Robot (mBot + Raspberry Pi 4)

Autonomous robotics and teleoperation project built with a **Makeblock mBot (BLE)** and a **Raspberry Pi 4**, featuring a real-time web interface, computer vision, autonomous ultrasonic navigation with target face tracking, and custom 3D-printable hardware.

---

## Project Structure

```text
Darwin-Robot/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
├── robot/
│   ├── mbot.py                  # Web teleoperation, hybrid AI (Gemini/local), and voice (Whisper + Piper)
│   └── mbot_recognition.py      # Autonomous ultrasonic navigation + target face tracking
└── hardware-3d/
    ├── robotic-arm/             # Robotic arm and claw (6 .stl parts + full plate + .blend)
    └── mbot-chassis/            # Custom ExoRack chassis for mBot/mCore with speaker & arm mount (.stl + .blend)
```

---

## Software Modes (`robot/`)

### 1. Autonomous Ultrasonic Navigation + Face Tracking (`mbot_recognition.py`)
- Upload a photo of a target person from the web UI (or pass `--photo`).
- **Autonomous ultrasonic exploration:** navigates the room using a median-filtered ultrasonic sensor, scanning left/right to pick the clearest path, detecting dead ends, and recovering from stalls.
- **Target face tracking:** when the USB camera (OpenCV **YuNet + SFace**) recognizes the target person, the robot aligns and drives toward them—routing around intermediate obstacles if needed—and stops at the configured distance.

```bash
cd robot
python3 mbot_recognition.py
```

Useful flags:
- `--photo path/to/photo.jpg --auto` to load a target photo and start autonomous mode immediately.
- `--no-ble` to test camera and face recognition without connecting to the mBot.

### 2. Teleoperation + Voice & AI Assistant (`mbot.py`)
- Full web dashboard for manual BLE control, live MJPEG video streaming, MP4 recording, local STT (`whisper.cpp`), local TTS (`piper`), and hybrid AI.

```bash
cd robot
python3 mbot.py
```

---

## 3D Hardware (`hardware-3d/`)

All `.stl` files are under 2 MB and support GitHub's built-in interactive 3D viewer:

- **`hardware-3d/robotic-arm/`**
  - `1_P1_Base_Pedestal.stl`
  - `2_P2_Turret_Shoulder.stl`
  - `3_P3_Biceps_Frame.stl`
  - `4_P4_Forearm_Wrist.stl`
  - `5_P5_Claw_Jaw_Left.stl`
  - `6_P6_Claw_Jaw_Right.stl`
  - `Full_Plate_All_6_Parts.stl`
  - `robotic_claw_arm.blend` (Blender source file)
- **`hardware-3d/mbot-chassis/`**
  - `1_Unibody_Chassis_with_Speaker_and_Arm.stl`
  - `2_Lower_Collar_mCore_Mount_NoSupports.stl`
  - `Full_Plate_2Parts_220x220.stl`
  - `mBot_Chassis_ExoRack.blend` (Blender source file)

---

## Raspberry Pi 4 Setup (No Virtual Environment Required)

1. **Clone the repository and install Python dependencies system-wide:**
   ```bash
   git clone https://github.com/GPP010/Darwin-Robot.git
   cd Darwin-Robot
   sudo apt update && sudo apt install -y python3-aiohttp python3-opencv python3-numpy python3-bleak
   ```
   *(Alternatively, using pip directly without a venv: `pip3 install --break-system-packages -r requirements.txt`)*

2. **Configure environment variables:**
   ```bash
   cp .env.example robot/.env
   # Edit robot/.env with your mBot BLE MAC address (and GEMINI_API_KEY if using mbot.py)
   ```

3. **Download the ONNX face recognition models (for `mbot_recognition.py`):**
   ```bash
   mkdir -p robot/models
   curl -fSL -o robot/models/face_detection_yunet_2023mar.onnx \
     https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   curl -fSL -o robot/models/face_recognition_sface_2021dec.onnx \
     https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
   ```

4. **Open the web interface:**
   Once running, open from any device on the same network:
   `http://raspberrypi.local:8080`
