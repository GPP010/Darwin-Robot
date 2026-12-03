# Darwin-Robot (mBot + Raspberry Pi 4)

Proyecto de robótica autónoma y teleoperación basado en **Makeblock mBot (BLE)** y **Raspberry Pi 4**, con interfaz web en tiempo real, visión por ordenador, seguimiento facial autónomo con navegación por ultrasonidos y piezas 3D personalizadas.

---

## Estructura del proyecto

```text
darwin-robot/
├── README.md
├── .gitignore
├── .env.example
├── requirements.txt
├── robot/
│   ├── mbot.py                  # Teleoperación web, IA híbrida (Gemini/local) y voz (Whisper + Piper)
│   └── mbot_recognition.py      # Navegación autónoma por ultrasonidos + seguimiento facial objetivo
└── hardware-3d/
    ├── brazo-robotico/          # Brazo robótico y pinza (6 piezas .stl + placa completa + .blend)
    └── chasis-mbot/             # Chasis ExoRack para mBot/mCore con soporte de altavoz y brazo (.stl + .blend)
```

---

## Modos de software (`robot/`)

### 1. Navegación autónoma por ultrasonidos + Reconocimiento facial (`mbot_recognition.py`)
- Sube la foto de una persona objetivo desde la interfaz web (o con `--photo`).
- **Exploración autónoma con ultrasonidos:** navega por la habitación filtrando ruido (mediana), esquivando obstáculos con escaneo izquierda/derecha, detectando callejones sin salida y evitando atascos.
- **Seguimiento facial:** cuando la cámara (OpenCV **YuNet + SFace**) reconoce a la persona objetivo, se alinea y conduce hacia ella rodeando obstáculos intermedios hasta detenerse a la distancia configurada.

```bash
cd robot
python3 mbot_recognition.py
```

Opciones útiles:
- `--photo ruta/foto.jpg --auto` para cargar una foto e iniciar en automático al arrancar.
- `--no-ble` para probar cámara y reconocimiento facial sin conectar el mBot.

### 2. Teleoperación + Asistente de voz e IA (`mbot.py`)
- Panel web completo para control manual del mBot por BLE, streaming de vídeo MJPEG, grabación MP4, STT local (`whisper.cpp`), TTS local (`piper`) e IA híbrida.

```bash
cd robot
python3 mbot.py
```

---

## Piezas 3D (`hardware-3d/`)

Todos los archivos `.stl` pesan menos de 2 MB y se pueden previsualizar directamente en 3D desde GitHub:

- **`hardware-3d/brazo-robotico/`**
  - `1_P1_Base_Pedestal.stl`
  - `2_P2_Turret_Shoulder.stl`
  - `3_P3_Biceps_Frame.stl`
  - `4_P4_Forearm_Wrist.stl`
  - `5_P5_Claw_Jaw_Left.stl`
  - `6_P6_Claw_Jaw_Right.stl`
  - `Full_Plate_All_6_Parts.stl` (bandeja completa)
  - `robotic_claw_arm.blend` (archivo fuente Blender)
- **`hardware-3d/chasis-mbot/`**
  - `1_Chasis_Unibody_Completo_con_Altavoz_y_Brazo.stl`
  - `2_Collarin_Inferior_Encaje_mCore_SinSoportes.stl`
  - `Bandeja_Completa_2Piezas_220x220.stl`
  - `mBot_Chasis_ExoRack.blend` (archivo fuente Blender)

---

## Instalación en Raspberry Pi 4

1. **Clonar el repositorio e instalar dependencias Python:**
   ```bash
   git clone https://github.com/GPP010/Darwin-Robot.git
   cd Darwin-Robot
   pip install -r requirements.txt
   ```

2. **Configurar variables de entorno:**
   ```bash
   cp .env.example robot/.env
   # Edita robot/.env con la MAC BLE de tu mBot (y tu GEMINI_API_KEY si usas mbot.py)
   ```

3. **Descargar modelos ONNX de reconocimiento facial (para `mbot_recognition.py`):**
   ```bash
   mkdir -p robot/models
   curl -fSL -o robot/models/face_detection_yunet_2023mar.onnx \
     https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   curl -fSL -o robot/models/face_recognition_sface_2021dec.onnx \
     https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
   ```

4. **Abrir la interfaz web:**
   Con el script en marcha, entra desde cualquier dispositivo en la misma red a:
   `http://raspberrypi.local:8080`
