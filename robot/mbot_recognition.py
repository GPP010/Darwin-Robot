#!/usr/bin/env python3
"""
Darwin-Robot • Navegación Autónoma Inteligente por Ultrasonidos + Reconocimiento Facial.

Sube la foto de una persona desde la web (o pásala con --photo):
- El mBot navega y explora de forma totalmente autónoma usando SOLO el sensor ultrasónico
  (filtro de mediana, escaneo izquierda/derecha para elegir el camino más libre,
  detección de callejones sin salida / atascos y esquiva inteligente de obstáculos).
- Cuando la cámara reconoce a la persona objetivo, se alinea y conduce hasta llegar a ella
  (esquivando obstáculos intermedios si la cara aún está lejos) y se detiene al alcanzarla.
"""

import argparse
import asyncio
import collections
import datetime
import json
import logging
import os
import signal
import ssl
import struct
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from aiohttp import web
from bleak import BleakClient

# Dejar 1 núcleo libre en Raspberry Pi 4 para asyncio/BLE/cámara y 3 para OpenCV ONNX
try:
    cv2.setNumThreads(max(1, min(3, (os.cpu_count() or 4) - 1)))
except Exception:
    pass

# ==============================================================================
# LOGGING Y CONFIGURACIÓN (.env + VARIABLES DE ENTORNO)
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("mbot-recognition")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dotenv_file(path: str) -> None:
    if not os.path.isfile(path):
        return
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                key = k.strip()
                val = v.strip().strip('"').strip("'")
                if key:
                    os.environ.setdefault(key, val)
    except Exception as exc:
        log.warning("[Config] No se pudo leer %s: %s", path, exc)


load_dotenv_file(os.path.join(BASE_DIR, ".env"))


@dataclass(frozen=True)
class RobotConfig:
    mac: str = os.environ.get("MBOT_MAC", "70:3E:97:E3:57:2E")
    char_uuid: str = os.environ.get("MBOT_CHAR", "0000ffe3-0000-1000-8000-00805f9b34fb")
    http_port: int = int(os.environ.get("MBOT_REC_HTTP_PORT", os.environ.get("MBOT_HTTP_PORT", "8080")))
    https_port: int = int(os.environ.get("MBOT_REC_HTTPS_PORT", os.environ.get("MBOT_HTTPS_PORT", "8443")))
    certs_dir: str = os.environ.get("MBOT_CERTS_DIR", os.path.join(BASE_DIR, "certs"))
    models_dir: str = os.path.join(BASE_DIR, "models")
    target_dir: str = os.path.join(BASE_DIR, "target_face")
    watchdog_timeout: float = 1.5
    default_cosine_threshold: float = 0.363


CFG = RobotConfig()
os.makedirs(CFG.models_dir, exist_ok=True)
os.makedirs(CFG.target_dir, exist_ok=True)

YUNET_MODEL = os.path.join(CFG.models_dir, "face_detection_yunet_2023mar.onnx")
SFACE_MODEL = os.path.join(CFG.models_dir, "face_recognition_sface_2021dec.onnx")

# ==============================================================================
# PROTOCOLO MAKEBLOCK mBot (BLE 0xFF 0x55)
# ==============================================================================
IDX_ULTRASONIC = 0x15
PORT_ULTRASONIC = 3

VALID_COMMANDS = {
    "stop", "forward", "back", "left", "right",
    "forward_left", "forward_right", "back_left", "back_right",
}
FORWARD_COMMANDS = {"forward", "forward_left", "forward_right"}


def pkt_motors(left: int, right: int) -> bytes:
    """Paquete Makeblock para los dos motores DC."""
    return bytes([0xFF, 0x55, 0x07, 0x00, 0x02, 0x05]) + struct.pack("<hh", int(left), int(right))


def pkt_read_sensor(idx: int, device_id: int, port: int) -> bytes:
    """Paquete de lectura Makeblock: 0xFF 0x55 [len] [idx] [action=1] [dev] [port]."""
    return bytes([0xFF, 0x55, 0x04, idx, 0x01, device_id, port])


def calculate_motors(cmd: str, speed) -> Tuple[int, int]:
    """Calcula potencias individuales de ruedas según dirección y velocidad (200-255)."""
    try:
        spd = max(200, min(255, int(speed)))
    except (TypeError, ValueError):
        spd = 210

    # Con el peso real de Raspberry Pi 4 + batería + carcasa 3D sobre suelo de terrazo,
    # un pivote por debajo de ~196 PWM se clava sin girar. Garantizamos par de arranque real.
    inner = max(130, int(spd * 0.55))
    turn_v = max(198, min(255, int(spd * 0.96)))

    if cmd == "forward":
        return (-spd, spd)
    if cmd == "back":
        return (spd, -spd)
    if cmd == "forward_left":
        return (-inner, spd)
    if cmd == "forward_right":
        return (-spd, inner)
    if cmd == "back_left":
        return (inner, -spd)
    if cmd == "back_right":
        return (spd, -inner)
    if cmd == "left":
        return (turn_v, turn_v)
    if cmd == "right":
        return (-turn_v, -turn_v)
    return (0, 0)


# ==============================================================================
# DRIVER BLE mBot (CON FILTRO ULTRASÓNICO, WATCHDOG Y FRENO DE EMERGENCIA)
# ==============================================================================
class MbotDriver:
    def __init__(self, mac: str, char_uuid: str, watchdog_timeout: float = 1.5, hard_stop_cm: float = 14.0):
        self.mac = mac
        self.char = char_uuid
        self.client: Optional[BleakClient] = None
        self.connected = False
        self.current_cmd = "stop"
        self.current_speed = 210
        self.current_l = 0
        self.current_r = 0
        self.event = asyncio.Event()
        self.latest_target: Tuple[str, int, Optional[Tuple[int, int]]] = ("stop", 210, None)

        self.watchdog_timeout = watchdog_timeout
        self.last_motion_time = time.monotonic()
        self._last_ble_tx_time = 0.0
        self._last_tx_lr: Tuple[int, int] = (0, 0)

        # Ventana rápida de 3 muestras con ataque inmediato ante obstáculos + tasa de acercamiento
        self._dist_window: collections.deque = collections.deque(maxlen=3)
        self.raw_distance = 999.0
        self.distance = 999.0  # Filtrada (ataque rápido al acercarse, estable al alejarse)
        self.dist_rate_cm_s = 0.0  # Negativo = acercándose a obstáculo
        self.last_distance_time = 0.0

        # Freno de emergencia físico para impedir colisiones aunque el bucle tarde
        self.proximity_alert_enabled = True
        self.proximity_threshold = hard_stop_cm
        self.proximity_alert = False

        self.rx_buffer = bytearray()
        self._stop_requested = False
        self._ble_tx_lock = asyncio.Lock()
        self._last_any_tx_time = 0.0

    def sonar_age_s(self) -> float:
        if self.last_distance_time <= 0.0:
            return 999.0
        return max(0.0, time.monotonic() - self.last_distance_time)

    def _reset_state(self) -> None:
        self.connected = False
        self.current_cmd = "stop"
        self.current_l = 0
        self.current_r = 0
        self._last_tx_lr = (0, 0)
        self._last_ble_tx_time = 0.0
        self.latest_target = ("stop", self.current_speed, None)
        self._dist_window.clear()
        self.raw_distance = 999.0
        self.distance = 999.0
        self.dist_rate_cm_s = 0.0
        self.last_distance_time = 0.0
        self.proximity_alert = False
        self.rx_buffer.clear()

    def request_shutdown(self) -> None:
        self._stop_requested = True
        self.event.set()

    async def run_loop(self) -> None:
        while not self._stop_requested:
            try:
                log.info("[Bluetooth] Conectando a mBot (%s)...", self.mac)
                async with BleakClient(self.mac, timeout=10.0) as client:
                    self.client = client
                    self.connected = True
                    log.info("[Bluetooth] ¡Conectado al mBot con éxito!")

                    try:
                        await self.client.start_notify(self.char, self._on_ble_data)
                        log.info("[Bluetooth] Sensor ultrasónico ACTIVADO.")
                    except Exception as exc:
                        log.warning("[Bluetooth] Aviso suscripción notify: %s", exc)

                    await self._write_raw(pkt_motors(0, 0))
                    self._last_tx_lr = (0, 0)
                    self._last_ble_tx_time = time.monotonic()
                    sensor_task = asyncio.create_task(self._poll_sensors_loop())
                    watchdog_task = asyncio.create_task(self._watchdog_loop())

                    try:
                        while not self._stop_requested and self.client.is_connected:
                            await self.event.wait()
                            self.event.clear()

                            cmd, speed, raw_lr = self.latest_target
                            if raw_lr is not None:
                                left, right = raw_lr
                                is_forward_motion = (left < 0 and right > 0)
                                if self.proximity_alert and is_forward_motion:
                                    cmd = "stop"
                                    left, right = (0, 0)
                            else:
                                if self.proximity_alert and cmd in FORWARD_COMMANDS:
                                    cmd = "stop"
                                left, right = calculate_motors(cmd, speed)

                            now = time.monotonic()
                            # Deduplicación BLE con banda muerta de 4 PWM en seguimiento continuo
                            # (stop siempre instantáneo; keepalive cada 0.35s)
                            is_stop = (left == 0 and right == 0)
                            if raw_lr is not None and not is_stop:
                                changed = (
                                    abs(left - self._last_tx_lr[0]) >= 4
                                    or abs(right - self._last_tx_lr[1]) >= 4
                                )
                            else:
                                changed = (left != self._last_tx_lr[0] or right != self._last_tx_lr[1])
                            keepalive = (now - self._last_ble_tx_time) >= 0.35

                            if changed or keepalive or (is_stop and self._last_tx_lr != (0, 0)):
                                await self._write_raw(pkt_motors(left, right), priority=True)
                                self._last_tx_lr = (left, right)
                                self._last_ble_tx_time = now

                            self.current_cmd = cmd
                            self.current_speed = speed
                            self.current_l = left
                            self.current_r = right
                    finally:
                        sensor_task.cancel()
                        watchdog_task.cancel()
                        try:
                            await asyncio.wait_for(self._write_raw(pkt_motors(0, 0)), timeout=0.4)
                        except Exception:
                            pass

            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("[Bluetooth] Desconexión (%s). Reintentando en 3s...", exc)
                self._reset_state()
                if not self._stop_requested:
                    await asyncio.sleep(3)
            finally:
                self._reset_state()

    async def _write_raw(self, data: bytes, priority: bool = False) -> None:
        if self.client and self.client.is_connected:
            async with self._ble_tx_lock:
                if not (self.client and self.client.is_connected):
                    return
                now = time.monotonic()
                min_gap = 0.015 if priority else 0.025
                wait = min_gap - (now - self._last_any_tx_time)
                if wait > 0.001:
                    await asyncio.sleep(wait)
                try:
                    await self.client.write_gatt_char(self.char, data, response=False)
                    self._last_any_tx_time = time.monotonic()
                except Exception:
                    pass

    async def _poll_sensors_loop(self) -> None:
        ultra_req = pkt_read_sensor(IDX_ULTRASONIC, 0x01, PORT_ULTRASONIC)
        while self.client and self.client.is_connected and not self._stop_requested:
            try:
                # 50ms (~20Hz) con bloqueo BLE serializado: respuesta rápida ante obstáculos sin colisiones
                await self._write_raw(ultra_req, priority=False)
                await asyncio.sleep(0.050)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.10)

    async def _watchdog_loop(self) -> None:
        while self.client and self.client.is_connected and not self._stop_requested:
            try:
                await asyncio.sleep(0.25)
                if self.current_cmd != "stop":
                    if (time.monotonic() - self.last_motion_time) > self.watchdog_timeout:
                        log.warning("[Seguridad] Watchdog: sin señal activa, motores detenidos.")
                        await self.send("stop")
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.25)

    def _on_ble_data(self, _sender, data: bytearray) -> None:
        self.rx_buffer.extend(data)
        while len(self.rx_buffer) >= 4:
            idx = self.rx_buffer.find(b"\xff\x55")
            if idx == -1:
                self.rx_buffer.clear()
                break
            if idx > 0:
                del self.rx_buffer[:idx]
            if len(self.rx_buffer) < 4:
                break

            msg_idx = self.rx_buffer[2]
            data_type = self.rx_buffer[3]

            if data_type == 0x02:
                if len(self.rx_buffer) < 8:
                    break
                val = struct.unpack("<f", self.rx_buffer[4:8])[0]
                del self.rx_buffer[:8]
                self._dispatch_sensor_val(msg_idx, val)
            elif data_type == 0x01:
                if len(self.rx_buffer) < 5:
                    break
                val = float(self.rx_buffer[4])
                del self.rx_buffer[:5]
                self._dispatch_sensor_val(msg_idx, val)
            else:
                del self.rx_buffer[:2]

    def _dispatch_sensor_val(self, msg_idx: int, val: float) -> None:
        if msg_idx == IDX_ULTRASONIC:
            now = time.monotonic()
            prev_dist = self.distance
            prev_t = self.last_distance_time

            # Protección crítica contra rebotes especulares o contacto cercano (<3cm):
            # Si veníamos cerca de un obstáculo (<=38cm) y el sonar devuelve 0.0 o >=450,
            # suele ser pérdida de eco por ángulo oblicuo o proximidad extrema -> NO saltar a 400cm.
            if val <= 0.5 or val >= 450.0:
                if prev_t > 0.0 and prev_dist <= 38.0 and (now - prev_t) < 1.2:
                    clean_val = min(prev_dist, 16.0) if val <= 0.5 else prev_dist
                else:
                    clean_val = 400.0
            else:
                clean_val = round(val, 1)

            self.raw_distance = clean_val
            self._dist_window.append(clean_val)
            ordered = sorted(self._dist_window)
            med = ordered[len(ordered) // 2]

            # Filtro de ataque rápido (fast-attack): si la nueva lectura ve un obstáculo cercano
            # (< 55cm) más próximo que la mediana, reaccionar inmediatamente sin esperar 3 muestras.
            if clean_val < 55.0 and clean_val < med:
                self.distance = clean_val
            else:
                self.distance = med
            self.last_distance_time = now

            if prev_t > 0.0 and prev_dist < 395.0 and self.distance < 395.0:
                dt = max(0.03, now - prev_t)
                inst_rate = (self.distance - prev_dist) / dt
                self.dist_rate_cm_s = round(0.50 * inst_rate + 0.50 * self.dist_rate_cm_s, 1)
            else:
                self.dist_rate_cm_s = 0.0

            self.proximity_alert = bool(
                self.proximity_alert_enabled and (self.distance <= self.proximity_threshold)
            )
            if self.proximity_alert and self.current_cmd in FORWARD_COMMANDS:
                self.latest_target = ("stop", self.current_speed, None)
                self.event.set()

    async def send(self, cmd: str, speed=None) -> None:
        if cmd not in VALID_COMMANDS:
            cmd = "stop"
        if speed is None:
            speed = self.current_speed
        else:
            try:
                speed = max(200, min(255, int(speed)))
            except (TypeError, ValueError):
                speed = self.current_speed

        if self.proximity_alert and cmd in FORWARD_COMMANDS:
            cmd = "stop"

        if cmd != "stop":
            self.last_motion_time = time.monotonic()

        self.latest_target = (cmd, speed, None)
        self.event.set()

    async def send_raw_motors(self, left: int, right: int, cmd_label: str = "track") -> None:
        """Envía potencias PWM continuas (-255..255) para giro proporcional suave."""
        left = max(-255, min(255, int(left)))
        right = max(-255, min(255, int(right)))
        if self.proximity_alert and left < 0 and right > 0:
            left, right = 0, 0
            cmd_label = "stop"
        if left != 0 or right != 0:
            self.last_motion_time = time.monotonic()
        self.latest_target = (cmd_label, max(abs(left), abs(right)), (left, right))
        self.event.set()


# ==============================================================================
# MOTOR DE RECONOCIMIENTO FACIAL (YuNet + SFace EN OpenCV)
# ==============================================================================
# ==============================================================================
# FILTRO DE KALMAN 2D PARA SEGUIMIENTO SUAVE DE ROSTRO (POSICIÓN + VELOCIDAD)
# ==============================================================================
class FaceKalmanTracker:
    """
    Filtro de Kalman de velocidad constante para (cx, cy, w, vx, vy, vw).
    Suaviza ruido de detección, predice posición durante oclusiones/desenfoque breve
    y entrega velocidad lateral limpia al controlador PD de navegación.
    """

    def __init__(self) -> None:
        self.initialized: bool = False
        self.x = np.zeros(6, dtype=np.float64)  # [cx, cy, w, vx, vy, vw]
        self.P = np.eye(6, dtype=np.float64) * 50.0
        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0
        self.R = np.diag([16.0, 16.0, 25.0])  # Ruido de medición (px^2)
        self.last_t: float = 0.0
        self.last_update_t: float = 0.0

    def reset(self) -> None:
        self.initialized = False
        self.x[:] = 0.0
        self.P = np.eye(6, dtype=np.float64) * 50.0
        self.last_t = 0.0
        self.last_update_t = 0.0

    def init(self, cx: float, cy: float, w: float, now: float) -> None:
        self.x = np.array([cx, cy, w, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([20.0, 20.0, 25.0, 120.0, 120.0, 80.0])
        self.last_t = now
        self.last_update_t = now
        self.initialized = True

    def predict(self, now: float) -> Tuple[float, float, float, float, float]:
        if not self.initialized:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        dt = max(0.005, min(0.5, now - self.last_t))
        self.last_t = now

        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        # Amortiguación suave de velocidad para que la predicción no se dispare sin medidas
        damp = max(0.6, 1.0 - 0.9 * dt)
        F[3, 3] = damp
        F[4, 4] = damp
        F[5, 5] = damp

        q_pos = 18.0 * dt
        q_vel = 260.0 * dt
        Q = np.diag([q_pos, q_pos, q_pos, q_vel, q_vel, q_vel * 0.6])

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)
        self.x[2] = max(18.0, self.x[2])
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3]), float(self.x[4])

    def update(self, cx: float, cy: float, w: float, now: float) -> Tuple[float, float, float, float, float]:
        if not self.initialized:
            self.init(cx, cy, w, now)
            return cx, cy, w, 0.0, 0.0
        self.predict(now)
        z = np.array([cx, cy, w], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S.T, (self.P @ self.H.T).T).T
        self.x = self.x + K @ y
        I_KH = np.eye(6, dtype=np.float64) - (K @ self.H)
        # Forma de Joseph para máxima estabilidad numérica de la covarianza
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        self.x[2] = max(18.0, self.x[2])
        self.last_update_t = now
        return float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3]), float(self.x[4])


def _bbox_iou(b1: Tuple[int, int, int, int], b2: Tuple[int, int, int, int]) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0, xb - xa) * max(0, yb - ya)
    if inter <= 0:
        return 0.0
    union = max(1, w1 * h1 + w2 * h2 - inter)
    return float(inter) / float(union)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


# ==============================================================================
# MOTOR DE RECONOCIMIENTO FACIAL PRO (YuNet Multi-Escala + SFace Galería + Kalman)
# ==============================================================================
class TargetFaceEngine:
    def __init__(self, yunet_path: str, sface_path: str, target_dir: str):
        if not os.path.isfile(yunet_path) or not os.path.isfile(sface_path):
            raise FileNotFoundError(
                f"Faltan los modelos ONNX en {os.path.dirname(yunet_path)} "
                "(face_detection_yunet_2023mar.onnx y face_recognition_sface_2021dec.onnx)."
            )

        self.target_dir = target_dir
        self.profiles_dir = os.path.join(target_dir, "profiles")
        os.makedirs(self.profiles_dir, exist_ok=True)
        self.active_file = os.path.join(target_dir, "active_target.json")
        self.preview_path = os.path.join(target_dir, "target_preview.jpg")
        self.embedding_path = os.path.join(target_dir, "target_embedding.npz")
        self.meta_path = os.path.join(target_dir, "target_meta.json")

        # Umbral equilibrado (0.52) para detectar rostros al girar, de perfil o lejos
        # evitando falsos positivos sobre tiradores o reflejos de muebles; SFace verifica identidad.
        self._live_detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (320, 240), score_threshold=0.52, nms_threshold=0.35, top_k=5000
        )
        self._live_recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

        self._upload_lock = threading.Lock()
        self._upload_detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (640, 480), score_threshold=0.58, nms_threshold=0.3, top_k=5000
        )
        self._upload_recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

        # CLAHE rápido para baja iluminación / contraluz
        self._clahe = cv2.createCLAHE(clipLimit=2.4, tileGridSize=(8, 8))

        self._target_lock = threading.Lock()
        self._profiles: Dict[str, dict] = {}
        self._active_id: Optional[str] = None
        self._target_feature: Optional[np.ndarray] = None
        self._target_gallery: Optional[np.ndarray] = None  # shape (K, D), L2-normalizada
        self._online_embeddings: List[np.ndarray] = []     # Hasta 4 vistas adaptativas en sesión
        self._target_name: str = ""
        self._target_preview_bytes: Optional[bytes] = None
        self._target_updated_at: Optional[str] = None

        # Estado de seguimiento temporal (solo hilo de visión)
        self._kalman = FaceKalmanTracker()
        self._locked_bbox: Optional[Tuple[int, int, int, int]] = None
        self._locked_score: float = 0.0
        self._locked_at: float = 0.0
        self._last_sface_verify_at: float = 0.0
        self._confirm_streak: int = 0
        self._miss_streak: int = 0
        self._frame_idx: int = 0

        # Telemetría de calidad de imagen, flujo visual y percepción espacial (L/C/R)
        self.last_brightness: float = 128.0
        self.last_sharpness: float = 100.0
        self.last_visual_motion: float = 10.0
        self._prev_tiny_gray: Optional[np.ndarray] = None
        self.env_free_left: float = 0.65
        self.env_free_center: float = 0.65
        self.env_free_right: float = 0.65
        self.env_flat_wall: bool = False
        self.last_det_scale: str = "320x240"
        self.last_clahe_active: bool = False
        self.last_track_mode: str = "IDLE"

        self._load_persisted_profiles()

    @staticmethod
    def _resize_max(img: np.ndarray, max_dim: int = 1024) -> np.ndarray:
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return img
        scale = max_dim / max(h, w)
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _slugify(text: str) -> str:
        slug = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.strip().lower())
        return slug.strip("_")[:40] or "persona"

    def _enhance_low_light(self, img: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        ycrcb[:, :, 0] = self._clahe.apply(ycrcb[:, :, 0])
        return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

    def _build_gallery_from_aligned(self, recognizer, aligned: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Genera una galería multi-vista (original + espejo + CLAHE) normalizada L2."""
        f_orig = recognizer.feature(aligned)
        v_orig = _l2_normalize(f_orig)
        views = [v_orig]
        try:
            f_flip = recognizer.feature(cv2.flip(aligned, 1))
            views.append(_l2_normalize(f_flip))
        except Exception:
            pass
        try:
            f_clahe = recognizer.feature(self._enhance_low_light(aligned))
            views.append(_l2_normalize(f_clahe))
        except Exception:
            pass
        gallery = np.vstack(views).astype(np.float32)
        return f_orig, gallery

    def _save_active_id(self, pid: Optional[str]) -> None:
        try:
            with open(self.active_file, "w", encoding="utf-8") as fh:
                json.dump({"active_id": pid}, fh)
        except Exception:
            pass

    def _reset_tracker_state(self) -> None:
        self._kalman.reset()
        self._locked_bbox = None
        self._locked_score = 0.0
        self._locked_at = 0.0
        self._last_sface_verify_at = 0.0
        self._confirm_streak = 0
        self._miss_streak = 0
        self.last_track_mode = "IDLE"

    def _apply_active_locked(self, pid: Optional[str]) -> None:
        self._online_embeddings.clear()
        if pid and pid in self._profiles:
            prof = self._profiles[pid]
            self._active_id = pid
            self._target_feature = prof["feature"].copy()
            gal = prof.get("gallery")
            if gal is not None and gal.ndim == 2 and gal.shape[0] >= 1:
                self._target_gallery = gal.copy()
            else:
                self._target_gallery = _l2_normalize(prof["feature"]).reshape(1, -1)
            self._target_name = prof["name"]
            self._target_preview_bytes = prof["preview_bytes"]
            self._target_updated_at = prof["updated_at"]
        else:
            self._active_id = None
            self._target_feature = None
            self._target_gallery = None
            self._target_name = ""
            self._target_preview_bytes = None
            self._target_updated_at = None
        self._reset_tracker_state()

    def _load_persisted_profiles(self) -> None:
        # 1. Cargar perfiles ya guardados en target_face/profiles/
        for fname in sorted(os.listdir(self.profiles_dir)):
            if not fname.endswith(".json"):
                continue
            pid = fname[:-5]
            meta_p = os.path.join(self.profiles_dir, fname)
            npz_p = os.path.join(self.profiles_dir, f"{pid}.npz")
            jpg_p = os.path.join(self.profiles_dir, f"{pid}.jpg")
            if not os.path.isfile(npz_p):
                continue
            try:
                with open(meta_p, "r", encoding="utf-8") as fh:
                    meta = json.load(fh)
                data = np.load(npz_p, allow_pickle=False)
                feat = data["feature"]
                if "gallery" in data.files:
                    gal = np.asarray(data["gallery"], dtype=np.float32)
                    if gal.ndim == 1:
                        gal = gal.reshape(1, -1)
                    # Asegurar normalización L2 fila a fila
                    norms = np.linalg.norm(gal, axis=1, keepdims=True)
                    gal = np.divide(gal, np.maximum(norms, 1e-8))
                else:
                    gal = _l2_normalize(feat).reshape(1, -1)
                prev = None
                if os.path.isfile(jpg_p):
                    with open(jpg_p, "rb") as fh:
                        prev = fh.read()
                self._profiles[pid] = {
                    "id": pid,
                    "name": meta.get("name", pid),
                    "updated_at": meta.get("updated_at", ""),
                    "source_file": meta.get("source_file", ""),
                    "feature": feat,
                    "gallery": gal,
                    "preview_bytes": prev,
                }
            except Exception as exc:
                log.warning("[FaceEngine] Error cargando perfil %s: %s", pid, exc)

        # 2. Importar automáticamente fotos sueltas en target_face/
        known_sources = {p.get("source_file") for p in self._profiles.values() if p.get("source_file")}
        for fname in sorted(os.listdir(self.target_dir)):
            if fname in ("target_preview.jpg",):
                continue
            if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                continue
            if fname in known_sources:
                continue
            fpath = os.path.join(self.target_dir, fname)
            if os.path.isfile(fpath):
                try:
                    label = os.path.splitext(fname)[0]
                    self.set_target_from_path(fpath, label=label, source_file=fname)
                except Exception as exc:
                    log.warning("[FaceEngine] No se pudo importar %s: %s", fname, exc)

        # 3. Seleccionar el perfil activo guardado (o el primero disponible)
        saved_active = None
        if os.path.isfile(self.active_file):
            try:
                with open(self.active_file, "r", encoding="utf-8") as fh:
                    saved_active = json.load(fh).get("active_id")
            except Exception:
                pass
        with self._target_lock:
            if saved_active and saved_active in self._profiles:
                self._apply_active_locked(saved_active)
            elif self._profiles:
                first_id = next(iter(self._profiles))
                self._apply_active_locked(first_id)
                self._save_active_id(first_id)

        if self._profiles:
            log.info("[FaceEngine] %d perfil(es) cargados. Activo: %s", len(self._profiles), self._target_name)

    def has_target(self) -> bool:
        with self._target_lock:
            return self._target_gallery is not None

    def get_target_info(self) -> dict:
        with self._target_lock:
            base_k = int(self._target_gallery.shape[0]) if self._target_gallery is not None else 0
            return {
                "loaded": self._target_gallery is not None,
                "id": self._active_id,
                "name": self._target_name,
                "updated_at": self._target_updated_at,
                "has_preview": self._target_preview_bytes is not None,
                "gallery_size": base_k + len(self._online_embeddings),
            }

    def list_profiles(self) -> List[dict]:
        with self._target_lock:
            return [
                {
                    "id": pid,
                    "name": prof["name"],
                    "updated_at": prof["updated_at"],
                    "active": (pid == self._active_id),
                    "has_preview": prof["preview_bytes"] is not None,
                }
                for pid, prof in self._profiles.items()
            ]

    def get_preview_bytes(self, pid: Optional[str] = None) -> Optional[bytes]:
        with self._target_lock:
            if pid is None:
                return self._target_preview_bytes
            prof = self._profiles.get(pid)
            return prof["preview_bytes"] if prof else None

    def select_profile(self, pid: str) -> dict:
        with self._target_lock:
            if pid not in self._profiles:
                raise KeyError(f"Perfil no encontrado: {pid}")
            self._apply_active_locked(pid)
            self._save_active_id(pid)
            info = {
                "loaded": True,
                "id": self._active_id,
                "name": self._target_name,
                "updated_at": self._target_updated_at,
                "has_preview": self._target_preview_bytes is not None,
            }
        log.info("[FaceEngine] Objetivo cambiado a '%s' (%s)", info["name"], pid)
        return info

    def delete_profile(self, pid: str) -> bool:
        with self._target_lock:
            if pid not in self._profiles:
                return False
            self._profiles.pop(pid, None)
            if self._active_id == pid:
                next_id = next(iter(self._profiles), None)
                self._apply_active_locked(next_id)
                self._save_active_id(next_id)
        for ext in (".json", ".npz", ".jpg"):
            p = os.path.join(self.profiles_dir, f"{pid}{ext}")
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass
        log.info("[FaceEngine] Perfil eliminado: %s", pid)
        return True

    def clear_target(self) -> None:
        with self._target_lock:
            self._apply_active_locked(None)
            self._save_active_id(None)
        log.info("[FaceEngine] Objetivo activo deseleccionado.")

    @staticmethod
    def _ensure_bgr(img: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Convierte imágenes RGBA (PNG sin fondo) a BGR sobre fondo gris neutro sin artefactos."""
        if img is None or img.size == 0:
            return None
        if img.ndim == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            bgr = img[:, :, :3].astype(np.float32)
            alpha = (img[:, :, 3:4].astype(np.float32)) / 255.0
            bg = np.full_like(bgr, 128.0)
            return np.clip(bgr * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
        return img[:, :, :3]

    def set_target_from_bytes(self, raw_bytes: bytes, label: str = "Objetivo", source_file: str = "") -> dict:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = self._ensure_bgr(cv2.imdecode(arr, cv2.IMREAD_UNCHANGED))
        if img is None or img.size == 0:
            raise ValueError("El archivo subido no es una imagen válida (JPG/PNG/WEBP).")
        return self._register_target_image(img, label, source_file=source_file)

    def set_target_from_path(self, path: str, label: Optional[str] = None, source_file: Optional[str] = None) -> dict:
        img = self._ensure_bgr(cv2.imread(path, cv2.IMREAD_UNCHANGED))
        if img is None or img.size == 0:
            raise ValueError(f"No se pudo leer la imagen: {path}")
        if not label:
            label = os.path.splitext(os.path.basename(path))[0]
        if source_file is None:
            source_file = os.path.basename(path)
        return self._register_target_image(img, label, source_file=source_file)

    def _register_target_image(self, img: np.ndarray, label: str, source_file: str = "") -> dict:
        img = self._resize_max(img, max_dim=1024)
        h, w = img.shape[:2]

        with self._upload_lock:
            self._upload_detector.setInputSize((w, h))
            _, faces = self._upload_detector.detect(img)
            # Reintento con CLAHE si la foto original estaba muy oscura o a contraluz
            if faces is None or len(faces) == 0:
                enhanced = self._enhance_low_light(img)
                _, faces = self._upload_detector.detect(enhanced)
                if faces is not None and len(faces) > 0:
                    img = enhanced
            if faces is None or len(faces) == 0:
                raise ValueError("No se detectó ninguna cara clara en la foto subida. Prueba con otra foto frontal.")

            scores = faces[:, -1]
            areas = np.maximum(1.0, faces[:, 2] * faces[:, 3])
            best_idx = int(np.argmax(scores * np.sqrt(areas)))
            best_face = faces[best_idx]

            aligned = self._upload_recognizer.alignCrop(img, best_face)
            feat, gallery = self._build_gallery_from_aligned(self._upload_recognizer, aligned)

        x, y, fw, fh = best_face[:4].astype(int)
        pad = int(max(fw, fh) * 0.25)
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(w, x + fw + pad)
        y2 = min(h, y + fh + pad)
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            crop = aligned
        crop = cv2.resize(crop, (220, 220), interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        preview_bytes = enc.tobytes() if ok else None

        clean_name = (label or "Objetivo").strip()[:48] or "Objetivo"
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        base_pid = self._slugify(clean_name)
        with self._target_lock:
            pid = base_pid
            idx = 2
            while pid in self._profiles:
                pid = f"{base_pid}_{idx}"
                idx += 1

            self._profiles[pid] = {
                "id": pid,
                "name": clean_name,
                "updated_at": ts,
                "source_file": source_file,
                "feature": feat.copy(),
                "gallery": gallery.copy(),
                "preview_bytes": preview_bytes,
            }
            self._apply_active_locked(pid)
            self._save_active_id(pid)

        try:
            np.savez(
                os.path.join(self.profiles_dir, f"{pid}.npz"),
                feature=feat,
                gallery=gallery,
            )
            with open(os.path.join(self.profiles_dir, f"{pid}.json"), "w", encoding="utf-8") as fh:
                json.dump(
                    {"id": pid, "name": clean_name, "updated_at": ts, "source_file": source_file},
                    fh,
                    ensure_ascii=False,
                )
            if preview_bytes:
                with open(os.path.join(self.profiles_dir, f"{pid}.jpg"), "wb") as fh:
                    fh.write(preview_bytes)
        except Exception as exc:
            log.warning("[FaceEngine] No se pudo guardar en disco el perfil %s: %s", pid, exc)

        log.info(
            "[FaceEngine] Perfil '%s' (%s) añadido y activado (caras=%d, vistas_galeria=%d)",
            clean_name, pid, len(faces), gallery.shape[0],
        )
        return {
            "loaded": True,
            "id": pid,
            "name": clean_name,
            "updated_at": ts,
            "faces_in_photo": int(len(faces)),
            "gallery_size": int(gallery.shape[0]),
        }

    def _maybe_adapt_gallery(self, feat_norm: np.ndarray, score: float, threshold: float, sharpness: float) -> None:
        """
        Aprendizaje adaptativo seguro en sesión: si reconocemos al objetivo con altísima
        confianza y buena nitidez, añadimos hasta 4 embeddings diversos en memoria para
        adaptarnos a la iluminación y ángulo reales de la habitación.
        """
        if score < (threshold + 0.14) or sharpness < 45.0:
            return
        with self._target_lock:
            if self._target_gallery is None or len(self._online_embeddings) >= 4:
                return
            all_vecs = (
                np.vstack([self._target_gallery] + [v.reshape(1, -1) for v in self._online_embeddings])
                if self._online_embeddings
                else self._target_gallery
            )
            max_sim = float(np.max(all_vecs @ feat_norm))
            # Solo añadir si aporta un ángulo/iluminación suficientemente distinto
            if 0.62 <= max_sim <= 0.91:
                self._online_embeddings.append(feat_norm.copy())
                log.info(
                    "[FaceEngine] Galería adaptativa enriquecida (+1 vista, total=%d, sim=%.2f)",
                    all_vecs.shape[0] + 1,
                    score,
                )

    def _analyze_environment(self, gray_tiny: np.ndarray, mean_luma: float) -> None:
        """
        Guardia visual independiente de la textura del suelo (~0.6ms en Pi 4 sobre 160x120):
        NO usa densidad de bordes del suelo para girar (en suelos de terrazo/moteados invertiría
        el resultado y dirigiría al robot hacia muebles blancos lisos).
        Solo detecta si la lente está pegada de frente a una pared/mueble uniforme o completamente
        a oscuras, llenando TANTO la mitad superior como la inferior del encuadre.
        """
        upper_c = gray_tiny[12:58, 32:128]
        lower_c = gray_tiny[58:108, 32:128]
        center_full = gray_tiny[12:108, 32:128]

        std_up = float(np.std(upper_c))
        std_low = float(np.std(lower_c))
        # Gradiente medio rápido en el bloque central completo
        gx = np.abs(np.diff(center_full.astype(np.int16), axis=1))
        gy = np.abs(np.diff(center_full.astype(np.int16), axis=0))
        mean_grad = 0.5 * (float(np.mean(gx)) + float(np.mean(gy)))
        c_luma = float(np.mean(center_full))

        self.env_flat_wall = bool(
            (std_up < 11.5 and std_low < 11.5 and mean_grad < 6.5)
            or c_luma < 13.0
        )

    def analyze_frame(
        self,
        frame: np.ndarray,
        threshold: float,
        high_res_hint: bool = False,
    ) -> Tuple[List[dict], Optional[dict], float]:
        t0 = time.monotonic()
        now = t0
        self._frame_idx += 1
        h, w = frame.shape[:2]

        with self._target_lock:
            if self._target_gallery is not None:
                if self._online_embeddings:
                    gallery = np.vstack(
                        [self._target_gallery] + [v.reshape(1, -1) for v in self._online_embeddings]
                    )
                else:
                    gallery = self._target_gallery
            else:
                gallery = None
            target_name = self._target_name

        # 1. Evaluación rápida de brillo, nitidez, flujo visual y espacio libre L/C/R (<2.2ms)
        tiny = cv2.resize(frame, (160, 120), interpolation=cv2.INTER_NEAREST)
        gray_tiny = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray_tiny))
        sharpness = float(cv2.Laplacian(gray_tiny, cv2.CV_32F).var())
        if self._prev_tiny_gray is not None:
            inst_motion = float(np.mean(cv2.absdiff(gray_tiny, self._prev_tiny_gray)))
            self.last_visual_motion = round(0.45 * inst_motion + 0.55 * self.last_visual_motion, 2)
        self._prev_tiny_gray = gray_tiny
        self.last_brightness = round(mean_luma, 1)
        self.last_sharpness = round(sharpness, 1)
        self._analyze_environment(gray_tiny, mean_luma)

        # Auto-CLAHE ligero: solo sobre la imagen reducida de detección y el recorte 112x112 de SFace
        # (4x más rápido que aplicarlo al frame completo 640x480 en habitaciones oscuras)
        need_clahe = mean_luma < 68.0 or (mean_luma < 90.0 and float(np.std(gray_tiny)) > 62.0)
        self.last_clahe_active = need_clahe

        # 2. Detección rápida 320x240 siempre durante movimiento; 480x360 solo cuando el robot
        #    está quieto escaneando (high_res_hint) para no meter tirones de latencia en marcha.
        det_w, det_h = (480, 360) if high_res_hint else (320, 240)
        self.last_det_scale = f"{det_w}x{det_h}"

        if w != det_w or h != det_h:
            small = cv2.resize(frame, (det_w, det_h), interpolation=cv2.INTER_LINEAR)
            sx, sy = w / float(det_w), h / float(det_h)
        else:
            small = frame
            sx, sy = 1.0, 1.0

        if need_clahe:
            small = self._enhance_low_light(small)

        self._live_detector.setInputSize((det_w, det_h))
        _, faces = self._live_detector.detect(small)

        # Predicción Kalman previa para gating espacial y track-before-recognize
        has_recent_lock = (
            self._kalman.initialized
            and self._locked_bbox is not None
            and (now - self._locked_at) <= 1.35
        )
        pred_cx, pred_cy, pred_w, pred_vx, pred_vy = (
            self._kalman.predict(now) if has_recent_lock else (0.0, 0.0, 0.0, 0.0, 0.0)
        )

        results: List[dict] = []
        best_target: Optional[dict] = None
        best_score = -1.0
        best_feat_norm: Optional[np.ndarray] = None

        is_blurry = sharpness < 8.0

        if faces is not None and len(faces) > 0:
            if sx != 1.0 or sy != 1.0:
                faces = faces.copy()
                faces[:, 0:14:2] *= sx
                faces[:, 1:14:2] *= sy

            # Priorizar caras grandes y cercanas a la predicción Kalman
            areas = faces[:, 2] * faces[:, 3]
            order = np.argsort(-areas)

            for idx in order[:4]:
                row = faces[idx]
                x, y, fw, fh = [int(v) for v in row[:4]]
                if fw < 18 or fh < 18:
                    continue
                det_conf = float(row[-1])
                cx = x + fw / 2.0
                cy = y + fh / 2.0
                bbox = (x, y, fw, fh)

                # Track-Before-Recognize: si el rostro coincide por IoU con un bloqueo recién verificado,
                # saltamos SFace en frames intermedios para mantener ~25-30 FPS constantes sin tirones.
                iou_lock = _bbox_iou(bbox, self._locked_bbox) if has_recent_lock and self._locked_bbox else 0.0
                verify_interval = 0.45 if (iou_lock >= 0.58 and self._locked_score >= (threshold + 0.05)) else 0.24
                can_skip_sface = (
                    gallery is not None
                    and has_recent_lock
                    and iou_lock >= 0.50
                    and (now - self._last_sface_verify_at) <= verify_interval
                    and self._locked_score >= threshold
                )

                score = 0.0
                feat_norm = None
                if gallery is not None:
                    if can_skip_sface:
                        score = self._locked_score
                    elif not is_blurry or not has_recent_lock:
                        aligned = self._live_recognizer.alignCrop(frame, row)
                        if need_clahe:
                            aligned = self._enhance_low_light(aligned)
                        feat = self._live_recognizer.feature(aligned)
                        feat_norm = _l2_normalize(feat)
                        score = float(np.max(gallery @ feat_norm))
                    else:
                        # Frame muy borroso durante giro rápido: usar puntuación amortiguada si coincide espacialmente
                        score = self._locked_score * 0.85 if iou_lock >= 0.40 else 0.0

                item = {
                    "bbox": bbox,
                    "det_conf": det_conf,
                    "score": score,
                    "is_target": False,
                    "predicted": False,
                    "label": target_name or "Objetivo",
                    "cx": cx,
                    "cy": cy,
                    "vx": 0.0,
                    "w": fw,
                    "h": fh,
                    "ratio": fw / max(1.0, float(w)),
                    "_feat_norm": feat_norm,
                    "_verified": not can_skip_sface and feat_norm is not None,
                }
                results.append(item)

                # Umbral efectivo con histéresis: más estricto al adquirir, más tolerante cuando ya está bloqueado
                eff_thr = (threshold * 0.84) if (has_recent_lock and iou_lock >= 0.35) else threshold
                if gallery is not None and score >= eff_thr and score > best_score:
                    best_score = score
                    best_target = item
                    best_feat_norm = feat_norm

        # 3. Bloqueo inmediato al primer frame válido + actualización Kalman (sin descartar detecciones al girar)
        if best_target is not None:
            self._confirm_streak += 1
            best_target["is_target"] = True
            kcx, kcy, kw, kvx, _ = self._kalman.update(
                best_target["cx"], best_target["cy"], float(best_target["w"]), now
            )
            best_target["cx"] = kcx
            best_target["cy"] = kcy
            best_target["vx"] = kvx
            best_target["ratio"] = kw / max(1.0, float(w))

            self._locked_bbox = best_target["bbox"]
            self._locked_score = float(best_target["score"])
            self._locked_at = now
            if best_target.get("_verified"):
                self._last_sface_verify_at = now
                if best_feat_norm is not None:
                    self._maybe_adapt_gallery(best_feat_norm, best_score, threshold, sharpness)
            self._miss_streak = 0
            self.last_track_mode = "LOCKED" if best_target.get("_verified") else "TRACK_FAST"
        else:
            # Intentar continuidad espacial Kalman si la cara sigue ahí pero bajó score por giro de cabeza
            if gallery is not None and results and has_recent_lock:
                max_jump = max(75.0, pred_w * 1.25)
                best_dist = 1e9
                candidate = None
                for item in results:
                    d = float(np.hypot(item["cx"] - pred_cx, item["cy"] - pred_cy))
                    if d <= max_jump and item["score"] >= (threshold * 0.58) and d < best_dist:
                        best_dist = d
                        candidate = item
                if candidate is not None:
                    candidate["is_target"] = True
                    kcx, kcy, kw, kvx, _ = self._kalman.update(
                        candidate["cx"], candidate["cy"], float(candidate["w"]), now
                    )
                    candidate["cx"] = kcx
                    candidate["cy"] = kcy
                    candidate["vx"] = kvx
                    candidate["ratio"] = kw / max(1.0, float(w))
                    self._locked_bbox = candidate["bbox"]
                    self._locked_score = max(candidate["score"], self._locked_score * 0.92)
                    self._locked_at = now
                    self._miss_streak = 0
                    best_target = candidate
                    self.last_track_mode = "SPATIAL_HOLD"

            # Si no hubo detección pero Kalman tiene un bloqueo muy reciente (<0.45s), coast predictivo
            if best_target is None and gallery is not None and has_recent_lock and (now - self._locked_at) <= 0.45:
                if 0.0 <= pred_cx <= w and 0.0 <= pred_cy <= h:
                    pw = int(max(24, pred_w))
                    px = int(max(0, min(w - pw, pred_cx - pw / 2.0)))
                    py = int(max(0, min(h - pw, pred_cy - pw / 2.0)))
                    best_target = {
                        "bbox": (px, py, pw, pw),
                        "det_conf": 0.0,
                        "score": self._locked_score * 0.90,
                        "is_target": True,
                        "predicted": True,
                        "label": target_name or "Objetivo",
                        "cx": pred_cx,
                        "cy": pred_cy,
                        "vx": pred_vx,
                        "w": pw,
                        "h": pw,
                        "ratio": pred_w / max(1.0, float(w)),
                    }
                    self.last_track_mode = "KALMAN_COAST"
            elif best_target is None:
                self._miss_streak += 1
                if self._miss_streak >= 2:
                    self._confirm_streak = 0
                if not has_recent_lock:
                    self._kalman.reset()
                    self._locked_bbox = None
                    self.last_track_mode = "SEARCHING"

        # Limpiar campos internos antes de devolver
        for item in results:
            item.pop("_feat_norm", None)
            item.pop("_verified", None)

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return results, best_target, elapsed_ms


# ==============================================================================
# CÁMARA V4L2 + HILO DE VISIÓN CON OVERLAY HUD EN VIVO
# ==============================================================================
class VisionCamera:
    def __init__(self, engine: TargetFaceEngine, preferred_device: int = 0):
        self.engine = engine
        self.device = preferred_device

        self.frame_lock = threading.Lock()
        self.last_raw_frame = self._make_placeholder_img("INICIANDO CAMARA...")
        self.raw_frame_seq = 0
        self._new_frame_evt = threading.Event()
        _, jpeg = cv2.imencode(".jpg", self.last_raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        self.last_jpeg = jpeg.tobytes()
        self.frame_seq = 0
        self.stream_clients = 0
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.async_frame_event: Optional[asyncio.Event] = None

        self.det_lock = threading.Lock()
        self.latest_faces: List[dict] = []
        self.latest_target: Optional[dict] = None
        self.latest_target_time: float = 0.0
        self.latest_infer_ms: float = 0.0
        self.vision_fps: float = 0.0
        self.frame_shape: Tuple[int, int] = (480, 640)

        self.hud_state: str = "PAUSA"
        self.hud_cmd: str = "stop"
        self.hud_distance: float = 999.0
        self.hud_sonar_note: str = ""
        self.hud_scan_l: Optional[float] = None
        self.hud_scan_r: Optional[float] = None
        self.high_res_hint: bool = False
        self.threshold_getter: Callable[[], float] = lambda: CFG.default_cosine_threshold

        self.is_running = False
        self._cap_thread: Optional[threading.Thread] = None
        self._vis_thread: Optional[threading.Thread] = None
        self._hud_bg_top: Optional[np.ndarray] = None
        self._hud_bg_bot: Optional[np.ndarray] = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self.frame_lock:
            self.loop = loop
            self.async_frame_event = asyncio.Event()

    def start(self) -> None:
        self.is_running = True
        self._cap_thread = threading.Thread(target=self._capture_thread, name="CameraCapture", daemon=True)
        self._vis_thread = threading.Thread(target=self._vision_thread, name="FaceVision", daemon=True)
        self._cap_thread.start()
        self._vis_thread.start()

    def stop(self) -> None:
        self.is_running = False
        self._new_frame_evt.set()
        if self._vis_thread and self._vis_thread.is_alive():
            self._vis_thread.join(timeout=1.5)
        if self._cap_thread and self._cap_thread.is_alive():
            self._cap_thread.join(timeout=1.5)

    def add_stream_client(self) -> None:
        with self.frame_lock:
            self.stream_clients += 1

    def remove_stream_client(self) -> None:
        with self.frame_lock:
            self.stream_clients = max(0, self.stream_clients - 1)

    def _notify_async_waiters(self) -> None:
        with self.frame_lock:
            old_evt = self.async_frame_event
            self.async_frame_event = asyncio.Event()
        if old_evt is not None:
            old_evt.set()

    def _publish_jpeg(self, jpeg_bytes: bytes) -> None:
        with self.frame_lock:
            self.last_jpeg = jpeg_bytes
            self.frame_seq += 1
            loop = self.loop
        if loop and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._notify_async_waiters)
            except RuntimeError:
                pass

    async def wait_next_frame(self, last_seq: int, timeout: float = 0.5) -> Tuple[int, bytes]:
        with self.frame_lock:
            if self.frame_seq != last_seq:
                return self.frame_seq, self.last_jpeg
            evt = self.async_frame_event
        if evt is not None:
            try:
                await asyncio.wait_for(evt.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        with self.frame_lock:
            return self.frame_seq, self.last_jpeg

    def get_latest_raw_frame(self) -> Optional[np.ndarray]:
        with self.frame_lock:
            return self.last_raw_frame.copy() if self.last_raw_frame is not None else None

    def _get_raw_frame_ref(self, last_seq: int) -> Tuple[int, Optional[np.ndarray]]:
        with self.frame_lock:
            if self.raw_frame_seq == last_seq:
                return last_seq, None
            return self.raw_frame_seq, self.last_raw_frame

    def get_vision_snapshot(self) -> dict:
        with self.det_lock:
            return {
                "faces": list(self.latest_faces),
                "target": dict(self.latest_target) if self.latest_target else None,
                "target_time": self.latest_target_time,
                "infer_ms": self.latest_infer_ms,
                "vision_fps": self.vision_fps,
                "frame_shape": self.frame_shape,
            }

    def _open_camera(self):
        devices = [self.device] + [d for d in (0, 1, 2, 3) if d != self.device]
        for dev in devices:
            try:
                cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_FPS, 30)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                if cap.isOpened():
                    # Desactivar exposure_dynamic_framerate para evitar caídas a 9 FPS y motion blur
                    try:
                        subprocess.run(
                            [
                                "v4l2-ctl", "-d", f"/dev/video{dev}",
                                "-c", "exposure_dynamic_framerate=0",
                                "-c", "gain=8",
                                "-c", "backlight_compensation=1",
                            ],
                            check=False,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                            timeout=1.5,
                        )
                    except Exception:
                        pass
                    for _ in range(5):
                        ret, frame = cap.read()
                        if ret and frame is not None and frame.size > 0:
                            log.info("[Cámara] Conectada en /dev/video%d (MJPG baja latencia)", dev)
                            self.device = dev
                            return cap
                        time.sleep(0.04)
                cap.release()
            except Exception:
                pass
        return None

    @staticmethod
    def _draw_corner_box(img: np.ndarray, x: int, y: int, fw: int, fh: int, color: Tuple[int, int, int], thick: int = 2) -> None:
        c = max(10, min(26, min(fw, fh) // 4))
        x2, y2 = x + fw, y + fh
        cv2.line(img, (x, y), (x + c, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y), (x, y + c), color, thick, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2 - c, y), color, thick, cv2.LINE_AA)
        cv2.line(img, (x2, y), (x2, y + c), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y2), (x + c, y2), color, thick, cv2.LINE_AA)
        cv2.line(img, (x, y2), (x, y2 - c), color, thick, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2 - c, y2), color, thick, cv2.LINE_AA)
        cv2.line(img, (x2, y2), (x2, y2 - c), color, thick, cv2.LINE_AA)

    def _draw_hud(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        cx_mid = w // 2
        dead_px = int(w * 0.09)

        cv2.line(out, (cx_mid - dead_px, 36), (cx_mid - dead_px, h - 30), (45, 70, 90), 1, cv2.LINE_AA)
        cv2.line(out, (cx_mid + dead_px, 36), (cx_mid + dead_px, h - 30), (45, 70, 90), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (cx_mid, h // 2), (0, 220, 255), cv2.MARKER_CROSS, 16, 1)

        with self.det_lock:
            faces = list(self.latest_faces)
            target = dict(self.latest_target) if self.latest_target else None
            fps = self.vision_fps

        # Si el objetivo está en coast predictivo Kalman sin bbox detectada, mostrarlo también
        draw_list = list(faces)
        if target is not None and target.get("predicted"):
            draw_list.append(target)

        for face in draw_list:
            x, y, fw, fh = face["bbox"]
            score = face["score"]
            if face["is_target"]:
                is_pred = bool(face.get("predicted"))
                color = (0, 220, 255) if is_pred else (88, 255, 0)
                tag = "KALMAN" if is_pred else f"{score:.2f}"
                label = f"{face['label']} ({tag})"
                self._draw_corner_box(out, x, y, fw, fh, color, 2)
                fcx, fcy = int(face["cx"]), int(face["cy"])
                cv2.line(out, (cx_mid, fcy), (fcx, fcy), (0, 240, 255), 2, cv2.LINE_AA)
                cv2.circle(out, (fcx, fcy), 4, color, -1)
                # Vector de velocidad lateral Kalman
                vx = float(face.get("vx", 0.0))
                if abs(vx) > 15.0:
                    tip_x = int(max(0, min(w - 1, fcx + vx * 0.25)))
                    cv2.arrowedLine(out, (fcx, fcy), (tip_x, fcy), (255, 220, 0), 2, tipLength=0.35)
                # Barra de confianza bajo la caja
                bar_w = max(30, min(fw, 140))
                fill_w = int(bar_w * max(0.0, min(1.0, score / 0.75)))
                by = min(h - 34, y + fh + 6)
                cv2.rectangle(out, (x, by), (x + bar_w, by + 5), (30, 40, 55), -1)
                cv2.rectangle(out, (x, by), (x + fill_w, by + 5), color, -1)
            else:
                color = (0, 165, 255)
                label = f"Otra ({score:.2f})" if self.engine.has_target() else "Cara"
                cv2.rectangle(out, (x, y), (x + fw, y + fh), color, 1)

            ty = max(48, y - 8)
            cv2.putText(out, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)

        # Blending in-place en C/NEON sobre las franjas ROI (cero asignaciones temporales)
        if self._hud_bg_top is None or self._hud_bg_top.shape[1] != w:
            self._hud_bg_top = np.full((36, w, 3), (10, 14, 22), dtype=np.uint8)
            self._hud_bg_bot = np.full((30, w, 3), (10, 14, 22), dtype=np.uint8)
        top_roi = out[0:36, :]
        cv2.addWeighted(top_roi, 0.28, self._hud_bg_top, 0.72, 0.0, dst=top_roi)
        if self.hud_sonar_note:
            bot_roi = out[h - 30:h, :]
            cv2.addWeighted(bot_roi, 0.28, self._hud_bg_bot, 0.72, 0.0, dst=bot_roi)

        dist_str = f"{self.hud_distance:.0f}cm" if self.hud_distance < 400 else "--cm"
        clahe_tag = " CLAHE" if self.engine.last_clahe_active else ""
        hud_line = (
            f"{self.hud_state} | {self.hud_cmd.upper()} | SONAR:{dist_str} | "
            f"IA:{fps:.1f}fps {self.engine.last_det_scale}{clahe_tag}"
        )
        cv2.putText(out, hud_line, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (0, 240, 255), 1, cv2.LINE_AA)
        if self.hud_sonar_note:
            cv2.putText(out, self.hud_sonar_note, (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (88, 255, 160), 1, cv2.LINE_AA)

        # Mini radar visual de espacio libre L | C | R (esquina inferior derecha)
        bars = (
            ("L", self.engine.env_free_left),
            ("C", self.engine.env_free_center),
            ("R", self.engine.env_free_right),
        )
        bx0 = w - 68
        by_bot = h - 36
        bar_h = 34
        for bi, (lbl, val) in enumerate(bars):
            bx = bx0 + bi * 21
            cv2.rectangle(out, (bx, by_bot - bar_h), (bx + 15, by_bot), (20, 28, 40), -1)
            fh_bar = int(max(2, min(bar_h, val * bar_h)))
            col = (88, 255, 120) if val >= 0.48 else ((0, 200, 255) if val >= 0.24 else (60, 70, 255))
            cv2.rectangle(out, (bx, by_bot - fh_bar), (bx + 15, by_bot), col, -1)
            cv2.putText(out, lbl, (bx + 3, by_bot - bar_h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 220, 235), 1, cv2.LINE_AA)
        return out

    def _capture_thread(self) -> None:
        cap = self._open_camera()
        fail_count = 0
        placeholder_published = False

        try:
            while self.is_running:
                if cap and cap.isOpened():
                    t0 = time.monotonic()
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        fail_count = 0
                        placeholder_published = False
                        with self.frame_lock:
                            self.last_raw_frame = frame
                            self.raw_frame_seq += 1
                            has_viewers = self.stream_clients > 0
                        self._new_frame_evt.set()

                        if has_viewers:
                            hud_frame = self._draw_hud(frame)
                            ok, jpeg = cv2.imencode(".jpg", hud_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                            if ok:
                                self._publish_jpeg(jpeg.tobytes())
                            rem = 0.040 - (time.monotonic() - t0)
                            if rem > 0.002:
                                time.sleep(rem)
                        else:
                            time.sleep(0.008)
                    else:
                        fail_count += 1
                        if fail_count > 30:
                            cap.release()
                            cap = None
                            fail_count = 0
                        time.sleep(0.03)
                else:
                    if not placeholder_published:
                        raw_ph = self._make_placeholder_img("ESPERANDO CAMARA USB...")
                        with self.frame_lock:
                            self.last_raw_frame = raw_ph
                            self.raw_frame_seq += 1
                        self._new_frame_evt.set()
                        _, jpeg = cv2.imencode(".jpg", raw_ph, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                        self._publish_jpeg(jpeg.tobytes())
                        placeholder_published = True
                    time.sleep(1.0)
                    if self.is_running:
                        cap = self._open_camera()
        finally:
            if cap:
                try:
                    cap.release()
                except Exception:
                    pass

    def _vision_thread(self) -> None:
        fps_smooth = 0.0
        last_seen_seq = -1
        while self.is_running:
            seq, frame = self._get_raw_frame_ref(last_seen_seq)
            if frame is None:
                self._new_frame_evt.clear()
                seq, frame = self._get_raw_frame_ref(last_seen_seq)
                if frame is None:
                    self._new_frame_evt.wait(timeout=0.25)
                    continue
            last_seen_seq = seq

            t0 = time.monotonic()
            try:
                thr = float(self.threshold_getter())
                faces, target, infer_ms = self.engine.analyze_frame(
                    frame,
                    threshold=thr,
                    high_res_hint=self.high_res_hint,
                )
                now = time.monotonic()
                dt = max(0.001, now - t0)
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.75 * fps_smooth + 0.25 * inst_fps)

                with self.det_lock:
                    self.latest_faces = faces
                    self.latest_target = target
                    if target is not None and not target.get("predicted"):
                        self.latest_target_time = now
                    self.latest_infer_ms = round(infer_ms, 1)
                    self.vision_fps = round(fps_smooth, 1)
                    self.frame_shape = frame.shape[:2]
            except Exception as exc:
                log.warning("[Visión] Error analizando frame: %s", exc)
                time.sleep(0.15)

    @staticmethod
    def _make_placeholder_img(text: str) -> np.ndarray:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(0, 480, 40):
            cv2.line(img, (0, y), (640, y), (20, 28, 40), 1)
        for x in range(0, 480, 40):
            cv2.line(img, (x, 0), (x, 480), (20, 28, 40), 1)
        cv2.putText(img, text, (95, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 220, 255), 2)
        return img


# ==============================================================================
# NAVEGADOR AUTÓNOMO INTELIGENTE POR ULTRASONIDOS + BÚSQUEDA DE CARA OBJETIVO
# ==============================================================================
class UltrasonicAutonomousNavigator:
    """
    Sistema autónomo que navega usando SOLO el sensor ultrasónico para conducir y esquivar,
    mientras la cámara detecta continuamente si aparece la cara objetivo:

    1. EXPLORANDO (sin objetivo a la vista):
       - Avanza libremente por la habitación mientras el sonar esté despejado.
       - Reduce velocidad al acercarse a un obstáculo (zona de precaución).
       - Cada pocos segundos hace una breve pausa de barrido (izq/der) para capturar frames
         nítidos buscando la cara objetivo sin desenfoque de movimiento.
       - Si el sonar detecta un obstáculo (<= evade_distance_cm): entra en ESQUIVANDO.

    2. ESQUIVANDO (escaneo inteligente con ultrasonidos):
       - Si está muy cerca (< 16 cm), retrocede brevemente para tener margen de giro.
       - Gira un poco a la izquierda, mide distancia (sonar_left), gira a la derecha y mide
         distancia (sonar_right).
       - Si ambos lados están bloqueados (callejón / esquina) o lleva demasiadas evasiones
         seguidas (anti-atasco): retrocede y da media vuelta (~180°).
       - Si no, elige automáticamente el lado con más espacio libre y continúa explorando.
       - Si durante el escaneo aparece la cara objetivo, aborta la esquiva y va a por ella.

    3. SIGUIENDO / ESQUIVANDO HACIA OBJETIVO (cara objetivo reconocida):
       - Alinea y conduce hacia la cara objetivo.
       - Si la cara está aún lejos (pequeña) pero hay un obstáculo delante (ej. una silla),
         esquiva el obstáculo con ultrasonidos y luego retoma la persecución.
       - Cuando llega a stop_distance_cm con la cara cerca (o cara grande en encuadre),
         se detiene en OBJETIVO_ALCANZADO.
    """

    def __init__(self, driver: MbotDriver, camera: VisionCamera, engine: TargetFaceEngine):
        self.driver = driver
        self.camera = camera
        self.engine = engine

        # Parámetros configurables desde la web
        self.enabled: bool = False
        self.speed: int = 235
        self.threshold: float = CFG.default_cosine_threshold
        self.evade_distance_cm: float = 34.0     # Distancia a la que esquiva obstáculos explorando
        self.stop_distance_cm: float = 24.0      # Distancia a la que se detiene frente al objetivo
        self.target_face_ratio: float = 0.25     # Ancho relativo de la cara para considerar "llegado"
        self.explore_mode: bool = True           # True = navega por la habitación con ultrasonidos
        self.mirror_x: bool = False

        # Estado en tiempo real
        self.state: str = "PAUSA"
        self.sonar_note: str = ""
        self.last_cmd: str = "stop"
        self.last_score: float = 0.0
        self.target_visible: bool = False
        self.last_seen_dir: str = "right"
        self.last_scan_left: Optional[float] = None
        self.last_scan_right: Optional[float] = None

        self._last_known_target: Optional[dict] = None
        self._last_target_lost_at: float = 0.0
        self._recent_evasions: collections.deque = collections.deque(maxlen=6)

        # Estado del controlador continuo + limitador de aceleración (slew-rate) para seguimiento fluido
        self._smooth_err_x: Optional[float] = None
        self._prev_err_x: Optional[float] = None
        self._prev_err_t: float = 0.0
        self._err_vx: float = 0.0
        self._slew_l: float = 0.0
        self._slew_r: float = 0.0
        self._slew_t: float = 0.0

        # Temporizadores de exploración inteligente e inspección de caras
        self._cruise_start: float = 0.0
        self._last_panorama_at: float = 0.0
        self._forward_explore_s: float = 0.0
        self._needs_initial_scan: bool = True
        self._panorama_travel_s: float = 6.0     # Tras ~6s avanzando (~1.4m), escaneo polar 360° en nueva zona
        self._reacquire_done: bool = True
        self._last_dist_sample: float = 999.0
        self._stuck_since: float = 0.0
        self._visual_stuck_since: float = 0.0
        self._vis_blocked_since: float = 0.0
        self._last_evade_dir: str = "right"
        self._evade_dir_streak: int = 0
        self._reached_lock: bool = False
        self._inspect_started_at: float = 0.0
        self._inspect_last_seen_at: float = 0.0
        self._inspect_best_score: float = 0.0
        self._inspect_cooldown_until: float = 0.0
        self._scan_turn_toggle: bool = False

        self.events: collections.deque = collections.deque(maxlen=40)
        self._task: Optional[asyncio.Task] = None
        self._stop_requested = False

        self.camera.threshold_getter = lambda: self.threshold
        self.driver.proximity_threshold = 16.0  # Freno físico duro de emergencia (margen para carcasa 3D)

    def log_event(self, text: str, level: str = "info") -> None:
        entry = {
            "time": datetime.datetime.now().strftime("%H:%M:%S"),
            "level": level,
            "text": text,
        }
        self.events.append(entry)
        log.info("[Autónomo] %s", text)

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._stop_requested = False
            self._task = asyncio.create_task(self._navigation_loop())

    async def stop(self) -> None:
        self._stop_requested = True
        self.enabled = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        await self.driver.send("stop")

    async def set_enabled(self, flag: bool) -> Tuple[bool, str]:
        if flag and not self.engine.has_target():
            return False, "Primero sube una foto de la cara objetivo."
        self.enabled = bool(flag)
        if not self.enabled:
            self._set_state("PAUSA", "stop", "")
            self.camera.high_res_hint = False
            self.target_visible = False
            self._last_known_target = None
            self._last_target_lost_at = 0.0
            self.last_score = 0.0
            await self.driver.send("stop")
            self.log_event("Navegación autónoma PAUSADA.", "warn")
        else:
            now = time.monotonic()
            self._cruise_start = now
            self._last_panorama_at = 0.0
            self._forward_explore_s = 0.0
            self._needs_initial_scan = True
            self._reacquire_done = True
            self._reached_lock = False
            self._inspect_started_at = 0.0
            self._inspect_last_seen_at = 0.0
            self._inspect_best_score = 0.0
            self._inspect_cooldown_until = 0.0
            self.target_visible = False
            self._last_known_target = None
            self._last_target_lost_at = 0.0
            self.last_score = 0.0
            self._recent_evasions.clear()
            self._stuck_since = 0.0
            self._visual_stuck_since = 0.0
            self._vis_blocked_since = 0.0
            self._evade_dir_streak = 0
            self.last_scan_left = None
            self.last_scan_right = None
            name = self.engine.get_target_info()["name"]
            self.log_event(
                f"Autónomo FLUIDO INICIADO: búsqueda continua + verificación activa para '{name}'.",
                "ok",
            )
        return True, "OK"

    def update_config(self, data: dict) -> dict:
        if "speed" in data:
            self.speed = max(200, min(255, int(data["speed"])))
        if "threshold" in data:
            self.threshold = round(max(0.20, min(0.65, float(data["threshold"]))), 3)
        if "evade_distance_cm" in data:
            self.evade_distance_cm = round(max(18.0, min(80.0, float(data["evade_distance_cm"]))), 1)
        if "stop_distance_cm" in data:
            self.stop_distance_cm = round(max(14.0, min(80.0, float(data["stop_distance_cm"]))), 1)
        if "target_face_ratio" in data:
            self.target_face_ratio = round(max(0.14, min(0.45, float(data["target_face_ratio"]))), 2)
        if "explore_mode" in data:
            self.explore_mode = bool(data["explore_mode"])
        if "mirror_x" in data:
            self.mirror_x = bool(data["mirror_x"])
        return self.get_config()

    def get_config(self) -> dict:
        return {
            "speed": self.speed,
            "threshold": self.threshold,
            "evade_distance_cm": self.evade_distance_cm,
            "stop_distance_cm": self.stop_distance_cm,
            "target_face_ratio": self.target_face_ratio,
            "explore_mode": self.explore_mode,
            "mirror_x": self.mirror_x,
        }

    def get_status(self) -> dict:
        vis = self.camera.get_vision_snapshot()
        return {
            "enabled": self.enabled,
            "state": self.state,
            "sonar_note": self.sonar_note,
            "cmd": self.last_cmd,
            "ble_connected": self.driver.connected,
            "ble_mac": self.driver.mac,
            "distance": self.driver.distance,
            "proximity_alert": self.driver.proximity_alert,
            "scan_left": self.last_scan_left,
            "scan_right": self.last_scan_right,
            "motor_l": self.driver.current_l,
            "motor_r": self.driver.current_r,
            "target_visible": self.target_visible,
            "last_score": round(self.last_score, 3),
            "faces_count": len(vis["faces"]),
            "vision_fps": vis["vision_fps"],
            "infer_ms": vis["infer_ms"],
            "track_mode": self.engine.last_track_mode,
            "det_scale": self.engine.last_det_scale,
            "clahe_active": self.engine.last_clahe_active,
            "brightness": self.engine.last_brightness,
            "sharpness": self.engine.last_sharpness,
            "env_free": {
                "left": self.engine.env_free_left,
                "center": self.engine.env_free_center,
                "right": self.engine.env_free_right,
                "flat_wall": self.engine.env_flat_wall,
            },
            "sonar_age_ms": round(self.driver.sonar_age_s() * 1000.0, 0),
            "dist_rate": self.driver.dist_rate_cm_s,
            "target": self.engine.get_target_info(),
            "profiles": self.engine.list_profiles(),
            "config": self.get_config(),
            "events": list(self.events)[-18:],
        }

    def _set_state(self, state: str, cmd: str, note: Optional[str] = None) -> None:
        self.state = state
        self.last_cmd = cmd
        if note is not None:
            self.sonar_note = note
        self.camera.hud_state = state
        self.camera.hud_cmd = cmd
        self.camera.hud_distance = self.driver.distance
        self.camera.hud_sonar_note = self.sonar_note

    async def _drive(self, cmd: str, speed: Optional[int] = None) -> None:
        self.last_cmd = cmd
        self.camera.hud_cmd = cmd
        self.camera.hud_distance = self.driver.distance
        if cmd == "stop":
            self._slew_l = 0.0
            self._slew_r = 0.0
            self._slew_t = 0.0
        if self.driver.connected:
            await self.driver.send(cmd, self.speed if speed is None else speed)

    def _poll_target(self) -> Tuple[Optional[dict], Tuple[int, int]]:
        now = time.monotonic()
        vis = self.camera.get_vision_snapshot()
        target = vis["target"]
        if target is not None:
            self._last_known_target = target
            self.last_score = float(target["score"])
            self.target_visible = True
            return target, vis["frame_shape"]
        if (now - vis["target_time"]) <= 0.20 and self._last_known_target is not None:
            self.target_visible = True
            return self._last_known_target, vis["frame_shape"]
        if self.target_visible:
            self._last_target_lost_at = now
        self.target_visible = False
        self._last_known_target = None
        self.last_score = 0.0
        return None, vis["frame_shape"]

    def _update_radar_bars(
        self,
        left_cm: Optional[float] = None,
        center_cm: Optional[float] = None,
        right_cm: Optional[float] = None,
    ) -> None:
        """Actualiza el mini-radar HUD L|C|R con medidas reales del sensor ultrasónico."""
        def _norm(cm: float) -> float:
            if cm <= 0.0:
                return 0.65
            return round(max(0.0, min(1.0, cm / 150.0)), 2)

        if left_cm is not None:
            self.engine.env_free_left = _norm(left_cm)
        if center_cm is not None:
            self.engine.env_free_center = 0.0 if self.engine.env_flat_wall else _norm(center_cm)
        if right_cm is not None:
            self.engine.env_free_right = _norm(right_cm)

    @staticmethod
    def _is_valid_face_candidate(face: dict, dist: float) -> bool:
        """
        Filtra falsos positivos sobre muebles/tiradores de cajones:
        - Confianza YuNet real (>=0.62) o similitud SFace ya prometedora (>=0.20).
        - Relación de aspecto anatómica (0.55..1.35).
        - Coherencia física con el sonar: una cara real a <=26cm llena >13% del encuadre;
          una mancha pequeña a 20cm es un tirador o reflejo.
        """
        ratio = float(face.get("ratio", 0.0))
        if ratio < 0.032:
            return False
        det_conf = float(face.get("det_conf", 0.0))
        score = float(face.get("score", 0.0))
        if det_conf < 0.62 and score < 0.20:
            return False
        w = float(face.get("w", 0))
        h = max(1.0, float(face.get("h", 1)))
        aspect = w / h
        if aspect < 0.55 or aspect > 1.35:
            return False
        if 0.0 < dist <= 26.0 and ratio < 0.13 and score < 0.26:
            return False
        return True

    def _poll_any_face(self) -> Optional[dict]:
        """Devuelve la cara humana válida más grande visible (filtrando ruido de muebles)."""
        if time.monotonic() < self._inspect_cooldown_until:
            return None
        vis = self.camera.get_vision_snapshot()
        dist = self.driver.distance
        cands = [f for f in vis["faces"] if self._is_valid_face_candidate(f, dist)]
        if not cands:
            return None
        return max(cands, key=lambda f: f.get("w", 0) * f.get("h", 0))

    @staticmethod
    def _select_best_polar_heading(
        samples: List[Tuple[float, float]], total_s: float
    ) -> Tuple[float, float]:
        """
        Encuentra el ángulo (tiempo en [0, total_s)) del pasillo MÁS ANCHO Y PROFUNDO
        usando el percentil 30 sobre una ventana circular de +-0.16s (~+-26°).
        Esto descarta rebotes especulares puntuales en muebles blancos lisos y apunta
        directamente a lo largo del pasillo real de la habitación.
        """
        if not samples or total_s <= 0.1:
            return 0.0, 0.0

        clean = []
        for t, d in samples:
            val = 0.0 if d <= 0.0 else min(320.0, float(d))
            clean.append((t % total_s, val))

        win_half = 0.16
        best_t = clean[0][0]
        best_score = -1.0
        for t0, _ in clean:
            nbrs = []
            for t1, d1 in clean:
                dt = abs(t1 - t0)
                dt = min(dt, total_s - dt)
                if dt <= win_half:
                    nbrs.append(d1)
            if not nbrs:
                continue
            nbrs.sort()
            # Percentil 30: exige que TODO el sector de ~52° esté abierto (descarta picos falsos)
            q_idx = max(0, int((len(nbrs) - 1) * 0.30))
            score = nbrs[q_idx]
            if score > best_score:
                best_score = score
                best_t = t0

        return best_t, max(0.0, best_score)

    async def _stabilized_corridor_peek(
        self,
        duration_s: float = 0.26,
        note: str = "Ojeando pasillo en alta resolución...",
    ) -> str:
        """
        Breve pausa estable (~0.25s) en 480x360 al encarar un pasillo abierto para
        capturar 3-4 frames nítidos sin desenfoque y detectar caras hasta 3m de distancia.
        """
        self.camera.high_res_hint = True
        self._set_state("OJEANDO_PASILLO", "stop", note)
        await self._drive("stop")
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            if self._stop_requested or not self.enabled:
                return "paused"
            tgt, _ = self._poll_target()
            if tgt is not None:
                return "target"
            if self._poll_any_face() is not None:
                return "face"
            await asyncio.sleep(0.025)
        return "done"

    async def _brake_pause(self, pause_s: float = 0.18) -> None:
        """
        Frena suavemente a (0,0) y deja asentar el chasis antes de invertir sentido de marcha,
        evitando caballitos o vuelcos por el centro de gravedad alto de la carcasa 3D.
        """
        if self.last_cmd != "stop" or abs(self.driver.current_l) > 20 or abs(self.driver.current_r) > 20:
            await self._drive("stop")
            await asyncio.sleep(pause_s)

    async def _run_timed_move(
        self,
        cmd: str,
        duration_s: float,
        speed: Optional[int] = None,
        abort_on_target: bool = True,
        abort_on_obstacle: bool = False,
        abort_on_face: bool = False,
    ) -> str:
        """
        Ejecuta una maniobra continua en pasos de 0.025s para reaccionar al instante
        si aparece la cara objetivo, cualquier rostro humano, si se pausa o si hay obstáculo.
        """
        if cmd != "stop" and self.last_cmd not in ("stop", cmd):
            opp_turn = {("left", "right"), ("right", "left")}
            if (
                (cmd.startswith("back") and not self.last_cmd.startswith("back"))
                or (self.last_cmd.startswith("back") and not cmd.startswith("back"))
                or ((self.last_cmd, cmd) in opp_turn)
            ):
                await self._brake_pause(0.18)

        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            if self._stop_requested or not self.enabled:
                await self._drive("stop")
                return "paused"
            if abort_on_target:
                tgt, _ = self._poll_target()
                if tgt is not None:
                    return "target"
            if abort_on_face:
                if self._poll_any_face() is not None:
                    return "face"
            if abort_on_obstacle and cmd in FORWARD_COMMANDS:
                if 0.0 < self.driver.distance <= self.evade_distance_cm:
                    await self._drive("stop")
                    return "obstacle"
            await self._drive(cmd, speed)
            await asyncio.sleep(0.025)
        return "done"

    async def _turn_until_clear(
        self,
        turn_dir: str,
        clear_cm: float,
        min_s: float = 0.30,
        max_s: float = 1.55,
        speed: int = 216,
        state_name: str = "ESQUIVANDO",
    ) -> str:
        """
        Giro reactivo continuo guiado SOLO por ultrasonidos y guardia de pared pegada
        (inmune a texturas de suelo de terrazo). Aborta en <25ms si aparece un rostro.
        """
        t0 = time.monotonic()
        while (time.monotonic() - t0) < max_s:
            if self._stop_requested or not self.enabled:
                await self._drive("stop")
                return "paused"
            tgt, _ = self._poll_target()
            if tgt is not None:
                return "target"
            if self._poll_any_face() is not None:
                return "face"

            elapsed = time.monotonic() - t0
            d = self.driver.distance
            self._update_radar_bars(center_cm=d)
            sonar_ok = (d >= clear_cm or d <= 0.0) and (not self.engine.env_flat_wall)
            if elapsed >= min_s and sonar_ok:
                return "clear"

            self._set_state(
                state_name,
                turn_dir,
                f"Buscando salida ({turn_dir.upper()} • {d:.0f}cm)",
            )
            await self._drive(turn_dir, speed=speed)
            await asyncio.sleep(0.025)
        return "timeout"

    async def _measure_sector_turn(
        self,
        turn_dir: str,
        duration_s: float,
        sample_after_s: float,
        speed: int = 216,
        label: str = "Escaneando",
    ) -> Tuple[str, float]:
        """Gira hacia un sector midiendo la mediana ultrasónica al final del giro."""
        t0 = time.monotonic()
        readings: List[float] = []
        while (time.monotonic() - t0) < duration_s:
            if self._stop_requested or not self.enabled:
                await self._drive("stop")
                return "paused", 0.0
            tgt, _ = self._poll_target()
            if tgt is not None:
                return "target", 0.0
            if self._poll_any_face() is not None:
                return "face", 0.0

            elapsed = time.monotonic() - t0
            d = self.driver.distance
            self._update_radar_bars(center_cm=d)
            if elapsed >= sample_after_s and d > 0.0:
                readings.append(min(320.0, float(d)))

            self._set_state("ESQUIVANDO", turn_dir, f"{label} ({turn_dir.upper()} • {d:.0f}cm)")
            await self._drive(turn_dir, speed=speed)
            await asyncio.sleep(0.025)

        if not readings:
            d = self.driver.distance
            med = min(320.0, float(d)) if d > 0.0 else 0.0
        else:
            readings.sort()
            med = readings[len(readings) // 2]
        return "done", round(med, 1)

    async def _smart_ultrasonic_evade(
        self,
        reason: str = "Obstáculo",
        preferred_dir: Optional[str] = None,
    ) -> None:
        """
        Evasión profesional guiada por ultrasonidos (inmune a suelos de terrazo y muebles blancos):
        1. Retrocede SIEMPRE con holgura suficiente (~15-18cm) para despegar la carcasa 3D de muebles.
        2. Escanea primero un sector (~75°). Si ya ve un pasillo muy abierto (>=100cm), sale directo.
        3. Si no, barre el lado opuesto (~150°) y elige el lado con mayor distancia ultrasónica real.
        4. Si ambos lados están cerrados (<52cm: esquina / bajo mesa), retrocede y da media vuelta ~180°.
        5. Hace una breve ojeada nítida (480x360) por el pasillo abierto antes de arrancar.
        """
        now = time.monotonic()
        self._recent_evasions.append(now)
        recent_count = sum(1 for t in self._recent_evasions if (now - t) <= 10.0)

        self.camera.high_res_hint = True
        await self._brake_pause(0.18)
        d0 = self.driver.distance
        self.log_event(
            f"{reason} (sonar={d0:.0f}cm, flat={self.engine.env_flat_wall}, rec={recent_count}).",
            "warn",
        )

        # Paso 1: Retroceso suave pero decidido (202 PWM, sin caballito) para separar la carcasa 3D
        rlow = reason.lower()
        severe = (
            recent_count >= 3
            or "atasco" in rlow
            or "emergencia" in rlow
            or self.engine.env_flat_wall
            or (0.0 < d0 <= 20.0)
        )
        need_backup = severe or (0.0 < d0 <= 32.0) or ("pared" in rlow)
        if need_backup:
            back_time = 0.65 if severe else 0.52
            back_spd = 202
            self._set_state("RETROCEDIENDO", "back", f"Separando de obstáculo ({d0:.0f}cm)...")
            # En retroceso de seguridad solo abortamos si vemos al OBJETIVO real (no por ruido)
            res = await self._run_timed_move("back", back_time, speed=back_spd, abort_on_target=True, abort_on_face=False)
            if res != "done":
                return
            await self._brake_pause(0.18)

        # Paso 2: Elegir primer lado de escaneo evitando repetir el mismo atasco
        if preferred_dir in ("left", "right"):
            dir1 = preferred_dir
        elif recent_count >= 3 or self._evade_dir_streak >= 2:
            dir1 = "left" if self._last_evade_dir == "right" else "right"
            self._evade_dir_streak = 0
        else:
            dir1 = self._last_evade_dir
        opp_dir = "right" if dir1 == "left" else "left"

        # Sector 1 (~75°)
        res1, d1 = await self._measure_sector_turn(
            dir1, duration_s=0.52, sample_after_s=0.26, speed=212, label="Escaneando salida"
        )
        if res1 != "done":
            return
        if dir1 == "left":
            self.last_scan_left = d1
            self._update_radar_bars(left_cm=d1)
        else:
            self.last_scan_right = d1
            self._update_radar_bars(right_cm=d1)

        # Salida rápida si este lado ya abre un pasillo amplio (>=100cm) y no estamos en bucle
        if d1 >= 100.0 and recent_count < 3 and not self.engine.env_flat_wall:
            self._evade_dir_streak = (self._evade_dir_streak + 1) if dir1 == self._last_evade_dir else 1
            self._last_evade_dir = dir1
            self.log_event(f"Pasillo abierto a {dir1.upper()} ({d1:.0f}cm).", "info")
            peek = await self._stabilized_corridor_peek(0.20, f"Pasillo libre ({d1:.0f}cm) • Ojeando...")
            if peek != "done":
                return
            self._set_state("CAMINO_LIBRE", "forward", f"Salida libre ({d1:.0f}cm)")
            self._cruise_start = time.monotonic()
            return

        # Sector 2: barrer al lado contrario (~150° cruzando el centro)
        await self._brake_pause(0.16)
        res2, d2 = await self._measure_sector_turn(
            opp_dir, duration_s=1.02, sample_after_s=0.72, speed=212, label="Comparando otro lado"
        )
        if res2 != "done":
            return
        if opp_dir == "left":
            self.last_scan_left = d2
            self._update_radar_bars(left_cm=d2)
        else:
            self.last_scan_right = d2
            self._update_radar_bars(right_cm=d2)

        # Paso 3: Decisión inteligente por ultrasonidos
        if d1 < 52.0 and d2 < 52.0:
            # Callejón sin salida / esquina cerrada -> retroceder suave y girar ~180° hasta abrir paso
            self.log_event(
                f"Rincón cerrado ({dir1}={d1:.0f}cm, {opp_dir}={d2:.0f}cm). Saliendo con media vuelta.",
                "warn",
            )
            self._recent_evasions.clear()
            self._set_state("CALLEJON", "back", "Rincón cerrado • Saliendo...")
            r_b = await self._run_timed_move("back", 0.52, speed=202, abort_on_target=True, abort_on_face=False)
            if r_b != "done":
                return
            await self._brake_pause(0.16)
            r_u = await self._turn_until_clear(
                turn_dir=opp_dir,
                clear_cm=max(60.0, self.evade_distance_cm + 24.0),
                min_s=0.68,
                max_s=1.75,
                speed=212,
                state_name="ESCAPE_ESQUINA",
            )
            if r_u in ("target", "face", "paused"):
                return
            chosen_dir = opp_dir
        elif d2 >= (d1 - 6.0):
            # Ya estamos encarados hacia el mejor lado (opp_dir)
            chosen_dir = opp_dir
            self.log_event(f"Elegido {opp_dir.upper()} ({d2:.0f}cm vs {dir1.upper()} {d1:.0f}cm).", "info")
        else:
            # El primer lado era claramente mejor -> volver a encararlo
            chosen_dir = dir1
            self.log_event(f"Elegido {dir1.upper()} ({d1:.0f}cm vs {opp_dir.upper()} {d2:.0f}cm).", "info")
            await self._brake_pause(0.16)
            r_back = await self._turn_until_clear(
                turn_dir=dir1,
                clear_cm=min(max(55.0, d1 * 0.85), 95.0),
                min_s=0.62,
                max_s=1.02,
                speed=212,
                state_name="ESQUIVANDO",
            )
            if r_back in ("target", "face", "paused"):
                return

        if chosen_dir == self._last_evade_dir:
            self._evade_dir_streak += 1
        else:
            self._evade_dir_streak = 1
            self._last_evade_dir = chosen_dir

        if recent_count >= 4:
            self._recent_evasions.clear()

        peek = await self._stabilized_corridor_peek(
            0.20, f"Salida libre ({self.driver.distance:.0f}cm) • Ojeando..."
        )
        if peek != "done":
            return

        self._set_state("CAMINO_LIBRE", "forward", f"Salida libre ({self.driver.distance:.0f}cm)")
        self._vis_blocked_since = 0.0
        self._stuck_since = 0.0
        self._visual_stuck_since = 0.0
        self._cruise_start = time.monotonic()

    async def _panorama_360_scan(self, reason: str = "Búsqueda 360°") -> None:
        """
        Barrido panorámico 360° con Mapeo Polar de Ultrasonidos + Alta Resolución (480x360):
        1. Si está pegado a un mueble (<=28cm), retrocede primero para girar sin engancharse.
        2. Gira 360° de forma continua (~2.15s con par real >=207 PWM) registrando el perfil
           polar de sonar cada 25ms mientras busca caras en 480x360 (hasta 3m de alcance).
        3. Si detecta atasco girando (pata de silla), retrocede y libera.
        4. Al acabar sin ver cara, orienta el robot DIRECTAMENTE hacia el pasillo más ancho y
           largo medido durante el 360° y hace una ojeada estable (0.28s en 480x360) antes de avanzar.
        """
        self.camera.high_res_hint = True

        # Separarse primero si estamos pegados a un mueble/pared
        if (0.0 < self.driver.distance <= 28.0) or self.engine.env_flat_wall:
            self._set_state("RETROCEDIENDO", "back", "Tomando margen para escanear 360°...")
            r_pre = await self._run_timed_move("back", 0.50, speed=202, abort_on_target=True, abort_on_face=False)
            if r_pre != "done":
                return
            await self._brake_pause(0.16)

        self._scan_turn_toggle = not self._scan_turn_toggle
        turn_dir = self.last_seen_dir if self._needs_initial_scan else ("left" if self._scan_turn_toggle else "right")
        opp_dir = "right" if turn_dir == "left" else "left"

        total_s = 3.8
        turn_spd = 214
        self._set_state("ESCANEANDO_360", turn_dir, f"{reason} polar ({turn_dir.upper()})...")
        self.log_event(f"{reason}: escaneo polar 360° en 480x360 ({turn_dir}).", "info")

        t0 = time.monotonic()
        polar_samples: List[Tuple[float, float]] = []
        spin_stuck_since = 0.0

        while (time.monotonic() - t0) < total_s:
            if self._stop_requested or not self.enabled:
                await self._drive("stop")
                return
            tgt, _ = self._poll_target()
            if tgt is not None:
                self._needs_initial_scan = False
                return
            if self._poll_any_face() is not None:
                self._needs_initial_scan = False
                return

            now = time.monotonic()
            elapsed = now - t0
            d = self.driver.distance
            polar_samples.append((elapsed, d))
            self._update_radar_bars(center_cm=d)

            # Detección de enganche durante el giro (ej. rueda enganchada en pata de silla)
            if elapsed > 0.35 and self.engine.last_visual_motion < 1.3 and self.engine.last_brightness > 22.0:
                if spin_stuck_since == 0.0:
                    spin_stuck_since = now
                elif (now - spin_stuck_since) > 0.70:
                    spin_stuck_since = 0.0
                    self.log_event("Enganche detectado durante giro 360° -> retrocediendo.", "warn")
                    r_esc = await self._run_timed_move("back", 0.52, speed=202, abort_on_target=True, abort_on_face=False)
                    if r_esc != "done":
                        return
                    await self._brake_pause(0.16)
                    t0 = time.monotonic() - elapsed  # Reanudar tiempo restante
            else:
                spin_stuck_since = 0.0

            self._set_state("ESCANEANDO_360", turn_dir, f"{reason} ({int(min(100, (elapsed / total_s) * 100))}% • {d:.0f}cm)")
            await self._drive(turn_dir, speed=turn_spd)
            await asyncio.sleep(0.025)

        self._needs_initial_scan = False
        self._last_panorama_at = time.monotonic()
        self._forward_explore_s = 0.0
        self._cruise_start = time.monotonic()

        # Orientar el robot hacia el pasillo más ancho y profundo detectado en el perfil polar
        best_t, best_cm = self._select_best_polar_heading(polar_samples, total_s)
        dt_fwd = best_t
        dt_back = max(0.0, total_s - best_t)
        if dt_fwd <= dt_back:
            align_dir, align_s = turn_dir, dt_fwd
        else:
            align_dir, align_s = opp_dir, dt_back

        if align_s >= 0.12 and best_cm > max(48.0, self.driver.distance + 18.0):
            self.log_event(
                f"Pasillo principal localizado ({best_cm:.0f}cm). Orientando ({align_dir} {align_s:.2f}s).",
                "info",
            )
            self._set_state("ORIENTANDO_PASILLO", align_dir, f"Apuntando a pasillo abierto ({best_cm:.0f}cm)")
            res_a = await self._run_timed_move(
                align_dir, min(align_s, total_s * 0.55), speed=turn_spd, abort_on_target=True, abort_on_face=True
            )
            if res_a != "done":
                return

        # Garantizar que no arrancamos mirando a un obstáculo cercano
        if (0.0 < self.driver.distance < (self.evade_distance_cm + 20.0)) or self.engine.env_flat_wall:
            res_c = await self._turn_until_clear(
                turn_dir=turn_dir,
                clear_cm=self.evade_distance_cm + 24.0,
                min_s=0.18,
                max_s=1.40,
                speed=turn_spd,
                state_name="GIRANDO_LIBRE",
            )
            if res_c in ("target", "face", "paused"):
                return

        # Ojeada estable en 480x360 mirando al fondo del pasillo (detecta personas a 2.5-3.5m)
        await self._stabilized_corridor_peek(
            0.28, f"Ojeando pasillo abierto ({self.driver.distance:.0f}cm)..."
        )

    async def _reacquire_target(self) -> bool:
        """
        Re-adquisición continua y fluida tras perder la cara:
        Gira con par real hacia la dirección predicha por Kalman (_err_vx) en 480x360;
        aborta en <25ms en cuanto el rostro (objetivo o candidato) reaparece.
        """
        self.camera.high_res_hint = True
        pred_dir = self.last_seen_dir
        if abs(self._err_vx) > 0.25:
            pred_dir = "left" if self._err_vx < 0 else "right"
        opp_dir = "right" if pred_dir == "left" else "left"

        self._set_state("REBUSCANDO", pred_dir, f"Siguiendo trayectoria ({pred_dir})...")
        res = await self._run_timed_move(
            pred_dir, 0.72, speed=214, abort_on_target=True, abort_on_face=True
        )
        if res in ("target", "face"):
            return True
        if res == "paused":
            return False

        self._set_state("REBUSCANDO", opp_dir, f"Barriendo lado contrario ({opp_dir})...")
        res = await self._run_timed_move(
            opp_dir, 1.15, speed=214, abort_on_target=True, abort_on_face=True
        )
        if res in ("target", "face"):
            return True
        return False

    @staticmethod
    def _apply_motor_deadzone(val: float, deadzone: float = 178.0) -> int:
        """
        Mapea un valor de tracción [-255..255] respetando el PWM real de arranque
        del mBot con peso de Raspberry Pi 4 + batería + chasis (~178 PWM mínimo).
        """
        mag = abs(val)
        if mag < 10.0:
            return 0
        mapped = deadzone + (mag / 255.0) * (255.0 - deadzone)
        mapped = min(255.0, mapped)
        return int(round(mapped if val > 0 else -mapped))

    async def _drive_proportional(
        self,
        raw_err_x: float,
        base_speed: int,
        dist: float,
        face_ratio: float = 0.0,
        kalman_vx_norm: float = 0.0,
    ) -> str:
        """
        Mezclador cinemático diferencial continuo calibrado para mBot real (con Pi 4):
        - Sin zona muerta que trabe las ruedas: arranque inmediato por encima de 178 PWM.
        - Transición continua sin saltos entre avance recto, curva proporcional y giro en el sitio.
        - Slew-rate rápido (1800 PWM/s) solo entre comandos activos para suavidad sin pereza.
        """
        now = time.monotonic()
        if self._smooth_err_x is None:
            self._smooth_err_x = raw_err_x
            self._prev_err_x = raw_err_x
            self._prev_err_t = now
            self._err_vx = kalman_vx_norm
            self._slew_l = float(self.driver.current_l)
            self._slew_r = float(self.driver.current_r)
            self._slew_t = now
        else:
            dt = max(0.02, min(0.25, now - self._prev_err_t))
            alpha = 0.58 if abs(raw_err_x) < 0.22 else 0.78
            self._smooth_err_x = alpha * raw_err_x + (1.0 - alpha) * self._smooth_err_x
            inst_vx = (self._smooth_err_x - self._prev_err_x) / dt
            fused_vx = 0.60 * kalman_vx_norm + 0.40 * inst_vx
            self._err_vx = 0.50 * fused_vx + 0.50 * self._err_vx
            self._prev_err_x = self._smooth_err_x
            self._prev_err_t = now

        err_x = self._smooth_err_x
        abs_err = abs(err_x)

        # 1. Velocidad lineal objetivo calibrada para tracción real del mBot (>= 195 PWM)
        dist_margin = (dist - self.stop_distance_cm) if (0.0 < dist < 400.0) else 85.0
        ratio_margin = max(0.0, self.target_face_ratio - face_ratio)

        if dist_margin <= 20.0 or ratio_margin <= 0.05:
            frac = max(0.0, min(1.0, min(dist_margin / 20.0, ratio_margin / 0.05)))
            max_fwd = 195.0 + frac * max(0.0, min(float(base_speed), 225.0) - 195.0)
        elif abs_err <= 0.18 and dist_margin > 32.0:
            max_fwd = float(min(255, max(base_speed, 245)))
        else:
            max_fwd = float(max(205, base_speed))

        # Atenuación suave de avance al descentrarse (1.0 en centro -> 0.0 en |err_x| >= 0.52)
        align_factor = max(0.0, 1.0 - (min(abs_err, 0.52) / 0.52) ** 1.6)
        v_fwd = max_fwd * align_factor

        # 2. Señal angular PD con banda muerta suave (soft-knee en 0.04)
        pd_raw = err_x + 0.12 * self._err_vx
        if abs(pd_raw) <= 0.04:
            pd_eff = 0.0
        else:
            pd_eff = (pd_raw - 0.04) if pd_raw > 0 else (pd_raw + 0.04)
        pd_eff = max(-0.75, min(0.75, pd_eff))

        omega = pd_eff * 265.0

        # 3. Mezclador diferencial continuo verificado con calculate_motors:
        #    forward = (-spd, +spd), left = (+v, +v), right = (-v, -v)
        target_l = -v_fwd - omega
        target_r = v_fwd - omega

        peak = max(abs(target_l), abs(target_r))
        if peak > 255.0:
            scale = 255.0 / peak
            target_l *= scale
            target_r *= scale

        # Tracción real garantizada: la rueda interior en curva puede bajar hasta 135 si la exterior empuja,
        # pero en pivote (v_fwd < 25) ambas ruedas deben superar 182 PWM para vencer el rozamiento estático.
        dz = 182.0 if v_fwd < 25.0 else 140.0
        cmd_l = float(self._apply_motor_deadzone(target_l, deadzone=dz))
        cmd_r = float(self._apply_motor_deadzone(target_r, deadzone=dz))

        # 4. Slew-rate solo si ya estábamos en movimiento (arranque inmediato desde parado sin atasco)
        slew_dt = max(0.02, min(0.15, now - (self._slew_t or now)))
        if abs(self._slew_l) < 80.0 and abs(self._slew_r) < 80.0:
            self._slew_l = cmd_l
            self._slew_r = cmd_r
        else:
            max_step = 1800.0 * slew_dt
            self._slew_l += max(-max_step, min(max_step, cmd_l - self._slew_l))
            self._slew_r += max(-max_step, min(max_step, cmd_r - self._slew_r))
        self._slew_t = now

        left_pwm = int(max(-255, min(255, round(self._slew_l))))
        right_pwm = int(max(-255, min(255, round(self._slew_r))))

        if v_fwd < 25.0:
            cmd_label = "left" if omega < 0 else ("right" if omega > 0 else "stop")
        elif abs(pd_eff) <= 0.03:
            cmd_label = "forward"
        elif pd_eff < 0:
            cmd_label = "forward_left"
        else:
            cmd_label = "forward_right"

        self.last_cmd = cmd_label
        self.camera.hud_cmd = cmd_label
        self.camera.hud_distance = self.driver.distance
        if self.driver.connected:
            await self.driver.send_raw_motors(left_pwm, right_pwm, cmd_label=cmd_label)
        return cmd_label

    async def _navigation_loop(self) -> None:
        prev_state = self.state
        while not self._stop_requested:
            try:
                now = time.monotonic()
                target, (frame_h, frame_w) = self._poll_target()

                if not self.enabled:
                    self._set_state("PAUSA", "stop", "")
                    self.camera.high_res_hint = False
                    await self._drive("stop")
                    await asyncio.sleep(0.12)
                    continue

                if not self.engine.has_target():
                    self.enabled = False
                    self.camera.high_res_hint = False
                    self._set_state("SIN_OBJETIVO", "stop", "Sube una foto objetivo")
                    await self._drive("stop")
                    await asyncio.sleep(0.15)
                    continue

                dist = self.driver.distance
                self._update_radar_bars(center_cm=dist)

                # --------------------------------------------------------------
                # MODO 1: CARA OBJETIVO DETECTADA -> IR HASTA ELLA CON SONAR
                # --------------------------------------------------------------
                if target is not None:
                    self.camera.high_res_hint = False
                    self._needs_initial_scan = False
                    self._reacquire_done = False

                    err_x = (target["cx"] - (frame_w / 2.0)) / max(1.0, frame_w / 2.0)
                    kalman_vx_norm = float(target.get("vx", 0.0)) / max(1.0, frame_w / 2.0)
                    if self.mirror_x:
                        err_x = -err_x
                        kalman_vx_norm = -kalman_vx_norm

                    self.last_seen_dir = "left" if err_x < 0 else "right"
                    face_ratio = float(target["ratio"])

                    # Histéresis de llegada para evitar oscilaciones en el borde de parada
                    if self._reached_lock:
                        still_reached_face = face_ratio >= max(0.10, self.target_face_ratio - 0.03)
                        still_reached_sonar = (0.0 < dist <= self.stop_distance_cm + 6.0) and (face_ratio >= 0.11)
                        reached = still_reached_face or still_reached_sonar
                        if not reached:
                            self._reached_lock = False
                    else:
                        reached_by_face = face_ratio >= self.target_face_ratio
                        reached_by_sonar = (0.0 < dist <= self.stop_distance_cm) and (face_ratio >= 0.12)
                        reached = reached_by_face or reached_by_sonar
                        if reached:
                            self._reached_lock = True

                    obstacle_in_way = (
                        not reached
                        and (0.0 < dist <= min(22.0, self.stop_distance_cm))
                        and (face_ratio < 0.11)
                    )

                    if reached:
                        if abs(err_x) > 0.28 and dist > 14.0:
                            cmd = "left" if err_x < 0 else "right"
                            self._set_state("CENTRANDO", cmd, f"Objetivo cerca ({dist:.0f}cm) • Centrando")
                            await self._drive(cmd, speed=202)
                        else:
                            self._set_state("OBJETIVO_ALCANZADO", "stop", f"¡Objetivo alcanzado a {dist:.0f}cm!")
                            await self._drive("stop")
                            if prev_state != "OBJETIVO_ALCANZADO":
                                self.log_event(
                                    f"¡Objetivo '{target['label']}' alcanzado! (dist={dist:.0f}cm, sim={self.last_score:.2f})",
                                    "ok",
                                )
                    elif obstacle_in_way:
                        # Obstáculo intermedio -> rodear con sesgo hacia donde está la persona
                        self.log_event(
                            f"Obstáculo intermedio ({dist:.0f}cm) camino al objetivo. Rodeando hacia {self.last_seen_dir}.",
                            "warn",
                        )
                        await self._smart_ultrasonic_evade(
                            reason="Obstáculo hacia objetivo",
                            preferred_dir=self.last_seen_dir,
                        )
                        await self._run_timed_move("forward", 0.45, speed=208, abort_on_target=True, abort_on_obstacle=True)
                    else:
                        if prev_state not in ("SIGUIENDO", "CENTRANDO", "OBJETIVO_ALCANZADO"):
                            self._smooth_err_x = None

                        cmd = await self._drive_proportional(
                            err_x, self.speed, dist, face_ratio=face_ratio, kalman_vx_norm=kalman_vx_norm
                        )
                        mode_tag = self.engine.last_track_mode
                        self._set_state(
                            "SIGUIENDO",
                            cmd,
                            f"Directo a {target['label']} ({self.last_score:.2f} • {mode_tag}) • Sonar {dist:.0f}cm",
                        )
                        if prev_state != "SIGUIENDO":
                            self.log_event(
                                f"Objetivo '{target['label']}' reconocido (sim={self.last_score:.2f}). Yendo directo a por él.",
                                "ok",
                            )

                    prev_state = self.state
                    await asyncio.sleep(0.03)
                    continue

                # --------------------------------------------------------------
                # MODO 2: SIN CARA OBJETIVO -> BÚSQUEDA INTELIGENTE + EXPLORACIÓN
                # --------------------------------------------------------------
                self._smooth_err_x = None
                self._prev_err_x = None
                self._reached_lock = False

                # 0) SEGURIDAD ABSOLUTA PRIMERO (imposible quedarse congelado frente a un mueble):
                #    Si el freno de proximidad (<=16cm) o la pared pegada a la lente están activos,
                #    evadir INMEDIATAMENTE retrocediendo antes de intentar cualquier otra cosa.
                if self.driver.proximity_alert or self.engine.env_flat_wall:
                    why = "Emergencia proximidad (<=16cm)" if self.driver.proximity_alert else "Pared/mueble pegado a la cámara"
                    await self._smart_ultrasonic_evade(reason=why)
                    prev_state = self.state
                    continue

                # 1) Si acabamos de perder a la persona tras seguirla, búsqueda continua predictiva
                if not self._reacquire_done and self._last_target_lost_at > 0:
                    self._reacquire_done = True
                    found = await self._reacquire_target()
                    prev_state = self.state
                    if found:
                        continue

                # 1.5) Verificación activa de rostros humanos VÁLIDOS (filtrando tiradores/reflejos):
                #      - Anti-parpadeo: no reinicia el temporizador por 1 frame perdido (evita bucles infinitos).
                #      - Límite estricto de 1.8s (2.6s si casi supera umbral SFace).
                vis_snap = self.camera.get_vision_snapshot()
                unknown_faces = [
                    f for f in vis_snap["faces"]
                    if not f.get("is_target") and self._is_valid_face_candidate(f, dist)
                ]
                if unknown_faces and now >= self._inspect_cooldown_until:
                    cand = max(unknown_faces, key=lambda f: f.get("w", 0) * f.get("h", 0))
                    self._inspect_last_seen_at = now
                    if self._inspect_started_at == 0.0:
                        self._inspect_started_at = now
                        self._inspect_best_score = float(cand["score"])
                        self.log_event(
                            f"Rostro detectado (conf={cand['det_conf']:.2f}, sim={cand['score']:.2f}). Verificando identidad.",
                            "info",
                        )
                    else:
                        self._inspect_best_score = max(self._inspect_best_score, float(cand["score"]))

                    inspect_elapsed = now - self._inspect_started_at
                    err_u = (cand["cx"] - (frame_w / 2.0)) / max(1.0, frame_w / 2.0)
                    if self.mirror_x:
                        err_u = -err_u
                    self.last_seen_dir = "left" if err_u < 0 else "right"

                    is_promising = self._inspect_best_score >= (self.threshold * 0.78)
                    max_inspect_s = 2.6 if is_promising else 1.8
                    if inspect_elapsed <= max_inspect_s:
                        if cand["ratio"] < 0.13 and (dist <= 0.0 or dist > self.evade_distance_cm + 6.0):
                            # Rostro lejos con camino libre: acercarse suavemente para verlo mejor
                            self.camera.high_res_hint = True
                            cmd = await self._drive_proportional(
                                err_u, min(self.speed, 210), dist, face_ratio=cand["ratio"], kalman_vx_norm=0.0
                            )
                        elif abs(err_u) > 0.22:
                            # Rostro descentrado: girar con par real para centrarlo
                            self.camera.high_res_hint = True
                            cmd = "left" if err_u < 0 else "right"
                            await self._drive(cmd, speed=214)
                        else:
                            # Rostro centrado: estabilizar frame nítido en 480x360 para SFace
                            self.camera.high_res_hint = True
                            cmd = "stop"
                            await self._drive("stop")

                        self._set_state(
                            "VERIFICANDO_CARA",
                            cmd,
                            f"Verificando rostro ({cand['score']:.2f}/{self.threshold:.2f}) • Sonar {dist:.0f}cm",
                        )
                        prev_state = self.state
                        await asyncio.sleep(0.03)
                        continue
                    else:
                        # Confirmado tras verificación que NO es el objetivo -> ignorar 5s y girar fuera
                        best_sc = self._inspect_best_score
                        self._inspect_started_at = 0.0
                        self._inspect_last_seen_at = 0.0
                        self._inspect_best_score = 0.0
                        self._inspect_cooldown_until = now + 5.0
                        away_dir = "right" if self.last_seen_dir == "left" else "left"
                        self.log_event(
                            f"No es el objetivo (máx sim={best_sc:.2f}). Siguiendo exploración.",
                            "info",
                        )
                        await self._run_timed_move(away_dir, 0.50, speed=216, abort_on_target=True)
                        prev_state = self.state
                        continue
                else:
                    # Solo reiniciar temporizador si lleva >0.45s sin ver ningún candidato (anti-bucle)
                    if self._inspect_started_at > 0.0 and (now - self._inspect_last_seen_at) > 0.45:
                        self._inspect_started_at = 0.0
                        self._inspect_best_score = 0.0

                # 2) Escaneo polar 360° al iniciar (localiza caras hasta 3m Y orienta hacia el pasillo libre)
                if self._needs_initial_scan:
                    await self._panorama_360_scan(reason="Búsqueda inicial 360°")
                    prev_state = self.state
                    continue

                if not self.explore_mode:
                    # Giro continuo con par real garantizado en 480x360 si exploración está desactivada
                    self.camera.high_res_hint = True
                    self._set_state("BUSCANDO_SITIO", self.last_seen_dir, "Rotando suavemente buscando objetivo")
                    await self._drive(self.last_seen_dir, speed=214)
                    prev_state = self.state
                    await asyncio.sleep(0.03)
                    continue

                # 3) Detección ultrasónica adaptativa de obstáculos (con predicción de acercamiento TTC):
                #    SIN falsos positivos de bordes sobre suelo de terrazo.
                approach_rate = max(0.0, -self.driver.dist_rate_cm_s)
                dyn_evade_cm = min(self.evade_distance_cm + 16.0, self.evade_distance_cm + approach_rate * 0.24)
                if 0.0 < dist <= dyn_evade_cm:
                    await self._smart_ultrasonic_evade(reason="Obstáculo sonar")
                    prev_state = self.state
                    continue

                # 4) Detección dual rápida de atasco real (captura roces oblicuos contra cajones aunque el sonar rebote)
                is_moving_fwd = self.last_cmd in ("forward", "forward_left", "forward_right")
                if is_moving_fwd and dist < 180.0:
                    if abs(dist - self._last_dist_sample) < 1.8:
                        if self._stuck_since == 0.0:
                            self._stuck_since = now
                        elif (now - self._stuck_since) > 1.8:
                            self._stuck_since = 0.0
                            await self._smart_ultrasonic_evade(reason="Atasco detectado (sonar fijo)")
                            prev_state = self.state
                            continue
                    else:
                        self._stuck_since = 0.0
                        self._last_dist_sample = dist
                else:
                    self._stuck_since = 0.0
                    self._last_dist_sample = dist

                if is_moving_fwd and self.engine.last_visual_motion < 2.0 and self.engine.last_brightness > 22.0:
                    if self._visual_stuck_since == 0.0:
                        self._visual_stuck_since = now
                    elif (now - self._visual_stuck_since) > 1.5:
                        self._visual_stuck_since = 0.0
                        await self._smart_ultrasonic_evade(reason="Atasco detectado (sin avance visual)")
                        prev_state = self.state
                        continue
                else:
                    self._visual_stuck_since = 0.0

                # 5) Tras avanzar ~4.5s (~1.4m) hacia una nueva zona, escaneo polar 360° en 480x360
                if self._forward_explore_s >= self._panorama_travel_s:
                    await self._panorama_360_scan(reason="Búsqueda 360° en nueva zona")
                    prev_state = self.state
                    continue

                # 6) Crucero controlado por pasillo abierto (guiado por ultrasonidos, SIN deriva Sobel):
                #    - Mantiene 480x360 (46ms < 66ms de cámara a 15 FPS) para detectar caras hasta 3m en marcha.
                #    - Velocidad controlada y suave (196..204 PWM) para evitar impactos o vuelcos.
                self.camera.high_res_hint = True
                max_exp_spd = min(self.speed, 204)
                caution_dist = dyn_evade_cm + 32.0
                if 0.0 < dist <= caution_dist:
                    sonar_factor = max(0.0, min(1.0, (dist - dyn_evade_cm) / 32.0))
                else:
                    sonar_factor = 1.0
                cruise_spd = int(196 + sonar_factor * max(0, max_exp_spd - 196))

                l_pwm, r_pwm, cmd_lbl = -cruise_spd, cruise_spd, "forward"
                rem_scan = max(0.0, self._panorama_travel_s - self._forward_explore_s)
                note = f"Explorando pasillo ({dist:.0f}cm • 360° en {rem_scan:.1f}s)"

                self._set_state("EXPLORANDO", cmd_lbl, note)
                if prev_state != "EXPLORANDO":
                    self.log_event(f"Avanzando por pasillo libre ({dist:.0f}cm) en búsqueda 480x360.", "info")
                if self.driver.connected:
                    await self.driver.send_raw_motors(l_pwm, r_pwm, cmd_label=cmd_lbl)

                self._forward_explore_s += 0.04
                prev_state = self.state
                await asyncio.sleep(0.04)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("[Autónomo] Error en bucle de navegación: %s", exc)
                self.camera.high_res_hint = False
                await self._drive("stop")
                await asyncio.sleep(0.25)


# ==============================================================================
# INTERFAZ WEB (ESTILO DARWIN-ROBOT + PANEL SONAR)
# ==============================================================================
HTML_CONTENT = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
<title>Darwin-Robot • Autónomo Ultrasonidos + Cara</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg-base: #06080d;
  --bg-card: rgba(14, 19, 29, 0.84);
  --border: rgba(0, 240, 255, 0.25);
  --cyan: #00f0ff;
  --green: #00ff88;
  --amber: #ff9d00;
  --red: #ff2a55;
  --text: #f0f4fc;
  --dim: #7f8fa4;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  background: var(--bg-base);
  background-image:
    radial-gradient(circle at 50% 0%, rgba(0, 119, 255, 0.14) 0%, transparent 50%),
    linear-gradient(rgba(0, 240, 255, 0.03) 1px, transparent 1px),
    linear-gradient(90deg, rgba(0, 240, 255, 0.03) 1px, transparent 1px);
  background-size: 100% 100%, 32px 32px, 32px 32px;
  color: var(--text);
  font-family: 'Rajdhani', sans-serif;
  min-height: 100vh;
}
header {
  display: flex; justify-content: space-between; align-items: center;
  padding: 12px 22px; background: rgba(10, 14, 23, 0.9);
  border-bottom: 1px solid var(--border); backdrop-filter: blur(10px);
  position: sticky; top: 0; z-index: 50; flex-wrap: wrap; gap: 10px;
}
.brand { display: flex; align-items: center; gap: 12px; }
.dot { width: 12px; height: 12px; border-radius: 50%; background: var(--red); box-shadow: 0 0 10px var(--red); }
.dot.ok { background: var(--green); box-shadow: 0 0 12px var(--green); }
h1 { font-size: 21px; letter-spacing: 1.5px; text-transform: uppercase; display: flex; align-items: center; gap: 10px; }
.badge {
  font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 3px 8px;
  border-radius: 4px; background: rgba(0, 240, 255, 0.14); border: 1px solid var(--cyan); color: var(--cyan);
}
.hdr-meta { font-family: 'JetBrains Mono', monospace; font-size: 12px; color: var(--dim); display: flex; gap: 16px; }
.hdr-meta strong { color: var(--text); }

main {
  max-width: 1280px; margin: 18px auto; padding: 0 16px 28px;
  display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px;
}
@media (max-width: 920px) { main { grid-template-columns: 1fr; } }

.card {
  background: var(--bg-card); border: 1px solid var(--border);
  border-radius: 12px; padding: 16px; backdrop-filter: blur(8px);
}
.card-title {
  font-size: 14px; letter-spacing: 1.2px; text-transform: uppercase;
  color: var(--cyan); margin-bottom: 12px; display: flex; justify-content: space-between; align-items: center;
}

.video-wrap {
  position: relative; width: 100%; aspect-ratio: 4 / 3;
  background: #020408; border-radius: 8px; overflow: hidden; border: 1px solid rgba(0, 240, 255, 0.18);
}
.video-wrap img { width: 100%; height: 100%; object-fit: cover; display: block; }

.stats-grid {
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-top: 12px;
}
@media (max-width: 600px) { .stats-grid { grid-template-columns: repeat(2, 1fr); } }
.stat {
  background: rgba(6, 10, 18, 0.8); border: 1px solid rgba(255,255,255,0.08);
  border-radius: 8px; padding: 10px; text-align: center;
}
.stat-lbl { font-family: 'JetBrains Mono', monospace; font-size: 10px; color: var(--dim); text-transform: uppercase; }
.stat-val { font-family: 'JetBrains Mono', monospace; font-size: 15px; font-weight: 700; margin-top: 4px; color: var(--cyan); }
.stat-val.green { color: var(--green); }
.stat-val.amber { color: var(--amber); }
.stat-val.red { color: var(--red); }

.sonar-bar {
  margin-top: 10px; padding: 10px 12px; border-radius: 8px;
  background: rgba(6, 10, 18, 0.85); border: 1px solid rgba(0, 240, 255, 0.15);
  display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px;
  font-family: 'JetBrains Mono', monospace; font-size: 12px;
}
.sonar-bar .note { color: var(--green); }
.sonar-bar .scans { color: var(--dim); }
.sonar-bar .scans strong { color: var(--cyan); }

.side-col { display: flex; flex-direction: column; gap: 16px; }

.target-box { display: flex; gap: 14px; align-items: center; margin-bottom: 12px; }
.target-thumb {
  width: 84px; height: 84px; border-radius: 10px; overflow: hidden; flex-shrink: 0;
  border: 1px solid var(--border); background: #0a0f18; display: flex; align-items: center; justify-content: center;
  font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--dim); text-align: center;
}
.target-thumb img { width: 100%; height: 100%; object-fit: cover; }
.target-meta { flex: 1; min-width: 0; }
.target-name { font-size: 19px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.target-sub { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--dim); margin-top: 2px; }

.dropzone {
  border: 1.5px dashed rgba(0, 240, 255, 0.4); border-radius: 10px;
  padding: 13px; text-align: center; cursor: pointer; transition: 0.2s;
  background: rgba(0, 240, 255, 0.04);
}
.dropzone:hover, .dropzone.drag { border-color: var(--cyan); background: rgba(0, 240, 255, 0.1); }
.dropzone input { display: none; }
.name-row { display: flex; gap: 8px; margin-bottom: 10px; }
.name-row input {
  flex: 1; background: #090e18; border: 1px solid rgba(255,255,255,0.14);
  color: var(--text); border-radius: 8px; padding: 8px 10px;
  font-family: 'Rajdhani', sans-serif; font-size: 15px; outline: none;
}
.name-row input:focus { border-color: var(--cyan); }

.btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
button {
  font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 16px;
  letter-spacing: 1px; text-transform: uppercase; border-radius: 8px;
  padding: 11px 14px; cursor: pointer; border: 1px solid transparent; transition: 0.2s;
}
.btn-start { background: rgba(0, 255, 136, 0.16); border-color: var(--green); color: var(--green); }
.btn-start:hover { background: rgba(0, 255, 136, 0.28); }
.btn-start.active { background: rgba(255, 157, 0, 0.2); border-color: var(--amber); color: var(--amber); }
.btn-stop { background: rgba(255, 42, 85, 0.18); border-color: var(--red); color: var(--red); }
.btn-stop:hover { background: rgba(255, 42, 85, 0.34); }
.btn-ghost {
  background: rgba(255,255,255,0.05); border-color: rgba(255,255,255,0.16);
  color: var(--dim); font-size: 13px; padding: 6px 10px;
}
.btn-ghost:hover { color: var(--red); border-color: var(--red); }

.slider-group { margin-bottom: 11px; }
.slider-head { display: flex; justify-content: space-between; font-size: 14px; margin-bottom: 4px; }
.slider-head span:last-child { font-family: 'JetBrains Mono', monospace; color: var(--cyan); font-size: 13px; }
input[type=range] { width: 100%; accent-color: var(--cyan); }
.check-row { display: flex; align-items: center; gap: 8px; margin-top: 8px; font-size: 15px; cursor: pointer; }
.check-row input { accent-color: var(--cyan); width: 16px; height: 16px; }

.log-box {
  font-family: 'JetBrains Mono', monospace; font-size: 11px; max-height: 155px;
  overflow-y: auto; background: rgba(4, 7, 13, 0.85); border-radius: 8px;
  padding: 10px; border: 1px solid rgba(255,255,255,0.08);
}
.log-line { margin-bottom: 5px; line-height: 1.35; }
.log-line .t { color: var(--dim); margin-right: 6px; }
.log-line.ok { color: var(--green); }
.log-line.warn { color: var(--amber); }
.log-line.err { color: var(--red); }
.toast {
  margin-top: 8px; font-family: 'JetBrains Mono', monospace; font-size: 12px;
  min-height: 18px; color: var(--cyan);
}
.profiles-title {
  margin-top: 12px; margin-bottom: 8px; font-family: 'JetBrains Mono', monospace;
  font-size: 11px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.8px;
}
.profiles-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(112px, 1fr)); gap: 8px;
}
.prof-card {
  position: relative; border: 1px solid rgba(255,255,255,0.14); border-radius: 9px;
  padding: 6px; background: rgba(7, 11, 20, 0.85); cursor: pointer;
  display: flex; flex-direction: column; align-items: center; gap: 5px; transition: 0.15s;
}
.prof-card:hover { border-color: var(--cyan); }
.prof-card.active { border-color: var(--green); box-shadow: 0 0 12px rgba(0, 255, 136, 0.28); background: rgba(0, 255, 136, 0.08); }
.prof-card img { width: 56px; height: 56px; border-radius: 7px; object-fit: cover; }
.prof-card .p-name {
  font-size: 13px; font-weight: 600; text-align: center; width: 100%;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.prof-card .p-del {
  position: absolute; top: 3px; right: 5px; background: transparent; border: none;
  color: var(--dim); font-size: 14px; padding: 0 3px; cursor: pointer; line-height: 1;
}
.prof-card .p-del:hover { color: var(--red); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div id="bleDot" class="dot"></div>
    <h1>Darwin-Robot <span class="badge">SONAR AUTO + FACE</span></h1>
  </div>
  <div class="hdr-meta">
    <span>BLE: <strong id="bleTxt">Desconectado</strong></span>
    <span>IA: <strong id="fpsTxt">0.0 FPS</strong></span>
  </div>
</header>

<main>
  <section class="card">
    <div class="card-title">
      <span>Cámara + Navegación Inteligente por Ultrasonidos</span>
      <span id="stateBadge" class="badge">PAUSA</span>
    </div>
    <div class="video-wrap">
      <img id="videoStream" src="/video_feed" alt="Video mBot">
    </div>
    <div class="stats-grid">
      <div class="stat">
        <div class="stat-lbl">Estado</div>
        <div id="stState" class="stat-val">PAUSA</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Movimiento</div>
        <div id="stCmd" class="stat-val">STOP</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Similitud</div>
        <div id="stScore" class="stat-val">0.00</div>
      </div>
      <div class="stat">
        <div class="stat-lbl">Ultrasonido</div>
        <div id="stDist" class="stat-val">-- cm</div>
      </div>
    </div>
    <div class="sonar-bar">
      <span id="sonarNote" class="note">En espera.</span>
      <span class="scans">Último escaneo: IZQ <strong id="scanL">--</strong> | DER <strong id="scanR">--</strong></span>
    </div>
  </section>

  <section class="side-col">
    <div class="card">
      <div class="card-title">
        <span>1. Cara Objetivo</span>
        <button id="btnClearTarget" class="btn-ghost" onclick="clearTarget()">Borrar</button>
      </div>
      <div class="target-box">
        <div id="targetThumb" class="target-thumb">Sin foto</div>
        <div class="target-meta">
          <div id="targetName" class="target-name">Ninguna cargada</div>
          <div id="targetSub" class="target-sub">Sube una foto frontal de la persona a encontrar</div>
        </div>
      </div>
      <div class="name-row">
        <input id="inputLabel" type="text" placeholder="Nombre opcional (ej. Gerard)">
      </div>
      <label id="dropzone" class="dropzone">
        <input id="fileInput" type="file" accept="image/*">
        <div><strong>Añadir o arrastrar nueva foto aquí</strong></div>
        <div style="font-size:12px;color:var(--dim);margin-top:3px;">Se guarda en el selector sin borrar las anteriores</div>
      </label>
      <div class="profiles-title">Selector de personas guardadas</div>
      <div id="profilesGrid" class="profiles-grid"></div>
      <div id="uploadMsg" class="toast"></div>
    </div>

    <div class="card">
      <div class="card-title"><span>2. Control Autónomo</span></div>
      <div class="btn-row">
        <button id="btnAuto" class="btn-start" onclick="toggleAuto()">Iniciar Autónomo</button>
        <button class="btn-stop" onclick="emergencyStop()">STOP</button>
      </div>
    </div>

    <div class="card">
      <div class="card-title"><span>3. Navegación Ultrasonidos</span></div>
      <div class="slider-group">
        <div class="slider-head"><span>Velocidad motores</span><span id="valSpeed">212</span></div>
        <input id="rngSpeed" type="range" min="200" max="255" step="5" value="212" oninput="syncConfig()">
      </div>
      <div class="slider-group">
        <div class="slider-head"><span>Esquivar obstáculos (cm)</span><span id="valEvade">34 cm</span></div>
        <input id="rngEvade" type="range" min="18" max="70" step="2" value="34" oninput="syncConfig()">
      </div>
      <div class="slider-group">
        <div class="slider-head"><span>Parada ante objetivo (cm)</span><span id="valDist">24 cm</span></div>
        <input id="rngDist" type="range" min="14" max="60" step="2" value="24" oninput="syncConfig()">
      </div>
      <div class="slider-group">
        <div class="slider-head"><span>Umbral similitud (SFace)</span><span id="valThr">0.36</span></div>
        <input id="rngThr" type="range" min="0.25" max="0.60" step="0.01" value="0.36" oninput="syncConfig()">
      </div>
      <label class="check-row">
        <input id="chkExplore" type="checkbox" checked onchange="syncConfig()">
        <span>Conducir y explorar con ultrasonidos</span>
      </label>
      <label class="check-row">
        <input id="chkMirror" type="checkbox" onchange="syncConfig()">
        <span>Invertir giro Izquierda / Derecha</span>
      </label>
    </div>

    <div class="card">
      <div class="card-title"><span>Registro</span></div>
      <div id="logBox" class="log-box"></div>
    </div>
  </section>
</main>

<script>
let autoEnabled = false;
let configDirty = false;
let cfgTimer = null;
let lastPreviewTs = "";

const fileInput = document.getElementById("fileInput");
const dropzone = document.getElementById("dropzone");

dropzone.addEventListener("dragover", e => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", e => {
  e.preventDefault(); dropzone.classList.remove("drag");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadPhoto(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) uploadPhoto(fileInput.files[0]);
  fileInput.value = "";
});

async function uploadPhoto(file) {
  const msg = document.getElementById("uploadMsg");
  msg.style.color = "var(--cyan)";
  msg.textContent = "Analizando rostro en la foto...";
  const fd = new FormData();
  fd.append("photo", file);
  const lbl = document.getElementById("inputLabel").value.trim();
  if (lbl) fd.append("name", lbl);

  try {
    const res = await fetch("/api/target", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) {
      msg.style.color = "var(--red)";
      msg.textContent = data.error || "Error subiendo la foto";
      return;
    }
    msg.style.color = "var(--green)";
    msg.textContent = `Cara cargada: ${data.name}`;
    document.getElementById("inputLabel").value = "";
    refreshStatus();
  } catch (err) {
    msg.style.color = "var(--red)";
    msg.textContent = "Error de conexión subiendo la foto.";
  }
}

async function clearTarget() {
  await fetch("/api/target", { method: "DELETE" });
  document.getElementById("uploadMsg").textContent = "Objetivo deseleccionado.";
  refreshStatus();
}

async function selectProfile(id) {
  const msg = document.getElementById("uploadMsg");
  const res = await fetch(`/api/targets/${encodeURIComponent(id)}/select`, { method: "POST" });
  if (res.ok) {
    const data = await res.json();
    msg.style.color = "var(--green)";
    msg.textContent = `Siguiendo ahora a: ${data.name}`;
    refreshStatus();
  }
}

async function deleteProfile(ev, id) {
  ev.stopPropagation();
  const res = await fetch(`/api/targets/${encodeURIComponent(id)}`, { method: "DELETE" });
  if (res.ok) {
    document.getElementById("uploadMsg").textContent = "Persona eliminada del selector.";
    refreshStatus();
  }
}

async function toggleAuto() {
  const res = await fetch("/api/auto", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: !autoEnabled })
  });
  const data = await res.json();
  if (!res.ok) {
    const msg = document.getElementById("uploadMsg");
    msg.style.color = "var(--amber)";
    msg.textContent = data.error || "No se pudo iniciar.";
  }
  refreshStatus();
}

async function emergencyStop() {
  await fetch("/api/auto", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ enabled: false })
  });
  refreshStatus();
}

function syncConfig() {
  configDirty = true;
  document.getElementById("valSpeed").textContent = document.getElementById("rngSpeed").value;
  document.getElementById("valEvade").textContent = document.getElementById("rngEvade").value + " cm";
  document.getElementById("valDist").textContent = document.getElementById("rngDist").value + " cm";
  document.getElementById("valThr").textContent = parseFloat(document.getElementById("rngThr").value).toFixed(2);
  clearTimeout(cfgTimer);
  cfgTimer = setTimeout(async () => {
    await fetch("/api/config", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        speed: parseInt(document.getElementById("rngSpeed").value, 10),
        evade_distance_cm: parseFloat(document.getElementById("rngEvade").value),
        stop_distance_cm: parseFloat(document.getElementById("rngDist").value),
        threshold: parseFloat(document.getElementById("rngThr").value),
        explore_mode: document.getElementById("chkExplore").checked,
        mirror_x: document.getElementById("chkMirror").checked
      })
    });
    configDirty = false;
  }, 140);
}

function applyStatus(st) {
  autoEnabled = !!st.enabled;
  const dot = document.getElementById("bleDot");
  dot.className = "dot" + (st.ble_connected ? " ok" : "");
  document.getElementById("bleTxt").textContent = st.ble_connected ? "Conectado" : "Desconectado";
  const extraVis = [st.det_scale, st.clahe_active ? "CLAHE" : "", st.track_mode].filter(Boolean).join(" · ");
  document.getElementById("fpsTxt").textContent = `${(st.vision_fps || 0).toFixed(1)} FPS${extraVis ? " · " + extraVis : ""}`;

  document.getElementById("stateBadge").textContent = st.state;
  const stEl = document.getElementById("stState");
  stEl.textContent = st.state;
  stEl.className = "stat-val " + (
    st.state === "SIGUIENDO" || st.state === "OBJETIVO_ALCANZADO" ? "green" :
    st.state === "ESQUIVANDO" || st.state === "CALLEJON" || st.state === "ESCAPE_ESQUINA" ? "red" :
    st.state === "EXPLORANDO" || st.state === "BARRIDO_VISUAL" || st.state === "REBUSCANDO" || st.state.startsWith("ESCANEANDO") ? "amber" : ""
  );

  document.getElementById("stCmd").textContent = (st.cmd || "stop").toUpperCase();
  const scEl = document.getElementById("stScore");
  scEl.textContent = (st.last_score || 0).toFixed(2);
  scEl.className = "stat-val " + (st.target_visible ? "green" : "");

  const dEl = document.getElementById("stDist");
  dEl.textContent = st.distance < 400 ? `${st.distance.toFixed(0)} cm` : "-- cm";
  dEl.className = "stat-val " + (st.proximity_alert ? "red" : "");

  document.getElementById("sonarNote").textContent = st.sonar_note || "En espera.";
  document.getElementById("scanL").textContent = st.scan_left != null ? `${st.scan_left.toFixed(0)}cm` : "--";
  document.getElementById("scanR").textContent = st.scan_right != null ? `${st.scan_right.toFixed(0)}cm` : "--";

  const btnAuto = document.getElementById("btnAuto");
  btnAuto.textContent = autoEnabled ? "Pausar Autónomo" : "Iniciar Autónomo";
  btnAuto.className = "btn-start" + (autoEnabled ? " active" : "");

  const tgt = st.target || {};
  const thumb = document.getElementById("targetThumb");
  if (tgt.loaded) {
    document.getElementById("targetName").textContent = tgt.name || "Objetivo";
    document.getElementById("targetSub").textContent = "Cargado: " + (tgt.updated_at || "");
    const previewKey = (tgt.id || "") + ":" + (tgt.updated_at || "1");
    if (tgt.has_preview && lastPreviewTs !== previewKey) {
      lastPreviewTs = previewKey;
      thumb.innerHTML = `<img src="/api/target/preview?t=${encodeURIComponent(previewKey)}" alt="Objetivo">`;
    }
  } else {
    lastPreviewTs = "";
    thumb.textContent = "Sin foto";
    document.getElementById("targetName").textContent = "Ninguna cargada";
    document.getElementById("targetSub").textContent = "Selecciona o sube una foto frontal";
  }

  const profiles = st.profiles || [];
  const pGrid = document.getElementById("profilesGrid");
  const pSig = profiles.map(p => `${p.id}:${p.active}:${p.name}`).join("|");
  if (pGrid.dataset.sig !== pSig) {
    pGrid.dataset.sig = pSig;
    pGrid.innerHTML = profiles.length ? profiles.map(p => `
      <div class="prof-card ${p.active ? 'active' : ''}" onclick="selectProfile('${p.id}')">
        <button class="p-del" title="Eliminar" onclick="deleteProfile(event, '${p.id}')">×</button>
        ${p.has_preview ? `<img src="/api/targets/${encodeURIComponent(p.id)}/preview" alt="${p.name}">` : ''}
        <div class="p-name">${p.name}</div>
      </div>
    `).join("") : '<div style="font-size:12px;color:var(--dim);">No hay personas guardadas.</div>';
  }

  if (!configDirty && st.config) {
    document.getElementById("rngSpeed").value = st.config.speed;
    document.getElementById("valSpeed").textContent = st.config.speed;
    document.getElementById("rngEvade").value = st.config.evade_distance_cm;
    document.getElementById("valEvade").textContent = Math.round(st.config.evade_distance_cm) + " cm";
    document.getElementById("rngDist").value = st.config.stop_distance_cm;
    document.getElementById("valDist").textContent = Math.round(st.config.stop_distance_cm) + " cm";
    document.getElementById("rngThr").value = st.config.threshold;
    document.getElementById("valThr").textContent = Number(st.config.threshold).toFixed(2);
    document.getElementById("chkExplore").checked = !!st.config.explore_mode;
    document.getElementById("chkMirror").checked = !!st.config.mirror_x;
  }

  const logBox = document.getElementById("logBox");
  const lines = (st.events || []).slice().reverse().map(ev =>
    `<div class="log-line ${ev.level || ''}"><span class="t">[${ev.time}]</span>${ev.text}</div>`
  ).join("");
  logBox.innerHTML = lines || '<div class="log-line"><span class="t">--:--:--</span>Listo.</div>';
}

async function refreshStatus() {
  try {
    const res = await fetch("/api/status");
    if (res.ok) applyStatus(await res.json());
  } catch (_) {}
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = e => {
    try { applyStatus(JSON.parse(e.data)); } catch (_) {}
  };
  ws.onclose = () => setTimeout(connectWS, 1500);
}

refreshStatus();
connectWS();
</script>
</body>
</html>
"""


# ==============================================================================
# SERVIDOR WEB aiohttp + SSL
# ==============================================================================
def ensure_ssl_cert(cert_dir: str) -> Tuple[Optional[str], Optional[str]]:
    os.makedirs(cert_dir, exist_ok=True)
    cert_file = os.path.join(cert_dir, "mbot.crt")
    key_file = os.path.join(cert_dir, "mbot.key")
    if not (os.path.exists(cert_file) and os.path.exists(key_file)):
        cmd = [
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", key_file, "-out", cert_file,
            "-days", "365", "-nodes",
            "-subj", "/CN=raspberrypi.local/O=Darwin-Robot/C=ES",
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            log.warning("[HTTPS] No se pudo generar certificado: %s", exc)
            return None, None
    return cert_file, key_file


async def run_server(args: argparse.Namespace) -> None:
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    engine = TargetFaceEngine(YUNET_MODEL, SFACE_MODEL, CFG.target_dir)
    if args.photo:
        engine.set_target_from_path(args.photo, label=args.name)

    driver = MbotDriver(CFG.mac, CFG.char_uuid, watchdog_timeout=CFG.watchdog_timeout, hard_stop_cm=16.0)
    camera = VisionCamera(engine, preferred_device=args.camera)
    navigator = UltrasonicAutonomousNavigator(driver, camera, engine)

    ws_clients: Set[web.WebSocketResponse] = set()

    async def handle_index(_request: web.Request) -> web.Response:
        return web.Response(text=HTML_CONTENT, content_type="text/html")

    async def handle_video_feed(request: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "multipart/x-mixed-replace; boundary=frame",
                "Cache-Control": "no-cache, no-store, must-revalidate",
            },
        )
        await resp.prepare(request)
        camera.add_stream_client()
        last_seq = -1
        try:
            while not stop_event.is_set():
                seq, jpeg = await camera.wait_next_frame(last_seq, timeout=0.5)
                if jpeg and seq != last_seq:
                    last_seq = seq
                    await resp.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode()
                        + b"\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
        except (asyncio.CancelledError, ConnectionResetError, BrokenPipeError):
            pass
        finally:
            camera.remove_stream_client()
        return resp

    async def handle_status(_request: web.Request) -> web.Response:
        return web.json_response(navigator.get_status())

    async def handle_upload_target(request: web.Request) -> web.Response:
        try:
            reader = await request.multipart()
            photo_bytes: Optional[bytes] = None
            filename = "Objetivo"
            custom_name = ""

            while True:
                part = await reader.next()
                if part is None:
                    break
                if part.name == "photo":
                    if part.filename:
                        filename = os.path.splitext(part.filename)[0]
                    chunks = []
                    total = 0
                    while True:
                        chunk = await part.read_chunk(65536)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > 15 * 1024 * 1024:
                            return web.json_response({"error": "Imagen demasiado grande (máx 15 MB)."}, status=413)
                        chunks.append(chunk)
                    photo_bytes = b"".join(chunks)
                elif part.name == "name":
                    custom_name = (await part.text()).strip()

            if not photo_bytes:
                return web.json_response({"error": "No se recibió ninguna foto."}, status=400)

            label = custom_name or filename
            info = await loop.run_in_executor(None, engine.set_target_from_bytes, photo_bytes, label)
            navigator.log_event(f"Foto objetivo cargada: '{info['name']}'.", "ok")
            return web.json_response(info)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except Exception as exc:
            log.exception("[API] Error procesando foto objetivo")
            return web.json_response({"error": f"Error interno: {exc}"}, status=500)

    async def handle_delete_target(_request: web.Request) -> web.Response:
        await navigator.set_enabled(False)
        engine.clear_target()
        navigator.log_event("Foto objetivo borrada.", "warn")
        return web.json_response({"ok": True})

    async def handle_target_preview(_request: web.Request) -> web.Response:
        data = engine.get_preview_bytes()
        if not data:
            return web.Response(status=404, text="Sin preview")
        return web.Response(body=data, content_type="image/jpeg")

    async def handle_list_targets(_request: web.Request) -> web.Response:
        return web.json_response({"profiles": engine.list_profiles()})

    async def handle_select_target(request: web.Request) -> web.Response:
        pid = request.match_info["id"]
        try:
            info = engine.select_profile(pid)
            navigator.log_event(f"Objetivo cambiado a '{info['name']}'.", "ok")
            return web.json_response(info)
        except KeyError:
            return web.json_response({"error": "Perfil no encontrado"}, status=404)

    async def handle_delete_profile(request: web.Request) -> web.Response:
        pid = request.match_info["id"]
        ok = engine.delete_profile(pid)
        if not ok:
            return web.json_response({"error": "Perfil no encontrado"}, status=404)
        if not engine.has_target():
            await navigator.set_enabled(False)
        navigator.log_event(f"Perfil '{pid}' eliminado.", "warn")
        return web.json_response({"ok": True})

    async def handle_profile_preview(request: web.Request) -> web.Response:
        pid = request.match_info["id"]
        data = engine.get_preview_bytes(pid)
        if not data:
            return web.Response(status=404, text="Sin preview")
        return web.Response(body=data, content_type="image/jpeg")

    async def handle_auto(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "JSON inválido"}, status=400)
        ok, msg = await navigator.set_enabled(bool(payload.get("enabled", False)))
        if not ok:
            return web.json_response({"error": msg}, status=400)
        return web.json_response({"enabled": navigator.enabled})

    async def handle_config(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "JSON inválido"}, status=400)
        cfg = navigator.update_config(payload)
        return web.json_response(cfg)

    async def handle_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        ws_clients.add(ws)
        try:
            await ws.send_json(navigator.get_status())
            async for _msg in ws:
                pass
        finally:
            ws_clients.discard(ws)
        return ws

    async def telemetry_loop() -> None:
        while not stop_event.is_set():
            if ws_clients:
                payload = navigator.get_status()
                dead = []
                for ws in list(ws_clients):
                    try:
                        await ws.send_json(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    ws_clients.discard(ws)
            await asyncio.sleep(0.18)

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.router.add_get("/", handle_index)
    app.router.add_get("/video_feed", handle_video_feed)
    app.router.add_get("/api/status", handle_status)
    app.router.add_post("/api/target", handle_upload_target)
    app.router.add_delete("/api/target", handle_delete_target)
    app.router.add_get("/api/target/preview", handle_target_preview)
    app.router.add_get("/api/targets", handle_list_targets)
    app.router.add_post("/api/targets/{id}/select", handle_select_target)
    app.router.add_delete("/api/targets/{id}", handle_delete_profile)
    app.router.add_get("/api/targets/{id}/preview", handle_profile_preview)
    app.router.add_post("/api/auto", handle_auto)
    app.router.add_post("/api/config", handle_config)
    app.router.add_get("/ws", handle_ws)

    camera.attach_loop(loop)
    camera.start()
    navigator.start()

    if args.auto and engine.has_target():
        await navigator.set_enabled(True)

    ble_task = None if args.no_ble else asyncio.create_task(driver.run_loop())
    tel_task = asyncio.create_task(telemetry_loop())

    runner = web.AppRunner(app)
    await runner.setup()

    http_port = args.port
    site_http = web.TCPSite(runner, "0.0.0.0", http_port)
    await site_http.start()

    log.info("======================================================================")
    log.info(" DARWIN-ROBOT • AUTÓNOMO POR ULTRASONIDOS + RECONOCIMIENTO FACIAL")
    log.info(" • Web HTTP:   http://raspberrypi.local:%d", http_port)

    if not args.no_https:
        cert_f, key_f = ensure_ssl_cert(CFG.certs_dir)
        if cert_f and key_f:
            try:
                ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
                ssl_ctx.load_cert_chain(cert_f, key_f)
                site_https = web.TCPSite(runner, "0.0.0.0", args.https_port, ssl_context=ssl_ctx)
                await site_https.start()
                log.info(" • Web HTTPS:  https://raspberrypi.local:%d", args.https_port)
            except Exception as exc:
                log.warning(" • Aviso HTTPS: %s", exc)

    log.info(" • mBot BLE:   %s", "DESACTIVADO (--no-ble)" if args.no_ble else CFG.mac)
    log.info(" • Objetivo:   %s", engine.get_target_info()["name"] if engine.has_target() else "Sin foto (súbela en la web)")
    log.info("======================================================================")

    try:
        await stop_event.wait()
    finally:
        log.info("[Shutdown] Deteniendo robot y subsistemas...")
        await navigator.stop()
        driver.request_shutdown()
        tel_task.cancel()
        if ble_task:
            ble_task.cancel()
            await asyncio.gather(ble_task, tel_task, return_exceptions=True)
        else:
            await asyncio.gather(tel_task, return_exceptions=True)
        camera.stop()
        await runner.cleanup()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="mBot autónomo por ultrasonidos + reconocimiento facial objetivo")
    parser.add_argument("--photo", type=str, default=None, help="Ruta a una foto inicial de la persona objetivo")
    parser.add_argument("--name", type=str, default=None, help="Nombre opcional para la foto inicial")
    parser.add_argument("--auto", action="store_true", help="Arranca la navegación autónoma automáticamente")
    parser.add_argument("--camera", type=int, default=0, help="Índice de cámara V4L2 (default: 0)")
    parser.add_argument("--port", type=int, default=CFG.http_port, help=f"Puerto HTTP (default: {CFG.http_port})")
    parser.add_argument("--https-port", type=int, default=CFG.https_port, help=f"Puerto HTTPS (default: {CFG.https_port})")
    parser.add_argument("--no-https", action="store_true", help="Desactiva servidor HTTPS")
    parser.add_argument("--no-ble", action="store_true", help="Solo cámara + web sin conectar al mBot por BLE")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(run_server(parse_args()))
    except KeyboardInterrupt:
        pass
