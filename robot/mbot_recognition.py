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
        spd = 205

    inner_ratio = 0.35
    turn_ratio = 0.85

    if cmd == "forward":
        return (-spd, spd)
    if cmd == "back":
        return (spd, -spd)
    if cmd == "forward_left":
        return (-int(spd * inner_ratio), spd)
    if cmd == "forward_right":
        return (-spd, int(spd * inner_ratio))
    if cmd == "back_left":
        return (int(spd * inner_ratio), -spd)
    if cmd == "back_right":
        return (spd, -int(spd * inner_ratio))
    if cmd == "left":
        v = int(spd * turn_ratio)
        return (v, v)
    if cmd == "right":
        v = int(spd * turn_ratio)
        return (-v, -v)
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
        self.latest_target: Tuple[str, int] = ("stop", 210)

        self.watchdog_timeout = watchdog_timeout
        self.last_motion_time = time.monotonic()

        self._dist_window: collections.deque = collections.deque(maxlen=3)
        self.raw_distance = 999.0
        self.distance = 999.0  # Mediana filtrada (evita picos de ruido)
        self.last_distance_time = 0.0

        # Freno de emergencia físico para impedir colisiones aunque el bucle tarde
        self.proximity_alert_enabled = True
        self.proximity_threshold = hard_stop_cm
        self.proximity_alert = False

        self.rx_buffer = bytearray()
        self._stop_requested = False

    def _reset_state(self) -> None:
        self.connected = False
        self.current_cmd = "stop"
        self.current_l = 0
        self.current_r = 0
        self.latest_target = ("stop", self.current_speed)
        self._dist_window.clear()
        self.raw_distance = 999.0
        self.distance = 999.0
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
                    sensor_task = asyncio.create_task(self._poll_sensors_loop())
                    watchdog_task = asyncio.create_task(self._watchdog_loop())

                    try:
                        while not self._stop_requested and self.client.is_connected:
                            await self.event.wait()
                            self.event.clear()

                            cmd, speed = self.latest_target
                            if self.proximity_alert and cmd in FORWARD_COMMANDS:
                                cmd = "stop"

                            left, right = calculate_motors(cmd, speed)
                            await self._write_raw(pkt_motors(left, right))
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

    async def _write_raw(self, data: bytes) -> None:
        if self.client and self.client.is_connected:
            try:
                await self.client.write_gatt_char(self.char, data, response=False)
            except Exception:
                pass

    async def _poll_sensors_loop(self) -> None:
        ultra_req = pkt_read_sensor(IDX_ULTRASONIC, 0x01, PORT_ULTRASONIC)
        while self.client and self.client.is_connected and not self._stop_requested:
            try:
                await self._write_raw(ultra_req)
                await asyncio.sleep(0.07)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.1)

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
        if msg_idx == IDX_ULTRASONIC and 1.0 <= val < 450.0:
            self.raw_distance = round(val, 1)
            self._dist_window.append(self.raw_distance)
            ordered = sorted(self._dist_window)
            self.distance = ordered[len(ordered) // 2]
            self.last_distance_time = time.monotonic()

            self.proximity_alert = bool(
                self.proximity_alert_enabled and (self.distance <= self.proximity_threshold)
            )
            if self.proximity_alert and self.current_cmd in FORWARD_COMMANDS:
                self.latest_target = ("stop", self.current_speed)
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

        self.latest_target = (cmd, speed)
        self.event.set()


# ==============================================================================
# MOTOR DE RECONOCIMIENTO FACIAL (YuNet + SFace EN OpenCV)
# ==============================================================================
class TargetFaceEngine:
    def __init__(self, yunet_path: str, sface_path: str, target_dir: str):
        if not os.path.isfile(yunet_path) or not os.path.isfile(sface_path):
            raise FileNotFoundError(
                f"Faltan los modelos ONNX en {os.path.dirname(yunet_path)} "
                "(face_detection_yunet_2023mar.onnx y face_recognition_sface_2021dec.onnx)."
            )

        self.target_dir = target_dir
        self.preview_path = os.path.join(target_dir, "target_preview.jpg")
        self.embedding_path = os.path.join(target_dir, "target_embedding.npz")
        self.meta_path = os.path.join(target_dir, "target_meta.json")

        self._live_detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (640, 480), score_threshold=0.72, nms_threshold=0.3, top_k=5000
        )
        self._live_recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

        self._upload_lock = threading.Lock()
        self._upload_detector = cv2.FaceDetectorYN.create(
            yunet_path, "", (640, 480), score_threshold=0.68, nms_threshold=0.3, top_k=5000
        )
        self._upload_recognizer = cv2.FaceRecognizerSF.create(sface_path, "")

        self._target_lock = threading.Lock()
        self._target_feature: Optional[np.ndarray] = None
        self._target_name: str = ""
        self._target_preview_bytes: Optional[bytes] = None
        self._target_updated_at: Optional[str] = None

        self._load_persisted_target()

    @staticmethod
    def _resize_max(img: np.ndarray, max_dim: int = 1024) -> np.ndarray:
        h, w = img.shape[:2]
        if max(h, w) <= max_dim:
            return img
        scale = max_dim / max(h, w)
        return cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    def _load_persisted_target(self) -> None:
        if not (os.path.isfile(self.embedding_path) and os.path.isfile(self.meta_path)):
            return
        try:
            data = np.load(self.embedding_path, allow_pickle=False)
            feat = data["feature"]
            with open(self.meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)
            preview = None
            if os.path.isfile(self.preview_path):
                with open(self.preview_path, "rb") as fh:
                    preview = fh.read()
            with self._target_lock:
                self._target_feature = feat
                self._target_name = meta.get("name", "Objetivo")
                self._target_updated_at = meta.get("updated_at")
                self._target_preview_bytes = preview
            log.info("[FaceEngine] Objetivo restaurado desde disco: %s", self._target_name)
        except Exception as exc:
            log.warning("[FaceEngine] No se pudo restaurar el objetivo previo: %s", exc)

    def has_target(self) -> bool:
        with self._target_lock:
            return self._target_feature is not None

    def get_target_info(self) -> dict:
        with self._target_lock:
            return {
                "loaded": self._target_feature is not None,
                "name": self._target_name,
                "updated_at": self._target_updated_at,
                "has_preview": self._target_preview_bytes is not None,
            }

    def get_preview_bytes(self) -> Optional[bytes]:
        with self._target_lock:
            return self._target_preview_bytes

    def clear_target(self) -> None:
        with self._target_lock:
            self._target_feature = None
            self._target_name = ""
            self._target_preview_bytes = None
            self._target_updated_at = None
        for p in (self.embedding_path, self.meta_path, self.preview_path):
            try:
                if os.path.isfile(p):
                    os.remove(p)
            except OSError:
                pass
        log.info("[FaceEngine] Cara objetivo eliminada.")

    def set_target_from_bytes(self, raw_bytes: bytes, label: str = "Objetivo") -> dict:
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError("El archivo subido no es una imagen válida (JPG/PNG/WEBP).")
        return self._register_target_image(img, label)

    def set_target_from_path(self, path: str, label: Optional[str] = None) -> dict:
        img = cv2.imread(path)
        if img is None or img.size == 0:
            raise ValueError(f"No se pudo leer la imagen: {path}")
        if not label:
            label = os.path.splitext(os.path.basename(path))[0]
        return self._register_target_image(img, label)

    def _register_target_image(self, img: np.ndarray, label: str) -> dict:
        img = self._resize_max(img, max_dim=1024)
        h, w = img.shape[:2]

        with self._upload_lock:
            self._upload_detector.setInputSize((w, h))
            _, faces = self._upload_detector.detect(img)
            if faces is None or len(faces) == 0:
                raise ValueError("No se detectó ninguna cara clara en la foto subida. Prueba con otra foto frontal.")

            scores = faces[:, -1]
            areas = np.maximum(1.0, faces[:, 2] * faces[:, 3])
            best_idx = int(np.argmax(scores * np.sqrt(areas)))
            best_face = faces[best_idx]

            aligned = self._upload_recognizer.alignCrop(img, best_face)
            feat = self._upload_recognizer.feature(aligned)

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

        with self._target_lock:
            self._target_feature = feat.copy()
            self._target_name = clean_name
            self._target_preview_bytes = preview_bytes
            self._target_updated_at = ts

        try:
            np.savez(self.embedding_path, feature=feat)
            with open(self.meta_path, "w", encoding="utf-8") as fh:
                json.dump({"name": clean_name, "updated_at": ts}, fh, ensure_ascii=False)
            if preview_bytes:
                with open(self.preview_path, "wb") as fh:
                    fh.write(preview_bytes)
        except Exception as exc:
            log.warning("[FaceEngine] No se pudo guardar en disco el objetivo: %s", exc)

        log.info("[FaceEngine] Nueva cara objetivo cargada: '%s' (caras detectadas=%d)", clean_name, len(faces))
        return {
            "loaded": True,
            "name": clean_name,
            "updated_at": ts,
            "faces_in_photo": int(len(faces)),
        }

    def analyze_frame(self, frame: np.ndarray, threshold: float) -> Tuple[List[dict], Optional[dict], float]:
        t0 = time.monotonic()
        h, w = frame.shape[:2]

        with self._target_lock:
            target_feat = self._target_feature.copy() if self._target_feature is not None else None
            target_name = self._target_name

        self._live_detector.setInputSize((w, h))
        _, faces = self._live_detector.detect(frame)

        results: List[dict] = []
        best_target: Optional[dict] = None
        best_score = -1.0

        if faces is not None and len(faces) > 0:
            order = np.argsort(-(faces[:, 2] * faces[:, 3]))
            for idx in order[:5]:
                row = faces[idx]
                x, y, fw, fh = [int(v) for v in row[:4]]
                det_conf = float(row[-1])
                score = 0.0
                if target_feat is not None:
                    aligned = self._live_recognizer.alignCrop(frame, row)
                    feat = self._live_recognizer.feature(aligned)
                    score = float(
                        self._live_recognizer.match(
                            feat, target_feat, cv2.FaceRecognizerSF_FR_COSINE
                        )
                    )

                item = {
                    "bbox": (x, y, fw, fh),
                    "det_conf": det_conf,
                    "score": score,
                    "is_target": False,
                    "label": target_name or "Objetivo",
                    "cx": x + fw / 2.0,
                    "cy": y + fh / 2.0,
                    "w": fw,
                    "h": fh,
                    "ratio": fw / max(1.0, float(w)),
                }
                results.append(item)

                if target_feat is not None and score >= threshold and score > best_score:
                    best_score = score
                    best_target = item

        if best_target is not None:
            best_target["is_target"] = True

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
        self.threshold_getter: Callable[[], float] = lambda: CFG.default_cosine_threshold

        self.is_running = False
        self._cap_thread: Optional[threading.Thread] = None
        self._vis_thread: Optional[threading.Thread] = None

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
                    for _ in range(5):
                        ret, frame = cap.read()
                        if ret and frame is not None and frame.size > 0:
                            log.info("[Cámara] Conectada en /dev/video%d", dev)
                            self.device = dev
                            return cap
                        time.sleep(0.04)
                cap.release()
            except Exception:
                pass
        return None

    def _draw_hud(self, frame: np.ndarray) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        cx_mid = w // 2
        dead_px = int(w * 0.09)

        cv2.line(out, (cx_mid - dead_px, 0), (cx_mid - dead_px, h), (50, 75, 95), 1, cv2.LINE_AA)
        cv2.line(out, (cx_mid + dead_px, 0), (cx_mid + dead_px, h), (50, 75, 95), 1, cv2.LINE_AA)
        cv2.drawMarker(out, (cx_mid, h // 2), (0, 220, 255), cv2.MARKER_CROSS, 16, 1)

        with self.det_lock:
            faces = list(self.latest_faces)
            fps = self.vision_fps

        for face in faces:
            x, y, fw, fh = face["bbox"]
            score = face["score"]
            if face["is_target"]:
                color = (88, 255, 0)
                label = f"{face['label']} ({score:.2f})"
                cv2.rectangle(out, (x, y), (x + fw, y + fh), color, 2)
                fcx, fcy = int(face["cx"]), int(face["cy"])
                cv2.line(out, (cx_mid, fcy), (fcx, fcy), (0, 240, 255), 2, cv2.LINE_AA)
                cv2.circle(out, (fcx, fcy), 5, color, -1)
            else:
                color = (0, 165, 255)
                label = f"Otra ({score:.2f})" if self.engine.has_target() else "Cara"
                cv2.rectangle(out, (x, y), (x + fw, y + fh), color, 1)

            ty = max(22, y - 8)
            cv2.putText(out, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 1, cv2.LINE_AA)

        # Barra superior HUD
        overlay = out.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), (10, 14, 22), -1)
        if self.hud_sonar_note:
            cv2.rectangle(overlay, (0, h - 28), (w, h), (10, 14, 22), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0, out)

        dist_str = f"{self.hud_distance:.0f}cm" if self.hud_distance < 400 else "--cm"
        hud_line = f"{self.hud_state} | CMD:{self.hud_cmd.upper()} | SONAR:{dist_str} | IA:{fps:.1f}fps"
        cv2.putText(out, hud_line, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 240, 255), 1, cv2.LINE_AA)
        if self.hud_sonar_note:
            cv2.putText(out, self.hud_sonar_note, (10, h - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (88, 255, 160), 1, cv2.LINE_AA)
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
                            has_viewers = self.stream_clients > 0

                        if has_viewers:
                            hud_frame = self._draw_hud(frame)
                            ok, jpeg = cv2.imencode(".jpg", hud_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
                            if ok:
                                self._publish_jpeg(jpeg.tobytes())
                            rem = 0.040 - (time.monotonic() - t0)
                            if rem > 0.002:
                                time.sleep(rem)
                        else:
                            time.sleep(0.03)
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
        while self.is_running:
            frame = self.get_latest_raw_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            t0 = time.monotonic()
            try:
                thr = float(self.threshold_getter())
                faces, target, infer_ms = self.engine.analyze_frame(frame, threshold=thr)
                now = time.monotonic()
                dt = max(0.001, now - t0)
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else (0.75 * fps_smooth + 0.25 * inst_fps)

                with self.det_lock:
                    self.latest_faces = faces
                    self.latest_target = target
                    if target is not None:
                        self.latest_target_time = now
                    self.latest_infer_ms = round(infer_ms, 1)
                    self.vision_fps = round(fps_smooth, 1)
                    self.frame_shape = frame.shape[:2]
            except Exception as exc:
                log.warning("[Visión] Error analizando frame: %s", exc)
                time.sleep(0.2)

            time.sleep(0.02)

    @staticmethod
    def _make_placeholder_img(text: str) -> np.ndarray:
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(0, 480, 40):
            cv2.line(img, (0, y), (640, y), (20, 28, 40), 1)
        for x in range(0, 640, 40):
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
        self.speed: int = 212
        self.threshold: float = CFG.default_cosine_threshold
        self.evade_distance_cm: float = 30.0     # Distancia a la que esquiva obstáculos explorando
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

        # Temporizadores de patrulla y barrido
        self._cruise_start: float = 0.0
        self._sweep_interval_s: float = 4.2      # Cada ~4.2s de crucero despejado hace barrido visual
        self._local_reacquire_s: float = 2.8     # Al perder al objetivo, escanea local antes de explorar
        self._last_dist_sample: float = 999.0
        self._stuck_since: float = 0.0

        self.events: collections.deque = collections.deque(maxlen=40)
        self._task: Optional[asyncio.Task] = None
        self._stop_requested = False

        self.camera.threshold_getter = lambda: self.threshold
        self.driver.proximity_threshold = 14.0  # Freno físico duro de emergencia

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
            await self.driver.send("stop")
            self.log_event("Navegación autónoma PAUSADA.", "warn")
        else:
            self._cruise_start = time.monotonic()
            self._recent_evasions.clear()
            self._stuck_since = 0.0
            self.last_scan_left = None
            self.last_scan_right = None
            name = self.engine.get_target_info()["name"]
            self.log_event(
                f"Autónomo INICIADO: navegando por ultrasonidos para encontrar a '{name}'.",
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
            "target": self.engine.get_target_info(),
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
        if (now - vis["target_time"]) <= 0.60 and self._last_known_target is not None:
            self.target_visible = True
            return self._last_known_target, vis["frame_shape"]
        if self.target_visible:
            self._last_target_lost_at = now
        self.target_visible = False
        self._last_known_target = None
        self.last_score = 0.0
        return None, vis["frame_shape"]

    async def _run_timed_move(
        self,
        cmd: str,
        duration_s: float,
        speed: Optional[int] = None,
        abort_on_target: bool = True,
        abort_on_obstacle: bool = False,
    ) -> str:
        """
        Ejecuta una maniobra temporizada en pasos de 0.06s para poder reaccionar
        al instante si aparece la cara objetivo, si se pausa, o si hay obstáculo.
        Devuelve: 'done', 'target', 'obstacle', o 'paused'.
        """
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            if self._stop_requested or not self.enabled:
                await self._drive("stop")
                return "paused"
            if abort_on_target:
                tgt, _ = self._poll_target()
                if tgt is not None:
                    return "target"
            if abort_on_obstacle and cmd in FORWARD_COMMANDS:
                if 0.0 < self.driver.distance <= self.evade_distance_cm:
                    await self._drive("stop")
                    return "obstacle"
            await self._drive(cmd, speed)
            await asyncio.sleep(0.06)
        return "done"

    async def _smart_ultrasonic_evade(self, reason: str = "Obstáculo") -> None:
        """
        Maniobra inteligente de evasión usando SOLO el sensor ultrasónico:
        1. Retrocede si está demasiado pegado al obstáculo.
        2. Escanea izquierda y derecha midiendo distancias reales con el sonar.
        3. Detecta callejones sin salida / esquinas (ambos lados bloqueados o evasiones repetidas)
           y sale con marcha atrás + giro 180°.
        4. En caso normal, gira hacia el pasillo más despejado.
        Si aparece la cara objetivo durante el escaneo, interrumpe y la sigue.
        """
        now = time.monotonic()
        self._recent_evasions.append(now)
        # Contamos cuántas evasiones hubo en los últimos 10 segundos (anti-bucle en esquinas)
        recent_count = sum(1 for t in self._recent_evasions if (now - t) <= 10.0)

        self._set_state("ESQUIVANDO", "stop", f"{reason} ({self.driver.distance:.0f}cm) • Escaneando...")
        self.log_event(f"{reason} a {self.driver.distance:.0f} cm. Iniciando escaneo ultrasónico.", "warn")
        await self._drive("stop")
        await asyncio.sleep(0.12)

        # Paso 1: Si está muy pegado (< 18 cm) o atascado en bucle, retroceder primero
        if self.driver.distance <= 18.0 or recent_count >= 4:
            back_time = 0.55 if recent_count >= 4 else 0.35
            self._set_state("RETROCEDIENDO", "back", "Separando de obstáculo...")
            res = await self._run_timed_move("back", back_time, speed=205, abort_on_target=False)
            await self._drive("stop")
            if res == "paused":
                return

        # Si detecta bucle en esquina (>= 4 evasiones en 10s), hacer escape de 180°
        if recent_count >= 4:
            self._recent_evasions.clear()
            turn_dir = "left" if self.last_seen_dir == "right" else "right"
            self._set_state("ESCAPE_ESQUINA", turn_dir, "Anti-atasco: media vuelta 180°")
            self.log_event("Patrón de esquina/atasco detectado. Ejecutando escape 180°.", "warn")
            await self._run_timed_move(turn_dir, 0.95, speed=215, abort_on_target=True)
            await self._drive("stop")
            self._cruise_start = time.monotonic()
            return

        # Paso 2: Mirar a la IZQUIERDA (~45-55°) y medir con ultrasonidos
        self._set_state("ESCANEANDO_IZQ", "left", "Sonar midiendo IZQUIERDA...")
        if await self._run_timed_move("left", 0.36, speed=210, abort_on_target=True) != "done":
            return
        if await self._run_timed_move("stop", 0.24, abort_on_target=True) != "done":
            return
        dist_left = self.driver.distance
        self.last_scan_left = round(dist_left, 1)

        # Paso 3: Mirar a la DERECHA (~90-110° desde izq) y medir con ultrasonidos
        self._set_state("ESCANEANDO_DER", "right", f"IZQ:{dist_left:.0f}cm • Midiendo DERECHA...")
        if await self._run_timed_move("right", 0.72, speed=210, abort_on_target=True) != "done":
            return
        if await self._run_timed_move("stop", 0.24, abort_on_target=True) != "done":
            return
        dist_right = self.driver.distance
        self.last_scan_right = round(dist_right, 1)

        summary = f"Sonar IZQ:{dist_left:.0f}cm | DER:{dist_right:.0f}cm"
        dead_end_thr = self.evade_distance_cm + 6.0

        # Paso 4: Decisión inteligente
        if dist_left < dead_end_thr and dist_right < dead_end_thr:
            # Callejón sin salida: retroceder y girar ~180°
            self._set_state("CALLEJON", "back", f"{summary} -> Callejón, saliendo")
            self.log_event(f"{summary} -> Callejón sin salida. Retrocediendo y girando 180°.", "warn")
            if await self._run_timed_move("back", 0.50, speed=208, abort_on_target=False) == "paused":
                return
            await self._run_timed_move("right", 0.70, speed=215, abort_on_target=True)
            await self._drive("stop")
        elif dist_left > dist_right + 5.0:
            # La izquierda está más libre -> volver hacia la izquierda
            self._set_state("GIRANDO_LIBRE", "left", f"{summary} -> Elige IZQUIERDA")
            self.log_event(f"{summary} -> Camino más libre: IZQUIERDA.", "info")
            await self._run_timed_move("left", 0.72, speed=210, abort_on_target=True)
            await self._drive("stop")
        else:
            # La derecha está igual o más libre -> ya estamos mirando a la derecha
            self._set_state("CAMINO_LIBRE", "stop", f"{summary} -> Elige DERECHA")
            self.log_event(f"{summary} -> Camino más libre: DERECHA.", "info")
            await self._drive("stop")

        self._cruise_start = time.monotonic()

    async def _visual_room_sweep(self) -> None:
        """
        Breve barrido visual en pausa durante la exploración para buscar la cara objetivo
        con frames nítidos a izquierda y derecha, y luego vuelve al rumbo despejado.
        """
        self._set_state("BARRIDO_VISUAL", "stop", "Escaneando entorno buscando cara objetivo...")
        if await self._run_timed_move("stop", 0.25, abort_on_target=True) != "done":
            return

        first = self.last_seen_dir
        second = "right" if first == "left" else "left"

        # Pequeño vistazo hacia un lado
        if await self._run_timed_move(first, 0.30, speed=205, abort_on_target=True) != "done":
            return
        if await self._run_timed_move("stop", 0.30, abort_on_target=True) != "done":
            return
        d_first = self.driver.distance

        # Pequeño vistazo al otro lado
        if await self._run_timed_move(second, 0.60, speed=205, abort_on_target=True) != "done":
            return
        if await self._run_timed_move("stop", 0.30, abort_on_target=True) != "done":
            return
        d_second = self.driver.distance

        # Volver al centro si está despejado, o quedarse en el lado más abierto
        if d_first > d_second + 15.0 and d_second < self.evade_distance_cm + 15.0:
            await self._run_timed_move(first, 0.55, speed=205, abort_on_target=True)
        elif d_second < self.evade_distance_cm + 10.0:
            await self._run_timed_move(first, 0.30, speed=205, abort_on_target=True)
        else:
            await self._run_timed_move(first, 0.30, speed=205, abort_on_target=True)

        await self._drive("stop")
        self._cruise_start = time.monotonic()

    async def _navigation_loop(self) -> None:
        prev_state = self.state
        while not self._stop_requested:
            try:
                now = time.monotonic()
                target, (frame_h, frame_w) = self._poll_target()

                if not self.enabled:
                    self._set_state("PAUSA", "stop", "")
                    await self._drive("stop")
                    await asyncio.sleep(0.12)
                    continue

                if not self.engine.has_target():
                    self.enabled = False
                    self._set_state("SIN_OBJETIVO", "stop", "Sube una foto objetivo")
                    await self._drive("stop")
                    await asyncio.sleep(0.15)
                    continue

                dist = self.driver.distance

                # --------------------------------------------------------------
                # MODO 1: CARA OBJETIVO DETECTADA -> IR HASTA ELLA CON SONAR
                # --------------------------------------------------------------
                if target is not None:
                    err_x = (target["cx"] - (frame_w / 2.0)) / max(1.0, frame_w / 2.0)
                    if self.mirror_x:
                        err_x = -err_x

                    self.last_seen_dir = "left" if err_x < 0 else "right"
                    face_ratio = float(target["ratio"])

                    # ¿Ya llegamos al objetivo?
                    # (cara grande en cámara O sonar cerca con cara razonablemente cercana)
                    reached_by_face = face_ratio >= self.target_face_ratio
                    reached_by_sonar = (0.0 < dist <= self.stop_distance_cm) and (face_ratio >= 0.14)
                    obstacle_in_way = (0.0 < dist <= self.stop_distance_cm) and (face_ratio < 0.14)

                    if reached_by_face or reached_by_sonar:
                        if abs(err_x) > 0.30 and dist > 14.0:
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
                        # La persona está lejos pero hay un obstáculo intermedio (silla/mesa) -> rodear con sonar
                        self.log_event(
                            f"Obstáculo intermedio ({dist:.0f}cm) camino al objetivo. Rodeando con ultrasonidos.",
                            "warn",
                        )
                        await self._smart_ultrasonic_evade(reason="Obstáculo hacia objetivo")
                        # Tras elegir lado libre, avanzamos un poco para rebasar el obstáculo
                        await self._run_timed_move("forward", 0.55, speed=208, abort_on_target=False, abort_on_obstacle=True)
                    else:
                        # Aproximación inteligente: reduce velocidad si el sonar indica cercanía
                        approach_spd = 200 if (0.0 < dist <= self.stop_distance_cm + 22.0) else self.speed
                        if abs(err_x) <= 0.18:
                            cmd = "forward"
                        elif abs(err_x) <= 0.45:
                            cmd = "forward_left" if err_x < 0 else "forward_right"
                        else:
                            cmd = "left" if err_x < 0 else "right"

                        self._set_state(
                            "SIGUIENDO",
                            cmd,
                            f"Objetivo {target['label']} ({self.last_score:.2f}) • Sonar {dist:.0f}cm",
                        )
                        if prev_state != "SIGUIENDO":
                            self.log_event(
                                f"Objetivo detectado (sim={self.last_score:.2f}). Conduciendo hacia él.",
                                "ok",
                            )
                        await self._drive(cmd, speed=approach_spd)

                    prev_state = self.state
                    await asyncio.sleep(0.08)
                    continue

                # --------------------------------------------------------------
                # MODO 2: SIN CARA OBJETIVO -> NAVEGACIÓN AUTÓNOMA POR ULTRASONIDOS
                # --------------------------------------------------------------
                # Si la acabamos de perder hace poco, intento rápido de giro local hacia last_seen_dir
                if self._last_target_lost_at > 0 and (now - self._last_target_lost_at) < self._local_reacquire_s:
                    self._set_state("REBUSCANDO", self.last_seen_dir, f"Buscando última dirección ({self.last_seen_dir})")
                    res = await self._run_timed_move(self.last_seen_dir, 0.25, speed=206, abort_on_target=True)
                    if res == "done":
                        await self._run_timed_move("stop", 0.35, abort_on_target=True)
                    prev_state = self.state
                    continue

                if not self.explore_mode:
                    # Solo rotar en el sitio si el usuario desactivó la exploración
                    self._set_state("BUSCANDO_SITIO", self.last_seen_dir, "Girando en el sitio buscando objetivo")
                    if await self._run_timed_move(self.last_seen_dir, 0.28, speed=206, abort_on_target=True) == "done":
                        await self._run_timed_move("stop", 0.48, abort_on_target=True)
                    prev_state = self.state
                    continue

                # Exploración autónoma por ultrasonidos:
                # 1) ¿Obstáculo frontal detectado por el sonar? -> Evasión inteligente
                if 0.0 < dist <= self.evade_distance_cm:
                    await self._smart_ultrasonic_evade(reason="Obstáculo frontal")
                    prev_state = self.state
                    continue

                # 2) Detección de atasco silencioso (ej. rueda trabada contra alfombra/pata)
                if self.last_cmd == "forward" and dist < 120.0:
                    if abs(dist - self._last_dist_sample) < 1.2:
                        if self._stuck_since == 0.0:
                            self._stuck_since = now
                        elif (now - self._stuck_since) > 3.2:
                            self._stuck_since = 0.0
                            await self._smart_ultrasonic_evade(reason="Posible atasco (distancia fija)")
                            prev_state = self.state
                            continue
                    else:
                        self._stuck_since = 0.0
                        self._last_dist_sample = dist
                else:
                    self._stuck_since = 0.0
                    self._last_dist_sample = dist

                # 3) Barrido visual periódico cada ~4.2s de avance para escanear la habitación
                if (now - self._cruise_start) >= self._sweep_interval_s:
                    await self._visual_room_sweep()
                    prev_state = self.state
                    continue

                # 4) Crucero despejado con velocidad adaptativa según distancia del sonar
                caution_dist = self.evade_distance_cm + 18.0
                if 0.0 < dist <= caution_dist:
                    cruise_spd = 200
                    note = f"Zona precaución ({dist:.0f}cm) • Avanzando lento"
                else:
                    cruise_spd = self.speed
                    note = f"Camino despejado ({dist:.0f}cm) • Explorando"

                self._set_state("EXPLORANDO", "forward", note)
                if prev_state != "EXPLORANDO":
                    self.log_event("Explorando habitación automáticamente con ultrasonidos.", "info")
                await self._drive("forward", speed=cruise_spd)

                prev_state = self.state
                await asyncio.sleep(0.08)

            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.warning("[Autónomo] Error en bucle de navegación: %s", exc)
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
        <div><strong>Subir o arrastrar foto aquí</strong></div>
        <div style="font-size:12px;color:var(--dim);margin-top:3px;">JPG, PNG o WEBP con una cara visible</div>
      </label>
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
        <div class="slider-head"><span>Esquivar obstáculos (cm)</span><span id="valEvade">30 cm</span></div>
        <input id="rngEvade" type="range" min="18" max="70" step="2" value="30" oninput="syncConfig()">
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
  document.getElementById("uploadMsg").textContent = "Objetivo eliminado.";
  refreshStatus();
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
  document.getElementById("fpsTxt").textContent = `${(st.vision_fps || 0).toFixed(1)} FPS`;

  document.getElementById("stateBadge").textContent = st.state;
  const stEl = document.getElementById("stState");
  stEl.textContent = st.state;
  stEl.className = "stat-val " + (
    st.state === "SIGUIENDO" || st.state === "OBJETIVO_ALCANZADO" ? "green" :
    st.state === "ESQUIVANDO" || st.state === "CALLEJON" || st.state === "ESCAPE_ESQUINA" ? "red" :
    st.state === "EXPLORANDO" || st.state === "BARRIDO_VISUAL" || st.state.startsWith("ESCANEANDO") ? "amber" : ""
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
    if (tgt.has_preview && lastPreviewTs !== (tgt.updated_at || "1")) {
      lastPreviewTs = tgt.updated_at || "1";
      thumb.innerHTML = `<img src="/api/target/preview?t=${encodeURIComponent(lastPreviewTs)}" alt="Objetivo">`;
    }
  } else {
    lastPreviewTs = "";
    thumb.textContent = "Sin foto";
    document.getElementById("targetName").textContent = "Ninguna cargada";
    document.getElementById("targetSub").textContent = "Sube una foto frontal de la persona a encontrar";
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

    driver = MbotDriver(CFG.mac, CFG.char_uuid, watchdog_timeout=CFG.watchdog_timeout, hard_stop_cm=14.0)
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
