import asyncio
import base64
import collections
import datetime
import glob
import io
import json
import logging
import os
import re
import shutil
import signal
import ssl
import struct
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from typing import Any, Callable, Coroutine, Dict, List, Optional, Set, Tuple

import aiohttp
from aiohttp import web
import cv2
import numpy as np
from bleak import BleakClient

# ==============================================================================
# LOGGING Y CONFIGURACIÓN CENTRALIZADA (.env + VARIABLES DE ENTORNO)
# ==============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("darwin-robot")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_dotenv_file(path: str) -> None:
    """Carga variables KEY=VALUE desde un fichero .env local sin dependencias externas."""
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
    http_port: int = int(os.environ.get("MBOT_HTTP_PORT", "8080"))
    https_port: int = int(os.environ.get("MBOT_HTTPS_PORT", "8443"))
    stt_host: str = os.environ.get("MBOT_STT_HOST", "127.0.0.1")
    stt_port: int = int(os.environ.get("MBOT_STT_PORT", "8085"))
    stt_threads: int = int(os.environ.get("MBOT_STT_THREADS", "4"))
    stt_audio_ctx: int = int(os.environ.get("MBOT_STT_AUDIO_CTX", "256"))
    stt_default_model: str = os.environ.get("MBOT_STT_MODEL", "base")
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_fast_model: str = os.environ.get("MBOT_GEMINI_FAST_MODEL", "gemini-3.5-flash-lite")
    gemini_smart_model: str = os.environ.get("MBOT_GEMINI_SMART_MODEL", "gemini-3.6-flash")
    gemini_timeout_s: float = float(os.environ.get("MBOT_GEMINI_TIMEOUT", "8.0"))
    gemini_max_rpm: int = int(os.environ.get("MBOT_GEMINI_MAX_RPM", "12"))
    llama_dir: str = os.environ.get(
        "MBOT_LLAMA_DIR",
        next(
            (
                p
                for p in (
                    os.path.join(os.path.dirname(BASE_DIR), "server", "LLM"),
                    "/home/gerardportillopujol/server/LLM",
                    os.path.expanduser("~/server/LLM"),
                    os.path.join(os.path.dirname(BASE_DIR), "LLM"),
                    "/home/gerardportillopujol/LLM",
                    os.path.expanduser("~/LLM"),
                    os.path.join(BASE_DIR, "LLM"),
                )
                if os.path.isdir(p)
            ),
            os.path.join(os.path.dirname(BASE_DIR), "server", "LLM"),
        ),
    )
    llama_host: str = os.environ.get("MBOT_LLAMA_HOST", "127.0.0.1")
    llama_port: int = int(os.environ.get("MBOT_LLAMA_PORT", "8086"))
    llama_threads: int = int(os.environ.get("MBOT_LLAMA_THREADS", "3"))
    llama_enabled: bool = os.environ.get("MBOT_LLAMA_ENABLED", "1") != "0"
    ai_default_route: str = os.environ.get("MBOT_AI_ROUTE", "hybrid")
    auto_tick_seconds: float = float(os.environ.get("MBOT_AUTO_TICK", "4.5"))
    auto_safety_cm: float = float(os.environ.get("MBOT_AUTO_SAFETY_CM", "18.0"))
    watchdog_timeout: float = 1.5
    proximity_threshold: float = 3.0
    recordings_dir: str = os.environ.get("MBOT_RECORDINGS_DIR", os.path.join(BASE_DIR, "recordings"))
    certs_dir: str = os.environ.get("MBOT_CERTS_DIR", os.path.join(BASE_DIR, "certs"))
    models_dir: str = os.path.join(BASE_DIR, "models")
    whisper_dir: str = os.path.join(BASE_DIR, "whisper.cpp")


CFG = RobotConfig()
os.makedirs(CFG.recordings_dir, exist_ok=True)
os.makedirs(CFG.models_dir, exist_ok=True)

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
    """Construye el paquete Makeblock para los dos motores DC."""
    return bytes([0xFF, 0x55, 0x07, 0x00, 0x02, 0x05]) + struct.pack("<hh", int(left), int(right))


def pkt_read_sensor(idx: int, device_id: int, port: int) -> bytes:
    """Construye paquete de lectura Makeblock: 0xFF 0x55 [len] [idx] [action=1] [dev] [port]."""
    return bytes([0xFF, 0x55, 0x04, idx, 0x01, device_id, port])


def calculate_motors(cmd: str, speed) -> Tuple[int, int]:
    """Calcula potencias individuales de ruedas según dirección y velocidad (200-255)."""
    try:
        spd = max(200, min(255, int(speed)))
    except (TypeError, ValueError):
        spd = 200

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
# GESTOR BLUETOOTH BIDIRECCIONAL + WATCHDOG + FRENO POR PROXIMIDAD
# ==============================================================================
class MbotDriver:
    def __init__(self, mac: str, char_uuid: str, watchdog_timeout: float = 1.5, proximity_threshold: float = 3.0):
        self.mac = mac
        self.char = char_uuid
        self.client: Optional[BleakClient] = None
        self.connected = False
        self.current_cmd = "stop"
        self.current_speed = 200
        self.current_l = 0
        self.current_r = 0
        self.event = asyncio.Event()
        self.latest_target: Tuple[str, int] = ("stop", 200)

        self.watchdog_timeout = watchdog_timeout
        self.last_motion_time = time.monotonic()

        self.distance = 999.0
        self.proximity_alert_enabled = False
        self.proximity_threshold = proximity_threshold
        self.proximity_alert = False

        self.rx_buffer = bytearray()
        self._stop_requested = False
        self.on_connected_cb: Optional[Callable[[], Any]] = None
        self._announced_once = False

    def refresh_watchdog(self) -> None:
        self.last_motion_time = time.monotonic()

    def _reset_state(self) -> None:
        self.connected = False
        self.current_cmd = "stop"
        self.current_l = 0
        self.current_r = 0
        self.latest_target = ("stop", self.current_speed)
        self.distance = 999.0
        self.proximity_alert = False
        self.rx_buffer.clear()

    def request_shutdown(self) -> None:
        self._stop_requested = True

    async def run_loop(self) -> None:
        while not self._stop_requested:
            try:
                log.info("[Bluetooth] Conectando a Darwin-Robot (%s)...", self.mac)
                async with BleakClient(self.mac, timeout=10.0) as client:
                    self.client = client
                    self.connected = True
                    log.info("[Bluetooth] ¡Conectado al mBot con éxito!")
                    if not self._announced_once:
                        self._announced_once = True
                        if self.on_connected_cb:
                            try:
                                self.on_connected_cb()
                            except Exception:
                                pass

                    try:
                        await self.client.start_notify(self.char, self._on_ble_data)
                        log.info("[Bluetooth] Suscripción a sensores ACTIVADA.")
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
                await asyncio.sleep(0.08)
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.1)

    async def _watchdog_loop(self) -> None:
        """Detiene los motores si el robot sigue en movimiento sin señal del operador."""
        while self.client and self.client.is_connected and not self._stop_requested:
            try:
                await asyncio.sleep(0.25)
                if self.current_cmd != "stop":
                    if (time.monotonic() - self.last_motion_time) > self.watchdog_timeout:
                        log.warning("[Seguridad] Watchdog: sin señal del operador, motores detenidos.")
                        await self.send("stop")
            except asyncio.CancelledError:
                break
            except Exception:
                await asyncio.sleep(0.25)

    def _on_ble_data(self, _sender, data: bytearray) -> None:
        """Procesa respuestas recibidas del mBot (cabecera 0xFF 0x55)."""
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
        if msg_idx == IDX_ULTRASONIC and 0.0 < val < 450.0:
            self.distance = round(val, 1)
            self.proximity_alert = bool(
                self.proximity_alert_enabled and (self.distance <= self.proximity_threshold)
            )
            if self.proximity_alert and self.current_cmd in FORWARD_COMMANDS:
                log.warning("[Seguridad] Obstáculo a %.1f cm: deteniendo avance.", self.distance)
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
# GESTOR DE CÁMARA V4L2 (CODIFICACIÓN BAJO DEMANDA + STREAM POR EVENTOS + GRABADOR)
# ==============================================================================
class CameraStream:
    """
    Controlador de vídeo optimizado para Raspberry Pi 4:
    - Captura V4L2 en MJPG 640x480 sin reabrir dispositivo.
    - Codifica JPEG bajo demanda (solo si hay clientes viendo o grabando).
    - Notificación asíncrona por asyncio.Event (cero polling en /video_feed).
    - Grabación paralela MP4 H.264 con ffmpeg (zero-copy memoryview) o OpenCV fallback.
    """

    def __init__(self, recordings_dir: str, preferred_device: int = 0):
        self.recordings_dir = recordings_dir
        self.device = preferred_device
        self.quality = "med"
        self.quality_presets = {
            "low": {"size": (480, 360), "jpeg_quality": 45, "fps": 18, "delay": 0.050, "label": "360p • 18 FPS"},
            "med": {"size": (640, 480), "jpeg_quality": 70, "fps": 25, "delay": 0.030, "label": "480p • 25 FPS"},
            "high": {"size": (640, 480), "jpeg_quality": 92, "fps": 30, "delay": 0.010, "label": "HQ • 30 FPS"},
        }

        self.frame_lock = threading.Lock()
        self.last_raw_frame = self._make_placeholder_img("INICIANDO CAMARA...")
        _, jpeg = cv2.imencode(".jpg", self.last_raw_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
        self.last_frame = jpeg.tobytes()
        self.frame_seq = 0
        self.stream_clients = 0
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.async_frame_event: Optional[asyncio.Event] = None

        self.is_running = True
        self._thread: Optional[threading.Thread] = None

        self.is_recording = False
        self.recording_start_time = 0.0
        self.current_rec_filename = ""
        self.current_rec_path = ""
        self.ffmpeg_proc: Optional[subprocess.Popen] = None
        self.video_writer = None
        self.rec_thread: Optional[threading.Thread] = None
        self.rec_lock = threading.Lock()

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        with self.frame_lock:
            self.loop = loop
            self.async_frame_event = asyncio.Event()

    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self.is_running = True
            self._thread = threading.Thread(target=self._capture_thread, name="CameraCapture", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.is_running = False
        if self.is_recording:
            self.stop_recording()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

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

    def _publish_frame(self, raw_frame, jpeg_bytes: Optional[bytes]) -> None:
        with self.frame_lock:
            self.last_raw_frame = raw_frame
            if jpeg_bytes is not None:
                self.last_frame = jpeg_bytes
                self.frame_seq += 1
            loop = self.loop
        if jpeg_bytes is not None and loop and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(self._notify_async_waiters)
            except RuntimeError:
                pass

    async def wait_next_frame(self, last_seq: int, timeout: float = 0.5) -> Tuple[int, Optional[bytes]]:
        with self.frame_lock:
            if self.frame_seq != last_seq:
                return self.frame_seq, self.last_frame
            evt = self.async_frame_event
        if evt is not None:
            try:
                await asyncio.wait_for(evt.wait(), timeout=timeout)
            except asyncio.TimeoutError:
                pass
        with self.frame_lock:
            return self.frame_seq, self.last_frame

    def get_latest_raw_frame(self):
        with self.frame_lock:
            return self.last_raw_frame.copy() if self.last_raw_frame is not None else None

    def get_ai_snapshot(self, target_size: Tuple[int, int] = (384, 288), jpeg_quality: int = 60) -> Tuple[Optional[bytes], Optional[np.ndarray]]:
        """Devuelve (jpeg_bytes, raw_bgr) compacto para baja latencia en Gemini Vision."""
        frame = self.get_latest_raw_frame()
        if frame is None:
            return None, None
        h, w = frame.shape[:2]
        tw, th = target_size
        view = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA) if (w != tw or h != th) else frame
        ok, enc = cv2.imencode(".jpg", view, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
        return (enc.tobytes() if ok else None), frame

    def set_quality(self, q: str) -> bool:
        if q in self.quality_presets:
            self.quality = q
            preset = self.quality_presets[q]
            log.info("[Cámara] Calidad ajustada a %s (%s, JPEG %d%%)", q.upper(), preset["label"], preset["jpeg_quality"])
            return True
        return False

    def get_quality_info(self) -> dict:
        preset = self.quality_presets.get(self.quality, self.quality_presets["med"])
        return {
            "quality": self.quality,
            "label": preset["label"],
            "resolution": f"{preset['size'][0]}x{preset['size'][1]}",
            "jpeg_quality": preset["jpeg_quality"],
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
                            log.info("[Cámara] Conectada correctamente en /dev/video%d", dev)
                            self.device = dev
                            return cap
                        time.sleep(0.04)
                cap.release()
            except Exception:
                pass
        return None

    def _capture_thread(self) -> None:
        cap = self._open_camera()
        fail_count = 0
        placeholder_published = False

        try:
            while self.is_running:
                if cap and cap.isOpened():
                    t_frame = time.monotonic()
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        fail_count = 0
                        placeholder_published = False

                        with self.frame_lock:
                            has_viewers = self.stream_clients > 0

                        if has_viewers or self.is_recording:
                            preset = self.quality_presets.get(self.quality, self.quality_presets["med"])
                            target_w, target_h = preset["size"]
                            jpeg_qual = preset["jpeg_quality"]

                            if has_viewers:
                                if frame.shape[1] != target_w or frame.shape[0] != target_h:
                                    out_frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                                else:
                                    out_frame = frame
                                ret_jpg, jpeg = cv2.imencode(".jpg", out_frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_qual])
                                self._publish_frame(frame, jpeg.tobytes() if ret_jpg else None)
                            else:
                                self._publish_frame(frame, None)
                            rem = preset["delay"] - (time.monotonic() - t_frame)
                            if rem > 0.001:
                                time.sleep(rem)
                        else:
                            self._publish_frame(frame, None)
                            time.sleep(0.06)
                    else:
                        fail_count += 1
                        if fail_count > 30:
                            cap.release()
                            cap = None
                            fail_count = 0
                        time.sleep(0.03)
                else:
                    if not placeholder_published:
                        raw_ph = self._make_placeholder_img("ESPERANDO SEÑAL DE CÁMARA...")
                        _, jpeg = cv2.imencode(".jpg", raw_ph, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
                        self._publish_frame(raw_ph, jpeg.tobytes())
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

    @staticmethod
    def _make_placeholder_img(text: str):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        for y in range(0, 480, 40):
            cv2.line(img, (0, y), (640, y), (20, 25, 35), 1)
        for x in range(0, 640, 40):
            cv2.line(img, (x, 0), (x, 480), (20, 25, 35), 1)
        cv2.putText(img, text, (70, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        return img

    def start_recording(self) -> Optional[str]:
        with self.rec_lock:
            if self.is_recording:
                return self.current_rec_filename

            raw_frame = self.get_latest_raw_frame()
            if raw_frame is None:
                return None

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            h, w = raw_frame.shape[:2]
            self.ffmpeg_proc = None
            self.video_writer = None
            self.current_rec_filename = ""
            self.current_rec_path = ""

            if shutil.which("ffmpeg"):
                filename = f"darwin_rec_{timestamp}.mp4"
                filepath = os.path.join(self.recordings_dir, filename)
                cmd = [
                    "ffmpeg", "-y",
                    "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "20",
                    "-i", "-", "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-preset", "ultrafast", "-movflags", "+faststart",
                    filepath,
                ]
                try:
                    self.ffmpeg_proc = subprocess.Popen(
                        cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                    )
                    self.current_rec_filename = filename
                    self.current_rec_path = filepath
                    log.info("[Grabación] Iniciada en MP4: %s", filepath)
                except Exception as exc:
                    log.warning("[Grabación] Aviso iniciando ffmpeg: %s", exc)
                    self.ffmpeg_proc = None

            if self.ffmpeg_proc is None:
                for codec_tag, ext in (("MJPG", ".avi"), ("mp4v", ".mp4"), ("XVID", ".avi")):
                    filename = f"darwin_rec_{timestamp}{ext}"
                    filepath = os.path.join(self.recordings_dir, filename)
                    try:
                        fourcc = cv2.VideoWriter_fourcc(*codec_tag)
                        writer = cv2.VideoWriter(filepath, fourcc, 20.0, (w, h))
                        if writer.isOpened():
                            self.video_writer = writer
                            self.current_rec_filename = filename
                            self.current_rec_path = filepath
                            log.info("[Grabación] Iniciada con OpenCV (%s): %s", codec_tag, filepath)
                            break
                        writer.release()
                    except Exception:
                        pass

            if self.ffmpeg_proc is None and self.video_writer is None:
                log.error("[Grabación] No se pudo iniciar ni ffmpeg ni VideoWriter.")
                return None

            self.is_recording = True
            self.recording_start_time = time.time()
            self.rec_thread = threading.Thread(target=self._recording_worker, args=(w, h), name="VideoRecorder", daemon=True)
            self.rec_thread.start()
            return self.current_rec_filename

    def _cleanup_writers_locked(self) -> None:
        if self.ffmpeg_proc:
            try:
                if self.ffmpeg_proc.stdin:
                    self.ffmpeg_proc.stdin.close()
                self.ffmpeg_proc.wait(timeout=5.0)
            except Exception:
                try:
                    self.ffmpeg_proc.kill()
                except Exception:
                    pass
            self.ffmpeg_proc = None

        if self.video_writer:
            try:
                self.video_writer.release()
            except Exception:
                pass
            self.video_writer = None

    def _recording_worker(self, w: int, h: int) -> None:
        interval = 1.0 / 20.0
        while self.is_recording:
            t0 = time.time()
            frame = self.get_latest_raw_frame()
            if frame is not None:
                if frame.shape[1] != w or frame.shape[0] != h:
                    frame = cv2.resize(frame, (w, h))
                with self.rec_lock:
                    if not self.is_recording:
                        break
                    if self.ffmpeg_proc:
                        if self.ffmpeg_proc.poll() is not None or not self.ffmpeg_proc.stdin:
                            log.error("[Grabación] ffmpeg terminó inesperadamente.")
                            self.is_recording = False
                            self._cleanup_writers_locked()
                            break
                        try:
                            self.ffmpeg_proc.stdin.write(memoryview(np.ascontiguousarray(frame)))
                        except Exception as exc:
                            log.error("[Grabación] Error escribiendo a ffmpeg: %s", exc)
                            self.is_recording = False
                            self._cleanup_writers_locked()
                            break
                    elif self.video_writer:
                        try:
                            self.video_writer.write(frame)
                        except Exception as exc:
                            log.error("[Grabación] Error en VideoWriter: %s", exc)
                            self.is_recording = False
                            self._cleanup_writers_locked()
                            break
            elapsed = time.time() - t0
            time.sleep(max(0.005, interval - elapsed))

    def stop_recording(self) -> Tuple[Optional[str], float, float]:
        if not self.is_recording and not self.ffmpeg_proc and not self.video_writer:
            return None, 0.0, 0.0

        self.is_recording = False
        if self.rec_thread and self.rec_thread is not threading.current_thread():
            self.rec_thread.join(timeout=2.0)
        self.rec_thread = None

        with self.rec_lock:
            duration = round(time.time() - self.recording_start_time, 1) if self.recording_start_time else 0.0
            filename = self.current_rec_filename
            filepath = self.current_rec_path
            self._cleanup_writers_locked()

            filesize_mb = 0.0
            if filepath and os.path.exists(filepath):
                filesize_mb = round(os.path.getsize(filepath) / (1024 * 1024), 2)

            log.info("[Grabación] FINALIZADA: %s (%.1fs, %.2f MB)", filename, duration, filesize_mb)
            return filename, duration, filesize_mb


# ==============================================================================
# GESTOR DEL ALTAVOZ (PIPER TTS BILINGÜE + WALKIE-TALKIE NO BLOQUEANTE)
# ==============================================================================
def build_audio_env() -> Tuple[Dict[str, str], str]:
    """Construye el entorno para que Piper y ALSA/PipeWire funcionen incluso con sudo."""
    env = os.environ.copy()
    real_user = os.environ.get("SUDO_USER") or "gerardportillopujol"
    user_home = f"/home/{real_user}" if os.path.exists(f"/home/{real_user}") else os.path.expanduser("~")

    piper_local = os.path.join(BASE_DIR, "piper")
    extra_bins = [
        piper_local,
        os.path.join(user_home, "piper"),
        os.path.expanduser("~/piper"),
        "/home/gerardportillopujol/piper",
        os.path.join(user_home, ".local", "bin"),
        os.path.expanduser("~/.local/bin"),
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
    ]
    env["PATH"] = ":".join(extra_bins) + ":" + env.get("PATH", "")
    if os.path.isdir(piper_local):
        env["LD_LIBRARY_PATH"] = f"{piper_local}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

    site_pkgs = glob.glob(os.path.join(user_home, ".local/lib/python*/site-packages"))
    if site_pkgs:
        env["PYTHONPATH"] = ":".join(site_pkgs) + (":" + env["PYTHONPATH"] if "PYTHONPATH" in env else "")

    if os.path.exists("/run/user/1000"):
        env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")

    return env, user_home


AUDIO_ENV, USER_HOME = build_audio_env()


def discover_piper_and_voices() -> Tuple[Optional[str], Dict[str, Optional[str]]]:
    piper_local = os.path.join(BASE_DIR, "piper")
    piper_candidates = [
        os.path.join(piper_local, "piper"),
        os.path.join(USER_HOME, "piper", "piper"),
        os.path.expanduser("~/piper/piper"),
        "/home/gerardportillopujol/piper/piper",
        os.path.join(USER_HOME, ".local", "bin", "piper"),
        os.path.expanduser("~/.local/bin/piper"),
        "/home/gerardportillopujol/.local/bin/piper",
        shutil.which("piper", path=AUDIO_ENV.get("PATH", "")),
    ] + glob.glob("/home/*/.local/bin/piper") + glob.glob("/home/*/piper/piper")

    piper_bin = next((p for p in piper_candidates if p and os.path.exists(p) and os.access(p, os.X_OK)), None)
    if not piper_bin:
        piper_bin = next((p for p in piper_candidates if p and os.path.exists(p)), None)

    search_dirs = [
        piper_local,
        os.path.join(USER_HOME, "piper"),
        os.path.expanduser("~/piper"),
        "/home/gerardportillopujol/piper",
        os.path.join(os.getcwd(), "piper"),
        os.path.join(USER_HOME, "piper_voices"),
        os.path.expanduser("~/piper_voices"),
        "/home/gerardportillopujol/piper_voices",
        USER_HOME,
        os.getcwd(),
        "/home/gerardportillopujol",
    ] + glob.glob("/home/*/piper") + glob.glob("/home/*/piper_voices") + glob.glob("/home/*")

    clean_dirs: List[str] = []
    seen_dirs: Set[str] = set()
    for d in search_dirs:
        if d and os.path.isdir(d) and d not in seen_dirs:
            seen_dirs.add(d)
            clean_dirs.append(d)

    def has_config(model_path: str) -> bool:
        if not model_path or not os.path.exists(model_path):
            return False
        base = model_path[:-5] if model_path.endswith(".onnx") else model_path
        return (
            os.path.exists(model_path + ".json")
            or os.path.exists(base + ".json")
            or os.path.exists(model_path.replace(".onnx", ".onnx.json"))
        )

    voices: Dict[str, Optional[str]] = {"es": None, "en": None}
    known_targets = {
        "es": ["es_ES-sharvard-medium.onnx", "es_ES-davefx-medium.onnx"],
        "en": ["en_US-lessac-medium.onnx", "en_US-amy-medium.onnx", "en_US-ryan-medium.onnx"],
    }

    for lang, names in known_targets.items():
        for d in clean_dirs:
            for name in names:
                cand = os.path.join(d, name)
                if os.path.exists(cand) and has_config(cand):
                    voices[lang] = cand
                    break
            if voices[lang]:
                break

    for d in clean_dirs:
        for cand in glob.glob(os.path.join(d, "*.onnx")):
            bname = os.path.basename(cand).lower()
            if not voices["es"] and ("es_" in bname or "spanish" in bname or "sharvard" in bname) and has_config(cand):
                voices["es"] = cand
            if not voices["en"] and ("en_" in bname or "english" in bname or "lessac" in bname) and has_config(cand):
                voices["en"] = cand

    log.info("[Altavoz Piper] Binario: %s", piper_bin)
    log.info("[Altavoz Piper] Modelo ES: %s", voices["es"])
    log.info("[Altavoz Piper] Modelo EN: %s", voices["en"])
    return piper_bin, voices


PIPER_BIN, PIPER_VOICES = discover_piper_and_voices()
current_tts_lang = "es"

for _sp in glob.glob(os.path.join(USER_HOME, ".local/lib/python*/site-packages")):
    if _sp not in sys.path:
        sys.path.append(_sp)

try:
    import onnxruntime as _ort
    from piper.voice import PiperVoice as _PiperVoice, SynthesisConfig as _PiperSynCfg
    from piper.config import PiperConfig as _PiperConfig
    _HAS_PIPER_PY = True
except Exception:
    _HAS_PIPER_PY = False
    _ort = None
    _PiperVoice = None
    _PiperSynCfg = None
    _PiperConfig = None

_PIPER_VOICE_CACHE: Dict[str, Any] = {}
_piper_load_lock = threading.Lock()
_tts_synth_lock = threading.Lock()

speaker_lock = threading.Lock()
active_piper_proc: Optional[subprocess.Popen] = None
active_aplay_proc: Optional[subprocess.Popen] = None
talk_aplay_proc: Optional[subprocess.Popen] = None
_active_tts_jobs = 0
_tts_gen = 0


def _terminate_proc(proc: Optional[subprocess.Popen]) -> None:
    if not proc:
        return
    try:
        if proc.stdin and not proc.stdin.closed:
            proc.stdin.close()
    except Exception:
        pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=0.6)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def is_speaker_busy() -> bool:
    return (
        _active_tts_jobs > 0
        or (active_aplay_proc is not None and active_aplay_proc.poll() is None)
        or (talk_aplay_proc is not None and talk_aplay_proc.poll() is None)
    )


def silence_speaker() -> None:
    """Silencia inmediatamente cualquier síntesis Piper, TTS o Walkie-Talkie en curso."""
    global active_piper_proc, active_aplay_proc, talk_aplay_proc, _tts_gen
    with speaker_lock:
        _tts_gen += 1
        old_piper = active_piper_proc
        old_tts = active_aplay_proc
        old_talk = talk_aplay_proc
        active_piper_proc = None
        active_aplay_proc = None
        talk_aplay_proc = None
    _terminate_proc(old_piper)
    _terminate_proc(old_tts)
    _terminate_proc(old_talk)


def _open_aplay_stream(rate: int) -> subprocess.Popen:
    """Abre aplay con buffer ALSA de baja latencia (80ms) y fallback estándar si fuera necesario."""
    low_lat = ["aplay", "-q", "-B", "80000", "-F", "20000", "-r", str(rate), "-f", "S16_LE", "-t", "raw", "-"]
    proc = subprocess.Popen(low_lat, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=AUDIO_ENV)
    if proc.poll() is not None and proc.returncode != 0:
        return subprocess.Popen(
            ["aplay", "-q", "-r", str(rate), "-f", "S16_LE", "-t", "raw", "-"],
            stdin=subprocess.PIPE, stderr=subprocess.DEVNULL, env=AUDIO_ENV,
        )
    return proc


def _load_piper_voice_sync(voice_model: str) -> Optional[Any]:
    """Carga y mantiene caliente PiperVoice ONNX (4 hilos) en RAM para síntesis sin cold-start."""
    if not _HAS_PIPER_PY or not voice_model or not os.path.isfile(voice_model):
        return None
    cached = _PIPER_VOICE_CACHE.get(voice_model)
    if cached is not None:
        return cached
    with _piper_load_lock:
        cached = _PIPER_VOICE_CACHE.get(voice_model)
        if cached is not None:
            return cached
        cfg_path = voice_model + ".json"
        if not os.path.isfile(cfg_path):
            cfg_path = voice_model.replace(".onnx", ".onnx.json")
        if not os.path.isfile(cfg_path):
            return None
        try:
            with open(cfg_path, "r", encoding="utf-8") as fh:
                cfg_dict = json.load(fh)
            so = _ort.SessionOptions()
            so.intra_op_num_threads = min(4, max(2, os.cpu_count() or 4))
            so.inter_op_num_threads = 1
            sess = _ort.InferenceSession(voice_model, sess_options=so, providers=["CPUExecutionProvider"])
            pv = _PiperVoice(config=_PiperConfig.from_dict(cfg_dict), session=sess)
            syn_cfg = _PiperSynCfg(length_scale=0.92)
            # Warmup rápido para compilar grafos ORT fuera de la ruta crítica
            for _ in pv.synthesize("Hola.", syn_config=syn_cfg):
                break
            _PIPER_VOICE_CACHE[voice_model] = pv
            log.info("[Altavoz Piper] Motor residente cálido en RAM: %s", os.path.basename(voice_model))
            return pv
        except Exception as exc:
            log.warning("[Altavoz Piper] No se pudo precargar PiperVoice (%s): %s", os.path.basename(voice_model), exc)
            return None


def prewarm_piper_voices_async(delay_s: float = 2.2) -> None:
    """Precarga la voz activa en segundo plano escalonada tras el arranque de Whisper/LLM."""
    def _warm():
        if delay_s > 0:
            time.sleep(delay_s)
        vm = PIPER_VOICES.get(current_tts_lang) or PIPER_VOICES.get("es") or PIPER_VOICES.get("en")
        if vm:
            _load_piper_voice_sync(vm)
    if _HAS_PIPER_PY:
        threading.Thread(target=_warm, name="PiperPrewarm", daemon=True).start()


def split_tts_clauses(text: str) -> List[str]:
    """Divide frases largas en cláusulas para iniciar la voz tras ~270ms sin esperas."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    sents = [s.strip() for s in re.split(r"(?<=[.!?;:])\s+", cleaned) if s.strip()]
    out: List[str] = []
    for s in sents:
        if len(s) > 40 and ", " in s:
            left, right = s.split(", ", 1)
            if len(left.split()) >= 2 and len(right.split()) >= 3:
                out.append(left.strip() + ",")
                out.append(right.strip())
                continue
        out.append(s)
    return out


def play_pcm_to_speaker(raw_pcm_bytes: bytes, rate: int = 22050) -> None:
    global active_aplay_proc, talk_aplay_proc
    with speaker_lock:
        old_tts = active_aplay_proc
        old_talk = talk_aplay_proc
        active_aplay_proc = None
        if old_talk and old_talk.poll() is None:
            talk_aplay_proc = None

    _terminate_proc(old_tts)
    if old_talk:
        _terminate_proc(old_talk)

    proc = None
    try:
        proc = _open_aplay_stream(rate)
        with speaker_lock:
            active_aplay_proc = proc
        proc.communicate(input=raw_pcm_bytes)
    except Exception as exc:
        log.error("[Altavoz] Error reproduciendo audio: %s", exc)
    finally:
        with speaker_lock:
            if active_aplay_proc is proc:
                active_aplay_proc = None


def _stream_piper_py(pv: Any, text: str, my_gen: int) -> None:
    """Sintetiza por cláusulas directo hacia un único stream aplay de baja latencia."""
    global active_aplay_proc, talk_aplay_proc
    rate = int(getattr(pv.config, "sample_rate", 22050))
    syn_cfg = _PiperSynCfg(length_scale=0.92)
    clauses = split_tts_clauses(text)

    with speaker_lock:
        if my_gen != _tts_gen:
            return
        old_tts = active_aplay_proc
        old_talk = talk_aplay_proc
        active_aplay_proc = None
        if old_talk and old_talk.poll() is None:
            talk_aplay_proc = None
    _terminate_proc(old_tts)
    if old_talk:
        _terminate_proc(old_talk)

    aplay_p: Optional[subprocess.Popen] = None
    try:
        aplay_p = _open_aplay_stream(rate)
        with speaker_lock:
            if my_gen != _tts_gen:
                _terminate_proc(aplay_p)
                aplay_p = None
                return
            active_aplay_proc = aplay_p

        with _tts_synth_lock:
            for clause in clauses:
                if my_gen != _tts_gen or aplay_p.poll() is not None:
                    break
                for chunk in pv.synthesize(clause, syn_config=syn_cfg):
                    if my_gen != _tts_gen or aplay_p.poll() is not None:
                        break
                    pcm = getattr(chunk, "audio_int16_bytes", b"")
                    if pcm and aplay_p.stdin:
                        aplay_p.stdin.write(pcm)
                        aplay_p.stdin.flush()

        if aplay_p and aplay_p.stdin and not aplay_p.stdin.closed:
            aplay_p.stdin.close()
        if aplay_p and my_gen == _tts_gen:
            aplay_p.wait(timeout=20)
    finally:
        _terminate_proc(aplay_p)
        with speaker_lock:
            if active_aplay_proc is aplay_p:
                active_aplay_proc = None


def speak_text(text: str, lang: Optional[str] = None) -> bool:
    global PIPER_BIN, PIPER_VOICES, _active_tts_jobs, _tts_gen, active_piper_proc, active_aplay_proc
    if not text or not text.strip():
        return False

    use_lang = lang if lang in ("es", "en") else current_tts_lang
    voice_model = PIPER_VOICES.get(use_lang) or PIPER_VOICES.get("es") or PIPER_VOICES.get("en")

    if not voice_model or (not _PIPER_VOICE_CACHE.get(voice_model) and not PIPER_BIN):
        PIPER_BIN, PIPER_VOICES = discover_piper_and_voices()
        voice_model = PIPER_VOICES.get(use_lang) or PIPER_VOICES.get("es") or PIPER_VOICES.get("en")
        if not voice_model or (not _HAS_PIPER_PY and not PIPER_BIN):
            log.error("[Altavoz] Piper o la voz '%s' no están configurados.", use_lang)
            return False

    with speaker_lock:
        _tts_gen += 1
        my_gen = _tts_gen
        _active_tts_jobs += 1
        old_piper = active_piper_proc
        old_aplay = active_aplay_proc
        active_piper_proc = None
        active_aplay_proc = None
    _terminate_proc(old_piper)
    _terminate_proc(old_aplay)

    def _worker():
        global _active_tts_jobs, active_piper_proc
        piper_p = None
        try:
            if my_gen != _tts_gen:
                return
            log.info("[Altavoz] Sintetizando (%s): '%s'", use_lang.upper(), text)
            cached_pv = _PIPER_VOICE_CACHE.get(voice_model)
            if cached_pv is not None:
                _stream_piper_py(cached_pv, text, my_gen)
                return

            if not PIPER_BIN:
                pv = _load_piper_voice_sync(voice_model)
                if pv is not None and my_gen == _tts_gen:
                    _stream_piper_py(pv, text, my_gen)
                return

            # Fallback CLI ultra-rápido únicamente durante los primeros segundos del arranque
            piper_p = subprocess.Popen(
                [PIPER_BIN, "--model", voice_model, "--length_scale", "0.92", "--sentence_silence", "0.08", "--output-raw"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=AUDIO_ENV,
            )
            with speaker_lock:
                if my_gen != _tts_gen:
                    _terminate_proc(piper_p)
                    piper_p = None
                    return
                active_piper_proc = piper_p
            raw_pcm, err = piper_p.communicate(input=text.encode("utf-8"), timeout=15)
            if my_gen != _tts_gen:
                return
            if piper_p.returncode != 0:
                if piper_p.returncode not in (-15, -9):
                    log.error("[Altavoz] Error en Piper: %s", err.decode("utf-8", errors="ignore"))
                return
            if raw_pcm:
                play_pcm_to_speaker(raw_pcm, rate=22050)
        except Exception as exc:
            if my_gen == _tts_gen:
                log.error("[Altavoz] Excepción en síntesis: %s", exc)
        finally:
            _terminate_proc(piper_p)
            with speaker_lock:
                if active_piper_proc is piper_p:
                    active_piper_proc = None
                _active_tts_jobs = max(0, _active_tts_jobs - 1)

    threading.Thread(target=_worker, name="PiperTTS", daemon=True).start()
    return True


# ==============================================================================
# MOTOR DE TRANSCRIPCIÓN IA LOCAL (WHISPER.CPP EN ~/robot)
# ==============================================================================
HALLUCINATION_EXACT = {
    "subtitulos por la comunidad de amara org",
    "subtitulos realizados por la comunidad de amara org",
    "gracias por ver el video",
    "gracias por ver",
    "suscribete",
    "thank you for watching",
    "thanks for watching",
    "you",
    "bye",
    "ah",
    "ah ah",
    "ahh",
    "eh",
    "ehh",
    "oh",
    "hm",
    "hmm",
    "mmm",
    "mm",
    "uh",
    "mhm",
}


def pcm16_to_wav_bytes(pcm_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Empaqueta audio PCM S16_LE mono en WAV en memoria (0 escrituras en SD)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def clean_whisper_transcript(raw_text: str) -> str:
    """Limpia etiquetas no verbales y filtra alucinaciones típicas en silencio."""
    text = re.sub(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*", " ", raw_text or "")
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return ""
    norm = re.sub(r"[^\w\sáéíóúüñ]", "", text.lower()).strip()
    if len(norm) < 2 or norm in HALLUCINATION_EXACT:
        return ""
    if "amara.org" in text.lower() or "subtítulo" in text.lower():
        return ""
    return text


class WhisperSTTEngine:
    """
    Motor de reconocimiento de voz local basado en whisper.cpp:
    - Ejecuta whisper-server persistente en localhost (sin cold-start).
    - Soporta cambio en caliente entre modelos 'base' (alta precisión) y 'tiny' (máxima velocidad).
    - Cola acotada asíncrona con sesión HTTP keep-alive.
    """

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.server_bin = os.path.join(cfg.whisper_dir, "build", "bin", "whisper-server")
        self.cli_bin = os.path.join(cfg.whisper_dir, "build", "bin", "whisper-cli")
        self.available_models = self._discover_models()
        self.model_key = self._pick_default_model()
        self.available = bool(
            (os.path.exists(self.server_bin) or os.path.exists(self.cli_bin)) and self.available_models
        )
        self.enabled = self.available
        self.processing = False

        self.proc: Optional[subprocess.Popen] = None
        self.session: Optional[aiohttp.ClientSession] = None
        self.queue: Optional[asyncio.Queue] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._worker_task: Optional[asyncio.Task] = None
        self._server_lock = asyncio.Lock()
        self._on_transcript = None
        self._on_state_change = None

        self.history: collections.deque = collections.deque(maxlen=40)
        self._next_id = 1

    def _discover_models(self) -> Dict[str, str]:
        candidates = {
            "base": os.path.join(self.cfg.models_dir, "ggml-base-q5_1.bin"),
            "tiny": os.path.join(self.cfg.models_dir, "ggml-tiny-q5_1.bin"),
        }
        return {k: v for k, v in candidates.items() if os.path.isfile(v)}

    def _pick_default_model(self) -> str:
        if self.cfg.stt_default_model in self.available_models:
            return self.cfg.stt_default_model
        if "base" in self.available_models:
            return "base"
        if "tiny" in self.available_models:
            return "tiny"
        return next(iter(self.available_models), "")

    def get_state(self) -> dict:
        return {
            "available": self.available,
            "enabled": self.enabled,
            "processing": self.processing,
            "model": self.model_key,
            "models": sorted(self.available_models.keys()),
        }

    async def start(self, loop: asyncio.AbstractEventLoop, on_transcript=None, on_state_change=None) -> None:
        self.loop = loop
        self._on_transcript = on_transcript
        self._on_state_change = on_state_change
        self.queue = asyncio.Queue(maxsize=4)

        if not self.available:
            log.warning("[STT] Whisper no disponible en %s (faltan binarios o modelos).", self.cfg.whisper_dir)
            return

        self.session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(force_close=True),
            timeout=aiohttp.ClientTimeout(total=20),
        )
        await self._start_server()
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self) -> None:
        self.enabled = False
        if self._worker_task:
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
            self._worker_task = None

        async with self._server_lock:
            if self.proc:
                await asyncio.to_thread(_terminate_proc, self.proc)
                self.proc = None

        if self.session:
            await self.session.close()
            self.session = None

    async def _start_server(self) -> None:
        if not os.path.isfile(self.server_bin) or self.model_key not in self.available_models:
            return

        async with self._server_lock:
            if self.proc:
                await asyncio.to_thread(_terminate_proc, self.proc)
                self.proc = None

            model_path = self.available_models[self.model_key]
            env = os.environ.copy()
            bin_dir = os.path.dirname(self.server_bin)
            env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")

            cmd = [
                self.server_bin,
                "-m", model_path,
                "--host", self.cfg.stt_host,
                "--port", str(self.cfg.stt_port),
                "-t", str(self.cfg.stt_threads),
                "-bo", "1",
                "-bs", "1",
                "-ac", str(self.cfg.stt_audio_ctx),
                "-nf",
                "-sns",
                "-nt",
                "-l", current_tts_lang,
            ]
            log.info("[STT] Iniciando whisper-server (%s, %d hilos, ac=%d)...", self.model_key, self.cfg.stt_threads, self.cfg.stt_audio_ctx)
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
            )

            # Esperar a que whisper-server abra el puerto HTTP
            base_url = f"http://{self.cfg.stt_host}:{self.cfg.stt_port}/"
            ready = False
            for _ in range(40):
                if self.proc.poll() is not None:
                    break
                try:
                    if self.session:
                        async with self.session.get(base_url) as resp:
                            if resp.status < 500:
                                ready = True
                                break
                except Exception:
                    pass
                await asyncio.sleep(0.2)

            if ready:
                log.info("[STT] whisper-server listo en %s (modelo=%s)", base_url, self.model_key)
            else:
                log.warning("[STT] whisper-server tardó en responder o falló; se usará fallback CLI si es necesario.")

    async def set_enabled(self, flag: bool) -> bool:
        if not self.available:
            self.enabled = False
            return False
        self.enabled = bool(flag)
        log.info("[STT] Transcripción automática %s.", "ACTIVADA" if self.enabled else "PAUSADA")
        if self._on_state_change:
            await self._on_state_change()
        return self.enabled

    async def set_model(self, model_key: str) -> bool:
        key = str(model_key).lower().strip()
        if key not in self.available_models:
            return False
        if key == self.model_key and self.proc and self.proc.poll() is None:
            return True
        self.model_key = key
        await self._start_server()
        if self._on_state_change:
            await self._on_state_change()
        return True

    def clear_history(self) -> None:
        self.history.clear()

    def enqueue_pcm(self, pcm_bytes: bytes, lang: str) -> None:
        if not (self.available and self.enabled and self.queue and self.loop and not self.loop.is_closed()):
            return
        if self.queue.full():
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except asyncio.QueueEmpty:
                pass
        try:
            self.queue.put_nowait((pcm_bytes, lang))
        except asyncio.QueueFull:
            pass

    async def _transcribe_via_server(self, wav_bytes: bytes, lang: str) -> str:
        if not self.session or not self.proc or self.proc.poll() is not None:
            return ""
        vocab_prompt = (
            "Darwin. Hola Darwin. Oye Darwin. Ven aquí, siéntate, quieto, para, gira, da una vuelta, baila, saluda, acércate, retrocede, modo autónomo, ¿qué ves ahora?"
            if lang == "es"
            else "Darwin. Hey Darwin. Come here, sit, stay, stop, turn around, spin, dance, say hello, step back, autonomous mode, what do you see?"
        )
        form = aiohttp.FormData()
        form.add_field("file", wav_bytes, filename="speech.wav", content_type="audio/wav")
        form.add_field("prompt", vocab_prompt)
        form.add_field("language", lang)
        form.add_field("response_format", "json")
        form.add_field("temperature", "0.0")
        form.add_field("no_timestamps", "true")
        url = f"http://{self.cfg.stt_host}:{self.cfg.stt_port}/inference"
        async with self.session.post(url, data=form, headers={"Connection": "close"}) as resp:
            if resp.status != 200:
                return ""
            data = await resp.json()
            return str(data.get("text", ""))

    def _transcribe_via_cli_sync(self, wav_bytes: bytes, lang: str) -> str:
        if not os.path.isfile(self.cli_bin) or self.model_key not in self.available_models:
            return ""
        tmp_path = "/dev/shm/darwin_stt_tmp.wav" if os.path.isdir("/dev/shm") else "/tmp/darwin_stt_tmp.wav"
        try:
            with open(tmp_path, "wb") as fh:
                fh.write(wav_bytes)
            res = subprocess.run(
                [
                    self.cli_bin,
                    "-m", self.available_models[self.model_key],
                    "-f", tmp_path,
                    "-l", lang,
                    "-t", str(self.cfg.stt_threads),
                    "-bo", "1", "-bs", "1", "-ac", str(self.cfg.stt_audio_ctx), "-nf", "-sns", "-nt", "-np",
                ],
                capture_output=True,
                text=True,
                timeout=15,
            )
            return res.stdout or ""
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    async def _worker_loop(self) -> None:
        while True:
            try:
                pcm_bytes, lang = await self.queue.get()
            except asyncio.CancelledError:
                break

            try:
                if not self.enabled:
                    continue

                self.processing = True
                if self._on_state_change:
                    await self._on_state_change()

                t0 = time.monotonic()
                wav_bytes = pcm16_to_wav_bytes(pcm_bytes, 16000)

                raw_text = ""
                try:
                    raw_text = await self._transcribe_via_server(wav_bytes, lang)
                except Exception as exc:
                    log.warning("[STT] Error en whisper-server, intentando fallback CLI: %s", exc)

                if not raw_text and (not self.proc or self.proc.poll() is not None):
                    raw_text = await asyncio.to_thread(self._transcribe_via_cli_sync, wav_bytes, lang)

                latency_ms = int((time.monotonic() - t0) * 1000)
                text = clean_whisper_transcript(raw_text)
                if text:
                    entry = {
                        "id": self._next_id,
                        "text": text,
                        "lang": lang,
                        "model": self.model_key,
                        "latency_ms": latency_ms,
                        "ts": datetime.datetime.now().strftime("%H:%M:%S"),
                    }
                    self._next_id += 1
                    self.history.append(entry)
                    log.info("[STT %s • %dms] %s", lang.upper(), latency_ms, text)
                    if self._on_transcript:
                        await self._on_transcript(entry)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log.error("[STT] Excepción procesando voz: %s", exc)
            finally:
                self.processing = False
                if self._on_state_change:
                    try:
                        await self._on_state_change()
                    except Exception:
                        pass
                self.queue.task_done()


# ==============================================================================
# GESTOR DE AUDIO (MICRÓFONO USB + WIENER DSP SIN TRIGONOMETRÍA + VAD PARA STT)
# ==============================================================================
class AudioStreamer:
    """
    Pipeline de audio profesional para robótica móvil:
    1. Captura PCM 16kHz 16-bit Mono vía ALSA (arecord) con reconexión automática.
    2. Filtrado pasa-banda (90-140 Hz / 6800-7600 Hz) + Wiener DSP vectorizado.
    3. VAD adaptativo con pre-roll de 384ms y supresión de eco mientras habla el bot.
    4. Transmisión WebSocket (/audio_feed) y envío de segmentos limpios a Whisper STT.
    """

    def __init__(self, sample_rate: int = 16000, stt_engine: Optional[WhisperSTTEngine] = None):
        self.sample_rate = sample_rate
        self.stt = stt_engine
        self.clients: Set[web.WebSocketResponse] = set()
        self.is_running = True
        self.process: Optional[subprocess.Popen] = None
        self.device = "default"
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

        self.win_size = 1024
        self.hop_size = 512
        n = np.arange(self.win_size, dtype=np.float32)
        self.window = np.sin(np.pi * (n + 0.5) / self.win_size).astype(np.float32)

        self.in_buf = np.zeros(self.win_size, dtype=np.float32)
        self.ola_tail = np.zeros(self.hop_size, dtype=np.float32)

        freqs = np.fft.rfftfreq(self.win_size, d=1.0 / self.sample_rate)
        hp_mask = np.ones_like(freqs, dtype=np.float32)
        hp_mask[freqs < 90] = 0.0
        trans_hp = (freqs >= 90) & (freqs < 140)
        hp_mask[trans_hp] = (0.5 * (1.0 - np.cos(np.pi * (freqs[trans_hp] - 90.0) / 50.0))).astype(np.float32)

        lp_mask = np.ones_like(freqs, dtype=np.float32)
        trans_lp = (freqs >= 6800) & (freqs <= 7600)
        lp_mask[trans_lp] = (0.5 * (1.0 + np.cos(np.pi * (freqs[trans_lp] - 6800.0) / 800.0))).astype(np.float32)
        lp_mask[freqs > 7600] = 0.0
        self.band_mask = hp_mask * lp_mask
        self.speech_bins = (freqs >= 250) & (freqs <= 3800)

        self.noise_profile: Optional[np.ndarray] = None
        self.calibration_frames = 0
        self._warmup_hops = 0
        self.smooth_gain = np.ones_like(freqs, dtype=np.float32)
        self.kernel = np.array([0.15, 0.70, 0.15], dtype=np.float32)
        self.curr_agc_gain = 1.0

        # Estado del segmentador VAD para Whisper STT
        self._vad_pre_roll = collections.deque(maxlen=12)  # ~384 ms
        self._vad_speech_buf = bytearray()
        self._vad_in_speech = False
        self._vad_trigger_hops = 0
        self._vad_speech_hops = 0
        self._vad_silence_hops = 0
        self._ambient_rms = 0.003
        self._speaker_cooldown_until = 0.0

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        if self._thread is None or not self._thread.is_alive():
            self.is_running = True
            self._thread = threading.Thread(target=self._capture_thread, name="AudioCapture", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self.is_running = False
        _terminate_proc(self.process)
        self.process = None

    def _reset_vad(self) -> None:
        self._vad_pre_roll.clear()
        self._vad_speech_buf.clear()
        self._vad_in_speech = False
        self._vad_trigger_hops = 0
        self._vad_speech_hops = 0
        self._vad_silence_hops = 0

    def _adjust_alsa_gain(self, card_num: str) -> None:
        env_c = {**os.environ, "LC_ALL": "C", "LANG": "C"}
        for agc_ctrl in ("Auto Gain Control", "AGC", "Mic Boost", "Boost"):
            try:
                subprocess.run(
                    ["amixer", "-c", str(card_num), "sset", agc_ctrl, "off"],
                    env=env_c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
                subprocess.run(
                    ["amixer", "-c", str(card_num), "sset", agc_ctrl, "0%"],
                    env=env_c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
            except Exception:
                pass
        for vol_ctrl in ("Mic", "Capture", "Internal Mic"):
            try:
                subprocess.run(
                    ["amixer", "-c", str(card_num), "sset", vol_ctrl, "65%"],
                    env=env_c, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                )
            except Exception:
                pass

    def _find_usb_mic(self) -> str:
        env_c = {**os.environ, "LC_ALL": "C", "LANG": "C"}
        try:
            res = subprocess.run(["arecord", "-l"], env=env_c, capture_output=True, text=True)
            for line in res.stdout.splitlines():
                low = line.lower()
                if ("card" in low or "tarjeta" in low) and any(
                    k in low for k in ("usb", "camera", "webcam", "conceptronic", "audio", "mic")
                ):
                    m_card = re.search(r"(?:card|tarjeta)\s+(\d+)", low)
                    m_dev = re.search(r"(?:device|dispositivo)\s+(\d+)", low)
                    if m_card:
                        c = m_card.group(1)
                        d = m_dev.group(1) if m_dev else "0"
                        self._adjust_alsa_gain(c)
                        log.info("[Audio] Micrófono USB detectado en plughw:%s,%s", c, d)
                        return f"plughw:{c},{d}"
        except Exception:
            pass
        return "default"

    def _denoise_hop(self, raw_bytes: bytes) -> Tuple[bytes, float, bool]:
        samples = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
        if len(samples) != self.hop_size:
            return raw_bytes, 0.0, False

        raw_rms = float(np.sqrt(np.mean(samples * samples)))
        samples -= np.mean(samples)

        self.in_buf[: self.hop_size] = self.in_buf[self.hop_size :]
        self.in_buf[self.hop_size :] = samples

        # Descartar el transitorio inicial del ADC USB (ceros + pico DC ~0.8s) antes de calibrar ruido
        if self._warmup_hops < 25 or raw_rms < 1e-4:
            self._warmup_hops += 1
            return raw_bytes, 0.0, False

        spec = np.fft.rfft(self.in_buf * self.window)
        p_noisy = spec.real * spec.real + spec.imag * spec.imag
        mag = np.sqrt(p_noisy)

        speaker_busy = is_speaker_busy()
        if self.noise_profile is None:
            self.noise_profile = mag.copy() + 1e-6
            self.calibration_frames = 1
            is_speech_spectral = False
        elif self.calibration_frames < 30:
            if not speaker_busy:
                self.noise_profile = 0.85 * self.noise_profile + 0.15 * mag
                self.calibration_frames += 1
            is_speech_spectral = False
        else:
            speech_energy = float(np.mean(p_noisy[self.speech_bins]))
            noise_speech_energy = float(np.mean(self.noise_profile[self.speech_bins] ** 2))
            is_speech_spectral = speech_energy > (noise_speech_energy * 2.2)
            if not is_speech_spectral and not speaker_busy:
                self.noise_profile = 0.95 * self.noise_profile + 0.05 * mag

        # Wiener espectral multiplicando directamente el espectro complejo (sin angle/exp)
        p_noise = (self.noise_profile * 1.9) ** 2
        snr = np.maximum(p_noisy - p_noise, 0.0) / (p_noisy + 1e-8)
        inst_gain = np.maximum(snr, 0.12)
        inst_gain = np.convolve(inst_gain, self.kernel, mode="same")
        self.smooth_gain = 0.60 * self.smooth_gain + 0.40 * inst_gain

        clean_spec = spec * (self.smooth_gain * self.band_mask)
        reconstructed = np.fft.irfft(clean_spec, n=self.win_size).astype(np.float32) * self.window

        out_hop = self.ola_tail + reconstructed[: self.hop_size]
        self.ola_tail = reconstructed[self.hop_size :].copy()

        pre_agc_rms = float(np.sqrt(np.mean(out_hop * out_hop)) + 1e-7)
        if not speaker_busy:
            target_gain = min(3.5, max(0.6, 0.22 / pre_agc_rms)) if pre_agc_rms > 0.005 else 1.0
            agc_alpha = 0.25 if target_gain < self.curr_agc_gain else 0.04
            self.curr_agc_gain = (1.0 - agc_alpha) * self.curr_agc_gain + agc_alpha * target_gain

        out_hop = np.tanh(out_hop * self.curr_agc_gain * 1.15) * 0.96
        clean_bytes = (out_hop * 32767.0).astype(np.int16).tobytes()
        return clean_bytes, pre_agc_rms, is_speech_spectral

    def _feed_vad(self, clean_bytes: bytes, pre_agc_rms: float, is_speech_spectral: bool) -> None:
        if not self.stt or not self.stt.available or not self.stt.enabled or self.calibration_frames < 30:
            if self._vad_in_speech or self._vad_pre_roll:
                self._reset_vad()
            return

        now = time.monotonic()
        if is_speaker_busy():
            self._speaker_cooldown_until = now + 0.75
            if self._vad_in_speech or self._vad_speech_buf:
                self._reset_vad()
            return
        if now < self._speaker_cooldown_until:
            return

        if not is_speech_spectral:
            self._ambient_rms = 0.96 * self._ambient_rms + 0.04 * pre_agc_rms

        voice_thresh = max(0.012, self._ambient_rms * 2.8)
        is_voice = is_speech_spectral and (pre_agc_rms > voice_thresh)

        if not self._vad_in_speech:
            self._vad_pre_roll.append(clean_bytes)
            if is_voice:
                self._vad_trigger_hops += 1
                if self._vad_trigger_hops >= 3:  # ~96 ms de voz sostenida
                    self._vad_in_speech = True
                    self._vad_speech_buf.extend(b"".join(self._vad_pre_roll))
                    self._vad_speech_hops = self._vad_trigger_hops
                    self._vad_silence_hops = 0
                    self._vad_trigger_hops = 0
            else:
                self._vad_trigger_hops = 0
            return

        self._vad_speech_buf.extend(clean_bytes)
        if is_voice:
            self._vad_speech_hops += 1
            self._vad_silence_hops = 0
        else:
            self._vad_silence_hops += 1

        max_bytes = self.sample_rate * 2 * 5  # 5.0s máximo alineado con whisper -ac 256
        if self._vad_silence_hops >= 10 or len(self._vad_speech_buf) >= max_bytes:
            if self._vad_speech_hops >= 8 and self.loop and not self.loop.is_closed():
                pcm_payload = bytes(self._vad_speech_buf)
                lang = current_tts_lang
                try:
                    self.loop.call_soon_threadsafe(self.stt.enqueue_pcm, pcm_payload, lang)
                except RuntimeError:
                    pass
            self._reset_vad()

    @staticmethod
    def _read_exact(stream, size: int) -> bytes:
        chunks = []
        rem = size
        while rem > 0:
            part = stream.read(rem)
            if not part:
                break
            chunks.append(part)
            rem -= len(part)
        return b"".join(chunks)

    def _capture_thread(self) -> None:
        while self.is_running:
            pref_dev = self._find_usb_mic()
            devs_to_try = [pref_dev] + (["default"] if pref_dev != "default" else [])

            opened = False
            for dev in devs_to_try:
                if not self.is_running:
                    return
                extra_variants = [["-F", "32000", "-B", "128000"], []] if dev.startswith("plughw:") else [[]]
                for extra_flags in extra_variants:
                    cmd = ["arecord", "-D", dev, "-f", "S16_LE", "-r", str(self.sample_rate), "-c", "1", "-t", "raw", "-q"] + extra_flags
                    try:
                        self.noise_profile = None
                        self.calibration_frames = 0
                        self._warmup_hops = 0
                        self._reset_vad()
                        self.process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
                        test = self._read_exact(self.process.stdout, 1024)
                        if len(test) == 1024:
                            self.device = dev
                            opened = True
                            log.info("[Audio] Micrófono activo en %s (Wiener DSP + VAD baja latencia)", dev)
                            self._stream_loop()
                            break
                        _terminate_proc(self.process)
                        self.process = None
                    except Exception:
                        _terminate_proc(self.process)
                        self.process = None
                if opened:
                    break

            if not self.is_running:
                return
            if not opened:
                log.warning("[Audio] No se detectó micrófono USB. Reintentando en 3s...")
            else:
                log.warning("[Audio] Captura interrumpida. Reintentando en 3s...")
            time.sleep(3.0)

    def _stream_loop(self) -> None:
        hop_bytes = self.hop_size * 2
        out_accumulator = bytearray()

        while self.is_running and self.process and self.process.poll() is None:
            try:
                data = self._read_exact(self.process.stdout, hop_bytes)
                if len(data) < hop_bytes:
                    break

                need_audio = bool(self.clients)
                need_stt = bool(self.stt and self.stt.available and self.stt.enabled)
                if not need_audio and not need_stt:
                    out_accumulator.clear()
                    if self._vad_in_speech or self._vad_pre_roll:
                        self._reset_vad()
                    continue

                clean_bytes, pre_agc_rms, is_speech_spectral = self._denoise_hop(data)

                if need_stt:
                    self._feed_vad(clean_bytes, pre_agc_rms, is_speech_spectral)

                if need_audio:
                    out_accumulator.extend(clean_bytes)
                    if len(out_accumulator) >= hop_bytes * 2:
                        self._broadcast(bytes(out_accumulator))
                        out_accumulator.clear()
                else:
                    out_accumulator.clear()
            except Exception:
                break

        _terminate_proc(self.process)
        self.process = None

    def _broadcast(self, data: bytes) -> None:
        if not self.clients or not self.loop or self.loop.is_closed():
            return
        dead: Set[web.WebSocketResponse] = set()
        for ws in list(self.clients):
            try:
                if ws.closed:
                    dead.add(ws)
                    continue
                asyncio.run_coroutine_threadsafe(ws.send_bytes(data), self.loop)
            except Exception:
                dead.add(ws)
        if dead:
            self.clients -= dead


# ==============================================================================
# CEREBRO HÍBRIDO AUTÓNOMO (GEMINI CLOUD + GEMMA 3 LOCAL + VISIÓN/REFLEJOS OPENCV)
# ==============================================================================
VALID_AI_MODES = {"manual", "assistant", "autonomous"}
VALID_AI_ROUTES = {"hybrid", "gemini", "local"}
VALID_AI_PROFILES = {"fast", "smart"}
VALID_LISTEN_POLICIES = {"wakeword", "all", "off"}


def extract_json_dict(raw_text: str) -> Optional[dict]:
    """Extrae de forma tolerante un objeto JSON aunque venga envuelto en Markdown o lista."""
    text = (raw_text or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()

    for cand in (text,):
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                return parsed[0]
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


def analyze_frame_metrics(
    frame_bgr: Optional[np.ndarray],
    prev_gray: Optional[np.ndarray] = None,
) -> Tuple[dict, Optional[np.ndarray]]:
    """Calcula métricas visuales locales (<2ms) sin gastar cuota en la nube."""
    if frame_bgr is None or frame_bgr.size == 0:
        return {"has_frame": False, "luma": 0.0, "dark": True, "edge_center": 0.0, "motion": 0.0}, prev_gray

    small = cv2.resize(frame_bgr, (160, 120), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    luma = float(np.mean(gray))
    roi = gray[25:95, 35:125]
    lap = cv2.Laplacian(roi, cv2.CV_32F)
    edge_center = float(np.mean(np.abs(lap)))
    motion = float(np.mean(cv2.absdiff(gray, prev_gray))) if (prev_gray is not None and prev_gray.shape == gray.shape) else 9.0
    return {
        "has_frame": True,
        "luma": round(luma, 1),
        "dark": luma < 18.0,
        "edge_center": round(edge_center, 1),
        "motion": round(motion, 1),
    }, gray


class GeminiCloudClient:
    """Cliente REST directo asíncrono para Gemini Free Tier con cascada de modelos y anti-429."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.session: Optional[aiohttp.ClientSession] = None
        self.rpm_timestamps: collections.deque = collections.deque()
        self.rpd_count = 0
        self.rpd_day = datetime.date.today()
        self.cooldowns: Dict[str, float] = {}
        self.last_error = ""
        self.last_model_used = cfg.gemini_fast_model

    @property
    def configured(self) -> bool:
        return bool(self.cfg.gemini_api_key)

    async def start(self) -> None:
        if not self.session:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(connect=3.0, total=self.cfg.gemini_timeout_s)
            )
            if self.configured:
                asyncio.create_task(self._prewarm_connection())

    async def _prewarm_connection(self) -> None:
        """Pre-calienta DNS + TLS keep-alive contra Google API sin consumir cuota."""
        try:
            if self.session:
                async with self.session.head(
                    "https://generativelanguage.googleapis.com/",
                    timeout=aiohttp.ClientTimeout(total=2.5),
                ):
                    pass
        except Exception:
            pass

    async def stop(self) -> None:
        if self.session:
            await self.session.close()
            self.session = None

    def _prune_counters(self) -> None:
        today = datetime.date.today()
        if today != self.rpd_day:
            self.rpd_day = today
            self.rpd_count = 0
        cutoff = time.monotonic() - 60.0
        while self.rpm_timestamps and self.rpm_timestamps[0] < cutoff:
            self.rpm_timestamps.popleft()

    def get_stats(self) -> dict:
        self._prune_counters()
        now = time.monotonic()
        active_cd = {k: int(v - now) for k, v in self.cooldowns.items() if v > now}
        return {
            "configured": self.configured,
            "rpm": len(self.rpm_timestamps),
            "max_rpm": self.cfg.gemini_max_rpm,
            "rpd": self.rpd_count,
            "last_model": self.last_model_used,
            "cooldowns": active_cd,
            "last_error": self.last_error,
        }

    def can_call(self, is_autonomous_tick: bool = False) -> bool:
        if not self.configured:
            return False
        self._prune_counters()
        cap = max(2, self.cfg.gemini_max_rpm - 2) if is_autonomous_tick else self.cfg.gemini_max_rpm
        return len(self.rpm_timestamps) < cap

    def _model_cascade(self, profile: str) -> List[str]:
        if profile == "smart":
            ordered = [self.cfg.gemini_smart_model, self.cfg.gemini_fast_model, "gemini-3.1-flash-lite"]
        else:
            ordered = [self.cfg.gemini_fast_model, "gemini-3.1-flash-lite", self.cfg.gemini_smart_model]
        now = time.monotonic()
        available = [m for m in dict.fromkeys(ordered) if self.cooldowns.get(m, 0.0) <= now]
        return available

    async def infer(
        self,
        system_prompt: str,
        user_prompt: str,
        jpeg_bytes: Optional[bytes],
        profile: str = "fast",
        timeout_s: Optional[float] = None,
    ) -> Tuple[Optional[dict], str, int, Optional[str]]:
        if not self.configured:
            return None, "gemini", 0, "Falta GEMINI_API_KEY"
        await self.start()

        models = self._model_cascade(profile)
        if not models:
            return None, "gemini", 0, "Cuota/cooldown temporal en Gemini"

        parts: List[dict] = []
        if jpeg_bytes:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": base64.b64encode(jpeg_bytes).decode("ascii"),
                    }
                }
            )
        parts.append({"text": user_prompt})

        last_err = "Error desconocido"
        for model in models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={self.cfg.gemini_api_key}"
            gen_cfg: Dict[str, Any] = {
                "temperature": 0.25,
                "maxOutputTokens": 280,
                "responseMimeType": "application/json",
            }
            if "lite" not in model.lower():
                gen_cfg["thinkingConfig"] = {"thinkingBudget": 0}

            payload = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": gen_cfg,
            }

            self._prune_counters()
            self.rpm_timestamps.append(time.monotonic())
            self.rpd_count += 1
            t0 = time.monotonic()

            req_timeout = aiohttp.ClientTimeout(connect=2.5, total=timeout_s or self.cfg.gemini_timeout_s)
            try:
                async with self.session.post(url, json=payload, timeout=req_timeout) as resp:
                    raw = await resp.text()
                    ms = int((time.monotonic() - t0) * 1000)

                    if resp.status == 200:
                        data = json.loads(raw)
                        cands = data.get("candidates") or []
                        txt_chunks = []
                        if cands:
                            for p in (cands[0].get("content", {}).get("parts") or []):
                                if "text" in p:
                                    txt_chunks.append(p["text"])
                        parsed = extract_json_dict("".join(txt_chunks))
                        if parsed is not None:
                            self.last_model_used = model
                            self.last_error = ""
                            return parsed, model, ms, None
                        last_err = f"{model} devolvió JSON vacío"
                        continue

                    if resp.status in (429, 503):
                        self.cooldowns[model] = time.monotonic() + 35.0
                        last_err = f"{model} HTTP {resp.status} (enfriamiento 35s)"
                        log.warning("[Gemini] %s", last_err)
                        continue

                    last_err = f"{model} HTTP {resp.status}: {raw[:120]}"
                    log.warning("[Gemini] %s", last_err)
            except Exception as exc:
                ms = int((time.monotonic() - t0) * 1000)
                last_err = f"{model} {type(exc).__name__}"
                log.warning("[Gemini] Fallo tras %dms: %s", ms, last_err)
                self.cooldowns[model] = time.monotonic() + 12.0

        self.last_error = last_err
        return None, models[0], 0, last_err


class LlamaLocalClient:
    """Motor LLM local persistente (llama-server + Gemma 3 1B Q4_K_M) para modo offline o respaldo."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        self.server_bin = os.path.join(cfg.llama_dir, "llama.cpp", "build", "bin", "llama-server")
        self.model_path = self._find_model()
        self.available = bool(cfg.llama_enabled and os.path.isfile(self.server_bin) and self.model_path)
        self.ready = False
        self.proc: Optional[subprocess.Popen] = None
        self.session: Optional[aiohttp.ClientSession] = None
        self._boot_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    def _find_model(self) -> str:
        preferred = os.path.join(self.cfg.llama_dir, "models", "gemma-3-1b-it-Q4_K_M.gguf")
        if os.path.isfile(preferred):
            return preferred
        cands = sorted(glob.glob(os.path.join(self.cfg.llama_dir, "models", "*.gguf")))
        return cands[0] if cands else ""

    async def start(self) -> None:
        if not self.available:
            log.info("[Local LLM] No configurado o desactivado (%s).", self.cfg.llama_dir)
            return
        if not self.session:
            self.session = aiohttp.ClientSession(
                connector=aiohttp.TCPConnector(force_close=True),
                timeout=aiohttp.ClientTimeout(connect=2.0, total=26.0),
            )
        if not self._boot_task:
            self._boot_task = asyncio.create_task(self._boot_server())

    async def _boot_server(self) -> None:
        env = os.environ.copy()
        bin_dir = os.path.dirname(self.server_bin)
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        cmd = [
            self.server_bin,
            "-m", self.model_path,
            "--host", self.cfg.llama_host,
            "--port", str(self.cfg.llama_port),
            "-t", str(self.cfg.llama_threads),
            "-c", "512",
            "-np", "1",
            "--swa-full",
            "--no-webui",
        ]
        log.info("[Local LLM] Cargando Gemma 3 local en segundo plano (%d hilos)...", self.cfg.llama_threads)
        try:
            self.proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            log.warning("[Local LLM] Error lanzando llama-server: %s", exc)
            self.available = False
            return

        health_url = f"http://{self.cfg.llama_host}:{self.cfg.llama_port}/health"
        for _ in range(80):
            if self.proc.poll() is not None:
                break
            try:
                async with self.session.get(health_url, timeout=aiohttp.ClientTimeout(total=0.8)) as r:
                    if r.status == 200:
                        self.ready = True
                        log.info("[Local LLM] llama-server listo en http://%s:%d/ (%s)", self.cfg.llama_host, self.cfg.llama_port, os.path.basename(self.model_path))
                        return
            except Exception:
                pass
            await asyncio.sleep(0.25)
        log.warning("[Local LLM] llama-server no respondió a /health.")

    async def stop(self) -> None:
        self.ready = False
        if self._boot_task:
            self._boot_task.cancel()
            try:
                await self._boot_task
            except asyncio.CancelledError:
                pass
            self._boot_task = None
        if self.proc:
            await asyncio.to_thread(_terminate_proc, self.proc)
            self.proc = None
        if self.session:
            await self.session.close()
            self.session = None

    async def infer(self, system_prompt: str, user_prompt: str) -> Tuple[Optional[dict], str, int, Optional[str]]:
        if not self.available or not self.ready or not self.session or not self.proc or self.proc.poll() is not None:
            return None, "gemma-3-1b", 0, "Gemma 3 local no está listo aún"

        url = f"http://{self.cfg.llama_host}:{self.cfg.llama_port}/v1/chat/completions"
        payload = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 38,
            "cache_prompt": True,
        }
        t0 = time.monotonic()
        try:
            async with self._lock:
                async with self.session.post(url, json=payload, headers={"Connection": "close"}) as resp:
                    if resp.status != 200:
                        return None, "gemma-3-1b", 0, f"llama-server HTTP {resp.status}"
                    data = await resp.json()
            ms = int((time.monotonic() - t0) * 1000)
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "").strip()
            parsed = extract_json_dict(content)
            if parsed is not None:
                return parsed, "gemma-3-1b-local", ms, None
            clean_say = re.sub(r"[*_`#]", "", content).strip()
            return {"say": clean_say[:240], "actions": [], "thought": "Respuesta directa local", "mood": "neutral"}, "gemma-3-1b-local", ms, None
        except Exception as exc:
            return None, "gemma-3-1b-local", int((time.monotonic() - t0) * 1000), str(exc)


class DarwinBrain:
    """
    Orquestador híbrido autónomo de Darwin-Robot:
    - Modos: manual (prioridad humana), assistant (voz/chat con visión) y autonomous (exploración).
    - Ruteo inteligente: reflejos locales (<1ms) + Gemini Vision (nube) + Gemma 3 (offline).
    - Ejecutor de maniobras interrumpible con escudo ultrasónico y prioridad manual inmediata.
    """

    def __init__(self, cfg: RobotConfig, driver: MbotDriver, cam: CameraStream):
        self.cfg = cfg
        self.bot = driver
        self.camera = cam
        self.gemini = GeminiCloudClient(cfg)
        self.llama = LlamaLocalClient(cfg)

        self.mode = "manual"
        self.ai_route = cfg.ai_default_route if cfg.ai_default_route in VALID_AI_ROUTES else "hybrid"
        self.profile = "fast"
        self.listen_policy = "wakeword"
        self.goal = "Explora con cuidado, esquiva obstáculos y comenta solo lo interesante."
        self.mood = "neutral"
        self.thinking = False
        self.last_engine = "ready"

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._stopping = False
        self._think_lock = asyncio.Lock()
        self._auto_task: Optional[asyncio.Task] = None
        self._action_task: Optional[asyncio.Task] = None
        self._action_gen = 0
        self._prev_gray: Optional[np.ndarray] = None
        self._stall_counter = 0
        self._last_action_had_forward = False
        self._turn_dir = "right"
        self._last_auto_say = ""
        self._last_auto_say_ts = 0.0
        self._last_auto_plan_ts = 0.0
        self._last_manual_ts = 0.0
        self._attention_until = 0.0
        self._attention_window_s = 18.0

        self.history: collections.deque = collections.deque(maxlen=40)
        self.dialogue_mem: collections.deque = collections.deque(maxlen=8)
        self._next_id = 1
        self._on_event: Optional[Callable[[dict], Coroutine[Any, Any, None]]] = None
        self._on_state: Optional[Callable[[], Coroutine[Any, Any, None]]] = None

    def get_state(self) -> dict:
        return {
            "mode": self.mode,
            "route": self.ai_route,
            "profile": self.profile,
            "listen_policy": self.listen_policy,
            "goal": self.goal,
            "mood": self.mood,
            "thinking": self.thinking,
            "last_engine": self.last_engine,
            "safety_cm": self.cfg.auto_safety_cm,
            "auto_interval": self.cfg.auto_tick_seconds,
            "attention_active": time.monotonic() < self._attention_until,
            "gemini": self.gemini.get_stats(),
            "local_llm": {"available": self.llama.available, "ready": self.llama.ready},
        }

    async def start(self, loop: asyncio.AbstractEventLoop, on_event=None, on_state=None) -> None:
        self.loop = loop
        self._stopping = False
        self._on_event = on_event
        self._on_state = on_state
        await self.gemini.start()
        await self.llama.start()
        log.info(
            "[Darwin IA] Motor híbrido activo (Gemini=%s, Gemma3=%s, Ruta=%s)",
            "OK" if self.gemini.configured else "SIN_KEY",
            "CARGANDO" if self.llama.available else "OFF",
            self.ai_route.upper(),
        )

    async def stop(self) -> None:
        self._stopping = True
        silence_speaker()
        await self.cancel_actions(stop_motors=True)
        await self._stop_autonomous_loop()
        await self.gemini.stop()
        await self.llama.stop()

    async def _emit_state(self) -> None:
        if self._on_state:
            try:
                await self._on_state()
            except Exception:
                pass

    async def _record_event(
        self,
        role: str,
        text: str,
        engine: str = "system",
        latency_ms: int = 0,
        thought: str = "",
        actions_desc: str = "",
    ) -> dict:
        entry = {
            "id": self._next_id,
            "role": role,
            "text": text,
            "engine": engine,
            "latency_ms": latency_ms,
            "thought": thought,
            "actions": actions_desc,
            "ts": datetime.datetime.now().strftime("%H:%M:%S"),
        }
        self._next_id += 1
        self.history.append(entry)
        if self._on_event:
            try:
                await self._on_event(entry)
            except Exception:
                pass
        return entry

    def clear_history(self) -> None:
        self.history.clear()
        self.dialogue_mem.clear()

    async def set_mode(self, mode: str, announce: bool = False) -> bool:
        m = str(mode).lower().strip()
        if m not in VALID_AI_MODES:
            return False
        if m == self.mode:
            return True

        await self.cancel_actions(stop_motors=(m == "manual"))
        self.mode = m
        self._stall_counter = 0
        self._last_action_had_forward = False

        if m == "autonomous":
            self.bot.proximity_alert_enabled = True
            self.bot.proximity_alert = bool(self.bot.distance <= self.bot.proximity_threshold)
            self._last_auto_plan_ts = 0.0
            if not self._auto_task or self._auto_task.done():
                self._auto_task = asyncio.create_task(self._autonomous_loop())
            log.info("[Darwin IA] MODO AUTÓNOMO ACTIVADO (Escudo %.1f cm)", self.cfg.auto_safety_cm)
            if announce:
                speak_text("Modo autónomo activado." if current_tts_lang == "es" else "Autonomous mode activated.")
        else:
            await self._stop_autonomous_loop()
            log.info("[Darwin IA] Modo cambiado a %s", m.upper())
            if announce and m == "manual":
                speak_text("Control manual." if current_tts_lang == "es" else "Manual control.")
            elif announce and m == "assistant":
                speak_text("Modo asistente activo." if current_tts_lang == "es" else "Assistant mode active.")

        await self._emit_state()
        return True

    async def update_config(
        self,
        route: Optional[str] = None,
        profile: Optional[str] = None,
        listen_policy: Optional[str] = None,
        goal: Optional[str] = None,
    ) -> dict:
        if route and str(route).lower() in VALID_AI_ROUTES:
            self.ai_route = str(route).lower()
        if profile and str(profile).lower() in VALID_AI_PROFILES:
            self.profile = str(profile).lower()
        if listen_policy and str(listen_policy).lower() in VALID_LISTEN_POLICIES:
            self.listen_policy = str(listen_policy).lower()
        if goal is not None:
            clean_goal = str(goal).strip()[:240]
            if clean_goal:
                self.goal = clean_goal
        await self._emit_state()
        return self.get_state()

    async def notify_manual_input(self, cmd: str) -> None:
        """Prioridad humana absoluta: detiene maniobras de IA si el operador toma el volante."""
        self._last_manual_ts = time.monotonic()
        if self._action_task and not self._action_task.done():
            await self.cancel_actions(stop_motors=False)
        if self.mode == "autonomous" and cmd in VALID_COMMANDS and cmd != "stop":
            await self.set_mode("manual", announce=False)
            await self._record_event("thought", "Control manual detectado: IA cedida al operador.", engine="safety")

    async def _stop_autonomous_loop(self) -> None:
        curr = asyncio.current_task()
        if self._auto_task and self._auto_task is not curr:
            self._auto_task.cancel()
            try:
                await self._auto_task
            except asyncio.CancelledError:
                pass
        self._auto_task = None

    async def cancel_actions(self, stop_motors: bool = True) -> None:
        self._action_gen += 1
        curr = asyncio.current_task()
        if self._action_task and not self._action_task.done() and self._action_task is not curr:
            self._action_task.cancel()
            try:
                await self._action_task
            except asyncio.CancelledError:
                pass
            self._action_task = None
        if stop_motors:
            await self.bot.send("stop")

    async def handle_voice_transcript(self, entry: dict) -> None:
        """Procesa voz transcrita por Whisper con escucha activa tipo mascota/Alexa y reflejo de frenado."""
        text = str(entry.get("text", "")).strip()
        if not text:
            return
        lang = str(entry.get("lang", current_tts_lang))
        low = text.lower().strip()
        words = low.split()

        # Freno o silencio de emergencia siempre activos sin wakeword (evitando preposición "para mí / para qué")
        stop_words = bool(re.search(r"\b(para|frena|alto|stop|quieto|quietos|tieto|emergencia|detente|c[aá]llate|silencio)\b", low))
        is_prep_para = bool(re.search(r"\bpara\s+(?:qu[eé]|m[ií]|ti|hacer|ver|ir|comer|dormir|jugar)\b", low))
        if stop_words and len(words) <= 4 and "?" not in low and not is_prep_para:
            silence_cmd = bool(re.search(r"\b(c[aá]llate|silencio)\b", low))
            await self._handle_reflex_stop(text, lang, silence_audio=silence_cmd)
            return

        if self.listen_policy == "off":
            return

        now = time.monotonic()
        in_attention = now < self._attention_until
        wake_pattern = r"(?:poladarr?in|darwin|darvin|darwing|darrin|dar[íi]n|daruin|da[\s-]*rr?[uw]in|dar[\s-]+(?:ring|g[üu]in)|tarwin|tarvin|tarrin|arwin)"
        has_wakeword = bool(re.search(rf"(?:^|[\s,.;:!?¡¿\"'])(?:hola\s+|oye\s+|hey\s+|ven\s+)?{wake_pattern}\b", low))

        if self.listen_policy == "wakeword" and not has_wakeword and not in_attention:
            return

        self._attention_until = now + self._attention_window_s
        cleaned = re.sub(rf"(?:hola\s+|oye\s+|hey\s+)?{wake_pattern}[,.:;!\s]*", " ", text, flags=re.IGNORECASE).strip(" ,.:;¡¿?!")
        if has_wakeword and not cleaned:
            await self._handle_wakeword_ack(text, lang)
            return
        if not cleaned:
            return

        await self.ask(cleaned, source="voice", lang=lang, include_vision=True)

    @staticmethod
    def _needs_vision_for_prompt(text: str) -> bool:
        """Omite subir JPEG en preguntas Alexa puramente factuales/chistes para responder en ~600ms."""
        low = text.lower()
        if re.search(
            r"\b(ves|ver|mira|mirar|c[aá]mara|delante|frente|detr[aá]s|color|luz|oscuro|objeto|mano|cara|esto|eso|aqu[ií]|ah[ií]|foto|imagen|mu[eé]vete|gira|camina|busca|encuentra|obst[aá]culo|qu[eé]\s+hay|see|look|camera|front)\b",
            low,
        ):
            return True
        if re.search(
            r"\b(qu[eé]\s+(?:hora|horas|d[ií]a|fecha|es\s+la)|cu[aá]l\s+es\s+la\s+capital|qui[eé]n\s+(?:invent[oó]|descubri[oó]|escribi[oó]|pint[oó])|cu[aá]ntos\s+planetas|cu[eé]ntame\s+un|dime\s+un\s+chiste|dato\s+curioso|adivinanza|calcula|cu[aá]nto\s+es\s+\d|traduce|explica|h[aá]blame\s+de|tell me a joke|what is \d)\b",
            low,
        ):
            return False
        return True

    async def _handle_wakeword_ack(self, raw_text: str, lang: str) -> None:
        self._attention_until = time.monotonic() + self._attention_window_s
        if self.mode != "autonomous" and self.bot.current_cmd == "stop" and not (self._action_task and not self._action_task.done()):
            await self.schedule_actions([
                {"type": "move", "cmd": "left", "speed": 215, "duration_ms": 150},
                {"type": "move", "cmd": "right", "speed": 215, "duration_ms": 150},
            ])
        msg = "¿Sí? Te escucho." if lang == "es" else "Yes? Listening."
        speak_text(msg, lang=lang)
        self.mood = "curious"
        self.last_engine = "reflex"
        await self._record_event("user", f"🎙️ {raw_text}", engine="whisper")
        await self._record_event("darwin", msg, engine="reflex", latency_ms=1, actions_desc="atento")

    async def _handle_reflex_stop(self, raw_text: str, lang: str, silence_audio: bool = False) -> None:
        if silence_audio:
            silence_speaker()
        await self.cancel_actions(stop_motors=True)
        if self.mode == "autonomous":
            await self.set_mode("manual", announce=False)
        self._attention_until = time.monotonic() + self._attention_window_s
        if silence_audio:
            msg = "Silencio." if lang == "es" else "Quiet."
        elif "quiet" in raw_text.lower() or "tieto" in raw_text.lower():
            msg = "Aquí me quedo quieto." if lang == "es" else "Staying still."
        else:
            msg = "Frenado." if lang == "es" else "Stopped."
        if not silence_audio:
            speak_text(msg, lang=lang)
        self.mood = "alert"
        self.last_engine = "reflex"
        await self._record_event("user", f"🎙️ {raw_text}", engine="whisper")
        await self._record_event("darwin", msg, engine="reflex", latency_ms=1, actions_desc="stop")

    async def _try_fast_reflex(self, text: str, lang: str) -> Optional[dict]:
        """Reflejos instantáneos (<1ms) de mascota obediente + consultas Alexa de reloj/fecha/identidad."""
        low = text.lower().strip()
        norm = re.sub(r"[¡!¿?.,;:\"'()]", " ", low)
        norm = re.sub(r"\s+", " ", norm).strip()
        words = norm.split()

        # 0. Reflejos instantáneos Alexa de reloj / fecha / identidad (<1ms sin red)
        if len(words) <= 7:
            if re.search(r"\b(qu[eé]\s+horas?(?:\s+es|\s+son)?|dime\s+la\s+hora|what\s+time\s+is\s+it)\b", norm):
                now_dt = datetime.datetime.now()
                say = f"Son las {now_dt.strftime('%H:%M')}." if lang == "es" else f"It's {now_dt.strftime('%H:%M')}."
                return {"say": say, "actions": [], "thought": "Reloj local (<1ms)", "mood": "happy"}
            if re.search(r"\b(qu[eé]\s+d[ií]a\s+es(?:\s+hoy)?|qu[eé]\s+fecha\s+es|en\s+qu[eé]\s+d[ií]a\s+estamos|what\s+day\s+is\s+it)\b", norm):
                now_dt = datetime.datetime.now()
                days_es = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
                months_es = ["", "enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
                say = (
                    f"Hoy es {days_es[now_dt.weekday()]} {now_dt.day} de {months_es[now_dt.month]}."
                    if lang == "es"
                    else f"Today is {now_dt.strftime('%A, %B %d')}."
                )
                return {"say": say, "actions": [], "thought": "Fecha local (<1ms)", "mood": "happy"}
            if re.search(r"\b(c[oó]mo\s+te\s+llamas|qui[eé]n\s+eres|what\s+is\s+your\s+name|who\s+are\s+you)\b", norm):
                say = "Soy Darwin, tu compañero y asistente robótico." if lang == "es" else "I'm Darwin, your robotic companion and assistant."
                return {"say": say, "actions": [], "thought": "Identidad local (<1ms)", "mood": "happy"}

        if "?" in text or "¿" in text or len(words) > 6:
            return None
        if re.search(r"\b(qu[eé]\s+(?:ves|hay|es|tal)|por\s+qu[eé]|c[oó]mo|cu[aá]l|cu[aá]nto|qui[eé]n|explica|cu[eé]ntame|calcula|mira|si\s+ves)\b", norm):
            return None

        # 1. Descanso / despedida (cierra ventana de atención)
        if re.search(r"\b(descansa|duerme|du[eé]rmete|a dormir|hasta luego|buenas noches|gracias darwin)\b", norm):
            self._attention_until = 0.0
            await self.set_mode("manual", announce=False)
            return {
                "say": "Descansando. Llámame cuando me necesites." if lang == "es" else "Resting. Call me when you need me.",
                "actions": [{"type": "move", "cmd": "stop"}],
                "thought": "Descanso obediente",
                "mood": "neutral",
            }

        # 2. Sentarse / quieto / frenar
        if re.search(r"\b(si[eé]ntate|sienta|[eé]chate|abajo|esp[eé]rate|espera|quieto|quietos|tieto|para|frena|alto|stop|detente)\b", norm):
            if not re.search(r"\bpara\s+(?:m[ií]|ti|qu[eé])\b", norm):
                await self.set_mode("manual", announce=False)
                is_sit = bool(re.search(r"\b(si[eé]ntate|sienta|[eé]chate|abajo|esp[eé]rate|espera|quieto|quietos|tieto)\b", norm))
                say = ("Sentado y atento." if is_sit else "Motores detenidos.") if lang == "es" else ("Sitting and staying still." if is_sit else "Motors stopped.")
                return {"say": say, "actions": [{"type": "move", "cmd": "stop"}], "thought": "Obediencia: quieto", "mood": "alert"}

        # 3. Venir / acercarse / avanzar (protegido con escudo ultrasónico previo)
        if re.search(r"\b(ven|ven aqu[ií]|ac[eé]rcate|ven conmigo|avanza|camina|adelante|palante|come here|forward)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            if self.bot.distance <= self.cfg.auto_safety_cm:
                return {
                    "say": (f"Ya estoy muy cerca, a {self.bot.distance:.0f} centímetros, mejor no avanzo más." if lang == "es" else "I'm already close to an obstacle, staying put."),
                    "actions": [{"type": "move", "cmd": "stop"}],
                    "thought": "Escudo de obediencia segura",
                    "mood": "alert",
                }
            dur = 600 if ("poco" in norm or "poquito" in norm) else 950
            return {
                "say": "¡Aquí voy!" if lang == "es" else "Coming!",
                "actions": [{"type": "move", "cmd": "forward", "speed": 220, "duration_ms": dur}],
                "thought": "Obediencia: acudir a la llamada",
                "mood": "happy",
            }

        # 4. Retroceder / atrás
        if re.search(r"\b(atr[aá]s|retrocede|para atr[aá]s|ap[aá]rtate|step back|back up)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "Retrocedo." if lang == "es" else "Stepping back.",
                "actions": [{"type": "move", "cmd": "back", "speed": 215, "duration_ms": 700}],
                "thought": "Obediencia: retroceso",
                "mood": "neutral",
            }

        # 5. Truco: vuelta 360 / media vuelta
        if re.search(r"\b(da una vuelta|date la vuelta|vuelta completa|haz un truco|un truco|spin|do a trick|360)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "¡Mira qué vuelta!" if lang == "es" else "Watch me spin!",
                "actions": [{"type": "move", "cmd": "right", "speed": 235, "duration_ms": 1200}],
                "thought": "Truco: giro completo",
                "mood": "happy",
            }

        if re.search(r"\b(media vuelta|turn around)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "Media vuelta." if lang == "es" else "Turning around.",
                "actions": [{"type": "move", "cmd": "right", "speed": 225, "duration_ms": 580}],
                "thought": "Obediencia: media vuelta",
                "mood": "neutral",
            }

        # 6. Giros izquierda / derecha
        if re.search(r"\b(a la derecha|gira derecha|gira a la derecha|derecha|turn right)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "A la derecha." if lang == "es" else "Turning right.",
                "actions": [{"type": "move", "cmd": "right", "speed": 220, "duration_ms": 560}],
                "thought": "Obediencia: giro derecha",
                "mood": "neutral",
            }

        if re.search(r"\b(a la izquierda|gira izquierda|gira a la izquierda|izquierda|turn left)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "A la izquierda." if lang == "es" else "Turning left.",
                "actions": [{"type": "move", "cmd": "left", "speed": 220, "duration_ms": 560}],
                "thought": "Obediencia: giro izquierda",
                "mood": "neutral",
            }

        # 7. Baila / contento / saluda / patita / cariño
        if re.search(r"\b(baila|haz un baile|al[eé]grate|ponte contento|festeja|dance)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "¡A bailar! Qué contento estoy." if lang == "es" else "Let's dance!",
                "actions": [
                    {"type": "move", "cmd": "left", "speed": 225, "duration_ms": 210},
                    {"type": "move", "cmd": "right", "speed": 225, "duration_ms": 210},
                    {"type": "move", "cmd": "left", "speed": 225, "duration_ms": 210},
                    {"type": "move", "cmd": "right", "speed": 225, "duration_ms": 210},
                ],
                "thought": "Truco: baile alegre",
                "mood": "happy",
            }

        if re.search(r"\b(saluda|di hola|da la pata|dame la patita|say hello|shake paw)\b", norm):
            if self.mode == "autonomous":
                await self.set_mode("manual", announce=False)
            return {
                "say": "¡Hola a todos! Soy Darwin, listo para ayudar y obedecer." if lang == "es" else "Hello everyone! I'm Darwin, ready to help.",
                "actions": [
                    {"type": "move", "cmd": "left", "speed": 215, "duration_ms": 200},
                    {"type": "move", "cmd": "right", "speed": 215, "duration_ms": 380},
                    {"type": "move", "cmd": "left", "speed": 215, "duration_ms": 180},
                ],
                "thought": "Truco: saludo amistoso",
                "mood": "happy",
            }

        if re.search(r"\b(buen chico|muy bien|eres muy listo|eres listo|te quiero|bravo|eres genial|good boy)\b", norm):
            actions_hap = [] if self.mode == "autonomous" else [
                {"type": "move", "cmd": "left", "speed": 215, "duration_ms": 170},
                {"type": "move", "cmd": "right", "speed": 215, "duration_ms": 170},
                {"type": "move", "cmd": "left", "speed": 215, "duration_ms": 170},
                {"type": "move", "cmd": "right", "speed": 215, "duration_ms": 170},
            ]
            return {
                "say": "¡Guau! Muchas gracias, qué feliz me haces." if lang == "es" else "Woof! Thank you so much!",
                "actions": actions_hap,
                "thought": "Reacción cariñosa",
                "mood": "happy",
            }

        # 8. Modo autónomo / exploración / patrulla
        if re.search(r"\b(modo aut[oó]nomo|explora|pasea|patrulla|investiga|mu[eé]vete solo|autonomous mode)\b", norm):
            await self.set_mode("autonomous", announce=False)
            return {
                "say": "¡Vamos a explorar! Esquivaré los obstáculos." if lang == "es" else "Starting autonomous exploration.",
                "actions": [],
                "thought": "Cambio rápido a exploración",
                "mood": "curious",
            }

        if re.search(r"\b(modo manual|control manual|manual mode)\b", norm):
            await self.set_mode("manual", announce=False)
            return {"say": "Modo manual listo." if lang == "es" else "Manual mode ready.", "actions": [{"type": "move", "cmd": "stop"}], "thought": "Cambio rápido de modo", "mood": "neutral"}

        if re.search(r"\b(empieza a grabar|graba v[ií]deo|start recording)\b", norm):
            return {"say": "Grabando vídeo." if lang == "es" else "Recording video.", "actions": [{"type": "record", "rec_action": "start"}], "thought": "Reflejo de grabación", "mood": "happy"}

        if re.search(r"\b(para de grabar|det[eé]n grabaci[oó]n|stop recording)\b", norm):
            return {"say": "Grabación guardada." if lang == "es" else "Recording saved.", "actions": [{"type": "record", "rec_action": "stop"}], "thought": "Reflejo de grabación", "mood": "happy"}

        return None

    def _build_prompts(self, prompt_text: str, lang: str, vis_metrics: dict, is_autonomous_tick: bool) -> Tuple[str, str]:
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        dist_txt = f"{self.bot.distance:.1f} cm" if self.bot.distance < 400.0 else "libre (>400 cm)"
        lang_rule = "Responde en español natural y conciso (máx 2 frases)." if lang == "es" else "Reply in concise natural English (max 2 sentences)."

        sys_prompt = (
            "Eres Darwin, robot asistente sobre ruedas con cámara, ultrasonidos y altavoz. Personalidad: mascota fiel y obediente + Alexa concisa.\n"
            f"Reglas:\n- {lang_rule}\n"
            "- Sin Markdown ni emojis en 'say'.\n"
            "- Si piden moverse/mirar/buscar añade pasos en 'actions'; si es pregunta general déjalo [].\n"
            f"- Seguridad: si distancia <= {self.cfg.auto_safety_cm:.0f} cm, prohibido forward*; usa back/left/right.\n"
            "- 'move': forward, back, left, right, forward_left, forward_right, back_left, back_right, stop (speed 200-255, duration_ms 150-2200).\n"
            + ("- Tick autónomo: micro-maniobra segura; deja 'say' \"\" salvo novedad.\n" if is_autonomous_tick else "")
        )

        hist_lines = [f"{r}: {t}" for r, t in list(self.dialogue_mem)[-4:]]
        hist_block = ("\nHistorial reciente:\n" + "\n".join(hist_lines)) if hist_lines else ""

        user_prompt = (
            f"Fecha/hora: {now_str}\n"
            f"Modo: {self.mode} | Objetivo: {self.goal}\n"
            f"Sensores: ultrasonidos={dist_txt}, comando_actual={self.bot.current_cmd}, velocidad={self.bot.current_speed}, "
            f"luz_cam={vis_metrics['luma']}/255, movimiento_visual={vis_metrics['motion']}\n"
            f"{hist_block}\n"
            f"Entrada: {prompt_text}\n"
            "Responde SOLO JSON válido: "
            "{\"say\": \"texto\", \"thought\": \"breve análisis\", \"mood\": \"neutral|curious|alert|happy\", "
            "\"actions\": [{\"type\": \"move|wait|set_mode|set_proximity|record\", \"cmd\": \"forward|back|left|right|stop\", \"speed\": 215, \"duration_ms\": 800}]}"
        )
        return sys_prompt, user_prompt

    def _build_local_prompts(self, prompt_text: str, lang: str, _vis_metrics: dict) -> Tuple[str, str]:
        dist_txt = f"{self.bot.distance:.0f}cm" if self.bot.distance < 400.0 else "libre"
        lang_hint = "español" if lang == "es" else "English"
        sys_p = (
            f"Eres Darwin, un robot móvil asistente amable con cámara y sensor de distancia. "
            f"Responde en {lang_hint} en máximo 1 frase directa, sin Markdown ni emojis."
        )
        usr_p = f"[Sensor frontal: {dist_txt}]\nPregunta: {prompt_text}"
        return sys_p, usr_p

    async def _run_hybrid_inference(
        self,
        prompt_text: str,
        lang: str,
        vis_metrics: dict,
        jpeg_bytes: Optional[bytes],
        is_autonomous_tick: bool,
    ) -> Tuple[Optional[dict], str, int]:
        route = self.ai_route

        if route in ("hybrid", "gemini") and self.gemini.can_call(is_autonomous_tick=is_autonomous_tick):
            sys_p, usr_p = self._build_prompts(prompt_text, lang, vis_metrics, is_autonomous_tick=is_autonomous_tick)
            auto_t = min(self.cfg.gemini_timeout_s, 4.8) if is_autonomous_tick else None
            parsed, model, ms, err = await self.gemini.infer(
                sys_p, usr_p, jpeg_bytes, profile=self.profile, timeout_s=auto_t
            )
            if parsed is not None:
                return parsed, model, ms
            if route == "gemini":
                log.warning("[Darwin IA] Ruta solo-Gemini falló (%s).", err)

        # En ticks autónomos sin visión nube, delegar al planificador reflejo (<2ms) en lugar de bloquear 4-8s en LLM solo-texto
        if is_autonomous_tick:
            return None, "local-reflex", 0

        if route in ("hybrid", "local") and self.llama.ready:
            lsys, lusr = self._build_local_prompts(prompt_text, lang, vis_metrics)
            parsed, model, ms, lerr = await self.llama.infer(lsys, lusr)
            if parsed is not None:
                return parsed, model, ms
            if lerr:
                log.warning("[Local LLM] Error inferencia: %s", lerr)

        return None, "offline", 0

    def _summarize_actions(self, actions: List[dict]) -> str:
        chunks = []
        for act in actions[:6]:
            t = act.get("type", "")
            if t == "move":
                c = act.get("cmd", "stop")
                chunks.append("stop" if c == "stop" else f"{c}({act.get('duration_ms', 800)}ms)")
            elif t:
                chunks.append(t)
        return " → ".join(chunks)

    async def ask(
        self,
        prompt_text: str,
        source: str = "chat",
        lang: Optional[str] = None,
        include_vision: bool = True,
    ) -> dict:
        """Atiende una consulta u orden del usuario (voz Whisper o chat web) en modo híbrido."""
        text = (prompt_text or "").strip()
        if not text:
            return {"status": "empty"}
        use_lang = lang if lang in ("es", "en") else current_tts_lang

        prefix = "🎙️ " if source == "voice" else ""
        await self._record_event("user", f"{prefix}{text}", engine=source)

        reflex = await self._try_fast_reflex(text, use_lang)
        if reflex is not None:
            say = reflex.get("say", "")
            actions = reflex.get("actions") or []
            await self.schedule_actions(actions)
            if say:
                speak_text(say, lang=use_lang)
            self.mood = reflex.get("mood", "neutral")
            self.last_engine = "reflex"
            return await self._record_event("darwin", say, engine="reflex", latency_ms=1, thought=reflex.get("thought", ""), actions_desc=self._summarize_actions(actions))

        async with self._think_lock:
            self.thinking = True
            await self._emit_state()
            try:
                use_vision = bool(include_vision and self._needs_vision_for_prompt(text))
                snap_size = (480, 360) if self.profile == "smart" else (384, 288)
                snap_qual = 72 if self.profile == "smart" else 60
                jpeg_bytes, raw_bgr = self.camera.get_ai_snapshot(snap_size, snap_qual) if use_vision else (None, None)
                vis_metrics, self._prev_gray = analyze_frame_metrics(raw_bgr, self._prev_gray)
                decision, engine, latency_ms = await self._run_hybrid_inference(
                    text, use_lang, vis_metrics, jpeg_bytes, is_autonomous_tick=False
                )
                if self._stopping:
                    return {"status": "stopping"}

                if decision is None:
                    fallback_say = (
                        "Sin conexión con Gemini y el modelo local aún no está listo. Puedo seguir conduciendo en modo seguro."
                        if use_lang == "es"
                        else "Gemini is unreachable and local model is not ready yet. Safe manual control remains active."
                    )
                    decision = {"say": fallback_say, "actions": [], "thought": "Sin motores LLM disponibles", "mood": "alert"}
                    engine = "fallback"

                say = str(decision.get("say", "")).strip()
                thought = str(decision.get("thought", "")).strip()
                self.mood = str(decision.get("mood", "neutral"))
                self.last_engine = engine
                actions = decision.get("actions") if isinstance(decision.get("actions"), list) else []

                self.dialogue_mem.append(("Usuario", text[:160]))
                if say and not self._stopping:
                    self.dialogue_mem.append(("Darwin", say[:180]))
                    self._attention_until = time.monotonic() + min(28.0, self._attention_window_s + len(say) * 0.06)
                    speak_text(say, lang=use_lang)

                await self.schedule_actions(actions)
                return await self._record_event(
                    "darwin",
                    say or thought or "(Acción ejecutada)",
                    engine=engine,
                    latency_ms=latency_ms,
                    thought=thought,
                    actions_desc=self._summarize_actions(actions),
                )
            finally:
                self.thinking = False
                if not self._stopping:
                    await self._emit_state()

    async def schedule_actions(self, actions: List[dict]) -> None:
        if not actions:
            return
        await self.cancel_actions(stop_motors=False)
        self._last_action_had_forward = any(
            str(a.get("type", "")).lower() == "move" and str(a.get("cmd", "")).lower() in FORWARD_COMMANDS
            for a in actions[:6]
        )
        self._action_gen += 1
        gen = self._action_gen
        self._action_task = asyncio.create_task(self._execute_actions(actions[:6], gen))

    async def _execute_actions(self, actions: List[dict], gen: int) -> None:
        moved = False
        try:
            for act in actions:
                if gen != self._action_gen:
                    return
                atype = str(act.get("type", "")).lower()

                if atype == "move":
                    cmd = str(act.get("cmd", "stop")).lower()
                    if cmd not in VALID_COMMANDS:
                        cmd = "stop"
                    try:
                        speed = max(200, min(255, int(act.get("speed", 215))))
                    except (TypeError, ValueError):
                        speed = 215
                    try:
                        dur_ms = max(150, min(2500, int(act.get("duration_ms", 800))))
                    except (TypeError, ValueError):
                        dur_ms = 800

                    if cmd == "stop":
                        await self.bot.send("stop")
                        continue

                    if cmd in FORWARD_COMMANDS and self.bot.distance <= self.cfg.auto_safety_cm:
                        log.warning("[Escudo IA] Avance bloqueado: obstáculo a %.1f cm.", self.bot.distance)
                        await self.bot.send("stop")
                        continue

                    moved = True
                    deadline = time.monotonic() + (dur_ms / 1000.0)
                    await self.bot.send(cmd, speed)
                    while time.monotonic() < deadline:
                        if gen != self._action_gen:
                            return
                        await asyncio.sleep(0.06)
                        self.bot.refresh_watchdog()
                        if cmd in FORWARD_COMMANDS and (
                            self.bot.proximity_alert or self.bot.distance <= self.cfg.auto_safety_cm
                        ):
                            log.warning("[Escudo IA] Frenado dinámico a %.1f cm.", self.bot.distance)
                            await self.bot.send("stop")
                            break
                elif atype == "wait":
                    ms = max(100, min(3000, int(act.get("duration_ms", 400))))
                    await asyncio.sleep(ms / 1000.0)
                elif atype == "set_mode":
                    await self.set_mode(str(act.get("mode", "manual")), announce=False)
                elif atype == "set_proximity":
                    self.bot.proximity_alert_enabled = bool(act.get("enabled", True))
                elif atype == "record":
                    rec_act = str(act.get("rec_action", "")).lower()
                    if rec_act == "start" and not self.camera.is_recording:
                        self.camera.start_recording()
                    elif rec_act == "stop" and self.camera.is_recording:
                        self.camera.stop_recording()
        except asyncio.CancelledError:
            raise
        finally:
            if moved and gen == self._action_gen:
                await self.bot.send("stop")

    def _local_autonomous_step(self, vis_metrics: dict, force_evade: bool = False) -> dict:
        """Planificador determinista local (0 tokens) ante obstáculos, atasco visual o falta de nube."""
        dist = self.bot.distance
        if force_evade or dist <= self.cfg.auto_safety_cm or vis_metrics.get("dark"):
            self._turn_dir = "left" if self._turn_dir == "right" else "right"
            reason = "atasco visual" if force_evade else f"dist={dist:.1f}cm, luz={vis_metrics.get('luma')}"
            return {
                "say": "",
                "thought": f"Esquive local seguro ({reason})",
                "mood": "alert",
                "actions": [
                    {"type": "move", "cmd": "back", "speed": 215, "duration_ms": 450},
                    {"type": "move", "cmd": self._turn_dir, "speed": 225, "duration_ms": 620},
                ],
            }
        return {
            "say": "",
            "thought": "Exploración local preventiva",
            "mood": "curious",
            "actions": [{"type": "move", "cmd": "forward", "speed": 210, "duration_ms": 800}],
        }

    async def _autonomous_loop(self) -> None:
        log.info("[Darwin IA] Bucle autónomo iniciado.")
        try:
            while self.mode == "autonomous":
                await asyncio.sleep(0.15)
                if self.mode != "autonomous":
                    break

                # Capa 1: Reflejo ultrasónico inmediato (cada 150ms, 0 API calls)
                if self.bot.distance <= self.cfg.auto_safety_cm and self.bot.current_cmd in FORWARD_COMMANDS:
                    await self.cancel_actions(stop_motors=True)
                    evade = self._local_autonomous_step({"luma": 100.0, "dark": False}, force_evade=True)
                    await self.schedule_actions(evade["actions"])
                    await self._record_event("thought", evade["thought"], engine="reflex", actions_desc=self._summarize_actions(evade["actions"]))
                    self._last_auto_plan_ts = time.monotonic()
                    continue

                now = time.monotonic()
                if (now - self._last_auto_plan_ts) < self.cfg.auto_tick_seconds:
                    continue
                if self.thinking or is_speaker_busy() or (self._action_task and not self._action_task.done()):
                    continue

                self._last_auto_plan_ts = now
                async with self._think_lock:
                    if self.mode != "autonomous":
                        break
                    self.thinking = True
                    await self._emit_state()
                    try:
                        jpeg_bytes, raw_bgr = self.camera.get_ai_snapshot()
                        vis_metrics, self._prev_gray = analyze_frame_metrics(raw_bgr, self._prev_gray)

                        # Detección visual de atasco tras intento reciente de avance sin gastar API
                        attempted_fwd = self._last_action_had_forward or (self.bot.current_cmd in FORWARD_COMMANDS)
                        self._last_action_had_forward = False
                        if attempted_fwd and vis_metrics["motion"] < 2.0:
                            self._stall_counter += 1
                        else:
                            self._stall_counter = 0

                        if self._stall_counter >= 2 or self.bot.distance <= self.cfg.auto_safety_cm or vis_metrics["dark"]:
                            stalled = self._stall_counter >= 2
                            decision = self._local_autonomous_step(vis_metrics, force_evade=stalled)
                            engine, ms = ("reflex-cv", 2) if stalled else ("reflex", 1)
                            if stalled:
                                self._stall_counter = 0
                        else:
                            prompt = (
                                f"Ciclo autónomo. Objetivo actual: {self.goal}. "
                                "Observa la cámara y el ultrasonido para decidir el siguiente paso seguro."
                            )
                            decision, engine, ms = await self._run_hybrid_inference(
                                prompt, current_tts_lang, vis_metrics, jpeg_bytes, is_autonomous_tick=True
                            )
                            if decision is None:
                                decision = self._local_autonomous_step(vis_metrics)
                                engine, ms = "local-reflex", 2

                        say = str(decision.get("say", "")).strip()
                        thought = str(decision.get("thought", "")).strip()
                        actions = decision.get("actions") if isinstance(decision.get("actions"), list) else []
                        self.mood = str(decision.get("mood", "curious"))
                        self.last_engine = engine

                        await self.schedule_actions(actions)

                        if say and (say != self._last_auto_say or (now - self._last_auto_say_ts) > 25.0):
                            self._last_auto_say = say
                            self._last_auto_say_ts = now
                            speak_text(say, lang=current_tts_lang)
                            await self._record_event("darwin", say, engine=engine, latency_ms=ms, thought=thought, actions_desc=self._summarize_actions(actions))
                        elif thought or actions:
                            await self._record_event("thought", thought or "Maniobra autónoma", engine=engine, latency_ms=ms, actions_desc=self._summarize_actions(actions))
                    finally:
                        self.thinking = False
                        await self._emit_state()
        except asyncio.CancelledError:
            pass
        finally:
            log.info("[Darwin IA] Bucle autónomo detenido.")


# Instancias globales
bot = MbotDriver(CFG.mac, CFG.char_uuid, CFG.watchdog_timeout, CFG.proximity_threshold)
camera = CameraStream(CFG.recordings_dir, preferred_device=0)
stt_engine = WhisperSTTEngine(CFG)
audio_streamer = AudioStreamer(sample_rate=16000, stt_engine=stt_engine)
darwin_brain = DarwinBrain(CFG, bot, camera)

# ==============================================================================
# INTERFAZ WEB PROFESIONAL MK-V (HTML5 + CSS3 CYBERPUNK + JAVASCRIPT ES6)
# ==============================================================================
HTML_CONTENT = """<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
    <title>Darwin-Robot 2.0 • Teleoperation MK-V</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Rajdhani:wght@500;600;700&family=Chakra+Petch:wght@500;600;700&family=JetBrains+Mono:wght@400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #06080d;
            --bg-card: rgba(14, 19, 29, 0.78);
            --border-glow: rgba(0, 240, 255, 0.25);
            --cyan: #00f0ff;
            --cyan-glow: 0 0 16px rgba(0, 240, 255, 0.45);
            --blue: #0077ff;
            --amber: #ff9d00;
            --red: #ff2a55;
            --red-glow: 0 0 20px rgba(255, 42, 85, 0.65);
            --green: #00ff88;
            --green-glow: 0 0 14px rgba(0, 255, 136, 0.4);
            --text-main: #f0f4fc;
            --text-dim: #7f8fa4;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
            user-select: none;
            -webkit-user-select: none;
        }

        input, textarea, .stt-log, .stt-line-text, .ai-log, .ai-msg-text {
            user-select: text !important;
            -webkit-user-select: text !important;
        }

        body {
            background-color: var(--bg-base);
            background-image:
                radial-gradient(circle at 50% 0%, rgba(0, 119, 255, 0.12) 0%, transparent 50%),
                linear-gradient(rgba(0, 240, 255, 0.03) 1px, transparent 1px),
                linear-gradient(90deg, rgba(0, 240, 255, 0.03) 1px, transparent 1px);
            background-size: 100% 100%, 32px 32px, 32px 32px;
            color: var(--text-main);
            font-family: 'Rajdhani', sans-serif;
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            overflow-x: hidden;
        }

        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 12px 24px;
            background: rgba(10, 14, 23, 0.85);
            border-bottom: 1px solid var(--border-glow);
            backdrop-filter: blur(10px);
            position: sticky;
            top: 0;
            z-index: 100;
        }

        .brand { display: flex; align-items: center; gap: 12px; }
        .brand-indicator {
            width: 12px; height: 12px; border-radius: 50%;
            background-color: var(--red); box-shadow: 0 0 10px var(--red);
            transition: all 0.3s ease;
        }
        .brand-indicator.connected { background-color: var(--green); box-shadow: 0 0 12px var(--green); }
        .brand h1 {
            font-family: 'Rajdhani', 'Chakra Petch', sans-serif;
            font-size: 22px; font-weight: 700; letter-spacing: 1.5px;
            color: #ffffff; text-transform: uppercase;
            text-shadow: 0 0 10px rgba(0, 240, 255, 0.5);
            display: flex; align-items: center; gap: 10px;
        }
        .brand-badge {
            font-family: 'JetBrains Mono', monospace;
            font-size: 11px; padding: 3px 8px; border-radius: 4px;
            background: rgba(0, 240, 255, 0.15); border: 1px solid var(--cyan);
            color: var(--cyan); letter-spacing: 1px;
        }

        .header-status {
            display: flex; align-items: center; gap: 16px;
            font-family: 'JetBrains Mono', monospace; font-size: 12px;
        }

        .lang-switch-btn {
            background: rgba(0, 240, 255, 0.1); border: 1px solid var(--border-glow);
            color: var(--cyan); font-family: 'JetBrains Mono', monospace;
            font-size: 11px; font-weight: 700; padding: 4px 10px;
            border-radius: 4px; cursor: pointer; transition: all 0.2s ease;
            display: flex; align-items: center; gap: 6px;
        }
        .lang-switch-btn:hover { background: rgba(0, 240, 255, 0.25); box-shadow: 0 0 10px rgba(0, 240, 255, 0.4); }

        .status-pill {
            padding: 4px 12px; border-radius: 20px;
            background: rgba(255, 42, 85, 0.15); border: 1px solid var(--red);
            color: var(--red); font-weight: 700; letter-spacing: 1px; transition: all 0.3s ease;
        }
        .status-pill.connected {
            background: rgba(0, 255, 136, 0.15); border: 1px solid var(--green); color: var(--green);
        }
        .ping-pill { color: var(--text-dim); }

        main {
            flex: 1; display: grid; grid-template-columns: 1fr 400px;
            gap: 20px; padding: 20px; max-width: 1600px;
            margin: 0 auto; width: 100%; align-items: start;
        }

        .left-column {
            display: flex; flex-direction: column; gap: 16px;
            position: sticky; top: 76px; z-index: 10;
        }

        .viewport-card {
            background: var(--bg-card); border: 1px solid var(--border-glow);
            border-radius: 12px; padding: 14px;
            display: flex; flex-direction: column; gap: 12px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5); backdrop-filter: blur(8px);
        }

        .video-container {
            position: relative; width: 100%; aspect-ratio: 4 / 3;
            max-height: calc(100vh - 300px); min-height: 260px;
            background: #020305; border-radius: 8px; overflow: hidden;
            border: 1px solid rgba(0, 240, 255, 0.3);
            box-shadow: inset 0 0 20px rgba(0, 0, 0, 0.8);
            display: flex; align-items: center; justify-content: center;
        }

        .video-feed { width: 100%; height: 100%; object-fit: cover; display: block; }

        .hud-overlay {
            position: absolute; top: 0; left: 0; width: 100%; height: 100%;
            pointer-events: none; display: flex; flex-direction: column;
            justify-content: space-between; padding: 12px; box-sizing: border-box;
        }
        .hud-top { display: flex; justify-content: space-between; align-items: center; width: 100%; }
        .hud-tag {
            font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 4px 10px;
            background: rgba(4, 7, 13, 0.75); border: 1px solid rgba(0, 240, 255, 0.35);
            border-radius: 4px; color: var(--cyan); letter-spacing: 0.5px; backdrop-filter: blur(4px);
        }

        .cam-quality-chips {
            display: flex; align-items: center; background: rgba(4, 7, 13, 0.75);
            border: 1px solid rgba(0, 240, 255, 0.35); border-radius: 5px;
            overflow: hidden; pointer-events: auto; backdrop-filter: blur(4px);
        }
        .cam-q-chip {
            background: transparent; border: none; color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace; font-size: 10px; font-weight: 700;
            padding: 4px 8px; cursor: pointer; transition: all 0.2s ease;
        }
        .cam-q-chip:hover { color: #ffffff; background: rgba(0, 240, 255, 0.15); }
        .cam-q-chip.active { background: var(--cyan); color: #04070d; box-shadow: 0 0 8px rgba(0, 240, 255, 0.6); }

        .hud-fs-btn {
            font-family: 'JetBrains Mono', monospace; font-size: 11px; padding: 4px 10px;
            background: rgba(4, 7, 13, 0.75); border: 1px solid rgba(0, 240, 255, 0.35);
            border-radius: 4px; color: var(--cyan); letter-spacing: 0.5px;
            backdrop-filter: blur(4px); cursor: pointer; pointer-events: auto; transition: all 0.2s ease;
        }
        .hud-fs-btn:hover { background: var(--cyan); color: #04070d; box-shadow: 0 0 10px var(--cyan); }

        .hud-reticle {
            position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
            width: 70px; height: 70px; border: 1px dashed rgba(0, 240, 255, 0.4);
            border-radius: 50%; pointer-events: none;
        }
        .hud-reticle::before, .hud-reticle::after {
            content: ''; position: absolute; background: rgba(0, 240, 255, 0.7);
        }
        .hud-reticle::before { top: 50%; left: 12px; right: 12px; height: 1px; transform: translateY(-50%); }
        .hud-reticle::after { left: 50%; top: 12px; bottom: 12px; width: 1px; transform: translateX(-50%); }

        .hud-bottom-wrap { display: flex; flex-direction: column; gap: 8px; width: 100%; }
        .hud-subtitle {
            align-self: center; max-width: 88%; padding: 6px 14px;
            background: rgba(4, 7, 13, 0.85); border: 1px solid rgba(0, 255, 136, 0.45);
            border-radius: 6px; color: #ffffff; font-family: 'Rajdhani', sans-serif;
            font-size: 16px; font-weight: 600; text-align: center;
            box-shadow: 0 0 14px rgba(0, 255, 136, 0.2); backdrop-filter: blur(6px);
            display: none;
        }
        .hud-bottom { display: flex; justify-content: space-between; align-items: flex-end; width: 100%; }
        .motor-meter {
            font-family: 'JetBrains Mono', monospace; font-size: 11px;
            background: rgba(4, 7, 13, 0.75); padding: 4px 8px; border-radius: 4px;
            border: 1px solid rgba(255, 255, 255, 0.1); color: var(--text-dim); backdrop-filter: blur(4px);
        }

        .proximity-banner {
            display: none;
            background: linear-gradient(90deg, rgba(255, 42, 85, 0.85), rgba(255, 157, 0, 0.85));
            color: #ffffff; padding: 8px 16px; border-radius: 6px; text-align: center;
            font-weight: 700; letter-spacing: 1px; animation: pulse-border 0.8s infinite alternate;
            font-family: 'Rajdhani', sans-serif; font-size: 15px; text-transform: uppercase;
        }
        @keyframes pulse-border {
            0% { box-shadow: 0 0 10px rgba(255, 42, 85, 0.5); }
            100% { box-shadow: 0 0 24px rgba(255, 42, 85, 0.95); }
        }

        .sidebar { display: flex; flex-direction: column; gap: 16px; }
        .panel-card {
            background: var(--bg-card); border: 1px solid var(--border-glow);
            border-radius: 10px; padding: 16px; backdrop-filter: blur(8px);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
        }
        .panel-title {
            font-family: 'Rajdhani', 'Chakra Petch', sans-serif;
            font-size: 14px; font-weight: 700; letter-spacing: 1px;
            color: var(--cyan); text-transform: uppercase;
            display: flex; justify-content: space-between; align-items: center;
            margin-bottom: 12px; border-bottom: 1px solid rgba(0, 240, 255, 0.15); padding-bottom: 6px;
        }

        /* Panel Whisper STT */
        .stt-controls {
            display: flex; align-items: center; justify-content: space-between;
            gap: 8px; flex-wrap: wrap; margin-bottom: 10px;
        }
        .stt-btn-group { display: flex; align-items: center; gap: 6px; }
        .stt-pill {
            font-family: 'JetBrains Mono', monospace; font-size: 10px; font-weight: 700;
            padding: 3px 8px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.2);
            color: var(--text-dim); background: rgba(0,0,0,0.35);
        }
        .stt-pill.listening { border-color: var(--green); color: var(--green); background: rgba(0,255,136,0.12); }
        .stt-pill.processing { border-color: var(--amber); color: var(--amber); background: rgba(255,157,0,0.14); }
        .stt-log {
            background: rgba(2, 5, 10, 0.65); border: 1px solid rgba(0, 240, 255, 0.18);
            border-radius: 6px; padding: 8px 10px; height: 138px; overflow-y: auto;
            display: flex; flex-direction: column; gap: 6px;
            font-family: 'JetBrains Mono', monospace; font-size: 12px;
        }
        .stt-empty { color: var(--text-dim); font-size: 11px; margin: auto; text-align: center; }
        .stt-entry {
            display: flex; align-items: flex-start; gap: 8px;
            padding: 5px 8px; border-radius: 4px; background: rgba(0, 240, 255, 0.05);
            border-left: 2px solid var(--cyan);
        }
        .stt-meta { color: var(--text-dim); font-size: 10px; white-space: nowrap; padding-top: 2px; }
        .stt-line-text { color: #ffffff; font-family: 'Rajdhani', sans-serif; font-size: 15px; font-weight: 600; flex: 1; }

        /* Panel Darwin IA Híbrida */
        .ai-controls-row {
            display: flex; align-items: center; justify-content: space-between;
            gap: 6px; flex-wrap: wrap; margin-bottom: 8px;
        }
        .ai-pill {
            font-family: 'JetBrains Mono', monospace; font-size: 10px; font-weight: 700;
            padding: 3px 9px; border-radius: 12px; border: 1px solid rgba(255,255,255,0.22);
            color: var(--text-dim); background: rgba(0,0,0,0.4);
        }
        .ai-pill.assistant { border-color: var(--cyan); color: var(--cyan); background: rgba(0,240,255,0.12); }
        .ai-pill.autonomous { border-color: var(--green); color: var(--green); background: rgba(0,255,136,0.14); box-shadow: 0 0 8px rgba(0,255,136,0.25); }
        .ai-pill.thinking { border-color: var(--amber); color: var(--amber); background: rgba(255,157,0,0.16); animation: pulse-amber 1s infinite; }
        @keyframes pulse-amber { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
        .ai-quota-strip {
            display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
            font-family: 'JetBrains Mono', monospace; font-size: 10px; color: var(--text-dim);
            background: rgba(0,0,0,0.28); padding: 5px 8px; border-radius: 5px;
            border: 1px solid rgba(255,255,255,0.06); margin-bottom: 8px;
        }
        .ai-goal-row { display: flex; gap: 6px; margin-bottom: 8px; }
        .ai-log {
            background: rgba(2, 5, 10, 0.72); border: 1px solid rgba(0, 240, 255, 0.2);
            border-radius: 6px; padding: 8px 10px; height: 185px; overflow-y: auto;
            display: flex; flex-direction: column; gap: 6px; margin-bottom: 8px;
            font-family: 'JetBrains Mono', monospace; font-size: 12px;
        }
        .ai-entry {
            display: flex; flex-direction: column; gap: 2px;
            padding: 6px 9px; border-radius: 5px; background: rgba(0, 240, 255, 0.05);
            border-left: 2px solid var(--cyan);
        }
        .ai-entry.user { background: rgba(255, 255, 255, 0.05); border-left-color: #a9b8d0; }
        .ai-entry.darwin { background: rgba(0, 255, 136, 0.07); border-left-color: var(--green); }
        .ai-entry.thought { background: rgba(255, 157, 0, 0.06); border-left-color: var(--amber); opacity: 0.88; }
        .ai-entry-head { display: flex; justify-content: space-between; gap: 8px; font-size: 10px; color: var(--text-dim); }
        .ai-msg-text { color: #ffffff; font-family: 'Rajdhani', sans-serif; font-size: 15px; font-weight: 600; line-height: 1.3; }
        .ai-actions-tag { color: var(--cyan); font-size: 10px; }

        .voice-selector-row {
            display: flex; align-items: center; justify-content: space-between;
            gap: 8px; margin-bottom: 10px; padding: 6px 8px;
            background: rgba(0, 0, 0, 0.25); border-radius: 6px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .voice-selector-label { font-size: 11px; font-weight: 700; color: var(--text-dim); letter-spacing: 0.5px; }
        .voice-chips { display: flex; gap: 6px; }
        .voice-chip {
            background: rgba(0, 240, 255, 0.08); border: 1px solid rgba(0, 240, 255, 0.3);
            color: var(--text-dim); font-family: 'JetBrains Mono', monospace;
            font-size: 11px; padding: 4px 10px; border-radius: 4px; cursor: pointer;
            transition: all 0.2s ease; display: flex; align-items: center; gap: 5px;
        }
        .voice-chip:hover { color: #fff; border-color: var(--cyan); }
        .voice-chip.active {
            background: var(--cyan); color: #050a12; font-weight: 700;
            box-shadow: 0 0 10px rgba(0, 240, 255, 0.5);
        }

        .tts-input-row { display: flex; gap: 8px; margin-bottom: 10px; }
        .tts-input {
            flex: 1; background: rgba(0, 0, 0, 0.45); border: 1px solid rgba(0, 240, 255, 0.35);
            border-radius: 6px; padding: 10px 12px; color: #ffffff;
            font-family: 'Rajdhani', sans-serif; font-size: 14px; outline: none; transition: all 0.2s ease;
        }
        .tts-input:focus { border-color: var(--cyan); box-shadow: 0 0 12px rgba(0, 240, 255, 0.35); }
        .tts-send-btn {
            background: linear-gradient(135deg, var(--cyan), var(--blue)); border: none;
            border-radius: 6px; padding: 0 16px; color: #03060a; font-weight: 700;
            font-family: 'Rajdhani', sans-serif; font-size: 14px; letter-spacing: 1px;
            cursor: pointer; transition: all 0.2s ease; display: flex; align-items: center; gap: 6px;
        }
        .tts-send-btn:hover { transform: scale(1.03); box-shadow: 0 0 14px rgba(0, 240, 255, 0.6); }
        .tts-send-btn:active { transform: scale(0.98); }

        .talk-btn {
            width: 100%; padding: 12px; border-radius: 8px;
            border: 1px solid var(--border-glow); background: rgba(0, 240, 255, 0.1);
            color: var(--cyan); font-family: 'Rajdhani', sans-serif; font-weight: 700;
            font-size: 14px; letter-spacing: 1.5px; cursor: pointer;
            display: flex; justify-content: center; align-items: center; gap: 10px;
            transition: all 0.2s ease; margin-top: 8px;
        }
        .talk-btn:hover { background: rgba(0, 240, 255, 0.2); box-shadow: 0 0 15px rgba(0, 240, 255, 0.3); }
        .talk-btn.talking {
            background: rgba(255, 42, 85, 0.25); border-color: var(--red);
            color: #ffffff; box-shadow: var(--red-glow); animation: pulse-talking 1s infinite alternate;
        }
        @keyframes pulse-talking { 0% { transform: scale(1); } 100% { transform: scale(1.02); } }

        .sensor-grid { display: grid; grid-template-columns: 1fr; gap: 8px; margin-bottom: 12px; }
        .sensor-box {
            background: rgba(0, 0, 0, 0.3); border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 6px; padding: 10px 12px; display: flex; flex-direction: column; gap: 4px;
        }
        .sensor-label { font-size: 11px; color: var(--text-dim); letter-spacing: 0.5px; }
        .sensor-val { font-family: 'JetBrains Mono', monospace; font-size: 20px; font-weight: 700; color: #ffffff; }
        .sensor-status { font-size: 11px; font-family: 'JetBrains Mono', monospace; }

        .toggle-switch-row {
            display: flex; align-items: center; justify-content: space-between;
            padding: 8px 12px; background: rgba(0, 0, 0, 0.35); border-radius: 6px;
            border: 1px solid rgba(255, 255, 255, 0.05);
        }
        .switch-btn {
            background: rgba(255, 255, 255, 0.1); border: 1px solid var(--text-dim);
            color: var(--text-dim); padding: 6px 14px; border-radius: 20px;
            font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
            cursor: pointer; transition: all 0.2s ease;
        }
        .switch-btn.active {
            background: rgba(0, 240, 255, 0.2); border-color: var(--cyan);
            color: var(--cyan); box-shadow: 0 0 10px rgba(0, 240, 255, 0.4);
        }

        .rec-row { display: flex; align-items: center; gap: 12px; }
        .rec-btn {
            flex: 1; padding: 10px; border-radius: 6px; border: 1px solid var(--red);
            background: rgba(255, 42, 85, 0.15); color: #ffffff;
            font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 14px;
            letter-spacing: 1px; cursor: pointer; display: flex; justify-content: center;
            align-items: center; gap: 8px; transition: all 0.2s ease;
        }
        .rec-btn:hover { background: rgba(255, 42, 85, 0.3); box-shadow: 0 0 14px rgba(255, 42, 85, 0.5); }
        .rec-btn.recording { background: var(--red); box-shadow: var(--red-glow); animation: pulse-rec 1s infinite alternate; }
        @keyframes pulse-rec { 0% { opacity: 0.85; } 100% { opacity: 1.0; } }
        .rec-time { font-family: 'JetBrains Mono', monospace; font-size: 14px; color: var(--red); font-weight: 700; min-width: 60px; text-align: right; }

        .speed-readout { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
        .speed-number {
            font-family: 'JetBrains Mono', monospace; font-size: 40px; font-weight: 700;
            color: #ffffff; text-shadow: 0 0 14px rgba(0, 240, 255, 0.6); line-height: 1;
        }
        .speed-unit { font-size: 12px; color: var(--text-dim); letter-spacing: 1px; }
        .speed-slider-wrap { position: relative; margin: 12px 0 16px 0; }
        input[type="range"] {
            -webkit-appearance: none; width: 100%; height: 6px; border-radius: 3px;
            background: rgba(255, 255, 255, 0.1); outline: none;
        }
        input[type="range"]::-webkit-slider-thumb {
            -webkit-appearance: none; width: 20px; height: 20px; border-radius: 50%;
            background: var(--cyan); cursor: pointer; box-shadow: 0 0 10px var(--cyan); transition: all 0.2s ease;
        }
        input[type="range"]::-webkit-slider-thumb:hover { transform: scale(1.2); box-shadow: 0 0 16px var(--cyan); }

        .preset-row { display: flex; gap: 8px; }
        .preset-btn {
            flex: 1; padding: 8px 4px; background: rgba(0, 0, 0, 0.35);
            border: 1px solid rgba(255, 255, 255, 0.1); color: var(--text-dim);
            font-family: 'JetBrains Mono', monospace; font-size: 11px; font-weight: 700;
            border-radius: 4px; cursor: pointer; transition: all 0.2s ease;
        }
        .preset-btn:hover { border-color: var(--cyan); color: #ffffff; }
        .preset-btn.active {
            background: rgba(0, 240, 255, 0.15); border-color: var(--cyan);
            color: var(--cyan); box-shadow: 0 0 8px rgba(0, 240, 255, 0.3);
        }

        .audio-bar-row { display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }
        .vu-meter {
            flex: 1; height: 12px; background: rgba(0, 0, 0, 0.45);
            border-radius: 6px; overflow: hidden; border: 1px solid rgba(255, 255, 255, 0.1); position: relative;
        }
        .vu-fill {
            height: 100%; width: 0%;
            background: linear-gradient(90deg, var(--green) 0%, var(--amber) 70%, var(--red) 100%);
            transition: width 0.05s ease-out;
        }
        .audio-btn {
            padding: 6px 14px; border-radius: 6px; border: 1px solid rgba(0, 240, 255, 0.4);
            background: rgba(0, 240, 255, 0.1); color: var(--cyan);
            font-family: 'Rajdhani', sans-serif; font-weight: 700; font-size: 13px;
            cursor: pointer; display: flex; align-items: center; gap: 6px; transition: all 0.2s ease;
        }
        .audio-btn:hover { background: rgba(0, 240, 255, 0.25); box-shadow: 0 0 10px rgba(0, 240, 255, 0.35); }
        .audio-btn.live {
            background: rgba(0, 255, 136, 0.2); border-color: var(--green);
            color: var(--green); box-shadow: var(--green-glow);
        }

        .dpad-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
        .btn-ctrl {
            aspect-ratio: 1; background: rgba(0, 0, 0, 0.4);
            border: 1px solid rgba(0, 240, 255, 0.2); border-radius: 8px;
            color: #ffffff; font-family: 'JetBrains Mono', monospace;
            font-size: 16px; font-weight: 700; cursor: pointer;
            display: flex; justify-content: center; align-items: center; transition: all 0.15s ease;
        }
        .btn-ctrl:hover { background: rgba(0, 240, 255, 0.15); border-color: var(--cyan); box-shadow: 0 0 10px rgba(0, 240, 255, 0.3); }
        .btn-ctrl:active, .btn-ctrl.pressed {
            background: var(--cyan); color: #04070d; box-shadow: 0 0 16px var(--cyan); transform: scale(0.96);
        }

        .hotkeys-card { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--text-dim); line-height: 1.8; }
        .key-badge {
            display: inline-block; background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.2); padding: 1px 6px;
            border-radius: 4px; color: #ffffff; font-weight: 700; margin-right: 4px;
        }

        :fullscreen .video-container, :-webkit-full-screen .video-container {
            width: 100vw; height: 100vh; max-height: 100vh; border-radius: 0; border: none;
        }
        :fullscreen .video-feed, :-webkit-full-screen .video-feed { object-fit: contain; }

        @media (max-width: 1024px) {
            main { grid-template-columns: 1fr; }
            .left-column { position: relative; top: 0; }
        }
    </style>
</head>
<body>

    <header>
        <div class="brand">
            <div class="brand-indicator" id="ble-status-dot"></div>
            <h1>DARWIN-ROBOT <span class="brand-badge" id="brand-badge">MK-V</span></h1>
        </div>
        <div class="header-status">
            <button class="lang-switch-btn" id="lang-switch-btn" onclick="toggleLanguage()">
                <span id="lang-flag">🇪🇸</span>
                <span id="lang-label">ESPAÑOL</span>
            </button>
            <div class="status-pill" id="ble-status-pill">BLUETOOTH OFF</div>
            <div class="ping-pill" id="ping-readout"><span id="lbl-latency">LATENCIA:</span> <span id="ping-val">--</span> ms</div>
        </div>
    </header>

    <main>
        <div class="left-column">
            <div class="viewport-card" id="viewport-panel">
                <div class="proximity-banner" id="proximity-banner">
                    ⚠️ ALERTA DE PROXIMIDAD: OBSTÁCULO A ≤ 3 CM ⚠️
                </div>

                <div class="video-container" id="video-frame">
                    <img src="/video_feed" alt="Darwin Camera Feed" class="video-feed" id="main-cam-stream">
                    <div class="hud-overlay">
                        <div class="hud-top">
                            <div class="hud-tag" id="hud-mode">MODO: ESPERA</div>
                            <div class="hud-tag" id="hud-distance">DISTANCIA: -- cm</div>
                            <div class="hud-tag" id="hud-ai-badge" style="display: none; border-color: var(--green); color: var(--green);">IA: --</div>
                            <div style="display: flex; align-items: center; gap: 6px;">
                                <div class="cam-quality-chips" title="Calidad de transmisión de vídeo">
                                    <button class="cam-q-chip" id="hud-q-low" onclick="setCameraQuality('low')">360p</button>
                                    <button class="cam-q-chip active" id="hud-q-med" onclick="setCameraQuality('med')">480p</button>
                                    <button class="cam-q-chip" id="hud-q-high" onclick="setCameraQuality('high')">HQ</button>
                                </div>
                                <button class="hud-fs-btn" id="hud-fs-btn" onclick="toggleFullscreen()">⛶ FULLSCREEN</button>
                            </div>
                        </div>
                        <div class="hud-reticle"></div>
                        <div class="hud-bottom-wrap">
                            <div class="hud-subtitle" id="hud-subtitle"></div>
                            <div class="hud-bottom">
                                <div class="motor-meter" id="hud-motor-l">MOTOR IZQ: 0</div>
                                <div style="display: flex; gap: 8px;">
                                    <div class="motor-meter" id="hud-speaker-status" style="display: none; color: var(--cyan); border-color: var(--cyan);">📢 ALTAVOZ EN VIVO</div>
                                    <div class="motor-meter" id="hud-audio-status">MIC: SILENCIADO</div>
                                </div>
                                <div class="motor-meter" id="hud-motor-r">MOTOR DCH: 0</div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Panel IA Híbrida Darwin (Autónomo + Gemini Cloud + Gemma 3 Local) -->
            <div class="panel-card" style="border-color: rgba(0, 240, 255, 0.45); box-shadow: 0 0 18px rgba(0, 240, 255, 0.1);">
                <div class="panel-title">
                    <span id="ai-title-text">🤖 DARWIN IA HÍBRIDA (GEMINI + GEMMA LOCAL)</span>
                    <span class="ai-pill" id="ai-status-pill">MANUAL</span>
                </div>

                <div class="ai-controls-row">
                    <div class="stt-btn-group">
                        <button class="preset-btn active" id="btn-mode-manual" onclick="setAIMode('manual')" style="flex: none; padding: 5px 10px;">MANUAL</button>
                        <button class="preset-btn" id="btn-mode-assistant" onclick="setAIMode('assistant')" style="flex: none; padding: 5px 10px;">ASISTENTE</button>
                        <button class="preset-btn" id="btn-mode-autonomous" onclick="setAIMode('autonomous')" style="flex: none; padding: 5px 10px;">AUTÓNOMO (G)</button>
                    </div>
                    <div class="stt-btn-group">
                        <button class="preset-btn active" id="btn-route-hybrid" onclick="setAIRoute('hybrid')" style="flex: none; padding: 5px 8px;">HÍBRIDO</button>
                        <button class="preset-btn" id="btn-route-gemini" onclick="setAIRoute('gemini')" style="flex: none; padding: 5px 8px;">GEMINI</button>
                        <button class="preset-btn" id="btn-route-local" onclick="setAIRoute('local')" style="flex: none; padding: 5px 8px;">LOCAL</button>
                    </div>
                </div>

                <div class="ai-controls-row">
                    <div class="stt-btn-group">
                        <button class="preset-btn active" id="btn-prof-fast" onclick="setAIProfile('fast')" style="flex: none; padding: 4px 8px;">⚡ 3.5 LITE</button>
                        <button class="preset-btn" id="btn-prof-smart" onclick="setAIProfile('smart')" style="flex: none; padding: 4px 8px;">🧠 3.6 FLASH</button>
                        <button class="preset-btn active" id="btn-ai-listen" onclick="cycleListenPolicy()" style="flex: none; padding: 4px 8px;">OÍDO: "DARWIN"</button>
                    </div>
                    <div class="stt-btn-group">
                        <button class="preset-btn" id="btn-ai-analyze" onclick="analyzeNowAI()" style="flex: none; padding: 4px 9px; border-color: rgba(0,255,136,0.4); color: var(--green);">👁️ VER AHORA</button>
                        <button class="preset-btn" id="btn-ai-clear" onclick="clearAIChat()" style="flex: none; padding: 4px 8px;">LIMPIAR</button>
                    </div>
                </div>

                <div class="ai-quota-strip">
                    <span id="ai-engine-status">Gemini: --/12 RPM · Hoy: 0</span>
                    <span id="ai-local-status">Gemma 3 Local: --</span>
                </div>

                <div class="ai-goal-row">
                    <input type="text" id="ai-goal-input" class="tts-input" placeholder="Objetivo autónomo (ej: explora y saluda si ves a alguien)..."
                           autocomplete="off" onkeydown="handleGoalKey(event)">
                    <button class="preset-btn" id="btn-ai-goal" onclick="setAIGoal()" style="flex: none; padding: 0 12px; border-color: var(--cyan); color: var(--cyan);">MISIÓN</button>
                </div>

                <div class="ai-log" id="ai-log">
                    <div class="stt-empty" id="ai-empty-text">Habla diciendo "Darwin..." o escribe abajo para interactuar con el asistente multimodal.</div>
                </div>

                <div class="tts-input-row" style="margin-bottom: 6px;">
                    <input type="text" id="ai-chat-input" class="tts-input" placeholder="Pregunta o da una orden inteligente a Darwin..."
                           autocomplete="off" onkeydown="handleAIChatKey(event)">
                    <button class="tts-send-btn" id="ai-send-btn" onclick="sendAIChat()">ENVIAR</button>
                </div>

                <div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;">
                    <button class="preset-btn" id="aiq-1" onclick="sendAIChat('¿Qué ves delante de ti ahora mismo?')">👁️ ¿Qué ves?</button>
                    <button class="preset-btn" id="aiq-2" onclick="setAIMode('autonomous')">🚀 Explora solo</button>
                    <button class="preset-btn" id="aiq-3" onclick="sendAIChat('Preséntate brevemente y dime tu distancia frontal')">🤖 Preséntate</button>
                    <button class="preset-btn" id="aiq-4" onclick="emergencyStopAI()" style="color: var(--red); border-color: rgba(255,51,85,0.4);">🛑 Parar IA</button>
                </div>
            </div>

            <!-- Panel IA Whisper STT -->
            <div class="panel-card" style="border-color: rgba(0, 255, 136, 0.32);">
                <div class="panel-title">
                    <span id="stt-title-text">🧠 TRANSCRIPCIÓN IA EN VIVO (WHISPER)</span>
                    <span class="stt-pill" id="stt-status-pill">ESCUCHANDO</span>
                </div>
                <div class="stt-controls">
                    <div class="stt-btn-group">
                        <button class="switch-btn active" id="btn-toggle-stt" onclick="toggleSTT()">ACTIVADA (V)</button>
                        <button class="preset-btn" id="btn-stt-clear" onclick="clearSTT()" style="flex: none; padding: 5px 10px;">LIMPIAR</button>
                    </div>
                    <div class="stt-btn-group">
                        <button class="preset-btn active" id="btn-stt-base" onclick="setSTTModel('base')" style="flex: none; padding: 5px 10px;">BASE HQ</button>
                        <button class="preset-btn" id="btn-stt-tiny" onclick="setSTTModel('tiny')" style="flex: none; padding: 5px 10px;">TINY RÁPIDO</button>
                    </div>
                </div>
                <div class="stt-log" id="stt-log">
                    <div class="stt-empty" id="stt-empty-text">Esperando voz por el micrófono del robot...</div>
                </div>
            </div>
        </div>

        <div class="sidebar">

            <!-- Panel de Megafonía y Altavoz Robot (Piper TTS Bilingüe + Walkie-Talkie) -->
            <div class="panel-card" style="border-color: rgba(0, 240, 255, 0.45); box-shadow: 0 0 18px rgba(0, 240, 255, 0.12);">
                <div class="panel-title">
                    <span id="speaker-title-text">📢 ALTAVOZ DEL ROBOT (PIPER / VOZ)</span>
                    <span id="speaker-status" style="font-size: 11px; color: var(--green)">LISTO</span>
                </div>

                <div class="voice-selector-row">
                    <span class="voice-selector-label" id="voice-selector-label">VOZ PIPER:</span>
                    <div class="voice-chips">
                        <button class="voice-chip active" id="voice-chip-es" onclick="setLanguage('es')">
                            <span>🇪🇸</span>
                            <span id="voice-chip-es-label">Sharvard (ES)</span>
                        </button>
                        <button class="voice-chip" id="voice-chip-en" onclick="setLanguage('en')">
                            <span>🇬🇧</span>
                            <span id="voice-chip-en-label">Lessac (EN)</span>
                        </button>
                    </div>
                </div>

                <div class="tts-input-row">
                    <input type="text" id="tts-input" class="tts-input" placeholder="Escribe qué dirá Darwin y pulsa Enter..."
                           autocomplete="off"
                           onkeydown="handleTTSKey(event)">
                    <button class="tts-send-btn" id="tts-send-btn" onclick="sendTTS()">HABLAR</button>
                </div>

                <div id="quick-phrases-grid" style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;">
                    <button class="preset-btn" id="qp-1" onclick="quickTTS('Hola, soy Darwin Robot')">¡Hola!</button>
                    <button class="preset-btn" id="qp-2" onclick="quickTTS('Cuidado, voy a pasar')">Cuidado</button>
                    <button class="preset-btn" id="qp-3" onclick="quickTTS('Alerta, obstáculo detectado')">Alerta</button>
                    <button class="preset-btn" id="qp-4" onclick="quickTTS('Hasta luego')">Adiós</button>
                </div>

                <button class="talk-btn" id="btn-talk" onclick="toggleWalkieTalkie()">
                    <span id="talk-icon">🎙️</span>
                    <span id="talk-text">ACTIVAR WALKIE-TALKIE (TECLA T)</span>
                </button>

                <div id="https-mic-hint" style="display: none; padding: 8px; background: rgba(255, 157, 0, 0.14); border: 1px solid var(--amber); border-radius: 6px; font-size: 11px; line-height: 1.4; color: #fff; margin-top: 8px;">
                    <span id="https-hint-p1">⚠️ Tu navegador bloquea el micrófono en conexiones HTTP. </span>
                    <a id="https-link" href="#" style="color: var(--cyan); font-weight: 700; text-decoration: underline;">Pulsa aquí para abrir en modo HTTPS seguro (Puerto 8443) y usar tu micrófono en vivo.</a>
                </div>
            </div>

            <!-- Telemetría de Sensores BLE -->
            <div class="panel-card">
                <div class="panel-title">
                    <span id="telemetry-title-text">TELEMETRÍA DE SENSORES BLE</span>
                    <span id="telemetry-port-label" style="color: var(--green)">PUERTO 3</span>
                </div>
                <div class="sensor-grid" style="grid-template-columns: 1fr;">
                    <div class="sensor-box">
                        <span class="sensor-label" id="sensor-ultra-label">ULTRASONIDOS (FRONTAL)</span>
                        <span class="sensor-val" id="sidebar-dist">-- cm</span>
                        <span class="sensor-status" id="sidebar-ultra-status">MONITORIZANDO</span>
                    </div>
                </div>
                <div class="toggle-switch-row">
                    <div>
                        <div id="prox-title-text" style="font-family: 'Rajdhani', sans-serif; font-size: 15px; font-weight: 700; letter-spacing: 1px;">ALERTA DE PROXIMIDAD (≤3 cm)</div>
                        <div id="prox-sub-text" style="font-size: 11px; color: var(--text-dim);">Freno automático + alarma visual</div>
                    </div>
                    <button class="switch-btn" id="btn-toggle-prox" onclick="toggleProximityMode()">DESACTIVADA</button>
                </div>
            </div>

            <!-- Cámara y Grabación -->
            <div class="panel-card">
                <div class="panel-title">
                    <span id="rec-title-text">CÁMARA Y GRABACIÓN</span>
                    <span id="cam-quality-status" style="font-size: 11px; color: var(--cyan); font-family: 'JetBrains Mono', monospace;">480p • 25 FPS</span>
                </div>

                <div class="quality-selector-row" style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; padding: 6px 8px; background: rgba(0,0,0,0.3); border-radius: 6px; border: 1px solid rgba(255,255,255,0.06);">
                    <span id="quality-label-text" style="font-size: 11px; font-weight: 700; color: var(--text-dim); letter-spacing: 0.5px;">CALIDAD VÍDEO:</span>
                    <div style="display: flex; gap: 4px;">
                        <button class="preset-btn" id="btn-q-low" onclick="setCameraQuality('low')" style="padding: 4px 8px; font-size: 10px;">BAJA (360p)</button>
                        <button class="preset-btn active" id="btn-q-med" onclick="setCameraQuality('med')" style="padding: 4px 8px; font-size: 10px;">MEDIA (480p)</button>
                        <button class="preset-btn" id="btn-q-high" onclick="setCameraQuality('high')" style="padding: 4px 8px; font-size: 10px;">ALTA (HQ)</button>
                    </div>
                </div>

                <div class="rec-row">
                    <button class="rec-btn" id="btn-record" onclick="toggleRecording()">
                        <span id="rec-icon">⏺</span>
                        <span id="rec-text">GRABAR VÍDEO</span>
                    </button>
                    <span class="rec-time" id="rec-timer">00:00</span>
                </div>
                <div id="rec-download-box" style="display: none; margin-top: 4px; padding: 8px 12px; background: rgba(0, 240, 255, 0.08); border-radius: 6px; border: 1px solid rgba(0, 240, 255, 0.3); font-size: 11px; font-family: 'JetBrains Mono', monospace;">
                    <span id="rec-ready-lbl" style="color: var(--green);">✓ Vídeo listo:</span>
                    <a id="rec-download-link" href="#" download style="color: var(--cyan); text-decoration: underline; margin-left: 4px; font-weight: 700;">Descargar Vídeo</a>
                    <span id="rec-size-info" style="color: var(--text-dim); margin-left: 4px;"></span>
                </div>
            </div>

            <!-- Potencia de Motores -->
            <div class="panel-card">
                <div class="panel-title">
                    <span id="power-title-text">POTENCIA DE MOTORES</span>
                    <span id="power-range-label" style="font-family: 'JetBrains Mono'; color: var(--cyan)">MÍN 200 - MÁX 255</span>
                </div>
                <div class="speed-readout">
                    <span class="speed-number" id="speed-display">200</span>
                    <span class="speed-unit" id="speed-unit-text">VALOR PWM</span>
                </div>
                <div class="speed-slider-wrap">
                    <input type="range" id="speed-slider" min="200" max="255" value="200" step="1">
                </div>
                <div class="preset-row">
                    <button class="preset-btn active" id="p-min" onclick="setSpeed(200)">200 (MIN)</button>
                    <button class="preset-btn" id="p-mid" onclick="setSpeed(225)">225 (MED)</button>
                    <button class="preset-btn" id="p-max" onclick="setSpeed(255)">255 (MAX)</button>
                </div>
            </div>

            <!-- Audio Micrófono USB -->
            <div class="panel-card">
                <div class="panel-title">
                    <span id="mic-title-text">ESCUCHAR AL ROBOT (MIC USB)</span>
                    <span id="mic-label" style="font-size: 11px; color: var(--green)">WIENER DSP + AGC</span>
                </div>
                <div class="audio-bar-row">
                    <div class="vu-meter"><div class="vu-fill" id="vu-fill"></div></div>
                    <button class="audio-btn" id="audio-toggle" onclick="toggleAudio()">
                        <span id="audio-btn-icon">🔇</span>
                        <span id="audio-btn-text">ESCUCHAR</span>
                    </button>
                </div>
                <div style="display: flex; flex-direction: column; gap: 4px; margin-top: 2px;">
                    <div style="display: flex; justify-content: space-between; font-size: 11px; font-family: 'JetBrains Mono', monospace; color: var(--text-dim);">
                        <span id="vol-display-label">VOLUMEN ESCUCHA</span>
                        <span id="vol-display">75%</span>
                    </div>
                    <input type="range" id="audio-volume" min="0" max="1.5" step="0.05" value="0.75" oninput="updateAudioVolume(this.value)">
                </div>
            </div>

            <!-- Controles Táctiles -->
            <div class="panel-card">
                <div class="panel-title">
                    <span id="touch-title-text">MANIOBRA TÁCTIL / WASD</span>
                </div>
                <div class="dpad-grid">
                    <button class="btn-ctrl" id="btn-wa">↖</button>
                    <button class="btn-ctrl" id="btn-w">W</button>
                    <button class="btn-ctrl" id="btn-wd">↗</button>
                    <button class="btn-ctrl" id="btn-a">A</button>
                    <button class="btn-ctrl" id="btn-stop" style="color: var(--red)">■</button>
                    <button class="btn-ctrl" id="btn-d">D</button>
                    <button class="btn-ctrl" id="btn-sa">↙</button>
                    <button class="btn-ctrl" id="btn-s">S</button>
                    <button class="btn-ctrl" id="btn-sd">↘</button>
                </div>
            </div>

            <!-- Atajos de Teclado -->
            <div class="panel-card hotkeys-card">
                <div><span class="key-badge">W</span> <span class="key-badge">A</span> <span class="key-badge">S</span> <span class="key-badge">D</span> <span id="hk-wasd-text">Conducir / Girar</span></div>
                <div><span class="key-badge">T</span> <span id="hk-t-text">Activar / Parar Walkie-Talkie</span></div>
                <div><span class="key-badge">G</span> <span id="hk-g-text">Alternar Modo Autónomo / Manual</span></div>
                <div><span class="key-badge">V</span> <span id="hk-v-text">Activar / Pausar Transcripción IA</span></div>
                <div><span class="key-badge">L</span> <span id="hk-l-text">Cambiar Idioma (Español / English)</span></div>
                <div><span class="key-badge">C</span> <span id="hk-c-text">Cambiar Calidad Cámara (Baja/Media/Alta)</span></div>
                <div><span class="key-badge">F</span> <span id="hk-f-text">Pantalla Completa (Fullscreen)</span></div>
                <div><span class="key-badge">R</span> <span id="hk-r-text">Iniciar / Detener Grabación de Vídeo</span></div>
                <div><span class="key-badge">U</span> <span id="hk-u-text">Activar / Desactivar Freno Proximidad (3cm)</span></div>
                <div><span class="key-badge">1</span> <span class="key-badge">2</span> <span class="key-badge">3</span> <span id="hk-speeds-text">Velocidad directa (200 / 225 / 255)</span></div>
                <div><span class="key-badge">M</span> <span id="hk-m-text">Escuchar / Silenciar Micrófono del Robot</span></div>
                <div><span class="key-badge">ESPACIO</span> <span id="hk-space-text">Freno de emergencia</span></div>
            </div>

        </div>
    </main>

    <script>
        const I18N = {
            es: {
                ble_off: "BLUETOOTH OFF",
                ble_connected: "CONECTADO BLE",
                ble_searching: "BUSCANDO BLE...",
                latency_lbl: "LATENCIA:",
                hud_cmd_prefix: "MODO: ",
                hud_dist_prefix: "DISTANCIA: ",
                hud_live_speaker: "📢 ALTAVOZ EN VIVO",
                hud_mic_muted: "MIC: SILENCIADO",
                hud_mic_active: "MIC: ACTIVO",
                hud_fullscreen: "⛶ FULLSCREEN",
                stt_title: "🧠 TRANSCRIPCIÓN IA EN VIVO (WHISPER)",
                stt_listening: "ESCUCHANDO",
                stt_processing: "TRANSCRIBIENDO...",
                stt_paused: "PAUSADA",
                stt_unavailable: "NO DISPONIBLE",
                stt_btn_on: "ACTIVADA (V)",
                stt_btn_off: "PAUSADA (V)",
                stt_clear: "LIMPIAR",
                stt_model_base: "BASE HQ",
                stt_model_tiny: "TINY RÁPIDO",
                stt_empty: "Esperando voz por el micrófono del robot...",
                speaker_title: "📢 ALTAVOZ DEL ROBOT (PIPER / VOZ)",
                speaker_ready: "LISTO",
                speaker_speaking: "HABLANDO...",
                voice_label: "VOZ PIPER:",
                voice_chip_es: "Sharvard (ES)",
                voice_chip_en: "Lessac (EN)",
                tts_placeholder: "Escribe qué dirá Darwin y pulsa Enter...",
                tts_btn: "HABLAR",
                qp_1: "¡Hola!",
                qp_2: "Cuidado",
                qp_3: "Alerta",
                qp_4: "Adiós",
                qp_phrase_1: "Hola, soy Darwin Robot",
                qp_phrase_2: "Cuidado, voy a pasar",
                qp_phrase_3: "Alerta, obstáculo detectado",
                qp_phrase_4: "Hasta luego",
                talk_btn_off: "ACTIVAR WALKIE-TALKIE (TECLA T)",
                talk_btn_on: "🔴 TRANSMITIENDO EN VIVO (TECLA T)",
                https_p1: "⚠️ Tu navegador bloquea el micrófono en conexiones HTTP. ",
                https_link: "Pulsa aquí para abrir en modo HTTPS seguro (Puerto 8443) y usar tu micrófono en vivo.",
                telemetry_title: "TELEMETRÍA DE SENSORES BLE",
                sensor_ultra: "ULTRASONIDOS (FRONTAL)",
                prox_title: "ALERTA DE PROXIMIDAD (≤3 cm)",
                prox_sub: "Freno automático + alarma visual",
                btn_prox_on: "ACTIVADA",
                btn_prox_off: "DESACTIVADA",
                status_guarding: "MONITORIZANDO (≤3 cm)",
                status_collision: "⚠️ FRENO / COLISIÓN (≤3 cm)",
                status_alert_off: "ALERTA INACTIVA",
                prox_banner: "⚠️ ALERTA DE PROXIMIDAD: OBSTÁCULO A ≤ 3 CM ⚠️",
                rec_title: "CÁMARA Y GRABACIÓN",
                quality_lbl: "CALIDAD VÍDEO:",
                q_low: "BAJA (360p)",
                q_med: "MEDIA (480p)",
                q_high: "ALTA (HQ)",
                q_status_low: "360p • 18 FPS",
                q_status_med: "480p • 25 FPS",
                q_status_high: "HQ • 30 FPS",
                rec_btn_start: "GRABAR VÍDEO",
                rec_btn_stop: "DETENER GRABACIÓN",
                rec_ready: "✓ Vídeo listo:",
                rec_download: "Descargar Vídeo",
                power_title: "POTENCIA DE MOTORES",
                power_range: "MÍN 200 - MÁX 255",
                power_unit: "VALOR PWM",
                mic_title: "ESCUCHAR AL ROBOT (MIC USB)",
                mic_denoiser: "WIENER DSP + AGC",
                mic_btn_listen: "ESCUCHAR",
                mic_btn_live: "SILENCIAR",
                vol_label: "VOLUMEN ESCUCHA",
                touch_title: "MANIOBRA TÁCTIL / WASD",
                hk_wasd: "Conducir / Girar",
                hk_t: "Activar / Parar Walkie-Talkie",
                hk_g: "Alternar Modo Autónomo / Manual",
                hk_v: "Activar / Pausar Transcripción IA",
                hk_l: "Cambiar Idioma (Español / English)",
                hk_c: "Cambiar Calidad Cámara (Baja/Media/Alta)",
                hk_f: "Pantalla Completa (Fullscreen)",
                hk_r: "Iniciar / Detener Grabación de Vídeo",
                hk_u: "Activar / Desactivar Freno Proximidad (3cm)",
                hk_speeds: "Velocidad directa (200 / 225 / 255)",
                hk_m: "Escuchar / Silenciar Micrófono del Robot",
                hk_space: "Freno de emergencia",
                ai_title: "🤖 DARWIN IA HÍBRIDA (GEMINI + GEMMA LOCAL)",
                ai_mode_manual: "MANUAL",
                ai_mode_assistant: "ASISTENTE",
                ai_mode_autonomous: "AUTÓNOMO (G)",
                ai_route_hybrid: "HÍBRIDO",
                ai_route_gemini: "GEMINI",
                ai_route_local: "LOCAL",
                ai_listen_wakeword: "OÍDO: \"DARWIN\"",
                ai_listen_all: "OÍDO: TODO",
                ai_listen_off: "OÍDO: OFF",
                ai_analyze: "👁️ VER AHORA",
                ai_clear: "LIMPIAR",
                ai_goal_btn: "MISIÓN",
                ai_goal_ph: "Objetivo autónomo (ej: explora y saluda si ves a alguien)...",
                ai_chat_ph: "Pregunta o da una orden inteligente a Darwin...",
                ai_send: "ENVIAR",
                ai_empty: "Habla diciendo \"Darwin...\" o escribe abajo para interactuar con el asistente multimodal.",
                ai_pill_manual: "MANUAL",
                ai_pill_assistant: "ASISTENTE IA",
                ai_pill_autonomous: "AUTÓNOMO ACTIVO",
                ai_pill_thinking: "PENSANDO...",
                aiq_1: "👁️ ¿Qué ves?",
                aiq_p1: "¿Qué ves delante de ti ahora mismo?",
                aiq_2: "🚀 Explora solo",
                aiq_3: "🤖 Preséntate",
                aiq_p3: "Preséntate brevemente y dime tu distancia frontal",
                aiq_4: "🛑 Parar IA"
            },
            en: {
                ble_off: "BLUETOOTH OFF",
                ble_connected: "BLE CONNECTED",
                ble_searching: "SEARCHING BLE...",
                latency_lbl: "LATENCY:",
                hud_cmd_prefix: "MODE: ",
                hud_dist_prefix: "DISTANCE: ",
                hud_live_speaker: "📢 LIVE ROBOT SPEAKER",
                hud_mic_muted: "MIC: MUTED",
                hud_mic_active: "MIC: ACTIVE",
                hud_fullscreen: "⛶ FULLSCREEN",
                stt_title: "🧠 LIVE AI TRANSCRIPTION (WHISPER)",
                stt_listening: "LISTENING",
                stt_processing: "TRANSCRIBING...",
                stt_paused: "PAUSED",
                stt_unavailable: "UNAVAILABLE",
                stt_btn_on: "ENABLED (V)",
                stt_btn_off: "PAUSED (V)",
                stt_clear: "CLEAR",
                stt_model_base: "BASE HQ",
                stt_model_tiny: "TINY FAST",
                stt_empty: "Waiting for speech on the robot microphone...",
                speaker_title: "📢 ROBOT SPEAKER (PIPER / VOICE)",
                speaker_ready: "READY",
                speaker_speaking: "SPEAKING...",
                voice_label: "PIPER VOICE:",
                voice_chip_es: "Sharvard (ES)",
                voice_chip_en: "Lessac (EN)",
                tts_placeholder: "Type what Darwin should say and hit Enter...",
                tts_btn: "SPEAK",
                qp_1: "Hello!",
                qp_2: "Watch out",
                qp_3: "Alert",
                qp_4: "Goodbye",
                qp_phrase_1: "Hello, I am Darwin Robot",
                qp_phrase_2: "Watch out, coming through",
                qp_phrase_3: "Alert, obstacle detected",
                qp_phrase_4: "Goodbye, see you later",
                talk_btn_off: "ACTIVATE WALKIE-TALKIE (KEY T)",
                talk_btn_on: "🔴 TRANSMITTING LIVE (KEY T)",
                https_p1: "⚠️ Your browser blocks microphone access on HTTP. ",
                https_link: "Click here to open over secure HTTPS (Port 8443) to use live mic.",
                telemetry_title: "BLE SENSOR TELEMETRY",
                sensor_ultra: "ULTRASONIC (FRONT)",
                prox_title: "PROXIMITY ALERT (≤3 cm)",
                prox_sub: "Auto-brake + visual alarm",
                btn_prox_on: "ENABLED",
                btn_prox_off: "DISABLED",
                status_guarding: "GUARDING (≤3 cm)",
                status_collision: "⚠️ BRAKE / COLLISION (≤3 cm)",
                status_alert_off: "ALERT OFF",
                prox_banner: "⚠️ PROXIMITY ALERT: OBSTACLE AT ≤ 3 CM ⚠️",
                rec_title: "CAMERA & RECORDING",
                quality_lbl: "VIDEO QUALITY:",
                q_low: "LOW (360p)",
                q_med: "MED (480p)",
                q_high: "HIGH (HQ)",
                q_status_low: "360p • 18 FPS",
                q_status_med: "480p • 25 FPS",
                q_status_high: "HQ • 30 FPS",
                rec_btn_start: "RECORD VIDEO",
                rec_btn_stop: "STOP RECORDING",
                rec_ready: "✓ Video ready:",
                rec_download: "Download Video",
                power_title: "MOTOR POWER",
                power_range: "MIN 200 - MAX 255",
                power_unit: "PWM VALUE",
                mic_title: "LISTEN TO ROBOT (USB MIC)",
                mic_denoiser: "WIENER DSP + AGC",
                mic_btn_listen: "LISTEN",
                mic_btn_live: "MUTE",
                vol_label: "LISTENING VOLUME",
                touch_title: "TOUCH DPAD / WASD",
                hk_wasd: "Drive / Steer",
                hk_t: "Toggle Walkie-Talkie",
                hk_g: "Toggle Autonomous / Manual Mode",
                hk_v: "Toggle AI Transcription",
                hk_l: "Switch Language (Español / English)",
                hk_c: "Cycle Camera Quality (Low/Med/High)",
                hk_f: "Toggle Fullscreen",
                hk_r: "Start / Stop Video Recording",
                hk_u: "Toggle Proximity Brake (3cm)",
                hk_speeds: "Direct speeds (200 / 225 / 255)",
                hk_m: "Listen / Mute Robot Microphone",
                hk_space: "Emergency brake",
                ai_title: "🤖 DARWIN HYBRID AI (GEMINI + LOCAL GEMMA)",
                ai_mode_manual: "MANUAL",
                ai_mode_assistant: "ASSISTANT",
                ai_mode_autonomous: "AUTONOMOUS (G)",
                ai_route_hybrid: "HYBRID",
                ai_route_gemini: "GEMINI",
                ai_route_local: "LOCAL",
                ai_listen_wakeword: "EARS: \"DARWIN\"",
                ai_listen_all: "EARS: ALL",
                ai_listen_off: "EARS: OFF",
                ai_analyze: "👁️ ANALYZE NOW",
                ai_clear: "CLEAR",
                ai_goal_btn: "GOAL",
                ai_goal_ph: "Autonomous goal (e.g., explore room and greet anyone you see)...",
                ai_chat_ph: "Ask Darwin or give an intelligent mission...",
                ai_send: "SEND",
                ai_empty: "Say \"Darwin...\" out loud or type below to talk with the multimodal assistant.",
                ai_pill_manual: "MANUAL",
                ai_pill_assistant: "AI ASSISTANT",
                ai_pill_autonomous: "AUTONOMOUS ON",
                ai_pill_thinking: "THINKING...",
                aiq_1: "👁️ What do you see?",
                aiq_p1: "What do you see in front of you right now?",
                aiq_2: "🚀 Explore",
                aiq_3: "🤖 Introduce",
                aiq_p3: "Introduce yourself briefly and tell me your front distance",
                aiq_4: "🛑 Stop AI"
            }
        };

        let currentLanguage = 'es';
        let lastTelemetryData = null;
        let sttState = { available: false, enabled: false, processing: false, model: 'base' };
        let aiState = { mode: 'manual', route: 'hybrid', profile: 'fast', listen_policy: 'wakeword', thinking: false, goal: '', gemini: {}, local_llm: {} };
        let subtitleTimer = null;

        function setLanguage(lang) {
            if (!I18N[lang]) return;
            currentLanguage = lang;
            const t = I18N[lang];

            document.getElementById('lang-flag').innerText = (lang === 'es') ? '🇪🇸' : '🇬🇧';
            document.getElementById('lang-label').innerText = (lang === 'es') ? 'ESPAÑOL' : 'ENGLISH';

            document.getElementById('voice-chip-es').classList.toggle('active', lang === 'es');
            document.getElementById('voice-chip-en').classList.toggle('active', lang === 'en');
            document.getElementById('voice-selector-label').innerText = t.voice_label;
            document.getElementById('voice-chip-es-label').innerText = t.voice_chip_es;
            document.getElementById('voice-chip-en-label').innerText = t.voice_chip_en;

            document.getElementById('lbl-latency').innerText = t.latency_lbl;
            document.getElementById('hud-fs-btn').innerText = t.hud_fullscreen;

            document.getElementById('stt-title-text').innerText = t.stt_title;
            document.getElementById('btn-stt-clear').innerText = t.stt_clear;
            document.getElementById('btn-stt-base').innerText = t.stt_model_base;
            document.getElementById('btn-stt-tiny').innerText = t.stt_model_tiny;
            const emptyEl = document.getElementById('stt-empty-text');
            if (emptyEl) emptyEl.innerText = t.stt_empty;
            renderSTTState();

            document.getElementById('speaker-title-text').innerText = t.speaker_title;
            document.getElementById('tts-input').placeholder = t.tts_placeholder;
            document.getElementById('tts-send-btn').innerText = t.tts_btn;
            document.getElementById('talk-text').innerText = isTalking ? t.talk_btn_on : t.talk_btn_off;
            document.getElementById('https-hint-p1').innerText = t.https_p1;
            document.getElementById('https-link').innerText = t.https_link;

            document.getElementById('qp-1').innerText = t.qp_1;
            document.getElementById('qp-1').onclick = () => quickTTS(t.qp_phrase_1);
            document.getElementById('qp-2').innerText = t.qp_2;
            document.getElementById('qp-2').onclick = () => quickTTS(t.qp_phrase_2);
            document.getElementById('qp-3').innerText = t.qp_3;
            document.getElementById('qp-3').onclick = () => quickTTS(t.qp_phrase_3);
            document.getElementById('qp-4').innerText = t.qp_4;
            document.getElementById('qp-4').onclick = () => quickTTS(t.qp_phrase_4);

            document.getElementById('telemetry-title-text').innerText = t.telemetry_title;
            document.getElementById('sensor-ultra-label').innerText = t.sensor_ultra;
            document.getElementById('prox-title-text').innerText = t.prox_title;
            document.getElementById('prox-sub-text').innerText = t.prox_sub;
            document.getElementById('btn-toggle-prox').innerText = proximityMode ? t.btn_prox_on : t.btn_prox_off;
            document.getElementById('proximity-banner').innerText = t.prox_banner;

            document.getElementById('rec-title-text').innerText = t.rec_title;
            document.getElementById('quality-label-text').innerText = t.quality_lbl;
            document.getElementById('btn-q-low').innerText = t.q_low;
            document.getElementById('btn-q-med').innerText = t.q_med;
            document.getElementById('btn-q-high').innerText = t.q_high;
            const qStatus = document.getElementById('cam-quality-status');
            if (qStatus) qStatus.innerText = t[`q_status_${currentCamQuality}`];
            document.getElementById('rec-text').innerText = isRecording ? t.rec_btn_stop : t.rec_btn_start;
            document.getElementById('rec-ready-lbl').innerText = t.rec_ready;
            document.getElementById('rec-download-link').innerText = t.rec_download;

            document.getElementById('power-title-text').innerText = t.power_title;
            document.getElementById('power-range-label').innerText = t.power_range;
            document.getElementById('speed-unit-text').innerText = t.power_unit;

            document.getElementById('mic-title-text').innerText = t.mic_title;
            document.getElementById('mic-label').innerText = t.mic_denoiser;
            document.getElementById('audio-btn-text').innerText = isAudioLive ? t.mic_btn_live : t.mic_btn_listen;
            document.getElementById('vol-display-label').innerText = t.vol_label;

            document.getElementById('touch-title-text').innerText = t.touch_title;
            document.getElementById('hk-wasd-text').innerText = t.hk_wasd;
            document.getElementById('hk-t-text').innerText = t.hk_t;
            document.getElementById('hk-g-text').innerText = t.hk_g;
            document.getElementById('hk-v-text').innerText = t.hk_v;
            document.getElementById('hk-l-text').innerText = t.hk_l;
            document.getElementById('hk-c-text').innerText = t.hk_c;
            document.getElementById('hk-f-text').innerText = t.hk_f;
            document.getElementById('hk-r-text').innerText = t.hk_r;
            document.getElementById('hk-u-text').innerText = t.hk_u;
            document.getElementById('hk-speeds-text').innerText = t.hk_speeds;
            document.getElementById('hk-m-text').innerText = t.hk_m;
            document.getElementById('hk-space-text').innerText = t.hk_space;

            document.getElementById('ai-title-text').innerText = t.ai_title;
            document.getElementById('btn-mode-manual').innerText = t.ai_mode_manual;
            document.getElementById('btn-mode-assistant').innerText = t.ai_mode_assistant;
            document.getElementById('btn-mode-autonomous').innerText = t.ai_mode_autonomous;
            document.getElementById('btn-route-hybrid').innerText = t.ai_route_hybrid;
            document.getElementById('btn-route-gemini').innerText = t.ai_route_gemini;
            document.getElementById('btn-route-local').innerText = t.ai_route_local;
            document.getElementById('btn-ai-analyze').innerText = t.ai_analyze;
            document.getElementById('btn-ai-clear').innerText = t.ai_clear;
            document.getElementById('btn-ai-goal').innerText = t.ai_goal_btn;
            document.getElementById('ai-goal-input').placeholder = t.ai_goal_ph;
            document.getElementById('ai-chat-input').placeholder = t.ai_chat_ph;
            document.getElementById('ai-send-btn').innerText = t.ai_send;
            const aiEmpty = document.getElementById('ai-empty-text');
            if (aiEmpty) aiEmpty.innerText = t.ai_empty;
            document.getElementById('aiq-1').innerText = t.aiq_1;
            document.getElementById('aiq-1').onclick = () => sendAIChat(t.aiq_p1);
            document.getElementById('aiq-2').innerText = t.aiq_2;
            document.getElementById('aiq-3').innerText = t.aiq_3;
            document.getElementById('aiq-3').onclick = () => sendAIChat(t.aiq_p3);
            document.getElementById('aiq-4').innerText = t.aiq_4;
            renderAIState();

            fetch('/set_language', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ lang: lang })
            }).catch(() => {});

            if (lastTelemetryData) updateTelemetry(lastTelemetryData);
        }

        function toggleLanguage() {
            setLanguage(currentLanguage === 'es' ? 'en' : 'es');
        }

        let ws = null;
        let currentSpeed = 200;
        const activeKeys = {};
        let currentCommand = 'stop';

        let proximityMode = false;
        let isRecording = false;
        let recStartTime = 0;
        let recTimerInterval = null;
        let audioCtxAlert = null;
        let lastAlertBeep = 0;
        let currentCamQuality = 'med';

        function setCameraQuality(q) {
            if (!['low', 'med', 'high'].includes(q)) return;
            currentCamQuality = q;
            localStorage.setItem('mbot_cam_quality', q);

            ['low', 'med', 'high'].forEach(k => {
                const hudBtn = document.getElementById(`hud-q-${k}`);
                if (hudBtn) hudBtn.classList.toggle('active', k === q);
                const sideBtn = document.getElementById(`btn-q-${k}`);
                if (sideBtn) sideBtn.classList.toggle('active', k === q);
            });

            const statusEl = document.getElementById('cam-quality-status');
            const t = I18N[currentLanguage] || I18N.es;
            if (statusEl) statusEl.innerText = t[`q_status_${q}`] || q.toUpperCase();

            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'set_camera_quality', quality: q }));
            } else {
                fetch('/camera_quality', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ quality: q })
                }).catch(() => {});
            }
        }

        function cycleCameraQuality() {
            const nextMap = { low: 'med', med: 'high', high: 'low' };
            setCameraQuality(nextMap[currentCamQuality] || 'med');
        }

        let isTalking = false;
        let talkStream = null;
        let talkAudioCtx = null;
        let talkWs = null;
        let talkProcessor = null;

        function isTypingInInput() {
            const el = document.activeElement;
            if (!el) return false;
            const tag = el.tagName ? el.tagName.toLowerCase() : '';
            return (tag === 'input' && el.type === 'text') || tag === 'textarea' || el.isContentEditable;
        }

        // =====================================================================
        // TRANSCRIPCIÓN IA EN VIVO (WHISPER.CPP)
        // =====================================================================
        function renderSTTState() {
            const t = I18N[currentLanguage] || I18N.es;
            const pill = document.getElementById('stt-status-pill');
            const btn = document.getElementById('btn-toggle-stt');
            const bBase = document.getElementById('btn-stt-base');
            const bTiny = document.getElementById('btn-stt-tiny');

            if (!sttState.available) {
                pill.className = 'stt-pill';
                pill.innerText = t.stt_unavailable;
                btn.classList.remove('active');
                btn.innerText = t.stt_btn_off;
            } else if (!sttState.enabled) {
                pill.className = 'stt-pill';
                pill.innerText = t.stt_paused;
                btn.classList.remove('active');
                btn.innerText = t.stt_btn_off;
            } else if (sttState.processing) {
                pill.className = 'stt-pill processing';
                pill.innerText = t.stt_processing;
                btn.classList.add('active');
                btn.innerText = t.stt_btn_on;
            } else {
                pill.className = 'stt-pill listening';
                pill.innerText = t.stt_listening;
                btn.classList.add('active');
                btn.innerText = t.stt_btn_on;
            }

            if (bBase) bBase.classList.toggle('active', sttState.model === 'base');
            if (bTiny) bTiny.classList.toggle('active', sttState.model === 'tiny');
        }

        function appendSTTEntry(entry, showHud) {
            const logEl = document.getElementById('stt-log');
            if (!logEl || !entry || !entry.text) return;
            const emptyEl = document.getElementById('stt-empty-text');
            if (emptyEl) emptyEl.remove();

            const row = document.createElement('div');
            row.className = 'stt-entry';

            const meta = document.createElement('span');
            meta.className = 'stt-meta';
            meta.innerText = `[${entry.ts}] ${(entry.lang || 'es').toUpperCase()} • ${entry.latency_ms}ms`;

            const txt = document.createElement('span');
            txt.className = 'stt-line-text';
            txt.innerText = entry.text;

            row.appendChild(meta);
            row.appendChild(txt);
            logEl.appendChild(row);
            while (logEl.children.length > 40) {
                logEl.removeChild(logEl.firstChild);
            }
            logEl.scrollTop = logEl.scrollHeight;

            if (showHud) {
                const sub = document.getElementById('hud-subtitle');
                if (sub) {
                    sub.innerText = `🎙️ ${entry.text}`;
                    sub.style.display = 'block';
                    if (subtitleTimer) clearTimeout(subtitleTimer);
                    subtitleTimer = setTimeout(() => { sub.style.display = 'none'; }, 6000);
                }
            }
        }

        function toggleSTT() {
            const next = !sttState.enabled;
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'toggle_stt', enabled: next }));
            } else {
                fetch('/stt/toggle', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ enabled: next })
                }).catch(() => {});
            }
        }

        function setSTTModel(model) {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'set_stt_model', model: model }));
            } else {
                fetch('/stt/model', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ model: model })
                }).catch(() => {});
            }
        }

        function clearSTT() {
            const logEl = document.getElementById('stt-log');
            const t = I18N[currentLanguage] || I18N.es;
            if (logEl) {
                logEl.innerHTML = '';
                const empty = document.createElement('div');
                empty.className = 'stt-empty';
                empty.id = 'stt-empty-text';
                empty.innerText = t.stt_empty;
                logEl.appendChild(empty);
            }
            const sub = document.getElementById('hud-subtitle');
            if (sub) sub.style.display = 'none';
            fetch('/stt/clear', { method: 'POST' }).catch(() => {});
        }

        // =====================================================================
        // CEREBRO HÍBRIDO DARWIN (GEMINI CLOUD + GEMMA LOCAL + AUTÓNOMO)
        // =====================================================================
        function renderAIState() {
            const t = I18N[currentLanguage] || I18N.es;
            const pill = document.getElementById('ai-status-pill');
            const hudAi = document.getElementById('hud-ai-badge');
            if (pill) {
                if (aiState.thinking) {
                    pill.className = 'ai-pill thinking';
                    pill.innerText = t.ai_pill_thinking;
                } else if (aiState.mode === 'autonomous') {
                    pill.className = 'ai-pill autonomous';
                    pill.innerText = t.ai_pill_autonomous;
                } else if (aiState.mode === 'assistant') {
                    pill.className = 'ai-pill assistant';
                    pill.innerText = t.ai_pill_assistant;
                } else {
                    pill.className = 'ai-pill';
                    pill.innerText = t.ai_pill_manual;
                }
            }
            if (hudAi) {
                if (aiState.mode === 'autonomous' || aiState.thinking) {
                    hudAi.style.display = 'block';
                    hudAi.innerText = aiState.thinking ? 'IA: PENSANDO...' : 'IA: AUTÓNOMO';
                    hudAi.style.borderColor = aiState.thinking ? 'var(--amber)' : 'var(--green)';
                    hudAi.style.color = aiState.thinking ? 'var(--amber)' : 'var(--green)';
                } else {
                    hudAi.style.display = 'none';
                }
            }

            ['manual', 'assistant', 'autonomous'].forEach(m => {
                const b = document.getElementById(`btn-mode-${m}`);
                if (b) b.classList.toggle('active', aiState.mode === m);
            });
            ['hybrid', 'gemini', 'local'].forEach(r => {
                const b = document.getElementById(`btn-route-${r}`);
                if (b) b.classList.toggle('active', aiState.route === r);
            });
            ['fast', 'smart'].forEach(p => {
                const b = document.getElementById(`btn-prof-${p}`);
                if (b) b.classList.toggle('active', aiState.profile === p);
            });

            const listenBtn = document.getElementById('btn-ai-listen');
            if (listenBtn) {
                const lp = aiState.listen_policy || 'wakeword';
                listenBtn.innerText = t[`ai_listen_${lp}`] || lp.toUpperCase();
                listenBtn.classList.toggle('active', lp !== 'off');
            }

            const engEl = document.getElementById('ai-engine-status');
            if (engEl && aiState.gemini) {
                const g = aiState.gemini;
                const cd = g.cooldowns && Object.keys(g.cooldowns).length ? ' (cooldown)' : '';
                engEl.innerText = g.configured
                    ? `Gemini: ${g.rpm || 0}/${g.max_rpm || 12} RPM · Hoy: ${g.rpd || 0}${cd}`
                    : 'Gemini: SIN API KEY';
            }
            const locEl = document.getElementById('ai-local-status');
            if (locEl && aiState.local_llm) {
                const l = aiState.local_llm;
                locEl.innerText = l.ready ? 'Gemma 3 Local: LISTO' : (l.available ? 'Gemma 3 Local: CARGANDO...' : 'Gemma 3 Local: OFF');
                locEl.style.color = l.ready ? 'var(--green)' : 'var(--text-dim)';
            }
            const goalIn = document.getElementById('ai-goal-input');
            if (goalIn && document.activeElement !== goalIn && aiState.goal) {
                goalIn.value = aiState.goal;
            }
        }

        function appendAIEntry(entry) {
            const logEl = document.getElementById('ai-log');
            if (!logEl || !entry || !entry.text) return;
            const emptyEl = document.getElementById('ai-empty-text');
            if (emptyEl) emptyEl.remove();

            const card = document.createElement('div');
            const roleCls = (entry.role === 'user' || entry.role === 'thought') ? entry.role : 'darwin';
            card.className = `ai-entry ${roleCls}`;

            const head = document.createElement('div');
            head.className = 'ai-entry-head';
            const who = entry.role === 'user' ? 'TÚ' : (entry.role === 'thought' ? 'VISIÓN / SENSOR' : 'DARWIN');
            const lat = entry.latency_ms ? ` · ${entry.latency_ms}ms` : '';
            head.innerText = `${who} · ${(entry.engine || '').toUpperCase()}${lat} · ${entry.ts || ''}`;

            const body = document.createElement('div');
            body.className = 'ai-msg-text';
            body.innerText = entry.text;

            card.appendChild(head);
            card.appendChild(body);
            if (entry.thought && entry.role === 'darwin') {
                const th = document.createElement('div');
                th.style.fontSize = '10px';
                th.style.color = 'var(--text-dim)';
                th.innerText = `💭 ${entry.thought}`;
                card.appendChild(th);
            }
            if (entry.actions) {
                const act = document.createElement('div');
                act.className = 'ai-actions-tag';
                act.innerText = `⚡ ${entry.actions}`;
                card.appendChild(act);
            }

            logEl.appendChild(card);
            while (logEl.children.length > 40) logEl.removeChild(logEl.firstChild);
            logEl.scrollTop = logEl.scrollHeight;
        }

        function setAIMode(mode) {
            fetch('/ai/mode', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ mode: mode })
            }).catch(() => {});
        }

        function toggleAutonomousMode() {
            setAIMode(aiState.mode === 'autonomous' ? 'manual' : 'autonomous');
        }

        function emergencyStopAI() {
            sendCommand('stop', currentSpeed);
            setAIMode('manual');
        }

        function setAIRoute(route) {
            fetch('/ai/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ route: route })
            }).catch(() => {});
        }

        function setAIProfile(profile) {
            fetch('/ai/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ profile: profile })
            }).catch(() => {});
        }

        function cycleListenPolicy() {
            const order = ['wakeword', 'all', 'off'];
            const idx = order.indexOf(aiState.listen_policy || 'wakeword');
            const next = order[(idx + 1) % order.length];
            fetch('/ai/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ listen_policy: next })
            }).catch(() => {});
        }

        function setAIGoal() {
            const input = document.getElementById('ai-goal-input');
            const g = input ? input.value.trim() : '';
            if (!g) return;
            fetch('/ai/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ goal: g })
            }).then(() => { if (input) input.blur(); }).catch(() => {});
        }

        function handleGoalKey(ev) {
            ev.stopPropagation();
            if (ev.key === 'Enter') { ev.preventDefault(); setAIGoal(); }
            else if (ev.key === 'Escape') ev.target.blur();
        }

        function handleAIChatKey(ev) {
            ev.stopPropagation();
            if (ev.key === 'Enter') { ev.preventDefault(); sendAIChat(); }
            else if (ev.key === 'Escape') ev.target.blur();
        }

        function sendAIChat(customText) {
            const input = document.getElementById('ai-chat-input');
            const text = (typeof customText === 'string') ? customText.trim() : (input ? input.value.trim() : '');
            if (!text) return;
            if (typeof customText !== 'string' && input) {
                input.value = '';
                input.blur();
            }
            fetch('/ai/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: text, lang: currentLanguage, vision: true })
            }).catch(() => {});
        }

        function analyzeNowAI() {
            const t = I18N[currentLanguage] || I18N.es;
            sendAIChat(t.aiq_p1 || 'Describe brevemente qué ves y si hay algún obstáculo.');
        }

        function clearAIChat() {
            const logEl = document.getElementById('ai-log');
            const t = I18N[currentLanguage] || I18N.es;
            if (logEl) {
                logEl.innerHTML = '';
                const empty = document.createElement('div');
                empty.className = 'stt-empty';
                empty.id = 'ai-empty-text';
                empty.innerText = t.ai_empty;
                logEl.appendChild(empty);
            }
            fetch('/ai/clear', { method: 'POST' }).catch(() => {});
        }

        // =====================================================================
        // WEBSOCKET TELEMETRÍA Y COMUNICACIÓN BIDIRECCIONAL
        // =====================================================================
        function connectWS() {
            const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            ws = new WebSocket(`${proto}//${window.location.host}/ws`);

            ws.onopen = () => {
                document.getElementById('ble-status-pill').innerText = (I18N[currentLanguage] || I18N.es).ble_searching;
                if (currentCamQuality) {
                    ws.send(JSON.stringify({ type: 'set_camera_quality', quality: currentCamQuality }));
                }
            };

            ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    if (data.type === 'telemetry') {
                        updateTelemetry(data);
                        if (Array.isArray(data.stt_history)) {
                            const logEl = document.getElementById('stt-log');
                            if (logEl && data.stt_history.length > 0) {
                                logEl.innerHTML = '';
                                data.stt_history.forEach(item => appendSTTEntry(item, false));
                            }
                        }
                        if (Array.isArray(data.ai_history)) {
                            const aiLogEl = document.getElementById('ai-log');
                            if (aiLogEl && data.ai_history.length > 0) {
                                aiLogEl.innerHTML = '';
                                data.ai_history.forEach(item => appendAIEntry(item));
                            }
                        }
                    } else if (data.type === 'stt') {
                        appendSTTEntry(data.entry, true);
                    } else if (data.type === 'stt_state') {
                        sttState = data.stt;
                        renderSTTState();
                    } else if (data.type === 'ai_event') {
                        appendAIEntry(data.entry);
                    } else if (data.type === 'ai_state') {
                        aiState = data.ai;
                        renderAIState();
                    }
                } catch (e) {}
            };

            ws.onclose = () => {
                const t = I18N[currentLanguage] || I18N.es;
                document.getElementById('ble-status-pill').innerText = t.ble_off;
                document.getElementById('ble-status-pill').className = 'status-pill';
                document.getElementById('ble-status-dot').className = 'brand-indicator';
                setTimeout(connectWS, 1500);
            };

            ws.onerror = () => { try { ws.close(); } catch (e) {} };
        }

        connectWS();

        setInterval(async () => {
            const t0 = Date.now();
            try {
                const res = await fetch('/status');
                if (res.ok) {
                    const data = await res.json();
                    document.getElementById('ping-val').innerText = Date.now() - t0;
                    if (!ws || ws.readyState !== WebSocket.OPEN) {
                        updateTelemetry(data);
                    }
                }
            } catch (e) {
                document.getElementById('ping-val').innerText = '--';
            }
        }, 1000);

        function updateTelemetry(data) {
            lastTelemetryData = data;
            const t = I18N[currentLanguage] || I18N.es;
            const dot = document.getElementById('ble-status-dot');
            const pill = document.getElementById('ble-status-pill');

            if (data.connected) {
                dot.className = 'brand-indicator connected';
                pill.className = 'status-pill connected';
                pill.innerText = t.ble_connected;
            } else {
                dot.className = 'brand-indicator';
                pill.className = 'status-pill';
                pill.innerText = t.ble_off;
            }

            document.getElementById('hud-mode').innerText = `${t.hud_cmd_prefix}${data.cmd.toUpperCase()}`;
            document.getElementById('hud-motor-l').innerText = `MOTOR IZQ: ${data.left_motor}`;
            document.getElementById('hud-motor-r').innerText = `MOTOR DCH: ${data.right_motor}`;

            if (data.stt) {
                sttState = data.stt;
                renderSTTState();
            }
            if (data.ai) {
                aiState = data.ai;
                renderAIState();
            }

            if (data.cam_quality && data.cam_quality !== currentCamQuality) {
                currentCamQuality = data.cam_quality;
                ['low', 'med', 'high'].forEach(k => {
                    const h = document.getElementById(`hud-q-${k}`);
                    if (h) h.classList.toggle('active', k === currentCamQuality);
                    const s = document.getElementById(`btn-q-${k}`);
                    if (s) s.classList.toggle('active', k === currentCamQuality);
                });
                const qStatus = document.getElementById('cam-quality-status');
                if (qStatus) qStatus.innerText = t[`q_status_${currentCamQuality}`];
            }

            const spkLiveHud = document.getElementById('hud-speaker-status');
            const spkStatus = document.getElementById('speaker-status');
            if (data.speaker_busy) {
                spkLiveHud.style.display = 'block';
                spkLiveHud.innerText = t.hud_live_speaker;
                spkStatus.innerText = t.speaker_speaking;
                spkStatus.style.color = 'var(--cyan)';
            } else {
                spkLiveHud.style.display = 'none';
                spkStatus.innerText = t.speaker_ready;
                spkStatus.style.color = 'var(--green)';
            }

            const dist = data.distance;
            const distStr = (dist < 400.0) ? `${dist} cm` : '-- cm';
            document.getElementById('hud-distance').innerText = `${t.hud_dist_prefix}${distStr}`;
            document.getElementById('sidebar-dist').innerText = distStr;

            proximityMode = !!data.proximity_enabled;
            const btnProx = document.getElementById('btn-toggle-prox');
            btnProx.classList.toggle('active', proximityMode);
            btnProx.innerText = proximityMode ? t.btn_prox_on : t.btn_prox_off;

            const proxBanner = document.getElementById('proximity-banner');
            if (data.proximity_alert) {
                proxBanner.style.display = 'block';
                document.getElementById('sidebar-ultra-status').innerText = t.status_collision;
                document.getElementById('sidebar-ultra-status').style.color = 'var(--red)';
                playAlertBeep();
            } else {
                proxBanner.style.display = 'none';
                document.getElementById('sidebar-ultra-status').innerText = data.proximity_enabled ? t.status_guarding : t.status_alert_off;
                document.getElementById('sidebar-ultra-status').style.color = data.proximity_enabled ? 'var(--cyan)' : 'var(--text-dim)';
            }
        }

        function playAlertBeep() {
            const now = Date.now();
            if (now - lastAlertBeep < 350) return;
            lastAlertBeep = now;
            try {
                if (!audioCtxAlert) audioCtxAlert = new (window.AudioContext || window.webkitAudioContext)();
                const osc = audioCtxAlert.createOscillator();
                const gain = audioCtxAlert.createGain();
                osc.type = 'sawtooth';
                osc.frequency.setValueAtTime(880, audioCtxAlert.currentTime);
                gain.gain.setValueAtTime(0.18, audioCtxAlert.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.01, audioCtxAlert.currentTime + 0.25);
                osc.connect(gain);
                gain.connect(audioCtxAlert.destination);
                osc.start();
                osc.stop(audioCtxAlert.currentTime + 0.25);
            } catch (e) {}
        }

        // =====================================================================
        // PIPER TTS Y WALKIE-TALKIE
        // =====================================================================
        function handleTTSKey(ev) {
            ev.stopPropagation();
            if (ev.key === 'Enter') {
                ev.preventDefault();
                sendTTS();
            } else if (ev.key === 'Escape') {
                ev.target.blur();
            }
        }

        function sendTTS() {
            const input = document.getElementById('tts-input');
            const text = input.value.trim();
            if (!text) return;

            fetch('/tts', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: text, lang: currentLanguage })
            }).then(() => {
                input.value = '';
                input.blur();
            }).catch(e => console.error("Error enviando TTS:", e));
        }

        function quickTTS(phrase) {
            fetch('/tts', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: phrase, lang: currentLanguage })
            }).catch(e => console.error("Error quick TTS:", e));
        }

        async function toggleWalkieTalkie() {
            if (isTalking) stopWalkieTalkie();
            else startWalkieTalkie();
        }

        async function startWalkieTalkie() {
            const t = I18N[currentLanguage] || I18N.es;
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                document.getElementById('https-link').href = `https://${window.location.hostname}:8443/`;
                document.getElementById('https-mic-hint').style.display = 'block';
                return;
            }

            try {
                talkStream = await navigator.mediaDevices.getUserMedia({
                    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
                });

                const AudioCtx = window.AudioContext || window.webkitAudioContext;
                try {
                    talkAudioCtx = new AudioCtx({ sampleRate: 16000 });
                } catch (e) {
                    talkAudioCtx = new AudioCtx();
                }
                if (talkAudioCtx.state === 'suspended') await talkAudioCtx.resume();

                const source = talkAudioCtx.createMediaStreamSource(talkStream);
                talkProcessor = talkAudioCtx.createScriptProcessor(2048, 1, 1);

                const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
                talkWs = new WebSocket(`${proto}//${window.location.host}/talk_feed`);
                talkWs.binaryType = 'arraybuffer';

                talkWs.onopen = () => {
                    isTalking = true;
                    document.getElementById('btn-talk').classList.add('talking');
                    document.getElementById('talk-icon').innerText = '🔴';
                    document.getElementById('talk-text').innerText = t.talk_btn_on;
                };

                talkProcessor.onaudioprocess = (e) => {
                    if (!isTalking || !talkWs || talkWs.readyState !== WebSocket.OPEN) return;
                    const inputData = e.inputBuffer.getChannelData(0);
                    const inRate = talkAudioCtx ? talkAudioCtx.sampleRate : 16000;
                    let pcm16;

                    if (inRate === 16000) {
                        pcm16 = new Int16Array(inputData.length);
                        for (let i = 0; i < inputData.length; i++) {
                            const s = Math.max(-1, Math.min(1, inputData[i]));
                            pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                        }
                    } else {
                        const ratio = inRate / 16000;
                        const outLen = Math.max(1, Math.floor(inputData.length / ratio));
                        pcm16 = new Int16Array(outLen);
                        for (let i = 0; i < outLen; i++) {
                            const srcIdx = i * ratio;
                            const idx0 = Math.floor(srcIdx);
                            const idx1 = Math.min(inputData.length - 1, idx0 + 1);
                            const frac = srcIdx - idx0;
                            const sample = inputData[idx0] * (1 - frac) + inputData[idx1] * frac;
                            const s = Math.max(-1, Math.min(1, sample));
                            pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
                        }
                    }
                    talkWs.send(pcm16.buffer);
                };

                source.connect(talkProcessor);
                talkProcessor.connect(talkAudioCtx.destination);

                talkWs.onclose = () => { if (isTalking) stopWalkieTalkie(); };
                talkWs.onerror = () => { if (isTalking) stopWalkieTalkie(); };

            } catch (err) {
                console.error("No se pudo iniciar el walkie-talkie:", err);
                document.getElementById('https-link').href = `https://${window.location.hostname}:8443/`;
                document.getElementById('https-mic-hint').style.display = 'block';
                stopWalkieTalkie();
            }
        }

        function stopWalkieTalkie() {
            isTalking = false;
            const t = I18N[currentLanguage] || I18N.es;
            document.getElementById('btn-talk').classList.remove('talking');
            document.getElementById('talk-icon').innerText = '🎙️';
            document.getElementById('talk-text').innerText = t.talk_btn_off;

            if (talkProcessor) { try { talkProcessor.disconnect(); } catch (e) {} talkProcessor = null; }
            if (talkStream) { try { talkStream.getTracks().forEach(tr => tr.stop()); } catch (e) {} talkStream = null; }
            if (talkAudioCtx) { try { talkAudioCtx.close(); } catch (e) {} talkAudioCtx = null; }
            if (talkWs) { try { talkWs.close(); } catch (e) {} talkWs = null; }
        }

        // =====================================================================
        // CONTROL DE MOVIMIENTO, SEGURIDAD Y TECLADO
        // =====================================================================
        function sendCommand(cmd, spd) {
            currentCommand = cmd;
            const payload = { cmd: cmd };
            if (spd !== undefined) payload.speed = spd;

            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify(payload));
            } else {
                fetch('/control', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                }).catch(() => {});
            }
        }

        function emergencyReleaseKeys() {
            let hadKeys = false;
            for (let k in activeKeys) {
                delete activeKeys[k];
                hadKeys = true;
            }
            if (hadKeys || currentCommand !== 'stop') {
                sendCommand('stop', currentSpeed);
            }
        }

        window.addEventListener('blur', emergencyReleaseKeys);
        document.addEventListener('visibilitychange', () => {
            if (document.hidden) emergencyReleaseKeys();
        });

        setInterval(() => {
            if (currentCommand !== 'stop') {
                if (ws && ws.readyState === WebSocket.OPEN) {
                    ws.send(JSON.stringify({ type: 'keepalive' }));
                } else {
                    fetch('/control', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ cmd: currentCommand, speed: currentSpeed })
                    }).catch(() => {});
                }
            }
        }, 400);

        function setSpeed(val) {
            currentSpeed = Math.max(200, Math.min(255, parseInt(val)));
            document.getElementById('speed-slider').value = currentSpeed;
            document.getElementById('speed-display').innerText = currentSpeed;

            ['p-min', 'p-mid', 'p-max'].forEach(id => document.getElementById(id).classList.remove('active'));
            if (currentSpeed === 200) document.getElementById('p-min').classList.add('active');
            else if (currentSpeed === 225) document.getElementById('p-mid').classList.add('active');
            else if (currentSpeed === 255) document.getElementById('p-max').classList.add('active');

            if (currentCommand !== 'stop') sendCommand(currentCommand, currentSpeed);
        }

        document.getElementById('speed-slider').addEventListener('input', (e) => setSpeed(e.target.value));

        function resolveCommandFromKeys() {
            const w = !!activeKeys['KeyW'], s = !!activeKeys['KeyS'];
            const a = !!activeKeys['KeyA'], d = !!activeKeys['KeyD'];
            if (w && a) return 'forward_left';
            if (w && d) return 'forward_right';
            if (s && a) return 'back_left';
            if (s && d) return 'back_right';
            if (w) return 'forward';
            if (s) return 'back';
            if (a) return 'left';
            if (d) return 'right';
            return 'stop';
        }

        window.addEventListener('keydown', (e) => {
            if (isTypingInInput()) return;

            if (['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code)) {
                e.preventDefault();
                if (!activeKeys[e.code]) {
                    activeKeys[e.code] = true;
                    const nextCmd = resolveCommandFromKeys();
                    if (nextCmd !== currentCommand) sendCommand(nextCmd, currentSpeed);
                }
            } else if (e.code === 'Space') {
                e.preventDefault();
                emergencyReleaseKeys();
            } else if (e.code === 'KeyT') { e.preventDefault(); toggleWalkieTalkie(); }
            else if (e.code === 'KeyG') { e.preventDefault(); toggleAutonomousMode(); }
            else if (e.code === 'KeyV') { e.preventDefault(); toggleSTT(); }
            else if (e.code === 'KeyL') { e.preventDefault(); toggleLanguage(); }
            else if (e.code === 'KeyC') { e.preventDefault(); cycleCameraQuality(); }
            else if (e.code === 'KeyF') { e.preventDefault(); toggleFullscreen(); }
            else if (e.code === 'KeyR') { e.preventDefault(); toggleRecording(); }
            else if (e.code === 'KeyU') { e.preventDefault(); toggleProximityMode(); }
            else if (e.code === 'KeyM') { e.preventDefault(); toggleAudio(); }
            else if (e.code === 'Digit1') setSpeed(200);
            else if (e.code === 'Digit2') setSpeed(225);
            else if (e.code === 'Digit3') setSpeed(255);
        });

        window.addEventListener('keyup', (e) => {
            if (isTypingInInput()) return;
            if (['KeyW', 'KeyA', 'KeyS', 'KeyD'].includes(e.code)) {
                e.preventDefault();
                delete activeKeys[e.code];
                const nextCmd = resolveCommandFromKeys();
                if (nextCmd !== currentCommand) sendCommand(nextCmd, currentSpeed);
            }
        });

        function toggleProximityMode() {
            proximityMode = !proximityMode;
            const t = I18N[currentLanguage] || I18N.es;
            const btn = document.getElementById('btn-toggle-prox');
            btn.classList.toggle('active', proximityMode);
            btn.innerText = proximityMode ? t.btn_prox_on : t.btn_prox_off;
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'toggle_proximity', enabled: proximityMode }));
            }
        }

        function toggleFullscreen() {
            const vFrame = document.getElementById('video-frame');
            if (!document.fullscreenElement) {
                vFrame.requestFullscreen ? vFrame.requestFullscreen() : (vFrame.webkitRequestFullscreen && vFrame.webkitRequestFullscreen());
            } else {
                document.exitFullscreen ? document.exitFullscreen() : (document.webkitExitFullscreen && document.webkitExitFullscreen());
            }
        }

        async function toggleRecording() {
            const t = I18N[currentLanguage] || I18N.es;
            const btn = document.getElementById('btn-record');
            const icon = document.getElementById('rec-icon');
            const txt = document.getElementById('rec-text');
            const timerEl = document.getElementById('rec-timer');
            const dlBox = document.getElementById('rec-download-box');

            if (!isRecording) {
                try {
                    const res = await fetch('/record/start', { method: 'POST' });
                    const data = await res.json();
                    if (res.ok && data.status === 'ok') {
                        isRecording = true;
                        btn.classList.add('recording');
                        icon.innerText = '⏹';
                        txt.innerText = t.rec_btn_stop;
                        dlBox.style.display = 'none';
                        recStartTime = Date.now();
                        recTimerInterval = setInterval(() => {
                            const sec = Math.floor((Date.now() - recStartTime) / 1000);
                            timerEl.innerText = `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
                        }, 500);
                    }
                } catch (e) { console.error("Error iniciando grabación:", e); }
            } else {
                try {
                    const res = await fetch('/record/stop', { method: 'POST' });
                    const data = await res.json();
                    isRecording = false;
                    btn.classList.remove('recording');
                    icon.innerText = '⏺';
                    txt.innerText = t.rec_btn_start;
                    clearInterval(recTimerInterval);
                    timerEl.innerText = '00:00';

                    if (data.status === 'ok' && data.filename) {
                        dlBox.style.display = 'block';
                        const link = document.getElementById('rec-download-link');
                        link.href = `/recordings/${data.filename}`;
                        link.download = data.filename;
                        document.getElementById('rec-size-info').innerText = `(${data.duration}s, ${data.size_mb} MB)`;
                        link.click();
                    }
                } catch (e) { console.error("Error deteniendo grabación:", e); }
            }
        }

        function bindTouchBtn(id, cmd) {
            const el = document.getElementById(id);
            if (!el) return;
            const startHandler = (e) => {
                e.preventDefault();
                el.classList.add('pressed');
                sendCommand(cmd, currentSpeed);
            };
            const endHandler = (e) => {
                if (!el.classList.contains('pressed')) return;
                e.preventDefault();
                el.classList.remove('pressed');
                sendCommand('stop', currentSpeed);
            };

            el.addEventListener('mousedown', startHandler);
            el.addEventListener('mouseup', endHandler);
            el.addEventListener('mouseleave', endHandler);
            el.addEventListener('touchstart', startHandler, { passive: false });
            el.addEventListener('touchend', endHandler, { passive: false });
            el.addEventListener('touchcancel', endHandler, { passive: false });
        }

        bindTouchBtn('btn-w', 'forward');
        bindTouchBtn('btn-s', 'back');
        bindTouchBtn('btn-a', 'left');
        bindTouchBtn('btn-d', 'right');
        bindTouchBtn('btn-wa', 'forward_left');
        bindTouchBtn('btn-wd', 'forward_right');
        bindTouchBtn('btn-sa', 'back_left');
        bindTouchBtn('btn-sd', 'back_right');
        bindTouchBtn('btn-stop', 'stop');

        let audioCtx = null, audioWs = null, isAudioLive = false, nextAudioTime = 0;
        let masterGainNode = null, highpassNode = null, compressorNode = null;

        function updateAudioVolume(val) {
            const v = parseFloat(val);
            document.getElementById('vol-display').innerText = `${Math.round(v * 100)}%`;
            if (masterGainNode && audioCtx) masterGainNode.gain.setValueAtTime(v, audioCtx.currentTime);
        }

        function toggleAudio() {
            if (!isAudioLive) startAudio();
            else stopAudio();
        }

        function startAudio() {
            if (audioWs) { try { audioWs.close(); } catch (e) {} audioWs = null; }

            if (!audioCtx) {
                const AudioContext = window.AudioContext || window.webkitAudioContext;
                try { audioCtx = new AudioContext({ sampleRate: 16000 }); }
                catch (e) { audioCtx = new AudioContext(); }

                highpassNode = audioCtx.createBiquadFilter();
                highpassNode.type = 'highpass';
                highpassNode.frequency.setValueAtTime(100, audioCtx.currentTime);
                highpassNode.Q.setValueAtTime(0.707, audioCtx.currentTime);

                compressorNode = audioCtx.createDynamicsCompressor();
                compressorNode.threshold.setValueAtTime(-22, audioCtx.currentTime);
                compressorNode.knee.setValueAtTime(8, audioCtx.currentTime);
                compressorNode.ratio.setValueAtTime(3.5, audioCtx.currentTime);
                compressorNode.attack.setValueAtTime(0.005, audioCtx.currentTime);
                compressorNode.release.setValueAtTime(0.060, audioCtx.currentTime);

                masterGainNode = audioCtx.createGain();
                const volSlider = document.getElementById('audio-volume');
                masterGainNode.gain.value = volSlider ? parseFloat(volSlider.value) : 0.75;

                highpassNode.connect(compressorNode);
                compressorNode.connect(masterGainNode);
                masterGainNode.connect(audioCtx.destination);
            }

            if (audioCtx.state === 'suspended') audioCtx.resume();

            const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            audioWs = new WebSocket(`${proto}//${window.location.host}/audio_feed`);
            audioWs.binaryType = 'arraybuffer';

            audioWs.onopen = () => {
                isAudioLive = true;
                nextAudioTime = audioCtx.currentTime + 0.045;
                document.getElementById('audio-toggle').classList.add('live');
                document.getElementById('audio-btn-icon').innerText = '🔊';
                document.getElementById('audio-btn-text').innerText = (I18N[currentLanguage] || I18N.es).mic_btn_live;
                document.getElementById('hud-audio-status').innerText = (I18N[currentLanguage] || I18N.es).hud_mic_active;
                document.getElementById('hud-audio-status').style.color = 'var(--green)';
            };

            audioWs.onmessage = (e) => {
                if (!isAudioLive || !audioCtx || audioCtx.state !== 'running') return;
                const pcm16 = new Int16Array(e.data);
                if (pcm16.length === 0) return;

                const float32 = new Float32Array(pcm16.length);
                let sumSq = 0;
                for (let i = 0; i < pcm16.length; i++) {
                    const s = pcm16[i] / 32768.0;
                    float32[i] = s;
                    sumSq += s * s;
                }

                const rms = Math.sqrt(sumSq / pcm16.length);
                const vuEl = document.getElementById('vu-fill');
                if (vuEl) vuEl.style.width = `${Math.min(100, Math.round(rms * 420))}%`;

                const now = audioCtx.currentTime;
                const JITTER_BUFFER = 0.045;
                if (nextAudioTime > now + 0.26 || nextAudioTime < now) {
                    nextAudioTime = now + JITTER_BUFFER;
                }

                const buf = audioCtx.createBuffer(1, float32.length, 16000);
                buf.getChannelData(0).set(float32);
                const src = audioCtx.createBufferSource();
                src.buffer = buf;
                src.connect(highpassNode);
                src.start(nextAudioTime);
                nextAudioTime += buf.duration;
            };

            audioWs.onclose = () => { if (isAudioLive) stopAudio(); };
        }

        function stopAudio() {
            isAudioLive = false;
            if (audioWs) { try { audioWs.close(); } catch (e) {} audioWs = null; }
            document.getElementById('audio-toggle').classList.remove('live');
            document.getElementById('audio-btn-icon').innerText = '🔇';
            document.getElementById('audio-btn-text').innerText = (I18N[currentLanguage] || I18N.es).mic_btn_listen;
            document.getElementById('hud-audio-status').innerText = (I18N[currentLanguage] || I18N.es).hud_mic_muted;
            document.getElementById('hud-audio-status').style.color = 'var(--text-dim)';
            const vuEl = document.getElementById('vu-fill');
            if (vuEl) vuEl.style.width = '0%';
        }

        const savedCamQ = localStorage.getItem('mbot_cam_quality');
        if (savedCamQ && ['low', 'med', 'high'].includes(savedCamQ)) setCameraQuality(savedCamQ);
    </script>
</body>
</html>
"""

# ==============================================================================
# RUTAS DEL SERVIDOR WEB HTTP / HTTPS Y WEBSOCKETS (AIOHTTP)
# ==============================================================================
routes = web.RouteTableDef()
connected_ws_clients: Set[web.WebSocketResponse] = set()


def build_telemetry_payload(include_stt_history: bool = False, include_ai_history: bool = False) -> dict:
    rec_time = int(time.time() - camera.recording_start_time) if camera.is_recording else 0
    payload = {
        "type": "telemetry",
        "connected": bot.connected,
        "cmd": bot.current_cmd,
        "speed": bot.current_speed,
        "left_motor": bot.current_l,
        "right_motor": bot.current_r,
        "distance": bot.distance,
        "proximity_enabled": bot.proximity_alert_enabled,
        "proximity_alert": bot.proximity_alert,
        "is_recording": camera.is_recording,
        "rec_time": rec_time,
        "speaker_busy": is_speaker_busy(),
        "active_lang": current_tts_lang,
        "cam_quality": camera.quality,
        "stt": stt_engine.get_state(),
        "ai": darwin_brain.get_state(),
    }
    if include_stt_history:
        payload["stt_history"] = list(stt_engine.history)
    if include_ai_history:
        payload["ai_history"] = list(darwin_brain.history)
    return payload


async def broadcast_ws_json(payload: dict) -> None:
    if not connected_ws_clients:
        return
    dead: Set[web.WebSocketResponse] = set()
    for ws in list(connected_ws_clients):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.add(ws)
    if dead:
        connected_ws_clients.difference_update(dead)


async def on_stt_transcript(entry: dict) -> None:
    await broadcast_ws_json({"type": "stt", "entry": entry})
    if darwin_brain.loop is not None:
        asyncio.create_task(darwin_brain.handle_voice_transcript(entry))


async def on_stt_state_change() -> None:
    await broadcast_ws_json({"type": "stt_state", "stt": stt_engine.get_state()})


async def on_ai_event(entry: dict) -> None:
    await broadcast_ws_json({"type": "ai_event", "entry": entry})


async def on_ai_state_change() -> None:
    await broadcast_ws_json({"type": "ai_state", "ai": darwin_brain.get_state()})


async def _read_json_dict(request: web.Request) -> Tuple[Optional[dict], Optional[web.Response]]:
    """Parsea JSON de peticiones POST devolviendo HTTP 400 si el cuerpo es inválido."""
    try:
        data = await request.json()
    except Exception:
        return None, web.json_response({"status": "error", "message": "JSON inválido"}, status=400)
    if not isinstance(data, dict):
        return None, web.json_response({"status": "error", "message": "Se esperaba un objeto JSON"}, status=400)
    return data, None


@routes.get("/")
async def handle_index(_request: web.Request) -> web.Response:
    return web.Response(text=HTML_CONTENT, content_type="text/html")


@routes.get("/video_feed")
async def handle_video_feed(request: web.Request) -> web.StreamResponse:
    """Transmite stream MJPEG dirigido por eventos (cero polling ni desperdicio de CPU)."""
    response = web.StreamResponse(
        status=200,
        reason="OK",
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache, no-store, must-revalidate, pre-check=0, post-check=0, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "close",
        },
    )
    await response.prepare(request)

    camera.add_stream_client()
    last_seq = -1
    try:
        while True:
            seq, frame_bytes = await camera.wait_next_frame(last_seq, timeout=0.5)
            if frame_bytes and seq != last_seq:
                last_seq = seq
                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                )
                await response.write(header + frame_bytes + b"\r\n")
    except (asyncio.CancelledError, ConnectionResetError, web.HTTPException):
        pass
    finally:
        camera.remove_stream_client()
        try:
            await response.write_eof()
        except Exception:
            pass
    return response


@routes.post("/camera_quality")
async def handle_camera_quality(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    q = data.get("quality", "med")
    if camera.set_quality(q):
        return web.json_response({"status": "ok", "quality": q, "info": camera.get_quality_info()})
    return web.json_response({"status": "error", "message": "Calidad inválida"}, status=400)


@routes.get("/audio_feed")
async def handle_audio_feed(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    audio_streamer.clients.add(ws)
    log.info("[Audio] Navegador conectado a escucha (%d oyentes)", len(audio_streamer.clients))
    try:
        async for _msg in ws:
            pass
    finally:
        audio_streamer.clients.discard(ws)
        log.info("[Audio] Navegador desconectado de escucha (%d oyentes)", len(audio_streamer.clients))
    return ws


@routes.get("/talk_feed")
async def handle_talk_feed(request: web.Request) -> web.WebSocketResponse:
    global talk_aplay_proc, active_aplay_proc
    ws = web.WebSocketResponse()
    await ws.prepare(request)

    log.info("[Altavoz] Walkie-Talkie iniciado desde la web.")
    with speaker_lock:
        old_talk = talk_aplay_proc
        old_tts = active_aplay_proc
        talk_aplay_proc = None
        active_aplay_proc = None

    await asyncio.to_thread(_terminate_proc, old_talk)
    await asyncio.to_thread(_terminate_proc, old_tts)

    proc = None
    try:
        proc = subprocess.Popen(
            ["aplay", "-q", "-r", "16000", "-f", "S16_LE", "-t", "raw", "-"],
            stdin=subprocess.PIPE,
            env=AUDIO_ENV,
        )
        with speaker_lock:
            talk_aplay_proc = proc
    except Exception as exc:
        log.error("[Altavoz] Error iniciando aplay para Walkie-Talkie: %s", exc)
        proc = None

    def _write_chunk(p: subprocess.Popen, payload: bytes) -> None:
        if p and p.stdin and p.poll() is None:
            p.stdin.write(payload)
            p.stdin.flush()

    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.BINARY and proc:
                if proc.poll() is not None:
                    break
                try:
                    await asyncio.to_thread(_write_chunk, proc, msg.data)
                except Exception:
                    break
    finally:
        with speaker_lock:
            if talk_aplay_proc is proc:
                talk_aplay_proc = None
        await asyncio.to_thread(_terminate_proc, proc)
        log.info("[Altavoz] Walkie-Talkie detenido.")
    return ws


@routes.post("/tts")
async def handle_tts(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    text = str(data.get("text", "")).strip()
    lang = data.get("lang", None)
    if not text:
        return web.json_response({"status": "error", "message": "Texto vacío"}, status=400)
    if speak_text(text, lang=lang):
        return web.json_response({"status": "ok", "message": "Enviado a síntesis Piper"})
    return web.json_response({"status": "error", "message": "Error sintetizando voz"}, status=500)


@routes.post("/set_language")
async def handle_set_language(request: web.Request) -> web.Response:
    global current_tts_lang
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    lang = str(data.get("lang", "es")).lower()
    if lang in ("es", "en"):
        current_tts_lang = lang
        prewarm_piper_voices_async(delay_s=0.1)
        log.info("[Idioma] Idioma activo (TTS + STT): %s", lang.upper())
        return web.json_response({"status": "ok", "lang": lang})
    return web.json_response({"status": "error", "message": "Idioma no soportado"}, status=400)


@routes.post("/control")
async def handle_control(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    cmd = data.get("cmd", "stop")
    await darwin_brain.notify_manual_input(cmd)
    await bot.send(cmd, data.get("speed", None))
    return web.json_response({"status": "ok"})


@routes.post("/ai/chat")
async def handle_ai_chat(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    text = str(data.get("text", "")).strip()
    if not text:
        return web.json_response({"status": "error", "message": "Mensaje vacío"}, status=400)
    lang = data.get("lang", None)
    vision = bool(data.get("vision", True))
    entry = await darwin_brain.ask(text, source="chat", lang=lang, include_vision=vision)
    return web.json_response({"status": "ok", "entry": entry, "ai": darwin_brain.get_state()})


@routes.post("/ai/mode")
async def handle_ai_mode(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    mode = str(data.get("mode", "manual"))
    announce = bool(data.get("announce", True))
    if await darwin_brain.set_mode(mode, announce=announce):
        return web.json_response({"status": "ok", "ai": darwin_brain.get_state()})
    return web.json_response({"status": "error", "message": "Modo IA inválido"}, status=400)


@routes.post("/ai/config")
async def handle_ai_config(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    state = await darwin_brain.update_config(
        route=data.get("route"),
        profile=data.get("profile"),
        listen_policy=data.get("listen_policy"),
        goal=data.get("goal"),
    )
    return web.json_response({"status": "ok", "ai": state})


@routes.get("/ai/history")
async def handle_ai_history(_request: web.Request) -> web.Response:
    return web.json_response({"ai": darwin_brain.get_state(), "history": list(darwin_brain.history)})


@routes.post("/ai/clear")
async def handle_ai_clear(_request: web.Request) -> web.Response:
    darwin_brain.clear_history()
    return web.json_response({"status": "ok"})


@routes.get("/status")
async def handle_status(_request: web.Request) -> web.Response:
    return web.json_response(build_telemetry_payload(include_stt_history=False))


@routes.get("/stt/history")
async def handle_stt_history(_request: web.Request) -> web.Response:
    return web.json_response({"stt": stt_engine.get_state(), "history": list(stt_engine.history)})


@routes.post("/stt/toggle")
async def handle_stt_toggle(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    enabled = await stt_engine.set_enabled(bool(data.get("enabled", True)))
    return web.json_response({"status": "ok", "enabled": enabled, "stt": stt_engine.get_state()})


@routes.post("/stt/model")
async def handle_stt_model(request: web.Request) -> web.Response:
    data, err = await _read_json_dict(request)
    if err is not None:
        return err
    model = str(data.get("model", "base"))
    if await stt_engine.set_model(model):
        return web.json_response({"status": "ok", "stt": stt_engine.get_state()})
    return web.json_response({"status": "error", "message": "Modelo STT no disponible"}, status=400)


@routes.post("/stt/clear")
async def handle_stt_clear(_request: web.Request) -> web.Response:
    stt_engine.clear_history()
    return web.json_response({"status": "ok"})


@routes.post("/record/start")
async def handle_record_start(_request: web.Request) -> web.Response:
    fn = camera.start_recording()
    if fn is None:
        return web.json_response({"status": "error", "message": "No se pudo iniciar la grabación"}, status=500)
    return web.json_response({"status": "ok", "filename": fn})


@routes.post("/record/stop")
async def handle_record_stop(_request: web.Request) -> web.Response:
    fn, dur, mb = camera.stop_recording()
    return web.json_response({"status": "ok", "filename": fn, "duration": dur, "size_mb": mb})


@routes.get("/recordings/{filename}")
async def handle_download_recording(request: web.Request) -> web.StreamResponse:
    raw_fn = request.match_info["filename"]
    if not raw_fn or "/" in raw_fn or "\\" in raw_fn or ".." in raw_fn:
        return web.Response(text="Nombre de archivo inválido", status=400)
    base_dir = os.path.realpath(CFG.recordings_dir)
    fp = os.path.realpath(os.path.join(base_dir, raw_fn))
    if os.path.commonpath([base_dir, fp]) == base_dir and os.path.isfile(fp):
        return web.FileResponse(fp)
    return web.Response(text="Archivo no encontrado", status=404)


@routes.get("/ws")
async def handle_ws(request: web.Request) -> web.WebSocketResponse:
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    connected_ws_clients.add(ws)

    await ws.send_json(build_telemetry_payload(include_stt_history=True, include_ai_history=True))

    try:
        async for msg in ws:
            if msg.type != web.WSMsgType.TEXT:
                continue
            try:
                data = json.loads(msg.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(data, dict):
                continue

            msg_type = data.get("type", "")
            if msg_type == "keepalive":
                bot.refresh_watchdog()
            elif msg_type == "toggle_proximity":
                bot.proximity_alert_enabled = bool(data.get("enabled", False))
                if not bot.proximity_alert_enabled:
                    bot.proximity_alert = False
                else:
                    bot.proximity_alert = bool(bot.distance <= bot.proximity_threshold)
                    if bot.proximity_alert and bot.current_cmd in FORWARD_COMMANDS:
                        await bot.send("stop")
            elif msg_type == "set_camera_quality":
                camera.set_quality(data.get("quality", "med"))
            elif msg_type == "toggle_stt":
                await stt_engine.set_enabled(bool(data.get("enabled", True)))
            elif msg_type == "set_stt_model":
                await stt_engine.set_model(data.get("model", "base"))
            elif "cmd" in data:
                cmd = data.get("cmd", "stop")
                await darwin_brain.notify_manual_input(cmd)
                await bot.send(cmd, data.get("speed", None))
    finally:
        connected_ws_clients.discard(ws)
        if not connected_ws_clients and bot.current_cmd != "stop" and darwin_brain.mode != "autonomous":
            log.warning("[Seguridad] Último cliente WebSocket desconectado: deteniendo motores.")
            await bot.send("stop")

    return ws


async def telemetry_broadcast_loop() -> None:
    while True:
        try:
            if connected_ws_clients:
                await broadcast_ws_json(build_telemetry_payload(include_stt_history=False))
        except asyncio.CancelledError:
            break
        except Exception:
            pass
        await asyncio.sleep(0.1)


# ==============================================================================
# CERTIFICADO SSL AUTOFIRMADO + ARRANQUE / PARADA ORDENADA
# ==============================================================================
def ensure_ssl_cert(cert_dir: str) -> Tuple[Optional[str], Optional[str]]:
    os.makedirs(cert_dir, exist_ok=True)
    cert_file = os.path.join(cert_dir, "mbot.crt")
    key_file = os.path.join(cert_dir, "mbot.key")

    if not (os.path.exists(cert_file) and os.path.exists(key_file)):
        log.info("[HTTPS] Generando certificado SSL autofirmado para acceso al micrófono...")
        cmd = [
            "openssl", "req", "-x509", "-newkey", "rsa:2048",
            "-keyout", key_file, "-out", cert_file,
            "-days", "365", "-nodes",
            "-subj", "/CN=raspberrypi.local/O=Darwin-Robot/C=ES",
        ]
        try:
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log.info("[HTTPS] Certificado generado correctamente.")
        except Exception as exc:
            log.warning("[HTTPS] No se pudo generar cert con OpenSSL: %s", exc)
            return None, None

    return cert_file, key_file


async def main() -> None:
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass

    camera.attach_loop(loop)
    camera.start()
    prewarm_piper_voices_async()

    await stt_engine.start(loop, on_transcript=on_stt_transcript, on_state_change=on_stt_state_change)
    await darwin_brain.start(loop, on_event=on_ai_event, on_state=on_ai_state_change)
    audio_streamer.start(loop)

    ble_task = asyncio.create_task(bot.run_loop())
    tel_task = asyncio.create_task(telemetry_broadcast_loop())

    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app)
    await runner.setup()

    site_http = web.TCPSite(runner, "0.0.0.0", CFG.http_port)
    await site_http.start()

    log.info("=======================================================")
    log.info(" DARWIN-ROBOT 2.0 MK-V • SISTEMA HÍBRIDO AUTÓNOMO ACTIVO")
    log.info(" • Web HTTP:   http://raspberrypi.local:%d", CFG.http_port)

    cert_f, key_f = ensure_ssl_cert(CFG.certs_dir)
    if cert_f and key_f:
        try:
            ssl_ctx = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
            ssl_ctx.load_cert_chain(cert_f, key_f)
            site_https = web.TCPSite(runner, "0.0.0.0", CFG.https_port, ssl_context=ssl_ctx)
            await site_https.start()
            log.info(" • Web HTTPS:  https://raspberrypi.local:%d (Walkie-Talkie)", CFG.https_port)
        except Exception as exc:
            log.warning(" • Aviso HTTPS: %s", exc)

    log.info(" • mBot BLE:   %s", CFG.mac)
    log.info(" • Whisper IA: %s (modelo=%s)", "ACTIVO" if stt_engine.available else "NO DISPONIBLE", stt_engine.model_key or "-")
    log.info(" • Darwin IA:  Gemini=%s | Gemma3=%s | Ruta=%s", "OK" if darwin_brain.gemini.configured else "SIN KEY", "ON" if darwin_brain.llama.available else "OFF", darwin_brain.ai_route.upper())
    log.info(" • Idioma:     %s (Piper + Whisper + Darwin IA)", current_tts_lang.upper())
    log.info("=======================================================")

    async def _startup_voice_greeting() -> None:
        boot_announced_ble = False
        for _ in range(30):
            if stop_event.is_set():
                return
            if bot.connected:
                boot_announced_ble = True
                break
            await asyncio.sleep(0.15)
        if boot_announced_ble:
            speak_text("Darwin despierto, conectado y listo. Llámame cuando quieras.", lang=current_tts_lang)
        else:
            speak_text("Darwin despierto y escuchando. Esperando conexión del cuerpo.", lang=current_tts_lang)
            bot.on_connected_cb = lambda: speak_text("Cuerpo conectado. Listo para obedecer.", lang=current_tts_lang)

    greet_task = asyncio.create_task(_startup_voice_greeting())

    try:
        await stop_event.wait()
    finally:
        bot.on_connected_cb = None
        greet_task.cancel()
        log.info("[Darwin] Apagando subsistemas ordenadamente...")
        await darwin_brain.stop()
        bot.request_shutdown()
        await bot.send("stop")
        tel_task.cancel()
        ble_task.cancel()
        await asyncio.gather(greet_task, tel_task, ble_task, return_exceptions=True)
        await stt_engine.stop()
        audio_streamer.stop()
        camera.stop()
        _terminate_proc(active_aplay_proc)
        _terminate_proc(talk_aplay_proc)
        await runner.cleanup()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
