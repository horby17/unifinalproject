"""Configuración centralizada de visión: modelo de pose, cámara y procesamiento.

Todo se ajusta con variables de entorno (ver README, sección "Configuración de visión").
"""

import logging
import os
import sys
from dataclasses import dataclass
from typing import Optional

import cv2

logger = logging.getLogger("evolution.vision")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_VARIANTS = ("lite", "full", "heavy")


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        logger.warning("Valor inválido en %s; se usa %s", name, default)
        return int(default)


def _env_flag(name, default="0"):
    return os.environ.get(name, default).strip().lower() in {"1", "true", "yes", "si", "on"}


# --- Modelo -------------------------------------------------------------------------------

def model_path_for(variant):
    return os.path.join(MODEL_DIR, f"pose_landmarker_{variant}.task")


def resolve_model_path():
    """Devuelve (ruta, variante) del modelo a usar.

    Prioridad: POSE_LANDMARKER_MODEL_PATH (ruta explícita) > POSE_MODEL (lite/full/heavy,
    por defecto full). Si el archivo pedido no existe se recurre a full, luego lite y luego
    heavy, y se deja constancia en el log."""
    explicit = os.environ.get("POSE_LANDMARKER_MODEL_PATH")
    if explicit:
        return explicit, "custom"
    requested = os.environ.get("POSE_MODEL", "full").strip().lower()
    if requested not in MODEL_VARIANTS:
        logger.warning("POSE_MODEL=%r no es válido (lite, full o heavy); se usa full.", requested)
        requested = "full"
    order = [requested] + [v for v in ("full", "lite", "heavy") if v != requested]
    for variant in order:
        path = model_path_for(variant)
        if os.path.exists(path):
            if variant != requested:
                logger.warning("No se encontró el modelo %s; se usa %s (%s).", requested, variant, path)
            return path, variant
    logger.error("No hay ningún modelo de pose en %s.", MODEL_DIR)
    return model_path_for(requested), requested


# Con 1 se crea un PoseLandmarker por stream: varios streams procesan en paralelo a costa de
# más memoria (cada instancia carga el modelo). Con 0 (por defecto) se comparte una sola
# instancia protegida por un candado: menos memoria, pero los streams se turnan.
POSE_LANDMARKER_PER_STREAM = _env_flag("POSE_LANDMARKER_PER_STREAM", "0")


# --- Cámara -------------------------------------------------------------------------------

BACKENDS = {
    "any": cv2.CAP_ANY,
    "v4l2": getattr(cv2, "CAP_V4L2", cv2.CAP_ANY),
    "dshow": getattr(cv2, "CAP_DSHOW", cv2.CAP_ANY),
    "msmf": getattr(cv2, "CAP_MSMF", cv2.CAP_ANY),
    "avfoundation": getattr(cv2, "CAP_AVFOUNDATION", cv2.CAP_ANY),
    "ffmpeg": getattr(cv2, "CAP_FFMPEG", cv2.CAP_ANY),
}
LINUX_DEVICE_PRIORITY = ["/dev/video2", "/dev/video3", "/dev/video0", "/dev/video1"]


@dataclass
class CameraConfig:
    source: Optional[str]        # índice ("0"), /dev/videoN, archivo o URL (rtsp/http)
    backend: str                 # auto, v4l2, dshow, msmf, avfoundation, ffmpeg, any
    width: int                   # resolución solicitada (la cámara puede dar otra)
    height: int
    fps: int
    buffer_size: int             # 1 = siempre el frame más reciente (menos latencia)
    use_mjpg: bool               # MJPG: necesario en muchas webcams USB para 1080p a 30 FPS
    process_max_width: int       # ancho máximo con el que se procesa/transmite (0 = sin límite)

    @classmethod
    def from_env(cls):
        return cls(
            source=os.environ.get("CAMERA_SOURCE") or os.environ.get("CAMERA_DEVICE") or None,
            backend=os.environ.get("CAMERA_BACKEND", "auto").strip().lower(),
            width=_env_int("CAMERA_WIDTH", 1920),
            height=_env_int("CAMERA_HEIGHT", 1080),
            fps=_env_int("CAMERA_FPS", 30),
            buffer_size=_env_int("CAMERA_BUFFER_SIZE", 1),
            use_mjpg=_env_flag("CAMERA_MJPG", "1"),
            process_max_width=_env_int("PROCESS_MAX_WIDTH", 1280),
        )


def _default_backend_names():
    if sys.platform.startswith("linux"):
        return ["v4l2"]
    if sys.platform == "win32":
        return ["dshow", "msmf"]
    if sys.platform == "darwin":
        return ["avfoundation"]
    return ["any"]


def camera_candidates(config, preferred=None):
    """Lista de (fuente, nombre_backend) a probar, según el sistema y la configuración."""
    source = preferred or config.source
    backends = _default_backend_names() if config.backend == "auto" else [config.backend]
    for name in backends:
        if name not in BACKENDS:
            logger.warning("CAMERA_BACKEND=%r no es válido; se usa auto.", name)
            backends = _default_backend_names()
            break

    # Archivo o URL: se abren tal cual (útil para pruebas reproducibles con un video).
    if isinstance(source, str) and not source.isdigit() and not source.startswith("/dev/video"):
        return [(source, "ffmpeg" if config.backend == "auto" else backends[0])]

    if sys.platform.startswith("linux"):
        devices = []
        if isinstance(source, str) and source.startswith("/dev/video"):
            devices.append(source)
        elif isinstance(source, str) and source.isdigit():
            devices.append(f"/dev/video{source}")
        devices += [d for d in LINUX_DEVICE_PRIORITY if d not in devices]
        return [(d, b) for d in devices if os.path.exists(d) for b in backends]

    indices = [int(source)] if isinstance(source, str) and source.isdigit() else []
    indices += [i for i in range(4) if i not in indices]
    return [(i, b) for i in indices for b in backends]


def configure_capture(cap, config):
    """Solicita resolución/FPS y devuelve lo que la cámara aceptó realmente."""
    if config.use_mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    if config.width > 0 and config.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.height)
    if config.fps > 0:
        cap.set(cv2.CAP_PROP_FPS, config.fps)
    if config.buffer_size > 0:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, config.buffer_size)
    return {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0),
    }


def open_camera(preferred=None, config=None, capture_factory=cv2.VideoCapture):
    """Abre la primera cámara que entregue frames válidos. Devuelve (cap, info)."""
    config = config or CameraConfig.from_env()
    errors = []
    candidates = camera_candidates(config, preferred)
    if not candidates:
        raise RuntimeError("No se encontró ningún dispositivo de video.")
    for source, backend_name in candidates:
        cap = capture_factory(source, BACKENDS[backend_name])
        if not cap.isOpened():
            errors.append(f"{source} ({backend_name}): no abre")
            cap.release()
            continue
        is_device = not (isinstance(source, str) and not source.startswith("/dev/video"))
        actual = configure_capture(cap, config) if is_device else {}
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            height, width = frame.shape[:2]
            info = {"source": str(source), "backend": backend_name, "width": width, "height": height,
                    "fps": actual.get("fps") or float(cap.get(cv2.CAP_PROP_FPS) or 0)}
            if is_device and (width < config.width or height < config.height):
                logger.warning(
                    "La cámara %s entrega %dx%d (se pidió %dx%d): se usa lo que soporta.",
                    source, width, height, config.width, config.height,
                )
            logger.info("Cámara %s (%s): %dx%d a %.1f FPS declarados.", source, backend_name,
                        width, height, info["fps"])
            return cap, info
        errors.append(f"{source} ({backend_name}): no entrega frames")
        cap.release()
    raise RuntimeError("No se pudo abrir ninguna cámara disponible. " + " | ".join(errors))


def resize_for_processing(frame, max_width):
    """Reduce el frame si es más ancho que ``max_width`` (conserva proporción).

    MediaPipe trabaja internamente a 256 px, así que procesar 1080p completo solo encarece
    la conversión de color, el dibujo y la codificación JPEG sin mejorar la detección."""
    if not max_width or frame.shape[1] <= max_width:
        return frame
    scale = max_width / frame.shape[1]
    return cv2.resize(frame, (max_width, int(round(frame.shape[0] * scale))), interpolation=cv2.INTER_AREA)


class StreamTimer:
    """Reloj real de un stream: timestamps crecientes, FPS y latencia medidos."""

    def __init__(self, clock=None, smoothing=0.1):
        import time
        self.clock = clock or time.monotonic
        self.smoothing = smoothing
        self.last_capture = None
        self.last_ms = -1
        self.fps = None
        self.latency_ms = None
        self.max_gap_ms = 0.0
        self.frames = 0

    def capture(self):
        """Marca la captura de un frame. Devuelve (t_segundos, timestamp_ms creciente)."""
        t = self.clock()
        if self.last_capture is not None:
            dt = t - self.last_capture
            if dt > 0:
                instant = 1.0 / dt
                self.fps = instant if self.fps is None else (1 - self.smoothing) * self.fps + self.smoothing * instant
            self.max_gap_ms = max(self.max_gap_ms, dt * 1000)
        self.last_capture = t
        # Milisegundos reales; si dos frames caen en el mismo ms se fuerza el incremento.
        timestamp_ms = max(int(t * 1000), self.last_ms + 1)
        self.last_ms = timestamp_ms
        self.frames += 1
        return t, timestamp_ms

    def processed(self, t_capture):
        """Marca el fin del procesamiento del frame capturado en ``t_capture``."""
        latency = (self.clock() - t_capture) * 1000
        self.latency_ms = latency if self.latency_ms is None else (
            (1 - self.smoothing) * self.latency_ms + self.smoothing * latency)
        return latency

    def summary(self):
        return {
            "fps": round(self.fps, 1) if self.fps else None,
            "latency_ms": round(self.latency_ms, 1) if self.latency_ms else None,
            "max_gap_ms": round(self.max_gap_ms, 1),
            "frames": self.frames,
        }
