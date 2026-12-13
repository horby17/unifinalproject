import collections
import csv
import io
from datetime import datetime
import json
import logging
import secrets
from contextlib import closing
import math
import os
import sqlite3
import threading
import time
import uuid
import cv2
import numpy as np
from flask import abort, flash, Flask, Response, jsonify, redirect, render_template, request, session, send_from_directory, url_for
from sqlalchemy import Column, Float, Integer, String, Text, UniqueConstraint, create_engine, case, func
from sqlalchemy.orm import declarative_base, sessionmaker
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from deadlift_rules import DeadliftState, evaluate_deadlift
import agreement
from bench_rules import BenchStateMachine
from recording_engine import LiftRecording
from pose_tracking import SubjectTracker
from pose_quality import PoseFrameProcessor, StableExtremum, angle_2d, compute_joint_angles
from squat_rules import SQUAT_MAX_KNEE, THIGH_MIN_ANGLE, SquatStateMachine
import vision_config

pose_logger = logging.getLogger("evolution.pose")

app = Flask(__name__)
_SECRET = os.environ.get("FLASK_SECRET")
if not _SECRET:
    # Sin FLASK_SECRET se usa una clave aleatoria: las sesiones se pierden al reiniciar,
    # pero nadie puede falsificar cookies con una clave conocida.
    _SECRET = secrets.token_hex(32)
    app.logger.warning("FLASK_SECRET no está definida; se generó una clave temporal.")
app.secret_key = _SECRET
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")
CSRF_EXEMPT_ENDPOINTS = {"login", "static"}
_INITIALIZED_DBS = set()
_INIT_LOCK = threading.Lock()
DB_PATH = os.path.join(os.path.dirname(__file__), "data", "app.db")
UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "uploads")
ATTEMPT_UPLOAD_DIR = os.path.join(UPLOAD_DIR, "attempts")
ENGINE = create_engine(f"sqlite:///{DB_PATH}", future=True)
SessionLocal = sessionmaker(bind=ENGINE, expire_on_commit=False, future=True)
Base = declarative_base()

# Modelo: POSE_MODEL=lite|full|heavy (por defecto full) o POSE_LANDMARKER_MODEL_PATH.
# Si falta el archivo pedido se recurre a otro disponible (ver vision_config).
POSE_LANDMARKER_MODEL_PATH, POSE_MODEL_VARIANT = vision_config.resolve_model_path()
# Se detectan varias personas para poder seguir solo al atleta (ver pose_tracking.py).
POSE_MAX_PEOPLE = int(os.environ.get("POSE_MAX_PEOPLE", "5"))
# Umbral más bajo que el de fábrica (0.5) para encontrar al atleta entre varias personas.
POSE_DETECTION_CONFIDENCE = float(os.environ.get("POSE_DETECTION_CONFIDENCE", "0.3"))
POSE_LANDMARKER = None
POSE_LANDMARKER_ERROR = None
POSE_LANDMARKER_LOCK = threading.Lock()
# El modelo en modo VIDEO no es seguro entre hilos y exige timestamps crecientes,
# así que toda inferencia pasa por este lock y por un único reloj.
POSE_DETECT_LOCK = threading.Lock()
_LAST_POSE_TIMESTAMP_MS = 0

EMPTY_POSE_RESULT = {
    "timestamp_ms": None,
    "has_pose": False,
    "body_angles": {"knee_angle": None, "hip_angle": None, "elbow_angle": None},
    "landmarks": [],
    "updated_at": None,
    "lift_type": "",
    "athlete_id": None,
    "phase": None,
    "status": None,
    "reason": None,
    "result": None,
    "error": None,
    "people": 0,
    "manual_target": False,
    "tracking": False,
    "performance": None,
    "quality": None,
}
# Último resultado de pose por usuario: cada quien solo ve su propia cámara.
LATEST_POSE_RESULTS = {}
LATEST_POSE_RESULT_LOCK = threading.Lock()
# Persona que el usuario tocó en la imagen en vivo: owner -> (x, y) normalizados, o None
# para volver a la selección automática. El stream la consume en el siguiente frame.
POSE_TARGET_REQUESTS = {}
RECORDINGS = {}
RECORDINGS_LOCK = threading.Lock()

LEFT_SHOULDER = 11
LEFT_ELBOW = 13
LEFT_WRIST = 15
LEFT_HIP = 23
LEFT_KNEE = 25
LEFT_ANKLE = 27

POSE_CONNECTIONS = (
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (24, 26),
    (25, 27),
    (26, 28),
    (27, 29),
    (28, 30),
    (29, 31),
    (30, 32),
)


class Athlete(Base):
    __tablename__ = "athletes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(String(50), nullable=False)
    first_name = Column(String(100), nullable=False)
    last_name = Column(String(100), nullable=False)
    age = Column(Integer, nullable=False)
    sex = Column(String(20), nullable=False)
    body_weight = Column(Float, nullable=False)
    category = Column(String(100), nullable=False)
    level = Column(String(20), nullable=False)
    years_training = Column(Integer, nullable=False)
    notes = Column(Text, nullable=True)


class Attempt(Base):
    __tablename__ = "attempts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    athlete_id = Column(Integer, nullable=False)
    lift_type = Column(String(20), nullable=False)
    weight = Column(Float, nullable=True)
    video_path = Column(String(255), nullable=False)
    # Video sin dibujos del análisis (para la valoración a ciegas de los jueces). Los
    # videos subidos ya son originales; los intentos antiguos no tienen copia limpia.
    clean_video_path = Column(String(255), nullable=True)
    image_path = Column(String(255), nullable=False)
    ai_result = Column(String(20), nullable=False)
    fail_reason = Column(Text, nullable=True)
    body_angles = Column(Text, nullable=True)
    # Misma forma que los registros antiguos: "AAAA-MM-DD HH:MM:SS" (hora local).
    created_at = Column(String(19), nullable=True,
                        default=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


class JudgeEvaluation(Base):
    """Valoración independiente de un juez o entrenador sobre un intento guardado
    (evaluación de referencia del protocolo). ``user_id`` es el usuario que valoró."""
    __tablename__ = "judge_evaluations"
    __table_args__ = (UniqueConstraint("attempt_id", "user_id", name="uq_judge_attempt"),)

    id = Column(Integer, primary_key=True, autoincrement=True)
    attempt_id = Column(Integer, nullable=False, index=True)
    user_id = Column(Integer, nullable=False)
    decision = Column(String(10), nullable=False)   # "Bueno" o "Nulo"
    created_at = Column(String(19), nullable=False,
                        default=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))


def init_db():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    Base.metadata.create_all(ENGINE)
    ensure_attempts_schema()
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              username TEXT UNIQUE NOT NULL,
              password_hash TEXT NOT NULL
            )
            """
        )
        columns = {row[1] for row in conn.execute("PRAGMA table_info(users)")}
        if "is_active" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN is_active INTEGER NOT NULL DEFAULT 1")
        if "role" not in columns:
            conn.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
            conn.execute("UPDATE users SET role = 'admin' WHERE id = (SELECT id FROM users ORDER BY CASE WHEN username = 'admin' THEN 0 ELSE 1 END, id LIMIT 1)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS lift_events (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              athlete_id INTEGER NOT NULL,
              attempt_id INTEGER,
              lift_type TEXT NOT NULL,
              event_type TEXT,
              result TEXT,
              reason TEXT,
              image_path TEXT,
              metrics_json TEXT,
              created_at TEXT NOT NULL
            )
            """
        )
        cur = conn.execute("SELECT COUNT(*) FROM users")
        if cur.fetchone()[0] == 0:
            admin_password = os.environ.get("ADMIN_PASSWORD")
            if not admin_password:
                admin_password = secrets.token_urlsafe(12)
                app.logger.warning(
                    "Se creó el usuario 'admin' con la contraseña temporal: %s "
                    "(cámbiala en Configuración o define ADMIN_PASSWORD).", admin_password,
                )
            conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                ("admin", generate_password_hash(admin_password)),
            )
            conn.execute(
                "UPDATE users SET role = 'admin' WHERE username = 'admin'"
            )
        conn.commit()


def ensure_db_initialized():
    with _INIT_LOCK:
        if DB_PATH not in _INITIALIZED_DBS:
            init_db()
            _INITIALIZED_DBS.add(DB_PATH)


def get_csrf_token():
    token = session.get("csrf_token")
    if not token:
        token = session["csrf_token"] = secrets.token_hex(32)
    return token


app.jinja_env.globals["csrf_token"] = get_csrf_token


@app.before_request
def before_request():
    # Crea o migra la base también con `flask run` o gunicorn, no solo con `python main.py`.
    ensure_db_initialized()
    if request.method != "POST" or request.endpoint in CSRF_EXEMPT_ENDPOINTS:
        return
    if not session.get("user"):
        return  # cada ruta responde 401 o redirige al login
    sent = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    if not secrets.compare_digest(session.get("csrf_token", ""), sent):
        abort(400)


def get_user(username):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute("SELECT * FROM users WHERE username = ?", (username,))
        return cur.fetchone()


def require_login():
    username = session.get("user")
    user = get_user(username) if username else None
    if not user or not user["is_active"]:
        session.clear()
        return True
    return False


# Nombres en español (terminología del protocolo). En la base de datos se guardan los
# códigos internos Squat/Bench/Deadlift; solo cambia lo que ve el usuario.
LIFT_LABELS = {"Squat": "Sentadilla", "Bench": "Levantamiento en banco", "Deadlift": "Peso muerto"}


@app.template_filter("lift_label")
def lift_label(value):
    return LIFT_LABELS.get(value, value or "")


@app.template_filter("public_reason")
def public_reason(reason):
    if not reason:
        return None
    if any(marker in reason.lower() for marker in (
        "poselandmarker", "pose_landmarker", "modelo de pose", "model_asset_path", "mediapipe",
    )):
        return "Análisis automático no disponible en este momento."
    return reason


def ensure_attempts_schema():
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='attempts'"
        )
        if not cur.fetchone():
            return
        cols = conn.execute("PRAGMA table_info(attempts)").fetchall()
        if not any(col[1] == "clean_video_path" for col in cols):
            conn.execute("ALTER TABLE attempts ADD COLUMN clean_video_path VARCHAR(255)")
            cols = conn.execute("PRAGMA table_info(attempts)").fetchall()
        weight_col = next((col for col in cols if col[1] == "weight"), None)
        if not weight_col or weight_col[3] == 0:
            return
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS attempts_new (
              id INTEGER PRIMARY KEY AUTOINCREMENT,
              athlete_id INTEGER NOT NULL,
              lift_type TEXT NOT NULL,
              weight REAL,
              video_path TEXT NOT NULL,
              image_path TEXT NOT NULL,
              ai_result TEXT NOT NULL,
              fail_reason TEXT,
              body_angles TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO attempts_new (id, athlete_id, lift_type, weight, video_path, image_path, ai_result, fail_reason, body_angles)
            SELECT id, athlete_id, lift_type, weight, video_path, image_path, ai_result, fail_reason, body_angles
            FROM attempts
            """
        )
        conn.execute("DROP TABLE attempts")
        conn.execute("ALTER TABLE attempts_new RENAME TO attempts")
        conn.commit()


def save_upload(file_storage, subdir):
    if not file_storage or not file_storage.filename:
        return None
    os.makedirs(os.path.join(ATTEMPT_UPLOAD_DIR, subdir), exist_ok=True)
    filename = secure_filename(file_storage.filename)
    if not filename:
        return None
    unique_name = f"{uuid.uuid4().hex}-{filename}"
    rel_path = "/".join(("uploads", "attempts", subdir, unique_name))
    abs_path = os.path.join(os.path.dirname(__file__), "uploads", "attempts", subdir, unique_name)
    file_storage.save(abs_path)
    return f"/{rel_path}"


def save_video_blob(file_storage):
    return save_upload(file_storage, "videos")


def save_frame_image(frame, prefix="frame"):
    os.makedirs(os.path.join(ATTEMPT_UPLOAD_DIR, "images"), exist_ok=True)
    filename = f"{prefix}-{uuid.uuid4().hex}.jpg"
    rel_path = "/".join(("uploads", "attempts", "images", filename))
    abs_path = os.path.join(ATTEMPT_UPLOAD_DIR, "images", filename)
    if not cv2.imwrite(abs_path, frame):
        raise RuntimeError("No se pudo guardar la imagen del intento.")
    return f"/{rel_path}"


def calculate_angle(a, b, c):
    # Convención 2D histórica del proyecto; la implementación vive en pose_quality.
    return angle_2d(a, b, c)


def get_pose_landmarker():
    global POSE_LANDMARKER, POSE_LANDMARKER_ERROR
    with POSE_LANDMARKER_LOCK:
        if POSE_LANDMARKER is not None:
            return POSE_LANDMARKER
        if POSE_LANDMARKER_ERROR is not None:
            raise RuntimeError(POSE_LANDMARKER_ERROR)
        if not os.path.exists(POSE_LANDMARKER_MODEL_PATH):
            app.logger.error("No se encontró el modelo de pose en %s", POSE_LANDMARKER_MODEL_PATH)
            POSE_LANDMARKER_ERROR = "Análisis automático no disponible en este momento."
            raise RuntimeError(POSE_LANDMARKER_ERROR)
        # Inicializacion unica del modelo Tasks (modo VIDEO para timestamps por frame).
        POSE_LANDMARKER = create_pose_landmarker()
        return POSE_LANDMARKER


def create_pose_landmarker():
    """Crea una instancia nueva del PoseLandmarker (modo VIDEO)."""
    if not os.path.exists(POSE_LANDMARKER_MODEL_PATH):
        pose_logger.error("No se encontró el modelo de pose en %s", POSE_LANDMARKER_MODEL_PATH)
        raise RuntimeError("Análisis automático no disponible en este momento.")
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=POSE_LANDMARKER_MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=POSE_MAX_PEOPLE,
        min_pose_detection_confidence=POSE_DETECTION_CONFIDENCE,
        min_pose_presence_confidence=POSE_DETECTION_CONFIDENCE,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    pose_logger.info("PoseLandmarker cargado: modelo %s (%s)", POSE_MODEL_VARIANT, POSE_LANDMARKER_MODEL_PATH)
    return landmarker


class StreamPoseDetector:
    """Detector de un stream o video.

    Por defecto usa la instancia compartida (un candado global la turna entre streams).
    Con POSE_LANDMARKER_PER_STREAM=1 crea su propia instancia: los streams ya no se
    bloquean entre sí, a cambio de cargar el modelo una vez por stream."""

    def __init__(self, dedicated=None):
        self.dedicated = vision_config.POSE_LANDMARKER_PER_STREAM if dedicated is None else dedicated
        self.landmarker = None
        self.last_ms = 0

    def detect(self, frame_bgr, timestamp_ms):
        if not self.dedicated:
            return detect_pose_from_frame(frame_bgr, timestamp_ms)
        if self.landmarker is None:
            self.landmarker = create_pose_landmarker()
        rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.last_ms = max(int(timestamp_ms), self.last_ms + 1)
        try:
            return self.landmarker.detect_for_video(mp_image, self.last_ms)
        except ValueError as exc:
            raise RuntimeError(f"PoseLandmarker rechazó el frame: {exc}") from exc

    def close(self):
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:  # noqa: BLE001 - cerrar nunca debe romper el stream
                pose_logger.exception("No se pudo cerrar el PoseLandmarker del stream")
            self.landmarker = None


def next_pose_timestamp(timestamp_ms):
    """Devuelve un timestamp estrictamente creciente aunque varios flujos usen el modelo."""
    global _LAST_POSE_TIMESTAMP_MS
    _LAST_POSE_TIMESTAMP_MS = max(int(timestamp_ms), _LAST_POSE_TIMESTAMP_MS + 1)
    return _LAST_POSE_TIMESTAMP_MS


def detect_pose_from_frame(frame_bgr, timestamp_ms):
    landmarker = get_pose_landmarker()
    rgb_frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    with POSE_DETECT_LOCK:
        try:
            # detect_for_video requiere timestamp monotono en milisegundos.
            return landmarker.detect_for_video(mp_image, next_pose_timestamp(timestamp_ms))
        except ValueError as exc:
            raise RuntimeError(f"PoseLandmarker rechazó el frame: {exc}") from exc


def get_primary_landmarks(pose_result, tracker=None):
    if not pose_result.pose_landmarks:
        if tracker:
            tracker.select([])
        return None
    if tracker:
        return tracker.select(pose_result.pose_landmarks)
    return pose_result.pose_landmarks[0]


def get_world_landmarks(pose_result, landmarks):
    """Coordenadas 3D de mundo de la misma persona que ``landmarks``, si existen."""
    if landmarks is None:
        return None
    world = getattr(pose_result, "pose_world_landmarks", None) or []
    for index, candidate in enumerate(getattr(pose_result, "pose_landmarks", None) or []):
        if candidate is landmarks:
            return world[index] if index < len(world) else None
    return None


def get_landmark_xy(landmarks, idx, min_visibility=0.35):
    point = landmarks[idx]
    visibility = getattr(point, "visibility", 1.0)
    if visibility < min_visibility:
        return None
    return point.x, point.y


def build_pose_metrics(landmarks):
    metrics = {"knee_angle": None, "hip_angle": None, "elbow_angle": None}
    hip = get_landmark_xy(landmarks, LEFT_HIP)
    knee = get_landmark_xy(landmarks, LEFT_KNEE)
    ankle = get_landmark_xy(landmarks, LEFT_ANKLE)
    shoulder = get_landmark_xy(landmarks, LEFT_SHOULDER)
    elbow = get_landmark_xy(landmarks, LEFT_ELBOW)
    wrist = get_landmark_xy(landmarks, LEFT_WRIST)

    if hip and knee and ankle:
        metrics["knee_angle"] = calculate_angle(hip, knee, ankle)
    if shoulder and hip and knee:
        metrics["hip_angle"] = calculate_angle(shoulder, hip, knee)
    if shoulder and elbow and wrist:
        metrics["elbow_angle"] = calculate_angle(shoulder, elbow, wrist)
    return metrics


def update_attempt_metrics(metrics, current):
    for source, target in (
        ("knee_angle", "knee_min"),
        ("hip_angle", "hip_min"),
        ("elbow_angle", "elbow_min"),
    ):
        value = current[source]
        if value is None:
            continue
        metrics[target] = value if metrics[target] is None else min(metrics[target], value)
    hip = current.get("hip_angle")
    if hip is not None and "hip_max" in metrics:
        metrics["hip_max"] = hip if metrics["hip_max"] is None else max(metrics["hip_max"], hip)


# SQUAT_MAX_KNEE (100°) se importa de squat_rules para que haya una sola definición.
BENCH_MAX_ELBOW = 110
DEADLIFT_MIN_HIP = 165


def explain_lift_metrics(lift_type, metrics):
    """Devuelve (resultado, razón). La razón explica por qué el intento es Nulo."""
    if lift_type == "Squat":
        knee = metrics.get("knee_min")
        if knee is None:
            return "Nulo", "No se pudo medir la rodilla: la pierna del atleta no se vio con claridad."
        if knee > SQUAT_MAX_KNEE:
            return "Nulo", (f"Profundidad insuficiente: la rodilla bajó hasta {knee:.0f}° "
                            f"y se requiere {SQUAT_MAX_KNEE}° o menos.")
        return "Bueno", None
    if lift_type == "Bench":
        elbow = metrics.get("elbow_min")
        if elbow is None:
            return "Nulo", "No se pudo medir el codo: el brazo del atleta no se vio con claridad."
        if elbow > BENCH_MAX_ELBOW:
            return "Nulo", (f"La barra no bajó lo suficiente: el codo llegó a {elbow:.0f}° "
                            f"y se requiere {BENCH_MAX_ELBOW}° o menos.")
        return "Bueno", None
    if lift_type == "Deadlift":
        # El peso muerto es válido si se llega a bloqueo: cadera extendida (ángulo máximo).
        hip = metrics.get("hip_max")
        if hip is None:
            return "Nulo", "No se pudo medir la cadera: el atleta no se vio con claridad."
        if hip < DEADLIFT_MIN_HIP:
            return "Nulo", (f"Sin bloqueo completo: la cadera llegó a {hip:.0f}° "
                            f"y se requiere {DEADLIFT_MIN_HIP}° o más.")
        return "Bueno", None
    return "Nulo", "Tipo de levantamiento desconocido."


def evaluate_lift_metrics(lift_type, metrics):
    return explain_lift_metrics(lift_type, metrics)[0]


def serialize_landmarks(landmarks):
    return [
        {
            "id": idx,
            "x": point.x,
            "y": point.y,
            "z": point.z,
            "visibility": getattr(point, "visibility", None),
            "presence": getattr(point, "presence", None),
        }
        for idx, point in enumerate(landmarks)
    ]


def draw_pose_overlay(frame_bgr, landmarks, metrics, result_label=None, overlay_info=None, show_text=True):
    h, w = frame_bgr.shape[:2]
    for start, end in POSE_CONNECTIONS:
        p1 = landmarks[start]
        p2 = landmarks[end]
        x1, y1 = int(p1.x * w), int(p1.y * h)
        x2, y2 = int(p2.x * w), int(p2.y * h)
        cv2.line(frame_bgr, (x1, y1), (x2, y2), (0, 220, 120), 2)
    for point in landmarks:
        x, y = int(point.x * w), int(point.y * h)
        cv2.circle(frame_bgr, (x, y), 3, (0, 90, 255), -1)

    if not show_text:
        return frame_bgr

    knee_angle = metrics.get("knee_angle")
    hip_angle = metrics.get("hip_angle")
    elbow_angle = metrics.get("elbow_angle")
    back_angle = metrics.get("back_angle")

    cv2.putText(
        frame_bgr,
        f"Rodilla: {knee_angle:.1f}" if knee_angle is not None else "Rodilla: -",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame_bgr,
        f"Cadera: {hip_angle:.1f}" if hip_angle is not None else "Cadera: -",
        (10, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame_bgr,
        f"Codo: {elbow_angle:.1f}" if elbow_angle is not None else "Codo: -",
        (10, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2,
    )
    line = 100
    if back_angle is not None:
        cv2.putText(
            frame_bgr,
            f"Espalda: {back_angle:.1f}",
            (10, line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        line += 25
    if result_label:
        cv2.putText(
            frame_bgr,
            f"Resultado: {result_label}",
            (10, line),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 120) if result_label == "Bueno" else (0, 120, 220),
            2,
        )
        line += 25
    if overlay_info:
        if overlay_info.get("exercise"):
            cv2.putText(
                frame_bgr,
                LIFT_LABELS.get(overlay_info["exercise"], overlay_info["exercise"]),
                (10, line),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            line += 25
        if overlay_info.get("phase"):
            cv2.putText(
                frame_bgr,
                f"Fase: {PHASE_LABELS.get(overlay_info['phase'], overlay_info['phase'])}",
                (10, line),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            line += 25
        if overlay_info.get("status"):
            cv2.putText(
                frame_bgr,
                f"Estado: {STATUS_LABELS.get(overlay_info['status'], overlay_info['status'])}",
                (10, line),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 220, 120) if overlay_info["status"] == "VALIDO" else (0, 120, 220),
                2,
            )
            line += 25
        extra_lines = overlay_info.get("lines", [])
        for text in extra_lines:
            cv2.putText(
                frame_bgr,
                text,
                (10, line),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
            )
            line += 22
    return frame_bgr


REQUIREMENT_BAR_HOLD_SECONDS = 0.8


def requirement_met(lift_type, metrics):
    """Indica si los ángulos de ESTE frame cumplen el requisito del levantamiento."""
    knee, hip, elbow = metrics.get("knee_angle"), metrics.get("hip_angle"), metrics.get("elbow_angle")
    if lift_type == "Squat":
        thigh = metrics.get("thigh_angle")
        return (knee is not None and knee <= SQUAT_MAX_KNEE
                and (thigh is None or thigh >= THIGH_MIN_ANGLE))
    if lift_type == "Deadlift":
        return (hip is not None and hip >= DEADLIFT_MIN_HIP
                and (knee is None or knee >= DEADLIFT_MIN_HIP))
    if lift_type == "Bench":
        return elbow is not None and elbow <= BENCH_MAX_ELBOW
    return False


def _average_y(landmarks, indexes, min_visibility=0.35):
    ys = [landmarks[i].y for i in indexes if getattr(landmarks[i], "visibility", 1.0) >= min_visibility]
    return sum(ys) / len(ys) if ys else None


def draw_requirement_bar(frame_bgr, landmarks, lift_type):
    """Barra verde horizontal a la altura que marca el requisito cumplido:
    caderas/glúteo en sentadilla y peso muerto, muñecas (barra) en levantamiento en banco."""
    if lift_type == "Bench":
        anchor = (15, 16)                 # muñecas
        label = "CODO OK"
    elif lift_type == "Squat":
        anchor = (23, 24)                 # caderas (glúteo) por debajo del umbral de rodilla
        label = "PROFUNDIDAD OK"
    elif lift_type == "Deadlift":
        anchor = (23, 24)                 # caderas extendidas en bloqueo
        label = "BLOQUEO OK"
    else:
        return frame_bgr
    y_norm = _average_y(landmarks, anchor)
    if y_norm is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    xs = [p.x for p in landmarks if getattr(p, "visibility", 1.0) >= 0.35] or [0.5]
    margin = 0.08
    x1 = int(max(0.0, min(xs) - margin) * w)
    x2 = int(min(1.0, max(xs) + margin) * w)
    y = int(min(max(y_norm, 0.0), 1.0) * h)
    thickness = max(5, h // 80)          # la mitad que antes: más discreta
    green = (40, 200, 60)
    overlay = frame_bgr.copy()
    cv2.rectangle(overlay, (x1, y - thickness // 2), (x2, y + thickness // 2), green, -1)
    cv2.addWeighted(overlay, 0.8, frame_bgr, 0.2, 0, dst=frame_bgr)
    # Etiqueta con fondo oscuro para que se lea sobre cualquier imagen.
    (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    text_y = max(text_h + 6, y - thickness)
    cv2.rectangle(frame_bgr, (x1, text_y - text_h - 6), (x1 + text_w + 8, text_y + 4), (20, 20, 20), -1)
    cv2.putText(frame_bgr, label, (x1 + 4, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, green, 2)
    return frame_bgr


def draw_other_person(frame_bgr, landmarks):
    h, w = frame_bgr.shape[:2]
    for start, end in POSE_CONNECTIONS:
        p1, p2 = landmarks[start], landmarks[end]
        cv2.line(frame_bgr, (int(p1.x * w), int(p1.y * h)), (int(p2.x * w), int(p2.y * h)),
                 (150, 150, 150), 1)
    return frame_bgr


def save_deadlift_evidence(frame_bgr, event_type, payload, output_dir="frames"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if event_type == "lockout":
        filename = f"frame_lockout_{timestamp}.jpg"
        result_label = "VALIDO"
    else:
        filename = f"frame_fail_{timestamp}.jpg"
        result_label = "NO_VALIDO"
    image_path = os.path.join(output_dir, filename)
    cv2.imwrite(image_path, frame_bgr)
    payload_with_result = dict(payload)
    payload_with_result["resultado"] = result_label
    json_path = os.path.join(output_dir, filename.replace(".jpg", ".json"))
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload_with_result, fh, ensure_ascii=False, indent=2)
    return image_path, json_path


def save_bench_evidence(frame_bgr, event_type, payload, output_dir="frames"):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if event_type == "lockout":
        filename = f"frame_lockout_{timestamp}.jpg"
        result_label = "PENDIENTE"
    elif event_type == "rack":
        filename = f"frame_rack_{timestamp}.jpg"
        result_label = "VALIDO"
    else:
        filename = f"frame_fail_{timestamp}.jpg"
        result_label = "NO_VALIDO"
    image_path = os.path.join(output_dir, filename)
    cv2.imwrite(image_path, frame_bgr)
    payload_with_result = dict(payload)
    payload_with_result["resultado"] = result_label
    json_path = os.path.join(output_dir, filename.replace(".jpg", ".json"))
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(payload_with_result, fh, ensure_ascii=False, indent=2)
    return image_path, json_path


def save_lift_event_db(athlete_id, lift_type, event_type, image_path, result, reason, metrics, attempt_id=None):
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.execute(
            """
            INSERT INTO lift_events (athlete_id, attempt_id, lift_type, event_type, image_path, result, reason, metrics_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                athlete_id,
                attempt_id,
                lift_type,
                event_type,
                image_path,
                result,
                reason,
                json.dumps(metrics),
                time.strftime("%Y-%m-%d %H:%M:%S"),
            ),
        )
        conn.commit()


# Frecuencia de análisis de videos subidos: suficiente para seguir las fases sin procesar
# cada frame de un video a 60 FPS.
VIDEO_ANALYSIS_FPS = float(os.environ.get("VIDEO_ANALYSIS_FPS", "15"))


def analyze_attempt(video_path, lift_type):
    """Analiza un video subido con el mismo procesamiento que el modo en vivo:
    validación y filtrado de landmarks, timestamps reales del video y, en sentadilla,
    la máquina de estados. Banca y peso muerto conservan sus criterios (explain_lift_metrics)
    pero con extremos robustos en lugar del valor de un solo frame."""
    abs_video_path = os.path.join(os.path.dirname(__file__), video_path.lstrip("/"))
    cap = cv2.VideoCapture(abs_video_path)
    if not cap.isOpened():
        return {
            "ai_result": "Nulo",
            "fail_reason": "No se pudo leer el video.",
            "body_angles": {},
            "image_path": None,
        }

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, int(round(video_fps / VIDEO_ANALYSIS_FPS)))
    process_max_width = vision_config.CameraConfig.from_env().process_max_width
    frame_index = 0
    extremes = {
        "knee_min": StableExtremum("min"), "hip_min": StableExtremum("min"),
        "elbow_min": StableExtremum("min"), "hip_max": StableExtremum("max"),
    }
    sources = {"knee_min": "knee_angle", "hip_min": "hip_angle", "elbow_min": "elbow_angle",
               "hip_max": "hip_angle"}
    key_frame = None
    tracker = SubjectTracker(lost_after_frames=3)
    processor = PoseFrameProcessor()
    detector = StreamPoseDetector()
    squat = SquatStateMachine() if lift_type == "Squat" else None
    squat_result = None
    deadlift = DeadliftState() if lift_type == "Deadlift" else None
    deadlift_result = None
    thigh_lengths = collections.deque()
    base_ts = int(time.monotonic() * 1000)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % stride:
                frame_index += 1
                continue
            # Tiempo real del video (no un intervalo supuesto de 33 ms).
            position_ms = cap.get(cv2.CAP_PROP_POS_MSEC) or frame_index * 1000.0 / video_fps
            frame_index += 1
            frame = vision_config.resize_for_processing(frame, process_max_width)
            try:
                result = detector.detect(frame, base_ts + int(position_ms))
            except RuntimeError as exc:
                pose_logger.error("PoseLandmarker error en analyze_attempt: %s", exc)
                return {
                    "ai_result": "Nulo",
                    "fail_reason": "Análisis automático no disponible en este momento.",
                    "body_angles": {},
                    "image_path": None,
                }
            raw = get_primary_landmarks(result, tracker)
            processed = processor.process(raw, get_world_landmarks(result, raw), t=position_ms / 1000.0,
                                          side="auto" if (squat or deadlift) else "left")
            if processed is None:
                continue
            frame_metrics = lift_angles(lift_type, processed, frame.shape, thigh_lengths, position_ms / 1000.0)
            for key, extremum in extremes.items():
                extremum.add(frame_metrics.get(sources[key]))
            if squat and not squat.finished:
                previous_min = squat.depth.value
                squat_result = squat.update(frame_metrics, int(position_ms))
                deeper = squat.depth.value is not None and (previous_min is None or squat.depth.value < previous_min)
                if deeper or key_frame is None:
                    key_frame = draw_pose_overlay(frame.copy(), processed.landmarks, frame_metrics)
            elif deadlift and deadlift.status == "PENDIENTE":
                deadlift_result = deadlift.update(frame_metrics, int(position_ms))
                if deadlift_result.event in {"lockout", "fail"} or key_frame is None:
                    key_frame = draw_pose_overlay(frame.copy(), processed.landmarks, frame_metrics)
            elif key_frame is None:
                key_frame = draw_pose_overlay(frame.copy(), processed.landmarks, frame_metrics)
    finally:
        cap.release()
        detector.close()

    metrics = {key: extremum.value for key, extremum in extremes.items()}
    metrics["valid_samples"] = {key: extremum.samples for key, extremum in extremes.items()}
    metrics["quality"] = processor.stats.summary()

    if key_frame is None:
        return {
            "ai_result": "Nulo",
            "fail_reason": "No se detectó al atleta en el video.",
            "body_angles": metrics,
            "image_path": None,
        }

    image_path = save_frame_image(key_frame, "attempt")

    if squat:
        metrics["knee_min"] = squat.depth.value
        if squat_result is not None and squat_result.status in {"VALIDO", "NO_VALIDO"}:
            ai_result = "Bueno" if squat_result.status == "VALIDO" else "Nulo"
            fail_reason = squat_result.reason
            metrics["evaluable"] = squat.evaluable
        else:
            # El video terminó sin volver a la posición de pie.
            ai_result, fail_reason = "Nulo", "La sentadilla no terminó con el bloqueo (de pie) dentro del video."
            metrics["evaluable"] = squat.depth.value is not None
        metrics["phase"] = squat.phase.value
    elif deadlift:
        if deadlift.status in {"VALIDO", "NO_VALIDO"}:
            ai_result = "Bueno" if deadlift.status == "VALIDO" else "Nulo"
            fail_reason = deadlift.reason
        else:
            ai_result, fail_reason = "Nulo", "El peso muerto no llegó al bloqueo dentro del video."
        metrics["phase"] = deadlift.phase.value
    else:
        ai_result, fail_reason = explain_lift_metrics(lift_type, metrics)
    return {
        "ai_result": ai_result,
        "fail_reason": fail_reason,
        "body_angles": metrics,
        "image_path": image_path,
    }


CAMERA_DEVICE_PRIORITY = vision_config.LINUX_DEVICE_PRIORITY


def open_camera(preferred=None):
    """Abre la cámara según la configuración (CAMERA_* en vision_config). Devuelve el VideoCapture."""
    return open_camera_with_info(preferred)[0]


def open_camera_with_info(preferred=None):
    return vision_config.open_camera(preferred)


def get_camera(preferred=None):
    return open_camera(preferred)


@app.route("/")
def home():
    if require_login():
        return redirect("/login")
    status = request.args.get("status")
    with SessionLocal() as db:
        athletes = db.query(Athlete).order_by(Athlete.last_name.asc()).all()
    return render_template(
        "camera.html",
        username=session.get("user"),
        active_page="camera",
        page_title="Panel",
        status=status,
        athletes=athletes,
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    company_logo = "/static/images/evolution-machine.jpg" if os.path.isfile(
        os.path.join(app.static_folder, "images", "evolution-machine.jpg")
    ) else None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        user = get_user(username)
        if user and user["is_active"] and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user"] = username
            return redirect("/dashboard")
        return render_template("login.html", error="Credenciales invalidas.", company_logo=company_logo)
    return render_template("login.html", error=None, company_logo=company_logo)


@app.route("/register", methods=["GET", "POST"])
def register():
    if require_login():
        return redirect("/login")
    if get_user(session["user"])["role"] != "admin":
        abort(403)
    return redirect("/settings")


@app.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect("/login")


@app.route("/dashboard")
def dashboard():
    if require_login():
        return redirect("/login")
    athlete_id = request.args.get("athlete_id", type=int)
    lift_type = request.args.get("lift_type", "")
    if lift_type not in {"Squat", "Bench", "Deadlift"}:
        lift_type = ""
    with SessionLocal() as db:
        athletes = db.query(Athlete).order_by(Athlete.last_name, Athlete.first_name).all()
        query = db.query(Attempt, Athlete).join(Athlete, Athlete.id == Attempt.athlete_id)
        if athlete_id is not None:
            query = query.filter(Attempt.athlete_id == athlete_id)
        if lift_type:
            query = query.filter(Attempt.lift_type == lift_type)
        records = query.order_by(Attempt.id.asc()).all()
    counts = {"Bueno": 0, "Nulo": 0, "Sin evaluar": 0}
    groups = {}
    trend = []
    good = evaluated = 0
    for attempt, athlete in records:
        result = attempt.ai_result if attempt.ai_result in counts else "Sin evaluar"
        counts[result] += 1
        key = (athlete.id, attempt.lift_type)
        if key not in groups:
            groups[key] = {"athlete_id": athlete.id, "athlete": f"{athlete.first_name} {athlete.last_name}",
                           "movement": attempt.lift_type, "Bueno": 0, "Nulo": 0, "Sin evaluar": 0}
        groups[key][result] += 1
        if result in {"Bueno", "Nulo"}:
            evaluated += 1
            good += int(result == "Bueno")
            trend.append({"attempt": attempt.id, "rate": round(good * 100 / evaluated, 1)})
    ordered_groups = sorted(
        groups.values(),
        key=lambda group: (-(group["Bueno"] + group["Nulo"] + group["Sin evaluar"]),
                           group["athlete"].casefold(), group["athlete_id"], group["movement"]),
    )
    statistics = {"counts": counts, "groups": ordered_groups, "trend": trend[-30:],
                  "total": len(records), "evaluated": evaluated,
                  "success_rate": round(good * 100 / evaluated, 1) if evaluated else None}
    return render_template(
        "dashboard.html", username=session.get("user"), active_page="dashboard", page_title="Inicio",
        attempts=list(reversed(records[-5:])), athletes=athletes, athlete_id=athlete_id,
        lift_type=lift_type, statistics=statistics,
    )


@app.route("/results")
def results():
    if require_login():
        return redirect("/login")
    athlete_id = request.args.get("athlete_id", type=int)
    lift_type = request.args.get("lift_type", "")
    result = request.args.get("result", "")
    if lift_type not in {"Squat", "Bench", "Deadlift"}:
        lift_type = ""
    if result not in {"Bueno", "Nulo", "Sin evaluar"}:
        result = ""
    page = max(1, request.args.get("page", 1, type=int))
    per_page = 20
    with SessionLocal() as db:
        athletes = db.query(Athlete).order_by(Athlete.last_name, Athlete.first_name).all()
        query = db.query(Attempt, Athlete).join(Athlete, Athlete.id == Attempt.athlete_id)
        if athlete_id is not None:
            query = query.filter(Attempt.athlete_id == athlete_id)
        if lift_type:
            query = query.filter(Attempt.lift_type == lift_type)
        if result:
            query = query.filter(Attempt.ai_result == result)
        total = query.count()
        pages = max(1, (total + per_page - 1) // per_page)
        page = min(page, pages)
        attempts = query.order_by(Attempt.id.desc()).offset((page - 1) * per_page).limit(per_page).all()
        summary = query.with_entities(
            Athlete.id, Athlete.first_name, Athlete.last_name, Athlete.document_id,
            Attempt.lift_type,
            func.count(Attempt.id).label("total"),
            func.sum(case((Attempt.ai_result == "Bueno", 1), else_=0)).label("good"),
            func.sum(case((Attempt.ai_result == "Nulo", 1), else_=0)).label("null"),
            func.sum(case((Attempt.ai_result == "Sin evaluar", 1), else_=0)).label("unevaluated"),
        ).group_by(Athlete.id, Athlete.first_name, Athlete.last_name, Athlete.document_id, Attempt.lift_type
                   ).order_by(Athlete.last_name, Athlete.first_name, Athlete.id, Attempt.lift_type).all()
    return render_template(
        "results.html", username=session.get("user"), active_page="results", page_title="Resultados",
        athletes=athletes, attempts=attempts, summary=summary, total=total, page=page, pages=pages,
        athlete_id=athlete_id, lift_type=lift_type, selected_result=result,
    )


def _evaluable_attempts(db, lift_type=""):
    query = db.query(Attempt).filter(Attempt.video_path != "")
    if lift_type:
        query = query.filter(Attempt.lift_type == lift_type)
    return query


@app.route("/evaluation", methods=["GET", "POST"])
def evaluation():
    """Valoración a ciegas: el juez ve el video y decide sin conocer el resultado del sistema."""
    if require_login():
        return redirect("/login")
    user = get_user(session["user"])
    lift_type = request.values.get("lift_type", "")
    if lift_type not in LIFT_LABELS:
        lift_type = ""
    if request.method == "POST":
        attempt_id = request.form.get("attempt_id", type=int)
        decision = request.form.get("decision", "")
        if decision not in agreement.DECISIONS or attempt_id is None:
            abort(400)
        with SessionLocal() as db:
            if db.get(Attempt, attempt_id) is None:
                abort(404)
            row = db.query(JudgeEvaluation).filter_by(attempt_id=attempt_id, user_id=user["id"]).first()
            if row is None:
                db.add(JudgeEvaluation(attempt_id=attempt_id, user_id=user["id"], decision=decision))
            else:
                row.decision = decision
                row.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            db.commit()
        return redirect(url_for("evaluation", lift_type=lift_type))
    with SessionLocal() as db:
        judged = db.query(JudgeEvaluation.attempt_id).filter(JudgeEvaluation.user_id == user["id"])
        requested = request.args.get("attempt_id", type=int)
        base = _evaluable_attempts(db, lift_type)
        if requested is not None:
            attempt = base.filter(Attempt.id == requested).first()
        else:
            attempt = base.filter(~Attempt.id.in_(judged)).order_by(Attempt.id).first()
        total = base.count()
        done = base.filter(Attempt.id.in_(judged)).count()
        mine = (db.query(JudgeEvaluation, Attempt).join(Attempt, Attempt.id == JudgeEvaluation.attempt_id)
                .filter(JudgeEvaluation.user_id == user["id"]).order_by(JudgeEvaluation.id.desc()).limit(10).all())
        current = None
        if attempt is not None:
            row = db.query(JudgeEvaluation).filter_by(attempt_id=attempt.id, user_id=user["id"]).first()
            current = row.decision if row else None
    return render_template(
        "evaluation.html", username=session.get("user"), active_page="evaluation",
        page_title="Valoración de jueces", attempt=attempt, current=current, total=total, done=done,
        mine=mine, lift_type=lift_type, lift_labels=LIFT_LABELS,
    )


def _agreement_rows(db):
    votes = {}
    for attempt_id, decision in db.query(JudgeEvaluation.attempt_id, JudgeEvaluation.decision):
        votes.setdefault(attempt_id, []).append(decision)
    rows = []
    for attempt in _evaluable_attempts(db).order_by(Attempt.id):
        attempt_votes = votes.get(attempt.id, [])
        rows.append({
            "id": attempt.id, "lift_type": attempt.lift_type, "ai_result": attempt.ai_result,
            "votes": attempt_votes, "reference": agreement.reference_decision(attempt_votes),
            "created_at": attempt.created_at, "blind": bool(attempt.clean_video_path),
        })
    return rows


@app.route("/agreement")
def agreement_report():
    """Concordancia entre el sistema y la evaluación de referencia (fase de verificación)."""
    if require_login():
        return redirect("/login")
    with SessionLocal() as db:
        rows = _agreement_rows(db)
    report = agreement.build_report(rows)
    return render_template(
        "agreement.html", username=session.get("user"), active_page="agreement",
        page_title="Concordancia", report=report, rows=rows, lift_labels=LIFT_LABELS,
        level=agreement.kappa_level, criteria={
            "accuracy": agreement.MIN_ACCURACY, "f1": agreement.MIN_F1, "kappa": agreement.MIN_KAPPA},
    )


@app.route("/agreement.csv")
def agreement_csv():
    """Datos por intento para anexar al informe (una fila por intento)."""
    if require_login():
        return redirect("/login")
    with SessionLocal() as db:
        rows = _agreement_rows(db)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["intento", "levantamiento", "fecha", "resultado_sistema", "valoraciones_bueno",
                     "valoraciones_nulo", "referencia_mayoria", "coincide", "video_sin_dibujos"])
    for row in rows:
        good = row["votes"].count("Bueno")
        null = row["votes"].count("Nulo")
        matches = "" if row["reference"] is None or row["ai_result"] not in agreement.DECISIONS \
            else ("si" if row["reference"] == row["ai_result"] else "no")
        writer.writerow([row["id"], LIFT_LABELS.get(row["lift_type"], row["lift_type"]), row["created_at"] or "",
                         row["ai_result"], good, null, row["reference"] or "", matches,
                         "si" if row["blind"] else "no"])
    return Response("\ufeff" + out.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=concordancia.csv"})


@app.route("/settings", methods=["GET", "POST"])
def settings():
    if require_login():
        return redirect("/login")
    current_user = get_user(session["user"])
    is_admin = current_user["role"] == "admin"
    error = None
    status_code = 200
    if request.method == "POST":
        if not is_admin:
            abort(403)
        action = request.form.get("action")
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "user")
        user_id = request.form.get("user_id", type=int)
        with closing(sqlite3.connect(DB_PATH)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("BEGIN IMMEDIATE")
            target = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            if action not in {"create", "update", "toggle"}:
                error = "Acción inválida."
            elif action != "create" and not target:
                error = "El usuario no existe."
            elif action in {"create", "update"} and (not username or len(username) > 80 or role not in {"admin", "user"}):
                error = "Indica un usuario de hasta 80 caracteres y un permiso válido."
            elif action == "create" and not password:
                error = "La contraseña es obligatoria para crear un usuario."
            elif password and len(password) < 8:
                error = "La contraseña debe tener al menos 8 caracteres."
            elif target and target["id"] == current_user["id"] and (action == "toggle" or role != "admin"):
                error = "No puedes desactivar tu propia cuenta ni quitarte el permiso de administrador."
            if not error:
                try:
                    if action == "create":
                        conn.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                                     (username, generate_password_hash(password), role))
                    elif action == "update":
                        conn.execute("UPDATE users SET username = ?, role = ? WHERE id = ?", (username, role, user_id))
                        if password:
                            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (generate_password_hash(password), user_id))
                    else:
                        conn.execute("UPDATE users SET is_active = ? WHERE id = ?", (int(not target["is_active"]), user_id))
                    conn.commit()
                    if action == "update" and user_id == current_user["id"]:
                        session["user"] = username
                    flash("Usuario creado." if action == "create" else "Usuario actualizado." if action == "update" else "Estado de acceso actualizado.")
                    return redirect("/settings")
                except sqlite3.IntegrityError:
                    conn.rollback()
                    error = "El nombre de usuario ya existe."
        status_code = 400
    with closing(sqlite3.connect(DB_PATH)) as conn, conn:
        conn.row_factory = sqlite3.Row
        users = conn.execute("SELECT id, username, role, is_active FROM users ORDER BY id").fetchall() if is_admin else []
    return render_template(
        "settings.html", username=session.get("user"), active_page="settings",
        page_title="Configuración", users=users, is_admin=is_admin,
        current_user_id=current_user["id"], error=error,
    ), status_code


@app.route("/athletes/new", methods=["GET", "POST"])
def athlete_create():
    if require_login():
        return redirect("/login")
    status = request.args.get("status")
    if request.method == "POST":
        form_data = {
            "document_id": request.form.get("document_id", "").strip(),
            "first_name": request.form.get("first_name", "").strip(),
            "last_name": request.form.get("last_name", "").strip(),
            "age": request.form.get("age", "").strip(),
            "sex": request.form.get("sex", "").strip(),
            "body_weight": request.form.get("body_weight", "").strip(),
            "category": request.form.get("category", "").strip(),
            "level": request.form.get("level", "").strip(),
            "years_training": request.form.get("years_training", "").strip(),
            "notes": request.form.get("notes", "").strip(),
        }
        errors = []
        for field, label in (
            ("document_id", "ID"),
            ("first_name", "Nombre"),
            ("last_name", "Apellido"),
            ("age", "Edad"),
            ("sex", "Sexo"),
            ("body_weight", "Peso corporal"),
            ("category", "Categoria"),
            ("level", "Nivel"),
            ("years_training", "Anos entrenando"),
        ):
            if not form_data[field]:
                errors.append(f"{label} es obligatorio.")

        age = None
        if form_data["age"]:
            try:
                age = int(form_data["age"])
                if age <= 0:
                    errors.append("Edad debe ser un numero positivo.")
            except ValueError:
                errors.append("Edad debe ser un numero valido.")

        body_weight = None
        if form_data["body_weight"]:
            try:
                body_weight = float(form_data["body_weight"])
                if body_weight <= 0:
                    errors.append("Peso corporal debe ser un numero positivo.")
            except ValueError:
                errors.append("Peso corporal debe ser un numero valido.")

        years_training = None
        if form_data["years_training"]:
            try:
                years_training = int(form_data["years_training"])
                if years_training < 0:
                    errors.append("Anos entrenando no puede ser negativo.")
            except ValueError:
                errors.append("Anos entrenando debe ser un numero valido.")

        if not errors:
            with SessionLocal() as db:
                db.add(
                    Athlete(
                        document_id=form_data["document_id"],
                        first_name=form_data["first_name"],
                        last_name=form_data["last_name"],
                        age=age,
                        sex=form_data["sex"],
                        body_weight=body_weight,
                        category=form_data["category"],
                        level=form_data["level"],
                        years_training=years_training,
                        notes=form_data["notes"] or None,
                    )
                )
                db.commit()
            return redirect("/athletes/new?status=Atleta+registrado+correctamente.")

        return render_template(
            "athlete_create.html",
            username=session.get("user"),
            active_page="athlete_create",
            page_title="Agregar atleta",
            status=None,
            form_data=form_data,
            errors=errors,
        )

    return render_template(
        "athlete_create.html",
        username=session.get("user"),
        active_page="athlete_create",
        page_title="Agregar atleta",
        status=status,
        form_data={},
        errors=[],
    )


@app.route("/attempts/auto", methods=["POST"])
def attempt_auto():
    if require_login():
        return jsonify(error="unauthorized"), 401
    athlete_id = request.form.get("athlete_id", "").strip()
    lift_type = request.form.get("lift_type", "").strip()
    video_file = request.files.get("video")

    errors = []
    if not athlete_id:
        errors.append("Atleta es obligatorio.")
    if not lift_type:
        errors.append("Tipo es obligatorio.")
    if not video_file or not video_file.filename:
        errors.append("Video es obligatorio.")

    try:
        athlete_id_int = int(athlete_id)
    except ValueError:
        errors.append("Atleta invalido.")
        athlete_id_int = None

    valid_types = {"Squat", "Bench", "Deadlift"}
    if lift_type and lift_type not in valid_types:
        errors.append("Tipo no es valido.")

    if errors:
        return jsonify(error="; ".join(errors)), 400

    with SessionLocal() as db:
        if not db.get(Athlete, athlete_id_int):
            return jsonify(error="Atleta no existe."), 400

    video_path = save_video_blob(video_file)
    if not video_path:
        return jsonify(error="No se pudo guardar el video."), 400

    analysis = analyze_attempt(video_path, lift_type)
    analysis["fail_reason"] = public_reason(analysis["fail_reason"])
    image_path = analysis["image_path"]
    if not image_path:
        image_path = save_frame_image(np.zeros((480, 640, 3), dtype=np.uint8), "fallback")

    with SessionLocal() as db:
        attempt = Attempt(
            athlete_id=athlete_id_int,
            lift_type=lift_type,
            weight=None,
            video_path=video_path,
            clean_video_path=video_path,   # el video subido es el original, sin dibujos
            image_path=image_path,
            ai_result=analysis["ai_result"],
            fail_reason=analysis["fail_reason"],
            body_angles=json.dumps(analysis["body_angles"]),
        )
        db.add(attempt)
        db.commit()
        attempt_id = attempt.id

    return jsonify(
        attempt_id=attempt_id,
        ai_result=analysis["ai_result"],
        fail_reason=analysis["fail_reason"],
        body_angles=analysis["body_angles"],
        image_path=image_path,
    )


def publish_pose_result(owner, **values):
    with LATEST_POSE_RESULT_LOCK:
        LATEST_POSE_RESULTS[owner] = {**EMPTY_POSE_RESULT, "updated_at": time.time(), **values}


def _angles_3d_summary(processed):
    """Ángulos 3D estimados y su diferencia con los 2D, solo como referencia comparativa."""
    if processed is None or processed.world_landmarks is None:
        return {}
    return {
        "angles_3d": {name: processed.angles.get(f"{name}_3d")
                      for name in ("knee_angle", "hip_angle", "elbow_angle", "shoulder_angle")},
        "angle_diff_2d_3d": processed.angle_diffs,
    }


class LivePoseSession:
    """Análisis en vivo frame a frame, sin importar de dónde vengan los frames:
    la webcam del servidor (/pose/stream) o la cámara del celular (/api/pose/frame)."""

    def __init__(self, owner, lift_type=None, athlete_id=None, view=None, recording=None,
                 camera_info=None, key=None):
        self.owner = owner
        self.lift_type = lift_type
        self.athlete_id = athlete_id
        self.recording = recording
        self.camera_info = camera_info or {}
        self.key = key
        self.process_max_width = vision_config.CameraConfig.from_env().process_max_width
        self.timer = vision_config.StreamTimer()
        self.detector = StreamPoseDetector()
        self.processor = PoseFrameProcessor()
        self.deadlift_state = DeadliftState()
        self.bench_state = BenchStateMachine(view=view or "frontal")
        self.squat_state = SquatStateMachine()
        self.tracker = SubjectTracker(lift_type=lift_type)
        self.was_locked = False
        self.requirement_met_at = None
        self.frame_size = None
        self.last_seen = time.monotonic()
        self.lock = threading.Lock()
        self.closed = False
        self.overlay = {}
        self.thigh_lengths = collections.deque()   # (t, largo del muslo) de los últimos segundos
        self.max_seq = None        # último número de frame admitido (cámara del celular)
        self.processed_seq = None  # último número de frame analizado

    def process(self, frame):
        """Analiza un frame y devuelve el frame dibujado. Publica el resultado del usuario."""
        self.last_seen = time.monotonic()
        # Timestamp real de captura (no se asume que la cámara mantenga 30 FPS).
        t_capture, timestamp_ms = self.timer.capture()
        frame = vision_config.resize_for_processing(frame, self.process_max_width)
        # El video grabado necesita un tamaño fijo (por ejemplo, si el celular gira).
        if self.frame_size is None:
            self.frame_size = (frame.shape[1], frame.shape[0])
        elif (frame.shape[1], frame.shape[0]) != self.frame_size:
            frame = cv2.resize(frame, self.frame_size)
        # Copia sin dibujos para el video que valoran los jueces.
        clean_frame = frame.copy() if self.recording is not None else None
        subject = None
        others = []
        requirement_shown = False
        has_pose = False
        metrics = {"knee_angle": None, "hip_angle": None, "elbow_angle": None}
        landmark_data = []
        result_label = None
        overlay_info = None
        pose_error = None
        reason = None
        with LATEST_POSE_RESULT_LOCK:
            has_request = self.owner in POSE_TARGET_REQUESTS
            target = POSE_TARGET_REQUESTS.pop(self.owner, None)
        if has_request:
            if target is None:
                self.tracker.clear_target()
            else:
                self.tracker.request_target(*target)
        try:
            pose_result = self.detector.detect(frame, timestamp_ms)
            raw_landmarks = get_primary_landmarks(pose_result, self.tracker)
            # Persona nueva (o elegida a mano): los filtros no deben arrastrar a la anterior.
            if self.tracker.locked and (not self.was_locked or has_request):
                self.processor.reset()
            self.was_locked = self.tracker.locked
            # Las demás personas se dibujan en gris para que se vea a quién se sigue.
            others = [other for other in self.tracker.last_candidates if other is not raw_landmarks]
            for other in others:
                draw_other_person(frame, other)
            processed = self.processor.process(
                raw_landmarks, get_world_landmarks(pose_result, raw_landmarks), t=t_capture,
                side="auto" if self.lift_type in {"Squat", "Deadlift"} else "left",
            )
            if processed:
                has_pose = True
                # Landmarks validados y filtrados: los no confiables llegan con visibilidad 0.
                landmarks = processed.landmarks
                subject = landmarks
                landmark_data = serialize_landmarks(landmarks)
                if self.recording is not None and self.recording.arming:
                    # Cuenta regresiva: lo que pase junto al celular no cuenta.
                    self.squat_state.reset()
                    self.deadlift_state.reset()
                angles = lift_angles(self.lift_type, processed, frame.shape, self.thigh_lengths, t_capture)
                if self.lift_type == "Deadlift":
                    deadlift_result = evaluate_deadlift(angles, timestamp_ms, self.deadlift_state)
                    metrics = deadlift_result.metrics
                    reason = deadlift_result.reason
                    overlay_info = {
                        "exercise": "Deadlift",
                        "phase": deadlift_result.phase.value,
                        "status": deadlift_result.status,
                    }
                    result_label = (
                        "Bueno" if deadlift_result.status == "VALIDO"
                        else "Nulo" if deadlift_result.status == "NO_VALIDO" else None
                    )
                elif self.lift_type == "Bench":
                    bench_result = self.bench_state.update(landmarks, timestamp_ms)
                    metrics = bench_result.metrics
                    reason = bench_result.reason
                    overlay_info = {
                        "exercise": "Bench",
                        "phase": bench_result.phase.value,
                        "status": bench_result.status,
                        "lines": [
                            f"Wrist norm: {metrics.get('wrist_height_norm', None):.3f}"
                            if metrics.get("wrist_height_norm") is not None
                            else "Wrist norm: -",
                            f"Scale len: {metrics.get('scale_len', None):.3f}"
                            if metrics.get("scale_len") is not None
                            else "Scale len: -",
                            f"Elbow L: {metrics.get('elbow_angle_l', None):.1f}"
                            if metrics.get("elbow_angle_l") is not None
                            else "Elbow L: -",
                            f"Elbow R: {metrics.get('elbow_angle_r', None):.1f}"
                            if metrics.get("elbow_angle_r") is not None
                            else "Elbow R: -",
                            f"Motivo: {bench_result.reason}"
                            if bench_result.reason
                            else "",
                        ],
                    }
                    result_label = (
                        "Bueno" if bench_result.status == "VALIDO"
                        else "Nulo" if bench_result.status == "NO_VALIDO" else None
                    )
                elif self.lift_type == "Squat":
                    squat_result = self.squat_state.update(angles, timestamp_ms)
                    metrics = squat_result.metrics
                    reason = squat_result.reason
                    overlay_info = {
                        "exercise": "Squat",
                        "phase": squat_result.phase.value,
                        "status": squat_result.status,
                    }
                    result_label = (
                        "Bueno" if squat_result.status == "VALIDO"
                        else "Nulo" if squat_result.status == "NO_VALIDO" else None
                    )
                else:
                    metrics = dict(processed.angles)
                metrics = {**metrics, **_angles_3d_summary(processed)}
                frame = draw_pose_overlay(
                    frame, landmarks, metrics, result_label=result_label, overlay_info=overlay_info,
                    show_text=False,
                )
                # La barra verde se mantiene un instante para que se alcance a ver.
                now = time.monotonic()
                if requirement_met(self.lift_type, metrics):
                    self.requirement_met_at = now
                if self.requirement_met_at is not None and now - self.requirement_met_at <= REQUIREMENT_BAR_HOLD_SECONDS:
                    frame = draw_requirement_bar(frame, landmarks, self.lift_type)
                    requirement_shown = True
        except RuntimeError as exc:
            pose_logger.error("PoseLandmarker error en LivePoseSession: %s", exc)
            pose_error = "Análisis automático no disponible en este momento."

        if self.recording:
            self.recording.process(
                frame, has_pose, metrics,
                phase=(overlay_info or {}).get("phase"),
                status=(overlay_info or {}).get("status"), reason=reason, clean_frame=clean_frame,
            )
            saved_result = self.recording.snapshot().get("result")
            result_label = saved_result["ai_result"] if saved_result and self.recording.mode == "automatic" else None


        self.timer.processed(t_capture)
        self.overlay = {
            "subject": _overlay_points(subject),
            "others": [_overlay_points(other) for other in others],
            "requirement": {"shown": requirement_shown, "label": REQUIREMENT_LABELS.get(self.lift_type)},
            "result": result_label,
            "phase": PHASE_LABELS.get(overlay_info.get("phase"), overlay_info.get("phase")) if overlay_info else None,
        }
        arm_remaining = self.recording.arm_remaining if self.recording is not None else 0
        if arm_remaining > 0:
            self.overlay["phase"] = f"ALÉJATE: EMPIEZA EN {math.ceil(arm_remaining)}"
        # Estado por usuario para consultas JSON en /api/pose/latest.
        publish_pose_result(
            self.owner, timestamp_ms=timestamp_ms, has_pose=has_pose, body_angles=metrics,
            landmarks=landmark_data, lift_type=self.lift_type or "", athlete_id=self.athlete_id,
            phase=(overlay_info or {}).get("phase"),
            status=(overlay_info or {}).get("status"), reason=reason,
            result=result_label, error=pose_error,
            people=len(self.tracker.last_candidates), manual_target=self.tracker.manual,
            tracking=self.tracker.locked,
            performance={**self.timer.summary(), "camera": self.camera_info, "model": POSE_MODEL_VARIANT},
            quality=self.processor.stats.summary(),
        )
        return frame

    def close(self, reason="La cámara se detuvo antes de completar la grabación"):
        if self.closed:
            return
        self.closed = True
        self.detector.close()
        pose_logger.info("Sesión de pose cerrada: %s; calidad: %s",
                         self.timer.summary(), self.processor.stats.summary())
        if self.recording:
            self.recording.finish(reason=reason)


LEG_SIDES = ((23, 25, 27), (24, 26, 28))   # cadera, rodilla y tobillo de cada lado


def legs_in_frame(landmarks, min_visibility=0.5, bottom_margin=0.02):
    """True si cadera, rodilla y tobillo de al menos un lado están dentro de la imagen."""
    def inside(point):
        return (getattr(point, "visibility", 1.0) >= min_visibility
                and 0.0 <= point.x <= 1.0 and 0.0 <= point.y <= 1.0 - bottom_margin)
    if len(landmarks) <= max(LEG_SIDES[1]):
        return True   # sin los puntos de las piernas no hay nada que filtrar
    return any(all(inside(landmarks[i]) for i in side) for side in LEG_SIDES)


def lift_angles(lift_type, processed, shape, thigh_lengths, t):
    """Ángulos del frame más las medidas de posición que usan las reglas:
    inclinación del muslo (sentadilla) y altura de las manos (peso muerto)."""
    angles = dict(processed.angles)
    landmarks = processed.landmarks
    if len(landmarks) <= max(LEG_SIDES[1]):
        return angles
    side = angles.get("side")
    if lift_type == "Squat":
        other_side = "right" if side == "left" else "left"
        angles["knee_angle_other"] = compute_joint_angles(landmarks, side=other_side).get("knee_angle")
        vector = thigh_vector(landmarks, side, shape)
        if vector is not None:
            thigh_lengths.append((t, math.hypot(*vector)))
        while thigh_lengths and t - thigh_lengths[0][0] > THIGH_REFERENCE_SECONDS:
            thigh_lengths.popleft()
        reference = max((length for _, length in thigh_lengths), default=None)
        angles["thigh_angle"] = thigh_angle(vector, reference)
    elif lift_type == "Deadlift":
        angles["hands_below_knee"] = hands_below_knee(landmarks, side)
    # Piernas fuera de la imagen (persona pegada a la cámara): MediaPipe las inventa.
    if not legs_in_frame(landmarks):
        for key in ("knee_angle", "hip_angle", "knee_angle_other", "thigh_angle", "hands_below_knee"):
            if key in angles:
                angles[key] = None
    return angles


def hands_below_knee(landmarks, side, min_visibility=0.5):
    """Altura de las manos respecto a la pierna: 0 = a la altura de la rodilla,
    1 = a la altura del tobillo, negativo = por encima de la rodilla."""
    _, knee_i, ankle_i = LEG_SIDES[1] if side == "right" else LEG_SIDES[0]
    knee, ankle = landmarks[knee_i], landmarks[ankle_i]
    wrists = [landmarks[i] for i in (15, 16) if getattr(landmarks[i], "visibility", 1.0) >= min_visibility]
    if not wrists or min(getattr(knee, "visibility", 1.0), getattr(ankle, "visibility", 1.0)) < min_visibility:
        return None
    shin = ankle.y - knee.y
    if shin <= 0.01:
        return None
    wrist_y = max(point.y for point in wrists)   # la mano más baja (sostiene la barra)
    return (wrist_y - knee.y) / shin


THIGH_REFERENCE_SECONDS = 4.0


def thigh_vector(landmarks, side, shape, min_visibility=0.5):
    """(dx, dy) de rodilla a cadera en píxeles, o None si no son confiables."""
    hip_i, knee_i, _ = LEG_SIDES[1] if side == "right" else LEG_SIDES[0]
    hip, knee = landmarks[hip_i], landmarks[knee_i]
    if min(getattr(hip, "visibility", 1.0), getattr(knee, "visibility", 1.0)) < min_visibility:
        return None
    height, width = shape[:2]
    return (hip.x - knee.x) * width, (hip.y - knee.y) * height


def thigh_angle(vector, reference_length):
    """Inclinación del muslo respecto a la horizontal, en grados.

    0° = paralelo al suelo; positivo = la cadera está más abajo que la rodilla.
    Se divide la diferencia de altura entre el largo del muslo medido de pie
    (``reference_length``): así sirve aunque la cámara no esté de costado, cuando el
    muslo se ve acortado al bajar."""
    if vector is None or not reference_length or reference_length < 1:
        return None
    ratio = max(-1.0, min(1.0, vector[1] / reference_length))
    return math.degrees(math.asin(ratio))


PHASE_LABELS = {
    # Sentadilla
    "STANDING": "DE PIE", "DESCENDING": "BAJANDO", "BOTTOM_POSITION": "ABAJO",
    "ASCENDING": "SUBIENDO", "LOCKOUT": "TERMINADO",
    # Peso muerto
    "SETUP": "PREPARACION", "PULL": "SUBIENDO", "DOWN": "BAJANDO",
    # Levantamiento en banco
    "IDLE": "EN ESPERA", "UNRACK": "SALIDA DEL SOPORTE", "DESCENT": "BAJANDO",
    "CHEST": "PAUSA EN EL PECHO", "ASCENT": "SUBIENDO", "RACK": "AL SOPORTE", "END": "TERMINADO",
}
STATUS_LABELS = {"VALIDO": "VALIDO", "NO_VALIDO": "NO VALIDO", "PENDIENTE": "PENDIENTE"}
REQUIREMENT_LABELS = {"Squat": "PROFUNDIDAD OK", "Deadlift": "BLOQUEO OK", "Bench": "CODO OK"}


def _overlay_points(landmarks):
    """Puntos normalizados para que el navegador dibuje el esqueleto sobre su propio video."""
    if not landmarks:
        return None
    return [[round(p.x, 4), round(p.y, 4), round(getattr(p, "visibility", 1.0) or 0.0, 2)]
            for p in landmarks]


def realtime_pose_stream(camera_index=None, lift_type=None, athlete_id=None, view=None, recording=None, owner=None):
    try:
        cap, camera_info = open_camera_with_info(camera_index)
    except RuntimeError as exc:
        pose_logger.warning("No se pudo abrir la cámara: %s", exc)
        if recording:
            recording.finish(reason="No se pudo abrir la cámara")
        publish_pose_result(
            owner, lift_type=lift_type or "", athlete_id=athlete_id,
            body_angles={}, error="Cámara no disponible",
        )
        return

    live = LivePoseSession(owner, lift_type, athlete_id, view, recording, camera_info)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                pose_logger.warning("La cámara dejó de entregar frames; se cierra el stream.")
                break
            frame = live.process(frame)
            ret, jpg = cv2.imencode(".jpg", frame)
            if not ret:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
            )
    finally:
        cap.release()
        live.close()


# Cámara del dispositivo (celular): el navegador envía frames y cada usuario tiene su sesión.
DEVICE_SESSIONS = {}
DEVICE_SESSIONS_LOCK = threading.Lock()
DEVICE_IDLE_SECONDS = 8.0
DEVICE_FRAME_MAX_BYTES = 2 * 1024 * 1024
# Del celular llegan ~10 frames por segundo y codificar un frame vertical cuesta ~65 ms:
# a 20 FPS el video se atrasaba y tardaba varios segundos en cerrarse.
DEVICE_VIDEO_FPS = 10.0
LIFT_TYPES = {"Squat", "Bench", "Deadlift"}


def close_idle_device_sessions(now=None):
    """Cierra las sesiones de celulares que dejaron de enviar frames (y su grabación)."""
    now = time.monotonic() if now is None else now
    with DEVICE_SESSIONS_LOCK:
        idle = [owner for owner, live in DEVICE_SESSIONS.items()
                if now - live.last_seen > DEVICE_IDLE_SECONDS]
        sessions = [DEVICE_SESSIONS.pop(owner) for owner in idle]
    for live in sessions:
        with live.lock:
            live.close(reason="Se perdió la conexión con la cámara del dispositivo")


@app.route("/api/pose/frame", methods=["POST"])
def api_pose_frame():
    """Analiza un frame enviado por la cámara del navegador (por ejemplo, un celular)."""
    if require_login():
        return jsonify(error="unauthorized"), 401
    owner = session.get("user")
    upload = request.files.get("frame")
    if not upload:
        return jsonify(error="Falta el frame."), 400
    data = upload.read(DEVICE_FRAME_MAX_BYTES + 1)
    if len(data) > DEVICE_FRAME_MAX_BYTES:
        return jsonify(error="El frame es demasiado grande."), 413
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify(error="El frame no es una imagen válida."), 400

    lift_type = request.form.get("lift_type", "")
    lift_type = lift_type if lift_type in LIFT_TYPES else ""
    athlete_id = request.form.get("athlete_id") or None
    view = request.form.get("view", "frontal")
    recording = None
    recording_id = request.form.get("recording_id", "")
    if recording_id:
        with RECORDINGS_LOCK:
            recording = RECORDINGS.get(recording_id)
        if not recording or recording.owner != owner:
            return jsonify(error="Grabación no encontrada."), 404
        athlete_id, lift_type = str(recording.athlete_id), recording.lift_type
    # Cambiar de atleta, levantamiento o grabación empieza una sesión de análisis nueva.
    key = (lift_type, athlete_id, recording_id, request.form.get("stream_id", ""))
    # El celular manda varios frames a la vez para no esperar la ida y vuelta de la red:
    # cada uno lleva un número creciente y los que llegan tarde se descartan.
    try:
        seq = int(request.form.get("seq", ""))
    except ValueError:
        seq = None

    close_idle_device_sessions()
    with DEVICE_SESSIONS_LOCK:
        live = DEVICE_SESSIONS.get(owner)
        if seq is not None and live is not None and live.max_seq is not None and seq <= live.max_seq:
            return jsonify(stale=True), 409
        replaced = None
        if live is None or live.key != key:
            replaced = live
            if recording is not None and recording.writer is None:
                recording.video_fps = DEVICE_VIDEO_FPS
            live = LivePoseSession(owner, lift_type, athlete_id, view, recording,
                                   camera_info={"source": "device"}, key=key)
            DEVICE_SESSIONS[owner] = live
        if seq is not None:
            live.max_seq = seq
    if replaced is not None:
        with replaced.lock:
            replaced.close()
    with live.lock:
        if live.closed:
            return jsonify(error="La sesión de cámara se cerró. Intenta de nuevo."), 409
        if seq is not None and live.processed_seq is not None and seq < live.processed_seq:
            return jsonify(stale=True), 409
        live.processed_seq = seq
        live.process(frame)
        overlay = live.overlay
    with LATEST_POSE_RESULT_LOCK:
        latest = dict(LATEST_POSE_RESULTS.get(owner, EMPTY_POSE_RESULT))
    return jsonify(
        overlay=overlay,
        recording=recording.snapshot() if recording else None,
        has_pose=latest.get("has_pose"), people=latest.get("people"),
        manual_target=latest.get("manual_target"), error=latest.get("error"),
    )


@app.route("/api/pose/frame/stop", methods=["POST"])
def api_pose_frame_stop():
    """El navegador apagó su cámara: se cierra la sesión (y su grabación, si la hay)."""
    if require_login():
        return jsonify(error="unauthorized"), 401
    with DEVICE_SESSIONS_LOCK:
        live = DEVICE_SESSIONS.pop(session.get("user"), None)
    if live is not None:
        with live.lock:
            live.close()
    return jsonify(ok=True)


@app.route("/pose/stream")
def pose_stream():
    if require_login():
        return redirect("/login")
    camera_index = request.args.get("camera", default=None, type=str)
    lift_type = request.args.get("lift_type", default="", type=str)
    athlete_id = request.args.get("athlete_id", default=None, type=str)
    view = request.args.get("view", default="frontal", type=str)
    recording_id = request.args.get("recording_id", "")
    recording = None
    if recording_id:
        with RECORDINGS_LOCK:
            recording = RECORDINGS.get(recording_id)
        if not recording or recording.owner != session.get("user"):
            return jsonify(error="Grabación no encontrada"), 404
        athlete_id = str(recording.athlete_id)
        lift_type = recording.lift_type
    return Response(
        realtime_pose_stream(
            camera_index=camera_index,
            lift_type=lift_type,
            athlete_id=athlete_id,
            view=view,
            recording=recording,
            owner=session.get("user"),
        ),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/video_feed")
def video_feed():
    if require_login():
        return redirect("/login")
    camera_index = request.args.get("camera", default=None, type=str)
    lift_type = request.args.get("lift_type", default="", type=str)
    athlete_id = request.args.get("athlete_id", default=None, type=str)
    view = request.args.get("view", default="frontal", type=str)
    return Response(
        realtime_pose_stream(
            camera_index=camera_index,
            lift_type=lift_type,
            athlete_id=athlete_id,
            view=view,
            owner=session.get("user"),
        ),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


def persist_recording(recording, frame, result, reason, metrics):
    reason = public_reason(reason)
    image_path = save_frame_image(frame, "automatic" if recording.mode == "automatic" else "recording")
    video_path = f"/uploads/attempts/videos/{recording.video_filename}"
    clean_path = (f"/uploads/attempts/videos/{recording.clean_filename}"
                  if getattr(recording, "has_clean_video", False) else None)
    with SessionLocal() as db:
        attempt = Attempt(
            athlete_id=recording.athlete_id, lift_type=recording.lift_type,
            weight=None, video_path=video_path, clean_video_path=clean_path, image_path=image_path,
            ai_result=result, fail_reason=reason, body_angles=json.dumps(metrics),
        )
        db.add(attempt)
        db.commit()
        attempt_id = attempt.id
    return {
        "attempt_id": attempt_id, "ai_result": result, "fail_reason": reason,
        "body_angles": metrics, "image_path": image_path, "video_path": video_path,
    }


@app.route("/api/recordings", methods=["POST"])
def create_recording():
    if require_login():
        return jsonify(error="unauthorized"), 401
    data = request.get_json(silent=True) or {}
    if data.get("mode") not in {"automatic", "normal"}:
        return jsonify(error="Selecciona un modo válido."), 400
    if data.get("lift_type") not in {"Squat", "Bench", "Deadlift"}:
        return jsonify(error="Selecciona un tipo de levantamiento."), 400
    try:
        athlete_id = int(data.get("athlete_id", ""))
    except (ValueError, TypeError):
        return jsonify(error="Selecciona un atleta."), 400
    with SessionLocal() as db:
        if not db.get(Athlete, athlete_id):
            return jsonify(error="El atleta no existe."), 400
    with RECORDINGS_LOCK:
        # Keep recent completed results without allowing an unbounded registry.
        expired = [key for key, value in RECORDINGS.items()
                   if value.state in {"done", "cancelled", "error"}
                   and time.monotonic() - value.created_at > 3600]
        for key in expired:
            del RECORDINGS[key]
        if any(value.owner == session.get("user") and value.state in {"waiting", "starting", "recording"}
               for value in RECORDINGS.values()):
            return jsonify(error="Detén la grabación actual antes de iniciar otra."), 409
        recording = LiftRecording(
            session.get("user"), athlete_id, data["lift_type"], data["mode"],
            os.path.join(ATTEMPT_UPLOAD_DIR, "videos"), persist_recording,
        )
        RECORDINGS[recording.id] = recording
    return jsonify(recording.snapshot()), 201


@app.route("/api/recordings/<recording_id>", methods=["GET", "POST"])
def recording_status(recording_id):
    if require_login():
        return jsonify(error="unauthorized"), 401
    close_idle_device_sessions()  # un celular que se desconectó termina su grabación
    with RECORDINGS_LOCK:
        recording = RECORDINGS.get(recording_id)
    if not recording or recording.owner != session.get("user"):
        return jsonify(error="Grabación no encontrada."), 404
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if data.get("action") != "stop":
            return jsonify(error="Acción no válida."), 400
        recording.finish(reason="Grabación detenida por el usuario")
    return jsonify(recording.snapshot())


@app.route("/uploads/attempts/<kind>/<filename>")
def recording_file(kind, filename):
    if require_login():
        return redirect("/login")
    if kind not in {"images", "videos"}:
        return jsonify(error="Archivo no encontrado"), 404
    return send_from_directory(os.path.join(ATTEMPT_UPLOAD_DIR, kind), filename)


@app.route("/api/pose/target", methods=["POST"])
def api_pose_target():
    """Fija al atleta tocándolo en la imagen en vivo, o vuelve a la selección automática."""
    if require_login():
        return jsonify(error="unauthorized"), 401
    data = request.get_json(silent=True) or {}
    if data.get("mode") == "auto":
        target = None
    else:
        try:
            x, y = float(data["x"]), float(data["y"])
        except (KeyError, TypeError, ValueError):
            return jsonify(error="Indica la posición tocada."), 400
        if not (0 <= x <= 1 and 0 <= y <= 1):
            return jsonify(error="La posición está fuera de la imagen."), 400
        target = (x, y)
    with LATEST_POSE_RESULT_LOCK:
        POSE_TARGET_REQUESTS[session.get("user")] = target
    return jsonify(ok=True, mode="auto" if target is None else "manual")


@app.route("/api/pose/latest")
def api_pose_latest():
    if require_login():
        return jsonify(error="unauthorized"), 401
    with LATEST_POSE_RESULT_LOCK:
        latest = LATEST_POSE_RESULTS.get(session.get("user"), EMPTY_POSE_RESULT)
        payload = {
            **latest,
            "body_angles": dict(latest["body_angles"]),
            "landmarks": list(latest["landmarks"]),
        }
    return jsonify(payload)


if __name__ == "__main__":
    init_db()
    # Nunca activar el depurador por defecto: permite ejecutar código en el servidor.
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
