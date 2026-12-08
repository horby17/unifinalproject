"""Calidad de los landmarks: validación, filtrado temporal (One Euro) y ángulos 2D/3D.

Flujo por frame (ver ``PoseFrameProcessor.process``):

1. Se valida cada articulación con ``visibility`` y ``presence`` usando umbrales por grupo.
2. Las articulaciones válidas pasan por un One Euro Filter independiente por eje, con el
   intervalo real entre frames. Las no válidas NO alimentan el filtro: se entregan con
   ``visibility = 0`` para que ninguna regla las use como medición.
3. Se calculan los ángulos 2D (convención histórica del proyecto) y, si MediaPipe entrega
   ``pose_world_landmarks``, los mismos ángulos en 3D como referencia comparativa.

Limitaciones de las coordenadas 3D de MediaPipe: son una ESTIMACIÓN en metros con origen
en el centro de la cadera, inferida de una sola cámara. La profundidad (z) es la componente
menos fiable y no hay calibración: no deben tratarse como mediciones biomecánicas.
Por eso las reglas de evaluación siguen usando los ángulos 2D.
"""

import logging
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger("evolution.pose_quality")

NOSE = 0
LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_WRIST, RIGHT_WRIST = 15, 16
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28

# Articulaciones que se filtran (las usadas por las reglas de los tres levantamientos).
TRACKED_JOINTS = (
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE,
)

JOINT_NAMES = {
    LEFT_SHOULDER: "hombro_izq", RIGHT_SHOULDER: "hombro_der", LEFT_ELBOW: "codo_izq",
    RIGHT_ELBOW: "codo_der", LEFT_WRIST: "muneca_izq", RIGHT_WRIST: "muneca_der",
    LEFT_HIP: "cadera_izq", RIGHT_HIP: "cadera_der", LEFT_KNEE: "rodilla_izq",
    RIGHT_KNEE: "rodilla_der", LEFT_ANKLE: "tobillo_izq", RIGHT_ANKLE: "tobillo_der",
}


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        logger.warning("Valor inválido en %s; se usa %s", name, default)
        return float(default)


# --- Umbrales de confiabilidad -------------------------------------------------------
# Base 0.35: es el umbral de visibilidad que ya usaban todas las reglas del proyecto.
# Muñecas y tobillos tienen un umbral propio porque, en powerlifting, los discos y la barra
# los tapan con frecuencia y MediaPipe baja su visibilidad aunque la posición sea buena;
# por defecto se dejan igual que la base para no cambiar el comportamiento, pero se pueden
# ajustar por separado.
DEFAULT_VISIBILITY = _env_float("POSE_MIN_VISIBILITY", 0.35)
GROUP_VISIBILITY = {
    "torso": _env_float("POSE_MIN_VISIBILITY_TORSO", DEFAULT_VISIBILITY),     # hombros, caderas
    "limbs": _env_float("POSE_MIN_VISIBILITY_LIMBS", DEFAULT_VISIBILITY),     # codos, rodillas
    "distal": _env_float("POSE_MIN_VISIBILITY_DISTAL", DEFAULT_VISIBILITY),   # muñecas, tobillos
}
# presence = probabilidad de que el punto esté dentro de la imagen. 0.5 es el valor de
# fábrica de MediaPipe para min_pose_presence_confidence.
MIN_PRESENCE = _env_float("POSE_MIN_PRESENCE", 0.5)

JOINT_GROUP = {
    LEFT_SHOULDER: "torso", RIGHT_SHOULDER: "torso", LEFT_HIP: "torso", RIGHT_HIP: "torso",
    LEFT_ELBOW: "limbs", RIGHT_ELBOW: "limbs", LEFT_KNEE: "limbs", RIGHT_KNEE: "limbs",
    LEFT_WRIST: "distal", RIGHT_WRIST: "distal", LEFT_ANKLE: "distal", RIGHT_ANKLE: "distal",
}

VALID = "valid"                 # medición confiable de este frame
LOW_CONFIDENCE = "low_confidence"  # detectado, pero visibility/presence bajo el umbral
MISSING = "missing"             # sin coordenadas utilizables (None, NaN o fuera de rango)


def visibility_threshold(index):
    return GROUP_VISIBILITY.get(JOINT_GROUP.get(index, "limbs"), DEFAULT_VISIBILITY)


def landmark_status(point, index=None):
    """Clasifica un landmark como VALID, LOW_CONFIDENCE o MISSING."""
    if point is None:
        return MISSING
    x, y = getattr(point, "x", None), getattr(point, "y", None)
    if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
        return MISSING
    visibility = getattr(point, "visibility", None)
    presence = getattr(point, "presence", None)
    # Si el valor no existe (p. ej. datos de prueba), no se usa como criterio.
    if visibility is not None and visibility < visibility_threshold(index):
        return LOW_CONFIDENCE
    if presence is not None and presence < MIN_PRESENCE:
        return LOW_CONFIDENCE
    return VALID


# --- One Euro Filter --------------------------------------------------------------------
# Casiez, Roussel y Vogel (2012). Filtro paso bajo cuya frecuencia de corte crece con la
# velocidad: suaviza mucho cuando el punto está quieto (temblor) y poco cuando se mueve
# rápido (evita retraso en la subida de una sentadilla o un bloqueo).
# Valores elegidos con un barrido sobre datos sintéticos (coordenadas normalizadas, 30 FPS):
# min_cutoff=1.0 y beta=10 reducen ~63% el temblor de un punto quieto y dejan un error de
# ~0.026 (fracción de la imagen) en un movimiento de 1 imagen/s; con beta=0.3 ese error era
# 0.09. Deben revisarse con videos reales (tools/benchmark_pose.py).
FILTER_MIN_CUTOFF = _env_float("POSE_FILTER_MIN_CUTOFF", 1.0)   # Hz; menor = más suave en reposo
FILTER_BETA = _env_float("POSE_FILTER_BETA", 10.0)              # mayor = menos retraso al moverse
FILTER_D_CUTOFF = _env_float("POSE_FILTER_D_CUTOFF", 1.0)       # Hz; suavizado de la velocidad
# Si una articulación deja de verse más de este tiempo, su filtro se reinicia: no se
# arrastra una posición vieja hacia la nueva medición.
FILTER_RESET_AFTER_S = _env_float("POSE_FILTER_RESET_AFTER_S", 0.5)
FILTER_ENABLED = os.environ.get("POSE_FILTER_ENABLED", "1") != "0"


def _alpha(cutoff, dt):
    tau = 1.0 / (2 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    def __init__(self, min_cutoff=FILTER_MIN_CUTOFF, beta=FILTER_BETA, d_cutoff=FILTER_D_CUTOFF):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def __call__(self, x, t):
        """Filtra el valor ``x`` medido en el instante ``t`` (segundos, reloj monotónico)."""
        if self.t_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = t - self.t_prev
        if dt <= 0:
            # Timestamp repetido o hacia atrás: no se puede derivar; se conserva el estado.
            return self.x_prev
        dx = (x - self.x_prev) / dt
        dx_hat = self.dx_prev + _alpha(self.d_cutoff, dt) * (dx - self.dx_prev)
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        x_hat = self.x_prev + _alpha(cutoff, dt) * (x - self.x_prev)
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


@dataclass
class FilteredLandmark:
    """Landmark con la misma interfaz que el de MediaPipe (x, y, z, visibility, presence)."""
    x: float
    y: float
    z: float
    visibility: Optional[float]
    presence: Optional[float]
    status: str = VALID
    filtered: bool = False


class LandmarkSmoother:
    """Un One Euro Filter por articulación y eje. Mantiene el estado de un solo atleta."""

    def __init__(self, joints=TRACKED_JOINTS, enabled=FILTER_ENABLED, **filter_kwargs):
        self.joints = tuple(joints)
        self.enabled = enabled
        self.filter_kwargs = filter_kwargs
        self.filters = {}
        self.last_seen = {}

    def reset(self):
        self.filters.clear()
        self.last_seen.clear()

    def _filters_for(self, key, axes):
        filters = self.filters.get(key)
        if filters is None:
            filters = self.filters[key] = [OneEuroFilter(**self.filter_kwargs) for _ in range(axes)]
        return filters

    def smooth_point(self, key, values, t):
        """Filtra una tupla de coordenadas válida. Reinicia si el punto estuvo ausente."""
        if not self.enabled:
            return tuple(values)
        last = self.last_seen.get(key)
        filters = self._filters_for(key, len(values))
        if last is not None and t - last > FILTER_RESET_AFTER_S:
            for f in filters:
                f.reset()
        self.last_seen[key] = t
        return tuple(f(v, t) for f, v in zip(filters, values))


# --- Ángulos ----------------------------------------------------------------------------

def angle_2d(a, b, c):
    """Ángulo interior ABC en grados (0–180) con coordenadas de imagen.
    Es la convención histórica del proyecto (``calculate_angle`` en main.py)."""
    if a is None or b is None or c is None:
        return None
    ang = math.degrees(math.atan2(c[1] - b[1], c[0] - b[0]) - math.atan2(a[1] - b[1], a[0] - b[0]))
    ang = abs(ang)
    if ang > 180:
        ang = 360 - ang
    return ang


_MIN_VECTOR_NORM = 1e-6


def angle_3d(a, b, c):
    """Ángulo interior ABC en grados (0–180) entre los vectores BA y BC, en 3D.

    Devuelve None si falta un punto, si algún vector mide ~0 (puntos superpuestos) o si
    hay valores no finitos. El coseno se limita a [-1, 1] para que errores de redondeo
    no produzcan NaN en ``arccos``."""
    if a is None or b is None or c is None:
        return None
    a, b, c = (np.asarray(p, dtype=float) for p in (a, b, c))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.all(np.isfinite(c))):
        return None
    ba, bc = a - b, c - b
    norm_ba, norm_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if norm_ba < _MIN_VECTOR_NORM or norm_bc < _MIN_VECTOR_NORM:
        return None
    cosine = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


SIDES = {
    "left": {"shoulder": LEFT_SHOULDER, "elbow": LEFT_ELBOW, "wrist": LEFT_WRIST,
             "hip": LEFT_HIP, "knee": LEFT_KNEE, "ankle": LEFT_ANKLE},
    "right": {"shoulder": RIGHT_SHOULDER, "elbow": RIGHT_ELBOW, "wrist": RIGHT_WRIST,
              "hip": RIGHT_HIP, "knee": RIGHT_KNEE, "ankle": RIGHT_ANKLE},
}

# Puntos de cada ángulo (vértice en el medio). Convenciones:
#   rodilla: cadera–rodilla–tobillo. 180° = pierna extendida.
#   cadera:  hombro–cadera–rodilla.  180° = cadera extendida (de pie).
#   codo:    hombro–codo–muñeca.     180° = brazo extendido.
#   hombro:  cadera–hombro–codo.     0° = brazo pegado al torso, 90° = brazo perpendicular
#            al torso. Útil en banca para ver la apertura de codos; en vista lateral la
#            abducción se proyecta mal, así que solo es interpretable en vista frontal.
ANGLE_JOINTS = {
    "knee_angle": ("hip", "knee", "ankle"),
    "hip_angle": ("shoulder", "hip", "knee"),
    "elbow_angle": ("shoulder", "elbow", "wrist"),
    "shoulder_angle": ("hip", "shoulder", "elbow"),
}


def side_score(landmarks, side, parts=("shoulder", "hip", "knee", "ankle")):
    """Confianza media de un lado del cuerpo (para elegir el que mira a la cámara)."""
    total = 0.0
    for part in parts:
        point = landmarks[SIDES[side][part]]
        if landmark_status(point, SIDES[side][part]) == VALID:
            total += getattr(point, "visibility", None) or 1.0
    return total


def pick_side(landmarks, parts=("shoulder", "hip", "knee", "ankle")):
    return "left" if side_score(landmarks, "left", parts) >= side_score(landmarks, "right", parts) else "right"


def _xy(landmarks, index):
    point = landmarks[index]
    if landmark_status(point, index) != VALID:
        return None
    return (point.x, point.y)


def _xyz_world(world, landmarks, index):
    """Punto 3D del mundo, solo si el landmark de imagen correspondiente es confiable."""
    if world is None or landmarks is None or landmark_status(landmarks[index], index) != VALID:
        return None
    w = world[index]
    return (w.x, w.y, w.z)


def compute_joint_angles(landmarks, world_landmarks=None, side="left"):
    """Ángulos 2D (y 3D si hay coordenadas de mundo) de un lado del cuerpo.

    Un ángulo es None cuando alguno de sus tres puntos no es confiable: nunca se calcula
    con articulaciones ocultas ni se rellena con un valor anterior."""
    if side == "auto":
        side = pick_side(landmarks)
    idx = SIDES[side]
    metrics = {"side": side}
    for name, (p1, vertex, p2) in ANGLE_JOINTS.items():
        metrics[name] = angle_2d(_xy(landmarks, idx[p1]), _xy(landmarks, idx[vertex]), _xy(landmarks, idx[p2]))
        if world_landmarks is not None:
            metrics[f"{name}_3d"] = angle_3d(
                _xyz_world(world_landmarks, landmarks, idx[p1]),
                _xyz_world(world_landmarks, landmarks, idx[vertex]),
                _xyz_world(world_landmarks, landmarks, idx[p2]),
            )
    return metrics


def angle_differences(metrics):
    """Diferencia |2D − 3D| por ángulo, para comparar ambas estimaciones."""
    diffs = {}
    for name in ANGLE_JOINTS:
        a2, a3 = metrics.get(name), metrics.get(f"{name}_3d")
        if a2 is not None and a3 is not None:
            diffs[name] = abs(a2 - a3)
    return diffs


# --- Estadísticas de calidad -------------------------------------------------------------

@dataclass
class QualityStats:
    """Contadores por stream: cuántas mediciones se descartaron y por qué."""
    frames: int = 0
    pose_frames: int = 0
    joint_missing: Dict[int, int] = field(default_factory=dict)
    joint_low_confidence: Dict[int, int] = field(default_factory=dict)
    angles_discarded: Dict[str, int] = field(default_factory=dict)
    last_log: float = 0.0

    def record_joint(self, index, status):
        if status == MISSING:
            self.joint_missing[index] = self.joint_missing.get(index, 0) + 1
        elif status == LOW_CONFIDENCE:
            self.joint_low_confidence[index] = self.joint_low_confidence.get(index, 0) + 1

    def unavailable_rate(self):
        """Fracción de (frame con pose × articulación) sin medición válida."""
        if not self.pose_frames:
            return None
        bad = sum(self.joint_missing.values()) + sum(self.joint_low_confidence.values())
        return bad / (self.pose_frames * len(TRACKED_JOINTS))

    def summary(self):
        return {
            "frames": self.frames,
            "pose_frames": self.pose_frames,
            "unavailable_rate": self.unavailable_rate(),
            "angles_discarded": dict(self.angles_discarded),
        }

    def maybe_log(self, now, every_s=10.0):
        """Resumen periódico en el log (no uno por frame, para no saturarlo)."""
        if now - self.last_log < every_s or not self.pose_frames:
            return
        self.last_log = now
        worst = sorted(
            ((self.joint_missing.get(i, 0) + self.joint_low_confidence.get(i, 0), i) for i in TRACKED_JOINTS),
            reverse=True,
        )[:3]
        logger.info(
            "Calidad de pose: %d frames con pose, %.1f%% de articulaciones no confiables; "
            "más afectadas: %s; ángulos descartados: %s",
            self.pose_frames, 100 * (self.unavailable_rate() or 0),
            ", ".join(f"{JOINT_NAMES[i]}={n}" for n, i in worst if n) or "ninguna",
            self.angles_discarded or "ninguno",
        )


# --- Procesador por frame -------------------------------------------------------------------

@dataclass
class ProcessedPose:
    landmarks: List[FilteredLandmark]          # misma longitud e índices que MediaPipe
    world_landmarks: Optional[List[FilteredLandmark]]
    statuses: Dict[int, str]                   # estado de cada articulación seguida
    angles: Dict[str, Optional[float]]         # ángulos del lado elegido (2D y 3D)
    angle_diffs: Dict[str, float]              # |2D − 3D|


class PoseFrameProcessor:
    """Valida y suaviza los landmarks de un atleta y calcula sus ángulos.

    Uno por stream o por video: el estado de los filtros pertenece a un único atleta y se
    debe reiniciar (``reset``) al cambiar de atleta o empezar un intento nuevo."""

    def __init__(self, smoother=None, stats=None):
        self.smoother = smoother or LandmarkSmoother()
        self.stats = stats or QualityStats()

    def reset(self):
        self.smoother.reset()

    def process(self, landmarks, world_landmarks=None, t=None, side="auto"):
        """``t``: instante real de captura en segundos (reloj monotónico)."""
        t = time.monotonic() if t is None else t
        self.stats.frames += 1
        if landmarks is None:
            return None
        self.stats.pose_frames += 1
        out = []
        world_out = [] if world_landmarks is not None else None
        statuses = {}
        tracked = set(self.smoother.joints)
        for index, point in enumerate(landmarks):
            status = landmark_status(point, index)
            visibility = getattr(point, "visibility", None)
            presence = getattr(point, "presence", None)
            z = getattr(point, "z", 0.0) or 0.0
            if index in tracked:
                statuses[index] = status
                self.stats.record_joint(index, status)
            if index in tracked and status == VALID:
                x, y, z = self.smoother.smooth_point(("img", index), (point.x, point.y, z), t)
                out.append(FilteredLandmark(x, y, z, visibility, presence, VALID, self.smoother.enabled))
            elif status == MISSING:
                # Sin coordenadas: se deja en el centro con visibilidad 0 para que nadie lo use.
                out.append(FilteredLandmark(0.5, 0.5, 0.0, 0.0, 0.0, MISSING))
            elif index in tracked:
                # No confiable: se conserva la posición cruda solo para dibujar, pero con
                # visibilidad 0 para que las reglas la descarten. No alimenta el filtro.
                out.append(FilteredLandmark(point.x, point.y, z, 0.0, presence, LOW_CONFIDENCE))
            else:
                out.append(FilteredLandmark(point.x, point.y, z, visibility, presence, status))

            if world_out is not None:
                w = world_landmarks[index]
                wx, wy, wz = w.x, w.y, w.z
                if index in tracked and status == VALID:
                    wx, wy, wz = self.smoother.smooth_point(("world", index), (wx, wy, wz), t)
                world_out.append(FilteredLandmark(wx, wy, wz, out[-1].visibility, presence, out[-1].status))

        angles = compute_joint_angles(out, world_out, side=side)
        for name in ANGLE_JOINTS:
            if angles.get(name) is None:
                self.stats.angles_discarded[name] = self.stats.angles_discarded.get(name, 0) + 1
        self.stats.maybe_log(t)
        return ProcessedPose(out, world_out, statuses, angles, angle_differences(angles))


class StableExtremum:
    """Mínimo (o máximo) robusto de un ángulo durante un intento.

    Un valor solo cuenta si es la mediana de ``window`` mediciones válidas consecutivas:
    un único frame atípico no puede fijar el resultado. Las mediciones ausentes (None)
    cortan la racha y nunca se sustituyen por cero ni por el valor anterior."""

    def __init__(self, mode="min", window=3):
        if mode not in {"min", "max"}:
            raise ValueError("mode debe ser 'min' o 'max'")
        self.mode = mode
        self.window = window
        self.recent = []
        self.value = None
        self.samples = 0       # mediciones válidas recibidas
        self.missing = 0       # frames sin medición

    def reset(self):
        self.recent.clear()
        self.value = None
        self.samples = self.missing = 0

    def add(self, measurement):
        """Agrega una medición; devuelve la mediana estable actual o None."""
        if measurement is None or not math.isfinite(measurement):
            self.missing += 1
            self.recent.clear()
            return None
        self.samples += 1
        self.recent.append(measurement)
        if len(self.recent) > self.window:
            self.recent.pop(0)
        if len(self.recent) < self.window:
            return None
        stable = float(np.median(self.recent))
        if self.value is None:
            self.value = stable
        else:
            self.value = min(self.value, stable) if self.mode == "min" else max(self.value, stable)
        return stable

    @property
    def sufficient(self):
        return self.value is not None
