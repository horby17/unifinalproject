"""Máquina de estados de la sentadilla (Squat).

Fases: STANDING -> DESCENDING -> BOTTOM_POSITION -> ASCENDING -> LOCKOUT.

Los umbrales son los que ya usaba el proyecto (no se agregan criterios nuevos):
  * Profundidad: ángulo de rodilla <= SQUAT_MAX_KNEE (100°), como en ``explain_lift_metrics``.
  * De pie / bloqueo: rodilla >= 165° y cadera >= 155°, como en ``recording_engine``.
  * Inicio del descenso: rodilla < 150° durante 3 frames, como en ``recording_engine``.

Cambios respecto a la versión anterior (que guardaba el mínimo de rodilla de cualquier frame):
  * La profundidad se evalúa con la mediana de 3 mediciones válidas consecutivas
    (``StableExtremum``): un solo frame atípico no decide el intento.
  * Cada transición exige varios frames seguidos (histéresis) y las mediciones ausentes
    no producen transiciones ni se sustituyen por valores anteriores.
  * Si no hubo mediciones suficientes de la rodilla, el intento se marca como no evaluable.
"""

import enum
from dataclasses import dataclass
from typing import Dict, Optional

from pose_quality import StableExtremum

SQUAT_MAX_KNEE = 100           # profundidad requerida (criterio existente)
# Regla del powerlifting: la cadera debe bajar al nivel de la rodilla. Se mide como la
# inclinación del muslo (cadera→rodilla) respecto a la horizontal en la imagen:
# 0° = muslo paralelo al suelo, positivo = cadera por debajo de la rodilla.
# Hace falta porque, si la cámara no está justo de costado, el ángulo de la rodilla se
# ve más cerrado de lo que es y una media sentadilla pasaba los 100°.
THIGH_MIN_ANGLE = -15.0          # margen: el punto de la cadera está algo más arriba que el pliegue
UPRIGHT_KNEE = 165             # de pie / bloqueo (criterio existente de recording_engine)
UPRIGHT_HIP = 155
DESCENT_START_KNEE = 150       # inicio del movimiento (criterio existente de recording_engine)

CONFIRM_FRAMES = 3             # frames seguidos para confirmar de pie, inicio y bloqueo
BOTTOM_CONFIRM_FRAMES = 2      # frames sin seguir bajando para confirmar el fondo
ASCENT_DELTA = 10.0            # grados por encima del fondo para considerar que sube
ASCENT_CONFIRM_FRAMES = 2
REDESCENT_DELTA = 3.0          # grados por debajo del fondo para volver a "bajando"
STILL_TOLERANCE = 0.5          # variación (grados) que se considera "sin seguir bajando"

# Los conteos de frames suponen ~30 FPS. Con menos FPS (por ejemplo, la cámara de un
# celular a través de internet) se piden menos frames, nunca menos de MIN_CONFIRM_FRAMES.
REFERENCE_FRAME_MS = 33.0
MIN_CONFIRM_FRAMES = 2
# Un frame sin medición no reinicia las rachas si la pausa es corta.
MAX_MISSING_MS = 700

# Movimientos que no son una sentadilla (caminar hacia la posición, acomodarse): se
# descartan sin resultado en vez de marcar Nulo.
NOT_A_SQUAT_KNEE = 135         # la rodilla nunca bajó de aquí
STRAIGHT_OTHER_KNEE = 150      # la otra rodilla siguió estirada (se dio un paso)
STEP_MAX_DEPTH = 110           # un paso no dobla la rodilla más allá de esto


class SquatPhase(str, enum.Enum):
    STANDING = "STANDING"
    DESCENDING = "DESCENDING"
    BOTTOM_POSITION = "BOTTOM_POSITION"
    ASCENDING = "ASCENDING"
    LOCKOUT = "LOCKOUT"


@dataclass
class SquatResult:
    phase: SquatPhase
    status: str                 # PENDIENTE, VALIDO, NO_VALIDO o DESCARTADO
    reason: Optional[str]
    metrics: Dict[str, Optional[float]]
    event: Optional[str]        # "start", "lockout" (válido), "fail" o "discard"


class SquatStateMachine:
    def __init__(self):
        self.reset()

    def reset(self):
        """Prepara un intento nuevo."""
        self.phase = SquatPhase.STANDING
        self.status = "PENDIENTE"
        self.reason = None
        self.ready = False
        self.evaluable = None
        self.upright_frames = 0
        self.descent_frames = 0
        self.bottom_frames = 0
        self.ascent_frames = 0
        self.lockout_frames = 0
        self.prev_stable = None
        self.start_ts = None
        self.depth = StableExtremum("min", window=3)
        self.thigh = StableExtremum("max", window=3)
        self.other_min = None
        self.other_samples = 0
        self.last_ts = None
        self.frame_ms = None
        self.missing_since = None

    @property
    def finished(self):
        return self.phase == SquatPhase.LOCKOUT

    def _metrics(self, angles):
        metrics = dict(angles)
        metrics["knee_min"] = self.depth.value
        metrics["knee_samples"] = self.depth.samples
        metrics["thigh_max"] = self.thigh.value
        metrics["evaluable"] = self.evaluable
        return metrics

    def _is_not_a_squat(self):
        knee_min = self.depth.value
        if knee_min is not None and knee_min > NOT_A_SQUAT_KNEE:
            return True
        # Una sola pierna doblada mientras la otra sigue estirada: es un paso. Solo se
        # aplica si la rodilla no bajó mucho; una bajada real se evalúa (Bueno o Nulo).
        return (knee_min is not None and knee_min > STEP_MAX_DEPTH
                and self.other_samples >= 2 and self.other_min is not None
                and self.other_min > STRAIGHT_OTHER_KNEE)

    def _discard(self, angles):
        """Vuelve a "de pie, listo" sin resultado."""
        self.reset()
        self.ready = True
        return SquatResult(self.phase, "DESCARTADO", None, self._metrics(angles), "discard")

    def _finish(self):
        knee_min = self.depth.value
        if knee_min is None:
            self.evaluable = False
            self.status = "NO_VALIDO"
            self.reason = "No se pudo medir la profundidad de la sentadilla."
            return "fail"
        self.evaluable = True
        thigh_max = self.thigh.value
        if knee_min > SQUAT_MAX_KNEE:
            self.status = "NO_VALIDO"
            self.reason = (f"Profundidad insuficiente: la rodilla bajó hasta {knee_min:.0f}° "
                           f"y se requiere {SQUAT_MAX_KNEE}° o menos.")
            return "fail"
        if thigh_max is not None and thigh_max < THIGH_MIN_ANGLE:
            self.status = "NO_VALIDO"
            self.reason = (f"Profundidad insuficiente: la cadera quedó por encima de la rodilla "
                           f"(el muslo quedó {-thigh_max:.0f}° sobre la horizontal y debe llegar "
                           f"al menos a paralelo).")
            return "fail"
        self.status, self.reason = "VALIDO", None
        return "lockout"

    def _need(self, frames):
        """Frames seguidos necesarios para confirmar, según los FPS medidos."""
        if self.frame_ms is None or self.frame_ms <= REFERENCE_FRAME_MS * 1.5:
            return frames
        scaled = round(frames * REFERENCE_FRAME_MS / self.frame_ms + 0.49)
        return max(min(frames, MIN_CONFIRM_FRAMES), min(frames, scaled))

    def _track_rate(self, timestamp_ms):
        if self.last_ts is not None and timestamp_ms > self.last_ts:
            dt = timestamp_ms - self.last_ts
            self.frame_ms = dt if self.frame_ms is None else 0.8 * self.frame_ms + 0.2 * dt
        self.last_ts = timestamp_ms

    def update(self, angles: Dict[str, Optional[float]], timestamp_ms: int) -> SquatResult:
        """``angles``: ángulos ya validados del frame (``knee_angle``, ``hip_angle``…)."""
        angles = angles or {}
        knee, hip = angles.get("knee_angle"), angles.get("hip_angle")
        event = None
        self._track_rate(timestamp_ms)
        if self.finished:
            return SquatResult(self.phase, self.status, self.reason, self._metrics(angles), None)

        # Sin rodilla medida en este frame: si la pausa es corta, se conserva el estado
        # (no avanza ni reinicia nada); si se alarga, se reinician las rachas.
        if knee is None:
            if self.missing_since is None:
                self.missing_since = timestamp_ms
            if timestamp_ms - self.missing_since > MAX_MISSING_MS:
                self.upright_frames = self.descent_frames = 0
                self.bottom_frames = self.ascent_frames = 0
                self.depth.add(None)
            return SquatResult(self.phase, self.status, self.reason, self._metrics(angles), None)
        self.missing_since = None

        upright = knee is not None and hip is not None and knee >= UPRIGHT_KNEE and hip >= UPRIGHT_HIP
        self.upright_frames = self.upright_frames + 1 if upright else 0

        if self.phase == SquatPhase.STANDING:
            if self.upright_frames >= self._need(CONFIRM_FRAMES):
                self.ready = True
            if self.ready:
                below = knee is not None and knee < DESCENT_START_KNEE
                self.descent_frames = self.descent_frames + 1 if below else 0
                if self.descent_frames >= self._need(CONFIRM_FRAMES):
                    self.phase = SquatPhase.DESCENDING
                    self.start_ts = timestamp_ms
                    self.upright_frames = 0
                    event = "start"
            return SquatResult(self.phase, self.status, self.reason, self._metrics(angles), event)

        # Desde aquí el movimiento empezó: se acumula la profundidad robusta.
        stable = self.depth.add(knee)
        # El muslo solo se evalúa cerca del fondo: si ahí no se pudo medir, decide la rodilla.
        if knee <= SQUAT_MAX_KNEE + 20:
            self.thigh.add(angles.get("thigh_angle"))
        other = angles.get("knee_angle_other")
        if other is not None:
            self.other_samples += 1
            self.other_min = other if self.other_min is None else min(self.other_min, other)
        knee_min = self.depth.value

        if self.phase == SquatPhase.DESCENDING:
            if stable is not None and self.prev_stable is not None:
                still = stable >= self.prev_stable - STILL_TOLERANCE
                self.bottom_frames = self.bottom_frames + 1 if still else 0
                if self.bottom_frames >= self._need(BOTTOM_CONFIRM_FRAMES):
                    self.phase = SquatPhase.BOTTOM_POSITION
                    self.bottom_frames = 0
        if self.phase in (SquatPhase.DESCENDING, SquatPhase.BOTTOM_POSITION):
            rising = stable is not None and knee_min is not None and stable >= knee_min + ASCENT_DELTA
            self.ascent_frames = self.ascent_frames + 1 if rising else 0
            if self.ascent_frames >= self._need(ASCENT_CONFIRM_FRAMES):
                self.phase = SquatPhase.ASCENDING
                self.ascent_frames = 0
            elif (self.phase == SquatPhase.BOTTOM_POSITION and stable is not None
                  and self.prev_stable is not None and stable < self.prev_stable - REDESCENT_DELTA):
                self.phase = SquatPhase.DESCENDING   # seguía bajando
        elif self.phase == SquatPhase.ASCENDING:
            if self.upright_frames >= self._need(CONFIRM_FRAMES):
                if self._is_not_a_squat():
                    return self._discard(angles)
                self.phase = SquatPhase.LOCKOUT
                event = self._finish()

        if stable is not None:
            self.prev_stable = stable
        return SquatResult(self.phase, self.status, self.reason, self._metrics(angles), event)
