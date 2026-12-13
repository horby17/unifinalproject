"""Máquina de estados del peso muerto (Deadlift).

Fases: SETUP (de pie o agachándose) -> PULL (subiendo con la barra) -> LOCKOUT (bloqueo)
-> DOWN (bajando la barra).

Criterios (Reglamento Técnico IPF, traducidos a umbrales operativos del protocolo):
  * Inicio desde el suelo: la barra parte del suelo. Sin barra a la vista, se usa la
    posición de las manos al empezar a subir: deben quedar por debajo de las rodillas
    (``HANDS_BELOW_KNEE_MIN``). Si las manos no se ven, se usa la flexión de la cadera.
  * Posición final: rodillas y caderas extendidas a la vez (>= 165°, como en el protocolo),
    sostenidas unos frames.
  * Si empieza a subir y vuelve a bajar sin bloquear, es Nulo.

Igual que en la sentadilla: los conteos se adaptan a los FPS reales, un frame suelto sin
medición no reinicia nada y los movimientos pequeños (caminar, acomodarse) no cuentan.
"""

import enum
from dataclasses import dataclass
from typing import Dict, Optional

LOCKOUT_ANGLE = 165.0          # rodilla y cadera extendidas (umbral del protocolo)
BEND_HIP = 140.0               # cadera más cerrada que esto = se agachó (caminar no llega)
START_MAX_HIP = 100.0          # sin manos visibles: cadera mínima para "desde el suelo"
HANDS_BELOW_KNEE_MIN = 0.25    # manos al menos 1/4 de la espinilla por debajo de la rodilla
PULL_DELTA = 12.0              # grados que sube la cadera desde el punto más bajo
CONFIRM_FRAMES = 3
REFERENCE_FRAME_MS = 33.0
MIN_CONFIRM_FRAMES = 2
MAX_MISSING_MS = 700


class DeadliftPhase(str, enum.Enum):
    SETUP = "SETUP"
    PULL = "PULL"
    LOCKOUT = "LOCKOUT"
    DOWN = "DOWN"


@dataclass
class DeadliftResult:
    phase: DeadliftPhase
    status: str                 # PENDIENTE, VALIDO o NO_VALIDO
    reason: Optional[str]
    metrics: Dict[str, Optional[float]]
    event: Optional[str]        # "start", "lockout" (válido) o "fail"


class DeadliftState:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.phase = DeadliftPhase.SETUP
        self.status = "PENDIENTE"
        self.reason: Optional[str] = None
        self.bent = False              # se agachó (cadera < BEND_HIP)
        self.bend_frames = 0
        self.pull_frames = 0
        self.lock_frames = 0
        self.drop_frames = 0
        self.hip_low: Optional[float] = None       # cadera más cerrada antes de subir
        self.hands_low: Optional[float] = None     # manos más abajo antes de subir
        self.knee_max: Optional[float] = None      # durante la subida
        self.hip_max: Optional[float] = None
        self.last_ts: Optional[int] = None
        self.frame_ms: Optional[float] = None
        self.missing_since: Optional[int] = None

    # --- utilidades -------------------------------------------------------------------
    def _need(self, frames: int) -> int:
        if self.frame_ms is None or self.frame_ms <= REFERENCE_FRAME_MS * 1.5:
            return frames
        scaled = round(frames * REFERENCE_FRAME_MS / self.frame_ms + 0.49)
        return max(min(frames, MIN_CONFIRM_FRAMES), min(frames, scaled))

    def _track_rate(self, timestamp_ms: int) -> None:
        if self.last_ts is not None and timestamp_ms > self.last_ts:
            dt = timestamp_ms - self.last_ts
            self.frame_ms = dt if self.frame_ms is None else 0.8 * self.frame_ms + 0.2 * dt
        self.last_ts = timestamp_ms

    def _metrics(self, angles: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
        metrics = dict(angles)
        metrics.update({"hip_min": self.hip_low, "hands_low": self.hands_low,
                        "knee_max": self.knee_max, "hip_max": self.hip_max})
        return metrics

    def _result(self, angles, event=None) -> DeadliftResult:
        return DeadliftResult(self.phase, self.status, self.reason, self._metrics(angles), event)

    def _started_from_floor(self) -> Optional[str]:
        """None si el inicio fue desde el suelo; si no, la razón del Nulo."""
        if self.hands_low is not None:
            if self.hands_low >= HANDS_BELOW_KNEE_MIN:
                return None
            return ("No se inició desde el suelo: las manos (la barra) no bajaron de las "
                    "rodillas antes de subir.")
        if self.hip_low is not None and self.hip_low > START_MAX_HIP:
            return (f"No se inició desde el suelo: la cadera solo se flexionó hasta "
                    f"{self.hip_low:.0f}° y se requiere {START_MAX_HIP:.0f}° o menos.")
        return None

    # --- máquina de estados -----------------------------------------------------------
    def update(self, angles: Optional[Dict[str, Optional[float]]], timestamp_ms: int) -> DeadliftResult:
        """``angles``: ``knee_angle``, ``hip_angle`` y ``hands_below_knee`` del frame
        (0 = manos a la altura de la rodilla, 1 = a la altura del tobillo)."""
        angles = dict(angles or {})
        angles.setdefault("knee_angle", None)
        angles.setdefault("hip_angle", None)
        knee, hip = angles.get("knee_angle"), angles.get("hip_angle")
        hands = angles.get("hands_below_knee")
        self._track_rate(timestamp_ms)
        if self.phase in (DeadliftPhase.LOCKOUT, DeadliftPhase.DOWN) and self.status != "PENDIENTE":
            if self.phase == DeadliftPhase.LOCKOUT and hip is not None and hip < LOCKOUT_ANGLE - 15:
                self.phase = DeadliftPhase.DOWN
            return self._result(angles)

        if hip is None:
            if self.missing_since is None:
                self.missing_since = timestamp_ms
            if timestamp_ms - self.missing_since > MAX_MISSING_MS:
                self.bend_frames = self.lock_frames = self.drop_frames = 0
            return self._result(angles)
        self.missing_since = None

        if self.phase == DeadliftPhase.SETUP:
            # Agacharse hasta la barra: se guarda la posición más baja.
            self.bend_frames = self.bend_frames + 1 if hip < BEND_HIP else 0
            if self.bend_frames >= self._need(CONFIRM_FRAMES):
                self.bent = True
            if hip < BEND_HIP:
                self.hip_low = hip if self.hip_low is None else min(self.hip_low, hip)
                if hands is not None:
                    self.hands_low = hands if self.hands_low is None else max(self.hands_low, hands)
            if self.bent and self.hip_low is not None and hip >= self.hip_low + PULL_DELTA:
                self.pull_frames += 1
            elif self.bent:
                self.pull_frames = 0
            if self.bent and self.pull_frames >= self._need(CONFIRM_FRAMES):
                self.phase = DeadliftPhase.PULL
                self.pull_frames = 0
                return self._result(angles, "start")
            if not self.bent and hip >= BEND_HIP:
                # De pie sin haberse agachado: aún no hay intento.
                self.hip_low = self.hands_low = None
            return self._result(angles)

        # PULL: subiendo.
        if knee is not None:
            self.knee_max = knee if self.knee_max is None else max(self.knee_max, knee)
        self.hip_max = hip if self.hip_max is None else max(self.hip_max, hip)
        locked = knee is not None and knee >= LOCKOUT_ANGLE and hip >= LOCKOUT_ANGLE
        self.lock_frames = self.lock_frames + 1 if locked else 0
        if self.lock_frames >= self._need(CONFIRM_FRAMES):
            self.phase = DeadliftPhase.LOCKOUT
            failure = self._started_from_floor()
            if failure:
                self.status, self.reason = "NO_VALIDO", failure
                return self._result(angles, "fail")
            self.status, self.reason = "VALIDO", None
            return self._result(angles, "lockout")
        # Volvió a bajar sin bloquear.
        dropped = self.hip_low is not None and hip < BEND_HIP and self.hip_max - hip >= PULL_DELTA
        self.drop_frames = self.drop_frames + 1 if dropped else 0
        if self.drop_frames >= self._need(CONFIRM_FRAMES):
            self.phase = DeadliftPhase.DOWN
            self.status = "NO_VALIDO"
            self.reason = (f"Sin bloqueo completo: rodilla {self.knee_max or 0:.0f}° y cadera "
                           f"{self.hip_max:.0f}° (se requieren {LOCKOUT_ANGLE:.0f}° en ambas).")
            return self._result(angles, "fail")
        return self._result(angles)


def evaluate_deadlift(angles: Optional[Dict[str, Optional[float]]], timestamp_ms: int,
                      state: DeadliftState) -> DeadliftResult:
    # El estado es obligatorio: uno compartido mezclaría intentos de distintos levantamientos.
    return state.update(angles, timestamp_ms)
