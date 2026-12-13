"""Recording lifecycle driven by the frames already processed by the camera stream."""

from pathlib import Path
import queue
import threading
import time
import uuid

import cv2

VIDEO_FPS = 20.0


class BackgroundVideoWriter:
    """Codifica el video en un hilo aparte.

    Codificar VP8 cuesta ~20 ms por frame y, cuando llegan pocos frames por segundo
    (la cámara del celular), cada uno se repite varias veces para mantener la velocidad
    real del video. Hacerlo dentro del análisis lo frenaba hasta ~3 frames por segundo."""

    def __init__(self, writer):
        self.writer = writer
        self.queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="video-writer", daemon=True)
        self.thread.start()

    def isOpened(self):
        return self.writer.isOpened()

    def write_many(self, frame, count):
        if count > 0:
            self.queue.put((frame.copy(), count))

    def write(self, frame):
        self.write_many(frame, 1)

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            frame, count = item
            for _ in range(count):
                self.writer.write(frame)

    def release(self):
        """Termina de escribir lo pendiente y cierra el archivo."""
        self.queue.put(None)
        self.thread.join()
        self.writer.release()

# El video automático graba de corrido desde que se inicia la grabación (no desde que se
# detecta el movimiento) y termina poco después de decidir el resultado.
MIN_VIDEO_SECONDS = 5.0       # duración mínima total del video
POST_ROLL_SECONDS = 1.5       # segundos que se siguen grabando después del resultado
MAX_WAIT_SECONDS = 120.0      # sin iniciar el levantamiento en este tiempo, se cancela
NO_POSE_RESET_SECONDS = 1.0   # sin ver a la persona este tiempo, se pierde el "Listo"

# Fases de cada máquina de estados: posición inicial y fases en las que ya empezó.
INITIAL_PHASES = {"Deadlift": "SETUP", "Bench": "IDLE", "Squat": "STANDING"}
ACTIVE_PHASES = {
    "Deadlift": {"PULL"},
    "Bench": {"UNRACK", "DESCENT", "CHEST", "ASCENT"},
    "Squat": {"DESCENDING", "BOTTOM_POSITION", "ASCENDING"},
}


class LiftRecording:
    def __init__(self, owner, athlete_id, lift_type, mode, output_dir, persist,
                 clock=time.monotonic, writer_factory=None, min_duration=MIN_VIDEO_SECONDS,
                 post_roll=POST_ROLL_SECONDS):
        self.id = uuid.uuid4().hex
        self.owner = owner
        self.athlete_id = athlete_id
        self.lift_type = lift_type
        self.mode = mode
        self.output_dir = Path(output_dir)
        self.persist = persist
        self.clock = clock
        # Con el escritor real, el video se codifica en segundo plano.
        self.background_writer = writer_factory is None
        self.writer_factory = writer_factory or cv2.VideoWriter
        self.lock = threading.RLock()
        self.state = "waiting" if mode == "automatic" else "starting"
        self.message = "Esperando postura inicial" if mode == "automatic" else "Preparando grabación"
        self.writer = None
        self.last_frame = None
        self.last_metrics = {}
        self.min_duration = min_duration
        self.post_roll = post_roll
        self.video_filename = f"{self.id}.webm"
        self.video_start = None
        self.frames_written = 0
        self.pending = None
        self.decided_at = None
        self.now = None
        self.started_at = None
        self.last_pose_at = None
        self.created_at = clock()
        self.pose_frames = 0
        self.no_pose_since = None
        self.ready_frames = 0
        self.movement_frames = 0
        self.return_frames = 0
        self.ready = False
        self.knee_min = None
        self.evidence_frame = None
        self.result = None
        self.error = None

    def snapshot(self):
        with self.lock:
            return {
                "id": self.id, "mode": self.mode, "state": self.state,
                "message": self.message, "result": self.result, "error": self.error,
            }

    def _open_writer(self, frame, now):
        """Abre el video con el primer frame: desde ahí se graba todo de corrido."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        height, width = frame.shape[:2]
        self.writer = self.writer_factory(
            str(self.output_dir / self.video_filename),
            cv2.VideoWriter_fourcc(*"VP80"), VIDEO_FPS, (width, height),
        )
        if not self.writer.isOpened():
            self.writer.release()
            self.writer = None
            self.state = "error"
            self.error = "No se pudo iniciar la grabación de video."
            self.message = self.error
            return False
        if self.background_writer:
            self.writer = BackgroundVideoWriter(self.writer)
        self.video_start = now
        self.frames_written = 0
        return True

    def _discard_video(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        (self.output_dir / self.video_filename).unlink(missing_ok=True)

    def _start(self, frame, now):
        """Marca el inicio del levantamiento (el video ya se está grabando)."""
        self.state = "recording"
        self.message = "Grabando levantamiento" if self.mode == "automatic" else "Grabación normal en curso"
        self.started_at = now
        self.last_pose_at = now

    def _write(self, frame, at):
        """Escribe a velocidad real: si la cámara entrega pocos frames por segundo
        (la detección de pose es lenta), repite el frame para que el video no dure menos
        que el levantamiento; si entrega de más, omite los sobrantes."""
        due = int((at - self.video_start) * VIDEO_FPS) + 1
        count = max(0, min(due - self.frames_written, int(VIDEO_FPS * 2)))
        if isinstance(self.writer, BackgroundVideoWriter):
            self.writer.write_many(frame, count)
        else:
            for _ in range(count):
                self.writer.write(frame)
        self.frames_written = max(self.frames_written + count, due)

    def _decide(self, result, reason=None):
        """Fija el resultado y sigue grabando hasta cumplir la duración mínima del video."""
        if self.pending is None:
            metrics = dict(self.last_metrics)
            self.pending = (result, reason, metrics)
            # Misma hora que el frame que se está procesando (process guarda `self.now`).
            self.decided_at = self.now
            detail = f" · {reason}" if reason else ""
            self.message = f"Resultado: {result}{detail}. Terminando de grabar el video…"

    def process(self, frame, has_pose, metrics, phase=None, status=None, reason=None):
        with self.lock:
            if self.state in {"done", "cancelled", "error"}:
                return
            now = self.now = self.clock()
            self.last_frame = frame.copy()
            self.last_metrics = dict(metrics)
            self.pose_frames = self.pose_frames + 1 if has_pose else 0
            knee = metrics.get("knee_angle") if has_pose else None
            hip = metrics.get("hip_angle") if has_pose else None
            if self.writer is None and not self._open_writer(frame, now):
                return
            self._write(frame, now)
            if self.mode == "normal" and self.state == "starting":
                self._start(frame, now)
            elif self.state == "waiting":
                if now - self.video_start >= MAX_WAIT_SECONDS:
                    self._discard_video()
                    self.state = "cancelled"
                    self.message = "No se detectó el inicio del levantamiento. Grabación cancelada."
                    return
                if not has_pose:
                    # Un frame suelto sin pose (frecuente con la cámara del celular) no
                    # quita el "Listo"; solo si la persona deja de verse un rato.
                    if self.no_pose_since is None:
                        self.no_pose_since = now
                    if now - self.no_pose_since >= NO_POSE_RESET_SECONDS:
                        self.ready_frames = self.movement_frames = 0
                        self.ready = False
                        self.message = "Esperando una postura visible"
                    return
                self.no_pose_since = None
                # Con fase (máquina de estados de squat_rules) la sentadilla sigue el mismo
                # camino que banca y peso muerto; sin fase se conserva la lógica anterior.
                if self.lift_type == "Squat" and phase is None:
                    upright = knee is not None and hip is not None and knee >= 165 and hip >= 155
                    self.ready_frames = self.ready_frames + 1 if upright else 0
                    self.ready = self.ready or self.ready_frames >= 3
                    moving = self.ready and knee is not None and knee < 150
                    self.movement_frames = self.movement_frames + 1 if moving else 0
                    start = self.movement_frames >= 3
                    self.message = "Listo: inicia la sentadilla" if self.ready else "Colócate de pie para iniciar"
                else:
                    initial = INITIAL_PHASES.get(self.lift_type, "IDLE")
                    self.ready = self.ready or (phase == initial and self.pose_frames >= 3)
                    active_phases = ACTIVE_PHASES.get(self.lift_type, set())
                    start = self.ready and phase in active_phases
                    self.message = "Listo: inicia el levantamiento" if self.ready else "Esperando postura inicial"
                if start:
                    self._start(frame, now)

            if self.state != "recording":
                return
            if has_pose:
                self.last_pose_at = now
            if self.mode == "normal":
                if now - self.started_at >= 300:
                    self.finish(reason="Duración máxima de cinco minutos alcanzada")
                return
            if self.pending is not None:
                if self._can_close(now):
                    self.finish()
                return
            # Con la máquina de estados se usa su profundidad robusta (mediana de varios
            # frames), no el ángulo crudo de un frame suelto.
            depth = metrics.get("knee_min") if (self.lift_type == "Squat" and phase is not None) else knee
            if depth is not None:
                if self.knee_min is None or depth < self.knee_min:
                    self.knee_min = depth
                    if self.lift_type == "Squat":
                        self.evidence_frame = frame.copy()
            if self.lift_type == "Squat" and phase is None:
                upright = knee is not None and hip is not None and knee >= 165 and hip >= 155
                self.return_frames = self.return_frames + 1 if upright else 0
                if self.return_frames >= 3:
                    valid = self.knee_min is not None and self.knee_min <= 100
                    if valid:
                        self._decide("Bueno")
                    elif self.knee_min is None:
                        self._decide("Nulo", "No se pudo medir la profundidad de la sentadilla.")
                    else:
                        self._decide("Nulo", f"Profundidad insuficiente: la rodilla bajó hasta {self.knee_min:.0f}° "
                                            "y se requiere 100° o menos.")
            elif status in {"VALIDO", "NO_VALIDO"}:
                self._decide("Bueno" if status == "VALIDO" else "Nulo", reason)
            if self.pending is None and now - self.last_pose_at >= 2:
                self._decide("Nulo", "Se perdió de vista al atleta durante el levantamiento.")
            elif self.pending is None and now - self.started_at >= 30:
                self._decide("Nulo", "No se completó el levantamiento en 30 segundos.")
            if self.pending is not None and self._can_close(now):
                self.finish()

    def _can_close(self, now):
        return (now - self.decided_at >= self.post_roll
                and now - self.video_start >= self.min_duration)

    def finish(self, result=None, reason=None):
        with self.lock:
            if self.state in {"done", "cancelled", "error"}:
                return
            if self.writer is None or self.state == "waiting":
                # Detenida antes de que empezara el levantamiento: no se guarda nada.
                self._discard_video()
                self.state = "cancelled"
                self.message = reason or "Grabación cancelada antes de iniciar"
                return
            self.writer.release()
            self.writer = None
            metrics = dict(self.last_metrics)
            if self.pending is not None:
                # El resultado ya estaba decidido; detener antes solo acorta el video.
                result, reason, metrics = self.pending
            result = "Sin evaluar" if self.mode == "normal" else result or "Nulo"
            if result == "Nulo" and not reason:
                reason = "El levantamiento no se completó."
            try:
                evidence = self.evidence_frame if self.evidence_frame is not None else self.last_frame
                if self.knee_min is not None:
                    metrics["knee_min"] = self.knee_min
                self.result = self.persist(self, evidence, result, reason, metrics)
                self.state = "done"
                self.message = "Intento automático guardado" if self.mode == "automatic" else "Video guardado"
            except Exception:
                self.state = "error"
                self.error = "No se pudo guardar el intento. El video permanece en el servidor."
                self.message = self.error
                raise
