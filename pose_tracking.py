"""Selección y seguimiento del atleta cuando la cámara ve a varias personas.

Con ``num_poses=1`` MediaPipe puede saltar del atleta a un ayudante que está detrás,
o armar un esqueleto con partes de ambos. Aquí se detectan varias poses y se sigue
siempre a la misma persona por continuidad; los esqueletos incoherentes se descartan.
"""

import math

LEFT_SHOULDER, RIGHT_SHOULDER = 11, 12
LEFT_ELBOW, RIGHT_ELBOW = 13, 14
LEFT_HIP, RIGHT_HIP = 23, 24
LEFT_KNEE, RIGHT_KNEE = 25, 26
LEFT_ANKLE, RIGHT_ANKLE = 27, 28
NOSE = 0

MIN_VISIBILITY = 0.5


def _visible(point, threshold=MIN_VISIBILITY):
    return getattr(point, "visibility", 1.0) >= threshold


def _midpoint(landmarks, a, b):
    points = [landmarks[i] for i in (a, b) if _visible(landmarks[i])]
    if not points:
        return None
    return (sum(p.x for p in points) / len(points), sum(p.y for p in points) / len(points))


def _distance(p, q):
    return math.hypot(p[0] - q[0], p[1] - q[1])


def _segment(landmarks, a, b):
    if _visible(landmarks[a]) and _visible(landmarks[b]):
        return _distance((landmarks[a].x, landmarks[a].y), (landmarks[b].x, landmarks[b].y))
    return None


def describe_pose(landmarks):
    """Centro, escala (largo del torso), caja y visibilidad de una pose, o None si no sirve."""
    shoulders = _midpoint(landmarks, LEFT_SHOULDER, RIGHT_SHOULDER)
    hips = _midpoint(landmarks, LEFT_HIP, RIGHT_HIP)
    if not shoulders or not hips:
        return None
    torso = _distance(shoulders, hips)
    if torso < 0.02:
        return None
    visible = [p for p in landmarks if _visible(p)]
    xs, ys = [p.x for p in visible], [p.y for p in visible]
    return {
        "center": ((shoulders[0] + hips[0]) / 2, (shoulders[1] + hips[1]) / 2),
        "torso": torso,
        "bbox": (min(xs), min(ys), max(xs), max(ys)),
        "visibility": sum(getattr(p, "visibility", 1.0) for p in landmarks) / len(landmarks),
    }


def is_coherent(landmarks, info):
    """Descarta esqueletos mezclados: partes de una persona unidas a otra quedan desproporcionadas."""
    torso = info["torso"]
    # Brazos y piernas izquierdos y derechos deben medir parecido.
    for left, right in (
        ((LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW)),
        ((LEFT_KNEE, LEFT_ANKLE), (RIGHT_KNEE, RIGHT_ANKLE)),
    ):
        a, b = _segment(landmarks, *left), _segment(landmarks, *right)
        if a and b and max(a, b) / max(min(a, b), 1e-6) > 2.5:
            return False
    # Ningún segmento puede ser varias veces más largo que el torso.
    for a, b in ((LEFT_HIP, LEFT_KNEE), (RIGHT_HIP, RIGHT_KNEE), (LEFT_KNEE, LEFT_ANKLE),
                 (RIGHT_KNEE, RIGHT_ANKLE), (LEFT_SHOULDER, LEFT_ELBOW), (RIGHT_SHOULDER, RIGHT_ELBOW)):
        length = _segment(landmarks, a, b)
        if length and length > 2.2 * torso:
            return False
    # La cabeza debe estar cerca de los hombros.
    shoulders = _midpoint(landmarks, LEFT_SHOULDER, RIGHT_SHOULDER)
    if _visible(landmarks[NOSE]) and shoulders:
        if _distance((landmarks[NOSE].x, landmarks[NOSE].y), shoulders) > 1.5 * torso:
            return False
    return True


LEFT_WRIST, RIGHT_WRIST = 15, 16


def holds_bar(landmarks, info, lift_type):
    """Pista de quién es el atleta: la postura de quien sostiene la barra.
    Sentadilla: manos a la altura de los hombros (barra en la espalda).
    Banca: torso acostado (más horizontal que vertical)."""
    shoulders = _midpoint(landmarks, LEFT_SHOULDER, RIGHT_SHOULDER)
    hips = _midpoint(landmarks, LEFT_HIP, RIGHT_HIP)
    if not shoulders or not hips:
        return False
    if lift_type == "Squat":
        wrists = [landmarks[i] for i in (LEFT_WRIST, RIGHT_WRIST) if _visible(landmarks[i])]
        return len(wrists) == 2 and all(abs(w.y - shoulders[1]) <= 0.6 * info["torso"] for w in wrists)
    if lift_type == "Bench":
        return abs(shoulders[0] - hips[0]) > abs(shoulders[1] - hips[1])
    return False


class SubjectTracker:
    """Elige al atleta y lo sigue por continuidad.

    Automático: la persona que sostiene la barra, grande y visible. Manual: el usuario
    toca al atleta en la imagen (``request_target``) y se sigue a esa persona.
    """

    def __init__(self, max_jump=0.8, lost_after_frames=15, torso_ratio=(0.55, 1.8), confirm_frames=3,
                 lift_type=None):
        self.max_jump = max_jump
        self.lost_after_frames = lost_after_frames
        self.torso_ratio = torso_ratio
        self.lift_type = lift_type
        self.center = None
        self.torso = None
        self.missed = 0
        self.rejected_frames = 0
        # Antes de fijar a alguien se exige verlo en el mismo lugar varios frames,
        # para no quedarse con un ayudante que apareció un instante.
        self.confirm_frames = confirm_frames
        self.candidate = None
        self.candidate_hits = 0
        self.manual = False
        self.pending_point = None
        self.pending_frames = 0
        self.last_candidates = []

    @property
    def locked(self):
        return self.center is not None

    def reset(self):
        self.center = None
        self.torso = None
        self.missed = 0
        self.candidate = None
        self.candidate_hits = 0
        self.manual = False

    def request_target(self, x, y, frames=30):
        """El usuario tocó la imagen en (x, y) normalizados: seguir a la persona que esté ahí."""
        self.pending_point = (x, y)
        self.pending_frames = frames

    def clear_target(self):
        self.pending_point = None
        self.reset()

    def _acquire_score(self, landmarks, info):
        x0, y0, x1, y1 = info["bbox"]
        area = max(x1 - x0, 0.0) * max(y1 - y0, 0.0)
        # Estar al centro ayuda poco: con un celular frente a la cámara el centro no es el atleta.
        centrality = 1.0 - 2 * min(abs(info["center"][0] - 0.5), 0.5)
        bar_bonus = 3.0 if holds_bar(landmarks, info, self.lift_type) else 1.0
        return area * info["visibility"] * (0.5 + centrality) * bar_bonus

    def _lock_at_point(self, candidates):
        x, y = self.pending_point
        hits = []
        for landmarks, info in candidates:
            x0, y0, x1, y1 = info["bbox"]
            pad = 0.25 * info["torso"]
            if x0 - pad <= x <= x1 + pad and y0 - pad <= y <= y1 + pad:
                hits.append((_distance((x, y), info["center"]), landmarks, info))
        if not hits:
            self.pending_frames -= 1
            if self.pending_frames <= 0:
                self.pending_point = None  # no había nadie donde se tocó
            return None
        _, landmarks, info = min(hits, key=lambda hit: hit[0])
        self.reset()
        self.center, self.torso = info["center"], info["torso"]
        self.manual = True
        self.pending_point = None
        return landmarks

    def select(self, poses):
        """Devuelve los landmarks del atleta en este frame, o None si no se ve con claridad."""
        candidates = []
        for landmarks in poses or []:
            info = describe_pose(landmarks)
            if info is None:
                continue
            if not is_coherent(landmarks, info):
                self.rejected_frames += 1
                continue
            candidates.append((landmarks, info))
        self.last_candidates = [landmarks for landmarks, _ in candidates]

        if self.pending_point is not None:
            chosen = self._lock_at_point(candidates)
            if chosen is not None:
                return chosen

        if self.center is None:
            return self._acquire(candidates)

        chosen = best_distance = None
        for landmarks, info in candidates:
            ratio = info["torso"] / self.torso
            if not self.torso_ratio[0] <= ratio <= self.torso_ratio[1]:
                continue  # otra persona más cerca o más lejos de la cámara
            distance = _distance(info["center"], self.center) / self.torso
            if distance <= self.max_jump * (1 + self.missed) and (
                    best_distance is None or distance < best_distance):
                chosen, best_distance = (landmarks, info), distance

        if chosen is None:
            self.missed += 1
            # Si el usuario eligió al atleta, se le espera más antes de buscar a otro.
            patience = self.lost_after_frames * (4 if self.manual else 1)
            if self.missed > patience:
                self.reset()
            return None

        landmarks, info = chosen
        # Promedio móvil para tolerar ruido sin seguir saltos bruscos.
        self.center = tuple(0.6 * c + 0.4 * n for c, n in zip(self.center, info["center"]))
        self.torso = 0.8 * self.torso + 0.2 * info["torso"]
        self.missed = 0
        return landmarks

    def _acquire(self, candidates):
        if not candidates:
            self.missed += 1
            if self.missed > self.lost_after_frames:
                self.reset()
            return None
        landmarks, info = max(candidates, key=lambda item: self._acquire_score(*item))
        same_person = (
            self.candidate is not None
            and _distance(info["center"], self.candidate["center"]) <= self.max_jump * self.candidate["torso"]
        )
        self.candidate_hits = self.candidate_hits + 1 if same_person else 1
        self.candidate = info
        self.missed = 0
        if self.candidate_hits < self.confirm_frames:
            return None
        self.center, self.torso = info["center"], info["torso"]
        self.candidate, self.candidate_hits = None, 0
        return landmarks
