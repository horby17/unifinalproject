"""Concordancia entre el sistema y la evaluación de referencia de los jueces.

Implementa la fase de verificación del protocolo:
  * Cada video lo valoran de forma independiente al menos ``MIN_JUDGES`` evaluadores
    (entrenadores o jueces): "Bueno" (cumple) o "Nulo" (no cumple).
  * La decisión de la mayoría es el resultado de referencia. Un empate no da referencia.
  * El resultado del sistema se compara con esa referencia mediante exactitud, precisión,
    sensibilidad, puntuación F1 y coeficiente Kappa de Cohen, por levantamiento y en general.
  * Criterio de aceptación: exactitud y F1 >= 80 % y Kappa de Cohen >= 0.61 (sustancial).

Además se calcula el Kappa de Fleiss entre los jueces (concordancia de los evaluadores entre
sí), que sirve para saber qué tan confiable es la propia referencia.

La clase positiva es "Bueno" (el levantamiento cumple el criterio).
"""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

DECISIONS = ("Bueno", "Nulo")
POSITIVE = "Bueno"
MIN_JUDGES = 3
MIN_ACCURACY = 0.80
MIN_F1 = 0.80
MIN_KAPPA = 0.61


def reference_decision(votes: Sequence[str], min_judges: int = MIN_JUDGES) -> Optional[str]:
    """Decisión de la mayoría; None si hay menos jueces de los requeridos o hay empate."""
    votes = [vote for vote in votes if vote in DECISIONS]
    if len(votes) < min_judges:
        return None
    counts = Counter(votes)
    good, null = counts["Bueno"], counts["Nulo"]
    if good == null:
        return None
    return "Bueno" if good > null else "Nulo"


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return numerator / denominator if denominator else None


def cohen_kappa(pairs: Sequence[Tuple[str, str]]) -> Optional[float]:
    """Kappa de Cohen entre dos evaluaciones (sistema, referencia)."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(1 for system, reference in pairs if system == reference) / n
    expected = 0.0
    for label in DECISIONS:
        p_system = sum(1 for system, _ in pairs if system == label) / n
        p_reference = sum(1 for _, reference in pairs if reference == label) / n
        expected += p_system * p_reference
    if expected >= 1.0:
        # Ambas evaluaciones usaron una sola categoría: kappa no está definido.
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1 - expected)


def agreement_metrics(pairs: Iterable[Tuple[str, str]]) -> Dict[str, Optional[float]]:
    """Métricas del protocolo para pares (resultado del sistema, referencia)."""
    pairs = [(s, r) for s, r in pairs if s in DECISIONS and r in DECISIONS]
    tp = sum(1 for s, r in pairs if s == POSITIVE and r == POSITIVE)
    fp = sum(1 for s, r in pairs if s == POSITIVE and r != POSITIVE)
    fn = sum(1 for s, r in pairs if s != POSITIVE and r == POSITIVE)
    tn = sum(1 for s, r in pairs if s != POSITIVE and r != POSITIVE)
    n = len(pairs)
    precision = _ratio(tp, tp + fp)
    sensitivity = _ratio(tp, tp + fn)
    f1 = (2 * precision * sensitivity / (precision + sensitivity)
          if precision is not None and sensitivity is not None and precision + sensitivity else None)
    accuracy = _ratio(tp + tn, n)
    kappa = cohen_kappa(pairs)
    accepted = (accuracy is not None and f1 is not None and kappa is not None
                and accuracy >= MIN_ACCURACY and f1 >= MIN_F1 and kappa >= MIN_KAPPA)
    return {
        "n": n, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "accuracy": accuracy, "precision": precision, "sensitivity": sensitivity,
        "f1": f1, "kappa": kappa, "accepted": accepted if n else None,
    }


def fleiss_kappa(items: Iterable[Sequence[str]]) -> Optional[float]:
    """Kappa de Fleiss entre jueces. Cada elemento son las decisiones de un video.

    Usa solo videos con al menos dos valoraciones; admite distinto número de jueces por
    video (cada video pesa según sus propias valoraciones)."""
    items = [[v for v in votes if v in DECISIONS] for votes in items]
    items = [votes for votes in items if len(votes) >= 2]
    if not items:
        return None
    agreement_per_item = []
    totals = Counter()
    ratings = 0
    for votes in items:
        counts = Counter(votes)
        n = len(votes)
        agreement_per_item.append(sum(c * (c - 1) for c in counts.values()) / (n * (n - 1)))
        totals.update(counts)
        ratings += n
    observed = sum(agreement_per_item) / len(agreement_per_item)
    expected = sum((totals[label] / ratings) ** 2 for label in DECISIONS)
    if expected >= 1.0:
        return 1.0 if observed == 1.0 else None
    return (observed - expected) / (1 - expected)


def kappa_level(kappa: Optional[float]) -> str:
    """Escala de Landis y Koch (la que usa el protocolo: 0.61 = sustancial)."""
    if kappa is None:
        return "Sin datos"
    if kappa < 0:
        return "Pobre"
    for limit, label in ((0.20, "Leve"), (0.40, "Aceptable"), (0.60, "Moderada"), (0.80, "Sustancial")):
        if kappa <= limit:
            return label
    return "Casi perfecta"


def build_report(attempts: Sequence[Dict], min_judges: int = MIN_JUDGES) -> Dict:
    """``attempts``: dicts con ``lift_type``, ``ai_result`` y ``votes`` (lista de decisiones).

    Devuelve las métricas por levantamiento y en general, más el estado del muestreo."""
    groups: Dict[str, List[Tuple[str, str]]] = {}
    votes_by_lift: Dict[str, List[Sequence[str]]] = {}
    pending = ties = without_ai = 0
    for attempt in attempts:
        votes = attempt["votes"]
        lift = attempt["lift_type"]
        votes_by_lift.setdefault(lift, []).append(votes)
        valid_votes = [v for v in votes if v in DECISIONS]
        if len(valid_votes) < min_judges:
            pending += 1
            continue
        reference = reference_decision(valid_votes, min_judges)
        if reference is None:
            ties += 1
            continue
        if attempt["ai_result"] not in DECISIONS:
            without_ai += 1
            continue
        groups.setdefault(lift, []).append((attempt["ai_result"], reference))
    by_lift = {lift: agreement_metrics(pairs) for lift, pairs in groups.items()}
    for lift, metrics in by_lift.items():
        metrics["fleiss"] = fleiss_kappa(votes_by_lift.get(lift, []))
    overall = agreement_metrics(pair for pairs in groups.values() for pair in pairs)
    overall["fleiss"] = fleiss_kappa(v for votes in votes_by_lift.values() for v in votes)
    return {
        "by_lift": by_lift, "overall": overall, "total": len(attempts),
        "pending": pending, "ties": ties, "without_ai": without_ai, "min_judges": min_judges,
    }
