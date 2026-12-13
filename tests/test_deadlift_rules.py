"""Máquina de estados del peso muerto (deadlift_rules)."""

import unittest

from deadlift_rules import DeadliftPhase, DeadliftState

STAND = [(175, 175, -1.2)] * 4
BEND_TO_FLOOR = [(150, 130, -0.3), (130, 100, 0.2), (115, 75, 0.45), (112, 70, 0.5), (112, 70, 0.5)]
PULL = [(125, 90, 0.3), (140, 115, 0.0), (155, 140, -0.5), (165, 160, -0.9)]
LOCK = [(175, 172, -1.2)] * 4


def run(sequence, frame_ms=100):
    state = DeadliftState()
    phases, events = [], []
    for i, (knee, hip, hands) in enumerate(sequence):
        result = state.update({"knee_angle": knee, "hip_angle": hip, "hands_below_knee": hands}, i * frame_ms)
        if not phases or phases[-1] != result.phase:
            phases.append(result.phase)
        if result.event:
            events.append(result.event)
    return state, phases, events


class DeadliftRulesTests(unittest.TestCase):
    def test_full_deadlift_from_the_floor_is_good(self):
        state, phases, events = run(STAND + BEND_TO_FLOOR + PULL + LOCK)
        self.assertEqual(events, ["start", "lockout"])
        self.assertEqual(state.status, "VALIDO")
        self.assertEqual(phases, [DeadliftPhase.SETUP, DeadliftPhase.PULL, DeadliftPhase.LOCKOUT])

    def test_holding_at_the_bottom_before_pulling_is_still_good(self):
        hold = [(112, 70, 0.5)] * 20
        state, _, events = run(STAND + BEND_TO_FLOOR + hold + PULL + LOCK)
        self.assertEqual(events, ["start", "lockout"])

    def test_standing_or_walking_is_never_an_attempt(self):
        walking = [(175, 175, -1.2), (150, 165, -1.0), (170, 170, -1.1), (155, 160, -1.0)] * 5
        state, phases, events = run(walking)
        self.assertEqual(events, [])
        self.assertEqual(phases, [DeadliftPhase.SETUP])

    def test_not_going_down_to_the_floor_is_a_nulo(self):
        half = [(160, 135, -0.6), (150, 120, -0.4), (150, 118, -0.4), (150, 118, -0.4)]
        up = [(160, 140, -0.7), (168, 160, -1.0)]
        state, _, events = run(STAND + half + up + LOCK)
        self.assertEqual(events, ["start", "fail"])
        self.assertEqual(state.status, "NO_VALIDO")
        self.assertIn("No se inició desde el suelo", state.reason)

    def test_without_visible_hands_the_hip_bend_decides(self):
        half = [(160, 135, None), (150, 120, None), (150, 118, None), (150, 118, None)]
        up = [(160, 140, None), (168, 160, None)]
        state, _, events = run(STAND + half + up + LOCK)
        self.assertEqual(events, ["start", "fail"])
        self.assertIn("la cadera solo se flexionó hasta 118°", state.reason)

    def test_pulling_and_dropping_without_lockout_is_a_nulo(self):
        partial = [(125, 90, 0.3), (140, 115, 0.0), (145, 125, -0.2), (145, 125, -0.2)]
        back = [(130, 100, 0.2), (120, 85, 0.4), (115, 75, 0.45), (112, 70, 0.5)]
        state, _, events = run(STAND + BEND_TO_FLOOR + partial + back)
        self.assertEqual(events, ["start", "fail"])
        self.assertIn("Sin bloqueo completo", state.reason)

    def test_low_frame_rate_still_detects_the_lift(self):
        sequence = [(175, 175, -1.2)] * 2 + [(115, 75, 0.45), (112, 70, 0.5), (112, 70, 0.5),
                                             (140, 115, 0.0), (160, 150, -0.8), (175, 172, -1.2),
                                             (175, 172, -1.2), (175, 172, -1.2)]
        state, _, events = run(sequence, frame_ms=300)
        self.assertEqual(events, ["start", "lockout"])

    def test_missing_frames_do_not_break_the_attempt(self):
        gaps = []
        for item in STAND + BEND_TO_FLOOR + PULL + LOCK:
            gaps += [item, (None, None, None)]
        state, _, events = run(gaps, frame_ms=50)
        self.assertEqual(events, ["start", "lockout"])


if __name__ == "__main__":
    unittest.main()
