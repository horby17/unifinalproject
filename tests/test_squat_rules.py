"""Máquina de estados de la sentadilla (squat_rules) y su uso en la grabación automática."""

import os
import tempfile
import unittest

os.environ.setdefault("MPLCONFIGDIR", "/tmp/unifinalproject-test-matplotlib")

import numpy as np

from recording_engine import LiftRecording
from squat_rules import SquatPhase, SquatStateMachine


def run(sequence, machine=None):
    """sequence: lista de (rodilla, cadera). Devuelve (máquina, fases visitadas, eventos)."""
    machine = machine or SquatStateMachine()
    phases, events = [], []
    for i, (knee, hip) in enumerate(sequence):
        result = machine.update({"knee_angle": knee, "hip_angle": hip}, i * 33)
        if not phases or phases[-1] != result.phase:
            phases.append(result.phase)
        if result.event:
            events.append(result.event)
    return machine, phases, events, result


STAND = [(175, 175)] * 4
DOWN = [(160, 165), (145, 150), (135, 140), (125, 130), (115, 120), (105, 110)]
DEEP = [(95, 95), (88, 90), (85, 88), (85, 88), (86, 88)]
UP = [(100, 105), (115, 120), (130, 135), (150, 150), (165, 160)]


class SquatStateMachineTests(unittest.TestCase):
    def test_valid_squat_goes_through_every_phase(self):
        machine, phases, events, result = run(STAND + DOWN + DEEP + UP + STAND)
        self.assertEqual(phases, [SquatPhase.STANDING, SquatPhase.DESCENDING, SquatPhase.BOTTOM_POSITION,
                                  SquatPhase.ASCENDING, SquatPhase.LOCKOUT])
        self.assertEqual(events, ["start", "lockout"])
        self.assertEqual(result.status, "VALIDO")
        self.assertLessEqual(result.metrics["knee_min"], 100)
        self.assertTrue(result.metrics["evaluable"])

    def test_shallow_squat_keeps_the_existing_message(self):
        shallow = [(140, 145), (125, 130), (120, 125), (118, 124), (118, 124)]
        machine, phases, events, result = run(STAND + shallow + UP[2:] + STAND)
        self.assertEqual(result.status, "NO_VALIDO")
        self.assertTrue(result.reason.startswith("Profundidad insuficiente: la rodilla bajó hasta"))
        self.assertIn("100° o menos", result.reason)

    def test_single_frame_spike_does_not_count_as_depth(self):
        shallow = [(140, 145), (125, 130), (60, 125), (120, 125), (118, 124), (118, 124)]
        _, _, _, result = run(STAND + shallow + UP[2:] + STAND)
        self.assertEqual(result.status, "NO_VALIDO")
        self.assertGreater(result.metrics["knee_min"], 100)

    def test_brief_flicker_does_not_start_the_descent(self):
        flicker = [(175, 175), (140, 175), (175, 175), (140, 175), (175, 175)]
        machine, phases, events, _ = run(STAND + flicker)
        self.assertEqual(phases, [SquatPhase.STANDING])
        self.assertEqual(events, [])

    def test_needs_to_stand_before_starting(self):
        machine, phases, _, _ = run(DEEP + DOWN)
        self.assertEqual(phases, [SquatPhase.STANDING])
        self.assertFalse(machine.ready)

    def test_missing_measurements_cause_no_transitions(self):
        gap = [(None, None)] * 10
        machine, phases, _, result = run(STAND + DOWN[:4] + gap)
        self.assertEqual(result.phase, SquatPhase.DESCENDING)
        self.assertEqual(result.status, "PENDIENTE")

    def test_attempt_without_depth_measurements_is_not_evaluable(self):
        hidden_bottom = [(None, 130)] * 8
        _, _, _, result = run(STAND + DOWN[:3] + hidden_bottom + [(160, 160), (170, 170), (172, 170)] * 2 + STAND)
        # Sin mediciones fiables del fondo no se inventa un resultado "Bueno".
        self.assertNotEqual(result.status, "VALIDO")

    def test_reset_starts_a_new_attempt(self):
        machine, _, _, _ = run(STAND + DOWN + DEEP + UP + STAND)
        machine.reset()
        self.assertEqual(machine.phase, SquatPhase.STANDING)
        self.assertIsNone(machine.depth.value)


class SquatRecordingTests(unittest.TestCase):
    """La grabación automática usa las fases de la máquina cuando el stream las envía."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now = 1.0
        self.saved = []

    def test_recording_follows_squat_phases_and_robust_depth(self):
        class Writer:
            def __init__(self, *args): pass
            def isOpened(self): return True
            def write(self, frame): pass
            def release(self): pass

        def persist(recording, frame, result, reason, metrics):
            self.saved.append((result, reason, metrics))
            return {"ai_result": result, "fail_reason": reason}

        recording = LiftRecording("admin", 1, "Squat", "automatic", self.temp.name, persist,
                                  clock=lambda: self.now, writer_factory=Writer, min_duration=0, post_roll=0)
        machine = SquatStateMachine()
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        for i, (knee, hip) in enumerate(STAND + DOWN + DEEP + UP + STAND):
            self.now += 0.05
            result = machine.update({"knee_angle": knee, "hip_angle": hip}, i * 50)
            recording.process(frame, True, result.metrics, result.phase.value, result.status, result.reason)
        self.assertEqual(recording.state, "done")
        self.assertEqual(self.saved[0][0], "Bueno")
        self.assertEqual(self.saved[0][2]["knee_min"], machine.depth.value)


if __name__ == "__main__":
    unittest.main()


class SquatLowFrameRateTests(unittest.TestCase):
    """Con la cámara del celular por internet llegan pocos frames por segundo."""

    def run_at(self, sequence, frame_ms):
        machine = SquatStateMachine()
        phases, events = [], []
        for i, (knee, hip) in enumerate(sequence):
            result = machine.update({"knee_angle": knee, "hip_angle": hip}, int(i * frame_ms))
            if not phases or phases[-1] != result.phase:
                phases.append(result.phase)
            if result.event:
                events.append(result.event)
        return phases, events, result

    def test_squat_at_three_fps_is_detected_start_to_end(self):
        # ~3 FPS: una sentadilla de ~2 s deja muy pocos frames en cada fase.
        sequence = [(175, 175)] * 2 + [(140, 140), (110, 115), (88, 90), (86, 88), (87, 88),
                                       (120, 125), (150, 150), (172, 170), (175, 175)]
        phases, events, result = self.run_at(sequence, 333)
        self.assertEqual(events, ["start", "lockout"])
        self.assertEqual(phases[-1], SquatPhase.LOCKOUT)
        self.assertEqual(result.status, "VALIDO")

    def test_missing_measurement_does_not_break_the_streak(self):
        sequence = [(175, 175), (None, None), (175, 175), (140, 140), (None, None), (130, 135),
                    (88, 90), (86, 88), (87, 88), (120, 125), (150, 150), (None, None),
                    (172, 170), (175, 175)]
        phases, events, result = self.run_at(sequence, 200)
        self.assertEqual(events, ["start", "lockout"])

    def test_full_frame_rate_keeps_the_original_confirmation(self):
        # A 30 FPS siguen haciendo falta 3 frames: dos frames sueltos no inician el descenso.
        flicker = [(175, 175)] * 4 + [(140, 175), (140, 175), (175, 175)] * 3
        phases, events, _ = self.run_at(flicker, 33)
        self.assertEqual(events, [])

    def test_long_gap_resets_the_streak(self):
        sequence = [(175, 175)] * 4 + [(140, 140)] + [(None, None)] * 10 + [(140, 140)]
        phases, events, _ = self.run_at(sequence, 100)
        self.assertEqual(events, [])
