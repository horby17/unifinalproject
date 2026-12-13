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
                                  clock=lambda: self.now, writer_factory=Writer, min_duration=0, post_roll=0,
                                  arm_delay=0)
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


class NotASquatTests(unittest.TestCase):
    """Caminar hacia la posición o acomodarse no debe convertirse en un Nulo."""

    def feed(self, machine, sequence):
        results = []
        for i, item in enumerate(sequence):
            knee, hip = item[0], item[1]
            other = item[2] if len(item) > 2 else None
            results.append(machine.update({"knee_angle": knee, "hip_angle": hip, "knee_angle_other": other}, i * 100))
        return results

    def test_shallow_knee_bend_is_discarded(self):
        machine = SquatStateMachine()
        steps = [(175, 175)] * 3 + [(145, 160)] * 3 + [(140, 160)] * 3 + [(160, 165)] * 2 + [(175, 175)] * 4
        results = self.feed(machine, steps)
        self.assertIn("discard", [r.event for r in results])
        self.assertNotIn("fail", [r.event for r in results])
        self.assertEqual(machine.phase, SquatPhase.STANDING)
        self.assertTrue(machine.ready)

    def test_one_leg_bent_while_the_other_stays_straight_is_a_step(self):
        machine = SquatStateMachine()
        steps = ([(175, 175, 175)] * 3 + [(140, 160, 172)] * 2 + [(120, 150, 170)] * 3
                 + [(150, 165, 175)] * 2 + [(175, 175, 175)] * 4)
        results = self.feed(machine, steps)
        self.assertEqual([r.event for r in results if r.event], ["start", "discard"])

    def test_real_shallow_squat_is_still_a_nulo(self):
        machine = SquatStateMachine()
        steps = ([(175, 175, 175)] * 3 + [(140, 140, 142)] * 2 + [(118, 120, 119)] * 4
                 + [(150, 150, 150)] * 2 + [(175, 175, 175)] * 4)
        results = self.feed(machine, steps)
        self.assertEqual([r.event for r in results if r.event], ["start", "fail"])

    def test_recording_goes_back_to_waiting_after_a_discarded_move(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        clock = {"now": 0.0}

        class Writer:
            def __init__(self, *args): pass
            def isOpened(self): return True
            def write(self, frame): pass
            def release(self): pass

        recording = LiftRecording("admin", 1, "Squat", "automatic", temp.name, lambda *a: {},
                                  clock=lambda: clock["now"], writer_factory=Writer, min_duration=0,
                                  post_roll=0, arm_delay=0)
        machine = SquatStateMachine()
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        steps = [(175, 175)] * 3 + [(145, 160)] * 3 + [(140, 160)] * 3 + [(160, 165)] * 2 + [(175, 175)] * 4
        for i, (knee, hip) in enumerate(steps):
            clock["now"] += 0.1
            r = machine.update({"knee_angle": knee, "hip_angle": hip}, i * 100)
            recording.process(frame, True, {"knee_angle": knee, "hip_angle": hip}, r.phase.value, r.status, r.reason)
        self.assertEqual(recording.state, "waiting")
        self.assertTrue(recording.ready)


class ThighDepthTests(unittest.TestCase):
    """La cadera tiene que bajar al nivel de la rodilla (muslo paralelo), no solo la rodilla."""

    def run_squat(self, bottom_thigh):
        machine = SquatStateMachine()
        steps = ([(175, 175, -85)] * 3 + [(140, 140, -50)] * 2 + [(90, 90, bottom_thigh)] * 4
                 + [(140, 140, -50)] * 2 + [(175, 175, -85)] * 4)
        events = []
        for i, (knee, hip, thigh) in enumerate(steps):
            r = machine.update({"knee_angle": knee, "hip_angle": hip, "thigh_angle": thigh}, i * 100)
            if r.event:
                events.append(r.event)
        return machine, events

    def test_thigh_parallel_is_good(self):
        machine, events = self.run_squat(-5)
        self.assertEqual(events, ["start", "lockout"])
        self.assertEqual(machine.status, "VALIDO")

    def test_hip_above_knee_is_a_nulo_even_if_the_knee_angle_passes(self):
        machine, events = self.run_squat(-35)
        self.assertEqual(events, ["start", "fail"])
        self.assertIn("la cadera quedó por encima de la rodilla", machine.reason)
        self.assertIn("35°", machine.reason)

    def test_without_thigh_measurement_the_knee_rule_still_decides(self):
        machine, events = self.run_squat(None)
        self.assertEqual(machine.status, "VALIDO")


class ThighAngleTests(unittest.TestCase):
    def test_angle_uses_the_standing_thigh_length(self):
        import main
        self.assertAlmostEqual(main.thigh_angle((0, -100), 100), -90)
        self.assertAlmostEqual(main.thigh_angle((100, 0), 100), 0)
        # De frente el muslo se ve corto al bajar: la cadera a la altura de la rodilla es paralelo.
        self.assertAlmostEqual(main.thigh_angle((5, 0), 100), 0)
        self.assertAlmostEqual(main.thigh_angle((80, -50), 100), -30, places=0)
        self.assertIsNone(main.thigh_angle(None, 100))
        self.assertIsNone(main.thigh_angle((10, 10), None))


class DeepBendIsEvaluatedTests(unittest.TestCase):
    def test_deep_bend_is_evaluated_even_if_the_other_knee_reads_straight(self):
        machine = SquatStateMachine()
        steps = ([(175, 175, 175)] * 3 + [(140, 140, 172)] * 2 + [(80, 90, 170)] * 4
                 + [(140, 150, 172)] * 2 + [(175, 175, 175)] * 4)
        events = [machine.update({"knee_angle": k, "hip_angle": h, "knee_angle_other": o}, i * 100).event
                  for i, (k, h, o) in enumerate(steps)]
        self.assertIn("lockout", events)
        self.assertNotIn("discard", events)
