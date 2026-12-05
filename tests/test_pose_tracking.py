import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/unifinalproject-test-matplotlib")

from pose_tracking import SubjectTracker


def person(cx, top, height, visibility=0.9):
    """Pose de pie simplificada: 33 puntos, centrada en cx, desde `top` con alto `height`."""
    points = [SimpleNamespace(x=cx, y=top + height * 0.5, visibility=0.1) for _ in range(33)]

    def put(index, dx, fy):
        points[index] = SimpleNamespace(x=cx + dx * height, y=top + fy * height, visibility=visibility)

    put(0, 0, 0.05)                                          # nariz
    put(11, -0.1, 0.18); put(12, 0.1, 0.18)                  # hombros
    put(13, -0.12, 0.33); put(14, 0.12, 0.33)                # codos
    put(23, -0.07, 0.5); put(24, 0.07, 0.5)                  # caderas
    put(25, -0.07, 0.73); put(26, 0.07, 0.73)                # rodillas
    put(27, -0.07, 0.95); put(28, 0.07, 0.95)                # tobillos
    return points


class SubjectTrackerTests(unittest.TestCase):
    def test_locks_on_the_main_athlete_and_ignores_person_behind(self):
        tracker = SubjectTracker()
        athlete = person(0.5, 0.1, 0.8)
        helper_behind = person(0.3, 0.2, 0.55)
        self.assertIsNone(tracker.select([helper_behind, athlete]))  # confirmando
        self.assertIsNone(tracker.select([athlete, helper_behind]))
        self.assertIs(tracker.select([helper_behind, athlete]), athlete)
        # MediaPipe puede devolverlas en otro orden o perder al atleta un frame:
        for _ in range(5):
            athlete = person(0.51, 0.12, 0.8)
            self.assertIs(tracker.select([athlete, person(0.3, 0.2, 0.55)]), athlete)
        self.assertIsNone(tracker.select([person(0.3, 0.2, 0.55)]))

    def test_rejects_skeleton_mixed_from_two_people(self):
        tracker = SubjectTracker(confirm_frames=1)
        mixed = person(0.5, 0.1, 0.8)
        # Cabeza y hombros del atleta, pierna izquierda tomada de alguien lejos y más abajo.
        mixed[25] = SimpleNamespace(x=0.1, y=0.95, visibility=0.9)
        mixed[27] = SimpleNamespace(x=0.1, y=1.6, visibility=0.9)
        self.assertIsNone(tracker.select([mixed]))
        self.assertEqual(tracker.rejected_frames, 1)

    def test_brief_helper_is_not_locked_before_athlete_appears(self):
        tracker = SubjectTracker()
        helper = person(0.15, 0.2, 0.55)
        self.assertIsNone(tracker.select([helper]))
        self.assertIsNone(tracker.select([]))
        athlete = person(0.5, 0.1, 0.8)
        for _ in range(2):
            self.assertIsNone(tracker.select([helper, athlete]))
        self.assertIs(tracker.select([athlete, helper]), athlete)

    def test_reacquires_after_athlete_leaves(self):
        tracker = SubjectTracker(lost_after_frames=2, confirm_frames=1)
        tracker.select([person(0.5, 0.1, 0.8)])
        for _ in range(3):
            tracker.select([])
        newcomer = person(0.2, 0.3, 0.4)
        self.assertIs(tracker.select([newcomer]), newcomer)


class AthleteSelectionTests(unittest.TestCase):
    def squat_athlete(self, cx):
        athlete = person(cx, 0.15, 0.7)
        # Manos a la altura de los hombros: sostiene la barra en la espalda.
        athlete[15] = SimpleNamespace(x=cx - 0.15, y=athlete[11].y, visibility=0.9)
        athlete[16] = SimpleNamespace(x=cx + 0.15, y=athlete[12].y, visibility=0.9)
        return athlete

    def test_prefers_person_holding_the_bar_over_centered_helper(self):
        tracker = SubjectTracker(lift_type="Squat", confirm_frames=1)
        helper = person(0.5, 0.1, 0.8)        # centrado y un poco más grande, manos abajo
        athlete = self.squat_athlete(0.25)    # a un lado (el celular no está centrado)
        self.assertIs(tracker.select([helper, athlete]), athlete)

    def test_tap_locks_the_touched_person_and_keeps_following(self):
        tracker = SubjectTracker(confirm_frames=1)
        left, right = person(0.25, 0.1, 0.8), person(0.75, 0.1, 0.8)
        tracker.select([left, right])
        tracker.request_target(0.76, 0.5)
        self.assertIs(tracker.select([left, right]), right)
        self.assertTrue(tracker.manual)
        for _ in range(5):
            left, right = person(0.25, 0.1, 0.8), person(0.74, 0.1, 0.8)
            self.assertIs(tracker.select([right, left]), right)
        tracker.clear_target()
        self.assertFalse(tracker.manual)

    def test_tap_on_empty_area_is_ignored_after_a_while(self):
        tracker = SubjectTracker(confirm_frames=1)
        athlete = person(0.3, 0.1, 0.8)
        tracker.request_target(0.9, 0.05, frames=2)
        tracker.select([athlete])
        tracker.select([athlete])
        self.assertIsNone(tracker.pending_point)
        self.assertFalse(tracker.manual)


class ReasonTests(unittest.TestCase):
    def test_every_nulo_explains_why(self):
        import main
        cases = [
            ("Squat", {"knee_min": 118}, "rodilla bajó hasta 118°"),
            ("Squat", {"knee_min": None}, "No se pudo medir la rodilla"),
            ("Bench", {"elbow_min": 130}, "codo llegó a 130°"),
            ("Deadlift", {"hip_max": 150}, "cadera llegó a 150°"),
        ]
        for lift, metrics, expected in cases:
            label, reason = main.explain_lift_metrics(lift, metrics)
            self.assertEqual(label, "Nulo")
            self.assertIn(expected, reason)
        self.assertEqual(main.explain_lift_metrics("Squat", {"knee_min": 90}), ("Bueno", None))


class RequirementBarTests(unittest.TestCase):
    def test_requirement_thresholds(self):
        import main
        self.assertTrue(main.requirement_met("Squat", {"knee_angle": 95}))
        self.assertFalse(main.requirement_met("Squat", {"knee_angle": 120}))
        self.assertTrue(main.requirement_met("Deadlift", {"hip_angle": 170, "knee_angle": 172}))
        self.assertFalse(main.requirement_met("Deadlift", {"hip_angle": 170, "knee_angle": 150}))
        self.assertTrue(main.requirement_met("Bench", {"elbow_angle": 100}))
        self.assertFalse(main.requirement_met("Bench", {"elbow_angle": None}))

    def test_green_bar_is_drawn_at_hip_height(self):
        import numpy as np
        import main
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        athlete = person(0.5, 0.1, 0.8)  # caderas en y = 0.5 -> fila 100
        main.draw_requirement_bar(frame, athlete, "Squat")
        green = (frame[:, :, 1] > 120) & (frame[:, :, 2] < 100)
        rows = np.where(green.any(axis=1))[0]
        self.assertTrue(any(95 <= r <= 105 for r in rows))
        self.assertGreater(green[100].sum(), 40)  # es horizontal y cruza al atleta


if __name__ == "__main__":
    unittest.main()
