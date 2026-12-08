"""Pruebas de estabilidad, validación y ángulos (pose_quality) con datos sintéticos.

Los resultados numéricos (reducción de temblor, retraso) se imprimen con ``-v`` para que
queden registrados; las aserciones fijan los mínimos aceptables."""

import math
import os
import random
import time
import unittest
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/unifinalproject-test-matplotlib")

from pose_quality import (
    LOW_CONFIDENCE, MISSING, VALID, LandmarkSmoother, OneEuroFilter, PoseFrameProcessor,
    StableExtremum, angle_2d, angle_3d, compute_joint_angles, landmark_status,
)


def point(x, y, z=0.0, visibility=0.95, presence=0.95):
    return SimpleNamespace(x=x, y=y, z=z, visibility=visibility, presence=presence)


def standing_pose(jitter=0.0, rng=None, knee_bend=0.0, **overrides):
    """33 landmarks de una persona de perfil; ``knee_bend`` desplaza la cadera hacia atrás."""
    rng = rng or random.Random(0)
    n = lambda: rng.gauss(0, jitter) if jitter else 0.0  # noqa: E731
    pts = [point(0.5 + n(), 0.5 + n(), visibility=0.2, presence=0.9) for _ in range(33)]
    base = {
        11: (0.50, 0.30), 12: (0.50, 0.30), 13: (0.50, 0.42), 14: (0.50, 0.42),
        15: (0.50, 0.52), 16: (0.50, 0.52), 23: (0.50 - knee_bend, 0.55), 24: (0.50 - knee_bend, 0.55),
        25: (0.52, 0.72), 26: (0.52, 0.72), 27: (0.50, 0.90), 28: (0.50, 0.90),
    }
    for index, (x, y) in base.items():
        pts[index] = point(x + n(), y + n())
    for index, value in overrides.items():
        pts[int(index)] = value
    return pts


class LandmarkValidationTests(unittest.TestCase):
    def test_visibility_and_presence_are_both_required(self):
        self.assertEqual(landmark_status(point(0.5, 0.5), 25), VALID)
        self.assertEqual(landmark_status(point(0.5, 0.5, visibility=0.1), 25), LOW_CONFIDENCE)
        self.assertEqual(landmark_status(point(0.5, 0.5, presence=0.1), 25), LOW_CONFIDENCE)

    def test_missing_or_invalid_coordinates(self):
        self.assertEqual(landmark_status(None, 25), MISSING)
        self.assertEqual(landmark_status(point(float("nan"), 0.5), 25), MISSING)
        self.assertEqual(landmark_status(SimpleNamespace(x=None, y=0.4), 25), MISSING)

    def test_unreliable_joint_never_produces_an_angle(self):
        hidden_knee = point(0.52, 0.72, presence=0.05)   # visible pero fuera de la imagen
        processor = PoseFrameProcessor()
        result = processor.process(standing_pose(**{"25": hidden_knee, "26": hidden_knee}), t=0.0, side="left")
        self.assertIsNone(result.angles["knee_angle"])
        self.assertIsNone(result.angles["hip_angle"])
        # Llega con visibilidad 0 para que las reglas existentes también la descarten.
        self.assertEqual(result.landmarks[25].visibility, 0.0)
        self.assertEqual(result.statuses[25], LOW_CONFIDENCE)
        self.assertGreater(processor.stats.angles_discarded["knee_angle"], 0)

    def test_previous_value_is_not_reported_as_current(self):
        processor = PoseFrameProcessor()
        processor.process(standing_pose(), t=0.0, side="left")
        hidden = point(0.52, 0.72, visibility=0.05)
        result = processor.process(standing_pose(**{"25": hidden}), t=0.033, side="left")
        self.assertIsNone(result.angles["knee_angle"])


class OneEuroFilterTests(unittest.TestCase):
    def test_reduces_jitter_of_a_still_joint(self):
        rng = random.Random(1)
        f = OneEuroFilter()
        raw, filtered = [], []
        for i in range(300):
            value = 0.5 + rng.gauss(0, 0.004)
            raw.append(value)
            filtered.append(f(value, i / 30))
        raw_std = _std(raw[30:])
        filtered_std = _std(filtered[30:])
        print(f"\n  temblor en reposo: crudo desv={raw_std:.5f}  filtrado desv={filtered_std:.5f} "
              f"(reducción {100 * (1 - filtered_std / raw_std):.0f}%)")
        self.assertLess(filtered_std, raw_std * 0.5)

    def test_follows_fast_movement_with_bounded_lag(self):
        f = OneEuroFilter()
        # Movimiento rápido: 0.4 de la imagen en 0.4 s (como una subida explosiva).
        lags = []
        for i in range(60):
            t = i / 30
            target = 0.3 + min(max(t - 0.5, 0), 0.4)
            out = f(target, t)
            if 0.6 <= t <= 0.9:
                lags.append(abs(target - out))
        worst = max(lags)
        print(f"\n  error máximo durante movimiento rápido: {worst:.4f} (unidades de imagen)")
        self.assertLess(worst, 0.035)

    def test_repeated_timestamp_does_not_break_the_filter(self):
        f = OneEuroFilter()
        f(0.5, 1.0)
        self.assertEqual(f(0.9, 1.0), 0.5)
        self.assertTrue(math.isfinite(f(0.6, 1.05)))

    def test_smoother_resets_after_a_gap(self):
        smoother = LandmarkSmoother()
        for i in range(10):
            smoother.smooth_point(("img", 25), (0.2, 0.2, 0.0), i / 30)
        # Reaparece lejos después de 1 s ausente: no debe arrastrar la posición vieja.
        x, y, _ = smoother.smooth_point(("img", 25), (0.8, 0.8, 0.0), 1.5)
        self.assertAlmostEqual(x, 0.8)
        self.assertAlmostEqual(y, 0.8)

    def test_processor_reduces_angle_variation_between_frames(self):
        rng = random.Random(2)
        raw_angles, filtered_angles = [], []
        processor = PoseFrameProcessor()
        unfiltered = PoseFrameProcessor(smoother=LandmarkSmoother(enabled=False))
        for i in range(150):
            pose = standing_pose(jitter=0.003, rng=rng, knee_bend=0.06)
            filtered_angles.append(processor.process(pose, t=i / 30, side="left").angles["knee_angle"])
            raw_angles.append(unfiltered.process(pose, t=i / 30, side="left").angles["knee_angle"])
        raw_var = _mean_abs_diff(raw_angles[20:])
        filtered_var = _mean_abs_diff(filtered_angles[20:])
        print(f"\n  variación del ángulo de rodilla entre frames: crudo {raw_var:.2f}°  filtrado {filtered_var:.2f}°")
        self.assertLess(filtered_var, raw_var * 0.5)


class AngleTests(unittest.TestCase):
    def test_3d_matches_2d_for_points_in_the_image_plane(self):
        a, b, c = (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)
        self.assertAlmostEqual(angle_2d(a, b, c), 90.0)
        self.assertAlmostEqual(angle_3d((*a, 0), (*b, 0), (*c, 0)), 90.0)
        self.assertAlmostEqual(angle_3d((0, 0, 0), (1, 0, 0), (2, 0, 0)), 180.0)

    def test_3d_uses_depth(self):
        # Mismo punto en la imagen, pero el tobillo está detrás: en 2D parece recto.
        self.assertAlmostEqual(angle_2d((0, 0), (0, 1), (0, 2)), 180.0)
        self.assertAlmostEqual(angle_3d((0, 0, 0), (0, 1, 0), (0, 2, 1)), 135.0, places=4)

    def test_numeric_guards(self):
        self.assertIsNone(angle_3d((1, 1, 1), (1, 1, 1), (2, 2, 2)))       # vector de largo 0
        self.assertIsNone(angle_3d((0, 0, float("nan")), (1, 0, 0), (2, 0, 0)))
        self.assertIsNone(angle_3d(None, (1, 0, 0), (2, 0, 0)))
        # Casi colineales: el coseno podría pasar de 1 por redondeo; no debe dar NaN.
        value = angle_3d((0, 0, 0), (1e-3, 0, 0), (1, 1e-12, 0))
        self.assertTrue(math.isfinite(value))

    def test_shoulder_angle_convention(self):
        pose = standing_pose()
        angles = compute_joint_angles(pose, side="left")
        # Brazo colgando junto al torso: hombro cerca de 0°.
        self.assertLess(angles["shoulder_angle"], 10)
        pose[13] = point(0.62, 0.30)            # codo a la altura del hombro, hacia adelante
        self.assertAlmostEqual(compute_joint_angles(pose, side="left")["shoulder_angle"], 90.0, delta=1)

    def test_world_landmarks_produce_3d_angles(self):
        pose = standing_pose()
        world = [SimpleNamespace(x=p.x, y=p.y, z=0.0) for p in pose]
        angles = compute_joint_angles(pose, world, side="left")
        self.assertAlmostEqual(angles["knee_angle"], angles["knee_angle_3d"], delta=0.01)

    def test_auto_side_uses_the_visible_side(self):
        pose = standing_pose()
        for index in (11, 23, 25, 27):
            pose[index] = point(pose[index].x, pose[index].y, visibility=0.1)
        self.assertEqual(compute_joint_angles(pose, side="auto")["side"], "right")


class StableExtremumTests(unittest.TestCase):
    def test_single_outlier_does_not_set_the_minimum(self):
        e = StableExtremum("min")
        for value in (150, 140, 40, 138, 135, 132):
            e.add(value)
        self.assertGreater(e.value, 100)

    def test_missing_values_break_the_streak_and_are_not_filled(self):
        e = StableExtremum("min")
        for value in (90, None, 90, None, 90):
            e.add(value)
        self.assertIsNone(e.value)
        self.assertFalse(e.sufficient)
        self.assertEqual(e.missing, 2)
        self.assertEqual(e.samples, 3)

    def test_max_mode(self):
        e = StableExtremum("max")
        for value in (150, 160, 170, 171, 169, 120):
            e.add(value)
        self.assertEqual(e.value, 170)


class ProcessingPerformanceTests(unittest.TestCase):
    def test_per_frame_overhead_is_small(self):
        """Costo de validar + filtrar + calcular ángulos (sin contar MediaPipe)."""
        processor = PoseFrameProcessor()
        rng = random.Random(3)
        poses = [standing_pose(jitter=0.002, rng=rng) for _ in range(300)]
        world = [[SimpleNamespace(x=p.x, y=p.y, z=0.0) for p in pose] for pose in poses]
        start = time.perf_counter()
        for i, (pose, w) in enumerate(zip(poses, world)):
            processor.process(pose, w, t=i / 30, side="auto")
        per_frame_ms = (time.perf_counter() - start) * 1000 / len(poses)
        print(f"\n  costo de pose_quality por frame: {per_frame_ms:.3f} ms")
        self.assertLess(per_frame_ms, 5.0)


def _std(values):
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _mean_abs_diff(values):
    values = [v for v in values if v is not None]
    return sum(abs(b - a) for a, b in zip(values, values[1:])) / (len(values) - 1)


if __name__ == "__main__":
    unittest.main()
