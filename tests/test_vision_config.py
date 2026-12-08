"""Configuración de cámara, reloj de los streams y selección del modelo (vision_config)."""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/unifinalproject-test-matplotlib")

import numpy as np

import vision_config
from vision_config import CameraConfig, StreamTimer


def config(**overrides):
    values = dict(source=None, backend="auto", width=1920, height=1080, fps=30, buffer_size=1,
                  use_mjpg=True, process_max_width=1280)
    values.update(overrides)
    return CameraConfig(**values)


class FakeCapture:
    def __init__(self, source, backend, frame_shape=(720, 1280, 3), opens=True):
        self.source, self.backend = source, backend
        self.props = {}
        self.opens = opens
        self.frame_shape = frame_shape
        self.released = False

    def isOpened(self):
        return self.opens

    def set(self, prop, value):
        self.props[prop] = value
        return True

    def get(self, prop):
        return 30.0 if prop == vision_config.cv2.CAP_PROP_FPS else 0

    def read(self):
        return True, np.zeros(self.frame_shape, dtype=np.uint8)

    def release(self):
        self.released = True


class CameraTests(unittest.TestCase):
    def test_windows_uses_directshow_then_media_foundation(self):
        with patch.object(sys, "platform", "win32"):
            candidates = vision_config.camera_candidates(config(source="1"))
        self.assertEqual(candidates[:2], [(1, "dshow"), (1, "msmf")])
        self.assertIn((0, "dshow"), candidates)

    def test_linux_keeps_v4l2_device_priority(self):
        with patch.object(sys, "platform", "linux"), \
             patch.object(vision_config.os.path, "exists", return_value=True):
            candidates = vision_config.camera_candidates(config())
        self.assertEqual([c[0] for c in candidates], vision_config.LINUX_DEVICE_PRIORITY)
        self.assertTrue(all(backend == "v4l2" for _, backend in candidates))

    def test_video_file_is_opened_directly(self):
        candidates = vision_config.camera_candidates(config(source="C:/videos/squat.mp4"))
        self.assertEqual(candidates, [("C:/videos/squat.mp4", "ffmpeg")])

    def test_requests_resolution_and_reports_what_the_camera_gives(self):
        created = []

        def factory(source, backend):
            created.append(FakeCapture(source, backend))
            return created[-1]

        with patch.object(sys, "platform", "win32"):
            cap, info = vision_config.open_camera(config=config(), capture_factory=factory)
        cv2 = vision_config.cv2
        self.assertEqual(cap.props[cv2.CAP_PROP_FRAME_WIDTH], 1920)
        self.assertEqual(cap.props[cv2.CAP_PROP_FRAME_HEIGHT], 1080)
        self.assertEqual(cap.props[cv2.CAP_PROP_FPS], 30)
        # La cámara solo dio 1280x720: se usa eso, sin forzar.
        self.assertEqual((info["width"], info["height"]), (1280, 720))

    def test_skips_cameras_that_do_not_open(self):
        def factory(source, backend):
            return FakeCapture(source, backend, opens=source == 2)

        with patch.object(sys, "platform", "win32"):
            cap, info = vision_config.open_camera(config=config(), capture_factory=factory)
        self.assertEqual(info["source"], "2")

    def test_resize_keeps_aspect_ratio(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertEqual(vision_config.resize_for_processing(frame, 1280).shape[:2], (720, 1280))
        self.assertIs(vision_config.resize_for_processing(frame, 0), frame)


class StreamTimerTests(unittest.TestCase):
    def test_real_timestamps_are_strictly_increasing(self):
        times = iter([10.0, 10.0, 10.0004, 10.05, 10.5])
        timer = StreamTimer(clock=lambda: next(times))
        stamps = [timer.capture()[1] for _ in range(5)]
        self.assertEqual(stamps, sorted(set(stamps)))
        # Respeta las pausas reales en lugar de suponer 33 ms por frame.
        self.assertEqual(stamps[-1] - stamps[-2], 450)
        self.assertAlmostEqual(timer.max_gap_ms, 450, delta=1)

    def test_measures_fps_and_latency(self):
        clock = [0.0]
        timer = StreamTimer(clock=lambda: clock[0], smoothing=1.0)
        for _ in range(5):
            t, _ = timer.capture()
            clock[0] += 0.010
            timer.processed(t)
            clock[0] += 0.040
        summary = timer.summary()
        self.assertAlmostEqual(summary["fps"], 20.0, delta=0.5)
        self.assertAlmostEqual(summary["latency_ms"], 10.0, delta=0.5)


class ModelSelectionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        patcher = patch.object(vision_config, "MODEL_DIR", self.temp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def touch(self, variant):
        open(vision_config.model_path_for(variant), "wb").close()

    def resolve(self, **env):
        clean = {k: v for k, v in os.environ.items() if k not in {"POSE_MODEL", "POSE_LANDMARKER_MODEL_PATH"}}
        clean.update(env)
        with patch.dict(os.environ, clean, clear=True):
            return vision_config.resolve_model_path()

    def test_full_is_the_default(self):
        self.touch("full"); self.touch("heavy")
        self.assertEqual(self.resolve()[1], "full")

    def test_heavy_can_be_selected(self):
        self.touch("full"); self.touch("heavy")
        self.assertEqual(self.resolve(POSE_MODEL="heavy")[1], "heavy")

    def test_falls_back_when_requested_model_is_missing(self):
        self.touch("full")
        with self.assertLogs("evolution.vision", "WARNING"):
            self.assertEqual(self.resolve(POSE_MODEL="heavy")[1], "full")

    def test_explicit_path_wins(self):
        self.assertEqual(self.resolve(POSE_LANDMARKER_MODEL_PATH="x.task"), ("x.task", "custom"))


if __name__ == "__main__":
    unittest.main()
