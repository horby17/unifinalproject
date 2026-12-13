import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/unifinalproject-test-matplotlib")

import cv2
import numpy as np

import main
import test_recording_routes as fixtures


def jpeg(width=64, height=48):
    ok, data = cv2.imencode(".jpg", np.zeros((height, width, 3), dtype=np.uint8))
    assert ok
    return io.BytesIO(data.tobytes())


class DeviceCameraTests(unittest.TestCase):
    def setUp(self):
        fixtures.RecordingRouteTests.setUp(self)
        for name, value in [("DEVICE_SESSIONS", {}), ("LATEST_POSE_RESULTS", {})]:
            context = patch.object(main, name, value)
            context.start()
            self.addCleanup(context.stop)
        empty = SimpleNamespace(pose_landmarks=[], pose_world_landmarks=[])
        detect = patch.object(main, "detect_pose_from_frame", return_value=empty)
        detect.start()
        self.addCleanup(detect.stop)

    def send(self, **form):
        data = {"frame": (jpeg(), "frame.jpg"), "lift_type": "Squat", "athlete_id": "1", **form}
        return self.client.post("/api/pose/frame", data=data, content_type="multipart/form-data")

    def test_frame_is_analyzed_and_published_for_the_user(self):
        response = self.send()
        self.assertEqual(response.status_code, 200, response.json)
        self.assertIn("overlay", response.json)
        self.assertFalse(response.json["has_pose"])
        latest = self.client.get("/api/pose/latest").json
        self.assertEqual(latest["lift_type"], "Squat")
        self.assertEqual(latest["performance"]["camera"], {"source": "device"})

    def test_rejects_bad_requests(self):
        self.assertEqual(main.app.test_client().post("/api/pose/frame").status_code, 401)
        self.assertEqual(self.client.post("/api/pose/frame", data={}).status_code, 400)
        bad = {"frame": (io.BytesIO(b"no es imagen"), "x.jpg")}
        self.assertEqual(self.client.post("/api/pose/frame", data=bad, content_type="multipart/form-data").status_code, 400)
        self.assertEqual(self.send(recording_id="no-existe").status_code, 404)

    def test_phone_records_an_attempt_until_camera_stops(self):
        recording_id = self.client.post("/api/recordings", json={"athlete_id": 1, "lift_type": "Squat", "mode": "normal"}).json["id"]
        for _ in range(3):
            self.assertEqual(self.send(recording_id=recording_id).status_code, 200)
        self.assertEqual(self.client.get(f"/api/recordings/{recording_id}").json["state"], "recording")
        self.client.post("/api/pose/frame/stop")
        main.RECORDINGS[recording_id].wait_saved(5)
        status = self.client.get(f"/api/recordings/{recording_id}").json
        self.assertEqual(status["state"], "done")
        with self.db_factory() as db:
            self.assertEqual(db.query(main.Attempt).count(), 1)

    def test_disconnected_phone_finishes_its_recording(self):
        recording_id = self.client.post("/api/recordings", json={"athlete_id": 1, "lift_type": "Squat", "mode": "normal"}).json["id"]
        self.send(recording_id=recording_id)
        main.DEVICE_SESSIONS["admin"].last_seen -= main.DEVICE_IDLE_SECONDS + 1
        self.assertEqual(self.client.get(f"/api/recordings/{recording_id}").json["state"], "saving")
        main.RECORDINGS[recording_id].wait_saved(5)
        status = self.client.get(f"/api/recordings/{recording_id}").json
        self.assertEqual(status["state"], "done")
        self.assertEqual(main.DEVICE_SESSIONS, {})

    def test_changing_settings_starts_a_new_session(self):
        self.send()
        first = main.DEVICE_SESSIONS["admin"]
        self.send()
        self.assertIs(main.DEVICE_SESSIONS["admin"], first)
        self.send(lift_type="Bench")
        self.assertIsNot(main.DEVICE_SESSIONS["admin"], first)
        self.assertTrue(first.closed)

    def test_rotated_frames_keep_the_first_size(self):
        self.send()
        data = {"frame": (jpeg(48, 64), "frame.jpg"), "lift_type": "Squat", "athlete_id": "1"}
        self.assertEqual(self.client.post("/api/pose/frame", data=data, content_type="multipart/form-data").status_code, 200)
        self.assertEqual(main.DEVICE_SESSIONS["admin"].frame_size, (64, 48))


if __name__ == "__main__":
    unittest.main()


class DeviceFrameOrderTests(unittest.TestCase):
    """El celular manda varios frames a la vez; los que llegan tarde no se analizan."""

    def setUp(self):
        DeviceCameraTests.setUp(self)

    send = DeviceCameraTests.send

    def test_late_frames_are_discarded(self):
        self.assertEqual(self.send(seq="10").status_code, 200)
        self.assertEqual(self.send(seq="12").status_code, 200)
        late = self.send(seq="11")
        self.assertEqual(late.status_code, 409)
        self.assertTrue(late.json["stale"])
        self.assertEqual(main.DEVICE_SESSIONS["admin"].processed_seq, 12)

    def test_late_frame_from_old_settings_does_not_replace_the_session(self):
        self.send(seq="10", stream_id="1")
        self.send(seq="11", stream_id="2")
        session = main.DEVICE_SESSIONS["admin"]
        self.assertEqual(self.send(seq="9", stream_id="1").status_code, 409)
        self.assertIs(main.DEVICE_SESSIONS["admin"], session)

    def test_frames_without_number_still_work(self):
        self.assertEqual(self.send().status_code, 200)
        self.assertEqual(self.send().status_code, 200)


class LegsInFrameTests(unittest.TestCase):
    """Pegado al celular, MediaPipe inventa piernas fuera de la imagen: no deben contar."""

    def body(self, ankle_y=0.9, visibility=0.9):
        points = [SimpleNamespace(x=0.5, y=0.3, visibility=visibility) for _ in range(33)]
        for hip, knee, ankle in main.LEG_SIDES:
            points[hip].y, points[knee].y, points[ankle].y = 0.5, 0.7, ankle_y
        return points

    def test_full_legs_count(self):
        self.assertTrue(main.legs_in_frame(self.body()))

    def test_ankles_below_the_image_do_not_count(self):
        self.assertFalse(main.legs_in_frame(self.body(ankle_y=1.15)))

    def test_hidden_legs_do_not_count(self):
        self.assertFalse(main.legs_in_frame(self.body(visibility=0.2)))

    def test_phone_recording_uses_lower_video_fps(self):
        DeviceCameraTests.setUp(self)
        recording_id = self.client.post("/api/recordings", json={"athlete_id": 1, "lift_type": "Squat", "mode": "normal"}).json["id"]
        DeviceCameraTests.send(self, recording_id=recording_id)
        self.assertEqual(main.RECORDINGS[recording_id].video_fps, main.DEVICE_VIDEO_FPS)
        self.client.post("/api/pose/frame/stop")
        main.RECORDINGS[recording_id].wait_saved(5)
