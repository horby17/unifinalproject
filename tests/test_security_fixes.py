import os
import sqlite3
import threading
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("MPLCONFIGDIR", "/tmp/unifinalproject-test-matplotlib")

import numpy as np
from werkzeug.security import check_password_hash

import main
from deadlift_rules import DeadliftState, evaluate_deadlift
import unittest

import test_recording_routes as fixtures


class Fixture(unittest.TestCase):
    """Reutiliza la base temporal y el cliente autenticado sin heredar sus tests."""

    def setUp(self):
        fixtures.RecordingRouteTests.setUp(self)


class SecurityFixesTests(Fixture):
    def test_post_without_csrf_token_is_rejected(self):
        client = main.app.test_client()
        with client.session_transaction() as session:
            session["user"] = "admin"
            session["csrf_token"] = "good"
        response = client.post("/api/recordings", json={"athlete_id": 1, "lift_type": "Squat", "mode": "normal"})
        self.assertEqual(response.status_code, 400)
        response = client.post("/athletes/new", data={"first_name": "X", "csrf_token": "bad"})
        self.assertEqual(response.status_code, 400)
        response = client.post("/athletes/new", data={"first_name": "X", "csrf_token": "good"})
        self.assertEqual(response.status_code, 200)  # llega a la validación del formulario

    def test_logout_requires_post_with_token(self):
        self.assertEqual(self.client.get("/logout").status_code, 405)
        self.assertEqual(self.client.post("/logout").status_code, 302)
        with self.client.session_transaction() as session:
            self.assertNotIn("user", session)

    def test_seeded_admin_has_no_known_password(self):
        path = os.path.join(self.temp.name, "fresh.db")
        with patch.object(main, "DB_PATH", path), patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ADMIN_PASSWORD", None)
            main.init_db()
            user = main.get_user("admin")
        self.assertFalse(check_password_hash(user["password_hash"], "admin123"))
        with patch.object(main, "DB_PATH", os.path.join(self.temp.name, "env.db")), \
                patch.dict(os.environ, {"ADMIN_PASSWORD": "from-env-123"}):
            main.init_db()
            self.assertTrue(check_password_hash(main.get_user("admin")["password_hash"], "from-env-123"))

    def test_database_is_initialized_on_first_request(self):
        path = os.path.join(self.temp.name, "lazy.db")
        with patch.object(main, "DB_PATH", path):
            main.app.test_client().get("/login")
            with closing(sqlite3.connect(path)) as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        self.assertTrue({"users", "lift_events"} <= tables)

    def test_pose_results_are_private_per_user(self):
        results = patch.object(main, "LATEST_POSE_RESULTS", {})
        results.start()
        self.addCleanup(results.stop)
        main.publish_pose_result("other", has_pose=True, athlete_id="1", lift_type="Squat")
        mine = self.client.get("/api/pose/latest").json
        self.assertFalse(mine["has_pose"])
        self.assertIsNone(mine["athlete_id"])
        main.publish_pose_result("admin", has_pose=True, athlete_id="1", lift_type="Bench")
        self.assertEqual(self.client.get("/api/pose/latest").json["lift_type"], "Bench")
        self.assertEqual(self.client.get("/api/pose/evaluate?lift_type=Squat").status_code, 404)


    def test_pose_target_endpoint(self):
        requests = patch.object(main, "POSE_TARGET_REQUESTS", {})
        requests.start()
        self.addCleanup(requests.stop)
        self.assertEqual(self.client.post("/api/pose/target", json={"x": 0.4, "y": 0.6}).status_code, 200)
        self.assertEqual(main.POSE_TARGET_REQUESTS["admin"], (0.4, 0.6))
        self.client.post("/api/pose/target", json={"mode": "auto"})
        self.assertIsNone(main.POSE_TARGET_REQUESTS["admin"])
        self.assertEqual(self.client.post("/api/pose/target", json={"x": 2, "y": 0}).status_code, 400)
        self.assertEqual(self.client.post("/api/pose/target", json={}).status_code, 400)
        self.assertEqual(main.app.test_client().post("/api/pose/target", json={"x": 0.1, "y": 0.1}).status_code, 401)


class PoseModelTests(Fixture):
    def test_timestamps_stay_increasing_across_concurrent_streams(self):
        seen = []

        class FakeLandmarker:
            def detect_for_video(self, image, ts):
                if seen and ts <= seen[-1]:
                    raise ValueError("timestamp must be monotonically increasing")
                seen.append(ts)
                return SimpleNamespace(pose_landmarks=[])

        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        with patch.object(main, "get_pose_landmarker", return_value=FakeLandmarker()):
            threads = [threading.Thread(target=lambda base=base: [main.detect_pose_from_frame(frame, base + i * 33) for i in range(20)])
                       for base in (10_000, 1_000)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        self.assertEqual(len(seen), 40)
        self.assertEqual(seen, sorted(set(seen)))

    def test_model_value_error_becomes_runtime_error(self):
        class Broken:
            def detect_for_video(self, image, ts):
                raise ValueError("bad timestamp")

        with patch.object(main, "get_pose_landmarker", return_value=Broken()):
            with self.assertRaises(RuntimeError):
                main.detect_pose_from_frame(np.zeros((4, 4, 3), dtype=np.uint8), 0)


class LiftRuleTests(Fixture):
    def test_deadlift_requires_hip_lockout(self):
        metrics = {"knee_min": None, "hip_min": None, "elbow_min": None, "hip_max": None}
        for hip in (60, 90, 120, 150):  # nunca extiende la cadera
            main.update_attempt_metrics(metrics, {"knee_angle": 150, "hip_angle": hip, "elbow_angle": 170})
        self.assertEqual(main.evaluate_lift_metrics("Deadlift", metrics), "Nulo")
        main.update_attempt_metrics(metrics, {"knee_angle": 175, "hip_angle": 172, "elbow_angle": 170})
        self.assertEqual(main.evaluate_lift_metrics("Deadlift", metrics), "Bueno")

    def test_deadlift_state_is_required(self):
        with self.assertRaises(TypeError):
            evaluate_deadlift(None, 0)
        self.assertEqual(evaluate_deadlift(None, 0, DeadliftState()).phase.value, "SETUP")

    def test_overlay_text_lines_do_not_overlap(self):
        calls = []
        landmarks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(33)]
        with patch.object(main.cv2, "putText", side_effect=lambda img, text, org, *a: calls.append((text, org[1]))):
            main.draw_pose_overlay(np.zeros((100, 100, 3), dtype=np.uint8), landmarks,
                                   {"back_angle": 10.0}, result_label="Bueno", overlay_info={"exercise": "Deadlift"})
        ys = [y for _, y in calls]
        self.assertEqual(len(ys), len(set(ys)), calls)
