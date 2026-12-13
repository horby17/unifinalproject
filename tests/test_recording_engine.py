import tempfile
import unittest

import cv2
import numpy as np

from recording_engine import LiftRecording


class FakeWriter:
    def __init__(self, *args):
        self.frames = []
        self.released = False

    def isOpened(self):
        return True

    def write(self, frame):
        self.frames.append(frame.copy())

    def release(self):
        self.released = True


class RecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.now = 1.0
        self.saved = []
        self.frame = np.zeros((48, 64, 3), dtype=np.uint8)

    def make(self, lift="Squat", mode="automatic", writer=FakeWriter, min_duration=0, post_roll=0):
        def persist(recording, frame, result, reason, metrics):
            self.saved.append((result, reason, metrics, frame.copy()))
            return {"ai_result": result, "fail_reason": reason}
        return LiftRecording("admin", 1, lift, mode, self.temp.name, persist,
                             clock=lambda: self.now, writer_factory=writer, min_duration=min_duration, post_roll=post_roll,
                             arm_delay=0)

    def feed(self, recording, knee=175, hip=175, has_pose=True, phase=None, status=None, reason=None, count=1):
        for _ in range(count):
            self.now += .1
            recording.process(self.frame, has_pose, {"knee_angle": knee, "hip_angle": hip}, phase, status, reason)

    def start_squat(self, recording):
        self.feed(recording, count=3)
        self.feed(recording, knee=140, hip=140, count=3)
        self.assertEqual(recording.state, "recording")

    def test_one_frame_without_pose_keeps_the_athlete_ready(self):
        r = self.make()
        self.feed(r, phase="STANDING", count=3)
        self.assertTrue(r.ready)
        self.feed(r, knee=None, hip=None, has_pose=False)
        self.assertTrue(r.ready)
        self.feed(r, phase="DESCENDING")
        self.assertEqual(r.state, "recording")

    def test_losing_the_athlete_for_a_while_clears_ready(self):
        r = self.make()
        self.feed(r, phase="STANDING", count=3)
        self.feed(r, knee=None, hip=None, has_pose=False, count=12)
        self.assertFalse(r.ready)
        self.assertEqual(r.message, "Esperando una postura visible")

    def test_waits_for_initial_posture_and_confirmed_movement(self):
        r = self.make()
        self.feed(r, knee=None, hip=None, has_pose=False, count=10)
        self.feed(r, knee=90, hip=90, count=5)
        self.assertEqual(r.state, "waiting")
        self.feed(r, count=3)
        self.feed(r, knee=140, hip=140, count=2)
        self.assertEqual(r.state, "waiting")
        self.feed(r, knee=140, hip=140)
        self.assertEqual(r.state, "recording")

    def test_valid_squat_saves_once_with_depth_evidence(self):
        r = self.make()
        self.start_squat(r)
        self.frame[:] = 75
        self.feed(r, knee=85, hip=90)
        self.frame[:] = 0
        self.feed(r, count=3)
        self.assertEqual(r.state, "done")
        self.assertEqual(self.saved[0][0], "Bueno")
        self.assertEqual(self.saved[0][2]["knee_min"], 85)
        self.assertTrue(np.all(self.saved[0][3] == 75))
        self.feed(r, count=20)
        r.finish()
        self.assertEqual(len(self.saved), 1)

    def test_shallow_squat_is_saved_as_nulo(self):
        r = self.make()
        self.start_squat(r)
        self.feed(r, knee=120, hip=130)
        self.feed(r, count=3)
        self.assertEqual(self.saved[0][0], "Nulo")
        self.assertTrue(self.saved[0][1].startswith("Profundidad insuficiente: la rodilla bajó hasta"), self.saved[0][1])

    def test_pose_loss_saves_failed_attempt(self):
        r = self.make()
        self.start_squat(r)
        self.now += 2.1
        self.feed(r, knee=None, hip=None, has_pose=False)
        self.assertEqual(self.saved[0][0], "Nulo")
        self.assertIn("perdió", self.saved[0][1])

    def test_timeout_saves_failed_attempt(self):
        r = self.make()
        self.start_squat(r)
        self.now += 31
        self.feed(r, knee=130, hip=140)
        self.assertEqual(self.saved[0][0], "Nulo")
        self.assertIn("30 segundos", self.saved[0][1])

    def test_deadlift_saves_terminal_result(self):
        r = self.make("Deadlift")
        self.feed(r, phase="SETUP", count=3)
        self.feed(r, phase="PULL")
        self.feed(r, phase="LOCKOUT", status="VALIDO")
        self.assertEqual(self.saved[0][0], "Bueno")

    def test_bench_waits_for_rack_instead_of_pending_lockout(self):
        r = self.make("Bench")
        self.feed(r, phase="IDLE", count=3)
        self.feed(r, phase="UNRACK")
        self.feed(r, phase="LOCKOUT", status="PENDIENTE")
        self.assertEqual(r.state, "recording")
        self.feed(r, phase="RACK", status="VALIDO")
        self.assertEqual(self.saved[0][0], "Bueno")

    def test_bench_failure_saved(self):
        r = self.make("Bench")
        self.feed(r, phase="IDLE", count=3)
        self.feed(r, phase="UNRACK")
        self.feed(r, phase="END", status="NO_VALIDO", reason="re-bajada en ascenso")
        self.assertEqual(self.saved[0][:2], ("Nulo", "re-bajada en ascenso"))

    def test_normal_records_without_pose_until_user_stops(self):
        r = self.make(mode="normal")
        self.feed(r, knee=None, hip=None, has_pose=False, count=30)
        self.assertEqual(r.state, "recording")
        self.assertEqual(self.saved, [])
        writer = r.writer
        r.finish()
        self.assertTrue(writer.released)
        self.assertEqual(self.saved[0][0], "Sin evaluar")

    def test_cancelling_while_waiting_does_not_create_attempt(self):
        r = self.make()
        r.finish()
        self.assertEqual(r.state, "cancelled")
        self.assertEqual(self.saved, [])

    def test_interrupted_automatic_attempt_is_nulo(self):
        r = self.make()
        self.start_squat(r)
        r.finish(reason="Cámara detenida")
        self.assertEqual(self.saved[0][:2], ("Nulo", "Cámara detenida"))

    def test_generated_video_can_be_read(self):
        r = self.make(mode="normal", writer=cv2.VideoWriter)
        self.feed(r, count=10)
        r.finish()
        cap = cv2.VideoCapture(str(r.output_dir / r.video_filename))
        try:
            self.assertTrue(cap.isOpened())
            ok, frame = cap.read()
            self.assertTrue(ok)
            self.assertEqual(frame.shape, self.frame.shape)
        finally:
            cap.release()

    def test_clean_copy_is_recorded_without_the_drawings(self):
        writers = []

        def writer(path, *args):
            writers.append((path, FakeWriter()))
            return writers[-1][1]

        r = self.make(mode="normal", writer=writer)
        drawn = np.full_like(self.frame, 200)
        for _ in range(5):
            self.now += .1
            r.process(drawn, True, {"knee_angle": 175, "hip_angle": 175}, clean_frame=self.frame)
        r.finish()
        paths = [path for path, _ in writers]
        self.assertTrue(paths[0].endswith(r.video_filename))
        self.assertTrue(paths[1].endswith(r.clean_filename))
        overlay, clean = writers[0][1], writers[1][1]
        self.assertEqual(len(overlay.frames), len(clean.frames))
        self.assertTrue(all(f.max() == 200 for f in overlay.frames))
        self.assertTrue(all(f.max() == 0 for f in clean.frames))
        self.assertTrue(overlay.released and clean.released)

    def test_without_clean_frames_only_one_video_is_written(self):
        writers = []

        def writer(path, *args):
            writers.append(FakeWriter())
            return writers[-1]

        r = self.make(mode="normal", writer=writer)
        self.feed(r, count=3)
        r.finish()
        self.assertEqual(len(writers), 1)

    def test_real_clean_copy_is_saved_and_removed_on_cancel(self):
        r = self.make(mode="normal", writer=cv2.VideoWriter)
        for _ in range(10):
            self.now += .1
            r.process(self.frame, True, {"knee_angle": 175, "hip_angle": 175}, clean_frame=self.frame)
        r.finish()
        self.assertTrue(r.has_clean_video)
        cap = cv2.VideoCapture(str(r.output_dir / r.clean_filename))
        try:
            self.assertTrue(cap.read()[0])
        finally:
            cap.release()
        cancelled = self.make(mode="automatic", writer=cv2.VideoWriter)
        self.now += .1
        cancelled.process(self.frame, False, {}, clean_frame=self.frame)
        cancelled.finish()
        self.assertEqual(cancelled.state, "cancelled")
        self.assertFalse(cancelled.has_clean_video)

    def test_result_waits_until_video_lasts_five_seconds(self):
        writers = []

        def writer(*args):
            writers.append(FakeWriter())
            return writers[-1]

        r = self.make(writer=writer, min_duration=5, post_roll=1.5)
        self.start_squat(r)
        self.feed(r, knee=85, hip=90)
        self.feed(r, count=3)
        self.assertEqual(r.state, "recording")  # resultado decidido, el video sigue
        self.assertIn("Bueno", r.message)
        self.feed(r, knee=60, hip=60, count=10)  # lo que pase después no cambia el resultado
        self.feed(r, has_pose=False, knee=None, hip=None, count=40)
        self.assertEqual(r.state, "done")
        self.assertEqual(self.saved[0][0], "Bueno")
        self.assertEqual(self.saved[0][2]["knee_min"], 85)
        # A 10 frames por segundo de cámara, el video igual dura lo real (≥ 5 s a 20 fps).
        self.assertGreaterEqual(len(writers[0].frames) / 20, 5)

    def test_user_stop_keeps_decided_result(self):
        r = self.make(min_duration=5)
        self.start_squat(r)
        self.feed(r, knee=120, hip=120)
        self.feed(r, count=3)
        r.finish(reason="Grabación detenida por el usuario")
        self.assertEqual(self.saved[0][0], "Nulo")
        self.assertIn("Profundidad insuficiente", self.saved[0][1])

    def test_nulo_always_has_a_reason(self):
        r = self.make(lift="Deadlift")
        self.feed(r, phase="SETUP", count=3)
        self.feed(r, phase="PULL")
        self.feed(r, phase="DOWN", status="NO_VALIDO", reason=None)
        self.assertEqual(self.saved[0][0], "Nulo")
        self.assertTrue(self.saved[0][1])

    def test_video_covers_everything_from_start_to_result(self):
        writers = []

        def writer(*args):
            writers.append(FakeWriter())
            return writers[-1]

        r = self.make(writer=writer, min_duration=5, post_roll=1.5)
        # El atleta tarda 6 s en prepararse antes de bajar: eso también debe quedar grabado.
        self.feed(r, knee=None, hip=None, has_pose=False, count=60)
        self.start_squat(r)
        self.feed(r, knee=85, hip=90)
        self.feed(r, count=3)          # resultado decidido
        self.feed(r, count=20)         # 2 s más: supera el post-roll de 1.5 s
        self.assertEqual(r.state, "done")
        seconds = len(writers[0].frames) / 20
        self.assertGreaterEqual(seconds, 6 + 0.6 + 0.4 + 1.5)
        self.assertLess(seconds, 10)   # no sigue grabando indefinidamente

    def test_stopping_before_lift_starts_discards_video(self):
        r = self.make()
        self.feed(r, count=5)
        r.finish(reason="Grabación detenida por el usuario")
        self.assertEqual(r.state, "cancelled")
        self.assertEqual(self.saved, [])
        self.assertFalse((r.output_dir / r.video_filename).exists())


if __name__ == "__main__":
    unittest.main()


class BackgroundWriterTests(unittest.TestCase):
    def test_writes_every_copy_before_closing(self):
        from recording_engine import BackgroundVideoWriter
        inner = FakeWriter()
        writer = BackgroundVideoWriter(inner)
        frame = np.zeros((4, 4, 3), dtype=np.uint8)
        writer.write_many(frame, 5)
        frame[:] = 255          # el frame original puede cambiar: se guardó una copia
        writer.write(frame)
        writer.release()
        self.assertEqual(len(inner.frames), 6)
        self.assertEqual(int(inner.frames[0].max()), 0)
        self.assertTrue(inner.released)


class ArmDelayTests(unittest.TestCase):
    """Al activar el modo automático hay unos segundos para alejarse del celular."""

    def test_nothing_is_evaluated_during_the_countdown(self):
        self.now = 0.0
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        r = LiftRecording("admin", 1, "Squat", "automatic", temp.name, lambda *a: {},
                          clock=lambda: self.now, writer_factory=FakeWriter, min_duration=0, post_roll=0,
                          arm_delay=3.0)
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        for phase in ["STANDING"] * 5 + ["DESCENDING"] * 5:
            self.now += 0.2
            r.process(frame, True, {"knee_angle": 120, "hip_angle": 120}, phase)
        self.assertEqual(r.state, "waiting")
        self.assertTrue(r.arming)
        self.assertIn("empieza en", r.message)
        self.now = 3.5
        for phase in ["STANDING"] * 3 + ["DESCENDING"]:
            self.now += 0.1
            r.process(frame, True, {"knee_angle": 120, "hip_angle": 120}, phase)
        self.assertFalse(r.arming)
        self.assertEqual(r.state, "recording")
