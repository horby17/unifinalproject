"""Benchmark reproducible de la estimación de pose con videos de referencia.

Mide, para cada modelo disponible (lite, full, heavy) y para landmarks crudos vs filtrados:
  * FPS de procesamiento y latencia por frame (p50 / p95) de MediaPipe.
  * Frecuencia de articulaciones no disponibles (missing / poca confianza).
  * Estabilidad: variación media del ángulo de rodilla, cadera y codo entre frames.
  * Diferencia media entre ángulos 2D y 3D.
  * Memoria del proceso (si psutil está instalado; es opcional).
  * Resultado de la regla del levantamiento (si se indica --lift).

Uso:
    python tools/benchmark_pose.py videos/sentadilla1.mp4 [videos/otro.mp4 ...]
           [--models lite full heavy] [--lift Squat|Bench|Deadlift] [--max-width 1280]
           [--expected Bueno|Nulo] [--json resultados.json]

Los modelos se buscan en models/pose_landmarker_<variante>.task. El modelo heavy no viene en
el repositorio: descárgalo de la documentación oficial de MediaPipe Pose Landmarker y
guárdalo como models/pose_landmarker_heavy.task.

Sin videos de referencia anotados, las cifras miden estabilidad y rendimiento, NO exactitud
biomecánica: para eso hace falta comparar con mediciones manuales (goniómetro o árbitro).
"""

import argparse
import json
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cv2  # noqa: E402
import mediapipe as mp  # noqa: E402
from mediapipe.tasks import python as mp_python  # noqa: E402
from mediapipe.tasks.python import vision  # noqa: E402

import vision_config  # noqa: E402
from bench_rules import BenchStateMachine  # noqa: E402
from deadlift_rules import DeadliftState  # noqa: E402
from pose_quality import TRACKED_JOINTS, VALID, LandmarkSmoother, PoseFrameProcessor  # noqa: E402
from pose_tracking import SubjectTracker  # noqa: E402
from squat_rules import SquatStateMachine  # noqa: E402

ANGLES = ("knee_angle", "hip_angle", "elbow_angle")


def memory_mb():
    try:
        import psutil
    except ImportError:
        return None
    return psutil.Process().memory_info().rss / 1e6


def make_landmarker(path):
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=int(os.environ.get("POSE_MAX_PEOPLE", "5")),
        min_pose_detection_confidence=float(os.environ.get("POSE_DETECTION_CONFIDENCE", "0.3")),
        min_pose_presence_confidence=float(os.environ.get("POSE_DETECTION_CONFIDENCE", "0.3")),
        min_tracking_confidence=0.5,
    )
    return vision.PoseLandmarker.create_from_options(options)


def mean_abs_step(values):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return None
    return statistics.fmean(abs(b - a) for a, b in zip(values, values[1:]))


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def make_judge(lift):
    return {"Squat": SquatStateMachine, "Bench": BenchStateMachine, "Deadlift": DeadliftState}.get(lift, lambda: None)()


def run(video, model_variant, max_width, lift):
    path = vision_config.model_path_for(model_variant)
    mem_before = memory_mb()
    load_start = time.perf_counter()
    landmarker = make_landmarker(path)
    load_ms = (time.perf_counter() - load_start) * 1000
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir {video}")
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = SubjectTracker()
    filtered = PoseFrameProcessor()
    raw = PoseFrameProcessor(smoother=LandmarkSmoother(enabled=False))
    judge = make_judge(lift)
    series = {"raw": {a: [] for a in ANGLES}, "filtered": {a: [] for a in ANGLES}}
    diffs = []
    latencies = []
    frames = pose_frames = 0
    judge_result = None
    wall_start = time.perf_counter()
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = (cap.get(cv2.CAP_PROP_POS_MSEC) or index * 1000 / fps_video) / 1000
        index += 1
        frame = vision_config.resize_for_processing(frame, max_width)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        start = time.perf_counter()
        result = landmarker.detect_for_video(image, int(t * 1000))
        latencies.append((time.perf_counter() - start) * 1000)
        frames += 1
        landmarks = tracker.select(result.pose_landmarks) if result.pose_landmarks else tracker.select([])
        world = None
        for i, candidate in enumerate(result.pose_landmarks or []):
            if candidate is landmarks and i < len(result.pose_world_landmarks or []):
                world = result.pose_world_landmarks[i]
        processed = filtered.process(landmarks, world, t=t, side="auto")
        processed_raw = raw.process(landmarks, world, t=t, side="auto")
        if processed is None:
            for kind in series:
                for a in ANGLES:
                    series[kind][a].append(None)
            continue
        pose_frames += 1
        for a in ANGLES:
            series["filtered"][a].append(processed.angles.get(a))
            series["raw"][a].append(processed_raw.angles.get(a))
        diffs.extend(processed.angle_diffs.values())
        if judge is not None:
            if lift in {"Squat", "Deadlift"}:
                judge_result = judge.update(processed.angles, int(t * 1000))
            else:
                judge_result = judge.update(processed.landmarks, int(t * 1000))
    wall_s = time.perf_counter() - wall_start
    cap.release()
    landmarker.close()
    stats = filtered.stats
    unavailable = stats.unavailable_rate()
    return {
        "video": os.path.basename(video),
        "model": model_variant,
        "frames": frames,
        "frames_with_pose": pose_frames,
        "detection_rate": pose_frames / frames if frames else None,
        "model_load_ms": round(load_ms, 1),
        "processing_fps": round(frames / wall_s, 2) if wall_s else None,
        "latency_p50_ms": round(percentile(latencies, 0.5) or 0, 2),
        "latency_p95_ms": round(percentile(latencies, 0.95) or 0, 2),
        "joint_unavailable_rate": round(unavailable, 4) if unavailable is not None else None,
        "joint_unavailable_by_joint": {
            str(j): stats.joint_missing.get(j, 0) + stats.joint_low_confidence.get(j, 0) for j in TRACKED_JOINTS
        },
        "angle_step_raw_deg": {a: _round(mean_abs_step(series["raw"][a])) for a in ANGLES},
        "angle_step_filtered_deg": {a: _round(mean_abs_step(series["filtered"][a])) for a in ANGLES},
        "angle_diff_2d_3d_mean_deg": _round(statistics.fmean(diffs)) if diffs else None,
        "memory_mb_delta": _round(memory_mb() - mem_before) if mem_before is not None else None,
        "rule_status": judge_result.status if judge_result is not None else None,
        "rule_reason": judge_result.reason if judge_result is not None else None,
    }


def _round(value, digits=3):
    return round(value, digits) if value is not None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--models", nargs="+", default=list(vision_config.MODEL_VARIANTS))
    parser.add_argument("--lift", choices=["Squat", "Bench", "Deadlift"])
    parser.add_argument("--expected", choices=["Bueno", "Nulo"], help="resultado del árbitro, para comparar")
    parser.add_argument("--max-width", type=int, default=vision_config.CameraConfig.from_env().process_max_width)
    parser.add_argument("--json", help="guardar los resultados en este archivo")
    args = parser.parse_args()

    results = []
    for video in args.videos:
        for variant in args.models:
            if not os.path.exists(vision_config.model_path_for(variant)):
                print(f"[omitido] no existe {vision_config.model_path_for(variant)}")
                continue
            print(f"Procesando {video} con {variant}...", flush=True)
            result = run(video, variant, args.max_width, args.lift)
            if args.expected and result["rule_status"]:
                result["matches_referee"] = (
                    (result["rule_status"] == "VALIDO") == (args.expected == "Bueno"))
            results.append(result)
            print(json.dumps(result, ensure_ascii=False, indent=2))

    if results:
        print("\nResumen:")
        print(f"{'video':<24}{'modelo':<8}{'FPS':>7}{'p95 ms':>9}{'sin dato':>10}{'Δrodilla crudo':>16}{'filtrado':>10}")
        for r in results:
            print(f"{r['video'][:23]:<24}{r['model']:<8}{r['processing_fps'] or 0:>7}{r['latency_p95_ms']:>9}"
                  f"{(r['joint_unavailable_rate'] or 0) * 100:>9.1f}%"
                  f"{r['angle_step_raw_deg']['knee_angle'] or 0:>16}{r['angle_step_filtered_deg']['knee_angle'] or 0:>10}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
