# unifinalproject: Evolution Machine

Evaluación de levantamientos de powerlifting (sentadilla, press de banca y peso muerto) con
visión por computadora: Flask, OpenCV, NumPy y MediaPipe Pose Landmarker.

## Procesamiento de pose

```
cámara/video ─► vision_config (captura, resolución, reloj real)
             ─► MediaPipe PoseLandmarker (lite/full/heavy)
             ─► pose_tracking.SubjectTracker (elige y sigue al atleta)
             ─► pose_quality.PoseFrameProcessor
                   · valida visibility + presence por articulación
                   · One Euro Filter por articulación y eje (intervalo real entre frames)
                   · ángulos 2D (evaluación) y 3D (solo comparación)
             ─► reglas: squat_rules · bench_rules · deadlift_rules
             ─► recording_engine (grabación y resultado del intento)
```

- **Validación**: una articulación cuenta solo si `visibility` y `presence` superan sus umbrales.
  Las que no son confiables llegan a las reglas con visibilidad 0 y no generan ángulos. Nunca
  se reutiliza un valor anterior como medición actual.
- **Filtro One Euro**: suaviza el temblor cuando el punto está quieto y casi no retrasa los
  movimientos rápidos. Se reinicia al fijar un atleta nuevo y tras 0.5 s sin ver una articulación.
- **Ángulos**: la evaluación usa los ángulos 2D (convención histórica: 0–180°, vértice en la
  articulación). Cuando MediaPipe entrega `pose_world_landmarks` también se calculan en 3D y se
  publican como `angles_3d` y `angle_diff_2d_3d`. **Las coordenadas 3D son una estimación de una
  sola cámara, sin calibrar** (la profundidad es la componente menos fiable); no son mediciones
  biomecánicas y no reemplazan a los ángulos 2D.
- **Ángulo de hombro**: cadera–hombro–codo. 0° = brazo junto al torso, 90° = perpendicular.
  Solo es interpretable en vista frontal; no interviene en ninguna regla.
- **Sentadilla**: máquina de estados `STANDING → DESCENDING → BOTTOM_POSITION → ASCENDING → LOCKOUT`
  con los umbrales existentes (rodilla ≤ 100° de profundidad; de pie con rodilla ≥ 165° y cadera
  ≥ 155°). La profundidad es la mediana de 3 mediciones válidas consecutivas: un frame atípico no
  decide el intento. Sin mediciones suficientes, el intento queda como no evaluable.

## Configuración de visión (variables de entorno)

| Variable | Por defecto | Descripción |
|---|---|---|
| `POSE_MODEL` | `full` | `lite`, `full` o `heavy`. Si falta el archivo, recurre a full → lite → heavy |
| `POSE_LANDMARKER_MODEL_PATH` | — | Ruta explícita del modelo (tiene prioridad) |
| `POSE_LANDMARKER_PER_STREAM` | `0` | `1` = un modelo por stream (paralelo, más memoria); `0` = uno compartido con candado |
| `POSE_MAX_PEOPLE` | `5` | Personas detectadas por frame (para elegir al atleta) |
| `POSE_DETECTION_CONFIDENCE` | `0.3` | Confianza mínima de detección y presencia de MediaPipe |
| `POSE_MIN_VISIBILITY` | `0.35` | Visibilidad mínima de una articulación (base) |
| `POSE_MIN_VISIBILITY_TORSO` / `_LIMBS` / `_DISTAL` | base | Umbral para hombros y caderas / codos y rodillas / muñecas y tobillos |
| `POSE_MIN_PRESENCE` | `0.5` | Presencia mínima de una articulación |
| `POSE_FILTER_ENABLED` | `1` | `0` desactiva el filtro One Euro |
| `POSE_FILTER_MIN_CUTOFF` | `1.0` | Hz. Menor = más suave en reposo |
| `POSE_FILTER_BETA` | `10` | Mayor = menos retraso en movimientos rápidos |
| `POSE_FILTER_RESET_AFTER_S` | `0.5` | Segundos sin ver una articulación antes de reiniciar su filtro |
| `CAMERA_SOURCE` | auto | Índice (`0`), `/dev/videoN`, archivo de video o URL |
| `CAMERA_BACKEND` | `auto` | `auto` (V4L2 en Linux; DirectShow y luego Media Foundation en Windows; AVFoundation en macOS), `v4l2`, `dshow`, `msmf`, `avfoundation`, `ffmpeg`, `any` |
| `CAMERA_WIDTH` × `CAMERA_HEIGHT` | `1920` × `1080` | Resolución solicitada; si la cámara no la soporta se usa la que entrega (queda en el log) |
| `CAMERA_FPS` | `30` | FPS solicitados |
| `CAMERA_MJPG` | `1` | Pide MJPG (muchas webcams USB lo necesitan para 1080p a 30 FPS) |
| `CAMERA_BUFFER_SIZE` | `1` | Frames en el búfer de captura (1 = menor latencia) |
| `PROCESS_MAX_WIDTH` | `1280` | Ancho con el que se procesa, dibuja y transmite (`0` = sin reducir). MediaPipe trabaja internamente a 256 px |
| `VIDEO_ANALYSIS_FPS` | `15` | Frames por segundo analizados en videos subidos |

`/api/pose/latest` incluye `performance` (FPS, latencia, mayor pausa entre frames, cámara y
modelo) y `quality` (frecuencia de articulaciones no confiables y ángulos descartados).

## Pruebas

```bash
python -m unittest discover tests        # Python (requiere mediapipe instalado)
node --test tests/app_recording.test.js tests/users.test.js
```

Benchmark con videos de referencia (compara lite/full/heavy, crudo vs filtrado):

```bash
python tools/benchmark_pose.py videos/sentadilla.mp4 --lift Squat --expected Bueno --json resultados.json
```
