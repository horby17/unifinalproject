// Cámara del dispositivo (por ejemplo, un celular): el navegador captura el video,
// envía cada frame al servidor para analizarlo y dibuja el esqueleto que recibe.
(() => {
  const view = document.getElementById("deviceCamera");
  const video = document.getElementById("deviceVideo");
  const overlay = document.getElementById("deviceOverlay");
  const switchButton = document.getElementById("deviceSwitch");
  if (!view || !video || !overlay) return;

  const MAX_WIDTH = 640;          // ancho que se envía al servidor
  const JPEG_QUALITY = 0.7;
  const MIN_INTERVAL_MS = 70;     // máximo ~14 frames por segundo
  const MAX_IN_FLIGHT = 3;        // frames enviados esperando respuesta
  const CONNECTIONS = [
    [11, 13], [13, 15], [12, 14], [14, 16], [11, 12], [11, 23], [12, 24], [23, 24],
    [23, 25], [24, 26], [25, 27], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32],
  ];
  const capture = document.createElement("canvas");
  let stream = null;
  let facingMode = "environment";
  let options = {};
  let generation = 0;
  let active = false;
  // Número creciente de cada frame (empieza en la hora actual para seguir creciendo al recargar).
  let seqCounter = Date.now();
  let lastDrawnSeq = 0;

  const csrfToken = () => document.querySelector('meta[name="csrf-token"]')?.content || "";
  const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

  function unsupportedMessage() {
    if (!window.isSecureContext) {
      return "La cámara del celular solo funciona con HTTPS. Abre la app con el enlace https (por ejemplo, el de ngrok).";
    }
    return "Este navegador no permite usar la cámara.";
  }

  async function openStream() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) throw new Error(unsupportedMessage());
    if (stream) stream.getTracks().forEach(track => track.stop());
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } },
      });
    } catch (error) {
      stream = null;
      if (error.name === "NotAllowedError") throw new Error("Permite el acceso a la cámara en el navegador para analizar el levantamiento.");
      if (error.name === "NotFoundError") throw new Error("No se encontró ninguna cámara en este dispositivo.");
      throw new Error("No se pudo abrir la cámara del dispositivo.");
    }
    video.srcObject = stream;
    await video.play();
  }

  function grabFrame() {
    const width = Math.min(MAX_WIDTH, video.videoWidth);
    const height = Math.round(video.videoHeight * width / video.videoWidth);
    capture.width = width;
    capture.height = height;
    capture.getContext("2d").drawImage(video, 0, 0, width, height);
    return new Promise(resolve => capture.toBlob(resolve, "image/jpeg", JPEG_QUALITY));
  }

  function drawSkeleton(ctx, points, color, width, dots) {
    const w = overlay.width, h = overlay.height;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    for (const [a, b] of CONNECTIONS) {
      const p = points[a], q = points[b];
      if (!p || !q || p[2] < 0.35 || q[2] < 0.35) continue;
      ctx.beginPath();
      ctx.moveTo(p[0] * w, p[1] * h);
      ctx.lineTo(q[0] * w, q[1] * h);
      ctx.stroke();
    }
    if (!dots) return;
    ctx.fillStyle = "#ff5a00";
    for (const p of points) {
      if (p[2] < 0.35) continue;
      ctx.beginPath();
      ctx.arc(p[0] * w, p[1] * h, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawRequirementBar(ctx, points, label) {
    // Misma posición que en el servidor: muñecas en banca; caderas en sentadilla y peso muerto.
    const anchors = options.liftType === "Bench" ? [15, 16] : [23, 24];
    const ys = anchors.map(i => points[i]).filter(p => p && p[2] >= 0.35).map(p => p[1]);
    if (!ys.length) return;
    const xs = points.filter(p => p[2] >= 0.35).map(p => p[0]);
    const w = overlay.width, h = overlay.height;
    const x1 = Math.max(0, Math.min(...xs) - 0.08) * w;
    const x2 = Math.min(1, Math.max(...xs) + 0.08) * w;
    const y = (ys.reduce((a, b) => a + b, 0) / ys.length) * h;
    const thickness = Math.max(10, h / 40);
    ctx.fillStyle = "rgba(60, 200, 40, 0.85)";
    ctx.fillRect(x1, y - thickness / 2, x2 - x1, thickness);
    if (label) {
      ctx.font = "bold 15px sans-serif";
      const textWidth = ctx.measureText(label).width;
      ctx.fillStyle = "rgba(20, 20, 20, 0.85)";
      ctx.fillRect(x1, y - thickness - 22, textWidth + 10, 20);
      ctx.fillStyle = "#3cc828";
      ctx.fillText(label, x1 + 5, y - thickness - 7);
    }
  }

  // Fase del movimiento (DE PIE, BAJANDO, ABAJO, SUBIENDO) o resultado, arriba a la izquierda.
  function drawStatus(ctx, text, result) {
    if (!text) return;
    ctx.font = "bold 16px sans-serif";
    const width = ctx.measureText(text).width + 16;
    ctx.fillStyle = "rgba(0, 0, 0, 0.65)";
    ctx.fillRect(8, 8, width, 26);
    ctx.fillStyle = result === "Bueno" ? "#3cc828" : result === "Nulo" ? "#ff4d4d" : "#ffffff";
    ctx.fillText(text, 16, 27);
  }

  function draw(data) {
    overlay.width = video.clientWidth;
    overlay.height = video.clientHeight;
    const ctx = overlay.getContext("2d");
    ctx.clearRect(0, 0, overlay.width, overlay.height);
    if (!data) return;
    for (const other of data.others || []) {
      if (other) drawSkeleton(ctx, other, "rgba(170, 170, 170, 0.8)", 1, false);
    }
    if (data.subject) {
      drawSkeleton(ctx, data.subject, "#00dc78", 3, true);
      if (data.requirement && data.requirement.shown) drawRequirementBar(ctx, data.subject, data.requirement.label);
    }
    drawStatus(ctx, data.result ? data.result.toUpperCase() : data.phase, data.result);
  }

  // Varios frames en camino a la vez: así la ida y vuelta por internet (ngrok) no
  // limita el análisis a 2-3 frames por segundo. El servidor descarta los que llegan tarde.
  async function sendFrame(current, seq) {
    const blob = await grabFrame();
    const form = new FormData();
    form.append("frame", blob, "frame.jpg");
    form.append("lift_type", options.liftType || "");
    form.append("athlete_id", options.athleteId || "");
    form.append("recording_id", (options.recordingId && options.recordingId()) || "");
    form.append("stream_id", String(current));
    form.append("seq", String(seq));
    const response = await fetch("/api/pose/frame", {
      method: "POST", body: form, cache: "no-store", headers: { "X-CSRF-Token": csrfToken() },
    });
    const data = await response.json();
    if (data.stale) return;  // llegó después de uno más nuevo
    if (!response.ok) throw new Error(data.error || "El servidor no pudo analizar el frame.");
    if (current !== generation || seq < lastDrawnSeq) return;
    lastDrawnSeq = seq;
    draw(data.overlay);
  }

  async function loop(current) {
    let failures = 0;
    let inFlight = 0;
    while (active && current === generation) {
      if (video.readyState < 2 || !video.videoWidth || inFlight >= MAX_IN_FLIGHT) {
        await sleep(inFlight >= MAX_IN_FLIGHT ? 15 : 100);
        continue;
      }
      const startedAt = performance.now();
      inFlight += 1;
      sendFrame(current, ++seqCounter)
        .then(() => { failures = 0; })
        .catch(() => {
          failures += 1;
          if (failures === 5 && options.onError) options.onError("Se perdió la conexión con el servidor. Reintentando…");
        })
        .finally(() => { inFlight -= 1; });
      const backoff = failures ? Math.min(2000, 300 * failures) : 0;
      await sleep(Math.max(backoff, MIN_INTERVAL_MS - (performance.now() - startedAt)));
    }
  }

  async function start(newOptions) {
    options = newOptions || {};
    const current = ++generation;
    active = true;
    view.hidden = false;
    try {
      if (!stream || !stream.active) await openStream();
    } catch (error) {
      active = false;
      view.hidden = true;
      if (options.onError) options.onError(error.message);
      return;
    }
    if (current !== generation) return;
    if (options.onReady) options.onReady();
    loop(current);
  }

  function stop() {
    const wasActive = active || stream;
    active = false;
    generation += 1;
    view.hidden = true;
    if (stream) stream.getTracks().forEach(track => track.stop());
    stream = null;
    video.srcObject = null;
    draw(null);
    if (wasActive) {
      // Cierra la sesión del servidor (y termina una grabación en curso).
      fetch("/api/pose/frame/stop", { method: "POST", keepalive: true, headers: { "X-CSRF-Token": csrfToken() } })
        .catch(() => {});
    }
  }

  overlay.addEventListener("click", event => {
    const rect = overlay.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    if (x >= 0 && x <= 1 && y >= 0 && y <= 1 && window.onPoseTargetTap) window.onPoseTargetTap(x, y);
  });

  if (switchButton) {
    switchButton.addEventListener("click", async () => {
      facingMode = facingMode === "environment" ? "user" : "environment";
      if (!active) return;
      try {
        await openStream();
      } catch (error) {
        if (options.onError) options.onError(error.message);
      }
    });
  }

  window.addEventListener("pagehide", stop);
  window.DeviceCamera = { start, stop, isActive: () => active };
})();
