/* Real-Time Camera Controls & Live Telemetry Polling */
document.addEventListener("DOMContentLoaded", () => {
  const startCamBtn = document.getElementById("startCameraBtn");
  const stopCamBtn = document.getElementById("stopCameraBtn");
  const startDetBtn = document.getElementById("startDetectionBtn");
  const stopDetBtn = document.getElementById("stopDetectionBtn");
  const camIndexSelect = document.getElementById("cameraIndexSelect");
  const cameraAlert = document.getElementById("cameraAlert");
  const feedImg = document.getElementById("liveVideoFeed");

  const elModelStatus = document.getElementById("telModelStatus");
  const elCamStatus = document.getElementById("telCamStatus");
  const elDetStatus = document.getElementById("telDetStatus");
  const elFps = document.getElementById("telFps");
  const elCount = document.getElementById("telCount");
  const elDamage = document.getElementById("telDamage");
  const elConf = document.getElementById("telConf");
  const elSev = document.getElementById("telSeverity");
  const elTime = document.getElementById("telTimestamp");
  const elDetList = document.getElementById("liveDetectionsList");

  if (!startCamBtn) return;

  function showAlert(message, type = "danger") {
    if (!cameraAlert) return;
    if (!message) {
      cameraAlert.style.display = "none";
      cameraAlert.textContent = "";
      return;
    }
    cameraAlert.className = `alert alert-${type}`;
    cameraAlert.textContent = message;
    cameraAlert.style.display = "block";
  }

  function severityBadge(sev) {
    const s = (sev || "").toUpperCase();
    if (s === "HIGH") return '<span class="badge badge-high">HIGH</span>';
    if (s === "MEDIUM") return '<span class="badge badge-medium">MEDIUM</span>';
    if (s === "LOW") return '<span class="badge badge-low">LOW</span>';
    return '<span class="badge badge-neutral">--</span>';
  }

  function applyStatus(data) {
    if (!data) return;

    elModelStatus.innerHTML = data.model_loaded
      ? '<span class="badge badge-low"><span class="badge-dot"></span>MODEL LOADED</span>'
      : '<span class="badge badge-high"><span class="badge-dot"></span>MODEL NOT LOADED</span>';

    elCamStatus.innerHTML = data.camera_active
      ? '<span class="badge badge-low"><span class="badge-dot"></span>CAMERA ACTIVE</span>'
      : '<span class="badge badge-neutral">CAMERA INACTIVE</span>';

    elDetStatus.innerHTML = data.detection_active
      ? '<span class="badge badge-info"><span class="badge-dot"></span>DETECTION RUNNING</span>'
      : '<span class="badge badge-neutral">DETECTION STOPPED</span>';

    elFps.textContent = data.camera_active ? `${Number(data.fps || 0).toFixed(1)} FPS` : "0.0 FPS";
    elCount.textContent = String(data.detected_count ?? 0);
    elTime.textContent = data.timestamp || "--";

    if (data.primary_detection) {
      elDamage.textContent = data.primary_detection.class_name;
      elConf.textContent = `${data.primary_detection.confidence_pct}%`;
      elSev.innerHTML = severityBadge(data.primary_detection.severity);
    } else {
      elDamage.textContent = data.detection_active ? "No damage in frame" : "--";
      elConf.textContent = "--";
      elSev.innerHTML = '<span class="badge badge-neutral">--</span>';
    }

    // Update detection breakdown list
    if (elDetList) {
      const dets = data.detections || [];
      if (!data.detection_active) {
        elDetList.innerHTML = '<p class="card-subtitle">Start AI detection to inspect live bounding boxes and severity explanations.</p>';
      } else if (dets.length === 0) {
        elDetList.innerHTML = '<p class="card-subtitle">Scanning live frames... No road damage detected in current frame.</p>';
      } else {
        elDetList.innerHTML = dets
          .map(
            (d) => `
            <div class="telemetry-row" style="flex-direction:column; align-items:flex-start;">
              <div style="display:flex; justify-content:space-between; width:100%; align-items:center;">
                <strong>${d.class_name}</strong>
                <div>
                  <span class="badge badge-info">${d.confidence_pct}%</span>
                  ${severityBadge(d.severity)}
                </div>
              </div>
              <div style="font-size:0.8rem; color:var(--text-secondary); margin-top:0.25rem;">
                ${d.severity_reason}
              </div>
            </div>`
          )
          .join("");
      }
    }

    startCamBtn.disabled = !!data.camera_active;
    stopCamBtn.disabled = !data.camera_active;
    startDetBtn.disabled = !data.camera_active || !!data.detection_active || !data.model_loaded;
    stopDetBtn.disabled = !data.detection_active;

    if (data.camera_error) {
      showAlert(data.camera_error, "danger");
    } else if (!data.model_loaded && data.camera_active) {
      showAlert(
        "Camera is active. Real-time AI detection requires models/best.pt (MODEL NOT LOADED).",
        "warning"
      );
    } else {
      showAlert("");
    }
  }

  async function postAction(url, body = {}) {
    try {
      const res = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      applyStatus(data);
      if (!res.ok || data.ok === false) {
        showAlert(data.message || data.error || "Action failed.", "danger");
      }
    } catch (_err) {
      showAlert("Network error communicating with server.", "danger");
    }
  }

  startCamBtn.addEventListener("click", async () => {
    const idx = camIndexSelect ? Number(camIndexSelect.value) : 0;
    await postAction("/api/camera/start", { camera_index: idx });
    if (feedImg) {
      feedImg.src = `/video_feed?t=${Date.now()}`;
    }
  });

  stopCamBtn.addEventListener("click", () => postAction("/api/camera/stop"));
  startDetBtn.addEventListener("click", () => postAction("/api/detection/start"));
  stopDetBtn.addEventListener("click", () => postAction("/api/detection/stop"));

  async function pollStatus() {
    try {
      const res = await fetch("/api/camera/status");
      if (res.ok) {
        const data = await res.json();
        applyStatus(data);
      }
    } catch (_err) {
      // Ignore transient poll errors
    }
  }

  pollStatus();
  setInterval(pollStatus, 500);
});

