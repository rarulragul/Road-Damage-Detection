/* Global UI interactions: mobile drawer, file dropzones, modal helper */
document.addEventListener("DOMContentLoaded", () => {
  const sidebar = document.getElementById("sidebar");
  const backdrop = document.getElementById("sidebarBackdrop");
  const toggleBtn = document.getElementById("menuToggle");

  function closeSidebar() {
    if (sidebar) sidebar.classList.remove("open");
    if (backdrop) backdrop.classList.remove("open");
  }

  if (toggleBtn && sidebar) {
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      if (backdrop) backdrop.classList.toggle("open");
    });
  }

  if (backdrop) {
    backdrop.addEventListener("click", closeSidebar);
  }

  // Enhance file upload dropzones
  document.querySelectorAll("[data-dropzone]").forEach((zone) => {
    const input = zone.querySelector('input[type="file"]');
    const label = zone.querySelector("[data-file-label]");
    if (!input) return;

    zone.addEventListener("click", (e) => {
      if (e.target !== input) input.click();
    });

    input.addEventListener("change", () => {
      if (input.files && input.files.length > 0 && label) {
        const f = input.files[0];
        const mb = (f.size / (1024 * 1024)).toFixed(2);
        label.textContent = `Selected: ${f.name} (${mb} MB)`;
      }
    });

    zone.addEventListener("dragover", (e) => {
      e.preventDefault();
      zone.classList.add("dragover");
    });

    zone.addEventListener("dragleave", () => {
      zone.classList.remove("dragover");
    });

    zone.addEventListener("drop", (e) => {
      e.preventDefault();
      zone.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files.length > 0) {
        input.files = e.dataTransfer.files;
        input.dispatchEvent(new Event("change"));
      }
    });
  });

  // Model reload button if present
  const reloadBtn = document.getElementById("reloadModelBtn");
  const recheckMsg = document.getElementById("recheckStatusMsg");
  if (reloadBtn) {
    reloadBtn.addEventListener("click", async () => {
      reloadBtn.disabled = true;
      reloadBtn.textContent = "Checking...";
      if (recheckMsg) {
        recheckMsg.style.display = "none";
      }
      try {
        console.info("[MODEL] Checking models/best.pt via /api/model/reload...");
        const res = await fetch("/api/model/reload", { method: "POST" });
        const data = await res.json();
        if (data.ok && data.loaded) {
          console.info("[MODEL] YOLO model loaded successfully. Classes:", data.classes);
          window.location.reload();
          return;
        }
        const errText = data.error || "Model still not found at models/best.pt.";
        console.warn("[MODEL] Reload failed:", errText);
        if (recheckMsg) {
          recheckMsg.textContent = `Checked just now: ${errText}`;
          recheckMsg.style.display = "block";
        }
      } catch (err) {
        console.error("[MODEL] Error checking model status:", err);
        if (recheckMsg) {
          recheckMsg.textContent = "Failed to communicate with backend while checking model status.";
          recheckMsg.style.display = "block";
        }
      } finally {
        reloadBtn.disabled = false;
        reloadBtn.textContent = "Recheck Model";
      }
    });
  }
});

