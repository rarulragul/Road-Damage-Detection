/* Chart.js Rendering for Dashboard & Analytics (Strictly Real Database Data) */
window.RoadCharts = {
  renderAnalyticsCharts(data, ids = {}) {
    if (typeof Chart === "undefined" || !data) return;

    Chart.defaults.color = "#94a3b8";
    Chart.defaults.borderColor = "rgba(148, 163, 184, 0.12)";
    Chart.defaults.font.family = '"Inter", "Segoe UI", system-ui, sans-serif';

    const palette = ["#38bdf8", "#818cf8", "#10b981", "#f59e0b", "#ef4444", "#ec4899", "#14b8a6"];

    // 1. Damage Type Chart
    const typeCanvas = document.getElementById(ids.typeCanvas || "damageTypeChart");
    if (typeCanvas) {
      if (typeCanvas._chartInstance) typeCanvas._chartInstance.destroy();
      const labels = data.damage_types?.labels || [];
      const values = data.damage_types?.values || [];
      typeCanvas._chartInstance = new Chart(typeCanvas, {
        type: "bar",
        data: {
          labels: labels.length ? labels : ["No Detections Yet"],
          datasets: [
            {
              label: "Detections",
              data: values.length ? values : [0],
              backgroundColor: labels.length ? palette.slice(0, labels.length) : ["#334155"],
              borderRadius: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { display: false } },
          scales: {
            y: { beginAtZero: true, ticks: { precision: 0 } },
          },
        },
      });
    }

    // 2. Severity Distribution Chart
    const sevCanvas = document.getElementById(ids.severityCanvas || "severityChart");
    if (sevCanvas) {
      if (sevCanvas._chartInstance) sevCanvas._chartInstance.destroy();
      const values = data.severity?.values || [0, 0, 0];
      sevCanvas._chartInstance = new Chart(sevCanvas, {
        type: "doughnut",
        data: {
          labels: data.severity?.labels || ["LOW", "MEDIUM", "HIGH"],
          datasets: [
            {
              data: values,
              backgroundColor: ["#10b981", "#f59e0b", "#ef4444"],
              borderWidth: 0,
              hoverOffset: 6,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          cutout: "65%",
          plugins: {
            legend: { position: "bottom" },
          },
        },
      });
    }

    // 3. Detection Timeline Chart
    const timeCanvas = document.getElementById(ids.timelineCanvas || "timelineChart");
    if (timeCanvas) {
      if (timeCanvas._chartInstance) timeCanvas._chartInstance.destroy();
      const tLabels = data.timeline?.labels || [];
      const tVals = data.timeline?.values || [];
      const tHigh = data.timeline?.high_values || [];
      timeCanvas._chartInstance = new Chart(timeCanvas, {
        type: "line",
        data: {
          labels: tLabels.length ? tLabels : ["No Data"],
          datasets: [
            {
              label: "Total Detections",
              data: tVals.length ? tVals : [0],
              borderColor: "#38bdf8",
              backgroundColor: "rgba(56, 189, 248, 0.16)",
              fill: true,
              tension: 0.3,
            },
            {
              label: "High Severity",
              data: tHigh.length ? tHigh : [0],
              borderColor: "#ef4444",
              backgroundColor: "rgba(239, 68, 68, 0.1)",
              fill: false,
              tension: 0.3,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          scales: {
            y: { beginAtZero: true, ticks: { precision: 0 } },
          },
        },
      });
    }

    // 4. Source Breakdown Chart (optional on analytics page)
    const srcCanvas = document.getElementById(ids.sourceCanvas || "sourceChart");
    if (srcCanvas) {
      if (srcCanvas._chartInstance) srcCanvas._chartInstance.destroy();
      const sLabels = data.sources?.labels || [];
      const sVals = data.sources?.values || [];
      srcCanvas._chartInstance = new Chart(srcCanvas, {
        type: "pie",
        data: {
          labels: sLabels.length ? sLabels : ["No Data"],
          datasets: [
            {
              data: sVals.length ? sVals : [0],
              backgroundColor: sLabels.length ? ["#38bdf8", "#818cf8", "#10b981"] : ["#334155"],
              borderWidth: 0,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: { legend: { position: "bottom" } },
        },
      });
    }
  },
};

