(function () {
  "use strict";

  function fmtDuration(seconds) {
    const s = Math.max(0, Math.round(seconds || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    if (h > 0) return `${h}h ${m}m`;
    if (m > 0) return `${m}m`;
    return `${s}s`;
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function badgeClass(label) {
    if (label === "productive" || label === "technical_education") return "badge badge-good";
    if (label === "unproductive" || label === "entertainment") return "badge badge-bad";
    return "badge badge-warn";
  }

  async function fetchJson(url, opts) {
    const r = await fetch(url, opts);
    if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
    return r.json();
  }

  function renderBars(container, entries, formatVal, colorFn) {
    if (!entries.length) {
      container.innerHTML = `<p class="muted small">No data logged yet.</p>`;
      return;
    }
    const maxVal = Math.max(1, ...entries.map((e) => e[1]));
    container.innerHTML = entries
      .map(([label, val]) => {
        const pct = Math.round((val / maxVal) * 100);
        const color = colorFn ? colorFn(label) : "#38bdf8";
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span>${escapeHtml(label.replace(/_/g, " "))}</span>
              <span class="muted">${escapeHtml(formatVal(val))}</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%;background:${color};"></div>
            </div>
          </div>`;
      })
      .join("");
  }

  function renderTrend(dailyTrend) {
    const el = document.getElementById("trendChart");
    const maxSec = Math.max(60, ...dailyTrend.map((d) => d.total_seconds));
    el.innerHTML = dailyTrend
      .map((d) => {
        const pH = Math.round((d.productive_seconds / maxSec) * 100);
        const uH = Math.round((d.uncertain_seconds / maxSec) * 100);
        const bH = Math.round((d.unproductive_seconds / maxSec) * 100);
        const shortDay = d.date.slice(5);
        return `
          <div class="trend-col" title="${d.date}: ${fmtDuration(d.total_seconds)}">
            <div class="bar-stack">
              <div class="seg-prod" style="height:${pH}%"></div>
              <div class="seg-uncert" style="height:${uH}%"></div>
              <div class="seg-unprod" style="height:${bH}%"></div>
            </div>
            <span class="muted small">${shortDay}</span>
          </div>`;
      })
      .join("");
  }

  async function submitFeedback(item, label) {
    await fetchJson("/api/v1/youtube/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        video_id: item.video_id,
        title: item.title || "",
        user_label: label,
        predicted_label: item.personal_prediction || null,
        content_category: item.content_category || null,
        reason: "Labeled via local dashboard",
      }),
    });
    loadAll();
  }

  function renderQueue(items) {
    const el = document.getElementById("reviewQueue");
    document.getElementById("queueCount").textContent = `${items.length} pending`;
    if (!items.length) {
      el.innerHTML = `<p class="muted small">All caught up! No uncertain videos waiting for review.</p>`;
      return;
    }
    el.innerHTML = items
      .map(
        (item, idx) => `
        <div class="queue-item">
          <div>
            <div class="small">${escapeHtml(item.title || item.video_id)}</div>
            <div class="muted small">${escapeHtml((item.content_category || "").replace(/_/g, " "))} • ${Math.round((item.confidence || 0) * 100)}%</div>
          </div>
          <div class="queue-actions">
            <button class="btn btn-good" data-idx="${idx}" data-label="productive">Prod</button>
            <button class="btn btn-bad" data-idx="${idx}" data-label="unproductive">Unprod</button>
          </div>
        </div>`
      )
      .join("");

    el.querySelectorAll("button[data-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-idx"));
        const label = btn.getAttribute("data-label");
        submitFeedback(items[idx], label);
      });
    });
  }

  function renderHistory(total, items) {
    document.getElementById("historyCount").textContent = `${total} logged`;
    const body = document.getElementById("historyBody");
    if (!items.length) {
      body.innerHTML = `<tr><td colspan="5" class="muted">No predictions logged yet. Classify a video or browse YouTube with the extension enabled.</td></tr>`;
      return;
    }
    body.innerHTML = items
      .map((item) => {
        const cp = item.content_prediction || {};
        const pp = item.personal_prediction || {};
        const conf = typeof cp.confidence === "number" ? `${Math.round(cp.confidence * 100)}%` : "—";
        return `
          <tr>
            <td>${escapeHtml(item.title || item.video_id)}</td>
            <td><span class="${badgeClass(cp.category)}">${escapeHtml((cp.category || "—").replace(/_/g, " "))}</span></td>
            <td>${conf}</td>
            <td><span class="${badgeClass(pp.label)}">${escapeHtml(pp.label || "—")}</span></td>
            <td class="muted small">${escapeHtml(pp.source || "—")}</td>
          </tr>`;
      })
      .join("");
  }

  async function loadAll() {
    try {
      const [status, daily, weekly, queue, history] = await Promise.all([
        fetchJson("/api/v1/models/status"),
        fetchJson("/api/v1/analytics/daily"),
        fetchJson("/api/v1/analytics/weekly?days=7"),
        fetchJson("/api/v1/youtube/review-queue?limit=20"),
        fetchJson("/api/v1/youtube/history?limit=15"),
      ]);

      const genVer = status.general_model?.active_version || "offline";
      const perVer = status.personal_model?.active_version || "none";
      document.getElementById("modelPill").textContent = `General: ${genVer} • Personal: ${perVer}`;

      document.getElementById("kpiTotalToday").textContent = fmtDuration(daily.total_active_seconds);
      document.getElementById("kpiVideosToday").textContent = `${daily.unique_videos} unique video(s)`;
      document.getElementById("kpiProdPct").textContent = `${daily.productive_percentage}%`;
      document.getElementById("kpiProdSecs").textContent = `${fmtDuration(daily.productive_seconds)} productive`;
      document.getElementById("kpiUnprodSecs").textContent = fmtDuration(daily.unproductive_seconds);
      document.getElementById("kpiUncertSecs").textContent = `${fmtDuration(daily.uncertain_seconds)} uncertain`;

      const fbTotal = status.feedback_stats?.unique_confirmed_videos || 0;
      document.getElementById("kpiFeedbackTotal").textContent = String(fbTotal);
      document.getElementById("kpiRetrainProgress").textContent = `${fbTotal} / 30 confirmed for personal model`;

      document.getElementById("weeklySummary").textContent = `${fmtDuration(weekly.total_active_seconds)} • ${weekly.productive_percentage}% productive`;
      renderTrend(weekly.daily_trend || []);

      renderBars(
        document.getElementById("categoryBars"),
        Object.entries(weekly.category_seconds || {}),
        fmtDuration,
        (cat) => (cat === "technical_education" ? "#10b981" : cat === "entertainment" ? "#ef4444" : "#f59e0b")
      );

      document.getElementById("avgConfidence").textContent =
        weekly.average_confidence !== null ? `Avg: ${Math.round(weekly.average_confidence * 100)}%` : "Avg: —";
      renderBars(
        document.getElementById("confidenceBars"),
        Object.entries(weekly.confidence_buckets || {}),
        (v) => `${v} video(s)`,
        (bucket) => (bucket === "<0.60" ? "#f59e0b" : "#38bdf8")
      );

      renderQueue(queue.items || []);
      renderHistory(history.total || 0, history.items || []);
    } catch (err) {
      document.getElementById("modelPill").textContent = `Error: ${err.message}`;
    }
  }

  document.getElementById("refreshBtn").addEventListener("click", loadAll);
  loadAll();
})();
