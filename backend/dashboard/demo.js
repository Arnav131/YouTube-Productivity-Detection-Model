(function () {
  "use strict";

  const PRESETS = [
    {
      label: "AI Agent Tutorial",
      title: "Build an AI Agent using Python and LangGraph Full Tutorial",
      videoId: "demo_ai_agent",
    },
    {
      label: "LeetCode DP",
      title: "Dynamic Programming LeetCode Patterns Explained",
      videoId: "demo_dp_leetcode",
    },
    {
      label: "Morning Motivation",
      title: "10 Minute Morning Motivation That Will Change Your Life",
      videoId: "demo_motivation",
    },
    {
      label: "Pasta Recipe",
      title: "How to Make Crispy Homemade Pasta in 15 Minutes",
      videoId: "demo_pasta",
    },
    {
      label: "Stoicism (Ambiguous)",
      title: "Why Stoicism Matters in Daily Life Psychology",
      videoId: "demo_stoicism",
    },
    {
      label: "IPL Highlights",
      title: "IPL 2026 Final Highlights Last Over Thriller",
      videoId: "demo_ipl",
    },
  ];

  const form = document.getElementById("demoForm");
  const titleInput = document.getElementById("titleInput");
  const channelInput = document.getElementById("channelInput");
  const videoIdInput = document.getElementById("videoIdInput");
  const statusEl = document.getElementById("demoStatus");
  const resultCard = document.getElementById("resultCard");
  const resCategory = document.getElementById("resCategory");
  const resConfidence = document.getElementById("resConfidence");
  const resProbBars = document.getElementById("resProbBars");
  const resDecision = document.getElementById("resDecision");
  const resReason = document.getElementById("resReason");
  const resProvenance = document.getElementById("resProvenance");
  const overrideReason = document.getElementById("overrideReason");
  const feedbackMsg = document.getElementById("feedbackMsg");
  const rawJson = document.getElementById("rawJson");
  const historyBody = document.getElementById("demoHistoryBody");
  const demoCount = document.getElementById("demoCount");

  let lastResult = null;
  const sessionRuns = [];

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

  function colorForCategory(cat) {
    if (cat === "technical_education") return "#10b981";
    if (cat === "entertainment") return "#ef4444";
    return "#f59e0b";
  }

  function slugVideoId(title) {
    const clean = title.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 24);
    return `demo_${clean || "video"}`;
  }

  function renderResult(data, title) {
    lastResult = { ...data, title };
    resultCard.classList.remove("hidden");

    resCategory.textContent = data.content_category.replace(/_/g, " ");
    resCategory.className = badgeClass(data.content_category);
    resConfidence.textContent = `${Math.round(data.confidence * 100)}% confidence`;

    const probs = Object.entries(data.class_probabilities || {});
    resProbBars.innerHTML = probs
      .map(([cat, prob]) => {
        const pct = Math.round(prob * 1000) / 10;
        return `
          <div class="bar-row">
            <div class="bar-meta">
              <span>${escapeHtml(cat.replace(/_/g, " "))}</span>
              <span class="muted">${pct.toFixed(1)}%</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%;background:${colorForCategory(cat)};"></div>
            </div>
          </div>`;
      })
      .join("");

    const dec = data.personal_productivity;
    resDecision.textContent = dec.toUpperCase();
    resDecision.className =
      "demo-decision " +
      (dec === "productive" ? "text-good" : dec === "unproductive" ? "text-bad" : "text-warn");

    resReason.textContent = data.reason || "";
    const personalTag = data.personal_model_version ? ` • personal: ${data.personal_model_version}` : "";
    resProvenance.textContent = `Source: ${data.decision_source} • model: ${data.model_version}${personalTag}`;
    rawJson.textContent = JSON.stringify(data, null, 2);
  }

  function renderSessionHistory() {
    demoCount.textContent = `${sessionRuns.length} tested`;
    if (!sessionRuns.length) return;
    historyBody.innerHTML = sessionRuns
      .map(
        (r) => `
        <tr>
          <td>${escapeHtml(r.title)}</td>
          <td><span class="${badgeClass(r.content_category)}">${escapeHtml(r.content_category.replace(/_/g, " "))}</span></td>
          <td>${Math.round(r.confidence * 100)}%</td>
          <td><span class="${badgeClass(r.personal_productivity)}">${escapeHtml(r.personal_productivity)}</span></td>
          <td class="muted small">${escapeHtml(r.decision_source)}</td>
        </tr>`
      )
      .join("");
  }

  async function runClassify(title, channel, videoId) {
    const cleanTitle = title.trim();
    if (!cleanTitle) return;
    const vid = (videoId || "").trim() || slugVideoId(cleanTitle);

    statusEl.textContent = "Classifying...";
    feedbackMsg.textContent = "";
    try {
      const resp = await fetch("/api/v1/youtube/classify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_id: vid,
          title: cleanTitle,
          channel: (channel || "").trim(),
        }),
      });
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `HTTP ${resp.status}`);
      }
      const data = await resp.json();
      renderResult(data, cleanTitle);
      sessionRuns.unshift({ ...data, title: cleanTitle });
      if (sessionRuns.length > 20) sessionRuns.pop();
      renderSessionHistory();
      statusEl.textContent = `Done (${data.video_id})`;
    } catch (err) {
      statusEl.textContent = `Error: ${err.message}`;
    }
  }

  async function sendOverride(userLabel) {
    if (!lastResult) return;
    feedbackMsg.textContent = "Saving override...";
    try {
      const resp = await fetch("/api/v1/youtube/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_id: lastResult.video_id,
          title: lastResult.title,
          user_label: userLabel,
          predicted_label: lastResult.personal_productivity,
          content_category: lastResult.content_category,
          reason: overrideReason.value.trim() || "Confirmed via live demo UI",
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      feedbackMsg.textContent = `Saved as '${userLabel}'. Re-running classification to verify override...`;
      overrideReason.value = "";
      await runClassify(lastResult.title, channelInput.value, lastResult.video_id);
    } catch (err) {
      feedbackMsg.textContent = `Failed: ${err.message}`;
    }
  }

  function initPresets() {
    const row = document.getElementById("presetChips");
    row.innerHTML = PRESETS.map(
      (p, i) => `<button type="button" class="chip" data-i="${i}">${escapeHtml(p.label)}</button>`
    ).join("");
    row.querySelectorAll("button[data-i]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = PRESETS[Number(btn.getAttribute("data-i"))];
        titleInput.value = p.title;
        videoIdInput.value = p.videoId;
        runClassify(p.title, channelInput.value, p.videoId);
      });
    });
  }

  async function loadModelPill() {
    try {
      const resp = await fetch("/api/v1/models/status");
      const data = await resp.json();
      const gv = data.general_model?.active_version || "offline";
      const pv = data.personal_model?.active_version || "none";
      const f1 = data.general_model?.test_metrics?.macro_f1;
      const f1Txt = typeof f1 === "number" ? ` (Test F1: ${f1.toFixed(4)})` : "";
      document.getElementById("demoModelPill").textContent = `${gv}${f1Txt} • Personal: ${pv}`;
    } catch (_e) {
      document.getElementById("demoModelPill").textContent = "API Offline";
    }
  }

  form.addEventListener("submit", (e) => {
    e.preventDefault();
    runClassify(titleInput.value, channelInput.value, videoIdInput.value);
  });

  document.getElementById("markProdBtn").addEventListener("click", () => sendOverride("productive"));
  document.getElementById("markUnprodBtn").addEventListener("click", () => sendOverride("unproductive"));

  initPresets();
  loadModelPill();
})();
