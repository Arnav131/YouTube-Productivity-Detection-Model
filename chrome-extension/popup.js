(function () {
  "use strict";

  const toggleEl = document.getElementById("monitorToggle");
  const backendBadge = document.getElementById("backendBadge");
  const queueBadge = document.getElementById("queueBadge");
  const videoCard = document.getElementById("videoCard");
  const emptyState = document.getElementById("emptyState");
  const categoryBadge = document.getElementById("categoryBadge");
  const confidenceText = document.getElementById("confidenceText");
  const videoTitle = document.getElementById("videoTitle");
  const videoMeta = document.getElementById("videoMeta");
  const decisionLabel = document.getElementById("decisionLabel");
  const activeTime = document.getElementById("activeTime");
  const decisionReason = document.getElementById("decisionReason");
  const feedbackBanner = document.getElementById("feedbackBanner");
  const reasonInput = document.getElementById("reasonInput");
  const btnProductive = document.getElementById("btnProductive");
  const btnUnproductive = document.getElementById("btnUnproductive");
  const feedbackStatus = document.getElementById("feedbackStatus");

  let currentPrediction = null;

  function formatSeconds(secs) {
    const s = Math.max(0, Math.round(secs || 0));
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return m > 0 ? `${m}m ${rem}s` : `${rem}s`;
  }

  function renderPrediction(pred) {
    currentPrediction = pred;
    if (!pred || !pred.video_id) {
      videoCard.classList.add("hidden");
      emptyState.classList.remove("hidden");
      return;
    }

    emptyState.classList.add("hidden");
    videoCard.classList.remove("hidden");

    const catText = (pred.content_category || "unknown").replace(/_/g, " ");
    categoryBadge.textContent = catText;
    categoryBadge.className = "badge " + (
      pred.content_category === "technical_education"
        ? "badge-good"
        : pred.content_category === "entertainment"
          ? "badge-bad"
          : "badge-warn"
    );

    const confPct = typeof pred.confidence === "number" ? `${Math.round(pred.confidence * 100)}%` : "—";
    confidenceText.textContent = `Confidence: ${confPct}`;
    videoTitle.textContent = pred.title || pred.video_id;
    videoMeta.textContent = `${pred.channel || "YouTube"} • ${pred.model_version || "general_v1"}`;

    const decision = pred.personal_productivity || "uncertain";
    decisionLabel.textContent = decision.toUpperCase();
    decisionLabel.className = "decision-value " + (
      decision === "productive"
        ? "text-good"
        : decision === "unproductive"
          ? "text-bad"
          : "text-warn"
    );

    decisionReason.textContent = pred.reason
      ? `${pred.reason} (${pred.decision_source || "policy"})`
      : "";

    if (pred.needs_feedback || decision === "uncertain") {
      feedbackBanner.classList.remove("hidden");
    } else {
      feedbackBanner.classList.add("hidden");
    }
  }

  function pollActiveTabTimer() {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      const tab = tabs && tabs[0];
      if (!tab || !tab.id || !tab.url || !tab.url.includes("youtube.com")) return;
      chrome.tabs.sendMessage(tab.id, { type: "KURO_GET_ACTIVE_STATE" }, (resp) => {
        if (chrome.runtime.lastError || !resp) return;
        activeTime.textContent = formatSeconds(resp.activeSeconds);
      });
    });
  }

  function sendFeedback(userLabel) {
    if (!currentPrediction || !currentPrediction.video_id) return;
    feedbackStatus.textContent = "Saving feedback...";
    chrome.runtime.sendMessage(
      {
        type: "KURO_FEEDBACK",
        payload: {
          video_id: currentPrediction.video_id,
          user_label: userLabel,
          title: currentPrediction.title || "",
          predicted_label: currentPrediction.personal_productivity || null,
          content_category: currentPrediction.content_category || null,
          reason: reasonInput.value.trim(),
        },
      },
      (resp) => {
        if (resp && resp.ok) {
          feedbackStatus.textContent = `Saved as ${userLabel}.`;
          renderPrediction({
            ...currentPrediction,
            personal_productivity: userLabel,
            decision_source: "user_override",
            needs_feedback: false,
            reason: reasonInput.value.trim() || "Confirmed by user feedback",
          });
          reasonInput.value = "";
        } else if (resp && resp.offline) {
          feedbackStatus.textContent = `API offline — queued (${resp.queuedCount}).`;
        } else {
          feedbackStatus.textContent = "Could not save feedback.";
        }
      }
    );
  }

  function loadState() {
    chrome.runtime.sendMessage({ type: "KURO_HEALTH" }, (resp) => {
      if (!resp) {
        backendBadge.textContent = "Backend Offline";
        backendBadge.className = "badge badge-bad";
        return;
      }
      toggleEl.checked = Boolean(resp.monitoringEnabled);
      if (resp.online) {
        backendBadge.textContent = "API Online";
        backendBadge.className = "badge badge-good";
      } else {
        backendBadge.textContent = "API Offline";
        backendBadge.className = "badge badge-bad";
      }
      queueBadge.textContent =
        resp.queuedCount > 0 ? `${resp.queuedCount} queued` : "";
      renderPrediction(resp.lastPrediction);
      pollActiveTabTimer();
    });
  }

  toggleEl.addEventListener("change", () => {
    chrome.runtime.sendMessage({
      type: "KURO_SET_ENABLED",
      enabled: toggleEl.checked,
    });
  });

  btnProductive.addEventListener("click", () => sendFeedback("productive"));
  btnUnproductive.addEventListener("click", () => sendFeedback("unproductive"));

  loadState();
  setInterval(pollActiveTabTimer, 2000);
})();
