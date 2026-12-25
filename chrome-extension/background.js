/**
 * MV3 Service Worker: bridges YouTube content script / popup <-> local FastAPI backend.
 * Includes short fetch timeouts and a bounded offline retry queue in chrome.storage.local.
 */

const DEFAULT_API_BASE = "http://127.0.0.1:8000";
const REQUEST_TIMEOUT_MS = 4000;
const MAX_QUEUE_SIZE = 200;

async function getConfig() {
  const data = await chrome.storage.local.get({
    monitoringEnabled: true,
    apiBase: DEFAULT_API_BASE,
    offlineQueue: [],
    lastStatus: null,
  });
  return data;
}

async function fetchJson(url, options = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const resp = await fetch(url, {
      ...options,
      signal: controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(options.headers || {}),
      },
    });
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status}`);
    }
    return await resp.json();
  } finally {
    clearTimeout(timer);
  }
}

async function enqueueEvent(endpoint, payload) {
  const { offlineQueue } = await getConfig();
  const next = Array.isArray(offlineQueue) ? offlineQueue.slice() : [];
  next.push({ endpoint, payload, queuedAt: new Date().toISOString() });
  const capped = next.length > MAX_QUEUE_SIZE ? next.slice(next.length - MAX_QUEUE_SIZE) : next;
  await chrome.storage.local.set({ offlineQueue: capped });
  return capped.length;
}

async function flushOfflineQueue() {
  const { apiBase, offlineQueue } = await getConfig();
  if (!Array.isArray(offlineQueue) || offlineQueue.length === 0) return { flushed: 0, remaining: 0 };

  const remaining = [];
  let flushed = 0;

  for (let i = 0; i < offlineQueue.length; i++) {
    const item = offlineQueue[i];
    try {
      await fetchJson(`${apiBase}${item.endpoint}`, {
        method: "POST",
        body: JSON.stringify(item.payload),
      });
      flushed += 1;
    } catch (_err) {
      // Stop on first network failure and keep remaining items intact
      remaining.push(...offlineQueue.slice(i));
      break;
    }
  }

  await chrome.storage.local.set({ offlineQueue: remaining });
  return { flushed, remaining: remaining.length };
}

async function handleClassify(payload) {
  const { apiBase, monitoringEnabled } = await getConfig();
  if (!monitoringEnabled) {
    return { ok: false, disabled: true };
  }
  try {
    const result = await fetchJson(`${apiBase}/api/v1/youtube/classify`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    await chrome.storage.local.set({
      lastPrediction: {
        ...result,
        title: payload.title,
        channel: payload.channel || "",
        video_url: payload.video_url || "",
      },
      backendOnline: true,
    });
    // Opportunistically drain queued events once backend responds
    flushOfflineQueue().catch(() => {});
    return { ok: true, data: result };
  } catch (err) {
    await chrome.storage.local.set({ backendOnline: false });
    return { ok: false, offline: true, error: String(err) };
  }
}

async function handleEvent(payload) {
  const { apiBase, monitoringEnabled } = await getConfig();
  if (!monitoringEnabled) {
    return { ok: false, disabled: true };
  }
  if (!payload || !payload.video_id || (payload.watch_seconds ?? 0) <= 0) {
    return { ok: true, skipped: true };
  }
  try {
    const result = await fetchJson(`${apiBase}/api/v1/youtube/event`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    await chrome.storage.local.set({ backendOnline: true });
    flushOfflineQueue().catch(() => {});
    return { ok: true, data: result };
  } catch (err) {
    const queuedCount = await enqueueEvent("/api/v1/youtube/event", payload);
    await chrome.storage.local.set({ backendOnline: false });
    return { ok: false, offline: true, queuedCount, error: String(err) };
  }
}

async function handleFeedback(payload) {
  const { apiBase } = await getConfig();
  try {
    const result = await fetchJson(`${apiBase}/api/v1/youtube/feedback`, {
      method: "POST",
      body: JSON.stringify(payload),
    });
    const stored = await chrome.storage.local.get({ lastPrediction: null });
    if (stored.lastPrediction && stored.lastPrediction.video_id === payload.video_id) {
      await chrome.storage.local.set({
        lastPrediction: {
          ...stored.lastPrediction,
          personal_productivity: payload.user_label,
          decision_source: "user_override",
          needs_feedback: false,
          reason: payload.reason || "Confirmed by user feedback",
        },
      });
    }
    await chrome.storage.local.set({ backendOnline: true });
    return { ok: true, data: result };
  } catch (err) {
    const queuedCount = await enqueueEvent("/api/v1/youtube/feedback", payload);
    await chrome.storage.local.set({ backendOnline: false });
    return { ok: false, offline: true, queuedCount, error: String(err) };
  }
}

async function handleHealth() {
  const { apiBase, offlineQueue, monitoringEnabled, lastPrediction } = await getConfig();
  try {
    const health = await fetchJson(`${apiBase}/health`);
    const drain = await flushOfflineQueue();
    await chrome.storage.local.set({ backendOnline: true });
    return {
      ok: true,
      online: true,
      health,
      monitoringEnabled,
      lastPrediction: lastPrediction || null,
      queuedCount: drain.remaining,
    };
  } catch (_err) {
    await chrome.storage.local.set({ backendOnline: false });
    return {
      ok: true,
      online: false,
      monitoringEnabled,
      lastPrediction: lastPrediction || null,
      queuedCount: Array.isArray(offlineQueue) ? offlineQueue.length : 0,
    };
  }
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || !message.type) return false;

  if (message.type === "KURO_CLASSIFY") {
    handleClassify(message.payload).then(sendResponse);
    return true;
  }
  if (message.type === "KURO_EVENT") {
    handleEvent(message.payload).then(sendResponse);
    return true;
  }
  if (message.type === "KURO_FEEDBACK") {
    handleFeedback(message.payload).then(sendResponse);
    return true;
  }
  if (message.type === "KURO_HEALTH") {
    handleHealth().then(sendResponse);
    return true;
  }
  if (message.type === "KURO_SET_ENABLED") {
    chrome.storage.local.set({ monitoringEnabled: Boolean(message.enabled) }).then(() => {
      sendResponse({ ok: true, monitoringEnabled: Boolean(message.enabled) });
    });
    return true;
  }
  return false;
});
