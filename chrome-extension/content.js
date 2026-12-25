/**
 * Content script injected on *://*.youtube.com/*
 * - Detects YouTube SPA navigation (yt-navigate-finish, popstate, URL fallback)
 * - Extracts metadata (video_id, title, channel, short description, duration)
 * - Tracks true active playback duration via YtProductivityTracker.PlaybackSessionTracker
 * - Never records screenshots, keystrokes, passwords, or non-YouTube pages.
 */
(function () {
  "use strict";

  const { extractVideoId, PlaybackSessionTracker } = globalThis.YtProductivityTracker;
  const tracker = new PlaybackSessionTracker();

  let monitoringEnabled = true;
  let lastUrl = location.href;
  let attachedVideoEl = null;
  let lastFlushAtMs = Date.now();
  let lastClassifiedVideoId = null;

  const PERIODIC_FLUSH_MS = 30000;

  function readMetadata() {
    const titleEl =
      document.querySelector("h1.ytd-watch-metadata yt-formatted-string") ||
      document.querySelector("h1.style-scope.ytd-video-primary-info-renderer") ||
      document.querySelector("ytd-reel-video-renderer[is-active] h2.title");

    const channelEl =
      document.querySelector("#owner #channel-name a") ||
      document.querySelector("ytd-channel-name a") ||
      document.querySelector("ytd-reel-video-renderer[is-active] #channel-name a");

    const descEl =
      document.querySelector("#description-inline-expander") ||
      document.querySelector("#description yt-formatted-string");

    const rawTitle = (titleEl?.textContent || document.title || "")
      .replace(/\s*-\s*YouTube\s*$/i, "")
      .trim();

    return {
      title: rawTitle,
      channel: (channelEl?.textContent || "").trim(),
      description: (descEl?.textContent || "").trim().slice(0, 600),
      video_url: location.href,
    };
  }

  function safeSendMessage(message) {
    try {
      return new Promise((resolve) => {
        chrome.runtime.sendMessage(message, (resp) => {
          if (chrome.runtime.lastError) {
            resolve({ ok: false, error: chrome.runtime.lastError.message });
          } else {
            resolve(resp || { ok: false });
          }
        });
      });
    } catch (_err) {
      return Promise.resolve({ ok: false });
    }
  }

  async function flushCurrentSession(finalState = null) {
    if (!monitoringEnabled || !tracker.videoId) return;
    const snap = tracker.buildSnapshot(Date.now(), finalState);
    if (!snap || snap.watch_seconds <= 0) return;

    await safeSendMessage({ type: "YTP_EVENT", payload: snap });
    // Reset window so periodic flushes do not double-count activeSeconds
    if (finalState !== "ended") {
      tracker.activeSeconds = 0;
      tracker.startedAt = new Date().toISOString();
      tracker.wallStartMs = Date.now();
    }
    lastFlushAtMs = Date.now();
  }

  async function classifyCurrentVideo() {
    if (!monitoringEnabled || !tracker.videoId) return;
    const meta = readMetadata();
    if (!meta.title || meta.title === "YouTube") return;

    tracker.updateMetadata(meta);
    if (lastClassifiedVideoId === tracker.videoId) return;
    lastClassifiedVideoId = tracker.videoId;

    await safeSendMessage({
      type: "YTP_CLASSIFY",
      payload: {
        video_id: tracker.videoId,
        title: meta.title,
        channel: meta.channel,
        description: meta.description,
        video_url: meta.video_url,
      },
    });
  }

  function attachVideoListeners(videoEl) {
    if (!videoEl || attachedVideoEl === videoEl) return;
    attachedVideoEl = videoEl;

    videoEl.addEventListener("play", () => {
      tracker.setState("playing", videoEl.currentTime);
      classifyCurrentVideo();
    });
    videoEl.addEventListener("playing", () => {
      tracker.setState("playing", videoEl.currentTime);
    });
    videoEl.addEventListener("pause", () => {
      tracker.setState("paused", videoEl.currentTime);
      flushCurrentSession("paused");
    });
    videoEl.addEventListener("waiting", () => {
      tracker.setState("buffering", videoEl.currentTime);
    });
    videoEl.addEventListener("seeking", () => {
      tracker.setSeeking(true, videoEl.currentTime);
    });
    videoEl.addEventListener("seeked", () => {
      tracker.setSeeking(false, videoEl.currentTime);
    });
    videoEl.addEventListener("ended", () => {
      tracker.setState("ended", videoEl.currentTime);
      flushCurrentSession("ended");
    });
    videoEl.addEventListener("timeupdate", () => {
      if (!monitoringEnabled) return;
      tracker.onTimeUpdate(videoEl.currentTime, videoEl.paused);
      if (Date.now() - lastFlushAtMs >= PERIODIC_FLUSH_MS && tracker.activeSeconds >= 10) {
        flushCurrentSession("playing");
      }
    });

    if (!videoEl.paused) {
      tracker.setState("playing", videoEl.currentTime);
    }
  }

  async function handleNavigation() {
    const currentUrl = location.href;
    const videoId = extractVideoId(currentUrl);

    if (videoId === tracker.videoId) {
      const videoEl = document.querySelector("video");
      if (videoEl) attachVideoListeners(videoEl);
      if (videoId) {
        setTimeout(classifyCurrentVideo, 800);
      }
      return;
    }

    // Flush previous video before switching
    if (tracker.videoId) {
      await flushCurrentSession("paused");
    }

    lastClassifiedVideoId = null;
    if (!videoId) {
      tracker.reset();
      return;
    }

    const videoEl = document.querySelector("video");
    const meta = readMetadata();
    tracker.startVideo({
      videoId,
      title: meta.title,
      channel: meta.channel,
      videoUrl: currentUrl,
      videoTime: videoEl ? videoEl.currentTime : 0,
    });
    tracker.setVisibility(!document.hidden, videoEl ? videoEl.currentTime : 0);
    tracker.setFocus(document.hasFocus(), videoEl ? videoEl.currentTime : 0);

    if (videoEl) {
      attachVideoListeners(videoEl);
    }
    // Slight delay lets YouTube SPA finish updating H1 title DOM
    setTimeout(classifyCurrentVideo, 1000);
    setTimeout(classifyCurrentVideo, 2500);
  }

  // Visibility & focus tracking
  document.addEventListener("visibilitychange", () => {
    const videoEl = document.querySelector("video");
    const visible = !document.hidden;
    tracker.setVisibility(visible, videoEl ? videoEl.currentTime : undefined);
    if (!visible) {
      flushCurrentSession("hidden");
    }
  });

  window.addEventListener("blur", () => {
    const videoEl = document.querySelector("video");
    tracker.setFocus(false, videoEl ? videoEl.currentTime : undefined);
  });

  window.addEventListener("focus", () => {
    const videoEl = document.querySelector("video");
    tracker.setFocus(true, videoEl ? videoEl.currentTime : undefined);
  });

  window.addEventListener("beforeunload", () => {
    flushCurrentSession("paused");
  });

  // React to enable/disable toggle immediately
  chrome.storage.local.get({ monitoringEnabled: true }, (data) => {
    monitoringEnabled = Boolean(data.monitoringEnabled);
    if (monitoringEnabled) handleNavigation();
  });

  chrome.storage.onChanged.addListener((changes, areaName) => {
    if (areaName !== "local" || !changes.monitoringEnabled) return;
    const nextEnabled = Boolean(changes.monitoringEnabled.newValue);
    if (!nextEnabled && monitoringEnabled) {
      flushCurrentSession("paused");
      tracker.reset();
      lastClassifiedVideoId = null;
    }
    monitoringEnabled = nextEnabled;
    if (monitoringEnabled) handleNavigation();
  });

  // Expose live playback seconds for popup polling
  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (msg && msg.type === "YTP_GET_ACTIVE_STATE") {
      sendResponse({
        videoId: tracker.videoId,
        activeSeconds: Math.round(tracker.activeSeconds),
        playbackState: tracker.playbackState,
        title: tracker.title,
      });
    }
  });

  // YouTube SPA navigation listeners + lightweight fallback observer
  window.addEventListener("yt-navigate-finish", handleNavigation);
  window.addEventListener("popstate", handleNavigation);
  setInterval(() => {
    if (location.href !== lastUrl) {
      lastUrl = location.href;
      handleNavigation();
    } else if (tracker.videoId && !attachedVideoEl) {
      const v = document.querySelector("video");
      if (v) attachVideoListeners(v);
    }
  }, 1000);
})();
