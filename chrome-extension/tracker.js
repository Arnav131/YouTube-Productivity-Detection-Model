/**
 * Pure playback-delta & URL/queue helpers shared by content.js and Node unit tests.
 * No DOM or chrome.* globals required for core functions.
 */
(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.YtProductivityTracker = api;
  }
})(typeof globalThis !== "undefined" ? globalThis : this, function () {
  "use strict";

  const MAX_STEP_DELTA_SECONDS = 5.0; // Jumps larger than this are treated as seeks/skips
  const MAX_QUEUE_SIZE = 200;

  function extractVideoId(urlString) {
    if (!urlString || typeof urlString !== "string") return null;
    try {
      const url = new URL(urlString);
      const host = url.hostname.toLowerCase();
      if (!host.includes("youtube.com")) return null;

      if (url.pathname === "/watch") {
        const v = url.searchParams.get("v");
        return v && v.trim() ? v.trim() : null;
      }
      const shortsMatch = url.pathname.match(/^\/shorts\/([A-Za-z0-9_-]{6,})/);
      if (shortsMatch) return shortsMatch[1];

      const liveMatch = url.pathname.match(/^\/live\/([A-Za-z0-9_-]{6,})/);
      if (liveMatch) return liveMatch[1];

      return null;
    } catch (_err) {
      return null;
    }
  }

  class PlaybackSessionTracker {
    constructor(options = {}) {
      this.maxStepDelta = options.maxStepDeltaSeconds ?? MAX_STEP_DELTA_SECONDS;
      this.reset();
    }

    reset() {
      this.videoId = null;
      this.sessionId = null;
      this.title = "";
      this.channel = "";
      this.videoUrl = "";
      this.startedAt = null;
      this.activeSeconds = 0;
      this.wallStartMs = null;
      this.lastVideoTime = null;
      this.playbackState = "paused";
      this.isVisible = true;
      this.isFocused = true;
      this.isSeeking = false;
      this.isBuffering = false;
    }

    startVideo({ videoId, title = "", channel = "", videoUrl = "", nowMs = Date.now(), videoTime = 0 }) {
      this.reset();
      this.videoId = videoId;
      this.sessionId = `yt_${videoId}_${nowMs}`;
      this.title = title;
      this.channel = channel;
      this.videoUrl = videoUrl;
      this.startedAt = new Date(nowMs).toISOString();
      this.wallStartMs = nowMs;
      this.lastVideoTime = Number.isFinite(videoTime) ? videoTime : 0;
    }

    updateMetadata({ title, channel, videoUrl }) {
      if (title) this.title = title;
      if (channel) this.channel = channel;
      if (videoUrl) this.videoUrl = videoUrl;
    }

    setState(state, videoTime) {
      this.playbackState = state;
      if (state === "buffering") this.isBuffering = true;
      if (state === "playing") this.isBuffering = false;
      if (Number.isFinite(videoTime)) {
        this.lastVideoTime = videoTime;
      }
    }

    setVisibility(isVisible, videoTime) {
      this.isVisible = Boolean(isVisible);
      if (Number.isFinite(videoTime)) this.lastVideoTime = videoTime;
    }

    setFocus(isFocused, videoTime) {
      this.isFocused = Boolean(isFocused);
      if (Number.isFinite(videoTime)) this.lastVideoTime = videoTime;
    }

    setSeeking(isSeeking, videoTime) {
      this.isSeeking = Boolean(isSeeking);
      if (Number.isFinite(videoTime)) this.lastVideoTime = videoTime;
    }

    /**
     * Advance active playback seconds using media currentTime deltas.
     * Ignores pauses, buffering, seeks, hidden tabs, unfocused windows, and big jumps.
     */
    onTimeUpdate(currentTime, isPaused) {
      if (!this.videoId || !Number.isFinite(currentTime)) return 0;

      if (this.lastVideoTime === null) {
        this.lastVideoTime = currentTime;
        return 0;
      }

      const delta = currentTime - this.lastVideoTime;
      this.lastVideoTime = currentTime;

      const canCount =
        !isPaused &&
        this.playbackState === "playing" &&
        this.isVisible &&
        this.isFocused &&
        !this.isSeeking &&
        !this.isBuffering &&
        delta > 0 &&
        delta <= this.maxStepDelta;

      if (canCount) {
        this.activeSeconds += delta;
        return delta;
      }
      return 0;
    }

    buildSnapshot(nowMs = Date.now(), finalState = null) {
      if (!this.videoId) return null;
      const wallSeconds =
        this.wallStartMs !== null ? Math.max(0, Math.round((nowMs - this.wallStartMs) / 1000)) : 0;
      const rawState = finalState || (this.isVisible ? this.playbackState : "hidden");
      const allowedState = ["playing", "paused", "ended", "hidden", "buffering"].includes(rawState)
        ? rawState
        : "paused";
      return {
        video_id: this.videoId,
        session_id: this.sessionId,
        title: this.title || "Untitled YouTube Video",
        channel: this.channel || "",
        video_url: this.videoUrl || "",
        watch_seconds: Math.max(0, Math.round(this.activeSeconds)),
        wall_seconds: wallSeconds,
        playback_state: allowedState,
        started_at: this.startedAt,
        ended_at: new Date(nowMs).toISOString(),
      };
    }
  }

  function enqueueOfflineEvent(queue, event, maxSize = MAX_QUEUE_SIZE) {
    const next = Array.isArray(queue) ? queue.slice() : [];
    next.push(event);
    if (next.length > maxSize) {
      return next.slice(next.length - maxSize);
    }
    return next;
  }

  return {
    MAX_STEP_DELTA_SECONDS,
    MAX_QUEUE_SIZE,
    extractVideoId,
    PlaybackSessionTracker,
    enqueueOfflineEvent,
  };
});
