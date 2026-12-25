const test = require("node:test");
const assert = require("node:assert/strict");
const {
  extractVideoId,
  PlaybackSessionTracker,
  enqueueOfflineEvent,
} = require("../tracker.js");

test("extractVideoId handles watch, shorts, live, and ignores non-video URLs", () => {
  assert.equal(
    extractVideoId("https://www.youtube.com/watch?v=abc123XYZ&t=42s"),
    "abc123XYZ"
  );
  assert.equal(
    extractVideoId("https://www.youtube.com/shorts/shortId_99"),
    "shortId_99"
  );
  assert.equal(
    extractVideoId("https://www.youtube.com/live/liveStream01?feature=share"),
    "liveStream01"
  );
  assert.equal(extractVideoId("https://www.youtube.com/"), null);
  assert.equal(extractVideoId("https://www.youtube.com/results?search_query=python"), null);
  assert.equal(extractVideoId("https://example.com/watch?v=abc123"), null);
});

test("PlaybackSessionTracker counts only active foreground playback deltas", () => {
  const t = new PlaybackSessionTracker();
  t.startVideo({
    videoId: "vid1",
    title: "FastAPI Tutorial",
    channel: "Dev",
    videoUrl: "https://www.youtube.com/watch?v=vid1",
    nowMs: 1000,
    videoTime: 0,
  });

  t.setState("playing", 0);
  t.onTimeUpdate(1.5, false);
  t.onTimeUpdate(3.0, false);
  assert.equal(t.activeSeconds, 3.0);

  // Paused -> ignored
  t.setState("paused", 3.0);
  t.onTimeUpdate(4.5, true);
  assert.equal(t.activeSeconds, 3.0);

  // Back to playing, then large forward seek (+120s) -> ignored
  t.setState("playing", 4.5);
  t.onTimeUpdate(124.5, false);
  assert.equal(t.activeSeconds, 3.0);

  // Hidden tab -> ignored
  t.setVisibility(false, 124.5);
  t.onTimeUpdate(126.0, false);
  assert.equal(t.activeSeconds, 3.0);

  // Unfocused window -> ignored
  t.setVisibility(true, 126.0);
  t.setFocus(false, 126.0);
  t.onTimeUpdate(127.5, false);
  assert.equal(t.activeSeconds, 3.0);

  // Buffering -> ignored
  t.setFocus(true, 127.5);
  t.setState("buffering", 127.5);
  t.onTimeUpdate(128.5, false);
  assert.equal(t.activeSeconds, 3.0);

  // Resume normal playback -> counted!
  t.setState("playing", 128.5);
  t.onTimeUpdate(130.5, false);
  assert.equal(t.activeSeconds, 5.0);

  const snap = t.buildSnapshot(61000, "ended");
  assert.equal(snap.watch_seconds, 5);
  assert.equal(snap.wall_seconds, 60);
  assert.equal(snap.playback_state, "ended");
});

test("PlaybackSessionTracker ignores time jumps while seeking", () => {
  const t = new PlaybackSessionTracker();
  t.startVideo({ videoId: "v2", videoTime: 10, nowMs: 1000 });
  t.setState("playing", 10);
  t.setSeeking(true, 10);
  t.onTimeUpdate(12, false);
  assert.equal(t.activeSeconds, 0);
  t.setSeeking(false, 12);
  t.onTimeUpdate(13.5, false);
  assert.equal(t.activeSeconds, 1.5);
});

test("enqueueOfflineEvent caps queue size keeping most recent events", () => {
  let q = [];
  for (let i = 1; i <= 5; i++) {
    q = enqueueOfflineEvent(q, { id: i }, 3);
  }
  assert.deepEqual(
    q.map((x) => x.id),
    [3, 4, 5]
  );
});
