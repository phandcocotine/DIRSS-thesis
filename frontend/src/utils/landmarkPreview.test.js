import assert from "node:assert/strict";
import { test } from "node:test";
import { getContainedVideoRect } from "./landmarkPreview.js";

test("a widescreen camera leaves 60px above and below a 640x480 preview", () => {
  assert.deepEqual(getContainedVideoRect(640, 480, 1280, 720), {
    left: 0, top: 60, width: 640, height: 360,
  });
});

test("a 4:3 camera is centered horizontally in a widescreen preview", () => {
  assert.deepEqual(getContainedVideoRect(640, 360, 640, 480), {
    left: 80, top: 0, width: 480, height: 360,
  });
});

test("matching aspect ratios use the entire preview at any resolution", () => {
  assert.deepEqual(getContainedVideoRect(320, 240, 1600, 1200), {
    left: 0, top: 0, width: 320, height: 240,
  });
});

test("there is no image box before camera metadata arrives", () => {
  assert.equal(getContainedVideoRect(640, 480, 0, 0), null);
});
