import assert from "node:assert/strict";
import {timestamp, parseTimestamp, timestampInput, videoTrim, playbackPosition} from "../web/shared/video_timing.js";

assert.equal(timestamp(3661.042), "01:01:01.042");
assert.equal(timestamp(59.9996), "00:01:00.000");
for (const [input, expected] of [["34:33", 2073], ["1:34:33", 5673], ["01:02:03.125", 3723.125], ["02:03.125", 123.125], ["3.125", 3.125], [".5", .5]]) {
    assert.equal(parseTimestamp(input), expected);
}
for (const input of ["1:60", "1:60:00", "-1", "", "bad", "00::01"]) assert.equal(parseTimestamp(input), undefined);
let arrowClicks = 0, promptLabel, promptValue, submitTime;
const nativeWidget = {value: 1.5, onClick() { arrowClicks++; }, setValue(value) { this.value = value; }};
timestampInput(nativeWidget);
const clickOptions = {e: {canvasX: 200}, node: {pos: [0, 0], size: [420, 500]},
    canvas: {prompt: (label, initial, callback) => { promptLabel = label; promptValue = initial; submitTime = callback; }}};
nativeWidget.onClick(clickOptions);
assert.equal(promptValue, "00:00:01.500");
assert.equal(promptLabel, "");
submitTime("34:33"); assert.equal(nativeWidget.value, 2073);
submitTime("1:34:33"); assert.equal(nativeWidget.value, 5673);
submitTime("01:02.125"); assert.equal(nativeWidget.value, 62.125);
submitTime("invalid"); assert.equal(nativeWidget.value, 62.125);
nativeWidget.onClick({...clickOptions, e: {canvasX: 20}});
assert.equal(arrowClicks, 1, "Arrow clicks continue through the native widget handler");
const range = videoTrim(10, 24, 24, 72);
assert.equal(range.start, 1);
assert.equal(range.end, 3);
assert.equal(range.frameCount, 48);
assert.deepEqual(playbackPosition(1, range), {elapsed: 0, frame: 0, originalTime: 1, originalFrame: 24});
assert.deepEqual(playbackPosition(2, range), {elapsed: 1, frame: 24, originalTime: 2, originalFrame: 48});
assert.deepEqual(playbackPosition(3.1, range), {elapsed: 2, frame: 47, originalTime: 3.1, originalFrame: 74});
for (const fps of [24, 30, 60, 30000 / 1001]) {
    for (let first = 0; first < 30; first++) {
        const trim = videoTrim(5, fps, first, first + 25);
        const restored = videoTrim(5, fps, trim.start * fps, trim.end * fps);
        assert.equal(restored.first, first);
        assert.equal(restored.last, first + 25);
        assert.equal(playbackPosition(trim.start + 24 / fps, trim).frame, 24);
    }
}
assert.equal(videoTrim(10, 24, 100, 50, "start").first, 49);
assert.equal(videoTrim(10, 24, 100, 50, "end").last, 101);
assert.equal(videoTrim(10.01, 24, 0, 10000).end, 10.01, "Full-range trims retain the actual source endpoint");

console.log("Timestamp parsing and frame timing passed.");
