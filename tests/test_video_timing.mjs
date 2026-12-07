import assert from "node:assert/strict";
import {attachTrimPlayback, timestamp, parseTimestamp, timestampInput, videoTrim, playbackPosition} from "../web/shared/video_timing.js";

assert.equal(timestamp(3661.042), "01:01:01.042");
assert.equal(timestamp(59.9996), "00:01:00.000");
for (const [input, expected] of [["34:33", 2073], ["1:34:33", 5673], ["01:02:03.125", 3723.125], ["02:03.125", 123.125], ["3.125", 3.125], [".5", .5]]) {
    assert.equal(parseTimestamp(input), expected);
}
for (const input of ["1:60", "1:60:00", "-1", "", "bad", "00::01"]) assert.equal(parseTimestamp(input), undefined);
const commits = [];
const nativeWidget = {value: 1.5, options: {}};
const editor = timestampInput(nativeWidget, value => commits.push(value));
assert.equal(nativeWidget.value, "00:00:01.500");
nativeWidget.options.onFocus();
nativeWidget.value = "34:";
nativeWidget.callback(nativeWidget.value);
assert.equal(nativeWidget.value, "34:", "Typing an unfinished timestamp leaves the text intact");
nativeWidget.value = "34:33";
nativeWidget.callback(nativeWidget.value);
assert.deepEqual(commits, []);
nativeWidget.options.onChange({currentTarget: nativeWidget});
nativeWidget.options.onBlur();
assert.equal(nativeWidget.value, "00:34:33.000");
assert.deepEqual(commits, [2073]);
nativeWidget.value = "1:34:33";
nativeWidget.callback(nativeWidget.value);
assert.equal(nativeWidget.value, "01:34:33.000");
assert.deepEqual(commits, [2073, 5673], "Classic prompt still commits through the native callback");
nativeWidget.callback("invalid");
assert.equal(nativeWidget.value, "01:34:33.000");
editor.write(1 / 24);
assert.equal(nativeWidget.value, "00:00:00.042");
assert.equal(nativeWidget.serializeValue(), 1 / 24);
nativeWidget.value = "00:00:02.125";
assert.equal(editor.read(), 2.125, "A timestamp saved in a workflow can be read on configure");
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

class Player extends EventTarget {
    readyState = 1;
    currentTime = 0;
    paused = true;
    seeking = false;

    play() {
        this.paused = false;
        this.dispatchEvent(new Event("play"));
        return Promise.resolve();
    }

    pause() {
        if (this.paused) return;
        this.paused = true;
        this.dispatchEvent(new Event("pause"));
    }

    requestVideoFrameCallback(callback) {
        this.frame = callback;
        return 1;
    }

    cancelVideoFrameCallback() { this.frame = undefined; }

    present(mediaTime) {
        const frame = this.frame;
        this.frame = undefined;
        frame(0, {mediaTime});
    }
}

const player = new Player();
const longClip = videoTrim(6191, 24, 5569 * 24, 5580 * 24);
const playback = attachTrimPlayback(player, () => longClip, () => {});
playback.showBoundary("end");
assert.equal(player.currentTime, longClip.lastTime, "Editing the end still shows its frame");
await playback.toggle();
assert.equal(player.currentTime, 5569, "Play after editing the end starts at the trim start");

playback.seek(5572);
playback.toggle();
await playback.toggle();
assert.equal(player.currentTime, 5572, "Pause and resume preserve a manual seek inside the trim");

player.seeking = true;
player.present(5580);
assert.equal(player.paused, false, "A stale end frame during a seek cannot stop playback");
player.seeking = false;
player.present(5580);
assert.equal(player.paused, true, "A presented frame at the exclusive end stops playback");
assert.equal(player.currentTime, longClip.lastTime);
await playback.toggle();
assert.equal(player.currentTime, 5569, "Replay after the trim ends starts the full selection");

player.currentTime = 5580.25;
player.dispatchEvent(new Event("timeupdate"));
assert.equal(player.paused, true, "The media clock still stops playback when no frame callback arrives");
assert.equal(player.currentTime, longClip.lastTime);

const audio = new Player();
audio.requestVideoFrameCallback = undefined;
const audioTrim = attachTrimPlayback(audio, () => ({start: 1.25, end: 2.5, lastTime: 2.5}), () => {});
audioTrim.showBoundary("end");
await audioTrim.toggle();
assert.equal(audio.currentTime, 1.25);
audio.currentTime = 2.6;
audio.dispatchEvent(new Event("timeupdate"));
assert.equal(audio.paused, true);
assert.equal(audio.currentTime, 2.5);

console.log("Timestamp parsing, frame timing, and trimmed playback passed.");
