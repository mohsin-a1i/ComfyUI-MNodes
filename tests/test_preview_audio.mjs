import assert from "node:assert/strict";
import { attachPreviewAudio } from "../web/shared/preview_audio.js";

class Media extends EventTarget {
    paused = true;
    currentTime = 0;
    duration = 100;
    readyState = 4;
    volume = 1;
    playbackRate = 1;

    getAttribute(name) { return this[name] ?? null; }
    removeAttribute(name) { delete this[name]; }
    load() {}
    pause() { this.paused = true; }
    async play() { this.paused = false; }
    emit(event) { this.dispatchEvent(new Event(event)); }
}

let audio;
globalThis.Audio = class extends Media { constructor() { super(); audio = this; } };

const video = new Media();
const player = attachPreviewAudio(video, message => assert.fail(message));
player.setSource("track.m4a");
video.currentTime = 24;
video.paused = false;
video.emit("playing");
assert.equal(audio.currentTime, 24);
assert.equal(audio.paused, false);

video.seeking = true;
video.emit("seeking");
assert.equal(audio.paused, true);
video.currentTime = 44;
video.seeking = false;
video.emit("seeked");
assert.equal(audio.currentTime, 44);
assert.equal(audio.paused, false);

video.readyState = 2;
video.emit("waiting");
assert.equal(audio.paused, true);
video.readyState = 4;
video.emit("playing");
assert.equal(audio.paused, false);
video.muted = true;
video.emit("volumechange");
assert.equal(audio.paused, true);
video.muted = false;
player.resume();
assert.equal(audio.paused, false);

player.setSource("");
assert.equal(audio.src, undefined);
assert.equal(audio.paused, true);
video.emit("timeupdate");
assert.equal(audio.paused, true);
console.log("Separate preview audio follows playback, seeks, buffering, and mute.");
