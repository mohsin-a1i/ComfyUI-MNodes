import { onTextCommit } from "./text_input.js";

export function timestamp(seconds) {
    const milliseconds = Math.max(0, Math.round((Number(seconds) || 0) * 1000));
    const hours = Math.floor(milliseconds / 3600000);
    const minutes = Math.floor(milliseconds / 60000) % 60;
    const wholeSeconds = Math.floor(milliseconds / 1000) % 60;
    return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(wholeSeconds).padStart(2, "0")}.${String(milliseconds % 1000).padStart(3, "0")}`;
}

export function parseTimestamp(value) {
    if (typeof value === "number") return Number.isFinite(value) && value >= 0 ? value : undefined;
    const text = String(value).trim();
    if (/^(?:\d+(?:\.\d*)?|\.\d+)(?:e[+-]?\d+)?$/i.test(text)) {
        const seconds = Number(text);
        return Number.isFinite(seconds) ? seconds : undefined;
    }
    if (!/^(?:\d+:){0,2}\d+(?:\.\d+)?$/.test(text)) return undefined;
    const parts = text.split(":").map(Number);
    if (parts.slice(1).some(part => part >= 60)) return undefined;
    const seconds = parts.reduce((total, part) => total * 60 + part, 0);
    return Number.isFinite(seconds) ? seconds : undefined;
}

export function timestampInput(widget, commit) {
    let seconds, display;
    const read = () => widget.value === display ? seconds : parseTimestamp(widget.value);
    const write = value => {
        seconds = value;
        display = timestamp(value);
        widget.value = display;
    };
    onTextCommit(widget, value => {
        if (value === display) return;
        const parsed = parseTimestamp(value);
        if (parsed === undefined) {
            widget.value = display;
            return;
        }
        write(parsed);
        commit(parsed);
    });
    widget.options.onKeydown = event => {
        if (event.key === "Enter" && !event.isComposing) event.currentTarget.blur();
    };
    // The workflow shows a timestamp, while the prompt keeps the exact frame boundary.
    widget.serializeValue = () => read() ?? widget.value;
    write(parseTimestamp(widget.value) ?? 0);
    return {read, write};
}

// first/last are zero-based boundaries; last is exclusive.
export function videoTrim(duration, fps, first, last, changed = "end") {
    const sourceFrames = Math.max(1, Math.round(duration * fps));
    first = Math.max(0, Math.min(sourceFrames - 1, Math.round(first) || 0));
    last = Math.max(1, Math.min(sourceFrames, Math.round(last) || 1));
    if (first >= last) {
        if (changed === "start") first = last - 1;
        else last = first + 1;
    }
    return {fps, sourceFrames, sourceDuration: duration, first, last, frameCount: last - first,
        start: first / fps, lastTime: (last - 1) / fps,
        end: last === sourceFrames ? duration : last / fps, duration: (last - first) / fps};
}

// A boundary edit shows its frame. The next play starts the selected clip.
export function attachTrimPlayback(player, currentTrim, sync) {
    let restart = true, frame;

    function showBoundary(edge = "start") {
        restart = true;
        player.pause();
        const trim = currentTrim();
        if (trim && player.readyState) {
            player.currentTime = edge === "end" ? trim.lastTime : trim.start;
        }
    }

    function stopAtEnd(time) {
        const trim = currentTrim();
        if (trim && !player.paused && !player.seeking && time >= trim.end) showBoundary("end");
    }

    function followFrames() {
        if (frame !== undefined || player.paused || !player.requestVideoFrameCallback) return;
        frame = player.requestVideoFrameCallback((_now, {mediaTime}) => {
            frame = undefined;
            stopAtEnd(mediaTime);
            sync();
            followFrames();
        });
    }

    function onPause() {
        if (player.paused && frame !== undefined) {
            player.cancelVideoFrameCallback(frame);
            frame = undefined;
        }
        sync();
    }

    player.addEventListener("play", () => { sync(); followFrames(); });
    player.addEventListener("pause", onPause);
    player.addEventListener("ended", () => { restart = true; onPause(); });
    player.addEventListener("timeupdate", () => { stopAtEnd(player.currentTime); sync(); });
    player.addEventListener("seeked", sync);

    return {
        showBoundary,
        seek(time) {
            const trim = currentTrim();
            if (!trim || !player.readyState) return;
            restart = false;
            player.currentTime = Math.max(trim.start, Math.min(trim.lastTime, time));
        },
        toggle() {
            if (!player.paused) return player.pause();
            const trim = currentTrim();
            if (!trim || !player.readyState) return;
            if (restart || player.currentTime < trim.start || player.currentTime >= trim.end) {
                player.currentTime = trim.start;
            }
            restart = false;
            return player.play();
        },
    };
}

export function playbackPosition(time, trim) {
    const originalTime = Math.max(0, Math.min(trim.sourceDuration, time));
    const originalFrame = Math.min(trim.sourceFrames - 1, Math.floor(originalTime * trim.fps + 1e-7));
    const elapsed = Math.max(0, Math.min(trim.duration, originalTime - trim.start));
    const frame = Math.max(0, Math.min(trim.frameCount - 1, originalFrame - trim.first));
    return {elapsed, frame, originalTime, originalFrame};
}
