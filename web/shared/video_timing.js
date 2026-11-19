export function timestamp(seconds) {
    const milliseconds = Math.max(0, Math.round((Number(seconds) || 0) * 1000));
    const hours = Math.floor(milliseconds / 3600000);
    const minutes = Math.floor(milliseconds / 60000) % 60;
    const wholeSeconds = Math.floor(milliseconds / 1000) % 60;
    return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(wholeSeconds).padStart(2, "0")}.${String(milliseconds % 1000).padStart(3, "0")}`;
}

export function parseTimestamp(value) {
    const text = String(value).trim();
    if (/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(text)) {
        const seconds = Number(text);
        return Number.isFinite(seconds) ? seconds : undefined;
    }
    if (!/^(?:\d+:){0,2}\d+(?:\.\d+)?$/.test(text)) return undefined;
    const parts = text.split(":").map(Number);
    if (parts.slice(1).some(part => part >= 60)) return undefined;
    const seconds = parts.reduce((total, part) => total * 60 + part, 0);
    return Number.isFinite(seconds) ? seconds : undefined;
}

export function timestampInput(widget) {
    Object.defineProperty(widget, "_displayValue", {configurable: true, get: () => timestamp(widget.value)});
    const onClick = widget.onClick;
    widget.onClick = function (options) {
        const {e, node, canvas} = options;
        const x = e.canvasX - node.pos[0], width = this.width || node.size[0];
        if (x < 40 || x > width - 40) return onClick.call(this, options);
        canvas.prompt("", timestamp(this.value), value => {
            const seconds = parseTimestamp(value);
            if (seconds !== undefined) this.setValue(seconds, options);
        }, e);
    };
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

export function playbackPosition(time, trim) {
    const originalTime = Math.max(0, Math.min(trim.sourceDuration, time));
    const originalFrame = Math.min(trim.sourceFrames - 1, Math.floor(originalTime * trim.fps + 1e-7));
    const elapsed = Math.max(0, Math.min(trim.duration, originalTime - trim.start));
    const frame = Math.max(0, Math.min(trim.frameCount - 1, originalFrame - trim.first));
    return {elapsed, frame, originalTime, originalFrame};
}
