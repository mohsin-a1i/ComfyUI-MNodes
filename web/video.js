import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { addFramePreviews } from "./shared/frame_previews.js";
import { addPathAutocomplete } from "./shared/path_autocomplete.js";
import { CROP_FIELDS, createCropEditor } from "./shared/crop_selection.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";
import { getResizeGeometry, normalizeResizeWidgets } from "./shared/resize.js";
import { fitPreview, previewHeight } from "./shared/preview_layout.js";
import { timestamp, timestampInput, videoTrim, playbackPosition } from "./shared/video_timing.js";

function previewLevel(levels, cap) {
    const known = levels.map((level, index) => ({index, height: level.height, bitrate: level.bitrate}))
        .filter(level => level.height > 0);
    const withinCap = known.filter(level => level.height <= cap);
    if (withinCap.length) return withinCap.sort((a, b) => b.height - a.height || b.bitrate - a.bitrate)[0].index;
    if (known.length) return known.sort((a, b) => a.height - b.height || a.bitrate - b.bitrate)[0].index;
    // Some manifests omit resolution. Prefer the lowest bitrate in that case.
    return levels.reduce((best, level, index) => level.bitrate < levels[best].bitrate ? index : best, 0);
}

app.registerExtension({
    name: "MNodes.Video",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MNodesLoadVideo") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            original?.apply(this, arguments);
            const node = this;
            const widgets = Object.fromEntries((node.widgets || []).map(widget => [widget.name, widget]));
            const source = widgets.source;
            if (!source || CROP_FIELDS.some(name => !widgets[name])) return;
            const closeAutocomplete = addPathAutocomplete(source, "video");
            const closeCookieAutocomplete = widgets.cookies_file ? addPathAutocomplete(widgets.cookies_file, "cookies") : () => {};
            const screen = document.createElement("div");
            Object.assign(screen.style, {position: "relative", width: "100%", height: "100%", overflow: "hidden"});
            const player = document.createElement("video");
            player.controls = false;
            player.muted = true;
            player.preload = "metadata";
            player.playsInline = true;
            Object.assign(player.style, {position: "absolute", display: "none"});
            const surface = document.createElement("div");
            Object.assign(surface.style, {position: "absolute", overflow: "hidden", display: "none", zIndex: "1", pointerEvents: "auto"});
            screen.append(player, surface);
            const selection = createCropEditor(surface, widgets, () => {
                updateCropLabel();
                scheduleFrames();
                node.graph?.change();
                node.setDirtyCanvas(true, true);
            });
            function syncCrop() {
                selection.sync();
                updateCropLabel();
            }
            function updateCropLabel() {
                const sourceWidth = info?.width || player.videoWidth, sourceHeight = info?.height || player.videoHeight;
                if (!sourceWidth || !sourceHeight) return selection.setLabel("");
                const current = ++geometryRevision;
                clearTimeout(geometryTimer);
                geometryTimer = setTimeout(async () => {
                    try {
                        const size = await getResizeGeometry("video", sourceWidth, sourceHeight, widgets);
                        if (current !== geometryRevision) return;
                        selection.setLabel(`${size.width} x ${size.height} px`);
                    } catch (error) {
                        if (current === geometryRevision) { selection.setLabel(""); console.warn("Video resolution:", error); }
                    }
                }, 120);
            }
            function fit() {
                const sourceWidth = player.videoWidth || info?.width, sourceHeight = player.videoHeight || info?.height;
                if (!sourceWidth || !sourceHeight || !screen.clientWidth || !screen.clientHeight) return;
                fitPreview(screen, player, surface, sourceWidth, sourceHeight);
                updateCropLabel();
            }
            function setSource(value) {
                surface.style.display = "none";
                player.style.display = "none";
                if (typeof value !== "string" || !value || /^https?:\/\//i.test(value)) {
                    player.removeAttribute("src"); player.load(); return;
                }
                player.src = api.apiURL("/mnodes/media/video?file=" + encodeURIComponent(value));
            }
            let info, trim, revision = 0, timer, geometryRevision = 0, geometryTimer, requestedSource, configuring = false;
            let hls, hlsStarted;
            const pendingFrames = new Set();
            const startWidget = widgets.trim_start, endWidget = widgets.trim_end;
            for (const widget of [startWidget, endWidget]) timestampInput(widget);
            const startFrame = node.addWidget("number", "start_frame", 1, value => changeFrame("start", value),
                {min: 1, step: 10, step2: 1, precision: 0, serialize: false});
            const endFrame = node.addWidget("number", "end_frame", 1, value => changeFrame("end", value),
                {min: 1, step: 10, step2: 1, precision: 0, serialize: false});
            for (const [widget, after] of [[startFrame, startWidget], [endFrame, endWidget]]) {
                widget.serialize = false;
                widget.disabled = true;
                node.widgets.splice(node.widgets.indexOf(widget), 1);
                node.widgets.splice(node.widgets.indexOf(after) + 1, 0, widget);
            }
            const fps = () => widgets.format?.value === "minimax" ? 24 : Number(info?.fps);
            const start = () => Math.max(0, Math.min(info?.duration || 0, Number(startWidget.value) || 0));
            const end = () => Math.max(0, Math.min(info?.duration || 0, Number(endWidget.value) || 0));
            function applyTrim(range) {
                trim = range;
                startWidget.value = range.start;
                endWidget.value = range.end;
                startFrame.value = range.first + 1;
                endFrame.value = range.last;
                startFrame.disabled = endFrame.disabled = false;
                Object.assign(startFrame.options, {min: 1, max: range.last});
                Object.assign(endFrame.options, {min: range.first + 1, max: range.sourceFrames});
                Object.assign(startWidget.options, {min: 0, max: range.lastTime,
                    step: 10 / range.fps, step2: 1 / range.fps, precision: 6});
                Object.assign(endWidget.options, {min: (range.first + 1) / range.fps, max: info.duration,
                    step: 10 / range.fps, step2: 1 / range.fps, precision: 6});
            }
            function constrainTrim(changed) {
                const duration = Number(info?.duration);
                if (!Number.isFinite(duration) || duration <= 0) return;
                const rate = fps();
                applyTrim(videoTrim(duration, rate, start() * rate, end() * rate, changed === startWidget ? "start" : "end"));
            }
            function changeFrame(edge, value) {
                if (!trim || configuring) return;
                applyTrim(videoTrim(info.duration, trim.fps, edge === "start" ? Number(value) - 1 : trim.first,
                    edge === "end" ? Number(value) : trim.last, edge));
                trimChanged(edge);
            }
            const controls = document.createElement("div");
            Object.assign(controls.style, {display: "flex", alignItems: "center", width: "100%", color: "var(--input-text, #ddd)"});
            const play = mediaButton("play", "Play"), sound = mediaButton("muted", "Unmute");
            const timeline = createSeekBar("Video position", time => {
                if (player.readyState && trim) player.currentTime = Math.max(trim.start, Math.min(trim.lastTime, time));
                sync();
            },
                (name, time, immediate) => {
                    if (!info) return;
                    const changed = name === "start_time" ? startWidget : endWidget;
                    changed.value = time;
                    constrainTrim(changed);
                    trimChanged(name === "start_time" ? "start" : "end", immediate);
                });
            controls.append(play, timeline.track, sound);
            const readout = document.createElement("div");
            Object.assign(readout.style, {fontSize: "12px", fontVariantNumeric: "tabular-nums", textAlign: "center",
                color: "var(--input-text, #ddd)", lineHeight: "22px", whiteSpace: "pre", display: "none"});
            const playback = document.createElement("div");
            Object.assign(playback.style, {width: "100%", paddingBottom: "4px"});
            const previewStatus = document.createElement("div");
            previewStatus.setAttribute("role", "status");
            Object.assign(previewStatus.style, {fontSize: "12px", textAlign: "center"});
            playback.append(controls, readout, previewStatus);
            function trimChanged(edge, immediate = false, indices = [edge === "start" ? 0 : 1]) {
                player.pause();
                if (player.readyState && trim) player.currentTime = edge === "start" ? trim.start : trim.lastTime;
                node.graph?.change(); node.setDirtyCanvas(true, true); sync();
                scheduleFrames(immediate ? 0 : 200, indices);
            }
            function sync() {
                timeline.update(player.currentTime || 0, info?.duration || 0, {start: start(), end: end(), seekable: player.readyState >= 1});
                readout.style.display = trim ? "block" : "none";
                if (trim) {
                    const position = playbackPosition(player.currentTime || 0, trim);
                    readout.textContent = `Trimmed  ${timestamp(position.elapsed)} / ${timestamp(trim.duration)}  \u00b7  Frame ${position.frame + 1} / ${trim.frameCount}\n`
                        + `Original  ${timestamp(position.originalTime)} / ${timestamp(trim.sourceDuration)}  \u00b7  Frame ${position.originalFrame + 1} / ${trim.sourceFrames}`;
                }
                play.disabled = sound.disabled = player.readyState < 1;
                setMediaIcon(play, player.paused ? "play" : "pause", player.paused ? "Play" : "Pause");
                setMediaIcon(sound, player.muted ? "muted" : "volume", player.muted ? "Unmute" : "Mute");
            }
            play.onclick = () => {
                if (!player.paused) return player.pause();
                if (player.currentTime < start() || player.currentTime >= end()) player.currentTime = start();
                player.play().catch(error => console.warn("Video playback failed", error));
            };
            sound.onclick = () => { player.muted = !player.muted; sync(); };
            let playbackFrame;
            function followPlayback() {
                if (!player.requestVideoFrameCallback || player.paused) return;
                playbackFrame = player.requestVideoFrameCallback(() => {
                    playbackFrame = undefined;
                    if (info && player.currentTime >= end()) player.pause();
                    sync(); followPlayback();
                });
            }
            player.onplay = () => { sync(); followPlayback(); };
            player.onpause = player.onended = () => {
                if (playbackFrame !== undefined) { player.cancelVideoFrameCallback(playbackFrame); playbackFrame = undefined; }
                sync();
            };
            player.onloadeddata = () => { player.style.display = "block"; fit(); };
            player.ontimeupdate = () => { if (info && player.currentTime >= end()) player.pause(); sync(); };
            player.onseeked = sync;
            player.onloadedmetadata = () => {
                if (!info && hlsStarted && Number.isFinite(player.duration) && player.duration > 0) {
                    const frameRate = hls?.levels[hls.currentLevel]?.frameRate;
                    applySourceInfo({duration: player.duration, width: player.videoWidth, height: player.videoHeight,
                        fps: frameRate || 30, browserOnly: true}, resetBrowserTrim);
                }
                if (trim) player.currentTime = trim.start;
                previewStatus.textContent = info?.browserOnly ? "Preview only. ComfyUI could not inspect this stream." : "";
                fit(); sync();
            };
            const observer = new ResizeObserver(fit);
            observer.observe(screen);
            const height = () => info?.width && info?.height ? previewHeight(node.size[0], info.width, info.height) : 220;
            node.addDOMWidget("crop_preview", "video-preview", screen, {serialize: false, getMinHeight: height, getMaxHeight: height});
            const playbackHeight = () => previewStatus.textContent ? 104 : 84;
            node.addDOMWidget("playback", "video-controls", playback, {serialize: false, getMinHeight: playbackHeight, getMaxHeight: playbackHeight});
            const updateFrames = addFramePreviews(this);
            function params() {
                return new URLSearchParams({source: String(requestedSource || ""), cookies: String(widgets.cookies_file?.value || "")});
            }
            function loadFrames(indices = [0, 1]) {
                if (!info || info.browserOnly) return updateFrames([]);
                const query = params();
                query.set("preview_id", `${api.clientId || ""}:${node.id}`);
                for (const name of ["trim_start", "trim_end", ...CROP_FIELDS, "megapixels", "format"]) {
                    query.set(name, widgets[name]?.value ?? "");
                }
                const urls = [];
                for (const index of indices) {
                    query.set("end", index ? "1" : "0");
                    urls[index] = api.apiURL("/mnodes/media/video-frame?" + query);
                }
                updateFrames(urls);
            }
            function scheduleFrames(delay = 350, indices = [0, 1]) {
                for (const index of indices) pendingFrames.add(index);
                clearTimeout(timer);
                timer = setTimeout(() => {
                    const indices = [...pendingFrames];
                    pendingFrames.clear();
                    loadFrames(indices);
                }, delay);
            }
            function destroyHls() {
                hls?.destroy();
                hls = undefined;
            }
            let resetBrowserTrim = false;
            let sourceInspectionFailed = false;
            function reportPreviewError(message) {
                previewStatus.textContent = message;
                sync();
                node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
                node.setDirtyCanvas(true, true);
            }
            async function streamHls(current, url) {
                if (hlsStarted || !url) return;
                hlsStarted = true;
                try {
                    const { default: Hls } = await import(api.apiURL("/mnodes/media/hls.js"));
                    if (current !== revision) return;
                    if (Hls.isSupported()) {
                        hls = new Hls({autoStartLoad: false, maxBufferLength: 15, backBufferLength: 15});
                        hls.once(Hls.Events.MANIFEST_PARSED, (_event, {levels}) => {
                            if (current !== revision || !levels.length) return;
                            const cap = info?.preview_max_height ?? 720;
                            const rendition = levels.findIndex(level => level.url === info?.hls_rendition);
                            const level = rendition >= 0 ? rendition : previewLevel(levels, cap);
                            hls.startLevel = level;
                            hls.loadLevel = level;
                            hls.startLoad();
                        });
                        hls.on(Hls.Events.ERROR, (_event, details) => {
                            if (!details.fatal || current !== revision) return;
                            console.warn("HLS preview failed:", details.details, details.response?.code);
                            destroyHls();
                            reportPreviewError(sourceInspectionFailed
                                ? "The video host denied access; browser playback also failed."
                                : "The browser could not load the HLS stream.");
                        });
                        hls.loadSource(url);
                        hls.attachMedia(player);
                    } else if (player.canPlayType("application/vnd.apple.mpegurl")) {
                        player.src = url;
                    } else {
                        reportPreviewError("HLS playback is unavailable in this browser.");
                    }
                } catch (error) {
                    if (current === revision) {
                        console.warn("HLS preview:", error);
                        reportPreviewError("Could not start the HLS player.");
                    }
                }
            }
            player.addEventListener("error", () => {
                if (info?.playback && info.hls && player.src === info.playback && !hlsStarted) {
                    streamHls(revision, info.hls);
                } else if (player.getAttribute("src") && !hls) {
                    reportPreviewError(sourceInspectionFailed
                        ? "The video host denied access; browser playback also failed."
                        : "The browser could not play this video.");
                }
            });
            function applySourceInfo(data, resetTrim) {
                info = data;
                const minimum = node.computeSize();
                node.setSize([node.size[0], Math.max(node.size[1], minimum[1])]);
                const duration = Number(data.duration);
                if (Number.isFinite(duration) && duration > 0) {
                    const previousStart = Number(startWidget.value), previousEnd = Number(endWidget.value);
                    if (resetTrim || (previousStart > duration && previousEnd > duration)) {
                        startWidget.value = 0;
                        endWidget.value = duration;
                    } else {
                        startWidget.value = Math.max(0, Math.min(duration, Number.isFinite(previousStart) ? previousStart : 0));
                        endWidget.value = Math.max(0, Math.min(duration, Number.isFinite(previousEnd) ? previousEnd : duration));
                    }
                    constrainTrim();
                    if (startWidget.value !== previousStart || endWidget.value !== previousEnd) {
                        node.graph?.change();
                        node.setDirtyCanvas(true, true);
                    }
                }
                fit();
            }
            async function identify(value, resetTrim = false) {
                const current = ++revision;
                destroyHls();
                hlsStarted = false;
                resetBrowserTrim = resetTrim;
                sourceInspectionFailed = false;
                previewStatus.textContent = "";
                clearTimeout(timer); pendingFrames.clear();
                geometryRevision++; clearTimeout(geometryTimer);
                requestedSource = value;
                info = trim = undefined;
                startFrame.disabled = endFrame.disabled = true;
                selection.setLabel(""); updateFrames([]); setSource(value); sync();
                if (typeof value !== "string" || !value) return;
                try {
                    const response = await api.fetchApi("/mnodes/media/video-info?" + params());
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.error || "Could not inspect video.");
                    if (current !== revision) return;
                    applySourceInfo(data, resetTrim);
                    if (data.playback) player.src = data.playback;
                    else if (data.hls) streamHls(current, data.hls);
                    else if (/^https?:\/\//i.test(value)) reportPreviewError("No browser-playable stream was found.");
                    if (trim && player.readyState) player.currentTime = trim.start;
                    sync(); loadFrames();
                } catch (error) {
                    if (current !== revision) return;
                    console.warn("Video source:", error);
                    sourceInspectionFailed = /\b(?:401|403)\b/.test(error.message);
                    if (/^https?:\/\/[^?#]+\.m3u8(?:[?#]|$)/i.test(value)) {
                        streamHls(current, value);
                    } else {
                        reportPreviewError(sourceInspectionFailed ? "The video host denied access." : "Could not inspect the video source.");
                    }
                }
            }
            const callback = source.callback;
            source.callback = function (value) {
                callback?.apply(this, arguments);
                identify(value, !configuring && value !== requestedSource);
            };
            const cookieCallback = widgets.cookies_file.callback;
            widgets.cookies_file.callback = function () {
                cookieCallback?.apply(this, arguments);
                if (!configuring && /^https?:\/\//i.test(String(source.value || ""))) identify(source.value);
            };
            for (const widget of [startWidget, endWidget]) {
                const previous = widget.callback;
                widget.callback = function () {
                    previous?.apply(this, arguments);
                    if (configuring) return;
                    constrainTrim(widget);
                    trimChanged(widget === startWidget ? "start" : "end");
                };
            }
            for (const widget of [widgets.megapixels, widgets.format].filter(Boolean)) {
                const previous = widget.callback;
                widget.callback = function () {
                    previous?.apply(this, arguments);
                    if (!configuring) {
                        updateCropLabel();
                        if (widget === widgets.format && info) { constrainTrim(); trimChanged("start", false, [0, 1]); }
                        else scheduleFrames();
                    }
                };
            }
            const onExecuted = this.onExecuted;
            this.onExecuted = function (message) {
                onExecuted?.apply(this, arguments);
                if (!source.value && message.mn_source?.[0]) identify(message.mn_source[0]);
            };
            const onConfigure = node.onConfigure;
            node.onConfigure = function () {
                configuring = true;
                try { onConfigure?.apply(this, arguments); } finally { configuring = false; }
                normalizeResizeWidgets(widgets);
                if (Number(startWidget.value) > Number(endWidget.value)) {
                    [startWidget.value, endWidget.value] = [Number(endWidget.value), Number(startWidget.value)];
                }
                if (typeof widgets.cookies_file.value !== "string") widgets.cookies_file.value = "";
                syncCrop(); identify(source.value);
            };
            const onRemoved = node.onRemoved;
            node.onRemoved = function () {
                revision++; geometryRevision++;
                destroyHls();
                clearTimeout(timer); clearTimeout(geometryTimer); updateFrames([]);
                observer.disconnect(); closeAutocomplete(); closeCookieAutocomplete();
                player.pause(); player.removeAttribute("src"); player.load();
                onRemoved?.apply(this, arguments);
            };
            syncCrop();
            identify(source.value);
            node.setSize([Math.max(node.size[0], 420), Math.max(node.size[1], 500)]);
        };
    },
});
