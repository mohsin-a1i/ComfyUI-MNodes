import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { addFramePreviews } from "./shared/frame_previews.js";
import { addPathAutocomplete } from "./shared/path_autocomplete.js";
import { CROP_FIELDS, createCropEditor } from "./shared/crop_selection.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";
import { getResizeGeometry, normalizeResizeWidgets } from "./shared/resize.js";
import { fitPreview, previewHeight } from "./shared/preview_layout.js";
import { timestamp, timestampInput, videoTrim, playbackPosition } from "./shared/video_timing.js";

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
                const sourceWidth = player.videoWidth || info?.width, sourceHeight = player.videoHeight || info?.height;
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
            playback.append(controls, readout);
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
            player.onloadedmetadata = () => { if (trim) player.currentTime = trim.start; fit(); sync(); };
            const observer = new ResizeObserver(fit);
            observer.observe(screen);
            const height = () => info?.width && info?.height ? previewHeight(node.size[0], info.width, info.height) : 220;
            node.addDOMWidget("crop_preview", "video-preview", screen, {serialize: false, getMinHeight: height, getMaxHeight: height});
            node.addDOMWidget("playback", "video-controls", playback, {serialize: false, getMinHeight: () => 84, getMaxHeight: () => 84});
            const updateFrames = addFramePreviews(this);
            function params() {
                return new URLSearchParams({source: String(requestedSource || ""), cookies: String(widgets.cookies_file?.value || "")});
            }
            function loadFrames(indices = [0, 1]) {
                if (!info) return updateFrames([]);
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
            async function identify(value, resetTrim = false) {
                const current = ++revision;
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
                    if (data.playback) player.src = data.playback;
                    if (trim && player.readyState) player.currentTime = trim.start;
                    sync(); loadFrames();
                } catch (error) { if (current === revision) console.warn("Video source:", error); }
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
