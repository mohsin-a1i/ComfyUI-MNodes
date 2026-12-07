import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { addFramePreviews } from "./shared/frame_previews.js";
import { addPathAutocomplete } from "./shared/path_autocomplete.js";
import { CROP_FIELDS, createCropEditor } from "./shared/crop_selection.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";
import { getResizeGeometry, normalizeResizeWidgets, resizeParams } from "./shared/resize.js";
import { addPreviewWidget, createPreviewPanel, createPreviewViewport, fitPreview } from "./shared/preview_layout.js";
import { attachPreviewAudio } from "./shared/preview_audio.js";
import { attachTrimPlayback, playbackPosition, timestamp, timestampInput, videoTrim } from "./shared/video_timing.js";

const AUTO_SOURCE = "auto";

async function fetchFrame(path) {
    const response = await api.fetchApi(path);
    if (!response.ok) {
        const data = await response.json().catch(() => null);
        throw new Error(data?.error || "Could not load the video frame.");
    }
    return response.blob();
}

function outputSourceWidget(widget) {
    if (!widget) return null;
    function show(visible) {
        widget.hidden = !visible;
    }
    return {
        show,
        update(sources) {
            const labels = new Map([[AUTO_SOURCE, "Auto"], ...sources.map(({id, label}) => [id, label])]);
            widget.options.values = [...labels.keys()];
            widget.options.getOptionLabel = value => labels.get(value) ?? value;
            if (!labels.has(widget.value)) widget.value = AUTO_SOURCE;
            show(sources.length > 1);
        },
    };
}

function previewLevel(levels, cap) {
    const indexed = levels.map((level, index) => ({index, height: level.height, bitrate: level.bitrate,
        audio: Boolean(level.audioCodec || level.audioGroups?.length)}));
    const audible = indexed.filter(level => level.audio);
    const candidates = audible.length ? audible : indexed;
    const known = candidates
        .filter(level => level.height > 0);
    const withinCap = known.filter(level => level.height <= cap);
    if (withinCap.length) return withinCap.sort((a, b) => b.height - a.height || b.bitrate - a.bitrate)[0].index;
    if (known.length) return known.sort((a, b) => a.height - b.height || a.bitrate - b.bitrate)[0].index;
    // Some manifests omit resolution. Prefer the lowest bitrate in that case.
    return candidates.reduce((best, level) => level.bitrate < best.bitrate ? level : best).index;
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
            const outputVideo = outputSourceWidget(widgets.video_source);
            const outputAudio = outputSourceWidget(widgets.audio_source);
            outputVideo?.update([]);
            outputAudio?.update([]);
            const panel = createPreviewPanel();
            const screen = createPreviewViewport();
            const player = document.createElement("video");
            player.controls = false;
            player.preload = "metadata";
            player.playsInline = true;
            const previewAudio = attachPreviewAudio(player, previewAudioFailed);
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
                if (/^https?:\/\//i.test(requestedSource || "") && !streamReady) return;
                const sourceWidth = player.videoWidth || info?.width, sourceHeight = player.videoHeight || info?.height;
                fitPreview(screen, player, surface, sourceWidth, sourceHeight);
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
            let hls, hlsStarted, directStarted, trackRevision = 0, streamReady = false;
            const pendingFrames = new Set();
            const startWidget = widgets.trim_start, endWidget = widgets.trim_end;
            const startTime = timestampInput(startWidget, value => changeTime("start", value));
            const endTime = timestampInput(endWidget, value => changeTime("end", value));
            const startFrame = node.addWidget("number", "start_frame", 1, value => changeFrame("start", Number(value) - 1),
                {min: 1, step: 10, step2: 1, precision: 0, serialize: false});
            const endFrame = node.addWidget("number", "end_frame", 1, value => changeFrame("end", Number(value)),
                {min: 1, step: 10, step2: 1, precision: 0, serialize: false});
            for (const [widget, after] of [[startFrame, startWidget], [endFrame, endWidget]]) {
                widget.serialize = false;
                widget.disabled = true;
                node.widgets.splice(node.widgets.indexOf(widget), 1);
                node.widgets.splice(node.widgets.indexOf(after) + 1, 0, widget);
            }
            const fps = () => widgets.format?.value === "minimax" ? 24 : Number(info?.fps);
            const start = () => trim?.start ?? 0;
            const end = () => trim?.end ?? 0;
            function applyTrim(range) {
                trim = range;
                startTime.write(range.start);
                endTime.write(range.end);
                startFrame.value = range.first + 1;
                endFrame.value = range.last;
                startFrame.disabled = endFrame.disabled = false;
                Object.assign(startFrame.options, {min: 1, max: range.last});
                Object.assign(endFrame.options, {min: range.first + 1, max: range.sourceFrames});
            }
            function changeFrame(edge, value, immediate) {
                if (!trim || configuring) return;
                applyTrim(videoTrim(info.duration, trim.fps, edge === "start" ? value : trim.first,
                    edge === "end" ? value : trim.last, edge));
                trimChanged(edge, immediate);
            }
            function changeTime(edge, seconds, immediate) {
                if (trim) changeFrame(edge, seconds * trim.fps, immediate);
            }
            const controls = document.createElement("div");
            Object.assign(controls.style, {display: "flex", alignItems: "center", width: "100%", color: "var(--input-text, #ddd)"});
            const play = mediaButton("play", "Play"), sound = mediaButton("volume", "Mute");
            const trimPlayback = attachTrimPlayback(player, () => trim, sync);
            const timeline = createSeekBar("Video position", time => {
                trimPlayback.seek(time);
                sync();
            },
                (name, time, immediate) => changeTime(name === "start_time" ? "start" : "end", time, immediate));
            controls.append(play, timeline.track, sound);
            const readout = document.createElement("div");
            Object.assign(readout.style, {fontSize: "12px", fontVariantNumeric: "tabular-nums", textAlign: "center",
                color: "var(--input-text, #ddd)", lineHeight: "22px", whiteSpace: "pre-wrap", display: "none"});
            const playback = document.createElement("div");
            playback.style.cssText = "flex:none;max-height:100%;overflow:auto;width:100%;padding-bottom:4px";
            const previewStatus = document.createElement("div");
            previewStatus.setAttribute("role", "status");
            Object.assign(previewStatus.style, {fontSize: "12px", textAlign: "center"});
            playback.append(controls, readout, previewStatus);
            function trimChanged(edge, immediate = false, indices = [edge === "start" ? 0 : 1]) {
                trimPlayback.showBoundary(edge);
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
                sound.disabled = player.readyState < 1;
                play.disabled = !trim || sound.disabled;
                setMediaIcon(play, player.paused ? "play" : "pause", player.paused ? "Play" : "Pause");
                setMediaIcon(sound, player.muted ? "muted" : "volume", player.muted ? "Unmute" : "Mute");
            }
            play.onclick = () => {
                const playing = trimPlayback.toggle();
                if (playing) {
                    playing.catch(error => console.warn("Video playback failed", error));
                    previewAudio.resume();
                }
            };
            sound.onclick = () => { player.muted = !player.muted; previewAudio.resume(); sync(); };
            player.onloadeddata = () => {
                streamReady = true;
                player.style.display = "block";
                fit(); loadFrames();
            };
            player.onresize = fit;
            player.onloadedmetadata = () => {
                if (!info && hlsStarted && Number.isFinite(player.duration) && player.duration > 0) {
                    const frameRate = hls?.levels[hls.currentLevel]?.frameRate;
                    applySourceInfo({duration: player.duration, width: player.videoWidth, height: player.videoHeight,
                        fps: frameRate || 30, browserOnly: true}, resetBrowserTrim);
                }
                trimPlayback.showBoundary();
                if (info?.browserOnly) previewStatus.textContent = "Preview only. ComfyUI could not inspect this stream.";
                else if (info?.playback_has_audio === false && player.src === info.playback && info.has_audio !== false) {
                    previewStatus.textContent = "This preview has no playable audio track.";
                }
                fit(); updateCropLabel(); sync();
            };
            const observer = new ResizeObserver(fit);
            observer.observe(screen);
            panel.append(screen, playback);
            addPreviewWidget(node, "crop_preview", "video-preview", panel);
            const updateFrames = addFramePreviews(panel);
            const getExtraMenuOptions = node.getExtraMenuOptions;
            const canRequestFrame = () => Boolean(trim && !info.browserOnly);
            node.getExtraMenuOptions = function (canvas, options) {
                const extra = getExtraMenuOptions?.apply(this, arguments);
                for (const [index, label] of ["Copy First Frame", "Copy Last Frame"].entries()) {
                    options.splice(index, 0, {
                        content: label,
                        disabled: !canRequestFrame(),
                        async callback() {
                            if (!canRequestFrame()) return;
                            try {
                                if (!navigator.clipboard?.write || typeof ClipboardItem !== "function") {
                                    throw new Error(window.isSecureContext
                                        ? "This browser does not support copying images to the clipboard."
                                        : "Open ComfyUI on localhost or over HTTPS to copy images.");
                                }
                                // Start the clipboard write during the menu click, while the PNG loads.
                                const png = fetchFrame(framePath(index, true));
                                await Promise.all([png, navigator.clipboard.write([new ClipboardItem({"image/png": png})])]);
                            } catch (error) {
                                console.warn("Video frame clipboard:", error);
                                app.extensionManager.toast.add({severity: "error", summary: "Could not copy video frame",
                                    detail: error.message});
                            }
                        },
                    });
                }
                return extra;
            };
            function params(videoSource = widgets.video_source?.value) {
                const query = new URLSearchParams({source: String(requestedSource || ""), cookies: String(widgets.cookies_file?.value || "")});
                if (videoSource && videoSource !== AUTO_SOURCE) query.set("video_source", videoSource);
                return query;
            }
            async function inspectVideo(videoSource) {
                const response = await api.fetchApi("/mnodes/media/video-info?" + params(videoSource));
                const data = await response.json();
                if (!response.ok) throw new Error(data.error || "Could not inspect video.");
                for (const name of ["playback", "playback_audio", "hls", "hls_rendition"]) {
                    const url = data[name];
                    if (url?.startsWith("/")) data[name] = new URL(api.apiURL(url), location.href).href;
                }
                return data;
            }
            function updateOutputSources(data) {
                outputVideo?.update(data?.video_sources || []);
                outputAudio?.update(data?.audio_sources || []);
                node.setDirtyCanvas(true, true);
            }
            async function changeOutputVideo() {
                if (!info || info.browserOnly || configuring) return;
                const current = revision, track = ++trackRevision;
                clearTimeout(timer); pendingFrames.clear();
                geometryRevision++; clearTimeout(geometryTimer);
                selection.setLabel(""); updateFrames([]);
                try {
                    const data = await inspectVideo(widgets.video_source.value);
                    if (current !== revision || track !== trackRevision) return;
                    applySourceInfo(data, false);
                    sync(); loadFrames();
                } catch (error) {
                    if (current === revision && track === trackRevision) console.warn("Output video source:", error);
                }
            }
            function framePath(index, copy = false) {
                const query = resizeParams(widgets, params());
                query.set("preview_id", `${api.clientId || ""}:${node.id}${copy ? ":copy" : ""}`);
                query.set("trim_start", trim.start);
                query.set("trim_end", trim.end);
                query.set("end", index ? "1" : "0");
                return "/mnodes/media/video-frame?" + query;
            }
            function loadFrames(indices = [0, 1]) {
                if (!canRequestFrame() || (/^https?:\/\//i.test(requestedSource || "") && !streamReady)) return updateFrames([]);
                const urls = [];
                for (const index of indices) urls[index] = api.apiURL(framePath(index));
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
                node.setDirtyCanvas(true, true);
            }
            function hideStream() {
                streamReady = false;
                player.style.display = "none";
                surface.style.display = "none";
                updateFrames([]);
            }
            function previewAudioFailed(message) {
                if (info?.hls_has_audio && !hlsStarted) streamHls(revision, info.hls);
                else reportPreviewError(message);
            }
            function startDirect() {
                if (directStarted || !info?.playback) return false;
                hideStream();
                directStarted = true;
                destroyHls();
                previewStatus.textContent = info.has_audio === false ? "This source has no audio track." : "";
                previewAudio.setSource(info.playback_audio || "");
                player.src = info.playback;
                return true;
            }
            async function streamHls(current, url) {
                if (hlsStarted || !url) return;
                hideStream();
                hlsStarted = true;
                previewStatus.textContent = "";
                previewAudio.setSource("");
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
                            hls.startLoad(trim?.start ?? -1);
                        });
                        hls.on(Hls.Events.ERROR, (_event, details) => {
                            if (!details.fatal || current !== revision) return;
                            hideStream();
                            console.warn("HLS preview failed:", details.details, details.response?.code);
                            destroyHls();
                            if (startDirect()) return;
                            reportPreviewError(sourceInspectionFailed
                                ? "The video host denied access; browser playback also failed."
                                : "The browser could not load the HLS stream.");
                        });
                        hls.loadSource(url);
                        hls.attachMedia(player);
                    } else if (player.canPlayType("application/vnd.apple.mpegurl")) {
                        player.src = url;
                    } else if (!startDirect()) {
                        reportPreviewError("HLS playback is unavailable in this browser.");
                    }
                } catch (error) {
                    if (current === revision) {
                        console.warn("HLS preview:", error);
                        if (!startDirect()) reportPreviewError("Could not start the HLS player.");
                    }
                }
            }
            player.addEventListener("error", () => {
                hideStream();
                if (info?.playback && info.hls && player.src === info.playback && !hlsStarted) {
                    streamHls(revision, info.hls);
                } else if (hlsStarted && !hls && startDirect()) {
                    return;
                } else if (player.getAttribute("src") && !hls) {
                    reportPreviewError(sourceInspectionFailed
                        ? "The video host denied access; browser playback also failed."
                        : "The browser could not play this video.");
                }
            });
            function applySourceInfo(data, resetTrim) {
                info = data;
                if (data.has_audio === false) previewStatus.textContent = "This source has no audio track.";
                const duration = Number(data.duration);
                if (Number.isFinite(duration) && duration > 0) {
                    const previousStart = startTime.read() ?? 0, previousEnd = endTime.read() ?? duration;
                    const reset = resetTrim || (previousStart > duration && previousEnd > duration);
                    const rate = fps();
                    applyTrim(videoTrim(duration, rate, reset ? 0 : previousStart * rate,
                        (reset ? duration : previousEnd) * rate));
                    if (trim.start !== previousStart || trim.end !== previousEnd) {
                        node.graph?.change();
                        node.setDirtyCanvas(true, true);
                    }
                }
                fit(); updateCropLabel();
            }
            async function identify(value, resetTrim = false) {
                const current = ++revision;
                streamReady = false;
                destroyHls();
                previewAudio.setSource("");
                hlsStarted = directStarted = false;
                resetBrowserTrim = resetTrim;
                sourceInspectionFailed = false;
                previewStatus.textContent = "";
                clearTimeout(timer); pendingFrames.clear();
                geometryRevision++; clearTimeout(geometryTimer);
                requestedSource = value;
                info = trim = undefined;
                if (resetTrim || !value) updateOutputSources();
                else {
                    outputVideo?.show(false);
                    outputAudio?.show(false);
                }
                startFrame.disabled = endFrame.disabled = true;
                selection.setLabel(""); updateFrames([]); setSource(value); sync();
                if (typeof value !== "string" || !value) return;
                try {
                    let data = await inspectVideo(AUTO_SOURCE);
                    if (current !== revision) return;
                    const chosen = widgets.video_source?.value;
                    if (data.video_sources?.some(item => item.id === chosen)) {
                        data = await inspectVideo(chosen);
                        if (current !== revision) return;
                    }
                    updateOutputSources(data);
                    applySourceInfo(data, resetTrim);
                    if (data.prefer_hls) streamHls(current, data.hls);
                    else if (!startDirect()) {
                        if (data.hls) streamHls(current, data.hls);
                        else if (/^https?:\/\//i.test(value)) reportPreviewError("No browser-playable stream was found.");
                    }
                    trimPlayback.showBoundary();
                    sync(); loadFrames();
                } catch (error) {
                    if (current !== revision) return;
                    console.warn("Video source:", error);
                    sourceInspectionFailed = /\b(?:401|403)\b/.test(error.message);
                    if (/^https?:\/\/[^?#]+\.m3u8(?:[?#]|$)/i.test(value)) {
                        streamHls(current, value);
                    } else {
                        reportPreviewError(error.message || "Could not inspect the video source.");
                    }
                }
            }
            const closeAutocomplete = addPathAutocomplete(source, "video", value => {
                if (!configuring && value !== requestedSource) identify(value, true);
            });
            if (widgets.video_source) {
                const previous = widgets.video_source.callback;
                widgets.video_source.callback = function () {
                    previous?.apply(this, arguments);
                    changeOutputVideo();
                };
            }
            const closeCookieAutocomplete = addPathAutocomplete(widgets.cookies_file, "cookies", () => {
                if (!configuring && /^https?:\/\//i.test(String(source.value || ""))) identify(source.value);
            });
            for (const widget of [widgets.megapixels, widgets.format].filter(Boolean)) {
                const previous = widget.callback;
                widget.callback = function () {
                    previous?.apply(this, arguments);
                    if (!configuring) {
                        updateCropLabel();
                        if (widget === widgets.format && trim) {
                            const rate = fps();
                            applyTrim(videoTrim(info.duration, rate, trim.start * rate, trim.end * rate));
                            trimChanged("start", false, [0, 1]);
                        } else scheduleFrames();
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
                const savedStart = startTime.read() ?? 0, savedEnd = endTime.read() ?? 10;
                startTime.write(Math.min(savedStart, savedEnd));
                endTime.write(Math.max(savedStart, savedEnd));
                if (typeof widgets.cookies_file.value !== "string") widgets.cookies_file.value = "";
                syncCrop(); identify(source.value);
            };
            const onRemoved = node.onRemoved;
            node.onRemoved = function () {
                revision++; geometryRevision++;
                destroyHls();
                previewAudio.setSource("");
                clearTimeout(timer); clearTimeout(geometryTimer); updateFrames([]);
                observer.disconnect(); closeAutocomplete(); closeCookieAutocomplete();
                player.pause(); player.removeAttribute("src"); player.load();
                onRemoved?.apply(this, arguments);
            };
            syncCrop();
            identify(source.value);
        };
    },
});
