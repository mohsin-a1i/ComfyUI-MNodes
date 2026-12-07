import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { addPathAutocomplete } from "./shared/path_autocomplete.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";
import { addPreviewWidget, createPreviewPanel } from "./shared/preview_layout.js";
import { attachTrimPlayback, timestamp, timestampInput } from "./shared/video_timing.js";

app.registerExtension({
    name: "MNodes.Audio",
    beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MNodesLoadAudio") return;
        const created = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const node = this;
            const widgets = Object.fromEntries((node.widgets || []).map(widget => [widget.name, widget]));
            const {source, trim_start: start, trim_end: end, audio_stream: stream} = widgets;
            if (!source || !start || !end || !stream) return;

            const panel = createPreviewPanel();
            panel.style.color = "var(--input-text, #ddd)";
            const player = document.createElement("audio");
            player.preload = "metadata";
            player.hidden = true;
            const controls = document.createElement("div");
            Object.assign(controls.style, {display: "flex", alignItems: "center", width: "100%"});
            const status = document.createElement("div");
            status.style.fontSize = "12px";
            status.setAttribute("role", "status");
            const readout = document.createElement("div");
            Object.assign(readout.style, {fontSize: "12px", fontVariantNumeric: "tabular-nums",
                textAlign: "center", lineHeight: "22px", whiteSpace: "pre-wrap"});
            const play = mediaButton("play", "Play"), sound = mediaButton("volume", "Mute");
            const timeline = createSeekBar("Audio position", time => { trimPlayback.seek(time); sync(); }, (name, time) => {
                if (!info) return;
                const edge = name === "start_time" ? "start" : "end";
                (edge === "start" ? startTime : endTime).write(time);
                trimChanged(edge);
            });
            controls.append(play, timeline.track, sound);
            panel.append(player, controls, readout, status);
            addPreviewWidget(node, "audio_preview", "audio-preview", panel, 82);

            let info, requestedSource, revision = 0, configuring = false;
            const clamp = (value, min, max) => Math.max(min, Math.min(value, max));
            const startTime = timestampInput(start, () => trimChanged("start"));
            const endTime = timestampInput(end, () => trimChanged("end"));
            const trimPlayback = attachTrimPlayback(player, () => info && ({
                start: startTime.read(), end: endTime.read(), lastTime: endTime.read(),
            }), sync);

            function sync() {
                const ready = player.readyState >= 1;
                timeline.update(player.currentTime || 0, info?.duration || 0, {
                    start: info ? startTime.read() : 0, end: info ? endTime.read() : 0, seekable: ready,
                });
                readout.hidden = !info;
                if (info) {
                    const original = clamp(player.currentTime, 0, info.duration);
                    const duration = endTime.read() - startTime.read();
                    const elapsed = clamp(original - startTime.read(), 0, duration);
                    readout.textContent = `Trimmed  ${timestamp(elapsed)} / ${timestamp(duration)}\n`
                        + `Original  ${timestamp(original)} / ${timestamp(info.duration)}`;
                }
                sound.disabled = !ready;
                play.disabled = !info || !ready;
                setMediaIcon(play, player.paused ? "play" : "pause", player.paused ? "Play" : "Pause");
                setMediaIcon(sound, player.muted ? "muted" : "volume", player.muted ? "Unmute" : "Mute");
            }
            function constrainTrim(changed) {
                const {duration, sample_rate} = info;
                const sample = Math.min(duration, 1 / sample_rate);
                const last = clamp(endTime.read() ?? duration, sample, duration);
                const first = clamp(startTime.read() ?? 0, 0, (changed === "start" ? last : duration) - sample);
                startTime.write(first);
                endTime.write(Math.min(duration, Math.max(first + sample, last)));
            }
            function trimChanged(edge) {
                if (!info || configuring) return;
                constrainTrim(edge);
                trimPlayback.showBoundary(edge);
                node.graph?.change();
                node.setDirtyCanvas(true, true);
                sync();
            }
            play.onclick = () => {
                trimPlayback.toggle()?.catch(error => { status.textContent = error.message; });
            };
            sound.onclick = () => { player.muted = !player.muted; sync(); };
            player.onloadedmetadata = () => {
                trimPlayback.showBoundary();
                sync();
            };
            player.onerror = () => {
                if (player.getAttribute("src")) status.textContent = "Could not load audio playback.";
            };

            async function identify(value, resetTrim = false) {
                const current = ++revision;
                requestedSource = value;
                info = undefined;
                status.textContent = "";
                player.pause();
                player.removeAttribute("src");
                player.load();
                sync();
                if (typeof value !== "string" || !value) return;
                const query = new URLSearchParams({source: value, stream: String(stream.value)});
                try {
                    const response = await api.fetchApi("/mnodes/media/audio-info?" + query);
                    const data = await response.json();
                    if (current !== revision) return;
                    if (!response.ok) throw new Error(data.error || "Could not inspect audio.");
                    info = data;
                    const previousStart = startTime.read(), previousEnd = endTime.read();
                    if (resetTrim || (previousStart > data.duration && previousEnd > data.duration)) {
                        startTime.write(0);
                        endTime.write(data.duration);
                    }
                    constrainTrim();
                    if (startTime.read() !== previousStart || endTime.read() !== previousEnd) node.graph?.change();
                    player.src = api.apiURL("/mnodes/media/audio-preview?" + query);
                    sync();
                    node.setDirtyCanvas(true, true);
                } catch (error) {
                    if (current === revision) status.textContent = error.message;
                }
            }

            const closeAutocomplete = addPathAutocomplete(source, "audio", value => {
                if (!configuring && value !== requestedSource) identify(value, true);
            });
            const streamCallback = stream.callback;
            stream.callback = function () {
                streamCallback?.apply(this, arguments);
                if (!configuring) identify(source.value || requestedSource);
            };
            const configured = node.onConfigure;
            node.onConfigure = function () {
                configuring = true;
                try { configured?.apply(this, arguments); } finally { configuring = false; }
                startTime.write(startTime.read() ?? 0);
                endTime.write(endTime.read() ?? 10);
                identify(source.value);
            };
            const executed = node.onExecuted;
            node.onExecuted = function (message) {
                executed?.apply(this, arguments);
                const value = message?.mn_audio_source?.[0];
                if (!source.value && value && value !== requestedSource) identify(value);
            };
            const removed = node.onRemoved;
            node.onRemoved = function () {
                revision++;
                closeAutocomplete();
                player.pause();
                player.removeAttribute("src");
                player.load();
                removed?.apply(this, arguments);
            };
            identify(source.value);
        };
    },
});
