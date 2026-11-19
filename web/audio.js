import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { addPathAutocomplete } from "./shared/path_autocomplete.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";

app.registerExtension({
    name: "MNodes.Audio",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MNodesLoadAudio") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            original?.apply(this, arguments);
            const node = this;
            const widgets = Object.fromEntries((node.widgets || []).map(widget => [widget.name, widget]));
            const {source, trim_start: startWidget, trim_end: endWidget, audio_stream: streamWidget} = widgets;
            if (!source || !startWidget || !endWidget || !streamWidget) return;
            const closeAutocomplete = addPathAutocomplete(source, "audio");
            const panel = document.createElement("div");
            Object.assign(panel.style, {display: "flex", flexDirection: "column", width: "100%", gap: "4px", color: "var(--input-text, #ddd)"});
            const player = document.createElement("audio");
            player.preload = "metadata";
            player.hidden = true;
            const waveform = document.createElement("canvas");
            waveform.width = 512; waveform.height = 64; waveform.hidden = true;
            Object.assign(waveform.style, {width: "100%", height: "64px"});
            const controls = document.createElement("div");
            Object.assign(controls.style, {display: "flex", alignItems: "center", width: "100%"});
            const status = document.createElement("div");
            Object.assign(status.style, {fontSize: "12px", color: "var(--input-text, #ddd)"});
            status.hidden = true;
            const report = message => { status.textContent = message || ""; status.hidden = !message; };
            let info, revision = 0, requestedSource, configuring = false;
            const duration = () => info?.duration || 0;
            const start = () => Math.max(0, Math.min(duration(), Number(startWidget.value) || 0));
            const end = () => Math.max(0, Math.min(duration(), Number(endWidget.value) || 0));
            function constrainTrim(changed) {
                if (!info) return;
                const sample = 1 / info.sample_rate;
                let first = Math.min(start(), Math.max(0, duration() - sample)), last = end();
                if (changed === startWidget) first = Math.max(0, Math.min(first, last - sample));
                last = Math.max(first + sample, last);
                startWidget.value = first; endWidget.value = last;
                Object.assign(startWidget.options, {min: 0, max: last - sample});
                Object.assign(endWidget.options, {min: first + sample, max: duration()});
            }
            const play = mediaButton("play", "Play"), sound = mediaButton("volume", "Mute");
            const timeline = createSeekBar("Audio position", time => {
                if (player.readyState) player.currentTime = time;
                sync();
            }, (name, time) => {
                if (!info) return;
                const changed = name === "start_time" ? startWidget : endWidget;
                changed.value = time;
                constrainTrim(changed);
                player.pause();
                if (player.readyState) player.currentTime = name === "start_time" ? start() : end();
                node.graph?.change(); node.setDirtyCanvas(true, true); sync();
            });
            controls.append(play, timeline.track, sound);
            panel.append(player, waveform, controls, status);
            function sync() {
                timeline.update(player.currentTime || 0, duration(), {start: start(), end: end(), seekable: player.readyState >= 1});
                play.disabled = sound.disabled = player.readyState < 1;
                setMediaIcon(play, player.paused ? "play" : "pause", player.paused ? "Play" : "Pause");
                setMediaIcon(sound, player.muted ? "muted" : "volume", player.muted ? "Unmute" : "Mute");
            }
            play.onclick = () => {
                if (!player.paused) return player.pause();
                if (end() <= start()) return;
                if (player.currentTime < start() || player.currentTime >= end()) player.currentTime = start();
                player.play().catch(error => report(error.message));
            };
            sound.onclick = () => { player.muted = !player.muted; sync(); };
            player.onplay = player.onpause = player.onended = player.onloadedmetadata = sync;
            player.ontimeupdate = () => { if (info && player.currentTime >= end()) player.pause(); sync(); };
            player.onerror = () => { if (player.getAttribute("src")) report("Could not load audio playback."); };
            node.addDOMWidget("audio_preview", "audio-preview", panel, {serialize: false, getMinHeight: () => 110});
            function params(value) {
                return new URLSearchParams({source: value, stream: String(streamWidget.value || 0)});
            }
            async function identify(value, resetTrim = false) {
                const current = ++revision;
                requestedSource = value;
                info = undefined; waveform.hidden = true; report("");
                player.pause(); player.removeAttribute("src"); player.load(); sync();
                if (typeof value !== "string" || !value) return;
                const query = params(value);
                try {
                    const response = await api.fetchApi("/mnodes/media/audio-info?" + query);
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.error || "Could not inspect audio.");
                    if (current !== revision) return;
                    info = data;
                    const previousStart = Number(startWidget.value), previousEnd = Number(endWidget.value);
                    if (resetTrim || (previousStart > duration() && previousEnd > duration())) {
                        startWidget.value = 0; endWidget.value = duration();
                    } else {
                        startWidget.value = Math.max(0, Math.min(duration(), Number.isFinite(previousStart) ? previousStart : 0));
                        endWidget.value = Math.max(0, Math.min(duration(), Number.isFinite(previousEnd) ? previousEnd : duration()));
                    }
                    constrainTrim();
                    if (startWidget.value !== previousStart || endWidget.value !== previousEnd) node.graph?.change();
                    player.src = api.apiURL("/mnodes/media/audio-preview?" + query);
                    sync(); node.setDirtyCanvas(true, true);
                    const responseWave = await api.fetchApi("/mnodes/media/audio-waveform?" + query);
                    if (!responseWave.ok || current !== revision) return;
                    const peaks = await responseWave.json();
                    if (current !== revision) return;
                    const ctx = waveform.getContext("2d");
                    ctx.clearRect(0, 0, waveform.width, waveform.height);
                    ctx.strokeStyle = getComputedStyle(panel).color;
                    ctx.beginPath();
                    peaks.forEach((peak, i) => { const y = Math.max(1, peak * waveform.height / 2); ctx.moveTo(i, waveform.height / 2 - y); ctx.lineTo(i, waveform.height / 2 + y); });
                    ctx.stroke(); waveform.hidden = false;
                } catch (error) { if (current === revision) report(error.message); }
            }
            const sourceCallback = source.callback;
            source.callback = function (value) { sourceCallback?.apply(this, arguments); identify(value, !configuring && value !== requestedSource); };
            const streamCallback = streamWidget.callback;
            streamWidget.callback = function () { streamCallback?.apply(this, arguments); if (!configuring) identify(source.value); };
            for (const widget of [startWidget, endWidget]) {
                const previous = widget.callback;
                widget.callback = function () {
                    previous?.apply(this, arguments);
                    if (configuring) return;
                    constrainTrim(widget);
                    if (player.readyState) player.currentTime = Math.max(start(), Math.min(end(), player.currentTime));
                    sync();
                };
            }
            const configured = node.onConfigure;
            node.onConfigure = function () {
                configuring = true;
                try { configured?.apply(this, arguments); } finally { configuring = false; }
                identify(source.value);
            };
            const executed = node.onExecuted;
            node.onExecuted = function (message) {
                executed?.apply(this, arguments);
                if (!source.value && message.mn_audio_source?.[0]) identify(message.mn_audio_source[0]);
            };
            const removed = node.onRemoved;
            node.onRemoved = function () {
                revision++; closeAutocomplete(); player.pause(); player.removeAttribute("src"); player.load();
                removed?.apply(this, arguments);
            };
            sync(); identify(source.value);
            node.setSize([Math.max(node.size[0], 400), Math.max(node.size[1], 220)]);
        };
    },
});
