import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";
import { addPreviewWidget, createPreviewPanel, createPreviewViewport } from "./shared/preview_layout.js";

const url = clip => api.apiURL("/view?" + new URLSearchParams({filename: clip.filename,
    subfolder: clip.subfolder, type: clip.type, revision: clip.revision ?? 0}));
const clock = value => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;
const PREVIEW_MIN_HEIGHT = 160;

app.registerExtension({
    name: "MNodes.H3Preview",
    beforeRegisterNodeDef(type, data) {
        const draftPreview = data.name === "MNodesH3TinyVAEPreview";
        if (!draftPreview && data.name !== "MNodesH3ChunkEnd") return;
        const created = type.prototype.onNodeCreated;
        type.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const node = this;
            node.hideOutputImages = true;
            const panel = createPreviewPanel();
            // Nodes 2.0 sizes its DOM widget row from the content; the canvas uses getMinHeight.
            Object.assign(panel.style, {minHeight: `${PREVIEW_MIN_HEIGHT}px`, paddingBottom: "16px",
                color: "var(--input-text, #ddd)"});
            const screen = createPreviewViewport();
            const player = document.createElement("video");
            player.playsInline = true;
            player.muted = true;
            player.preload = "metadata";
            player.style.cssText = "display:none;position:absolute;inset:0;width:100%;height:100%;object-fit:contain";
            const controls = document.createElement("div");
            controls.style.cssText = "display:flex;flex:none;align-items:center;width:100%";
            const play = mediaButton("play", "Play"), sound = mediaButton("muted", "Unmute");
            const slider = createSeekBar("Video position", time => seek(time));
            controls.append(play, slider.track);
            if (!draftPreview) controls.append(sound);
            const label = document.createElement("div");
            label.style.cssText = "font-size:12px;padding:0 4px";
            screen.append(player);
            panel.append(screen, controls, label);
            let clip, run, revision = -1, pendingSeek = null;
            let playing = false, waiting = false, finished = false, stopped = false;
            const position = () => waiting ? clip.duration : pendingSeek ?? player.currentTime;
            function sync() {
                slider.update(position(), clip?.duration ?? 0, {seekable: !!clip});
                play.disabled = sound.disabled = !clip;
                setMediaIcon(play, playing ? "pause" : "play", playing ? "Pause" : "Play");
                setMediaIcon(sound, player.muted ? "muted" : "volume", player.muted ? "Unmute" : "Mute");
                const status = waiting ? (draftPreview ? "Waiting for the next draft" : "Waiting for the next chunk")
                    : stopped ? (clip?.type === "output" ? "Partial video saved" : "Generation stopped")
                    : clip?.rough ? `Chunk ${clip.chunk} · step ${clip.step}/${clip.steps}` : "Completed footage";
                label.textContent = clip ? `${clock(position())} / ${clock(clip.duration)} · ${status}`
                    : stopped ? status : "";
            }
            function startPlayback() {
                player.play().catch(error => {
                    if (error.name === "AbortError") return;
                    playing = false;
                    sync();
                });
            }
            function seek(time) {
                if (!clip) return;
                waiting = false;
                pendingSeek = Math.min(Math.max(0, time), Math.max(0, clip.duration - 1 / 24));
                const source = url(clip);
                player.style.display = "block";
                if (player.getAttribute("src") !== source) { player.src = source; player.load(); }
                else if (player.readyState) {
                    player.currentTime = pendingSeek; pendingSeek = null;
                    if (playing) startPlayback();
                }
                sync();
            }
            player.addEventListener("loadedmetadata", () => {
                player.currentTime = Math.min(pendingSeek ?? 0, Math.max(0, player.duration - 1 / 24));
                pendingSeek = null;
                if (playing) startPlayback();
                sync();
            });
            player.addEventListener("timeupdate", sync);
            player.addEventListener("ended", () => {
                waiting = playing && !finished;
                if (finished) playing = false;
                sync();
            });
            play.onclick = () => {
                if (!clip) return;
                playing = !playing;
                if (playing) {
                    if (player.ended && finished) seek(0);
                    else if (player.ended) waiting = true;
                    else startPlayback();
                } else {
                    waiting = false;
                    player.pause();
                }
                sync();
            };
            sound.onclick = () => { player.muted = !player.muted; sync(); };
            function clear() {
                playing = waiting = false; pendingSeek = null;
                player.pause(); player.removeAttribute("src"); player.load(); player.style.display = "none";
            }
            function update(state) {
                if (String(state.node) !== String(node.id)) return;
                if (state.run !== run) { clear(); clip = null; revision = -1; run = state.run; }
                if (state.revision <= revision) return;
                revision = state.revision;
                const cursor = position(), previous = clip;
                [clip] = state.clips;
                finished = state.finished;
                stopped = state.stopped;
                if (!clip) clear();
                else {
                    const restartDraft = draftPreview && (waiting || clip.chunk !== previous?.chunk);
                    if (waiting && finished) playing = waiting = false;
                    if (url(clip) !== player.getAttribute("src")) {
                        if (!previous) playing = true;
                        seek(restartDraft ? 0 : cursor);
                    }
                }
                sync();
            }
            const listener = event => update(event.detail);
            api.addEventListener("mnodes.h3_preview", listener);
            let removedNode = false;
            const configured = node.onConfigure;
            node.onConfigure = function () {
                configured?.apply(this, arguments);
                const previousRun = run, previousRevision = revision;
                api.fetchApi("/mnodes/h3/preview?" + new URLSearchParams({node: String(node.id)}))
                    .then(response => response.ok ? response.json() : null)
                    .then(state => {
                        if (!removedNode && state && run === previousRun && revision === previousRevision) update(state);
                    })
                    .catch(error => console.warn("H3 preview:", error));
            };
            const removed = node.onRemoved;
            node.onRemoved = function () {
                removedNode = true;
                api.removeEventListener("mnodes.h3_preview", listener);
                clear(); removed?.apply(this, arguments);
            };
            addPreviewWidget(node, "h3_preview", "video-preview", panel, PREVIEW_MIN_HEIGHT);
            sync();
        };
    },
});
