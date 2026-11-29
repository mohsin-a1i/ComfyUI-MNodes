import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { createSeekBar, mediaButton, setMediaIcon } from "./shared/media_controls.js";

const url = clip => api.apiURL("/view?" + new URLSearchParams({filename: clip.filename,
    subfolder: clip.subfolder, type: clip.type, revision: clip.revision ?? 0}));
const clock = value => `${Math.floor(value / 60)}:${String(Math.floor(value % 60)).padStart(2, "0")}`;

app.registerExtension({
    name: "MNodes.H3Preview",
    beforeRegisterNodeDef(type, data) {
        if (data.name !== "MNodesH3ChunkEnd") return;
        const created = type.prototype.onNodeCreated;
        type.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const node = this;
            node.hideOutputImages = true;
            const panel = document.createElement("div");
            panel.style.cssText = "display:flex;flex-direction:column;width:100%;padding-bottom:16px;box-sizing:border-box;color:var(--input-text, #ddd)";
            const player = document.createElement("video");
            player.playsInline = true;
            player.muted = true;
            player.preload = "metadata";
            player.style.cssText = "display:none;width:100%;height:auto";
            const controls = document.createElement("div");
            controls.style.cssText = "display:flex;align-items:center;width:100%";
            const play = mediaButton("play", "Play"), sound = mediaButton("muted", "Unmute");
            const slider = createSeekBar("Video position", time => seek(time));
            controls.append(play, slider.track, sound);
            const label = document.createElement("div");
            label.style.cssText = "font-size:12px;padding:0 4px";
            panel.append(player, controls, label);
            let clips = [], index = 0, run, revision = -1, pendingSeek = null;
            let playing = false, waiting = false, finished = false, stopped = false;
            const total = () => clips.reduce((sum, clip) => sum + clip.duration, 0);
            const offset = () => clips.slice(0, index).reduce((sum, clip) => sum + clip.duration, 0);
            const position = () => offset() + (waiting ? clips[index].duration : pendingSeek ?? player.currentTime);
            function sync() {
                slider.update(position(), total(), {seekable: clips.length > 0});
                play.disabled = sound.disabled = !clips.length;
                setMediaIcon(play, playing ? "pause" : "play", playing ? "Pause" : "Play");
                setMediaIcon(sound, player.muted ? "muted" : "volume", player.muted ? "Unmute" : "Mute");
                const clip = clips[index];
                const status = waiting ? "Waiting for the next chunk"
                    : stopped ? (clip?.type === "output" ? "Partial video saved" : "Generation stopped")
                    : clip?.rough ? `TinyVAE draft · step ${clip.step}/${clip.steps}` : "Completed footage";
                label.textContent = clip ? `${clock(position())} / ${clock(total())} · ${status}`
                    : stopped ? status : "";
            }
            function startPlayback() {
                player.play().catch(error => {
                    if (error.name === "AbortError") return;
                    playing = false;
                    sync();
                });
            }
            function seek(absolute) {
                if (!clips.length) return;
                let local = Math.max(0, absolute), next = 0;
                while (next + 1 < clips.length && local >= clips[next].duration) local -= clips[next++].duration;
                showClip(next, local);
            }
            function showClip(next, local = 0) {
                waiting = false;
                index = next;
                pendingSeek = Math.min(local, Math.max(0, clips[index].duration - 1 / 24));
                const source = url(clips[index]);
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
                node.setSize([node.size[0], Math.max(node.size[1], node.computeSize()[1])]);
                sync();
            });
            player.addEventListener("timeupdate", sync);
            player.addEventListener("ended", () => {
                if (index + 1 < clips.length) showClip(index + 1);
                else {
                    waiting = playing && !finished;
                    if (finished) playing = false;
                    sync();
                }
            });
            play.onclick = () => {
                if (!clips.length) return;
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
                playing = waiting = false; pendingSeek = null; index = 0;
                player.pause(); player.removeAttribute("src"); player.load(); player.style.display = "none";
            }
            function update(state) {
                if (String(state.node) !== String(node.id)) return;
                if (state.run !== run) { clear(); clips = []; revision = -1; run = state.run; }
                if (state.revision <= revision) return;
                revision = state.revision;
                const cursor = position(), source = player.getAttribute("src"), previous = clips[index];
                const previousOffset = offset();
                const first = !clips.length && state.clips.length;
                clips = state.clips;
                finished = state.finished;
                stopped = state.stopped;
                const current = clips.findIndex(clip => url(clip) === source);
                if (!clips.length) clear();
                else if (current >= 0) {
                    index = current;
                    if (waiting && index + 1 < clips.length) showClip(index + 1);
                    else if (waiting && finished) playing = waiting = false;
                }
                else {
                    if (first) playing = true;
                    const resumeAt = waiting && previous?.rough && !finished ? previousOffset : cursor;
                    if (waiting && finished) playing = false;
                    seek(Math.min(resumeAt, Math.max(0, total() - 1 / 24)));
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
            const height = () => clips.length
                ? (node.size[0] - 20) * (player.videoHeight / player.videoWidth || 9 / 16) + 76 : 76;
            const widget = node.addDOMWidget("h3_preview", "video-preview", panel,
                {serialize: false, getMinHeight: height, getMaxHeight: height});
            widget.serialize = false;
            sync();
        };
    },
});
