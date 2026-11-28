// A direct preview can have a separate audio stream. The video owns playback time.
export function attachPreviewAudio(video, onError) {
    const audio = new Audio();
    audio.preload = "metadata";
    let revision = 0, blocked = false;

    function sync(force = false) {
        if (!audio.getAttribute("src")) return;
        if (video.muted || video.paused || video.ended || video.seeking || video.readyState < 3
                || video.currentTime >= audio.duration) {
            audio.pause();
            return;
        }
        if (blocked || !audio.readyState || audio.seeking) return;
        if (Math.abs(audio.currentTime - video.currentTime) > (force ? 0.01 : 0.15)) {
            audio.currentTime = video.currentTime;
        }
        if (!audio.paused) return;
        const current = revision;
        audio.play().catch(error => {
            if (current !== revision || error.name === "AbortError") return;
            blocked = true;
            onError("The browser could not play the separate preview audio track.");
        });
    }

    for (const event of ["pause", "waiting", "seeking", "ended"]) {
        video.addEventListener(event, () => audio.pause());
    }
    for (const event of ["playing", "seeked"]) video.addEventListener(event, () => sync(true));
    video.addEventListener("timeupdate", () => sync());
    video.addEventListener("ratechange", () => { audio.playbackRate = video.playbackRate; });
    video.addEventListener("volumechange", () => {
        audio.volume = video.volume;
        sync();
    });
    audio.addEventListener("loadedmetadata", () => sync(true));
    audio.addEventListener("error", () => {
        if (audio.getAttribute("src")) onError("The browser could not load the separate preview audio track.");
    });

    return {
        setSource(source) {
            if ((audio.getAttribute("src") || "") === source) return;
            revision++;
            blocked = false;
            audio.pause();
            if (source) audio.src = source;
            else audio.removeAttribute("src");
            audio.load();
        },
        resume() {
            blocked = false;
            sync(true);
        },
    };
}
