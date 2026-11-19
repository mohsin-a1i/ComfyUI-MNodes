export function addFramePreviews(node) {
    const container = document.createElement("div");
    Object.assign(container.style, {display: "flex", alignItems: "flex-start", gap: "8px", width: "100%"});
    const images = Array.from({length: 2}, () => {
        const image = document.createElement("img");
        image.alt = "";
        Object.assign(image.style, {display: "block", width: "calc(50% - 4px)", height: "auto", minWidth: "0"});
        return image;
    });
    const height = () => container.childElementCount
        ? Math.max(...Array.from(container.children, image => (node.size[0] - 28) / 2 * image.naturalHeight / image.naturalWidth)) + 20 : 0;
    node.addDOMWidget("frames", "preview", container, {serialize: false, getMinHeight: height, getMaxHeight: height});
    const revisions = [0, 0];
    return urls => images.forEach((image, index) => {
        if (urls?.length && urls[index] === undefined) return;
        const url = urls?.[index];
        if (url && image.getAttribute("src") === url && image.isConnected) return;
        const revision = ++revisions[index];
        image.remove();
        image.onload = image.onerror = null;
        if (!url) { image.removeAttribute("src"); return; }
        image.onload = () => {
            if (revision !== revisions[index]) return;
            // Frame requests can finish out of order. Keep the first-frame
            // preview in slot 0 and the last-frame preview in slot 1.
            const next = images[index + 1];
            container.insertBefore(image, next?.isConnected ? next : null);
            const minimum = node.computeSize();
            node.setSize([node.size[0], Math.max(node.size[1], minimum[1])]);
        };
        image.onerror = () => { if (revision === revisions[index]) image.remove(); };
        image.src = url;
    });
}
