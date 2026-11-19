export function previewHeight(nodeWidth, sourceWidth, sourceHeight) {
    // ComfyUI's DOM widget uses a 10px inset and reserves 20px of its height.
    return Math.max(1, nodeWidth - 20) * sourceHeight / sourceWidth + 20;
}

export function fitPreview(container, media, surface, sourceWidth, sourceHeight) {
    if (!sourceWidth || !sourceHeight || !container.clientWidth) return;
    const width = container.clientWidth, height = width * sourceHeight / sourceWidth;
    container.style.height = `${height}px`;
    const bounds = {left: "0px", top: "0px",
        width: `${width}px`, height: `${height}px`};
    Object.assign(media.style, bounds);
    Object.assign(surface.style, bounds, {display: "block"});
}

