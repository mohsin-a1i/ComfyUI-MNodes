export function createPreviewPanel() {
    const panel = document.createElement("div");
    // The DOM widget row supplies the size in both canvas renderers.
    // Intrinsic media dimensions must never contribute to that row's minimum.
    panel.style.cssText = "display:flex;flex-direction:column;width:100%;height:100%;min-width:0;min-height:0;overflow:hidden;contain:size;box-sizing:border-box";
    return panel;
}

export function createPreviewViewport() {
    const viewport = document.createElement("div");
    viewport.style.cssText = "position:relative;flex:2 1 0;min-height:0;min-width:0;overflow:hidden";
    return viewport;
}

export function addPreviewWidget(node, name, type, panel, minHeight = 0) {
    const widget = node.addDOMWidget(name, type, panel, {serialize: false, getMinHeight: () => minHeight});
    widget.serialize = false;
}

export function fitPreview(container, media, surface, sourceWidth, sourceHeight) {
    const {clientWidth, clientHeight} = container;
    if (!sourceWidth || !sourceHeight || !clientWidth || !clientHeight) return;
    const scale = Math.min(clientWidth / sourceWidth, clientHeight / sourceHeight);
    const width = sourceWidth * scale, height = sourceHeight * scale;
    const bounds = {left: `${(clientWidth - width) / 2}px`, top: `${(clientHeight - height) / 2}px`,
        width: `${width}px`, height: `${height}px`};
    Object.assign(media.style, bounds);
    Object.assign(surface.style, bounds, {display: "block"});
}

