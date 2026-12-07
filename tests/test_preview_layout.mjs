import assert from "node:assert/strict";
import { addPreviewWidget, fitPreview } from "../web/shared/preview_layout.js";

for (const [width, height, availableWidth, availableHeight, expected] of [
    [640, 480, 400, 220, [880 / 3, 220]],
    [1920, 1080, 320, 600, [320, 180]],
    [480, 960, 400, 220, [110, 220]],
]) {
    const container = {style: {}, clientWidth: availableWidth, clientHeight: availableHeight};
    const media = {style: {}}, surface = {style: {}};
    fitPreview(container, media, surface, width, height);
    const fittedWidth = parseFloat(media.style.width), fittedHeight = parseFloat(media.style.height);
    assert.ok(Math.abs(fittedWidth - expected[0]) < 1e-8);
    assert.ok(Math.abs(fittedHeight - expected[1]) < 1e-8);
    assert.equal(parseFloat(media.style.left), (availableWidth - fittedWidth) / 2);
    assert.equal(parseFloat(media.style.top), (availableHeight - fittedHeight) / 2);
    assert.deepEqual(container.style, {});
    for (const key of ["left", "top", "width", "height"]) assert.equal(media.style[key], surface.style[key]);
}

const widget = {};
const node = {
    setSize() { assert.fail("Previews must not resize the node"); },
    addDOMWidget(_name, _type, _panel, options) {
        assert.equal(options.getMinHeight(), 0);
        assert.equal(options.getMaxHeight, undefined);
        return widget;
    },
};
addPreviewWidget(node, "preview", "video-preview", {});
assert.equal(widget.serialize, false);
console.log("Previews fit both axes and keep the crop overlay aligned without changing layout dimensions.");
