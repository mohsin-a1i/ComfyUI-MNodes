import assert from "node:assert/strict";
import { fitPreview, previewHeight } from "../web/shared/preview_layout.js";

for (const [width, height] of [[640, 480], [1920, 1080], [480, 960]]) {
    const nodeWidth = 420;
    const container = {style: {}, clientWidth: nodeWidth - 20, clientHeight: previewHeight(nodeWidth, width, height) - 20};
    const media = {style: {}}, surface = {style: {}};
    fitPreview(container, media, surface, width, height);
    assert.equal(media.style.left, "0px");
    assert.equal(media.style.top, "0px");
    assert.equal(parseFloat(media.style.width), container.clientWidth);
    assert.equal(parseFloat(media.style.height), container.clientHeight);
    for (const key of ["left", "top", "width", "height"]) assert.equal(media.style[key], surface.style[key]);
}

const media = {style: {}}, surface = {style: {}};
const container = {style: {}, clientWidth: 400, clientHeight: 220};
fitPreview(container, media, surface, 640, 480);
assert.equal(parseFloat(media.style.width) / parseFloat(media.style.height), 640 / 480);
assert.equal(media.style.width, surface.style.width);
assert.equal(media.style.height, surface.style.height);
assert.equal(media.style.width, "400px");
assert.equal(media.style.height, "300px");
assert.equal(container.style.height, "300px");
console.log("Preview layout preserves aspect ratio and aligns the crop surface.");
