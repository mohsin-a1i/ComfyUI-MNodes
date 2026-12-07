import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";

let extension, pasteListener, previewPanel;
const requests = [], previews = [];
const app = {
    canvas: {current_node: {type: "PreviewImage"}, selectedItems: new Set()},
    registerExtension(value) { extension = value; },
};
const element = () => ({
    style: {}, listeners: {},
    append() {}, remove() {},
    addEventListener(name, callback) { this.listeners[name] = callback; },
    focus() { this.focused = true; },
});
const code = readFileSync(new URL("../web/image.js", import.meta.url), "utf8");
runInNewContext(code.replace(/^import .*$/gm, ""), {
    app, URLSearchParams, FormData,
    window: {addEventListener(name, listener, capture) {
        assert.equal(name, "paste");
        assert.equal(capture, true);
        pasteListener = listener;
    }},
    document: {createElement: element},
    ResizeObserver: class { observe() {} },
    CROP_FIELDS: ["crop_x", "crop_y", "crop_width", "crop_height"],
    createPreviewViewport: element,
    createPreviewPanel: () => (previewPanel = element()),
    createCropEditor: () => ({sync() {}, reset() {}, setLabel() {}}),
    addPreviewWidget() {},
    addPathAutocomplete: () => () => {},
    setTimeout, clearTimeout,
    getResizeGeometry: async () => ({width: 64, height: 32}),
    api: {
        apiURL(url) { previews.push(url); return url; },
        async fetchApi(url, options) {
            requests.push({url, options});
            return {
                ok: true,
                json: async () => options
                    ? {name: options.body.get("image").name, subfolder: options.body.get("subfolder")}
                    : {width: 64, height: 32},
            };
        },
    },
});

class LoadImage {
    comfyClass = "MNodesLoadImage";
    widgets = ["source", "crop_x", "crop_y", "crop_width", "crop_height"].map(name => ({name, value: "", options: {}}));
    addWidget() { return {}; }
    setDirtyCanvas() {}
}
extension.setup();
await extension.beforeRegisterNodeDef(LoadImage, {name: "MNodesLoadImage"});
const node = new LoadImage();
node.onNodeCreated();
app.canvas.selectedItems.add(node);

const clipboard = (data, input = false) => ({
    clipboardData: data,
    target: {closest: selector => input && selector === "input, textarea" ? {} : null},
    preventDefault() { this.defaultPrevented = true; },
    stopImmediatePropagation() {},
});
const image = name => new File(["test"], name, {type: "image/png"});
const flush = () => new Promise(setImmediate);
const canvasEvent = clipboard({files: [image("canvas.png")]});
pasteListener(canvasEvent);
await flush();
assert.equal(canvasEvent.defaultPrevented, true);
assert.equal(node.previewMediaType, "image");
assert.equal(node.widgets[0].value, "input/image/canvas.png");
assert.equal(requests[0].url, "/upload/image");
assert.equal(requests[0].options.body.get("type"), "input");
assert.equal(requests[0].options.body.get("subfolder"), "image");

const sourceEvent = clipboard({items: [{kind: "file", type: "image/png", getAsFile: () => image("field.png")}]}, true);
pasteListener(sourceEvent);
assert.equal(sourceEvent.defaultPrevented, undefined);
node.widgets[0].options.onPaste(sourceEvent);
await flush();
assert.equal(sourceEvent.defaultPrevented, true);
assert.equal(node.widgets[0].value, "input/image/field.png");
assert.ok(previews.some(url => url.endsWith("input%2Fimage%2Ffield.png")));

app.canvas.selectedItems.clear();
app.canvas.graph = {getNodeById: id => id === "45" ? node : null};
const focusedNodeEvent = clipboard({files: [image("focused.png")]});
focusedNodeEvent.target.closest = selector => selector === "[data-node-id]" ? {dataset: {nodeId: "45"}} : null;
pasteListener(focusedNodeEvent);
await flush();
assert.equal(focusedNodeEvent.defaultPrevented, true);
assert.equal(node.widgets[0].value, "input/image/focused.png");

const cropEvent = clipboard({files: [image("crop.png")]});
previewPanel.listeners.pointerdown({button: 0});
assert.equal(previewPanel.focused, true);
previewPanel.listeners.paste(cropEvent);
await flush();
assert.equal(cropEvent.defaultPrevented, true);
assert.equal(node.widgets[0].value, "input/image/crop.png");

const textEvent = clipboard({files: []}, true);
node.widgets[0].options.onPaste(textEvent);
assert.equal(textEvent.defaultPrevented, undefined);

await node.pasteFiles([image("native.png")]);
assert.equal(node.widgets[0].value, "input/image/native.png");
assert.equal(requests.filter(({url}) => url === "/upload/image").length, 5);
console.log("Load Image accepts canvas, focused-widget, and native image paste.");
