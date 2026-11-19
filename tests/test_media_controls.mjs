import assert from "node:assert/strict";
import {createSeekBar} from "../web/shared/media_controls.js";
import {addFramePreviews} from "../web/shared/frame_previews.js";

class Element {
    constructor() { this.style = {}; this.children = []; this.attrs = {}; this.textContent = ""; }
    append(...items) { for (const item of items) { this.children.push(item); item.parent = this; } }
    setAttribute(name, value) { this.attrs[name] = value; }
    getAttribute(name) { return this.attrs[name]; }
    removeAttribute(name) { delete this.attrs[name]; }
    set src(value) { this.attrs.src = value; this.requests = (this.requests || 0) + 1; }
    focus() {}
    setPointerCapture() {}
    getBoundingClientRect() { return {left: 0, width: 100}; }
    get isConnected() { return Boolean(this.parent); }
    get childElementCount() { return this.children.length; }
    remove() {
        if (this.parent) this.parent.children.splice(this.parent.children.indexOf(this), 1);
        this.parent = undefined;
    }
    insertBefore(image, next) {
        image.remove();
        const index = next ? this.children.indexOf(next) : this.children.length;
        this.children.splice(index, 0, image); image.parent = this;
    }
}
globalThis.document = {createElement: () => new Element()};
const changes = [], seeks = [];
const timeline = createSeekBar("Position", value => seeks.push(value), (...args) => changes.push(args));
timeline.update(5, 10, {start: 2, end: 8});
const [rail, selected, progress, seek, start, end] = timeline.track.children;
for (const handle of [start, end]) {
    assert.ok(parseFloat(handle.style.top) + parseFloat(handle.style.height) < parseFloat(rail.style.top),
        "The entire handle must float above the rail");
    assert.equal(handle.textContent, "");
    assert.equal(handle.style.background, "var(--input-text, #ddd)");
}
assert.equal(selected.style.borderRadius, "0");
assert.equal(progress.style.borderRadius, "0");
const pointer = clientX => ({button: 0, pointerId: 1, clientX, preventDefault() {}, stopPropagation() {}});
start.onpointerdown(pointer(20)); timeline.track.onpointermove(pointer(35)); timeline.track.onpointerup(pointer(35));
assert.deepEqual(changes, [["start_time", 3.5, false], ["start_time", 3.5, true]]);
end.onkeydown({key: "ArrowLeft", preventDefault() {}, stopPropagation() {}});
assert.deepEqual(changes.at(-1), ["end_time", 7.999, true]);
seek.onpointerdown(pointer(50));
assert.equal(seeks.at(-1), 5);

let panel;
const node = {size: [420, 500], addDOMWidget: (_, __, element) => { panel = element; },
    computeSize: () => [420, 500], setSize() {}};
const created = [];
document.createElement = () => { const item = new Element(); created.push(item); return item; };
const partialUpdate = addFramePreviews(node);
const [, firstImage, lastImage] = created;
partialUpdate(["first-a", "last-a"]);
assert.equal(panel.children.length, 0, "Images have no placeholder while loading");
firstImage.onload(); lastImage.onload();
const pendingLastLoad = lastImage.onload;
partialUpdate(["first-b"]);
assert.equal(lastImage.requests, 1);
assert.equal(lastImage.onload, pendingLastLoad);
assert.equal(lastImage.isConnected, true);
firstImage.onload();
partialUpdate([undefined, "last-b"]);
assert.equal(firstImage.requests, 2);
assert.equal(firstImage.isConnected, true);
lastImage.onload();
assert.deepEqual(panel.children, [firstImage, lastImage]);
partialUpdate([]);
assert.equal(panel.children.length, 0);
assert.equal(firstImage.getAttribute("src"), undefined);
assert.equal(lastImage.getAttribute("src"), undefined);
console.log("Floating trim handles preserve pointer/keyboard seeking; partial frame updates preserve the other preview.");
