import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { runInNewContext } from "node:vm";

const START = "MNodesH3DraftChunkStart";
const END = "MNodesH3ChunkEnd";
const groups = [
    ["ref_images", "ref_image", "IMAGE,MN_IMAGE,VIDEO,STRING", "IMAGE", 9],
    ["ref_videos", "ref_video", "VIDEO,IMAGE,STRING", "IMAGE", 3],
    ["ref_video_audios", "ref_video_audio", "AUDIO,MN_AUDIO,VIDEO,STRING", "AUDIO", 3],
    ["ref_audios", "ref_audio", "AUDIO,MN_AUDIO,VIDEO,STRING", "AUDIO", 3],
];
const schemaOutputs = [
    ["previous_chunk", "VIDEO"], ["start_frame", "INT"], ["length", "INT"],
    ...groups.flatMap(([, prefix, , type, count]) =>
        Array.from({length: count}, (_, index) => [`${prefix}_${index}`, type])),
];
const scheduled = [];
let extension;
const code = readFileSync(new URL("../web/h3_references.js", import.meta.url), "utf8");
runInNewContext(code.replace(/^import .*\r?\n/, ""), {
    app: {registerExtension: value => { extension = value; }},
    requestAnimationFrame: callback => scheduled.push(callback),
});
function refresh() {
    while (scheduled.length) scheduled.shift()();
}

class Node {
    constructor(type) {
        this.comfyClass = type;
        this.inputs = groups.map(([group, prefix, type]) => ({name: `${group}.${prefix}_0`, type, shape: 7}));
        this.outputs = type === START ? schemaOutputs.map(([name, type]) => ({name, type})) : [];
        this.links = new Map();
        this.size = [200, 200];
    }
    configure() {}
    getInputLink(index) { return this.links.get(this.inputs[index]?.name); }
    getInputNode(index) { return this.getInputLink(index)?.source; }
    addInput(name, type, options) { this.inputs.push({name, type, ...options}); }
    addOutput(name, type) { this.outputs.push({name, type}); }
    removeInput(index) { this.inputs.splice(index, 1); }
    removeOutput(index) { this.outputs.splice(index, 1); }
    computeSize() { return this.size; }
    setSize(size) { this.size = size; }
    setDirtyCanvas() {}
}

extension.beforeRegisterNodeDef(Node, {
    name: START, output_name: schemaOutputs.map(([name]) => name), output: schemaOutputs.map(([, type]) => type),
});
for (const side of [START, END]) {
    const start = new Node(START), end = new Node(END), decoder = new Node("DecodeChunk");
    decoder.inputs = [{name: "latent"}];
    decoder.links.set("latent", {id: 1, source: start});
    end.inputs.unshift({name: "images"}, {name: "audio"});
    end.links.set("images", {id: 2, source: decoder});
    start.graph = end.graph = {findNodesByType: type => [start, end].filter(node => node.comfyClass === type)};
    extension.nodeCreated(start);
    extension.nodeCreated(end);
    refresh();
    assert.equal(start.outputs.length, 3);

    const owner = side === START ? start : end;
    groups.forEach(([group, prefix, inputType, outputType], index) => {
        const input = `${group}.${prefix}_0`;
        const link = {id: index + 3};
        owner.links.set(input, link);
        owner.onConnectionsChange(1, owner.inputs.findIndex(slot => slot.name === input), true, link);
        refresh();
        const output = start.outputs.find(slot => slot.name === `${prefix}_0`);
        assert.equal(output?.type, outputType, `${side} should expose ${prefix}_0`);
        const next = start.inputs.find(slot => slot.name === `${group}.${prefix}_1`);
        assert.equal(next?.type, inputType, `${side} should expose ${prefix}_1 on Chunk Start`);
        assert.equal(next?.localized_name, `${prefix}_1`);
        assert.equal(start.inputs.some(slot => slot.name === `${group}.${prefix}_2`), false);

        owner.links.delete(input);
        owner.onConnectionsChange(1, owner.inputs.findIndex(slot => slot.name === input), false, link);
        refresh();
        assert.equal(start.outputs.some(slot => slot.name === `${prefix}_0`), false);
        assert.equal(start.inputs.some(slot => slot.name === `${group}.${prefix}_1`), false);
    });
}
