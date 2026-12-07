import { app } from "/scripts/app.js";

const START = "MNodesH3DraftChunkStart";
const END = "MNodesH3ChunkEnd";
const REFERENCE = /^(ref_images|ref_videos|ref_video_audios|ref_audios)\.(ref_(?:image|video|video_audio|audio)_(\d+))$/;
const referenceTypes = new Map();
const outputIndexes = new Map();
const startUpdates = new WeakMap();

function closesStart(end, start) {
    const pending = [], seen = new Set();
    end.inputs.forEach((input, index) => {
        if (["images", "audio"].includes(input.name)) pending.push(end.getInputNode(index));
    });
    while (pending.length) {
        const node = pending.pop();
        if (node === start) return true;
        if (!node || seen.has(node) || node.comfyClass === START || node.comfyClass === END) continue;
        seen.add(node);
        node.inputs?.forEach((_input, index) => {
            const source = node.getInputNode(index);
            if (source) pending.push(source);
        });
    }
    return false;
}

function syncReferences(node, state) {
    if (!node.graph) return;
    const groups = new Map();
    const connected = new Map();
    function readInputs(owner) {
        for (const [index, input] of owner.inputs.entries()) {
            const match = REFERENCE.exec(input.name);
            if (!match) continue;
            const [, group, name, ordinalText] = match;
            const ordinal = Number(ordinalText);
            if (!groups.has(group)) {
                groups.set(group, {
                    prefix: name.slice(0, -ordinalText.length), template: input, slots: new Map(), last: -1,
                });
            }
            const entry = groups.get(group);
            if (owner === node) entry.slots.set(ordinal, index);
            const link = owner.getInputLink(index);
            if (link) {
                entry.last = Math.max(entry.last, ordinal);
                if (!connected.has(name)) connected.set(name, link.id);
            }
        }
    }
    readInputs(node);
    for (const end of node.graph?.findNodesByType(END) ?? []) {
        if (closesStart(end, node)) readInputs(end);
    }

    const unused = [];
    let changed = false;
    for (const [group, {prefix, template, slots, last}] of groups) {
        for (let ordinal = 0; ordinal <= last + 1; ordinal++) {
            const name = prefix + ordinal;
            if (!referenceTypes.has(name) || slots.has(ordinal)) continue;
            // Native autogrow handles local links. A link on Chunk End can advance
            // this group even when the matching input on Chunk Start is empty.
            node.addInput(`${group}.${name}`, template.type, {localized_name: name, shape: template.shape});
            changed = true;
        }
        for (const [ordinal, index] of slots) {
            if (ordinal > last + 1) unused.push(index);
        }
    }
    for (const index of unused.sort((a, b) => b - a)) node.removeInput(index);
    changed ||= unused.length > 0;

    // Native autogrow can move an input link to a lower ordinal on disconnect.
    // Move its output name with it so downstream edges still read the same source.
    const byLink = new Map([...connected].map(([name, link]) => [link, name]));
    const aliases = new Map();
    const assigned = new Set();
    const outputs = node.outputs.filter(output => referenceTypes.has(output.name));
    for (const output of outputs) {
        const name = byLink.get(state.connected.get(output.name));
        if (name === undefined) continue;
        aliases.set(output, name);
        assigned.add(name);
    }
    for (const output of outputs) {
        if (aliases.has(output) || assigned.has(output.name) || !connected.has(output.name)) continue;
        aliases.set(output, output.name);
        assigned.add(output.name);
    }

    for (let index = node.outputs.length - 1; index >= 0; index--) {
        const output = node.outputs[index];
        if (!outputIndexes.has(output.name)) {
            node.removeOutput(index);
            changed = true;
            continue;
        }
        if (!referenceTypes.has(output.name)) continue;
        const name = aliases.get(output);
        if (name === undefined) {
            node.removeOutput(index);
            changed = true;
        } else if (output.name !== name) {
            if (output.label === output.name) output.label = name;
            output.name = output.localized_name = name;
            changed = true;
        }
    }
    for (const name of connected.keys()) {
        if (assigned.has(name)) continue;
        node.addOutput(name, referenceTypes.get(name));
        changed = true;
    }
    state.connected = connected;
    if (changed) {
        node.setSize([node.size[0], node.computeSize()[1]]);
        node.setDirtyCanvas(true, true);
    }
}

function outputIndexFor(workflow, id, slot) {
    let nodes = workflow.nodes;
    let node;
    for (const part of id.split(":")) {
        node = nodes?.find(item => String(item.id) === part);
        nodes = workflow.definitions?.subgraphs?.find(graph => graph.id === node?.type)?.nodes;
    }
    return outputIndexes.get(node?.outputs?.[slot]?.name);
}

app.registerExtension({
    name: "MNodes.H3References",
    beforeRegisterNodeDef(type, data) {
        if (data.name !== START) return;
        data.output_name.forEach((name, index) => {
            outputIndexes.set(name, index);
            if (name.startsWith("ref_")) referenceTypes.set(name, data.output[index]);
        });
        const configure = type.prototype.configure;
        type.prototype.configure = function (saved) {
            if (saved.outputs?.some((slot, index) => slot.name !== this.outputs[index]?.name)) {
                // ComfyUI restores outputs by position. Match the saved layout first
                // so its link IDs stay on the named sockets when refs are compacted.
                const defined = new Map(this.outputs.map(slot => [slot.name, slot]));
                this.outputs = saved.outputs.map(slot => defined.get(slot.name) ?? slot);
            }
            return configure.apply(this, arguments);
        };
    },
    nodeCreated(node) {
        if (node.comfyClass === END) {
            function updateStarts() {
                for (const start of node.graph?.findNodesByType(START) ?? []) startUpdates.get(start)?.();
            }
            for (const key of ["onConfigure", "onConnectionsChange", "onRemoved"]) {
                const previous = node[key];
                node[key] = function () {
                    updateStarts();
                    return previous?.apply(this, arguments);
                };
            }
            return;
        }
        if (node.comfyClass !== START) return;
        const state = { connected: new Map(), pending: false };
        function schedule() {
            if (state.pending) return;
            state.pending = true;
            // Let the native autogrow disconnect handler compact the inputs first.
            requestAnimationFrame(() => requestAnimationFrame(() => {
                state.pending = false;
                syncReferences(node, state);
            }));
        }
        const configured = node.onConfigure;
        node.onConfigure = function () {
            const result = configured?.apply(this, arguments);
            state.connected.clear();
            schedule();
            return result;
        };
        const connected = node.onConnectionsChange;
        node.onConnectionsChange = function () {
            const result = connected?.apply(this, arguments);
            schedule();
            return result;
        };
        startUpdates.set(node, schedule);
        schedule();
    },
    setup() {
        const graphToPrompt = app.graphToPrompt;
        app.graphToPrompt = async function (graph = this.rootGraph) {
            const prompt = await graphToPrompt.call(this, graph);
            // Workflow files use the visible slots. API prompts keep the Python schema's fixed indexes.
            for (const { inputs } of Object.values(prompt.output)) {
                for (const value of Object.values(inputs)) {
                    if (!Array.isArray(value) || value.length !== 2 || prompt.output[value[0]]?.class_type !== START) continue;
                    const index = outputIndexFor(prompt.workflow, String(value[0]), value[1]);
                    if (index !== undefined) value[1] = index;
                }
            }
            return prompt;
        };
    },
});
