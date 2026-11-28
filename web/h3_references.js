import { app } from "/scripts/app.js";

const WINDOW = "MNodesH3ChunkWindow";
const REFERENCE = /^(ref_images|ref_videos|ref_video_audios|ref_audios)\.(ref_(?:image|video|video_audio|audio)_(\d+))$/;
const INPUT = 1;
const referenceTypes = new Map();
const outputIndexes = new Map();

function syncReferences(node, state) {
    const groups = new Map();
    for (const [index, input] of node.inputs.entries()) {
        const match = REFERENCE.exec(input.name);
        if (!match) continue;
        const [_, group, name, ordinal] = match;
        if (!groups.has(group)) groups.set(group, []);
        groups.get(group).push({ index, input, name, ordinal: Number(ordinal) });
    }

    const connected = new Map();
    const unused = [];
    for (const [group, slots] of groups) {
        slots.sort((a, b) => a.ordinal - b.ordinal);
        const last = slots.findLast(slot => slot.input.link != null)?.ordinal ?? -1;
        const gap = slots.find(slot => slot.ordinal < last && slot.input.link == null);
        if (gap && node.comfyDynamic?.autogrow?.[group]) {
            // Older saves can have an empty slot before a linked one. Ask native
            // autogrow to compact it using its normal disconnect behavior.
            const links = slots.map(slot => slot.input.link ?? "").join(",");
            if (state.gaps.get(group) !== links) {
                state.gaps.set(group, links);
                node.onConnectionsChange(INPUT, gap.index, false, null, gap.input);
                return;
            }
        } else {
            state.gaps.delete(group);
        }
        for (const { index, input, name, ordinal } of slots) {
            if (input.link != null) connected.set(name, input.link);
            else if (ordinal > last + 1) unused.push(index);
        }
    }
    for (const index of unused.sort((a, b) => b - a)) node.removeInput(index);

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

    let changed = unused.length > 0;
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
        if (data.name !== WINDOW) return;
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
        if (node.comfyClass !== WINDOW) return;
        const state = { connected: new Map(), gaps: new Map(), pending: false };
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
            state.gaps.clear();
            schedule();
            return result;
        };
        const connected = node.onConnectionsChange;
        node.onConnectionsChange = function () {
            const result = connected?.apply(this, arguments);
            schedule();
            return result;
        };
        schedule();
    },
    setup() {
        const graphToPrompt = app.graphToPrompt;
        app.graphToPrompt = async function (graph = this.rootGraph) {
            const prompt = await graphToPrompt.call(this, graph);
            // Workflow files use the visible slots. API prompts keep the Python schema's fixed indexes.
            for (const { inputs } of Object.values(prompt.output)) {
                for (const value of Object.values(inputs)) {
                    if (!Array.isArray(value) || value.length !== 2 || prompt.output[value[0]]?.class_type !== WINDOW) continue;
                    const index = outputIndexFor(prompt.workflow, String(value[0]), value[1]);
                    if (index !== undefined) value[1] = index;
                }
            }
            return prompt;
        };
    },
});
