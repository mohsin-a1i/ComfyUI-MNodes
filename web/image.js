import { app } from "/scripts/app.js";
import { api } from "/scripts/api.js";
import { addPathAutocomplete } from "./shared/path_autocomplete.js";
import { CROP_FIELDS, createCropEditor } from "./shared/crop_selection.js";
import { getResizeGeometry, normalizeResizeWidgets } from "./shared/resize.js";
import { fitPreview, previewHeight } from "./shared/preview_layout.js";

app.registerExtension({
    name: "MNodes.Image",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData.name !== "MNodesLoadImage") return;
        const original = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            original?.apply(this, arguments);
            const node = this;
            const widgets = Object.fromEntries((node.widgets || []).map(widget => [widget.name, widget]));
            const source = widgets.source;
            if (!source || CROP_FIELDS.some(name => !widgets[name])) return;
            const closeAutocomplete = addPathAutocomplete(source, "image");
            const screen = document.createElement("div");
            Object.assign(screen.style, {position: "relative", width: "100%", height: "100%", overflow: "hidden", display: "none"});
            const surface = document.createElement("div");
            Object.assign(surface.style, {position: "absolute", overflow: "hidden", display: "none", zIndex: "1", pointerEvents: "auto"});
            screen.append(surface);
            let info, preview, generation = 0, geometryRevision = 0, previewRevision = 0, geometryTimer;
            let configuring = false, requestedSource, disposed = false, uploading = false;
            const selection = createCropEditor(surface, widgets, () => {
                syncCrop(); node.graph?.change(); node.setDirtyCanvas(true, true);
            });
            function syncCrop(update = true) {
                selection.sync();
                if (!info) return selection.setLabel("");
                if (update) updateGeometry();
            }
            function fit() {
                if (!info || !preview?.complete || !preview.naturalWidth || !screen.clientWidth || !screen.clientHeight) return;
                fitPreview(screen, preview, surface, info.width, info.height);
                syncCrop(false);
            }
            function clearPreview() {
                preview?.remove();
                preview = undefined;
                screen.style.display = "none";
                screen.style.minHeight = "0";
                surface.style.display = "none";
                panel.style.display = "none";
            }
            const observer = new ResizeObserver(fit); observer.observe(screen);
            const picker = document.createElement("input");
            picker.type = "file"; picker.accept = "image/*"; picker.hidden = true;
            const upload = node.addWidget("button", "choose image to upload", "", () => { if (!uploading) picker.click(); }, {serialize: false});
            upload.serialize = false;
            const status = document.createElement("div");
            Object.assign(status.style, {fontSize: "12px", color: "var(--input-text, #ddd)", display: "none"});
            const panel = document.createElement("div");
            Object.assign(panel.style, {display: "none", flexDirection: "column", width: "100%", height: "100%"});
            Object.assign(screen.style, {flex: "0 0 auto"});
            panel.append(picker, screen, status);
            const height = () => preview && info ? previewHeight(node.size[0], info.width, info.height) + (status.textContent ? 20 : 0)
                : status.textContent ? 20 : 0;
            node.addDOMWidget("image_preview", "image-preview", panel, {serialize: false, getMinHeight: height, getMaxHeight: height});
            function report(message) {
                if (status.textContent === (message || "")) return;
                status.textContent = message || "";
                status.style.display = message ? "block" : "none";
                panel.style.display = preview || message ? "flex" : "none";
                node.setSize(node.computeSize());
            }
            function loadPreview() {
                const current = generation, revision = ++previewRevision;
                const query = new URLSearchParams({source: String(requestedSource || "")});
                const candidate = document.createElement("img");
                candidate.alt = "";
                Object.assign(candidate.style, {position: "absolute"});
                candidate.onload = () => {
                    if (current !== generation || revision !== previewRevision || disposed) return candidate.remove();
                    const first = !preview;
                    preview?.remove(); preview = candidate;
                    screen.insertBefore(candidate, surface);
                    screen.style.display = "block"; panel.style.display = "flex";
                    fit();
                    if (first) {
                        const minimum = node.computeSize();
                        node.setSize([node.size[0], Math.max(node.size[1], minimum[1])]);
                    }
                };
                candidate.onerror = () => {
                    if (current !== generation || revision !== previewRevision || disposed) return candidate.remove();
                    candidate.remove(); report("Could not load image preview.");
                };
                candidate.src = api.apiURL("/mnodes/media/image-preview?" + query);
            }
            function updateGeometry() {
                const current = ++geometryRevision;
                clearTimeout(geometryTimer);
                geometryTimer = setTimeout(async () => {
                    if (!info || disposed) return;
                    try {
                        const size = await getResizeGeometry("image", info.width, info.height, widgets);
                        if (current !== geometryRevision || disposed) return;
                        selection.setLabel(`${size.width} x ${size.height} px`);
                        report("");
                    } catch (error) {
                        if (current === geometryRevision && !disposed) { selection.setLabel(""); report(error.message); }
                    }
                }, 120);
            }
            async function identify(value, resetCrop = false) {
                const current = ++generation; geometryRevision++; previewRevision++; clearTimeout(geometryTimer);
                requestedSource = value; info = undefined;
                clearPreview(); report("");
                if (typeof value !== "string" || !value) return;
                try {
                    const query = new URLSearchParams({source: value});
                    const response = await api.fetchApi("/mnodes/media/image-info?" + query);
                    const data = await response.json();
                    if (!response.ok) throw new Error(data.error || "Could not inspect image.");
                    if (current !== generation || disposed) return;
                    info = data;
                    if (resetCrop) selection.reset();
                    syncCrop();
                    loadPreview();
                    node.setDirtyCanvas(true, true);
                } catch (error) {
                    if (current === generation && !disposed) report(error.message);
                }
            }
            async function uploadImage(file) {
                if (!file || uploading) return;
                uploading = true; upload.disabled = true; report("");
                try {
                    const body = new FormData(); body.append("image", file, file.name || "pasted.png");
                    body.append("type", "input"); body.append("subfolder", "image");
                    const response = await api.fetchApi("/upload/image", {method: "POST", body});
                    if (!response.ok) throw new Error("Image upload failed.");
                    const saved = await response.json();
                    if (disposed) return;
                    const value = `input/${saved.subfolder ? saved.subfolder + "/" : ""}${saved.name}`;
                    source.value = value; source.callback?.(value); node.graph?.change();
                } catch (error) { if (!disposed) report(error.message); }
                finally { uploading = false; upload.disabled = false; }
            }
            picker.onchange = () => { uploadImage(picker.files?.[0]); picker.value = ""; };
            function pasteImage(event) {
                if (event.target?.closest?.('input, textarea, [contenteditable="true"]')) return;
                const selected = app.canvas?.selectedItems ?? Object.values(app.canvas?.selected_nodes ?? {});
                const nodes = Array.from(selected);
                if (!panel.contains(event.target) && (nodes.length !== 1 || nodes[0] !== node)) return;
                const clipboard = event.clipboardData;
                const file = Array.from(clipboard?.files ?? []).find(item => item.type.startsWith("image/"))
                    ?? Array.from(clipboard?.items ?? []).find(item => item.kind === "file" && item.type.startsWith("image/"))?.getAsFile();
                if (!file) return;
                event.preventDefault(); event.stopImmediatePropagation(); uploadImage(file);
            }
            window.addEventListener("paste", pasteImage, true);
            const callback = source.callback;
            source.callback = function (value) { callback?.apply(this, arguments); identify(value, !configuring && value !== requestedSource); };
            for (const widget of [widgets.megapixels, widgets.format].filter(Boolean)) {
                const previous = widget.callback;
                widget.callback = function () { previous?.apply(this, arguments); if (!configuring) updateGeometry(); };
            }
            const configured = node.onConfigure;
            node.onConfigure = function () {
                configuring = true;
                try { configured?.apply(this, arguments); } finally { configuring = false; }
                normalizeResizeWidgets(widgets);
                syncCrop(); identify(source.value);
            };
            const executed = node.onExecuted;
            node.onExecuted = function (message) {
                executed?.apply(this, arguments);
                if (!source.value && message.mn_image_source?.[0]) identify(message.mn_image_source[0]);
            };
            const removed = node.onRemoved;
            node.onRemoved = function () {
                disposed = true; generation++; geometryRevision++; previewRevision++; clearTimeout(geometryTimer); observer.disconnect(); closeAutocomplete();
                window.removeEventListener("paste", pasteImage, true); removed?.apply(this, arguments);
            };
            syncCrop(); identify(source.value);
            node.setSize([Math.max(node.size[0], 400), node.computeSize()[1]]);
        };
    },
});
