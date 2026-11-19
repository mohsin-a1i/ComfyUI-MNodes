import { api } from "/scripts/api.js";

// Keep the native text widget and prompt; add suggestions only while editing it.
export function addPathAutocomplete(widget, kind) {
    const previous = widget.onPointerDown;
    let dialog;
    widget.onPointerDown = function (pointer, node, canvas) {
        const event = pointer?.eDown;
        if (!event || !canvas?.prompt) return previous?.apply(this, arguments) || false;
        if (dialog?.isConnected) return true;
        dialog = canvas.prompt(widget.label || widget.name, widget.value || "", value => {
            widget.value = value;
            widget.callback?.(value, canvas, node);
            node.graph?.change();
            node.setDirtyCanvas(true, true);
        }, event);
        dialog.classList.add("litegraph", "litesearchbox", "rounded");
        const input = dialog.querySelector("input.value");
        const helper = document.createElement("div");
        helper.className = "helper";
        helper.setAttribute("role", "listbox");
        dialog.append(helper);
        let controller, selected = -1, choices = [];
        const close = dialog.close.bind(dialog);
        dialog.close = () => { controller?.abort(); close(); dialog = undefined; };
        function choose(value) {
            input.value = value;
            dialog.is_modified = true;
            if (value.endsWith("/")) { input.focus(); suggest(); }
            else dialog.querySelector("button").click();
        }
        async function suggest() {
            controller?.abort();
            helper.replaceChildren();
            choices = []; selected = -1;
            const query = input.value.trim().replaceAll("\\", "/");
            if (/^https?:\/\//i.test(query)) return;
            const pending = new AbortController();
            controller = pending;
            try {
                const response = await api.fetchApi("/mnodes/media/paths?" + new URLSearchParams({kind, query}), {signal: pending.signal});
                if (!response.ok) return;
                const paths = await response.json();
                if (pending.signal.aborted || !dialog?.isConnected) return;
                for (const path of paths) {
                    const item = document.createElement("div");
                    item.className = "litegraph lite-search-item" + (path.endsWith("/") ? " is-dir" : "");
                    item.textContent = path;
                    item.setAttribute("role", "option");
                    item.addEventListener("mousedown", event => event.preventDefault());
                    item.addEventListener("click", () => choose(path));
                    helper.append(item);
                    choices.push({path, item});
                }
            } catch (error) {
                if (error.name !== "AbortError") console.warn("Could not load path suggestions", error);
            }
        }
        input.addEventListener("input", suggest);
        input.addEventListener("keydown", event => {
            if ((event.key === "ArrowDown" || event.key === "ArrowUp") && choices.length) {
                event.preventDefault(); event.stopImmediatePropagation();
                if (selected >= 0) choices[selected].item.removeAttribute("aria-selected");
                selected = (selected + (event.key === "ArrowDown" ? 1 : -1) + choices.length) % choices.length;
                choices[selected].item.setAttribute("aria-selected", "true");
                choices[selected].item.scrollIntoView({block: "nearest"});
            } else if ((event.key === "Enter" || event.key === "Tab") && selected >= 0) {
                event.preventDefault(); event.stopImmediatePropagation();
                choose(choices[selected].path);
            }
        }, true);
        suggest();
        return true;
    };
    return () => { if (dialog?.isConnected) dialog.close(); };
}
