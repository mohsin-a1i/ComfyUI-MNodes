import { api } from "/scripts/api.js";
import { onTextCommit } from "./text_input.js";

let nextList = 0;

// The widget stays a ComfyUI STRING. The browser renders and navigates its suggestions.
export function addPathAutocomplete(widget, kind, commit) {
    const list = document.createElement("datalist");
    list.id = "mnodes-paths-" + ++nextList;
    document.body.append(list);
    let request, dialog;

    async function suggest(value) {
        request?.abort();
        const query = String(value ?? "").trim().replaceAll("\\", "/");
        if (/^https?:\/\//i.test(query)) {
            list.replaceChildren();
            return;
        }
        const pending = new AbortController();
        request = pending;
        try {
            const response = await api.fetchApi("/mnodes/media/paths?" + new URLSearchParams({kind, query}), {signal: pending.signal});
            if (!response.ok) return;
            const paths = await response.json();
            if (pending.signal.aborted) return;
            list.replaceChildren(...paths.map(path => {
                const option = document.createElement("option");
                option.value = path;
                return option;
            }));
        } catch (error) {
            if (error.name !== "AbortError") console.warn("Could not load path suggestions", error);
        }
    }

    onTextCommit(widget, value => {
        if (typeof value !== "string" || !value.endsWith("/") || /^https?:\/\//i.test(value)) commit(value);
    });
    const focus = widget.options.onFocus;
    Object.assign(widget.options, {
        list: list.id,
        autocomplete: "off",
        onFocus(event) { focus(); suggest(event.currentTarget.value); },
        onInput(event) { suggest(event.currentTarget.value); },
    });

    // Classic canvas text widgets open ComfyUI's own text prompt.
    const click = widget.onClick;
    widget.onClick = function (options) {
        const {e, canvas} = options;
        if (!canvas?.prompt || !e) return click?.call(this, options);
        dialog = canvas.prompt(this.label || this.name, this.value ?? "", value => this.setValue(value, options), e);
        const input = dialog?.querySelector("input");
        if (!input) return;
        input.setAttribute("list", list.id);
        input.setAttribute("autocomplete", "off");
        input.addEventListener("input", () => suggest(input.value));
        suggest(input.value);
    };
    return () => {
        request?.abort();
        list.remove();
        if (dialog?.isConnected) dialog.close();
    };
}
