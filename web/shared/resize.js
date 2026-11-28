import { api } from "/scripts/api.js";
import { CROP_FIELDS } from "./crop_selection.js";

export function normalizeResizeWidgets(widgets) {
    if (widgets.megapixels && (widgets.megapixels.value == null || widgets.megapixels.value === "")) {
        widgets.megapixels.value = 0;
    }
    if (widgets.format && (widgets.format.value == null || widgets.format.value === "")) {
        widgets.format.value = "none";
    }
}

export function resizeParams(widgets, query = new URLSearchParams()) {
    normalizeResizeWidgets(widgets);
    for (const name of [...CROP_FIELDS, "megapixels", "format"]) {
        if (widgets[name]) query.set(name, String(widgets[name].value));
    }
    return query;
}

export async function getResizeGeometry(kind, width, height, widgets) {
    const query = resizeParams(widgets);
    query.set("kind", kind);
    query.set("width", String(width));
    query.set("height", String(height));
    const response = await api.fetchApi("/mnodes/media/geometry?" + query);
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Could not calculate the output resolution.");
    return result;
}
