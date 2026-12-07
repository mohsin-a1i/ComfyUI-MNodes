import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {runInNewContext} from "node:vm";
import {onTextCommit} from "../web/shared/text_input.js";

const requests = [], lists = [], commits = [];
const api = {
    fetchApi(url, {signal}) {
        return new Promise(resolve => requests.push({url, signal, resolve}));
    },
};
const document = {
    body: {append: list => lists.push(list)},
    createElement: () => ({
        replaceChildren(...children) { this.children = children; },
        remove() { this.removed = true; },
    }),
};
const code = readFileSync(new URL("../web/shared/path_autocomplete.js", import.meta.url), "utf8");
const addPathAutocomplete = runInNewContext(
    code.replace(/^import .*$/gm, "").replace("export function", "function") + "\naddPathAutocomplete;",
    {api, document, onTextCommit, AbortController, URLSearchParams});
const widget = {options: {}, value: ""};
const close = addPathAutocomplete(widget, "video", value => commits.push(value));

assert.equal(widget.options.list, lists[0].id, "Suggestions are attached through the native input's list attribute");
const edit = value => {
    widget.value = value;
    widget.callback(value);
    widget.options.onInput({currentTarget: widget});
};
widget.options.onFocus({currentTarget: widget});
edit("input\\vi");
assert.equal(requests[0].signal.aborted, true);
assert.equal(new URLSearchParams(requests[1].url.split("?")[1]).get("query"), "input/vi");
requests[1].resolve({ok: true, json: async () => ["input/video/", "input/visit.mp4"]});
await new Promise(setImmediate);
assert.equal(lists[0].children[1].value, "input/visit.mp4");
assert.deepEqual(commits, [], "Typing fetches suggestions without identifying partial sources");

edit("input/video/");
widget.options.onChange({currentTarget: widget});
assert.deepEqual(commits, [], "A directory selection only navigates suggestions");

edit("https://example.com/video.mp4");
assert.equal(requests.length, 3, "URLs do not request local suggestions");
assert.equal(lists[0].children.length, 0);
widget.options.onChange({currentTarget: widget});
widget.options.onBlur();
assert.deepEqual(commits, ["https://example.com/video.mp4"]);
close();
assert.equal(lists[0].removed, true);
console.log("Native source suggestions preserve open text entry and cancel outdated lookups.");
