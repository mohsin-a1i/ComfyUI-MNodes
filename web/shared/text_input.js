// Nodes 2.0 calls widget callbacks on every keystroke. Handle committed text
// through the input's change event and keep the callback for canvas edits.
export function onTextCommit(widget, commit) {
    let editing = false;
    widget.options.onFocus = () => { editing = true; };
    widget.options.onBlur = () => { editing = false; };
    widget.options.onChange = event => commit(event.currentTarget.value);
    const previous = widget.callback;
    widget.callback = function (value) {
        previous?.apply(this, arguments);
        if (!editing) commit(value);
    };
}
