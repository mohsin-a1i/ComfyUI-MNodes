export const CROP_FIELDS = ["crop_x", "crop_y", "crop_width", "crop_height"];

// Keep the native stored crop widgets synchronized with the shared preview editor.
export function createCropEditor(surface, widgets, changed) {
    const fields = CROP_FIELDS.map(name => widgets[name]);
    for (const widget of fields) {
        widget.type = "hidden";
        widget.computeSize = () => [0, -4];
    }
    function store(values) {
        fields.forEach((widget, index) => { widget.value = values[index]; });
    }
    const selection = cropSelection(surface, ([left, top, right, bottom]) => {
        store([left, top, right - left, bottom - top].map(value => Math.round(value * 1e6) / 1e6));
        sync();
        changed();
    });
    function sync() {
        let [x, y, width, height] = fields.map(widget => Number(widget.value));
        if (![x, y, width, height].every(Number.isFinite) || x < 0 || y < 0 || x >= 1 || y >= 1 || width <= 0 || height <= 0
            || x + width > 1.000001 || y + height > 1.000001) {
            [x, y, width, height] = [0, 0, 1, 1];
        }
        // Rounding stored coordinates can put an edge a millionth outside the preview.
        width = Math.min(width, 1 - x); height = Math.min(height, 1 - y);
        store([x, y, width, height]);
        selection.set([x, y, x + width, y + height]);
    }
    return {sync, reset() { store([0, 0, 1, 1]); sync(); }, setLabel: selection.setLabel};
}

export function moveCrop(original, mode, dx, dy) {
    let [l, t, r, b] = original;
    if (mode === 'move') {
        dx = Math.max(-l, Math.min(1 - r, dx));
        dy = Math.max(-t, Math.min(1 - b, dy));
        return [l + dx, t + dy, r + dx, b + dy];
    }
    if (mode.includes('w')) l = Math.max(0, Math.min(r - .005, l + dx));
    if (mode.includes('e')) r = Math.min(1, Math.max(l + .005, r + dx));
    if (mode.includes('n')) t = Math.max(0, Math.min(b - .005, t + dy));
    if (mode.includes('s')) b = Math.min(1, Math.max(t + .005, b + dy));
    return [l, t, r, b];
}

export function cropSelection(surface, changed) {
    const box = document.createElement('div');
    Object.assign(box.style, { position: 'absolute', zIndex: '2', boxSizing: 'border-box', border: '1px dashed #fff', boxShadow: '0 0 0 2000px #0006', cursor: 'move', touchAction: 'none' });
    box.title = 'Drag corners or edges to crop; drag the center to move.';
    surface.append(box);
    let rectangle = [0, 0, 1, 1], drag;
    function begin(e, mode) {
        e.preventDefault(); e.stopPropagation();
        const bounds = surface.getBoundingClientRect();
        drag = { mode, x: e.clientX, y: e.clientY, width: bounds.width, height: bounds.height, original: [...rectangle] };
        box.setPointerCapture(e.pointerId);
    }
    box.onpointerdown = e => begin(e, 'move');
    for (const direction of ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w']) {
        const handle = document.createElement('div');
        const corner = direction.length === 2;
        Object.assign(handle.style, {position: 'absolute', width: '20px', height: '20px', cursor: `${direction}-resize`, touchAction: 'none', zIndex: '1'});
        if (direction.includes('w')) handle.style.left = '0';
        else if (direction.includes('e')) handle.style.right = '0';
        else { handle.style.left = '50%'; handle.style.transform = 'translateX(-50%)'; }
        if (direction.includes('n')) handle.style.top = '0';
        else if (direction.includes('s')) handle.style.bottom = '0';
        else { handle.style.top = '50%'; handle.style.transform = 'translateY(-50%)'; }
        const mark = document.createElement('div');
        Object.assign(mark.style, {position: 'absolute', boxSizing: 'border-box', pointerEvents: 'none', filter: 'drop-shadow(0 0 1px #000)'});
        if (corner) {
            Object.assign(mark.style, {inset: '1px', borderStyle: 'solid', borderColor: '#fff', borderWidth: '0'});
            if (direction.includes('n')) mark.style.borderTopWidth = '3px';
            if (direction.includes('s')) mark.style.borderBottomWidth = '3px';
            if (direction.includes('w')) mark.style.borderLeftWidth = '3px';
            if (direction.includes('e')) mark.style.borderRightWidth = '3px';
        } else if (direction === 'n' || direction === 's') {
            Object.assign(mark.style, {left: '0', right: '0', height: '3px', background: '#fff'});
            mark.style[direction === 'n' ? 'top' : 'bottom'] = '1px';
        } else {
            Object.assign(mark.style, {top: '0', bottom: '0', width: '3px', background: '#fff'});
            mark.style[direction === 'w' ? 'left' : 'right'] = '1px';
        }
        handle.append(mark);
        handle.onpointerdown = e => begin(e, direction);
        box.append(handle);
    }
    const label = document.createElement('div');
    label.setAttribute('data-crop-resolution', '');
    Object.assign(label.style, {position:'absolute', left:'8px', bottom:'8px', padding:'3px 6px',
        borderRadius:'3px', background:'#000a', color:'#fff', font:'12px monospace',
        pointerEvents:'none', whiteSpace:'nowrap'});
    box.append(label);
    box.onpointermove = e => {
        if (!drag || !drag.width || !drag.height) return;
        changed(moveCrop(drag.original, drag.mode, (e.clientX - drag.x) / drag.width, (e.clientY - drag.y) / drag.height));
    };
    box.onpointerup = box.onpointercancel = () => { drag = null; };
    return {
        setLabel(text) { label.textContent = text; label.style.display = text ? 'block' : 'none'; },
        set(value) {
            rectangle = value;
            const [l, t, r, b] = value;
            Object.assign(box.style, { left: `${l * 100}%`, top: `${t * 100}%`, width: `${(r-l) * 100}%`, height: `${(b-t) * 100}%` });
        },
    };
}
