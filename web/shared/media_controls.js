const fraction = (value, max) => max > 0 ? Math.max(0, Math.min(1, value / max)) : 0;

export function createSeekBar(label, seek, changeTrim) {
    const track = document.createElement('div');
    Object.assign(track.style, {position:'relative', height:'36px', flex:'1 1 0', minWidth:'0', margin:'0 9px', touchAction:'none'});
    const bar = () => {
        const layer = document.createElement('div');
        Object.assign(layer.style, {position:'absolute', top:changeTrim ? '27px' : '16px', height:'5px', borderRadius:'0', pointerEvents:'none'});
        return layer;
    };
    const rail = bar(), selected = bar(), progress = bar();
    rail.style.borderRadius = '3px';
    Object.assign(rail.style, {left:'0', right:'0', background:'var(--border-color, #555)'});
    selected.style.background = 'var(--comfy-input-bg, #333)';
    progress.style.background = 'var(--input-text, #ddd)';
    track.append(rail);
    if (changeTrim) track.append(selected);
    track.append(progress);

    let minimum = 0, maximum = 0, pointer, dragging, grabOffset = 0;
    const clamp = value => Math.max(minimum, Math.min(maximum, value));
    function slider(name, change, step, styles) {
        const handle = document.createElement('button');
        handle.type = 'button';
        handle.title = name;
        handle.setAttribute('role', 'slider');
        handle.setAttribute('aria-label', name);
        Object.assign(handle.style, {position:'absolute', appearance:'none', padding:'0', border:'0',
            boxShadow:'none', cursor:'ew-resize', touchAction:'none', ...styles});
        handle.onpointerdown = event => {
            if (handle.disabled || event.button !== 0) return;
            event.preventDefault();
            event.stopPropagation();
            handle.focus();
            pointer = event.pointerId;
            dragging = change;
            grabOffset = change === seek ? 0 : Number(handle.getAttribute('aria-valuenow')) - pointerTime(event);
            track.setPointerCapture(pointer);
            if (change === seek) fromPointer(event);
        };
        handle.onkeydown = event => {
            if (handle.disabled) return;
            const value = Number(handle.getAttribute('aria-valuenow'));
            const amount = event.shiftKey ? 1 : step;
            const times = {ArrowLeft:value-amount, ArrowDown:value-amount, ArrowRight:value+amount, ArrowUp:value+amount,
                Home:minimum, End:maximum, PageUp:value+(maximum-minimum)/10, PageDown:value-(maximum-minimum)/10};
            if (!(event.key in times)) return;
            event.preventDefault();
            event.stopPropagation();
            change(clamp(times[event.key]), true);
        };
        track.append(handle);
        return handle;
    }
    const cursor = slider(label, seek, .01, {inset:'0', width:'100%', background:'transparent'});
    const trim = changeTrim && ['start_time', 'end_time'].map((name, index) => slider(index ? 'End time' : 'Start time',
        (time, immediate) => changeTrim(name, time, immediate), .001, {top:'4px', width:'16px', height:'18px',
            borderRadius:'2px', clipPath:'polygon(0 0, 100% 0, 100% 65%, 50% 100%, 0 65%)',
            background:'var(--input-text, #ddd)', transform:'translateX(-50%)', zIndex:'1'}));
    function pointerTime(event) {
        const bounds = track.getBoundingClientRect();
        return bounds.width > 0 ? minimum + (event.clientX - bounds.left) / bounds.width * (maximum - minimum) : minimum;
    }
    function fromPointer(event, immediate = false) { dragging(clamp(pointerTime(event) + grabOffset), immediate); }
    track.onpointermove = event => { if (dragging && event.pointerId === pointer) fromPointer(event); };
    track.onpointerup = event => {
        if (dragging && event.pointerId === pointer && dragging !== seek) {
            fromPointer(event, true);
        }
        dragging = null;
    };
    track.onpointercancel = event => { if (event.pointerId === pointer) dragging = null; };
    track.onlostpointercapture = event => { if (event.target === track && event.pointerId === pointer) dragging = null; };

    function setValue(handle, value) {
        handle.disabled = maximum <= minimum;
        handle.setAttribute('aria-valuemin', String(minimum));
        handle.setAttribute('aria-valuemax', String(maximum));
        handle.setAttribute('aria-valuenow', String(value));
        handle.setAttribute('aria-valuetext', `${value.toFixed(3)} seconds`);
    }
    function fill(layer, start, end) {
        layer.style.left = `${fraction(start - minimum, maximum - minimum) * 100}%`;
        layer.style.width = `${fraction(Math.max(0, end - start), maximum - minimum) * 100}%`;
    }
    function update(value, max, {min = 0, start = min, end = max, seekable = true} = {}) {
        minimum = min;
        maximum = Number.isFinite(max) ? Math.max(min, max) : min;
        const position = Number.isFinite(value) ? clamp(value) : min;
        setValue(cursor, position);
        cursor.disabled ||= !seekable;
        if (trim) {
            for (const [index, edge] of [start, end].entries()) {
                setValue(trim[index], clamp(edge));
                trim[index].style.left = `${fraction(edge - minimum, maximum - minimum) * 100}%`;
            }
            fill(selected, start, end);
        }
        fill(progress, start, Math.min(end, position));
    }
    update(0, 0);
    return {track, update};
}

const icons = {
    play:'<path d="M8 5v14l11-7z" fill="currentColor" stroke="none"/>',
    pause:'<path d="M9 5v14m6-14v14" stroke-width="3"/>',
    volume:'<path d="M11 5 6 9H3v6h3l5 4zM15 9a4 4 0 0 1 0 6m3-9a8 8 0 0 1 0 12"/>',
    muted:'<path d="M11 5 6 9H3v6h3l5 4zM16 9l6 6m0-6-6 6"/>',
};

export function setMediaIcon(button, icon, label) {
    if (button.title === label) return;
    button.title = label;
    button.setAttribute('aria-label', label);
    button.innerHTML = `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${icons[icon]}</svg>`;
}

export function mediaButton(icon, label) {
    const button = document.createElement('button');
    button.type = 'button';
    button.style.cssText = 'display:grid;place-items:center;flex:0 0 32px;width:32px;height:30px;padding:0;appearance:none;background:transparent;border:0;box-shadow:none;color:inherit;cursor:pointer';
    setMediaIcon(button, icon, label);
    return button;
}
