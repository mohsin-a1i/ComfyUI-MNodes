import { app } from '/scripts/app.js';

const MAX_LORAS = 32;
const MARGIN = 15;
const ARROW_SIZE = 12;
const STRENGTH_STEP = .05;
// Offsets are measured from the widget's right edge; widths define click areas.
const CONTROLS = {
    remove: { offset: 10, width: 20 },
    increase: { offset: 30, width: 20 },
    strength: { offset: 65, width: 50 },
    decrease: { offset: 100, width: 20 },
};

function loraLayout(width) {
    const right = width - MARGIN;
    return {
        remove: right - CONTROLS.remove.offset,
        increase: right - CONTROLS.increase.offset,
        strength: right - CONTROLS.strength.offset,
        decrease: right - CONTROLS.decrease.offset,
        label: MARGIN + 20,
        name: MARGIN + 50,
        emptyPrevious: MARGIN + 10,
        pickerEnd: right - CONTROLS.decrease.offset - CONTROLS.decrease.width / 2,
    };
}

function drawArrow(ctx, x, y, direction) {
    ctx.beginPath();
    ctx.moveTo(x + direction * ARROW_SIZE * 3 / 8, y);
    ctx.lineTo(x - direction * ARROW_SIZE * 3 / 8, y - ARROW_SIZE / 2);
    ctx.lineTo(x - direction * ARROW_SIZE * 3 / 8, y + ARROW_SIZE / 2);
    ctx.closePath();
    ctx.fill();
}

app.registerExtension({
    name: 'MNodes.H3LoRAs',
    beforeRegisterNodeDef(type, data) {
        if (!['MNodesH3ChunkedRef2VA', 'MNodesH3PrepareModel'].includes(data.name)) return;
        const created = type.prototype.onNodeCreated;
        const names = data.input?.required?.loras?.[1]?.lora_names ?? [];
        type.prototype.onNodeCreated = function () {
            created?.apply(this, arguments);
            const node = this;
            const storage = node.widgets?.find(widget => widget.name === 'loras');
            if (!storage) return;
            storage.type = 'hidden';
            storage.hidden = true;
            storage.computeSize = () => [0, -4];

            let rows = [];
            const widgets = [];
            function save() {
                storage.value = JSON.stringify(rows);
                node.graph?.change();
                node.setDirtyCanvas(true, true);
            }
            function rowWidget(index) {
                const settings = rows[index];
                const height = LiteGraph.NODE_WIDGET_HEIGHT ?? 20;
                let pressedControl = null, rowY = 0;
                function setStrength(value) {
                    if (String(value).trim() && Number.isFinite(Number(value))) {
                        settings.strength = Math.max(-10, Math.min(10, Number(value)));
                        save();
                    }
                }
                return {
                    name: `lora_row_${index}`,
                    type: 'custom',
                    y: 0,
                    serialize: false,
                    options: { serialize: false },
                    computeSize(width) { return [width, height]; },
                    draw(ctx, _node, width, y) {
                        rowY = y;
                        const layout = loraLayout(width);
                        ctx.save();
                        ctx.fillStyle = LiteGraph.WIDGET_BGCOLOR;
                        ctx.strokeStyle = LiteGraph.WIDGET_OUTLINE_COLOR;
                        ctx.beginPath();
                        ctx.roundRect(MARGIN, y, width - 2 * MARGIN, height, height / 2);
                        ctx.fill();
                        ctx.stroke();

                        const middle = y + height / 2;

                        ctx.fillStyle = LiteGraph.WIDGET_TEXT_COLOR;
                        ctx.textBaseline = 'middle';

                        if (settings) {
                            ctx.textAlign = 'center';
                            ctx.fillText('\u00d7', layout.remove, middle);
                            drawArrow(ctx, layout.increase, middle, 1);
                            ctx.fillText(settings.strength.toFixed(2), layout.strength, middle);
                            drawArrow(ctx, layout.decrease, middle, -1);
                        } else {
                            drawArrow(ctx, layout.remove, middle, 1);
                            drawArrow(ctx, layout.emptyPrevious, middle, -1);
                        }

                        ctx.textAlign = 'left';
                        if (settings?.name) {
                            let truncatedName = settings.name;
                            const availableSpace = Math.max(0, layout.pickerEnd - layout.name);
                            if (ctx.measureText(settings.name).width > availableSpace) {
                                while (truncatedName.length && ctx.measureText(truncatedName + '\u2026').width > availableSpace) {
                                    truncatedName = truncatedName.slice(0, -1);
                                }
                                truncatedName += '\u2026';
                            }
                            
                            ctx.fillText(truncatedName, layout.name, middle);
                        }

                        ctx.fillStyle = LiteGraph.WIDGET_SECONDARY_TEXT_COLOR;
                        ctx.fillText('lora', layout.label, middle);
                        ctx.restore();
                    },
                    mouse(event, [x, y]) {
                        const layout = loraLayout(node.size[0]);
                        let target = null;
                        if (x >= MARGIN && x <= node.size[0] - MARGIN && y >= rowY && y < rowY + height) {
                            if (settings) {
                                target = Object.keys(CONTROLS).find(name =>
                                    x >= layout[name] - CONTROLS[name].width / 2 &&
                                    x < layout[name] + CONTROLS[name].width / 2) ?? null;
                            }
                            if (!target && (!settings || x < layout.pickerEnd)) target = 'picker';
                        }
                        if (event.type === 'pointercancel') { pressedControl = null; return false; }
                        if (event.type === 'pointerdown' && event.button === 0) {
                            pressedControl = target;
                            return target !== null;
                        }
                        if (event.type !== 'pointerup' || !pressedControl) return false;
                        const pressed = pressedControl;
                        pressedControl = null;
                        if (target !== pressed) return true;
                        if (target === 'remove') {
                            rows.splice(index, 1);
                            save();
                            render();
                        } else if (target === 'increase' || target === 'decrease') {
                            const step = target === 'increase' ? STRENGTH_STEP : -STRENGTH_STEP;
                            setStrength((settings.strength + step).toFixed(2));
                        } else if (target === 'strength') {
                            app.canvas.prompt('Model strength', settings.strength, setStrength, event);
                        } else if (target === 'picker' && names.length) {
                            new LiteGraph.ContextMenu(names, {
                                event,
                                className: 'dark',
                                scale: Math.max(1, app.canvas?.ds?.scale ?? 1),
                                callback(name) {
                                    rows[index] = { name, strength: settings?.strength ?? 1 };
                                    save();
                                    render();
                                },
                            });
                        }
                        return true;
                    },
                };
            }
            function render() {
                for (const widget of widgets) node.removeWidget(widget);
                widgets.length = 0;
                const count = Math.min(rows.length + 1, MAX_LORAS);
                for (let index = 0; index < count; index++) {
                    const widget = node.addCustomWidget(rowWidget(index));
                    widgets.push(widget);
                    node.widgets.splice(node.widgets.indexOf(widget), 1);
                    node.widgets.splice(node.widgets.indexOf(storage) + 1 + index, 0, widget);
                }
                const minimum = node.computeSize()[1];
                if (node.size[1] < minimum) node.setSize([node.size[0], minimum]);
                node.setDirtyCanvas(true, true);
            }
            function restore() {
                try {
                    const saved = JSON.parse(storage.value || '[]');
                    rows = Array.isArray(saved) ? saved.slice(0, MAX_LORAS)
                        .filter(row => row && typeof row.name === 'string' && row.name)
                        .map(row => ({ name: row.name, strength: Number.isFinite(row.strength) ? row.strength : 1 })) : [];
                } catch {
                    rows = [];
                }
                render();
            }
            const configured = node.onConfigure;
            node.onConfigure = function () {
                configured?.apply(this, arguments);
                restore();
            };
            restore();
        };
    },
});
