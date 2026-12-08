"""Render native MRA projections and an offline 3D view of direct TopBrain ECA labels."""

import base64
import json
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch


CONTEXT = "#7192ae"
ECA = "#fb5e9b"
REFERENCE = "#38d6c4"
AGREEMENT = "#f9d477"
MIXED = "#a487ff"
ATLAS_ECA = "#d99bff"
ATLAS_OTHER = "#74a5fc"
ECA_CODES = (35, 36, 37, 38, 39, 40, 41, 42)


def _mask(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "bui":
        raise ValueError(f"The {name} must be an integer mask of shape {shape}.")
    return array > 0


def _write_png(path, case, volume, spacing, context, candidate, reference, mixed):
    axial = volume.max(axis=0)
    finite = axial[np.isfinite(axial)]
    low, high = np.percentile(finite, (2, 99.6)) if finite.size else (0, 1)
    if low >= high:
        high = low + 1
    slices = np.count_nonzero(candidate, axis=(1, 2))
    selected = int(slices.argmax()) if slices.any() else volume.shape[0] // 2

    figure = Figure(figsize=(14.4, 7.2), dpi=180, facecolor="#f3f6fa")
    layout = figure.add_gridspec(2, 3, left=0.045, right=0.97, bottom=0.145, top=0.79,
                                 wspace=0.14, hspace=0.30)
    axes = [figure.add_subplot(layout[:, 0]), figure.add_subplot(layout[:, 1]),
            figure.add_subplot(layout[0, 2]), figure.add_subplot(layout[1, 2])]
    colors = np.asarray([
        (0, 0, 0, 0), to_rgba(CONTEXT, 0.39), to_rgba(MIXED, 0.94), to_rgba(REFERENCE, 0.83),
        to_rgba(ECA, 0.94), to_rgba(AGREEMENT, 0.94),
    ])
    shared = candidate & reference if reference is not None else None

    def draw(axis, image, title, aspect, origin, selection):
        labels = np.zeros(image.shape, dtype=np.uint8)
        for code, mask in enumerate((context, mixed, reference, candidate, shared), start=1):
            if mask is not None:
                labels[selection(mask)] = code
        axis.imshow(image, vmin=low, vmax=high, cmap="gray", origin=origin,
                    interpolation="nearest", aspect=aspect)
        axis.imshow(colors[labels], origin=origin, interpolation="nearest", aspect=aspect)
        axis.set_title(title, loc="left", fontsize=11, weight="bold", color="#23374d", pad=9)
        axis.set_axis_off()

    draw(axes[0], axial, "Axial maximum-intensity projection", spacing[1] / spacing[2],
         "upper", lambda mask: mask.any(axis=0))
    draw(axes[1], volume[selected], f"Native axial slice {selected}", spacing[1] / spacing[2],
         "upper", lambda mask: mask[selected])
    draw(axes[2], volume.max(axis=1), "Projection along native y", spacing[0] / spacing[2],
         "lower", lambda mask: mask.any(axis=1))
    draw(axes[3], volume.max(axis=2), "Projection along native x", spacing[0] / spacing[1],
         "lower", lambda mask: mask.any(axis=2))

    figure.text(0.045, 0.947, f"Case {case}  |  Direct TopBrain ECA components", va="top",
                color="#16283a", fontsize=24, weight="bold")
    summary = f"{int(slices.sum()):,} voxels in ECA candidate components across {np.count_nonzero(slices)} native slices"
    legend = [("ECA candidate component", ECA), ("Other segmented vessel", CONTEXT)]
    if mixed is not None and mixed.any():
        legend.append(("Mixed-evidence component", MIXED))
    if reference is not None:
        summary += f"   ·   {np.count_nonzero(shared):,} candidate voxels within the supplied reference"
        legend += [("Supplied reference", REFERENCE), ("Shared native voxel", AGREEMENT)]
    figure.text(0.046, 0.881, summary, va="top", color="#43596e", fontsize=12)
    figure.legend(handles=[Patch(facecolor=color, label=label) for label, color in legend],
                  loc="center", bbox_to_anchor=(0.5, 0.095), ncol=len(legend), frameon=False,
                  labelcolor="#23374d", fontsize=10, handlelength=1.15)
    figure.text(0.5, 0.04, "An overlay marks any labeled voxel along its projection ray. Slice indices are zero-based.",
                ha="center", color="#43596e", fontsize=9)
    figure.savefig(path, dpi=figure.dpi, facecolor=figure.get_facecolor())


def _encode_points(points):
    return base64.b64encode(np.ascontiguousarray(points, dtype="<f4")).decode("ascii")


def write_points_html(path, data):
    """Write the offline native-voxel viewer for a set of named point layers."""
    payload = json.dumps(data, separators=(",", ":")).replace("<", "\\u003c")
    path.write_text(HTML.replace("@@DATA@@", payload), encoding="utf-8")


def _write_html(path, case, shape, spacing, context, candidate, reference, mixed, atlas_points, atlas_codes):
    layers = []

    def add(points, name, color, visible, radius):
        if len(points):
            layers.append({"name": name, "color": color, "visible": visible, "radius": radius,
                           "count": len(points), "points": _encode_points(points)})

    other_points = np.argwhere(context)
    candidate_points = np.argwhere(candidate)
    reference_points = np.argwhere(reference) if reference is not None else np.empty((0, 3))
    add(other_points, "Other segmented vessels", CONTEXT, True, 1)
    add(candidate_points, "ECA candidate components", ECA, True, 2)
    if mixed is not None:
        add(np.argwhere(mixed), "Mixed-evidence components", MIXED, False, 2)
    add(reference_points, "Supplied example reference", REFERENCE, False, 2)
    if atlas_points is not None:
        is_eca = np.isin(atlas_codes, ECA_CODES)
        add(atlas_points[~is_eca], "Registered TopBrain · other vessels", ATLAS_OTHER, False, 1)
        add(atlas_points[is_eca], "Registered TopBrain · ECA family", ATLAS_ECA, False, 2)

    native = np.concatenate((other_points, candidate_points, reference_points))
    bounds = [native.min(axis=0).tolist(), native.max(axis=0).tolist()] if len(native) else [
        [0, 0, 0], (np.asarray(shape) - 1).tolist(),
    ]
    write_points_html(path, {"case": str(case), "shape": shape, "spacing": spacing.tolist(),
                             "bounds": bounds, "layers": layers, "candidates": len(candidate_points),
                             "atlasSamples": 0 if atlas_points is None else len(atlas_points)})


def render_direct_topbrain_eca(
    output_dir: Path, case: str, volume: np.ndarray, vessel_mask: np.ndarray, eca_mask: np.ndarray,
    voxel_spacing_zyx=(1.0, 1.0, 1.0), reference_mask=None, atlas_points_zyx=None, atlas_point_codes=None,
    mixed_mask=None,
) -> None:
    """Write a static montage and independent voxel/atlas layers in native z, y, x order."""
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "fui":
        raise ValueError("Expected a nonempty numeric MRA volume in native slice, y, x order.")
    spacing = np.asarray(voxel_spacing_zyx, dtype=np.float64)
    if spacing.shape != (3,) or not np.all(np.isfinite(spacing) & (spacing > 0)):
        raise ValueError("Display spacing must contain three finite positive values in z, y, x order.")
    candidate = _mask(eca_mask, volume.shape, "ECA candidate")
    context = _mask(vessel_mask, volume.shape, "vessel context")
    context[candidate] = False
    reference = None if reference_mask is None else _mask(reference_mask, volume.shape, "reference")
    mixed = None if mixed_mask is None else _mask(mixed_mask, volume.shape, "mixed components")

    if atlas_points_zyx is not None or atlas_point_codes is not None:
        atlas_points_zyx = np.asarray(atlas_points_zyx, dtype=np.float64)
        atlas_point_codes = np.asarray(atlas_point_codes)
        if (atlas_points_zyx.ndim != 2 or atlas_points_zyx.shape[1] != 3
                or atlas_point_codes.shape != (len(atlas_points_zyx),)
                or atlas_point_codes.dtype.kind not in "ui"):
            raise ValueError("Registered atlas points require native z, y, x coordinates and one integer code each.")
        inside = np.all((atlas_points_zyx >= -0.5) & (atlas_points_zyx < np.asarray(volume.shape) - 0.5), axis=1)
        inside &= atlas_point_codes > 0
        atlas_points_zyx, atlas_point_codes = atlas_points_zyx[inside], atlas_point_codes[inside]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_stem = output_dir / f"{case}_direct_topbrain_eca"
    _write_html(output_stem.with_name(f"{output_stem.name}_3d.html"), case, volume.shape, spacing,
                context, candidate, reference, mixed, atlas_points_zyx, atlas_point_codes)
    if mixed is not None:
        context[mixed] = False
    _write_png(output_stem.with_suffix(".png"), case, volume, spacing, context, candidate, reference, mixed)


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Direct TopBrain ECA components</title>
<style>
    :root { color-scheme: dark; background: #111b29; color: #f1f5fa; font: 16px/1.45 system-ui, sans-serif; }
    body { margin: 0; }
    main { max-width: 1390px; margin: auto; padding: 24px clamp(14px, 4vw, 48px); }
    h1 { margin: 0; font-size: clamp(22px, 4vw, 36px); line-height: 1.2; }
    h2 { margin: 0 0 8px; font-size: 15px; }
    p { color: #b8c7d9; font-size: 14px; margin: 6px 0; }
    .layout { margin-top: 16px; display: grid; gap: 14px; grid-template-columns: 1fr 258px; }
    canvas { display: block; width: 100%; height: clamp(360px, 69vh, 820px); box-sizing: border-box;
             background: #08111d; border: 1px solid #34485d; border-radius: 10px; cursor: grab; touch-action: none; }
    canvas:active { cursor: grabbing; }
    aside { align-self: start; padding: 14px; background: #19283a; border: 1px solid #34485d; border-radius: 10px; }
    #layers { max-height: 55vh; overflow: auto; }
    .layer { display: flex; align-items: baseline; gap: 6px; font-size: 14px; margin-bottom: 9px; cursor: pointer; }
    .layer input { align-self: center; margin: 0; accent-color: #9ac9fa; }
    .swatch { display: inline-block; flex: 0 0 8px; height: 8px; border-radius: 2px; }
    .buttons { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 14px; }
    button { cursor: pointer; color: inherit; font: inherit; font-size: 13px; background: #23364b;
             border: 1px solid #47617d; border-radius: 6px; padding: 6px 3px; }
    button:hover { background: #344e6a; }
    #reset { width: 100%; margin-top: 6px; }
    :focus-visible { outline: 2px solid #9ac9fa; outline-offset: 2px; }
    @media (max-width: 720px) { .layout { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<main>
    <h1 id="title">Direct TopBrain ECA components</h1>
    <p id="summary"></p>
    <div class="layout">
        <div>
            <canvas id="view" tabindex="0" aria-label="Rotatable 3D view of native vessel voxels"
                    aria-describedby="help"></canvas>
            <p id="help">Drag or use the arrow keys to rotate. Scroll or use + and − to zoom. Shift-drag to pan.</p>
        </div>
        <aside aria-label="Display controls">
            <h2>Visible layers</h2>
            <div id="layers"></div>
            <p id="atlas-note" hidden>Registered TopBrain points are sampled from one reference.</p>
            <div class="buttons" role="group" aria-label="View along native axis">
                <button type="button" id="view-x">Along x</button>
                <button type="button" id="view-y">Along y</button>
                <button type="button" id="view-z">Along z</button>
            </div>
            <button type="button" id="reset">Reset view</button>
            <p>Axes follow the native array. Z is the slice index.</p>
        </aside>
    </div>
</main>
<script type="application/json" id="data">@@DATA@@</script>
<script>
"use strict";
const data = JSON.parse(document.getElementById("data").textContent);
const canvas = document.getElementById("view");
const context = canvas.getContext("2d");
const layers = document.getElementById("layers");
const [sz, sy, sx] = data.spacing;
const [[z0, y0, x0], [z1, y1, x1]] = data.bounds;
const radius = Math.max(1, Math.hypot((x1 - x0) * sx, (y1 - y0) * sy, (z1 - z0) * sz) / 2);
const center = [(z0 + z1) / 2, (y0 + y1) / 2, (x0 + x1) / 2];
const defaultYaw = -0.65, defaultPitch = 0.42;
document.getElementById("title").textContent = data.title ?? `Case ${data.case} | Direct TopBrain ECA components`;
document.title = document.getElementById("title").textContent;
document.getElementById("summary").textContent = data.summary ?? `${data.candidates.toLocaleString()} voxels in ECA candidate components · ${data.shape.join(" × ")} native voxels (z × y × x)`;
document.getElementById("atlas-note").hidden = !data.atlasSamples;

for (const layer of data.layers) {
    const bytes = Uint8Array.from(atob(layer.points), char => char.charCodeAt(0));
    layer.xyz = new Float32Array(bytes.buffer);
    for (let i = 0; i < layer.xyz.length; i += 3) {
        const z = layer.xyz[i], y = layer.xyz[i + 1], x = layer.xyz[i + 2];
        layer.xyz[i] = (x - center[2]) * sx;
        layer.xyz[i + 1] = (y - center[1]) * sy;
        layer.xyz[i + 2] = (z - center[0]) * sz;
    }
    layer.rgb = [1, 3, 5].map(index => parseInt(layer.color.slice(index, index + 2), 16));
    const label = document.createElement("label");
    label.className = "layer";
    const toggle = document.createElement("input");
    toggle.type = "checkbox";
    toggle.checked = layer.visible;
    toggle.addEventListener("change", () => { layer.visible = toggle.checked; requestDraw(); });
    const swatch = document.createElement("span");
    swatch.className = "swatch";
    swatch.style.background = layer.color;
    label.append(toggle, swatch, document.createTextNode(`${layer.name} (${layer.count.toLocaleString()})`));
    layers.append(label);
}

let yaw = defaultYaw, pitch = defaultPitch, zoom = 1, panX = 0, panY = 0, pending = false;
let frame, depth;
function draw() {
    pending = false;
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(1, Math.round(canvas.clientWidth * ratio));
    const h = Math.max(1, Math.round(canvas.clientHeight * ratio));
    if (!frame || w !== canvas.width || h !== canvas.height) {
        canvas.width = w;
        canvas.height = h;
        frame = context.createImageData(w, h);
        depth = new Float32Array(w * h);
    }
    frame.data.fill(0);
    depth.fill(Infinity);
    const cy = Math.cos(yaw), syaw = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const scale = 0.46 * Math.min(w, h) * zoom / radius;
    const centerX = w / 2 + panX * ratio, centerY = h / 2 + panY * ratio;
    for (const layer of data.layers) {
        if (!layer.visible) continue;
        const [r, g, b] = layer.rgb;
        const xyz = layer.xyz;
        const size = Math.min(7, Math.round(layer.radius * ratio * Math.sqrt(zoom)));
        for (let i = 0; i < xyz.length; i += 3) {
            const x = xyz[i], y = xyz[i + 1], z = xyz[i + 2];
            const lateral = cy * x - syaw * y;
            const distance = syaw * x + cy * y;
            const height = sp * distance + cp * z;
            const viewDepth = Math.fround(cp * distance - sp * z);
            const px = Math.round(centerX + scale * lateral);
            const py = Math.round(centerY - scale * height);
            if (px < -size || px >= w + size || py < -size || py >= h + size) continue;
            for (let dy = -size; dy <= size; dy++) {
                if (py + dy < 0 || py + dy >= h) continue;
                for (let dx = -size; dx <= size; dx++) {
                    if (dx * dx + dy * dy > size * size || px + dx < 0 || px + dx >= w) continue;
                    const pixel = (py + dy) * w + px + dx;
                    if (viewDepth > depth[pixel]) continue;
                    depth[pixel] = viewDepth;
                    const offset = 4 * pixel;
                    frame.data[offset] = r;
                    frame.data[offset + 1] = g;
                    frame.data[offset + 2] = b;
                    frame.data[offset + 3] = 255;
                }
            }
        }
    }
    context.putImageData(frame, 0, 0);
    canvas.dataset.ready = "true";
}

function requestDraw() {
    if (!pending) { pending = true; requestAnimationFrame(draw); }
}

function orient(horizontal, vertical) {
    yaw = horizontal;
    pitch = vertical;
    zoom = 1;
    panX = panY = 0;
    requestDraw();
}

function changeZoom(factor) {
    zoom = Math.min(12, Math.max(0.2, zoom * factor));
    requestDraw();
}

let drag = null;
canvas.addEventListener("pointerdown", event => {
    canvas.focus();
    canvas.setPointerCapture(event.pointerId);
    drag = {id: event.pointerId, x: event.clientX, y: event.clientY};
});
canvas.addEventListener("pointermove", event => {
    if (drag?.id !== event.pointerId) return;
    const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (event.shiftKey) { panX += dx; panY += dy; }
    else { yaw += 0.008 * dx; pitch += 0.008 * dy; }
    requestDraw();
});
canvas.addEventListener("lostpointercapture", () => { drag = null; });
canvas.addEventListener("wheel", event => {
    event.preventDefault();
    changeZoom(Math.exp(-0.001 * event.deltaY));
}, {passive: false});
canvas.addEventListener("keydown", event => {
    switch (event.key) {
        case "ArrowLeft": yaw -= 0.1; break;
        case "ArrowRight": yaw += 0.1; break;
        case "ArrowUp": pitch -= 0.1; break;
        case "ArrowDown": pitch += 0.1; break;
        case "+": case "=": changeZoom(1.15); break;
        case "-": changeZoom(1 / 1.15); break;
        default: return;
    }
    event.preventDefault();
    requestDraw();
});
document.getElementById("view-x").addEventListener("click", () => orient(-Math.PI / 2, 0));
document.getElementById("view-y").addEventListener("click", () => orient(0, 0));
document.getElementById("view-z").addEventListener("click", () => orient(0, -Math.PI / 2));
document.getElementById("reset").addEventListener("click", () => orient(defaultYaw, defaultPitch));
new ResizeObserver(requestDraw).observe(canvas);
requestDraw();
</script>
</body>
</html>
'''
