"""Write a self-contained 3D MIP with a numbered component overlay."""

import base64
import gzip
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

TEMPLATE = Path(__file__).with_name("templates") / "segmentation_viewer.html"


def _encode_volume(volume: np.ndarray, low: float, high: float) -> str:
    """Store the complete volume as display intensities in array order."""
    compressed = io.BytesIO()
    scale = 255 / (high - low)
    with gzip.GzipFile(fileobj=compressed, mode="wb", compresslevel=6, mtime=0) as stream:
        for plane in volume:
            if not np.isfinite(plane).all():
                raise ValueError("The MRA volume contains non-finite intensities.")
            clipped = np.clip(plane, low, high)
            stream.write(np.rint((clipped - low) * scale).astype(np.uint8).tobytes())
    return base64.b64encode(compressed.getbuffer()).decode("ascii")


def write_segmentation_viewer(
    output_path: Path,
    case_id: str,
    volume: np.ndarray,
    labels: np.ndarray,
    *,
    extension_mask: np.ndarray | None = None,
    endpoint_growth_mask: np.ndarray | None = None,
    direction_review: dict | None = None,
) -> None:
    """Embed windowed intensities, lossless labels, and optional group review data."""
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "fui":
        raise ValueError("The viewer requires a nonempty numeric 3D MRA volume.")
    if labels.shape != volume.shape or labels.dtype.kind not in "ui":
        raise ValueError("The viewer requires integer labels that match the MRA volume.")
    if labels.min() < 0 or labels.max() > np.iinfo(np.uint32).max:
        raise ValueError("Component IDs must fit in an unsigned 32-bit integer.")

    overlays = (
        (extension_mask, "extension mask", 1),
        (endpoint_growth_mask, "endpoint growth mask", 2),
    )
    overlay_counts = []
    for mask, name, _ in overlays:
        if mask is not None and (mask.shape != labels.shape or mask.dtype.kind not in "bui"
                                 or mask.min() < 0 or mask.max() > 1):
            raise ValueError(f"The {name} must be binary and match the component labels.")
        overlay_counts.append(int(np.count_nonzero(mask)) if mask is not None else 0)
    extension_count, endpoint_growth_count = overlay_counts
    extension_data = ""
    if any(overlay_counts):
        active_overlays = [overlay for overlay, count in zip(overlays, overlay_counts, strict=True) if count]
        compressed_extension = io.BytesIO()
        with gzip.GzipFile(fileobj=compressed_extension, mode="wb", compresslevel=6, mtime=0) as stream:
            for index, label_plane in enumerate(labels):
                packed = np.zeros(label_plane.shape, dtype=np.uint8)
                for mask, name, bit in active_overlays:
                    plane = mask[index].astype(np.uint8, copy=False)
                    if np.any((plane != 0) & (label_plane == 0)):
                        raise ValueError(f"The {name} must be a subset of the labeled voxels.")
                    packed |= plane * bit
                stream.write(packed.tobytes())
        extension_data = base64.b64encode(compressed_extension.getbuffer()).decode("ascii")

    low, high = map(float, np.percentile(volume, (0.5, 99.99)))
    if low == high:
        low, high = float(volume.min()), float(volume.max())
    if low == high:
        low -= max(abs(low) * 0.01, 1.0) if low > 0 else 0.0
        high += max(abs(high) * 0.01, 1.0) if high <= 0 else 0.0
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError("The viewer requires a finite, increasing display window.")

    ids, counts = np.unique(labels[labels != 0], return_counts=True)
    max_id = int(ids[-1]) if ids.size else 0
    label_type = np.dtype(np.min_scalar_type(max_id)).newbyteorder("<")
    compressed_labels = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed_labels, mode="wb", compresslevel=6, mtime=0) as stream:
        for plane in labels:
            stream.write(plane.astype(label_type, copy=False).tobytes())

    metadata = {
        "caseId": case_id,
        "shape": volume.shape,
        "window": [low, high],
        "labelBytes": label_type.itemsize,
        "extensionCount": extension_count,
        "components": [[int(i), int(n)] for i, n in zip(ids, counts, strict=True)],
    }
    if endpoint_growth_count:
        metadata["endpointGrowthCount"] = endpoint_growth_count
    if direction_review is not None:
        regions = direction_review.get("subcomponents", [])
        if sorted(region["id"] for region in regions) != ids.tolist():
            raise ValueError("Direction review must provide one group assignment for each subcomponent.")
        if any(not 0 < region["group"] <= np.iinfo(np.uint32).max for region in regions):
            raise ValueError("Direction review group IDs must be positive unsigned 32-bit values.")
        if "boundary_contacts" in direction_review:
            group_by_id = {region["id"]: region["group"] for region in regions}
            boundary_slice = {"first": 0, "last": labels.shape[0] - 1}
            for contact in direction_review["boundary_contacts"]:
                point = contact["coordinate_slice_y_x"]
                if (len(point) != 3 or any(not isinstance(index, (int, np.integer)) or not 0 <= index < size
                                           for index, size in zip(point, labels.shape, strict=True))
                        or point[0] != boundary_slice.get(contact["side"])):
                    raise ValueError("A boundary contact must be on its designated first or last slice.")
                if contact["group"] != group_by_id.get(int(labels[tuple(point)])) or contact["voxels"] < 1:
                    raise ValueError("A boundary contact must identify a labeled vessel group and a nonempty patch.")
        metadata["directionReview"] = direction_review
    payloads = {
        "@@VOLUME_DATA@@": _encode_volume(volume, low, high),
        "@@LABEL_DATA@@": base64.b64encode(compressed_labels.getbuffer()).decode("ascii"),
        "@@EXTENSION_DATA@@": extension_data,
        "@@METADATA@@": json.dumps(metadata, separators=(",", ":")).replace("<", "\\u003c"),
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    for token, payload in payloads.items():
        if html.count(token) != 1:
            raise ValueError(f"The viewer template must contain exactly one {token}.")
        html = html.replace(token, payload)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(html)
        temporary.replace(output_path)
    finally:
        temporary.unlink(missing_ok=True)
