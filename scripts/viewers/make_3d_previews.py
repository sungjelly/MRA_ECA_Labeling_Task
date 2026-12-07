import argparse
import base64
import gzip
import io
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.project_paths import DATA_DIR, MASK_DIR, PREVIEW_DIR, ROOT


TEMPLATE = Path(__file__).with_name("templates") / "mra_3d_viewer.html"


def encode_volume(volume: np.ndarray, low: float, high: float) -> str:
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


def write_viewer_html(
    template: str, output: Path, metadata: dict, volume_data: str, mask_data: str = ""
) -> None:
    html = template.replace("@@METADATA@@", json.dumps(metadata))
    html = html.replace("@@MASK_DATA@@", mask_data)
    html = html.replace("@@VOLUME_DATA@@", volume_data)

    output.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            stream.write(html)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    print(output.relative_to(ROOT) if output.is_relative_to(ROOT) else output)


def write_preview(
    template: str,
    case_id: str,
    threshold: float | None = None,
    *,
    above: bool = False,
    vessel_mask: np.ndarray | None = None,
) -> None:
    volume = np.load(DATA_DIR / f"{case_id}_input.npy", mmap_mode="r", allow_pickle=False)
    if volume.ndim != 3 or not volume.size:
        raise ValueError(f"Case {case_id} requires a nonempty (slice, y, x) volume.")
    low, high = map(float, np.percentile(volume, (0.5, 99.99)))
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError(f"Case {case_id} does not have a valid display intensity range.")

    mask = None
    output_stem = f"{case_id}_3d"
    direction = "above" if above else "below"
    if vessel_mask is not None:
        if threshold is not None:
            raise ValueError("Pass either a vessel mask or an intensity threshold.")
        mask = vessel_mask
        output_stem = f"{case_id}_vessels_3d"
    elif threshold is not None:
        # Compare raw intensities before mapping them to 8-bit display values.
        cutoff = np.float64(threshold)
        selected = volume > cutoff if above else volume < cutoff
        mask = selected.astype(np.uint8)
        output_stem = f"{case_id}_{direction}_{threshold}"
    elif case_id == "12869":
        mask = np.load(DATA_DIR / f"{case_id}_eca_mask.npy", mmap_mode="r", allow_pickle=False)

    mask_data = ""
    mask_voxel_count = 0
    if mask is not None:
        if mask.shape != volume.shape or mask.dtype != np.uint8 or np.any(mask > 1):
            raise ValueError(f"Case {case_id} requires a binary uint8 mask matching the volume.")
        mask_voxel_count = int(np.count_nonzero(mask))
        if threshold is not None:
            MASK_DIR.mkdir(parents=True, exist_ok=True)
            mask_path = MASK_DIR / f"{output_stem}_mask.npy"
            np.save(mask_path, mask, allow_pickle=False)
            fraction = mask_voxel_count / mask.size
            print(f"{mask_path.relative_to(ROOT)} ({mask_voxel_count:,} of {mask.size:,} voxels, {fraction:.2%})")
        compressed_mask = gzip.compress(mask.tobytes(), compresslevel=6, mtime=0)
        mask_data = base64.b64encode(compressed_mask).decode("ascii")

    metadata = {
        "caseId": case_id,
        "shape": volume.shape,
        "maskVoxelCount": mask_voxel_count,
        "window": [low, high],
        "threshold": threshold,
        "thresholdDirection": direction if threshold is not None else None,
        "vesselMask": vessel_mask is not None,
    }
    output = PREVIEW_DIR / case_id / f"{output_stem}.html"
    write_viewer_html(template, output, metadata, encode_volume(volume, low, high), mask_data)


def load_template() -> str:
    template = TEMPLATE.read_text(encoding="utf-8")
    for placeholder in ("@@METADATA@@", "@@MASK_DATA@@", "@@VOLUME_DATA@@"):
        if template.count(placeholder) != 1:
            raise ValueError(f"The viewer template must contain exactly one {placeholder}.")
    return template


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MRA 3D previews and optional intensity masks.")
    parser.add_argument("--case", choices=("12869", "709850"), help="Select one case")
    parser.add_argument("--threshold", type=float, help="Label voxels whose raw intensity is below this value")
    parser.add_argument("--above", action="store_true", help="Label voxels strictly above --threshold")
    args = parser.parse_args()
    if args.above and args.threshold is None:
        parser.error("--above requires --threshold")
    if args.threshold is not None and not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")

    template = load_template()
    cases = (args.case,) if args.case else ("12869", "709850")
    if args.threshold is not None and args.case is None:
        cases = ("12869",)
    for case_id in cases:
        write_preview(template, case_id, threshold=args.threshold, above=args.above)


if __name__ == "__main__":
    main()
