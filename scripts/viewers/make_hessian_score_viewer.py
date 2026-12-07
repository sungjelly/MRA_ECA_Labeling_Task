"""Write an offline 3D maximum projection of Hessian vesselness scores."""

import base64
import gzip
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from scripts.viewers.make_3d_previews import encode_volume


TEMPLATE = Path(__file__).with_name("templates") / "hessian_score_viewer.html"


def write_hessian_score_viewer(
    output_path: Path,
    case_id: str,
    volume: np.ndarray,
    scores: np.ndarray,
    eligible: np.ndarray,
    *,
    metadata: dict | None = None,
) -> None:
    """Embed raw display values and quantized scores in array order."""
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "fui":
        raise ValueError("The score viewer requires a nonempty numeric 3D MRA volume.")
    if scores.shape != volume.shape or scores.dtype.kind not in "fui":
        raise ValueError("Scores must be numeric and match the MRA volume.")
    if eligible.shape != volume.shape or eligible.dtype.kind not in "bui":
        raise ValueError("The eligibility mask must be binary and match the MRA volume.")

    counts = {"eligible": 0, "positive": 0}
    peak = 0.0
    compressed = io.BytesIO()
    with gzip.GzipFile(fileobj=compressed, mode="wb", compresslevel=6, mtime=0) as stream:
        for score_plane, mask_plane in zip(scores, eligible, strict=True):
            if np.any((mask_plane != 0) & (mask_plane != 1)):
                raise ValueError("The eligibility mask must be binary.")
            selected = mask_plane.astype(bool, copy=False)
            values = score_plane[selected]
            if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError("Every eligible voxel must have a finite score between zero and one.")
            counts["eligible"] += int(values.size)
            counts["positive"] += int(np.count_nonzero(values))
            peak = max(peak, float(values.max(initial=0)))

            # Zero encodes ineligibility. Code one encodes an evaluated score of zero.
            quantized = np.rint(values.astype(np.float64, copy=False) * 65534).astype("<u2") + 1
            quantized[(values > 0) & (quantized == 1)] = 2
            codes = np.zeros(score_plane.shape, dtype="<u2")
            codes[selected] = quantized
            stream.write(codes.tobytes())

    low, high = map(float, np.percentile(volume, (0.5, 99.99)))
    if low == high:
        low, high = float(volume.min()), float(volume.max())
    if low == high:
        margin = max(abs(low) * 0.01, 1.0)
        low, high = low - margin, high + margin
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError("The MRA display window must be finite and increasing.")

    info = {"caseId": case_id, "shape": volume.shape, "counts": counts, "peak": peak,
            "calibration": metadata or {}}
    payloads = {
        "@@METADATA@@": json.dumps(info, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c"),
        "@@VOLUME_DATA@@": encode_volume(volume, low, high),
        "@@SCORE_DATA@@": base64.b64encode(compressed.getbuffer()).decode("ascii"),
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
