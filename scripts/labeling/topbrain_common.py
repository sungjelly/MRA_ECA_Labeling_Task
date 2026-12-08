"""TopBrain inputs and shared whole-component labeling settings."""

import json

import nibabel as nib
import numpy as np
from scipy import ndimage

from scripts.project_paths import ROOT


CASES = ("709850", "12869")
V1_MRA_FOLDER = "labelsTr_topbrain_v1_mr"
ATLAS_DIR = ROOT / "data" / "atlas" / "TopBrain" / V1_MRA_FOLDER
FIT_DIR = ROOT / "outputs" / "direct_topbrain_eca"
TRUNK_CODES = (35, 36)
ECA_CODES = tuple(range(35, 43))
MIN_TEMPLATES = 5
MAX_TEMPLATES = 15
MAX_ECA_DISTANCE_MM = 4.0
MIN_ECA_LEAD_MM = 0.75
MIN_ECA_VOTES = 3
MIN_COMPONENT_SIZE = 20
MIN_COMPONENT_SUPPORT = 0.15
MIN_SUPPORTED_SLICES = 3
MIN_SLICE_VOXELS = 5
MIN_SLICE_SUPPORT = 0.20


def read_label_map(atlas_dir):
    label_map = atlas_dir.parent / "labelmap_jsons" / "labels_topbrain_v1_mr.json"
    if atlas_dir.name != V1_MRA_FOLDER or not label_map.is_file():
        raise ValueError(f"Use the release's {V1_MRA_FOLDER} and sibling labelmap_jsons folders.")
    names = json.loads(label_map.read_text(encoding="utf-8-sig"))["labels"]
    expected_eca = ("R-ECA", "L-ECA", "R-STA", "L-STA", "R-MaxA", "L-MaxA", "R-MMA", "L-MMA")
    if (sorted(names.values()) != list(range(43))
            or tuple(names.get(name) for name in expected_eca) != ECA_CODES):
        raise ValueError(f"Unexpected TopBrain v1 MRA labels in {label_map}.")
    return names


def load_atlas_paths(atlas_dir):
    read_label_map(atlas_dir)
    paths = sorted(atlas_dir.glob("topcow_mr_*.nii.gz"))
    if len(paths) < MIN_TEMPLATES:
        raise ValueError(f"Expected at least {MIN_TEMPLATES} v1 MRA annotations under {atlas_dir}.")
    return paths


def read_template_labels(path):
    image = nib.load(path)
    labels = np.asarray(image.dataobj)
    if labels.ndim != 3 or labels.dtype.kind not in "ui" or labels.min() < 0 or labels.max() > ECA_CODES[-1]:
        raise ValueError(f"{path.name} must be a TopBrain v1 MRA integer annotation.")
    if labels.max() <= TRUNK_CODES[-1]:
        raise ValueError(f"{path.name} lacks the expected TopBrain v1 MRA branch classes above code 36.")
    return image, labels


def group_components(points):
    """Find 26-connected components within a native group."""
    local = points - points.min(axis=0)
    at_points = tuple(local.T)
    mask = np.zeros(tuple(local.max(axis=0) + 1), dtype=bool)
    mask[at_points] = True
    components, count = ndimage.label(mask, structure=np.ones((3, 3, 3), dtype=bool))
    return components[at_points], count


def agreement(candidate, reference):
    shared = int(np.count_nonzero(candidate & reference))
    a = int(np.count_nonzero(candidate))
    b = int(np.count_nonzero(reference))
    return {"candidate_voxels": a, "comparison_voxels": b, "shared_voxels": shared,
            "candidate_only": a - shared, "comparison_only": b - shared,
            "dice": 2 * shared / (a + b) if a + b else None}


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot encode {type(value).__name__} in ECA QC.")
