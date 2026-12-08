"""Assign atlas channels to native vessel voxels and audit vessel components."""

import numpy as np
from scipy import ndimage


N_CHANNELS = 16
AMBIGUOUS = 17
UNKNOWN = 18
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
CONTINUATION_STEPS = 3


def channel_classes(channel_names, laterality_pairs):
    classes = {code: (name, (code - 1,)) for code, name in enumerate(channel_names, 1)}
    for first, second, code, family_name in laterality_pairs:
        if (first == second or first + 1 not in classes or second + 1 not in classes
                or not 0 <= first < N_CHANNELS or not 0 <= second < N_CHANNELS
                or not UNKNOWN < code <= np.iinfo(np.uint8).max or code in classes):
            raise ValueError("Laterality pairs must use disjoint atlas channels and unique uint8 family codes above 18.")
        classes.pop(first + 1)
        classes.pop(second + 1)
        classes[code] = (family_name, (first, second))
    return classes


def rank_channels(probabilities, cutoff, classes):
    class_codes = np.fromiter(classes, dtype=np.uint8)
    if len(classes) != N_CHANNELS:
        probabilities = np.column_stack([
            probabilities[:, indices].max(axis=1)
            for _, indices in classes.values()
        ])
    winner = class_codes[probabilities.argmax(axis=1)]
    top_two = np.partition(probabilities, -2, axis=1)[:, -2:]
    peak = top_two[:, 1]
    margin = peak - top_two[:, 0]
    separated = margin >= np.maximum(0.20 * peak, 0.20 * cutoff)
    direct = np.full(len(winner), UNKNOWN, dtype=np.uint8)
    above_cutoff = peak >= cutoff
    direct[above_cutoff] = AMBIGUOUS
    direct[above_cutoff & separated] = winner[above_cutoff & separated]
    weak = np.where((peak >= 0.5 * cutoff) & separated, winner, 0).astype(np.uint8)
    return direct, weak, winner, peak, margin


def consensus(probabilities, alternative_probabilities, cutoff, classes):
    direct, weak, winner, peak, margin = rank_channels(probabilities, cutoff, classes)
    disagreement = np.zeros(len(direct), dtype=bool)
    for alternative in alternative_probabilities:
        alternative_direct, alternative_weak, *_ = rank_channels(alternative, cutoff, classes)
        disagreement |= alternative_direct != direct
        weak[alternative_weak != weak] = 0
    direct[disagreement] = AMBIGUOUS
    return direct, weak, winner, peak, margin, disagreement


def known_class(values):
    return (values > 0) & (values != AMBIGUOUS) & (values != UNKNOWN)


def class_counts(values):
    counts = np.bincount(values, minlength=UNKNOWN + 1)
    counts[[0, AMBIGUOUS, UNKNOWN]] = 0
    return counts


def group_components(points):
    origin = points.min(axis=0)
    local = points - origin
    at_points = tuple(local.T)
    mask = np.zeros(tuple(local.max(axis=0) + 1), dtype=bool)
    mask[at_points] = True
    components, count = ndimage.label(mask, structure=CONNECTIVITY)
    return components[at_points], count


def continue_component(points, direct, weak):
    counts = class_counts(direct)
    if counts.sum() == 0:
        return np.zeros(len(points), dtype=bool), 0, "no_confident_atlas_support"

    dominant = int(counts.argmax())
    seeds = direct == dominant
    supported_fraction = seeds.mean()
    slices, total_on_slice = np.unique(points[:, 0], return_counts=True)
    seed_count_on_slice = np.bincount(points[seeds, 0], minlength=int(slices[-1]) + 1)[slices]
    strong_slices = slices[(seed_count_on_slice >= 5) & (seed_count_on_slice >= 0.20 * total_on_slice)]
    n_strong = len(strong_slices)

    if counts[dominant] < 0.85 * counts.sum() or np.mean(direct == AMBIGUOUS) > 0.15:
        return np.zeros(len(points), dtype=bool), n_strong, "conflicting_atlas_support"
    if supported_fraction < 0.15 or n_strong < 3:
        return np.zeros(len(points), dtype=bool), n_strong, "sparse_atlas_support"

    # Keep inferences within the directly supported slice interval. Voxels with
    # competing evidence or with no atlas support act as propagation barriers.
    eligible = (
        (direct == UNKNOWN)
        & (weak == dominant)
        & (points[:, 0] >= strong_slices[0])
        & (points[:, 0] <= strong_slices[-1])
    )
    if not np.any(eligible):
        return eligible, n_strong, "direct_support_only"

    local = points - points.min(axis=0)
    shape = tuple(local.max(axis=0) + 1)
    start = np.zeros(shape, dtype=bool)
    allowed = np.zeros(shape, dtype=bool)
    start[tuple(local[seeds].T)] = True
    allowed[tuple(local[seeds | eligible].T)] = True
    reached = ndimage.binary_dilation(start, structure=CONNECTIVITY, iterations=CONTINUATION_STEPS, mask=allowed)
    inferred = eligible & reached[tuple(local.T)]
    return inferred, n_strong, "local_continuation" if inferred.any() else "direct_support_only"


def component_summary(group, component, direct, final, classes, disagreement, n_strong, reason):
    counts = class_counts(final)
    known = int(counts.sum())
    ambiguous = int(np.count_nonzero(final == AMBIGUOUS))
    unknown = int(np.count_nonzero(final == UNKNOWN))
    n_direct = int(np.count_nonzero(known_class(direct)))
    dominant = int(counts.argmax())
    n_dominant = int(counts[dominant])
    mixed = n_dominant < 0.90 * known
    consistently_supported = n_strong >= 3 and n_dominant >= 0.65 * len(final) and ambiguous <= 0.15 * len(final)
    component_label = dominant if consistently_supported and not mixed else 0
    return {
        "group": int(group),
        "component": int(component),
        "voxels": len(final),
        "status": "labeled" if component_label else "mixed" if mixed else "unresolved",
        "component_label": component_label or None,
        "component_channel": classes[component_label][0] if component_label else None,
        "dominant_label": dominant or None,
        "dominant_channel": classes[dominant][0] if dominant else None,
        "dominant_voxels": n_dominant,
        "dominant_fraction": n_dominant / len(final),
        "direct_voxels": n_direct,
        "inferred_voxels": known - n_direct,
        "ambiguous_voxels": ambiguous,
        "unknown_voxels": unknown,
        "transform_disagreement_voxels": int(np.count_nonzero(disagreement)),
        "strong_seed_slices": n_strong,
        "continuation_reason": reason,
        "atlas_label_counts": "|".join(f"{label}:{int(count)}" for label, count in enumerate(counts) if count),
    }


def label_vessels(labels, points, probabilities, channel_names, alternative_probabilities=(), cutoff=0.05,
                  *, laterality_pairs=(), registration_accepted=True):
    """Return a native label volume, component rows, and evidence indexed by points.

    Background is 0, atlas labels are 1–16 in release order, ambiguous is 17,
    and insufficient support is 18. A pair of zero-based atlas channels can
    share a family code above 18 when laterality is unavailable. The points
    must cover the native segmentation.
    """
    if labels.ndim != 3 or labels.dtype.kind not in "iu" or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected 3D integer native group labels and an array of z, y, x points.")
    if points.dtype.kind not in "iu" or np.any(points < 0) or np.any(points >= labels.shape):
        raise ValueError("Vessel points must be integer indices inside the native volume.")
    points = points.astype(np.intp, copy=False)
    groups = labels[tuple(points.T)]
    if np.any(groups <= 0) or len(points) != np.count_nonzero(labels):
        raise ValueError("Vessel points must cover the full nonzero segmentation support.")
    if len(channel_names) != N_CHANNELS or not 0 < cutoff <= 1:
        raise ValueError("Expected the 16 UBA167 channel names and a cutoff in (0, 1].")
    alternative_probabilities = tuple(alternative_probabilities)
    for matrix in (probabilities, *alternative_probabilities):
        if matrix.shape != (len(points), N_CHANNELS) or not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 1)):
            raise ValueError("Each transform must provide 16 atlas probabilities in [0, 1] per vessel point.")

    classes = channel_classes(channel_names, laterality_pairs)
    direct, weak, winner, peak, margin, disagreement = consensus(probabilities, alternative_probabilities, cutoff, classes)
    withheld = known_class(direct) & (not registration_accepted)
    direct[withheld] = AMBIGUOUS
    final = direct.copy()
    component_at_point = np.zeros(len(points), dtype=np.int32)
    rows = []
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        components, count = group_components(points[members])
        component_at_point[members] = components
        for component in range(1, count + 1):
            selected = members[components == component]
            component_direct = direct[selected]
            inferred, n_strong, reason = continue_component(points[selected], component_direct, weak[selected])
            final[selected[inferred]] = weak[selected[inferred]]
            rows.append(component_summary(group, component, component_direct, final[selected], classes,
                                          disagreement[selected], n_strong, reason))

    labeled_volume = np.zeros(labels.shape, dtype=np.uint8)
    labeled_volume[tuple(points.T)] = final
    if np.count_nonzero(labeled_volume) != len(points):
        raise ValueError("Vessel points contain duplicate coordinates.")
    return labeled_volume, rows, {
        "group": groups,
        "component": component_at_point,
        "direct_class": direct,
        "final_class": final,
        "inferred": (direct == UNKNOWN) & known_class(final),
        "atlas_winner": probabilities.argmax(axis=1).astype(np.uint8) + 1,
        "atlas_class_winner": winner,
        "atlas_peak": peak,
        "atlas_margin": margin,
        "transform_disagreement": disagreement,
        "withheld_due_to_registration": withheld,
    }
