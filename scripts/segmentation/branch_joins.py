"""Bridge local gaps from an exposed vessel tip to a compatible vessel wall."""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from scripts.segmentation.join_vessel_subcomponents import MIN_CHORD_SCORE, exposed_tips
from scripts.segmentation.vessel_subcomponents import MIN_CONFIDENCE, directed_sections


BRANCH_DISTANCE = 5.0
BRANCH_TIP_ANGLE = 80.0
BRANCH_AXIS_ANGLE = 35.0
BRANCH_MINIMUM_SCORE = 0.07
BRIDGE_TUBE_RADIUS = 1.5
BRIDGE_MAXIMUM_STRETCH = 1.55


@dataclass(frozen=True)
class Bridge:
    voxels: np.ndarray
    length: float
    minimum_score: float
    mean_score: float


@dataclass(frozen=True)
class BranchJoinResult:
    group_labels: np.ndarray
    subcomponents: np.ndarray
    joins: list[dict]
    group_map: np.ndarray


def scored_bridge(labels, scores, eligible, a, b, *, minimum_score,
                  tube_radius=BRIDGE_TUBE_RADIUS, maximum_stretch=BRIDGE_MAXIMUM_STRETCH):
    """Find a 26-connected path in a small tube, keeping clear of other groups."""
    a, b = np.asarray(a), np.asarray(b)
    displacement = b - a
    span = float(np.linalg.norm(displacement))
    a_id, b_id = labels[tuple(a)], labels[tuple(b)]
    if a_id == 0 or b_id == 0 or a_id == b_id:
        return None

    # Pad beyond the tube so the third-group exclusion includes its neighbors.
    margin = int(np.ceil(tube_radius)) + 1
    low = np.maximum(np.minimum(a, b) - margin, 0)
    high = np.minimum(np.maximum(a, b) + margin + 1, labels.shape)
    box = tuple(slice(i, j) for i, j in zip(low, high, strict=True))
    local_labels = labels[box]
    foreign = (local_labels != 0) & (local_labels != a_id) & (local_labels != b_id)
    blocked = binary_dilation(foreign, structure=np.ones((3, 3, 3), dtype=bool))
    permitted = eligible[box] if eligible is not None else True
    background = np.argwhere((local_labels == 0) & ~blocked & permitted & (scores[box] >= minimum_score)) + low
    background = background[(background[:, 0] > 0) & (background[:, 0] < labels.shape[0] - 1)]
    offsets = background - a
    position = np.clip((offsets @ displacement) / (span * span), 0.0, 1.0)
    in_tube = np.linalg.norm(offsets - position[:, None] * displacement, axis=1) <= tube_radius
    points = np.vstack((a, b, background[in_tube]))
    if len(points) <= 2:
        return None

    delta = points[:, None, :] - points[None, :, :]
    steps = np.linalg.norm(delta, axis=2)
    source, target = np.nonzero((steps > 0) & (np.max(np.abs(delta), axis=2) <= 1))
    # A reciprocal score penalty prefers strong support while limiting detours.
    quality = scores[tuple(points.T)].copy()
    quality[:2] = 1.0
    edge_quality = np.maximum(np.minimum(quality[source], quality[target]), np.finfo(np.float32).eps)
    costs = steps[source, target] * (1.0 + 0.1 / edge_quality)
    graph = csr_matrix((costs, (source, target)), shape=(len(points), len(points)))
    distance, previous = dijkstra(graph, indices=0, return_predecessors=True)
    if not np.isfinite(distance[1]):
        return None

    route = [1]
    while route[-1] != 0:
        route.append(previous[route[-1]])
    path = points[route[::-1]]
    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
    if length > maximum_stretch * span or len(path) <= 2:
        return None
    interior = path[1:-1]
    evidence = scores[tuple(interior.T)]
    return Bridge(interior, length, float(evidence.min()), float(evidence.mean()))


def branch_candidates(directions, scores, eligible, wall_steps):
    """Yield proposed bridges from exposed tips on groups without slice contacts."""
    labels, coords = directions.group_labels, directions.coords
    group_ids = labels[tuple(coords.T)]
    anchor_groups = np.unique(labels[[0, -1]])
    target_rows = np.flatnonzero(
        (group_ids > 0) & np.isin(group_ids, anchor_groups) & (directions.confidence >= MIN_CONFIDENCE)
    )
    if not len(target_rows):
        return

    axes = directions.axes
    _, tips, outward = directed_sections(
        coords, axes, directions.confidence, directions.seed_rows, labels.shape, wall_steps=wall_steps,
    )
    tips, tangents = exposed_tips(
        coords, directions.contact_sections, tips, outward, axes, scores[tuple(coords.T)],
    )
    keep = (group_ids[tips] > 0) & ~np.isin(group_ids[tips], anchor_groups)
    tips, tangents = tips[keep], tangents[keep]
    nearby = cKDTree(coords[target_rows]).query_ball_point(coords[tips], BRANCH_DISTANCE)
    for tip, tangent, neighbors in zip(tips, tangents, nearby, strict=True):
        rows = target_rows[np.asarray(neighbors, dtype=np.intp)]
        a = coords[tip]
        displacement = coords[rows] - a
        spans = np.linalg.norm(displacement, axis=1)
        facing = (displacement @ tangent) / spans
        axis_agreement = np.abs(axes[rows] @ tangent)
        good = (facing >= np.cos(np.deg2rad(BRANCH_TIP_ANGLE))) & (
            axis_agreement >= np.cos(np.deg2rad(BRANCH_AXIS_ANGLE))
        )
        for row, span, direction, agreement in zip(rows[good], spans[good], facing[good], axis_agreement[good], strict=True):
            b = coords[row]
            bridge = scored_bridge(labels, scores, eligible, a, b, minimum_score=BRANCH_MINIMUM_SCORE)
            if bridge is not None:
                yield int(group_ids[tip]), int(group_ids[row]), a, b, float(span), float(direction), float(agreement), bridge


def join_relaxed_branches(directions, scores, eligible, *, wall_steps):
    """Attach short scored branch gaps to slice-contact groups without pooling roots."""
    group_labels = directions.group_labels.copy()
    subcomponents = directions.subcomponents.copy()
    group_map = np.arange(int(group_labels.max()) + 1, dtype=np.int32)
    joins = []
    candidates = sorted(
        branch_candidates(directions, scores, eligible, wall_steps),
        key=lambda candidate: (-candidate[-1].minimum_score, candidate[-1].length,
                               -candidate[-2], -candidate[-3], candidate[0], candidate[1]),
    )
    for source, target, a, b, distance, facing, agreement, _ in candidates:
        if group_map[source] != source:
            continue
        # Recheck the bridge against the labels left by earlier attachments.
        bridge = scored_bridge(group_labels, scores, eligible, a, b, minimum_score=BRANCH_MINIMUM_SCORE)
        if bridge is None:
            continue
        a_id, b_id = int(subcomponents[tuple(a)]), int(subcomponents[tuple(b)])
        group_map[source] = target
        group_labels[group_labels == source] = target
        group_labels[tuple(bridge.voxels.T)] = target
        subcomponents[tuple(bridge.voxels.T)] = a_id
        minimum = bridge.minimum_score
        joins.append({
            "from": a_id, "to": b_id, "source_group": source, "target_group": target, "group": target,
            "a": a.tolist(), "b": b.tolist(), "status": "accepted", "kind": "relaxed_branch",
            "label": f"Branch bridge #{source} to #{target}",
            "bridge_voxels": bridge.voxels.tolist(), "bridge_length_voxels": bridge.length,
            "distance_voxels": distance, "minimum_bridge_score": minimum, "mean_bridge_score": bridge.mean_score,
            "weak_bridge": minimum < MIN_CHORD_SCORE,
            "tip_angle_degrees": float(np.degrees(np.arccos(np.clip(facing, -1, 1)))),
            "axis_difference_degrees": float(np.degrees(np.arccos(np.clip(agreement, -1, 1)))),
            "reason": f"Exposed tip to compatible vessel axis, with a scored physical bridge (minimum {minimum:.3f}).",
        })
    return BranchJoinResult(group_labels, subcomponents, joins, group_map)
