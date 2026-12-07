"""Keep vessels with physical connections to the first or last slice."""

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from scripts.segmentation.branch_joins import scored_bridge
from scripts.segmentation.vessel_centerlines import trace_centerlines


@dataclass(frozen=True)
class BoundaryRules:
    maximum_gap_voxels: float = 9.0
    maximum_tip_angle_degrees: float = 70.0
    maximum_axis_angle_degrees: float = 65.0
    maximum_branch_gap_voxels: float = 5.0
    maximum_branch_tip_angle_degrees: float = 50.0
    minimum_axis_confidence: float = 0.10
    minimum_bridge_score: float = 0.08
    bridge_radius_voxels: float = 2.0
    maximum_bridge_stretch: float = 1.55


BOUNDARY_RULES = BoundaryRules()
SETTINGS = asdict(BOUNDARY_RULES)
FINE_GAP_SETTINGS = {
    "minimum_bridge_score": 0.015,
    "maximum_alignment_angle_degrees": 35.0,
    "require_unique_anchor": True,
}
CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
TIP_SURFACE_RADIUS = 4.5


@dataclass(frozen=True)
class BoundaryVessels:
    group_labels: np.ndarray
    contacts: list[dict]
    attachments: list[dict]
    rejected: list[dict]
    group_to_anchors: dict[int, list[int]]


@dataclass(frozen=True)
class _Piece:
    id: int
    group: int
    box: tuple
    points: np.ndarray


def _physical_pieces(labels):
    """Separate disconnected islands that happen to share an input group ID."""
    pieces = []
    for group, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        connected, _ = ndimage.label(labels[box] == group, structure=CONNECTIVITY)
        origin = np.array([axis.start for axis in box], dtype=np.intp)
        for island, bounds in enumerate(ndimage.find_objects(connected), start=1):
            piece_id = len(pieces) + 1
            cropped = connected[bounds] == island
            offset = origin + [axis.start for axis in bounds]
            points = np.argwhere(cropped) + offset
            piece_box = tuple(slice(int(start), int(start + length))
                              for start, length in zip(offset, cropped.shape, strict=True))
            pieces.append(_Piece(piece_id, group, piece_box, points))
    occupancy = np.zeros(labels.shape, dtype=np.min_scalar_type(len(pieces)))
    for piece in pieces:
        occupancy[tuple(piece.points.T)] = piece.id
    return occupancy, pieces


def _sample_axes(coords, axes, confidence, shape):
    keys = np.ravel_multi_index(coords.T, shape)
    order = np.argsort(keys, kind="stable")
    keys, axes, confidence = keys[order], axes[order], confidence[order]

    def sample(points):
        if not len(keys):
            return np.zeros((len(points), 3), dtype=np.float32), np.zeros(len(points), dtype=np.float32)
        queries = np.ravel_multi_index(points.T, shape)
        index = np.searchsorted(keys, queries).clip(max=len(keys) - 1)
        present = keys[index] == queries
        return np.where(present[:, None], axes[index], 0), np.where(present, confidence[index], 0)

    return sample


def _tip_surfaces(piece, occupancy, sample, rules):
    """Take one-sided centerline tangents to the nearby exposed voxel surface."""
    mask = occupancy[piece.box] == piece.id
    origin = np.array([axis.start for axis in piece.box], dtype=np.intp)
    surface = np.argwhere(mask & ~ndimage.binary_erosion(mask, structure=CONNECTIVITY)) + origin
    tree = cKDTree(surface)
    tips = {}
    for branch in trace_centerlines(np.pad(mask, 1)):
        path = branch["points"] + origin - 1
        if branch["closed"] or len(path) < 2:
            continue
        for oriented, junction in ((path, branch["start_junction"]), (path[::-1], branch["end_junction"])):
            if junction:
                continue
            body = oriented[:5]
            outward = (body[0] - body[-1]).astype(np.float64)
            outward /= np.linalg.norm(outward)
            axes, confidence = sample(body)
            dot = axes @ outward
            reliable = (confidence >= rules.minimum_axis_confidence) & (np.abs(dot) >= 0.5)
            if reliable.any():
                hessian = np.average(axes[reliable] * np.sign(dot[reliable, None]), axis=0,
                                     weights=confidence[reliable])
                outward += hessian
                outward /= np.linalg.norm(outward)
            neighborhood = surface[tree.query_ball_point(body[0], TIP_SURFACE_RADIUS)]
            delta = neighborhood - body[0]
            axial = delta @ outward
            lateral = np.linalg.norm(delta - axial[:, None] * outward, axis=1)
            for point in neighborhood[(axial >= -0.75) & (lateral <= 2.0 + 0.25 * axial)]:
                tips.setdefault(tuple(point.tolist()), []).append(outward)
    return tips


def _angle(cosine):
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def _bridge_candidates(tips, tree, points, point_pieces, point_axes, confidence, roots, rules):
    by_root = {}
    if not tips:
        return by_root
    source_angle = np.cos(np.deg2rad(rules.maximum_tip_angle_degrees))
    axis_angle = np.cos(np.deg2rad(rules.maximum_axis_angle_degrees))
    branch_angle = np.cos(np.deg2rad(rules.maximum_branch_tip_angle_degrees))
    for source, near in zip(tips, tree.query_ball_point(list(tips), rules.maximum_gap_voxels), strict=True):
        near = np.asarray(near, dtype=np.intp)
        # An existing boundary anchor may receive a new branch. Two anchors never merge here.
        near = near[(roots[point_pieces[near]] != 0) & (confidence[near] >= rules.minimum_axis_confidence)]
        if not len(near):
            continue
        offsets = points[near] - source
        distances = np.linalg.norm(offsets, axis=1)
        chord = offsets / distances[:, None]
        target_axes = point_axes[near]
        target_dot = np.abs(np.einsum("ij,ij->i", chord, target_axes))
        for outward in tips[source]:
            facing = chord @ outward
            alignment = np.abs(target_axes @ outward)
            continuation = (facing >= source_angle) & (target_dot >= axis_angle) & (alignment >= axis_angle)
            junction = ((facing >= branch_angle) & (target_dot <= np.sqrt(0.5))
                        & (distances <= rules.maximum_branch_gap_voxels))
            for pos in np.flatnonzero(continuation | junction):
                target = int(near[pos])
                root = int(roots[point_pieces[target]])
                kind = "aligned_continuation" if continuation[pos] else "side_branch"
                penalty = 1.5 * (1 - alignment[pos]) if continuation[pos] else 0.75
                rank = float(distances[pos] + 2 * (1 - facing[pos]) + penalty)
                key = (source, target)
                options = by_root.setdefault(root, {})
                if key not in options or rank < options[key][0]:
                    options[key] = (rank, float(distances[pos]), source, target, kind,
                                    _angle(facing[pos]), _angle(target_dot[pos]), _angle(alignment[pos]))
    return by_root


def _choose_bridge(options, points, occupancy, scores, eligible, rules, *, origin=None):
    best = None
    for links in options.values():
        # Prefer nearby and aligned connections before testing their full image route.
        for candidate in sorted(links.values()):
            rank, _, source, target, *_ = candidate
            if best is not None and rank >= best[0]:
                break
            a, b = np.asarray(source), points[target]
            if origin is not None:
                a, b = a - origin, b - origin
            bridge = scored_bridge(occupancy, scores, eligible, a, b,
                                   minimum_score=rules.minimum_bridge_score,
                                   tube_radius=rules.bridge_radius_voxels,
                                   maximum_stretch=rules.maximum_bridge_stretch)
            if bridge is None:
                continue
            cost = rank + 0.5 * (bridge.length - candidate[1]) + max(0.0, 0.15 - bridge.mean_score)
            if best is None or cost < best[0]:
                if origin is not None:
                    bridge = replace(bridge, voxels=bridge.voxels + origin)
                best = cost, candidate, bridge
    return best


def _choose_fine_bridge(options, points, occupancy, evidence, rules):
    """Score aligned continuations locally and require one supported anchor."""
    angle = FINE_GAP_SETTINGS["maximum_alignment_angle_degrees"]
    aligned = {}
    endpoints = []
    for root, proposals in options.items():
        for key, candidate in proposals.items():
            _, _, source, target, geometry, *angles = candidate
            if geometry == "aligned_continuation" and max(angles) <= angle:
                aligned.setdefault(root, {})[key] = candidate
                endpoints.extend((source, points[target]))
    if not aligned:
        return None, [], []

    # Keep the same search tube and its one-voxel obstacle margin in the crop.
    margin = int(np.ceil(rules.bridge_radius_voxels)) + 1
    origin = np.maximum(np.min(endpoints, axis=0) - margin, 0)
    stop = np.minimum(np.max(endpoints, axis=0) + margin + 1, occupancy.shape)
    box = tuple(slice(start, end) for start, end in zip(origin, stop, strict=True))
    scores, eligible = evidence(box)
    fine_rules = replace(rules, minimum_bridge_score=FINE_GAP_SETTINGS["minimum_bridge_score"])
    supported = {}
    for root, links in aligned.items():
        match = _choose_bridge({root: links}, points, occupancy[box], scores, eligible, fine_rules, origin=origin)
        if match is not None:
            supported[root] = match
    match = next(iter(supported.values())) if len(supported) == 1 else None
    return match, sorted(aligned), sorted(supported)


def boundary_contacts(labels):
    """Record the connected vessel patches on each outer slice."""
    contacts = []
    boundaries = [("first", 0)]
    if labels.shape[0] > 1:
        boundaries.append(("last", labels.shape[0] - 1))
    for side, slice_index in boundaries:
        plane = labels[slice_index]
        for group in np.unique(plane):
            if not group:
                continue
            patches, _ = ndimage.label(plane == group, structure=np.ones((3, 3), dtype=bool))
            for patch, bounds in enumerate(ndimage.find_objects(patches), start=1):
                origin = np.array([axis.start for axis in bounds])
                points = np.argwhere(patches[bounds] == patch) + origin
                center = points.mean(axis=0)
                y, x = points[np.argmin(np.sum((points - center)**2, axis=1))].tolist()
                contacts.append({"group": int(group), "side": side, "slice": slice_index,
                                 "coordinate_slice_y_x": [slice_index, y, x],
                                 "voxels": len(points),
                                 "bounds_y_x": [[axis.start, axis.stop - 1] for axis in bounds]})
    return contacts


def anchor_vessels(group_labels, coords, axes, confidence, scores, eligible=None, *,
                   rules=BOUNDARY_RULES, fine_gap_evidence=None):
    """Retain first or last slice contacts and attach supported interior pieces."""
    occupancy, pieces = _physical_pieces(group_labels)
    roots = np.zeros(len(pieces) + 1, dtype=np.intp)
    final_ids = np.zeros_like(roots)
    used_groups = set()
    extra_id = int(group_labels.max(initial=0))
    for piece in pieces:
        if piece.box[0].start == 0 or piece.box[0].stop == group_labels.shape[0]:
            roots[piece.id] = piece.id
            if piece.group in used_groups:
                extra_id += 1
                final_ids[piece.id] = extra_id
            else:
                final_ids[piece.id] = piece.group
                used_groups.add(piece.group)

    pending = [piece for piece in pieces if roots[piece.id] == 0]
    attachments = []
    review = {}
    if pending and np.any(roots):
        points = np.concatenate([piece.points for piece in pieces])
        point_pieces = occupancy[tuple(points.T)]
        tree = cKDTree(points)
        sample = _sample_axes(coords, axes, confidence, group_labels.shape)
        point_axes, axis_confidence = sample(points)
        tips = {piece.id: _tip_surfaces(piece, occupancy, sample, rules) for piece in pending}
        while pending:
            matches = []
            remaining_proposals = {}
            for piece in pending:
                candidates = _bridge_candidates(tips[piece.id], tree, points, point_pieces,
                                                point_axes, axis_confidence, roots, rules)
                if fine_gap_evidence is not None:
                    remaining_proposals[piece.id] = candidates
                match = _choose_bridge(candidates, points, occupancy, scores, eligible, rules)
                if match is not None:
                    matches.append((match[0], piece.id, match[1], match[2]))
                elif candidates:
                    closest = min(link for options in candidates.values() for link in options.values())
                    _, distance, a, target, geometry, source_angle, target_angle, axis_angle = closest
                    review[piece.id] = {"to": pieces[int(point_pieces[target]) - 1].group,
                                        "a": list(a), "b": points[target].tolist(),
                                        "distance_voxels": distance, "geometry": geometry,
                                        "source_to_chord_angle_degrees": source_angle,
                                        "target_to_chord_angle_degrees": target_angle,
                                        "axis_angle_degrees": axis_angle,
                                        "reason": "The directional proposal had no eligible, scored bridge."}
            fine_scale = not matches and fine_gap_evidence is not None
            if fine_scale:
                for piece in pending:
                    match, considered, supported = _choose_fine_bridge(
                        remaining_proposals[piece.id], points, occupancy, fine_gap_evidence, rules,
                    )
                    if match is not None:
                        matches.append((match[0], piece.id, match[1], match[2]))
                    else:
                        review.setdefault(piece.id, {})["fine_scale_repair"] = {
                            "considered_anchor_groups": [int(final_ids[root]) for root in considered],
                            "supported_anchor_groups": [int(final_ids[root]) for root in supported],
                        }
            if not matches:
                break

            _, piece_id, candidate, bridge = min(matches, key=lambda item: (item[0], item[1]))
            piece = pieces[piece_id - 1]
            _, distance, a, target, geometry, source_angle, target_angle, axis_angle = candidate
            receiver = int(point_pieces[target])
            root = roots[receiver]
            roots[piece_id] = root
            occupancy[tuple(piece.points.T)] = root
            occupancy[tuple(bridge.voxels.T)] = root
            attachment = {"from": piece.group, "to": pieces[receiver - 1].group,
                          "a": list(a), "b": points[target].tolist(), "group": int(final_ids[root]),
                          "kind": "boundary_attachment", "geometry": geometry, "status": "accepted",
                          "reason": "An exposed interior tip has a scored connection to a boundary-rooted vessel.",
                          "distance_voxels": distance, "source_to_chord_angle_degrees": source_angle,
                          "target_to_chord_angle_degrees": target_angle, "axis_angle_degrees": axis_angle,
                          "bridge_voxels": bridge.voxels.tolist(), "path_length_voxels": bridge.length,
                          "min_gap_score": bridge.minimum_score, "mean_gap_score": bridge.mean_score}
            if fine_scale:
                attachment.update({
                    "label": f"Fine-scale boundary attachment #{piece.group} to #{pieces[receiver - 1].group}",
                    "reason": "Fine-scale evidence supports an inferred bridge to one boundary-rooted vessel.",
                    "evidence_mode": "fine_scale",
                    "minimum_required_score": FINE_GAP_SETTINGS["minimum_bridge_score"],
                    "weak_bridge": bridge.minimum_score < rules.minimum_bridge_score,
                })
            attachments.append(attachment)
            pending = [other for other in pending if other.id != piece_id]

    rejected = []
    if pending:
        accepted_pieces = [piece for piece in pieces if roots[piece.id]]
        if accepted_pieces:
            accepted_points = np.concatenate([piece.points for piece in accepted_pieces])
            accepted_groups = np.repeat([piece.group for piece in accepted_pieces],
                                        [len(piece.points) for piece in accepted_pieces])
            tree = cKDTree(accepted_points)
        for piece in pending:
            row = {"group": piece.group, "voxels": len(piece.points), "status": "excluded",
                   "reason": "No nearby exposed tip aligns with a boundary-rooted vessel."
                   if accepted_pieces else "No group touches the first or last slice."}
            if accepted_pieces:
                distance, nearest = tree.query(piece.points)
                point = int(np.argmin(distance))
                row.update({"nearest_group": int(accepted_groups[nearest[point]]),
                            "nearest_distance_voxels": float(distance[point]),
                            "nearest_a": piece.points[point].tolist(),
                            "nearest_b": accepted_points[nearest[point]].tolist()})
            rejected.append({**row, **review.get(piece.id, {})})

    mapping = {}
    for piece in pieces:
        groups = mapping.setdefault(piece.group, set())
        if roots[piece.id]:
            groups.add(int(final_ids[roots[piece.id]]))
    remap = final_ids[roots]
    dtype = np.min_scalar_type(int(final_ids.max(initial=0)))
    labels = remap.astype(dtype)[occupancy]
    return BoundaryVessels(labels, boundary_contacts(labels), attachments, rejected,
                           {group: sorted(ids) for group, ids in mapping.items()})
