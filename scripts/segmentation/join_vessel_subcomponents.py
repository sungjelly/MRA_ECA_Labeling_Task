"""Join touching vessel sections before testing outward-facing ends across gaps."""

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

from scripts.segmentation.vessel_subcomponents import neighbor_edges


TIP_NEIGHBORHOOD = 4.0
MAX_REVIEW_DISTANCE = 8.0
MAX_JOIN_GAP = 4.0
MIN_CHORD_SCORE = 0.15
FACING_COSINE = np.cos(np.deg2rad(40))
CONTACT_TYPES = ("face", "edge", "corner")


def section_root(parent, label):
    while parent[label] != label:
        parent[label] = parent[parent[label]]
        label = parent[label]
    return label


def group_touching_sections(coords, sections, shape):
    """Join actual 26-neighbor contacts in face, edge, then corner order."""
    contacts = {}
    for source, target, step in neighbor_edges(coords, shape):
        a, b = sections[source], sections[target]
        boundary = (a != b) & (a > 0) & (b > 0)
        kind = np.count_nonzero(step) - 1
        for first, second in zip(source[boundary], target[boundary], strict=True):
            if sections[first] > sections[second]:
                first, second = second, first
            pair = (int(sections[first]), int(sections[second]))
            if pair not in contacts:
                contacts[pair] = [0, 0, 0], {}
            counts, examples = contacts[pair]
            counts[kind] += 1
            examples.setdefault(kind, (first, second))

    preferred = []
    for pair, (counts, examples) in contacts.items():
        kind = min(examples)
        preferred.append((kind, -counts[kind], pair, counts, examples[kind]))
    preferred.sort(key=lambda item: item[:3])

    parent = np.arange(int(sections.max(initial=0)) + 1, dtype=np.int32)
    decisions = []
    for kind, _, (a, b), counts, (first, second) in preferred:
        a_root, b_root = section_root(parent, a), section_root(parent, b)
        if a_root == b_root:
            continue
        parent[b_root] = a_root
        contact = CONTACT_TYPES[kind]
        decisions.append({
            "from": a, "to": b, "a": coords[first].tolist(), "b": coords[second].tolist(),
            "kind": "direct_contact", "contact_type": contact,
            "contact_counts": dict(zip(CONTACT_TYPES, counts, strict=True)),
            "distance_voxels": float(np.sqrt(kind + 1)), "status": "accepted",
            "label": f"{contact.title()} contact · #{a} to #{b}",
            "reason": f"{counts[kind]} directly adjacent {contact}-sharing voxel pair(s). Contact takes priority over gap joins.",
        })
    roots = np.array([section_root(parent, index) for index in range(parent.size)], dtype=np.int32)
    return roots, decisions


def exposed_tips(coords, sections, tips, directions, axes, scores):
    """Require an exposed forward direction and average axes just behind the endpoint."""
    tree = cKDTree(coords)
    points, tangents = [], []
    for row, outward, nearby in zip(
        tips, directions, tree.query_ball_point(coords[tips], TIP_NEIGHBORHOOD), strict=True,
    ):
        nearby = np.asarray(nearby, dtype=np.intp)
        nearby = nearby[sections[nearby] == sections[row]]
        offsets = coords[nearby] - coords[row]
        along = offsets @ outward
        lateral = np.linalg.norm(offsets - along[:, None] * outward, axis=1)
        near_axis = lateral <= 1.15 + 0.30 * np.abs(along)
        if np.any(near_axis & (along > 1.25)):
            continue
        body = nearby[near_axis & (along < -0.75)]
        if len(body) < 2:
            continue
        alignment = axes[body] @ outward
        reliable = np.abs(alignment) >= 0.5
        along_body = axes[body[reliable]] * np.sign(alignment[reliable, None])
        tangent = outward * scores[row] + np.sum(along_body * scores[body[reliable], None], axis=0)
        points.append(row)
        tangents.append(tangent / np.linalg.norm(tangent))

    if not points:
        return np.empty(0, dtype=np.intp), np.empty((0, 3), dtype=np.float32)
    rows, tangents = np.asarray(points), np.asarray(tangents)
    duplicates = cKDTree(coords[rows]).query_ball_point(coords[rows], 2.5)
    active = np.ones(len(rows), dtype=bool)
    keep = []
    for item in np.argsort(-scores[rows], kind="stable"):
        if not active[item]:
            continue
        keep.append(item)
        neighbors = np.asarray(duplicates[item], dtype=np.intp)
        same = sections[rows[neighbors]] == sections[rows[item]]
        similar = tangents[neighbors] @ tangents[item] >= 0.7
        active[neighbors[same & similar]] = False
    return rows[keep], tangents[keep]


def endpoint_links(coords, sections, section_volume, tips, tangents, scores, *, contact_roots=None):
    """Propose links from endpoint geometry, then examine the intervening image."""
    positions = coords[tips]
    joined_sections = sections if contact_roots is None else contact_roots[sections]
    pairs = cKDTree(positions).query_pairs(MAX_REVIEW_DISTANCE, output_type="ndarray")
    links = []
    for first, second in pairs:
        a_id, b_id = sections[tips[[first, second]]]
        a_group, b_group = joined_sections[tips[[first, second]]]
        if a_group == b_group:
            continue
        a, b = positions[[first, second]]
        step = b - a
        distance = np.linalg.norm(step)
        direction = step / distance
        facing = min(tangents[first] @ direction, tangents[second] @ -direction)
        if facing < FACING_COSINE:
            continue
        # Nearest index samples decide whether pieces touch. For a real gap,
        # require a continuous scored chord rather than a single bright voxel.
        chord = np.linspace(a, b, int(np.ceil(distance * 4)) + 1)
        labels = section_volume[tuple(np.rint(chord).astype(np.intp).T)]
        foreign = np.any((labels != 0) & (labels != a_group) & (labels != b_group))
        between = labels == 0
        gap_scores = map_coordinates(scores, chord[between].T, order=1, prefilter=False)
        if gap_scores.size:
            chord_score = float(gap_scores.min())
        else:
            chord_score = None
        # An unseeded gap can link existing section IDs, but never supplies new foreground.
        if foreign:
            reason = "A third section crosses the endpoint chord."
        elif distance > MAX_JOIN_GAP and between.any():
            reason = "Aligned ends with a gap longer than the automatic join limit."
        elif chord_score is not None and chord_score < MIN_CHORD_SCORE:
            reason = "Aligned ends with weak or unscored evidence between them."
        else:
            reason = None
        links.append({"from": int(a_id), "to": int(b_id), "a": a.tolist(), "b": b.tolist(), "kind": "endpoint",
                      "a_tip": int(first), "b_tip": int(second), "distance_voxels": float(distance),
                      "max_axis_to_chord_angle_degrees": float(np.degrees(np.arccos(np.clip(facing, -1, 1)))),
                      "min_gap_score": chord_score, "review_reason": reason})
    return links


def group_sections(sections, seeds, links, *, contact_roots=None):
    """Add at most one join per endpoint to the contact groups and retain seeded groups."""
    count = int(sections.max(initial=0))
    parent = np.arange(count + 1, dtype=np.int32) if contact_roots is None else contact_roots.copy()

    preferred = sorted(links, key=lambda link: (link["review_reason"] is not None,
                                                link["distance_voxels"], link["max_axis_to_chord_angle_degrees"]))
    used = set()
    review_pairs = set()
    decisions = []
    for link in preferred:
        a, b = link["from"], link["to"]
        a_root, b_root = section_root(parent, a), section_root(parent, b)
        if a_root == b_root:
            continue
        tips = {link["a_tip"], link["b_tip"]}
        reason = link["review_reason"]
        if reason is None and not used.isdisjoint(tips):
            reason = "One endpoint already has a stronger accepted continuation."
        if reason is None:
            parent[b_root] = a_root
            used.update(tips)
            decisions.append({**link, "status": "accepted", "reason": "Facing ends with supported contact or a short scored gap."})
        else:
            pair = tuple(sorted((a, b)))
            if pair not in review_pairs:
                decisions.append({**link, "status": "review", "reason": reason})
                review_pairs.add(pair)

    section_roots = np.array([section_root(parent, index) for index in range(count + 1)], dtype=np.int32)
    roots = section_roots[sections]
    seeded_roots = np.unique(roots[seeds])
    kept = seeded_roots[seeded_roots != 0]
    sizes = np.bincount(roots, minlength=count + 1)
    order = kept[np.argsort(-sizes[kept], kind="stable")]
    ids = np.zeros(count + 1, dtype=np.int32)
    ids[order] = np.arange(1, len(order) + 1, dtype=np.int32)
    return ids[section_roots], decisions
