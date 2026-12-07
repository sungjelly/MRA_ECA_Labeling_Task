"""Extract ordered branch centerlines from a three-dimensional vessel mask."""

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

from scripts.segmentation.vessel_subcomponents import neighbor_edges


def _skeleton_adjacency(points: np.ndarray, shape: tuple[int, ...]) -> list[set[int]]:
    """Remove diagonal shortcuts through two strictly shorter skeleton edges."""
    neighbors = [set() for _ in points]
    diagonal_edges = []
    for starts, ends, step in neighbor_edges(points, shape):
        length_squared = int(step @ step)
        for left, right in zip(starts, ends, strict=True):
            neighbors[left].add(right)
            neighbors[right].add(left)
            if length_squared > 1:
                diagonal_edges.append((left, right, length_squared))

    # Test against a snapshot so that pruning is independent of edge order.
    pruned = [adjacent.copy() for adjacent in neighbors]
    for left, right, length_squared in diagonal_edges:
        shortcuts = neighbors[left] & neighbors[right]
        for middle in shortcuts:
            a = points[left] - points[middle]
            b = points[right] - points[middle]
            if a @ a < length_squared and b @ b < length_squared:
                pruned[left].remove(right)
                pruned[right].remove(left)
                break
    return pruned


def _junction_clusters(neighbors: list[set[int]]) -> np.ndarray:
    """Label adjacent high-degree skeleton voxels as a single junction."""
    is_junction = np.array([len(adjacent) > 2 for adjacent in neighbors], dtype=bool)
    clusters = np.zeros(len(neighbors), dtype=np.int32)
    cluster = 0
    for first in np.flatnonzero(is_junction):
        if clusters[first]:
            continue
        cluster += 1
        clusters[first] = cluster
        pending = [first]
        while pending:
            current = pending.pop()
            for other in neighbors[current]:
                if is_junction[other] and not clusters[other]:
                    clusters[other] = cluster
                    pending.append(other)
    return clusters


def trace_centerlines(mask: np.ndarray) -> list[dict]:
    """Return branch paths in local slice, y, x coordinates.

    A closed cycle repeats its first point as its final point. Junction flags
    refer to the boundary skeleton voxels of a collapsed junction cluster.
    """
    volume = np.asarray(mask, dtype=bool)
    if volume.ndim != 3:
        raise ValueError("Centerline extraction requires a three-dimensional mask.")
    if not np.any(volume):
        return []

    points = np.argwhere(skeletonize(volume, method="lee"))
    neighbors = _skeleton_adjacency(points, volume.shape)
    junctions = _junction_clusters(neighbors)
    visited = set()
    paths = []

    def edge(a: int, b: int) -> tuple[int, int]:
        return (min(a, b), max(a, b))

    def follow(first: int, second: int) -> None:
        branch = [first]
        previous, current = first, second
        while edge(previous, current) not in visited:
            visited.add(edge(previous, current))
            branch.append(current)
            if current == first or len(neighbors[current]) != 2:
                break
            following = next(node for node in neighbors[current] if node != previous)
            previous, current = current, following
        start_junction, end_junction = int(junctions[branch[0]]), int(junctions[branch[-1]])
        paths.append({"points": points[branch], "closed": branch[-1] == first,
                      "start_junction": bool(start_junction), "end_junction": bool(end_junction),
                      "start_junction_id": start_junction, "end_junction_id": end_junction})

    # Skip intra-junction edges but retain their boundary points as path ends.
    for a in np.flatnonzero(junctions):
        visited.update(edge(a, b) for b in neighbors[a] if junctions[a] == junctions[b])
    for a, adjacent in enumerate(neighbors):
        if len(adjacent) == 2:
            continue
        for b in sorted(adjacent):
            if edge(a, b) not in visited:
                follow(a, b)
    # A ring has no degree-one or junction node from which to start a path.
    for a, adjacent in enumerate(neighbors):
        for b in sorted(adjacent):
            if edge(a, b) not in visited:
                follow(a, b)

    # Preserve small components for scoring even if Lee thinning eliminates them.
    labels, count = ndimage.label(volume, structure=np.ones((3, 3, 3), dtype=bool))
    represented = {int(labels[tuple(path["points"][0])]) for path in paths}
    if len(represented) < count:
        for label, bounds in enumerate(ndimage.find_objects(labels), start=1):
            if label in represented:
                continue
            cropped = np.pad(labels[bounds] == label, 1)
            distance = ndimage.distance_transform_edt(cropped)
            center = np.array(np.unravel_index(distance.argmax(), distance.shape)) - 1
            point = center + np.array([axis.start for axis in bounds])
            paths.append({"points": point[None, :], "closed": False,
                          "start_junction": False, "end_junction": False,
                          "start_junction_id": 0, "end_junction_id": 0})
    return paths
