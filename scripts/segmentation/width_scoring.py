"""Score vessel groups using their centerline width profiles and Hessian evidence."""

import numpy as np


FULL_LENGTH = 12.0
FULL_LENGTH_DIAMETERS = 4.0
FULL_ROUNDNESS = 0.60
FULL_COVERAGE = 0.80
JUMP_ALLOWANCE = 0.05
JUMP_PENALTY = 3.0


def lookup_axes(shape, coordinates, axes, confidence):
    keyed = np.ravel_multi_index(coordinates.T, shape)

    def sample(points):
        query = np.ravel_multi_index(points.T, shape)
        index = np.searchsorted(keyed, query)
        closest = index.clip(max=len(keyed) - 1)
        found = (index < len(keyed)) & (keyed[closest] == query)
        return np.where(found[:, None], axes[closest], 0), np.where(found, confidence[closest], 0)

    return sample


def group_metrics(profiles, lengths, values, cutoff):
    widths = np.concatenate([profile["widths"][profile["interior"]] for profile in profiles]) if profiles else np.empty(0)
    aspects = np.concatenate([profile["aspects"][profile["interior"]] for profile in profiles]) if profiles else np.empty(0)
    valid = np.isfinite(widths)
    samples = int(valid.sum())
    comparisons = sum(int(np.isfinite(profile["ratios"]).sum()) for profile in profiles)
    jumps = sum(int(profile["jumps"].sum()) for profile in profiles)
    fraction = jumps / comparisons if comparisons else None
    median_width = float(np.median(widths[valid])) if samples else None
    median_aspect = float(np.median(aspects[valid])) if samples else None
    longest = max(lengths, default=0.0)
    coverage = samples / len(widths) if len(widths) else 0.0
    length_factor = min(1.0, longest / max(FULL_LENGTH, FULL_LENGTH_DIAMETERS * median_width)) if samples else 0.0
    aspect_factor = min(1.0, median_aspect / FULL_ROUNDNESS) if samples else 0.0
    continuity = 1 / (1 + JUMP_PENALTY * max(0.0, (fraction or 0.0) - JUMP_ALLOWANCE))
    geometry = length_factor * aspect_factor * continuity * min(1.0, coverage / FULL_COVERAGE)
    lower, median = np.percentile(values, [25, 50])
    hessian = float(np.sqrt(lower * median))
    score = float(np.sqrt(hessian * geometry))
    return {"score": score, "passed": score >= cutoff, "hessian_evidence": hessian, "geometry": geometry,
            "branches": len(lengths), "total_arc_length": sum(lengths), "longest_branch_length": longest,
            "median_width": median_width, "median_roundness": median_aspect, "width_sections": samples,
            "interior_stations": len(widths), "width_coverage": coverage, "width_comparisons": comparisons,
            "abrupt_changes": jumps, "abrupt_change_fraction": fraction, "length_factor": length_factor,
            "roundness_factor": aspect_factor, "width_continuity_factor": continuity}
