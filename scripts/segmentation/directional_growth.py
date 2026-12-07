"""Form seeded vessel groups from aligned growth and contact-first joining."""

from dataclasses import dataclass

import numpy as np

from scripts.segmentation.join_vessel_subcomponents import (
    endpoint_links, exposed_tips, group_sections, group_touching_sections,
)
from scripts.segmentation.normalization import Landmarks
from scripts.segmentation.vessel_subcomponents import directed_sections, winning_axes


@dataclass(frozen=True)
class DirectionalSegmentation:
    subcomponents: np.ndarray
    group_labels: np.ndarray
    coords: np.ndarray
    axes: np.ndarray
    confidence: np.ndarray
    winning_scale: np.ndarray
    provisional_sections: np.ndarray
    contact_sections: np.ndarray
    seed_rows: np.ndarray
    section_to_group: np.ndarray
    accepted_joins: list[dict]
    unresolved_joins: list[dict]


def segment_directional_support(
    raw: np.ndarray, scores: np.ndarray, support: np.ndarray, seeds: np.ndarray, landmarks: Landmarks,
    *, scales, raw_curvature_scale: float, wall_steps: int,
) -> DirectionalSegmentation:
    """Form seeded groups from aligned growth, wall fill, and contact-first joining."""
    coords = np.argwhere(support).astype(np.int32)
    points = tuple(coords.T)
    axes, confidence, reconstructed, winning_scale = winning_axes(raw, coords, landmarks, scales, raw_curvature_scale)
    if not np.allclose(reconstructed, scores[points], atol=2e-6, rtol=1e-5):
        raise ValueError("The Hessian directions were computed with different settings from the score map.")

    seed_rows = seeds[points]
    sections, tip_rows, outward = directed_sections(coords, axes, confidence, seed_rows, raw.shape, wall_steps=wall_steps)
    contact_roots, contact_decisions = group_touching_sections(coords, sections, raw.shape)
    touching = contact_roots[sections]
    tip_rows, tangents = exposed_tips(coords, touching, tip_rows, outward, axes, reconstructed)
    subcomponents = np.zeros(raw.shape, dtype=np.uint16 if sections.max(initial=0) < 65536 else np.uint32)
    subcomponents[points] = touching
    links = endpoint_links(coords, sections, subcomponents, tip_rows, tangents, scores, contact_roots=contact_roots)
    section_to_group, endpoint_decisions = group_sections(sections, seed_rows, links, contact_roots=contact_roots)
    groups = section_to_group[sections]

    subcomponents[points] = np.where(groups != 0, sections, 0)
    group_labels = np.zeros_like(subcomponents)
    group_labels[points] = groups
    accepted_joins = []
    unresolved_joins = []
    for decision in contact_decisions + endpoint_decisions:
        a, b = [int(section_to_group[decision[key]]) for key in ("from", "to")]
        if a and b:
            if decision["status"] == "accepted":
                accepted_joins.append({**decision, "group": a})
            elif a != b:
                unresolved_joins.append({**decision, "group": 0})

    return DirectionalSegmentation(
        subcomponents=subcomponents, group_labels=group_labels, coords=coords, axes=axes, confidence=confidence,
        winning_scale=winning_scale, provisional_sections=sections, contact_sections=touching, seed_rows=seed_rows,
        section_to_group=section_to_group, accepted_joins=accepted_joins, unresolved_joins=unresolved_joins,
    )
