"""Plot representative branch-width profiles from the contact-first scans."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from scripts.project_paths import OUTPUT_DIR


INK = "#192e40"
MUTED = "#516577"
TEAL = "#007582"
JUMP = "#bb3e35"
TRIMMED = "#8999a7"
GRID = "#e4ebf0"


def optional_float(row, key):
    return float(row[key]) if row[key] else float("nan")


def load_case(root, case_id):
    folder = root / case_id
    report = json.loads((folder / f"{case_id}_width_vesselness.json").read_text(encoding="utf-8"))
    branches = defaultdict(list)
    with (folder / f"{case_id}_width_profiles.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (int(row["group"]), int(row["branch"]))
            branches[key].append((float(row["arc_length"]), optional_float(row, "width"),
                                  row["interior"] == "True", optional_float(row, "local_width_ratio"),
                                  row["abrupt_width_change"] == "True"))
    profiles = {key: np.array(sorted(rows), dtype=float) for key, rows in branches.items()}
    return {row["id"]: row for row in report["groups"]}, profiles, report["settings"]


def interior_span(profile):
    measured = profile[(profile[:, 2] == 1) & np.isfinite(profile[:, 1]), 0]
    return float(np.ptp(measured)) if len(measured) else 0.0


def measured_branch(profiles, group):
    candidates = [key for key in profiles if key[0] == group]
    return max(candidates, key=lambda key: (interior_span(profiles[key]), -key[1]))


def choose_examples(case_a, case_b):
    groups_a, profiles_a, _ = case_a
    groups_b, profiles_b, _ = case_b
    ref_group = max((group for group in groups_a if any(key[0] == group for key in profiles_a)),
                    key=lambda group: groups_a[group]["eca_reference_voxels"])
    smooth = measured_branch(profiles_a, ref_group)

    candidates = [(key, profile) for key, profile in profiles_a.items()
                  if groups_a[key[0]]["eca_reference_voxels"] == 0
                  and np.count_nonzero(np.isfinite(profile[:, 3])) >= 8
                  and np.any(profile[:, 4] == 1)]
    def irregular_rank(entry):
        key, profile = entry
        group = groups_a[key[0]]
        changed_decision = group["previous_passed"] and not group["passed"]
        return (changed_decision, group["voxels"] if changed_decision else 0, np.count_nonzero(profile[:, 4]),
                np.nanmax(profile[:, 3]), interior_span(profile))

    irregular, _ = max(candidates, key=irregular_rank)
    weak = measured_branch(profiles_b, 8)
    focused = measured_branch(profiles_b, 10)

    return (("12869", smooth, profiles_a[smooth], groups_a[smooth[0]], "Overlaps supplied ECA reference"),
            ("12869", irregular, profiles_a[irregular], groups_a[irregular[0]], "Multiple flagged width comparisons"),
            ("709850", weak, profiles_b[weak], groups_b[weak[0]], "Below the earlier Hessian screen"),
            ("709850", focused, profiles_b[focused], groups_b[focused[0]], "Previously inspected thin candidate"))


def draw_panel(ax, example, y_limit):
    case, (group, branch), profile, metrics, context = example
    arc, width, interior, ratio, jump = profile.T
    valid = (interior == 1) & np.isfinite(width)
    trimmed = (interior == 0) & np.isfinite(width)
    flagged = (jump == 1) & valid
    compared = int(np.count_nonzero(np.isfinite(ratio)))

    ax.text(0, 1.145, f"{case}  ·  Group {group}  ·  Branch {branch}", transform=ax.transAxes,
            fontsize=12, fontweight="bold", color=INK, va="bottom")
    ax.text(0, 1.045, context, transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom")
    ax.plot(arc, np.where(valid, width, np.nan), color=TEAL, lw=1.8, zorder=2)
    ax.scatter(arc[valid], width[valid], color=TEAL, s=8, linewidths=0, zorder=3)
    ax.scatter(arc[trimmed], width[trimmed], color=TRIMMED, s=14, linewidths=0, zorder=3)
    ax.scatter(arc[flagged], width[flagged], facecolors="white", edgecolors=JUMP, s=36,
               linewidths=1.3, marker="D", zorder=4)
    status = "Passes screen" if metrics["passed"] else "Below cutoff"
    ax.text(0.98, 0.95, f"{np.count_nonzero(flagged)} of {compared} comparisons flagged\n"
            f"Group score {metrics['score']:.3f} · {status}", transform=ax.transAxes, va="top", ha="right",
            fontsize=8.5, color=MUTED,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": GRID, "alpha": 0.94})
    ax.set(xlim=(0, float(arc[-1]) * 1.02), ylim=(0, y_limit))
    ax.xaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.tick_params(labelsize=9, colors=MUTED, length=3)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT_DIR / "vessel_width_scores")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    case_a, case_b = (load_case(args.input_dir, case_id) for case_id in ("12869", "709850"))
    examples = choose_examples(case_a, case_b)
    settings = case_a[2]
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.9), facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.18, top=0.76, wspace=0.22, hspace=0.73)
    fig.text(0.09, 0.947, "Width continuity along vessel centerlines", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.09, 0.897, "Cross-sections of the segmented mask along four branch traces", fontsize=11, color=MUTED)

    for row, pair in zip(axes, (examples[:2], examples[2:]), strict=True):
        maximum = max(float(np.nanmax(example[2][:, 1])) for example in pair)
        y_limit = max(4.0, np.ceil(maximum + max(1.0, 0.35 * maximum)))
        for ax, example in zip(row, pair, strict=True):
            draw_panel(ax, example, y_limit)
    for ax in axes[:, 0]:
        ax.set_ylabel("Width (voxel-index units)", color=INK, fontsize=10, labelpad=7)
    for ax in axes[1, :]:
        ax.set_xlabel("Centerline arc length (voxel-index units)", color=INK, fontsize=10, labelpad=7)
    legend = [Line2D([], [], color=TEAL, lw=1.8, marker="o", markersize=3, label="Interior station"),
              Line2D([], [], color=TRIMMED, marker="o", ls="none", markersize=4, label="End or junction station"),
              Line2D([], [], color=JUMP, marker="D", markerfacecolor="white", ls="none", markersize=5,
                     label="Width change flagged")]
    fig.legend(handles=legend, loc="lower left", bbox_to_anchor=(0.075, 0.07), ncol=3,
               frameon=False, fontsize=9.5, columnspacing=2, labelcolor=MUTED)
    fig.text(0.09, 0.052, f"A flag requires a width ratio of at least {settings['jump_width_ratio']:.2f} "
             f"and an absolute difference of at least {settings['jump_absolute_width_voxels']:.2f} voxel-index units.",
             fontsize=8.5, color=MUTED)

    output = args.output or args.input_dir / "width_profile_examples.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
