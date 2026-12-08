# MRA ECA labeling baseline

This repository contains code for generating raw MIP viewers and segmenting vessel candidates from TOF MRA scans. Component IDs identify connected regions for downstream anatomical ECA labeling.

To reproduce the results, place the supplied scans and example ECA mask in `data/raw/`. Links to [vessel segmentation](outputs/vessel%20segmentation/) and [end-slice maps](outputs/slice%20boundary%20maps/README.md) refer to locally generated files.

## Final vessel segmentation

Run [the segmentation entry point](scripts/segment_vessels.py) on both supplied scans from the workspace root.

```powershell
& .\.venv\Scripts\python.exe -B .\scripts\segment_vessels.py
```

The entry point starts from the raw scans and uses a **0.60 seed score**, **0.30 growth score**, and **two wall-fill rounds**. Contact-first concatenation and strict endpoint joining produce the initial groups. A second pass searches within **5 voxels** of exposed tips on groups wholly inside the volume. It accepts a bridge to a slice-contact group when the outward tip angle is at most **80°**, the source and target axes differ by at most **35°**, and a short 26-connected path passes the intensity and contrast eligibility gates and has a minimum Hessian score of **0.07**. The pipeline applies the **0.50 width-score cutoff** to the repaired groups. [Branch join implementation](scripts/segmentation/branch_joins.py)

The boundary stage anchors physically connected, width-passing regions that touch slice 0 or the last slice. Each 8-connected patch on those planes gets a representative contact voxel and a patch size. For interior fragments, the ordinary attachment search tests exposed ends against local vessel axes within **9 voxels** for a continuation and **5 voxels** for a side branch. A 26-connected route with a minimum Hessian score of **0.08** attaches the fragment to an anchored group. A contact records where the mask meets the first or last scan slice. [Boundary implementation](scripts/segmentation/boundary_vessels.py)

After ordinary attachments, the fine-scale pass locally rescores gaps from the remaining interior tips using Hessian Gaussian scales `(0.35, 0.60, 0.60)`, `(0.45, 0.75, 0.75)`, and `(0.50, 0.90, 0.90)` in slice, y, x voxel units. It uses an in-plane contrast Gaussian with sigma **2** and recalibrates the contrast cutoff at the same tissue percentile. A connection requires a gap within **9 voxels**, three alignment angles of at most **35°**, and a route with a minimum local Hessian score of **0.015** to exactly one boundary-rooted group. [Fine-scale evidence](scripts/segmentation/fine_gap_evidence.py)

The final pass extends open centerline tips of branches that touch neither outer slice before growth. It scores the raw scan at the original Hessian scales and requires a score **above 0.15** at every added voxel. The 26-connected search reaches up to **15 voxels** forward, with a radius that widens from **2 to 4.25 voxels**. Competing additions that would join different groups are discarded. [Endpoint growth implementation](scripts/segmentation/endpoint_growth.py)

| Case | 3D review | Boundary contacts | Binary vessel mask | Group IDs | Run report |
| --- | --- | --- | --- | --- | --- |
| 12869 | [Viewer](outputs/vessel%20segmentation/final_vessel_segmentation/12869/12869_vessels_3d.html) | [CSV](outputs/vessel%20segmentation/final_vessel_segmentation/12869/12869_boundary_contacts.csv) | [NPY](outputs/vessel%20segmentation/final_vessel_segmentation/12869/12869_vessel_mask.npy) | [NPZ](outputs/vessel%20segmentation/final_vessel_segmentation/12869/12869_vessel_groups.npz) | [JSON](outputs/vessel%20segmentation/final_vessel_segmentation/12869/12869_vessel_segmentation.json) |
| 709850 | [Viewer](outputs/vessel%20segmentation/final_vessel_segmentation/709850/709850_vessels_3d.html) | [CSV](outputs/vessel%20segmentation/final_vessel_segmentation/709850/709850_boundary_contacts.csv) | [NPY](outputs/vessel%20segmentation/final_vessel_segmentation/709850/709850_vessel_mask.npy) | [NPZ](outputs/vessel%20segmentation/final_vessel_segmentation/709850/709850_vessel_groups.npz) | [JSON](outputs/vessel%20segmentation/final_vessel_segmentation/709850/709850_vessel_segmentation.json) |

Use **Vessel additions** to review the endpoint growth and **Join review** to inspect a bridge. **Boundary contacts** locates each final contact patch. The NPY gives the binary mask and the NPZ stores vessel IDs under `group_labels` and added voxels under `endpoint_growth_mask`. Both use array order `(slice, y, x)`. The JSON includes growth settings, join geometry, source-to-final group IDs, and excluded fragments. Use `--case 709850` for one scan or `--output-dir` to choose a run directory. Use `--no-endpoint-growth` to regenerate the original boundary-connected masks or `--no-fine-gap-repair` for the fine-scale control.

| Case | Reviewed joins | Final groups | Endpoint additions | Final voxels | First / last slice patches |
| --- | --- | ---: | ---: | ---: | ---: |
| 709850 | #8 into #6 with 3 bridge voxels, #10 into #4 with 7 inferred bridge voxels | 7 | 225 | 97,415 | 8 / 9 |
| 12869 | #26 into #7 with 1 bridge voxel | 20 | 152 | 38,603 | 23 / 16 |

In 709850, the attachment retains all **96** original voxels of #10 in group #4, bringing it from **15,697 to 15,800** voxels before endpoint growth. The run report flags both reviewed 709850 bridges as weak. The #8-to-#6 bridge scores as low as **0.077**, and the inferred #10-to-#4 bridge scores as low as **0.01887**. In 12869, the final mask overlaps **2,651 of 4,851** voxels (54.65%) in the supplied ECA reference.

## Script layout

| Path | Purpose |
| --- | --- |
| [segment_vessels.py](scripts/segment_vessels.py) | Final raw-to-vessel entry point |
| [segmentation/](scripts/segmentation/) | Reusable normalization, Hessian scoring, directional growth, joining, centerlines, and width scoring |
| [viewers/](scripts/viewers/) | Raw and segmented MIP exporters, Hessian score viewer, and HTML templates |
| [experiments/](scripts/experiments/) | Standalone runs for reproducing the baseline, branch extension, and intermediate comparisons |
| [diagnostics/](scripts/diagnostics/) | Histogram plots, width profiles, and vessel-interface measurements |

Run the categorized tools as modules from the workspace root using the commands below. The finalized command above remains the entry point for producing the final masks.

## Review the scans

| Case | Original 3D MIP | Segmented 3D MIP | Components | Selected voxels | Calibration |
| --- | --- | --- | ---: | ---: | --- |
| 12869 | [Original with supplied ECA overlay](outputs/vessel%20segmentation/previews/12869/12869_3d.html) | [Baseline overlay](outputs/vessel%20segmentation/baseline/12869/12869_segmented_mip.html) | 46 | 220,583 | [JSON](outputs/vessel%20segmentation/baseline/12869/12869_calibration.json) |
| 709850 | [Original](outputs/vessel%20segmentation/previews/709850/709850_3d.html) | [Baseline overlay](outputs/vessel%20segmentation/baseline/709850/709850_segmented_mip.html) | 7 | 122,717 | [JSON](outputs/vessel%20segmentation/baseline/709850/709850_calibration.json) |

Open the HTMLs locally in a browser with WebGL 2. In the segmented viewers, choose **Components only** or **MRA only** under **Display**, and choose an ID under **Visible components** to isolate it. Drag to rotate, scroll to zoom, and Shift-drag to pan. Each colored pixel comes from the brightest displayed voxel on that ray among the enabled components. Slice depth is adjustable in voxel units because the NumPy files lack physical spacing and orientation.

The [normalization and threshold plots](outputs/vessel%20segmentation/baseline/normalization_diagnostics.png) show both raw histograms, their normalized overlay, and the local-contrast distributions used to calibrate the cutoffs.

## Follow-up on faint branches in 709850

Open the [branch comparison MIP](outputs/vessel%20segmentation/branch_extension/709850/709850_branch_extension.html) and isolate component 1 or 5. Magenta marks new voxels. The **Branch additions** selector toggles the baseline, additions, and full component view in the same orientation.

The baseline raw growth cutoff is 15.923. At the previously inspected component 1 tip, voxel `(78, 375, 508)` has raw intensity 15.335 and normalized local contrast 0.348, well above the baseline contrast cutoff of 0.115. Removing the late intensity gate reaches this voxel and the two adjacent ridge points on slices 77 and 79. The component 5 additions also contain distal candidates well below the old intensity cutoff. [TOF MRA vessel tracking and signal loss](https://pmc.ncbi.nlm.nih.gov/articles/PMC8081668/)

The second stage starts from the completed baseline components, whose original seeds require raw intensity of at least 21.497. It propagates into background voxels with local contrast of at least **0.160**, the scan's tissue-band 99th percentile, for up to **15** 26-neighbor steps. This stage uses no absolute intensity floor. Competing claims and new contact with other component IDs are excluded. Each addition remains reachable from its original component under the step limit.

| Component | Added voxels | Below old growth intensity | At least four voxels from baseline |
| --- | ---: | ---: | ---: |
| 1 | 6,698 | 6,676 | 1,850 |
| 5 | 4,872 | 4,834 | 1,261 |

At the same contrast cutoff, increasing the budget from 10 to 15 steps added 1,515 voxels, of which 1,461 were at least four voxels from the baseline. Using the more permissive tissue p95 cutoff at 15 steps added 20,683 voxels. The p99 run keeps the comparison focused on stronger local contrast. Both components reach the 15-step limit and still have faint visible continuations. [Threshold and step-length comparison](outputs/vessel%20segmentation/branch_extension/709850/709850_sensitivity.csv)

A separate two-scale Hessian check scores bright-tube shape at the added voxels. The median score is 0 within three voxels of the baseline in both components. At four or more voxels it rises to 0.283 for component 1 and 0.243 for component 5. The comparison flags substantial boundary thickening near the original masks and more tube-like structure farther away. The Hessian is a review measurement after propagation, and vessel identity remains a visual assessment. The [voxel evidence](outputs/vessel%20segmentation/branch_extension/709850/709850_added_voxels.npz) contains coordinates, component ID, distance, raw intensity, local contrast, and Hessian measurements for each addition.

Generate the comparison from the workspace root. Use `--output-dir` for an alternative cutoff or step budget so the saved comparison remains available.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.extend_branches
```

## Hessian score maps

The interactive score maps for [12869](outputs/vessel%20segmentation/hessian_scores/12869/12869_hessian_scores_3d.html) and [709850](outputs/vessel%20segmentation/hessian_scores/709850/709850_hessian_scores_3d.html) show the maximum Hessian vesselness score along each viewing ray. Rotate the view or lower **Minimum score** to inspect faint candidates. **Display** switches between the score overlay, scores alone, grayscale MRA, and the eligibility mask. The table gives the 709850 calibration.

| Pre-Hessian gate | Binary baseline | Score map |
| --- | ---: | ---: |
| Raw intensity | 15.923 | 7.561 (tissue mode) |
| Normalized local contrast | 0.11522 (tissue-band p95) | 0.07762 (tissue-band p85) |
| Eligible voxels | 132,245 | 3,210,629 |

Both relaxed gates must pass. Their intersection includes all 11,570 voxels from the prior branch-extension run and covers 6.80% of the scan. For each of five Gaussian scales, the scorer smooths the whole raw scan on an affine intensity scale and evaluates scale-normalized Hessians only at eligible coordinates. It applies the archived bright-tube shape and curvature-strength terms and takes the maximum across scales. The bounds are 0 and approximately 0.865. The scales are in voxel units. The map contains 3,045,657 positive scores and 164,972 evaluated zeros. One previously inspected component 5 tip at `(69, 470, 223)` scores 0.0377. A high score indicates tube-like intensity curvature and can also occur in nonvascular structures. [Frangi et al., multiscale vessel enhancement filtering](https://doi.org/10.1007/BFb0056195)

The [score arrays](outputs/vessel%20segmentation/hessian_scores/709850/709850_hessian_scores.npz) hold the `float32` scores and Boolean eligibility mask in `(slice, y, x)` order. The mask distinguishes excluded locations from eligible locations with zero response. The [settings and counts](outputs/vessel%20segmentation/hessian_scores/709850/709850_hessian_settings.json) record the exact cutoffs and score distribution.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.score_hessian
& .\.venv\Scripts\python.exe -B -m scripts.experiments.score_hessian --case 12869
```

## Seed and growth thresholds of 0.60 and 0.30

Seeds must satisfy the original baseline intensity and contrast cutoffs and Hessian vesselness **≥ 0.60**. Growth repeatedly adds 26-connected neighbors that satisfy Hessian vesselness **≥ 0.30** and the chosen intensity and contrast gates. Both variants start with the same seeds. The baseline-gates variant uses the original growth intensity and contrast cutoffs. The relaxed variant uses the eligibility gates from the score maps.

| Scan | Seed voxels | Baseline growth gates | Relaxed growth gates | Comparison |
| --- | ---: | ---: | ---: | --- |
| 12869 | 18,942 | 42,361 voxels in 37 components | 44,096 voxels in 34 components | [Rotatable MIP](outputs/vessel%20segmentation/hessian_seeded/12869/12869_hessian_seeded_3d.html) · [Settings](outputs/vessel%20segmentation/hessian_seeded/12869/12869_hessian_seeded_settings.json) |
| 709850 | 48,042 | 92,002 voxels in 10 components | 97,336 voxels in 10 components | [Rotatable MIP](outputs/vessel%20segmentation/hessian_seeded/709850/709850_hessian_seeded_3d.html) · [Settings](outputs/vessel%20segmentation/hessian_seeded/709850/709850_hessian_seeded_settings.json) |

Use **Growth gates** to switch variants or highlight the relaxed-only voxels in magenta. The viewer uses the relaxed-run component colors in both views for comparison. Each case's `*_hessian_seeded_labels.npz` stores the Boolean seed mask and separate component label arrays for both variants.

In 12869, the relaxed run covers 2,660 of 4,851 marked ECA voxels, compared with 2,574 using the baseline growth gates and 3,695 in the original binary baseline. In 709850, the relaxed run includes 2,894 of the 11,570 previously added branch voxels and 274 of the 3,111 distal voxels. It reaches one of the five previously inspected tip locations. The other four score below 0.30.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.grow_hessian_seeds
```

## Direction-aligned subcomponents and joins

| Scan | Direction viewer | Selected voxels | Subcomponents | Groups after joining |
| --- | --- | ---: | ---: | ---: |
| 12869 | [Open](outputs/vessel%20segmentation/vessel_directions/12869/12869_direction_3d.html) | 43,996 | 43 | 41 |
| 709850 | [Open](outputs/vessel%20segmentation/vessel_directions/709850/709850_direction_3d.html) | 97,216 | 12 | 11 |

The experiment starts with the same 0.60 seeds and 0.30 relaxed growth support. At each growth voxel it estimates the vessel axis from the eigenvector of the smallest absolute Hessian eigenvalue at the winning vesselness scale and converts it to voxel-index coordinates. In the first stage, two neighboring voxels can belong to the same directional subcomponent when both axes have a relative eigengap of at least 0.15, agree within 40°, and each lies within 53° of the inter-voxel direction. These comparisons allow either eigenvector sign. Two rounds of wall assignment attach leftover eligible voxels that have a unique neighboring subcomponent. [Hessian-based vessel direction](https://pmc.ncbi.nlm.nih.gov/articles/PMC2075537/)

The join stage finds locally exposed ends and averages the Hessian directions behind each end. Candidate ends must face one another within 40°. A gap is accepted only within four voxels and with an interpolated Hessian score of at least 0.15 along the intervening chord. A third subcomponent on the chord disqualifies it. Each end can take one accepted join. Accepted joins group existing voxels under a common ID, leaving gap voxels empty. The final groups each contain an original seed. These index-space settings are an experimental rule for these scans. A single Hessian axis is ambiguous at junctions and can still follow some parallel contacts.

### 709850 component 10, component 4 and nearby component 1

In the previous relaxed-growth result, component 10 came from old binary component 7. Components 1 and 4 both contained voxels from old binary component 1. The [local slice and MIP detail](outputs/vessel%20segmentation/vessel_directions/709850/709850_components_10_4_1.png) shows both tested interfaces. Use **Join review** and **Center on endpoints** in the 709850 viewer to inspect them in 3D.

| Prior components | Closest distance | Angle between Hessian axes | Interpretation |
| --- | ---: | ---: | --- |
| 10 and 4 | 7.68 voxels | 19.8° | Both points are exposed ends. Their axes point along the gap within 9.3° and 16.5°. A search within six voxels of the endpoint line found no path meeting the 0.07762 contrast cutoff. The pair remains a review candidate. |
| 10 and 1 | 2.83 voxels | 73.6° | The closest point on 1 has same-label support on both sides of its local axis. Its axis is about 76° from the line toward 10. The interface stays separate. |

The directional run splits prior component 4 into a 15,549-voxel main section and a 148-voxel section. The endpoint aligned with 10 is on the smaller section. The 709850 automatic join adds a separate 19-voxel section to group 1. In 12869, directional grouping covers 2,651 of 4,851 supplied ECA voxels, compared with 2,660 in the Hessian-seeded run.

The per-case `*_direction_labels.npz` stores the subcomponent and group volumes with the winning voxel axes. The 709850 [join review data](outputs/vessel%20segmentation/vessel_directions/709850/709850_direction_review.json) include measured endpoint directions, intervening intensities and scores, and accepted and unresolved joins.

### Direct contacts before endpoint joins

The revised concatenation groups existing voxel contacts in face, edge, then corner order. It then recomputes exposed tips on the contact groups and runs the same directional endpoint and gap checks between the remaining groups. The seeds, Hessian thresholds and directional subcomponents are the same inputs to both comparisons. Individual subcomponent IDs remain available in each viewer.

| Scan | Endpoint-first groups | Contact-first groups | Recovered voxels | Contact-first viewer |
| --- | ---: | ---: | ---: | --- |
| 12869 | 41 | 34 | 90 | [Open](outputs/vessel%20segmentation/vessel_directions_contact_first/12869/12869_direction_3d.html) |
| 709850 | 11 | 10 | 94 | [Open](outputs/vessel%20segmentation/vessel_directions_contact_first/709850/709850_direction_3d.html) |

In 12869, direct contact attaches four previously seedless sections to seeded groups. The result contains 47 subcomponents and 13 joins. Twelve come from direct contact and one from the endpoint-gap check. It retains 18,940 of the same 18,942 seeds and covers the same 2,651 of 4,851 supplied ECA voxels. The two missing seeds were already outside the provisional subcomponents when concatenation began. A direct contact establishes voxel adjacency. The viewer's **Color by** selector still lets you inspect the separate directional subcomponents at each join.

In 709850, the contact-first run reconnects pieces of prior component 4. Prior component 10 remains separate from both 4 and 1. Both focused interface records remain available in **Join review**.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.grow_vessel_directions --wall-steps 2 --output-dir "outputs/vessel segmentation/vessel_directions_contact_first"
```

## Whole-group vesselness screen

| Scan | Passing groups | Passing voxels | Review |
| --- | ---: | ---: | --- |
| 12869 | 23 of 34 | 42,355 | [3D viewer](outputs/vessel%20segmentation/group_vesselness/12869/12869_group_vesselness_3d.html) · [Scores by group](outputs/vessel%20segmentation/group_vesselness/12869/12869_group_scores.csv) |
| 709850 | 9 of 10 | 97,007 | [3D viewer](outputs/vessel%20segmentation/group_vesselness/709850/709850_group_vesselness_3d.html) · [Scores by group](outputs/vessel%20segmentation/group_vesselness/709850/709850_group_scores.csv) |

The screen assigns one score to each contact-first group. `Q25` and `Q50` are the 25th percentile and median of the voxel Hessian scores across the entire group. `L` is the longest approximate geodesic span in a physically connected piece of the group, measured by two sweeps through a weighted 26-neighbor graph. `D` is twice the 90th percentile of the distance to the background inside that same piece. Both `L` and `D` use voxel-index units. This gives short, compact detections less weight and measures sustained support through bent pieces. [Hessian vesselness and vascular continuity](https://pmc.ncbi.nlm.nih.gov/articles/PMC5843519/)

$$
S = \sqrt{Q_{25}Q_{50}}\,\min\left(1, \frac{L}{20}, \frac{L}{4D}\right).
$$

The shared **0.42** cutoff is an exploratory screen near the geometric midpoint of the existing 0.30 growth and 0.60 seed thresholds. Passing labels retain their original group IDs. The 3D viewers open on passing groups and offer **All groups** and **Below cutoff** for inspection. Each case also has a compressed passing-group label volume and a JSON report with the score terms and decisions.

The passing 12869 groups retain all 2,651 ECA reference voxels covered by the contact-first result, out of 4,851 marked voxels. The partial reference measures coverage of the supplied ECA labels. It provides no basis for counting non-vessel groups. In 709850, the previously inspected group 10 passes with a score of 0.428. Group 8 is elongated and scores 0.414 because much of its Hessian response is weak. Its below-cutoff status warrants review.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.score_vessel_groups
```

## Centerline width and continuity screen

| Scan | Groups passed | Passing voxels | Review |
| --- | ---: | ---: | --- |
| 12869 | 22 of 34 | 38,489 | [3D viewer](outputs/vessel%20segmentation/vessel_width_scores/12869/12869_width_vesselness_3d.html) · [Group scores](outputs/vessel%20segmentation/vessel_width_scores/12869/12869_width_scores.csv) · [Width profiles](outputs/vessel%20segmentation/vessel_width_scores/12869/12869_width_profiles.csv) |
| 709850 | 9 of 10 | 97,178 | [3D viewer](outputs/vessel%20segmentation/vessel_width_scores/709850/709850_width_vesselness_3d.html) · [Group scores](outputs/vessel%20segmentation/vessel_width_scores/709850/709850_width_scores.csv) · [Width profiles](outputs/vessel%20segmentation/vessel_width_scores/709850/709850_width_profiles.csv) |

The code thins each concatenated mask into a 3D skeleton, splits it into branches at junctions, and samples each lightly smoothed centerline at approximately one voxel of arc length. A reliable Hessian axis that agrees with the path tangent helps define the cross-section normal. The plane is sampled at 0.35-voxel resolution from an interpolated signed distance field. Its center-connected foreground area gives the area-equivalent diameter, 2 × sqrt(area / π). The section's minor-to-major axis ratio, derived from the second moments, measures roundness. Widths and lengths describe the segmented foreground in voxel-index units. [3D thinning](https://scikit-image.org/docs/stable/auto_examples/edges/plot_skeleton.html) · [Orthogonal cross-section diameter](https://github.com/vmtk/SlicerExtension-VMTK/blob/master/Docs/CrossSectionAnalysis.md)

The continuity check compares local median widths on both sides of a station within a branch. A jump requires both a **35% ratio change** and **0.75 voxel of absolute change**. The procedure omits ends and junction neighborhoods from continuity comparisons and keeps unfilled gaps on separate traces. Three of the 19 accepted joins had usable measurements on both sides of the same branch. Use **Join review → Width change** to focus on flagged locations in the 3D viewer. [Width profile examples](outputs/vessel%20segmentation/vessel_width_scores/width_profile_examples.png)

The geometric evidence combines longest branch length relative to typical width, median section roundness, the frequency of abrupt changes above a 5% allowance, and usable width coverage. The new score is the geometric mean of this geometric evidence and the previous group Hessian term. It uses an exploratory cutoff of **0.50** on this new scale. In 12869, group 5 fell below the cutoff with flattened sections and 13 abrupt changes in 21 comparisons. All 2,651 previously covered ECA-reference voxels still pass. Group 10 overlaps the ECA reference and has one measured join with a twofold width difference. The width change is flagged for review. In 709850, group 8 now passes and group 9 falls just below the cutoff.

Synthetic straight and curved constant-width tubes gave similar measured widths and equal scores. A stepped tube scored lower. The sphere with insufficient trace length and the sheet with flattened sections both fell below the cutoff. Use the saved profiles to inspect cases where a junction, a real caliber change, or irregular segmentation could explain the measured width variation.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.score_vessel_width
& .\.venv\Scripts\python.exe -B -m scripts.diagnostics.plot_width_profiles
```

### Four wall-fill rounds

The four-round run uses the same seeds, growth cutoffs, contact-first grouping, and 0.50 width-score cutoff. The extra rounds added four voxels in 12869 and six in 709850. Every existing voxel retained its group ID.

| Scan | Directional voxels, two → four rounds | Width-screen voxels, two → four rounds | Passing groups | Four-round viewer |
| --- | ---: | ---: | ---: | --- |
| 12869 | 44,086 → 44,090 | 38,489 → 38,489 | 22 of 34 | [Open](outputs/vessel%20segmentation/wall_fill_4/width_vesselness/12869/12869_width_vesselness_3d.html) |
| 709850 | 97,310 → 97,316 | 97,178 → 97,184 | 9 of 10 | [Open](outputs/vessel%20segmentation/wall_fill_4/width_vesselness/709850/709850_width_vesselness_3d.html) |

In 12869, the additions belong to groups 20 and 22, which both stay below the width-score cutoff. The passing label volume still covers 2,651 of the 4,851 supplied ECA voxels. In 709850, all six additions belong to passing group 2. Group 9 remains at 0.4966.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.grow_vessel_directions --wall-steps 4
& .\.venv\Scripts\python.exe -B -m scripts.experiments.score_vessel_width --directions-dir "outputs/vessel segmentation/wall_fill_4/directions" --output-dir "outputs/vessel segmentation/wall_fill_4/width_vesselness"
```

## What the earlier experiments showed

- The first pass used per-scan raw intensity and local-contrast cutoffs, a multiscale Frangi-style vessel score, and seeded growth. It selected 62,014 voxels in 12869 and 110,188 in 709850. The bright rim in 12869 and a bridge between nearby tracks in 709850 were sensitive to the growth cutoffs.
- Whole-volume min–max and z-score runs gave identical labels when the per-scan cutoffs were converted with the same affine transform. Transferring one scan's normalized thresholds reduced overlap with the supplied 12869 example from 4,077 to 2,789 of 4,851 marked voxels.
- The Hessian direction graph split some touching regions. A finer scale and a hand-tuned branch corridor made localized changes. Those runs, the parameter explorer, and their generated duplicates were retired from the active workflow.

## Baseline calibration and propagation

### Intensity

Calibration uses up to one million voxels sampled uniformly without replacement with a fixed random seed. Exact zeros are omitted from landmark estimation to reduce the effect of zero padding. The background landmark *B* is the mode of a smoothed histogram in the lower 0.1st–35th percentile range. The tissue landmark *T* is the most prominent interior mode in the 55th–99.5th percentile range. The bright landmark *H* is the 99.9th percentile. Case 12869 shows a bright-tail bump near that landmark. Case 709850 has a broad bright tail, so *H* is a brightness reference in both scans. [MRI intensity standardization](https://pubmed.ncbi.nlm.nih.gov/10571928/) · [TOF MRA histogram modeling](https://pmc.ncbi.nlm.nih.gov/articles/PMC3138936/)

The continuous, increasing map sends *B*, *T*, and *H* to 0, 1, and 2. It preserves voxel ordering and extends linearly outside the landmarks, retaining intensity differences in the extremes. The transformation is invariant to a positive affine rescaling when the set of voxels eligible for calibration is unchanged.

```text
J(I) = (I − B) / (T − B)          when I < T
J(I) = 1 + (I − T) / (H − T)      when I ≥ T
```

| Case | Background *B* | Tissue *T* | Bright *H* | Tissue upper width *s* |
| --- | ---: | ---: | ---: | ---: |
| 12869 | 3.588 × 10⁻⁶ | 2.022 × 10⁻⁴ | 8.312 × 10⁻⁴ | 1.632 × 10⁻⁵ |
| 709850 | 0.07472 | 7.561 | 30.240 | 2.787 |

### Thresholds

The tissue upper width *s* is the distance from *T* to its upper half-height crossing, divided by `sqrt(2 log 2)`. This equals the standard deviation for an isolated Gaussian peak and serves here as a local width estimate. Growth requires intensity at least *T* + 3*s*. Seeding requires intensity at least *T* + max(5*s*, 0.30(*H* − *T*)). Both cutoffs are applied in mapped intensity units. The bright-span term keeps a narrow tissue peak from setting a seed cutoff too close to the tissue mode.

Local contrast *C* is the raw voxel intensity minus its in-plane Gaussian background, divided by *H* − *T*. The Gaussian uses a standard deviation of eight voxels in each in-plane axis. The growth and seed contrast cutoffs are the empirical 95th and 99th percentiles of *C* among sampled voxels within one *s* of *T*. These percentiles describe the tissue-band sample. The two scans use the same rules and estimate their numerical values independently.

| Case | Growth *J* | Seed *J* | Growth *C* | Seed *C* |
| --- | ---: | ---: | ---: | ---: |
| 12869 | 1.078 | 1.300 | 0.1218 | 0.1574 |
| 709850 | 1.369 | 1.615 | 0.1152 | 0.1600 |

### Binary propagation

Voxels meeting both growth cutoffs form the support. Voxels meeting both seed cutoffs form the seeds. The algorithm repeatedly expands the seeds through 26-connected support until convergence and numbers the resulting components by descending size. It applies no vesselness, direction, shape, or size gate. This lets the same rule pass through a bifurcation or along a faint edge when the voxels meet both growth conditions. Bright touching structures can merge, and any gap that fails the growth cutoffs can split a vessel. [SciPy binary propagation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html)

## Assessment

- **12869.** The baseline covers 3,695 of 4,851 example ECA voxels (76.2%). Of the 1,156 missed voxels, 971 fail growth intensity and 185 pass intensity but fail growth contrast. Every marked voxel eligible for growth is reached. The overlay shows substantial bright outer-rim inclusion. Component 1 alone contains 112,204 voxels, about 51% of the selection.
- **709850.** The overlay shows coherent branching regions and some bright tracks without color. The largest component contains 43,197 voxels. The supplied data provide no target-case labels for scoring the candidates.
- **Connectivity sensitivity.** Holding cutoffs fixed, six face neighbors give 50 components and 215,400 voxels in 12869 and 8 components and 122,432 voxels in 709850. The largest components keep more than 99% of their 26-neighbor sizes. Removing diagonal connections alone leaves the large rim selection in 12869 largely intact.
- **Transfer limits.** The landmarks align in these two scans, but the tissue shoulders and bright tails differ. The percentile windows assume comparable TOF coverage and protocol. A crop or protocol change can move the wrong tissue into a calibration window. The script reports an error for degenerate windows or weak or unresolved peaks. The threshold constants and eight-voxel scale are baseline choices whose transfer still needs review on independent scans.

## Workspace and reproduction

| Path | Contents |
| --- | --- |
| `data/raw/` | Two source volumes and supplied `12869_eca_mask.npy` |
| `data/normalized/` | Baseline normalized volumes [`12869_normalized.npy`](data/normalized/12869_normalized.npy) and [`709850_normalized.npy`](data/normalized/709850_normalized.npy) |
| `docs/` | Local copy of the supplied assignment brief |
| [Original MIP converter](scripts/viewers/make_3d_previews.py) | Raw-volume-to-HTML export using [the raw MIP template](scripts/viewers/templates/mra_3d_viewer.html) |
| [Baseline experiment](scripts/experiments/run_baseline.py) | Normalization, cutoff estimation, propagation, and export |
| [Segmentation viewer](scripts/viewers/make_segmentation_viewer.py) | Component MIP export using [the segmentation template](scripts/viewers/templates/segmentation_viewer.html) |
| `outputs/vessel segmentation/previews/` | The two original HTMLs |
| `outputs/vessel segmentation/baseline/` | Per-case numbered labels, component CSV, calibration JSON, and segmented MIP |

Use the existing Python 3.13 environment from PowerShell at the workspace root. On a fresh environment, install the pinned packages in `requirements.txt` first.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.run_baseline
& .\.venv\Scripts\python.exe -B -m scripts.viewers.make_3d_previews
```

`run_baseline.py` discovers `*_input.npy` volumes. Use `--case 12869` to process one scan, `--input-dir` to point to another dataset, and `--output-dir` to keep a comparison run separate. Each comparison case directory contains its own normalized volume. All exports use `(slice, y, x)` array order. Normalized arrays are `float32`. Label arrays use `0` for background. CSV bounding coordinates are inclusive.

## UBA167 atlas comparison

Extract `UBA167.nii.gz` to `data/atlas/UBA167/` and install `requirements.txt`. UBA167 supplies 16 cerebral artery probability maps in MNI space under an Attribution Non-Commercial Share Alike license. The channel order in the code follows Table 1 of the atlas paper and was checked against the release's probability maxima and left–right locations. [NITRC release](https://www.nitrc.org/frs/shownotes.php?release_id=3390) · [Atlas paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5306162/#Tab1)

Run the comparison from the workspace root after generating the final vessel groups. It discovers `*_vessel_groups.npz` archives containing a three-dimensional `group_labels` array. Use `--case 709850` to select one scan or `--atlas`, `--segmentation-dir`, and `--output-dir` to select different locations. [Entry point](scripts/experiments/compare_atlas_eca.py)

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.experiments.compare_atlas_eca
```

**Registration.** The fit uses representative points from connected vessel cross-sections in the binary segmentation and a single atlas field formed by taking the maximum across all 16 channels. It searches over scale, axial rotation, translation, crop depth, and both left–right orientations. The score compares the native points with the atlas and the atlas points inside the crop with the native vessels. Every third occupied slice is reserved to check the forward match. The same search applies to both cases and uses no vessel identities or reviewed contacts. Both directions must pass minimum scores before a fit can support labels. `--pose-score-tolerance` adjusts how close other passing fits must score to enter consensus. These scores help compare fits and have no calibrated anatomical interpretation. [Registration code](scripts/experiments/register_vessel_atlas.py)

**Artery labels.** The script samples each channel at the segmented voxels after registration. The atlas covers bilateral ICA, VA, PCA, proximal and distal MCA, proximal ACA, and PCoA, plus the basilar artery and distal ACA. A label needs a winning probability at or above the `--cutoff` (default `0.05`) with a margin over its runner-up. Weak local evidence can support a short extension within a connected component. Voxels with insufficient evidence receive `Unknown / off-atlas`. Close channel scores or disagreement between plausible poses can produce `Ambiguous`. The vessel table reports a component-level label only where one class has sufficiently consistent support. [Labeling code](scripts/experiments/atlas_vessel_labels.py)

Each case has a directory under `outputs/atlas_vessel_labels/` with four files.

| File | Contents |
| --- | --- |
| `<case>_artery_labels.npy` | Native `uint8` labels in `(slice, y, x)` order. `0` is background, `1`–`16` follow atlas channel order, `17` is ambiguous, `18` is unknown, and `19`–`25` are artery families with unresolved side. |
| `groups.csv` | One row per connected component of each input group, with the dominant class, direct and inferred counts, and support for a component-level label. |
| `atlas_voxel_evidence.npz` | Native and MNI coordinates, all 16 sampled probabilities, direct and final labels, and pose disagreement for segmented voxels. |
| `registration_qc.json` | Transform hypotheses, retained poses, fit scores on held-out slices, channel support counts, and the label lookup. |

The provided arrays lack scanner orientation and spacing. The geometry-only fit assumes an axial stack ordered inferior to superior with anterior at the top. Use `--pixel-size-range`, `--slice-spacing-range`, and `--superior-z-range` to supply bounds in millimeters, and use `--handedness` only with verified patient orientation. Without known handedness, the outputs use artery-family labels for bilateral channels. If companion T1 and matching acquisition geometry become available, register the T1 to MNI and compose its registration with the MRA-to-T1 alignment. If the composed transform is affine, pass it with `--case <id> --transform <file.json>` as a 4×4 JSON matrix mapping native `(slice, y, x)` coordinates to MNI `(x, y, z)` millimeters. The atlas authors used tissue maps derived from structural MRI for normalization. [Atlas normalization method](https://pmc.ncbi.nlm.nih.gov/articles/PMC5306162/)

ECA lies outside the atlas label set. An `Unknown / off-atlas` voxel may be ECA, an uncovered portion of another artery, or a segmentation artifact. Identification of ECA requires separate evidence. The inferior crops can also fall outside the coverage of many of the 16 maps.

The supplied cases produced the following native voxel labels. The ICA and VA families have unresolved laterality. A retrospective comparison of the dominant atlas family with the existing reviewed contacts agreed on four groups per case. The reviewed contacts were used only for this check. One connected component in 12869 met the whole-component labeling criteria. The 709850 outputs label supported portions of vessels, and the slice-spacing estimate reached the lower search bound.

| Case | ICA | VA | Ambiguous | Unknown / off-atlas |
| --- | ---: | ---: | ---: | ---: |
| 12869 | 11,641 | 4,041 | 0 | 22,921 |
| 709850 | 17,335 | 11,487 | 4,112 | 64,481 |

## TopBrain ECA candidate

Extract the release's `labelsTr_topbrain_v1_mr` and `labelmap_jsons` folders into `data/atlas/TopBrain/`. The v1 MRA masks label bilateral ECA trunks, superficial temporal, maxillary, and middle meningeal arteries as codes 35–42. The CTA and TA36 versions assign other anatomy to some of these codes. [TopBrain Challenge Organizers, TopBrain Challenge Data Release v3](https://zenodo.org/records/21972006) · [V1 label map](https://topbrain2025.grand-challenge.org/data/) · [TopBrain annotation protocol](https://doi.org/10.64898/2026.05.28.26354312) · [TopCoW imaging cohort](https://doi.org/10.1056/AIdbp2500994)

Place the supplied `709850_input.npy` in `data/raw/` and install `requirements.txt` in the Python 3.13 environment. Generate the final vessel groups if `outputs/vessel segmentation/final_vessel_segmentation/709850/709850_vessel_groups.npz` is absent, then run the transfer.

```powershell
& .\.venv\Scripts\python.exe -B -m scripts.segment_vessels --case 709850
& .\.venv\Scripts\python.exe -B -m scripts.experiments.label_eca_topbrain --case 709850
```

The target run writes `709850_eca_mask.npy`, `709850_topbrain_eca_mip.html`, and `topbrain_qc.json` under `outputs/topbrain_eca/709850/`. To reproduce the optional 12869 coverage check, place `12869_input.npy` and `12869_eca_mask.npy` in `data/raw/` and run both commands with `--case 12869`, adding `--no-mip` to the transfer.

The transfer fits each TopBrain reference to four reviewed ICA and VA group tracks and estimates spatial scale, in-plane rotation, handedness, and depth. Cross-sections held out from the pose fit screen its alignment. For 709850, the fit uses slices 40–79 because the lower slab aligned poorly. A reference contributes only within the fitted slab and its shared ICA and VA depth range. The example 12869 uses its full slab. [Registration code](scripts/experiments/register_topbrain.py)

Each accepted reference votes for an existing vessel voxel when an ECA-family annotation is within 4 mm and at least 0.75 mm closer than any other annotated vessel. The candidate requires at least three votes, at least 30% of selected references, and more ECA than competing votes. The code excludes the four ICA and VA anchor groups and removes 26-connected fragments smaller than 20 voxels. The assignment targets branches as well as trunks. Occipital branches fall outside the TopBrain label set. [Transfer code](scripts/experiments/label_eca_topbrain.py)

`outputs/topbrain_eca/<case>/` holds the native binary mask, per-voxel vote counts, group summary, registration QC, and the 709850 MIP. Fit errors measure landmark alignment. The 12869 example measures coverage of marked voxels. Mask overlaps in 709850 measure agreement between methods because the target has no supplied reference label.

Ten of 25 references contributed to 709850. The candidate contains **10,116 voxels** in groups 4 and 6 across slices 40–79. All candidate voxels overlap the older distance-based mask. Eight of the ten fits reached a slice-spacing search bound. One previously reviewed STA-like contact in group 4 at slice 79 has no transferred label. On 12869, the transfer recovered **1,472 of 4,851** marked voxels, or **1,472 of 2,651** among the marks already in the vessel segmentation.
