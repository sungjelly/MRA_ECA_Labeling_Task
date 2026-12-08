# MRA ECA Labeling

This project segments vessels in two time-of-flight MRA scans and uses direct TopBrain registration to label ECA and other artery components.

## Run the segmentation

Place `12869_input.npy` and `709850_input.npy` in `data/raw/`. Each scan must be a finite numeric NumPy array in `(slice, y, x)` order. If a matching binary `uint8` file named `12869_eca_mask.npy` is present, the run report also gives overlap with that reference.

From this project directory, set up the environment with Python 3.13 and run both cases.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m scripts.segment_vessels
```

On macOS or Linux, use `python3.13 -m venv .venv` and run the last two commands with `.venv/bin/python`.

Add `--case 709850` to run one case. Use `--input-dir` and `--output-dir` to supply other local directories.

## What the pipeline does

1. Estimate background, tissue, and bright intensity landmarks and compute in-plane local contrast.
2. Score vesselness at five Gaussian Hessian scales. Form direction-aligned groups from high-confidence seeds, fill their walls, and bridge short gaps.
3. Filter groups by width and anchor them to the first or last slice. Rescore unresolved local gaps at three finer Hessian scales.
4. Extend interior branch tips using the original five scales and export the final labels and review files.

The entry point runs the numerical stages and exports the offline viewer. [Entry point](scripts/segment_vessels.py) · [Segmentation modules](scripts/segmentation/) · [Viewer exporter and template](scripts/viewers/)

## Outputs

Each case writes five files to `outputs/vessel segmentation/final_vessel_segmentation/<case>/`.

| File suffix | Contents |
| --- | --- |
| `_vessel_mask.npy` | Binary vessel mask in `(slice, y, x)` order |
| `_vessel_groups.npz` | Final `group_labels` and `endpoint_growth_mask` arrays |
| `_boundary_contacts.csv` | Group contacts on the first and last slices |
| `_vessel_segmentation.json` | Run parameters, group counts, and join details |
| `_vessels_3d.html` | Offline 3D review with join, endpoint, and boundary views |

| Case | Final vessel groups | Final vessel voxels | Endpoint voxels added |
| --- | ---: | ---: | ---: |
| 12869 | 20 | 38,599 | 152 |
| 709850 | 7 | 103,517 | 253 |

The source tree tracks placeholders for the input and output directories. Scan data and generated results are local files, including the scan intensities embedded in the HTML viewer.

## Run TopBrain labeling

Place the TopBrain v1 MRA `labelsTr_topbrain_v1_mr` and `labelmap_jsons` folders under `data/atlas/TopBrain/`. The first command registers the final vessel groups using all 42 TopBrain foreground labels and exports the whole-component ECA mask and previews. The second uses the fitted poses to label artery components and shows the percentage of each component's voxels with more than three votes per artery family.

The ECA export widens selected components by up to 26% of their nominal diameter on each axial slice. Every segmented component participates in the growth calculation. Shared claims stay empty, and the export blocks new contacts between distinct vessels. The binary mask includes the selected ECA components and their accepted additions.

```powershell
.\.venv\Scripts\python.exe -m scripts.labeling.label_eca_topbrain_direct --workers 3
.\.venv\Scripts\python.exe -m scripts.labeling.label_topbrain_components --workers 3
```

Both commands accept `--case`, `--input-dir`, and `--atlas-dir`. Use `--segmentation-dir` on the first command to use saved vessel groups from another directory. Its output defaults to `outputs/direct_topbrain_eca/`, which the second command reads by default. Use `--fit-dir` on the second command for another registration location. The named labels, label codebook, and vote distributions are written to `outputs/topbrain_component_votes/`.
