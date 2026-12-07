from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
NORMALIZED_DIR = ROOT / "data" / "normalized"
OUTPUT_DIR = ROOT / "outputs" / "vessel segmentation"
PREVIEW_DIR = OUTPUT_DIR / "previews"
MASK_DIR = OUTPUT_DIR / "masks"
