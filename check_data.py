from pathlib import Path
from PIL import Image
import numpy as np

# Adjust path if your workspace is already inside 'The IQ-OTHNCCD lung cancer dataset'
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "The IQ-OTHNCCD lung cancer dataset"
if not DATASET_DIR.exists():
  DATASET_DIR = BASE_DIR

CLASSES = ["Bengin cases", "Malignant cases", "Normal cases"]
EXTS = {".png", ".jpg", ".jpeg"}

total_valid = 0
for cls in CLASSES:
  cls_dir = DATASET_DIR / cls
  if not cls_dir.exists():
    print(f"[MISSING] Folder not found: {cls_dir}")
    continue

  files = [p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in EXTS]
  valid_shapes = []
  corrupt = []

  for f in files:
    try:
      with Image.open(f) as img:
        img.verify()
      with Image.open(f) as img:
        # (Height, Width, Channels) to match standard shape formatting
        w, h = img.size
        c = len(img.getbands())
        valid_shapes.append((h, w, c))
    except Exception:
      corrupt.append(f.name)

  total_valid += len(valid_shapes)
  unique_shapes = sorted(set(valid_shapes))
  print(f"\nClass: {cls}")
  print(f"  Total files found : {len(files)}")
  print(f"  Valid images      : {len(valid_shapes)}")
  print(f"  Corrupt images    : {len(corrupt)}")
  print(f"  Sample shapes (H,W,C): {unique_shapes[:5]} (total unique shapes: {len(unique_shapes)})")

print(f"\nGrand total valid images: {total_valid}")
