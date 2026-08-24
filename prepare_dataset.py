from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "data" / "six_crop_leaf_dataset" / "15 Crop 45 Disease and Healthy Leaf dataset"
OUT_ROOT = ROOT / "data" / "processed"
SEED = 42

TARGET_CLASSES = {
    "Chili Healthy Leaf": {"crop": "Chilli", "display_name": "Healthy chilli leaf", "kind": "healthy"},
    "Chilli Nutrition Deficiency": {"crop": "Chilli", "display_name": "Chilli nutrition deficiency", "kind": "disorder"},
    "Chilli White spot": {"crop": "Chilli", "display_name": "Chilli white spot", "kind": "disease"},
    "Cotton Bacterial Blight": {"crop": "Cotton", "display_name": "Cotton bacterial blight", "kind": "disease"},
    "Cotton Curl Virus": {"crop": "Cotton", "display_name": "Cotton curl virus", "kind": "disease"},
    "Cotton Healthy Leaf": {"crop": "Cotton", "display_name": "Healthy cotton leaf", "kind": "healthy"},
    "Ground healthy leaf": {"crop": "Groundnut", "display_name": "Healthy groundnut leaf", "kind": "healthy"},
    "Ground late leaf spot": {"crop": "Groundnut", "display_name": "Groundnut late leaf spot", "kind": "disease"},
    "Ground nutrition deficiency": {"crop": "Groundnut", "display_name": "Groundnut nutrition deficiency", "kind": "disorder"},
    "healthy_maize": {"crop": "Maize", "display_name": "Healthy maize leaf", "kind": "healthy"},
    "Maize leaf spot": {"crop": "Maize", "display_name": "Maize leaf spot", "kind": "disease"},
    "Maize streak virus": {"crop": "Maize", "display_name": "Maize streak virus", "kind": "disease"},
    "Rice___Brown_Spot": {"crop": "Rice", "display_name": "Rice brown spot", "kind": "disease"},
    "Rice___Healthy": {"crop": "Rice", "display_name": "Healthy rice leaf", "kind": "healthy"},
    "Rice___Leaf_Blast": {"crop": "Rice", "display_name": "Rice leaf blast", "kind": "disease"},
    "healthy_tomato": {"crop": "Tomato", "display_name": "Healthy tomato leaf", "kind": "healthy"},
    "leaf blight_tomato": {"crop": "Tomato", "display_name": "Tomato leaf blight", "kind": "disease"},
    "septoria leaf spot_tomato": {"crop": "Tomato", "display_name": "Tomato Septoria leaf spot", "kind": "disease"},
}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def main() -> None:
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(f"Dataset root not found: {SOURCE_ROOT}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    classes = sorted(TARGET_CLASSES)
    class_to_index = {name: idx for idx, name in enumerate(classes)}
    rows: list[dict[str, str | int]] = []
    bad_images: list[str] = []
    counts = Counter()
    rng = random.Random(SEED)

    for class_name in classes:
        class_dir = SOURCE_ROOT / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Expected target class folder missing: {class_dir}")
        files = [p for p in class_dir.rglob("*") if p.is_file() and is_image(p)]
        rng.shuffle(files)
        verified: list[Path] = []
        for path in files:
            try:
                with Image.open(path) as image:
                    image.verify()
                verified.append(path)
            except (UnidentifiedImageError, OSError):
                bad_images.append(str(path))
        n = len(verified)
        train_end = int(n * 0.70)
        valid_end = train_end + int(n * 0.15)
        for idx, path in enumerate(verified):
            split = "train" if idx < train_end else "valid" if idx < valid_end else "test"
            rows.append({
                "path": str(path),
                "class_name": class_name,
                "class_index": class_to_index[class_name],
                "crop": TARGET_CLASSES[class_name]["crop"],
                "split": split,
            })
            counts[f"{split}:{class_name}"] += 1

    with (OUT_ROOT / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "class_name", "class_index", "crop", "split"])
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "seed": SEED,
        "source": "15 Crop and 45 Disease and Healthy dataset",
        "source_url": "https://data.mendeley.com/datasets/8fr7grr73p/1",
        "license": "CC BY 4.0",
        "classes": classes,
        "class_to_index": class_to_index,
        "class_info": TARGET_CLASSES,
        "counts": dict(counts),
        "bad_images": bad_images,
    }
    (OUT_ROOT / "labels.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    total = len(rows)
    print(json.dumps({"images": total, "classes": len(classes), "bad_images": len(bad_images), "output": str(OUT_ROOT)}, indent=2))


if __name__ == "__main__":
    main()
