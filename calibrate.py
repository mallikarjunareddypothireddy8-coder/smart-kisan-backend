from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import models, transforms

from train import ManifestDataset, load_rows, PROCESSED

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    checkpoint = torch.load(ARTIFACTS / "crop_disease_mobilenetv3.pt", map_location="cpu")
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(checkpoint["classes"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=checkpoint["mean"], std=checkpoint["std"]),
    ])
    rows = load_rows("test", None, 42)
    loader = DataLoader(ManifestDataset(rows, transform), batch_size=64, shuffle=False, num_workers=2)
    observations = []
    with torch.inference_mode():
        for images, labels in loader:
            probs = torch.softmax(model(images), dim=1)
            values, indices = torch.topk(probs, k=2, dim=1)
            for value, index, label in zip(values, indices, labels):
                observations.append({"confidence": float(value[0]), "margin": float(value[0] - value[1]), "correct": bool(index[0] == label)})

    results = []
    for threshold in [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        for margin in [0.05, 0.10, 0.15, 0.20]:
            accepted = [item for item in observations if item["confidence"] >= threshold and item["margin"] >= margin]
            results.append({"threshold": threshold, "margin": margin, "accepted": len(accepted), "coverage": len(accepted) / len(observations), "accepted_accuracy": (sum(item["correct"] for item in accepted) / len(accepted) if accepted else 0.0)})
    report = {"test_images": len(observations), "results": results, "note": "In-domain calibration only; this does not measure unknown or field-image rejection."}
    (ARTIFACTS / "calibration_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in sorted(results, key=lambda x: (-x["accepted_accuracy"], -x["coverage"]))[:12]:
        print(json.dumps(row))


if __name__ == "__main__":
    main()
