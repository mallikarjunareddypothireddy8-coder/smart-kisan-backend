from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"


class ManifestDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], transform: transforms.Compose):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image = Image.open(row["path"]).convert("RGB")
        return self.transform(image), int(row["class_index"])


def load_rows(split: str, max_images_per_class: int | None, seed: int) -> list[dict[str, str]]:
    with (PROCESSED / "manifest.csv").open(encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["split"] == split]
    if max_images_per_class is None:
        return rows
    rng = random.Random(seed)
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["class_name"], []).append(row)
    selected: list[dict[str, str]] = []
    for class_rows in grouped.values():
        rng.shuffle(class_rows)
        selected.extend(class_rows[:max_images_per_class])
    rng.shuffle(selected)
    return selected


def build_model(num_classes: int) -> nn.Module:
    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


def run_epoch(model, loader, loss_fn, optimizer, device, train: bool) -> tuple[float, float]:
    model.train(train)
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = loss_fn(logits, labels)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate(model, loader, device, num_classes: int):
    model.eval()
    confusion = [[0 for _ in range(num_classes)] for _ in range(num_classes)]
    total = 0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            preds = logits.argmax(1).cpu()
            for truth, pred in zip(labels, preds):
                confusion[int(truth)][int(pred)] += 1
                correct += int(truth == pred)
                total += 1
    per_class = {}
    with (PROCESSED / "labels.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    for name, index in metadata["class_to_index"].items():
        row = confusion[index]
        denom = sum(row)
        per_class[name] = {"support": denom, "recall": (row[index] / denom if denom else 0.0)}
    return {"accuracy": correct / max(total, 1), "support": total, "confusion_matrix": confusion, "per_class": per_class}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-images-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with (PROCESSED / "labels.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    num_classes = len(metadata["classes"])

    weights = models.MobileNet_V3_Small_Weights.DEFAULT
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.20),
        transforms.ToTensor(),
        transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
    ])
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=weights.transforms().mean, std=weights.transforms().std),
    ])

    train_rows = load_rows("train", args.max_images_per_class, args.seed)
    valid_rows = load_rows("valid", args.max_images_per_class, args.seed)
    test_rows = load_rows("test", args.max_images_per_class, args.seed)
    train_loader = DataLoader(ManifestDataset(train_rows, train_transform), batch_size=args.batch_size, shuffle=True, num_workers=2)
    valid_loader = DataLoader(ManifestDataset(valid_rows, eval_transform), batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(ManifestDataset(test_rows, eval_transform), batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(num_classes).to(device)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3, weight_decay=1e-4)
    best_valid = -1.0
    ARTIFACTS.mkdir(exist_ok=True)
    history = []

    for epoch in range(args.epochs):
        if epoch == 1:
            for parameter in model.features[-3:].parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4, weight_decay=1e-4)
        train_loss, train_acc = run_epoch(model, train_loader, loss_fn, optimizer, device, True)
        valid_loss, valid_acc = run_epoch(model, valid_loader, loss_fn, None, device, False)
        row = {"epoch": epoch + 1, "train_loss": train_loss, "train_accuracy": train_acc, "valid_loss": valid_loss, "valid_accuracy": valid_acc}
        history.append(row)
        print(json.dumps(row))
        if valid_acc > best_valid:
            best_valid = valid_acc
            torch.save({"model": model.state_dict(), "classes": metadata["classes"], "class_info": metadata["class_info"], "image_size": 224, "mean": list(weights.transforms().mean), "std": list(weights.transforms().std), "reject_threshold": 0.65, "reject_margin": 0.15}, ARTIFACTS / "crop_disease_mobilenetv3.pt")

    checkpoint = torch.load(ARTIFACTS / "crop_disease_mobilenetv3.pt", map_location=device)
    model.load_state_dict(checkpoint["model"])
    metrics = evaluate(model, test_loader, device, num_classes)
    report = {"device": str(device), "train_images": len(train_rows), "valid_images": len(valid_rows), "test_images": len(test_rows), "classes": metadata["classes"], "history": history, "test_metrics": metrics, "dataset_source": metadata["source"], "dataset_source_url": metadata["source_url"], "license": metadata["license"]}
    (ARTIFACTS / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"best_valid_accuracy": best_valid, "test_accuracy": metrics["accuracy"], "test_support": metrics["support"], "checkpoint": str(ARTIFACTS / "crop_disease_mobilenetv3.pt")}, indent=2))


if __name__ == "__main__":
    main()
