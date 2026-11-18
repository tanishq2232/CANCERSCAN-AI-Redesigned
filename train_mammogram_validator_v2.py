"""
Mammogram image-type validator training script.

Classes:
  0 = mammogram
  1 = non_mammogram

Input folders are scanned recursively. Images are split into train/val/test
(70/15/15) at image level. If patient/exam IDs are available, use a
patient-level split instead before treating metrics as independent evidence.

This is an experimental image-type filter, NOT a clinical diagnostic model.
"""

import argparse
import csv
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_NAMES = ["mammogram", "non_mammogram"]  # ImageFolder alphabetical order
NON_MAMMOGRAM_INDEX = 1
ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_args():
    p = argparse.ArgumentParser(description="Train a mammogram vs non-mammogram validator.")
    p.add_argument("--mammogram-dir", required=True)
    p.add_argument("--non-mammogram-dir", required=True)
    p.add_argument("--output-dir", default="breast_validator_data")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rebuild-splits", action="store_true")
    return p.parse_args()


def readable_images(root):
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"Folder does not exist: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    good, bad = [], []
    for path in paths:
        try:
            with Image.open(path) as im:
                im.verify()
            good.append(path)
        except Exception:
            bad.append(path)
    print(f"{root}: {len(good)} readable images; skipped {len(bad)} unreadable files")
    if not good:
        raise RuntimeError(f"No readable images found in {root}")
    return good


def make_splits(args, split_root):
    sources = {
        "mammogram": readable_images(args.mammogram_dir),
        "non_mammogram": readable_images(args.non_mammogram_dir),
    }
    # Split each class independently to preserve both classes in all splits.
    for cls, paths in sources.items():
        train_paths, temp_paths = train_test_split(
            paths, test_size=0.30, random_state=args.seed, shuffle=True
        )
        val_paths, test_paths = train_test_split(
            temp_paths, test_size=0.50, random_state=args.seed, shuffle=True
        )
        for split, split_paths in (
            ("train", train_paths), ("val", val_paths), ("test", test_paths)
        ):
            dest = split_root / split / cls
            dest.mkdir(parents=True, exist_ok=True)
            for i, src in enumerate(split_paths):
                # Unique deterministic names avoid collisions from source folders.
                shutil.copy2(src, dest / f"{cls}_{i:06d}{src.suffix.lower()}")

    manifest_path = split_root / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "class_name", "copied_filename"])
        for split in ("train", "val", "test"):
            for cls in CLASS_NAMES:
                for path in sorted((split_root / split / cls).iterdir()):
                    if path.is_file():
                        writer.writerow([split, cls, path.name])


def validate_split(split_root):
    for split in ("train", "val", "test"):
        for cls in CLASS_NAMES:
            folder = split_root / split / cls
            if not folder.exists() or not any(p.is_file() for p in folder.iterdir()):
                raise RuntimeError(f"Missing/empty class folder: {folder}")


def run_epoch(model, loader, criterion, optimizer, device, scaler, train):
    model.train(train)
    total_loss = 0.0
    y_true, y_prob = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type="cuda", enabled=(device.type == "cuda")):
                logits = model(images)
                loss = criterion(logits, labels)

            if train:
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item() * labels.size(0)
        # Positive score is P(class 1) = P(non_mammogram).
        probs = torch.softmax(logits.detach(), dim=1)[:, NON_MAMMOGRAM_INDEX]
        y_prob.extend(probs.cpu().numpy().tolist())
        y_true.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(loader.dataset))
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pred = (y_prob >= 0.5).astype(int)
    return avg_loss, accuracy_score(y_true, pred), y_true, y_prob


def save_training_plots(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train loss")
    plt.plot(epochs, history["val_loss"], label="Validation loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training and Validation Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=160); plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], label="Train accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation accuracy")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Training and Validation Accuracy")
    plt.legend(); plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=160); plt.close()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    out_dir = Path(args.output_dir)
    split_root = out_dir / "dataset"
    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    if args.rebuild_splits and split_root.exists():
        shutil.rmtree(split_root)
    if not (split_root / "train").exists():
        split_root.mkdir(parents=True, exist_ok=True)
        make_splits(args, split_root)
    else:
        print(f"Reusing existing split at: {split_root}")
    validate_split(split_root)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Python/PyTorch training device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(5),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.25] * 3),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.25] * 3),
    ])

    train_ds = datasets.ImageFolder(split_root / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(split_root / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(split_root / "test", transform=eval_tf)

    if train_ds.classes != CLASS_NAMES or val_ds.classes != CLASS_NAMES or test_ds.classes != CLASS_NAMES:
        raise RuntimeError(
            f"Class order mismatch. Expected {CLASS_NAMES}; "
            f"got train={train_ds.classes}, val={val_ds.classes}, test={test_ds.classes}"
        )

    print("\nPrepared dataset:")
    for split, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
        counts = {name: sum(1 for _, label in ds.samples if label == idx)
                  for idx, name in enumerate(ds.classes)}
        print(f"  {split}: mammogram={counts['mammogram']}, "
              f"non_mammogram={counts['non_mammogram']}, total={len(ds)}")
    print(f"Manifest: {split_root / 'split_manifest.csv'}")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=pin)

    # No pretrained weights/download required.
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    counts = np.bincount([label for _, label in train_ds.samples], minlength=2)
    class_weights = counts.sum() / (2.0 * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=2, factor=0.5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(f"\nClasses (index order): {train_ds.classes}")
    print(f"Images: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    print(f"Batch size={args.batch_size}, image size={args.image_size}, epochs={args.epochs}")
    print("Starting training...\n", flush=True)

    history = {"train_loss": [], "val_loss": [], "train_accuracy": [], "val_accuracy": []}
    best_score, best_epoch, no_improve = -1.0, 0, 0
    best_path = model_dir / "mammogram_validator_resnet18.pth"

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        tr_loss, tr_acc, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, scaler, True
        )
        va_loss, va_acc, yv, pv = run_epoch(
            model, val_loader, criterion, None, device, None, False
        )
        va_pred = (pv >= 0.5).astype(int)
        va_bal = balanced_accuracy_score(yv, va_pred)
        scheduler.step(va_bal)

        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(va_loss))
        history["train_accuracy"].append(float(tr_acc))
        history["val_accuracy"].append(float(va_acc))

        elapsed = time.time() - start
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f} "
            f"val_bal_acc={va_bal:.4f} | {elapsed:.1f}s",
            flush=True,
        )

        if va_bal > best_score:
            best_score, best_epoch, no_improve = va_bal, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "image_size": args.image_size,
                "mean": [0.5, 0.5, 0.5],
                "std": [0.25, 0.25, 0.25],
                "positive_class": "non_mammogram",
                "best_epoch": best_epoch,
                "val_balanced_accuracy": float(best_score),
            }, best_path)
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping: no validation improvement for {args.patience} epochs.")
                break

    with (out_dir / "training_history.json").open("w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    save_training_plots(history, out_dir)

    print(f"\nBest checkpoint: {best_path} (epoch {best_epoch}, "
          f"val balanced accuracy={best_score:.4f})")

    # Choose a threshold using validation only; positive class is non_mammogram.
    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, _, yv, pv = run_epoch(model, val_loader, criterion, None, device, None, False)
    thresholds = np.arange(0.20, 0.901, 0.01)
    threshold_scores = [
        (balanced_accuracy_score(yv, (pv >= threshold).astype(int)), threshold)
        for threshold in thresholds
    ]
    val_bal_at_threshold, chosen_threshold = max(threshold_scores, key=lambda x: x[0])

    # Test set is evaluated once with the validation-selected threshold.
    _, _, yt, pt = run_epoch(model, test_loader, criterion, None, device, None, False)
    pred = (pt >= chosen_threshold).astype(int)
    cm = confusion_matrix(yt, pred, labels=[0, 1])
    report_text = classification_report(
        yt, pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
    )
    report = classification_report(
        yt, pred, labels=[0, 1], target_names=CLASS_NAMES,
        output_dict=True, zero_division=0
    )
    accuracy = accuracy_score(yt, pred)
    balanced_acc = balanced_accuracy_score(yt, pred)
    try:
        auc = roc_auc_score(yt, pt)
    except ValueError:
        auc = None

    checkpoint.update({
        "accept_threshold": float(chosen_threshold),
        "val_balanced_accuracy_at_threshold": float(val_bal_at_threshold),
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced_acc),
        "test_roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
    })
    torch.save(checkpoint, best_path)

    metrics = {
        "class_names": CLASS_NAMES,
        "positive_class": "non_mammogram",
        "best_epoch": best_epoch,
        "accept_threshold": float(chosen_threshold),
        "test_accuracy": float(accuracy),
        "test_balanced_accuracy": float(balanced_acc),
        "test_roc_auc": float(auc) if auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }
    with (out_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    (out_dir / "classification_report.txt").write_text(report_text, encoding="utf-8")

    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Test Confusion Matrix")
    plt.colorbar()
    plt.xticks([0, 1], CLASS_NAMES, rotation=15)
    plt.yticks([0, 1], CLASS_NAMES)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=160)
    plt.close()

    if auc is not None:
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(yt, pt)
        plt.figure(figsize=(6, 5))
        plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.4f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Test ROC Curve (positive = non_mammogram)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "roc_curve.png", dpi=160)
        plt.close()

    print("\n===== TEST RESULTS =====")
    print(f"Best epoch: {best_epoch}")
    print(f"Selected non_mammogram threshold: {chosen_threshold:.2f}")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Test balanced accuracy: {balanced_acc:.4f}")
    print(f"Test ROC-AUC: {auc:.4f}" if auc is not None else "Test ROC-AUC: unavailable")
    print("\nClassification report:\n")
    print(report_text)
    print("Confusion matrix (rows=true, columns=predicted; order=mammogram, non_mammogram):")
    print(cm)
    print(f"\nAll outputs saved in: {out_dir.resolve()}")
    print(f"Model checkpoint: {best_path.resolve()}")


if __name__ == "__main__":
    main()
