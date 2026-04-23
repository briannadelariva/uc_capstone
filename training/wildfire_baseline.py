"""
wildfire_baseline.py
====================
Baseline wildfire image classifier using transfer learning (ResNet-18).

Dataset layout expected (relative to DATASET_ROOT below):
    wildfire-prediction-dataset/
        train/nowildfire/  train/wildfire/
        valid/nowildfire/  valid/wildfire/
        test/nowildfire/   test/wildfire/

Usage:
    python wildfire_baseline.py                # full training run
    python wildfire_baseline.py --epochs 5     # quick smoke test
    python wildfire_baseline.py --no-train     # skip training, load checkpoint

Outputs (written to OUTPUT_DIR):
    best_model.pth          – best checkpoint by validation F1
    training_history.png    – loss & F1 curves
    confusion_matrix.png    – test-set confusion matrix
    metrics.json            – final test metrics (acc, P, R, F1, AUC)
    sample_predictions/     – 8 correct + 8 incorrect sample images

Dependencies:
    pip install torch torchvision scikit-learn matplotlib seaborn Pillow tqdm
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import argparse
import json
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, models, transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config  ← edit these paths and hyperparameters as needed
# ---------------------------------------------------------------------------
DATASET_ROOT = Path("wildfire-prediction-dataset")  # relative to this script
OUTPUT_DIR   = Path("outputs")

# Model
BACKBONE     = "resnet18"     # "resnet18" | "mobilenet_v3_small" | "efficientnet_b0"
NUM_CLASSES  = 2
FREEZE_BACKBONE = True        # freeze all layers except the new head initially

# Training
BATCH_SIZE   = 64
NUM_EPOCHS   = 12
LR           = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE     = 4              # early-stopping patience (epochs without val-F1 improvement)
SEED         = 42

# Image
IMAGE_SIZE   = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)

# Misc
NUM_WORKERS  = 4
PIN_MEMORY   = True           # set False if running on CPU only


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Fix all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Transforms
# ---------------------------------------------------------------------------
def build_transforms() -> dict:
    """
    Return train / val / test transforms.

    Train only: random horizontal flip, small rotation, mild color jitter.
    Val & Test: deterministic resize + center crop + normalize (no augmentation).
    Using ImageNet statistics is appropriate because the backbone was pretrained
    on ImageNet.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        normalize,
    ])

    eval_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])

    return {"train": train_tf, "valid": eval_tf, "test": eval_tf}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def build_dataloaders(
    dataset_root: Path,
    transforms_dict: dict,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
) -> tuple[dict, dict, list[str]]:
    """
    Build ImageFolder datasets and DataLoaders for all three splits.

    Handles mild class imbalance in the training set via a WeightedRandomSampler
    so each batch sees approximately balanced classes without discarding data.

    Returns:
        loaders      – {"train": DataLoader, "valid": DataLoader, "test": DataLoader}
        dataset_sizes – {"train": int, "valid": int, "test": int}
        class_names  – list of class name strings (alphabetical order)
    """
    datasets_dict = {}
    for split in ("train", "valid", "test"):
        datasets_dict[split] = datasets.ImageFolder(
            root=dataset_root / split,
            transform=transforms_dict[split],
        )

    class_names = datasets_dict["train"].classes
    print(f"\nDiscovered classes: {class_names}")
    for split, ds in datasets_dict.items():
        counts = {c: 0 for c in class_names}
        for _, label in ds.samples:
            counts[class_names[label]] += 1
        print(f"  {split:6s}: {dict(counts)}  (total {len(ds)})")

    # --- Weighted sampler for training (handles class imbalance) ---
    train_labels = [label for _, label in datasets_dict["train"].samples]
    class_counts  = np.bincount(train_labels)
    class_weights = 1.0 / class_counts.astype(float)
    sample_weights = class_weights[train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    loaders = {
        "train": DataLoader(
            datasets_dict["train"],
            batch_size=batch_size,
            sampler=sampler,          # replaces shuffle=True
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "valid": DataLoader(
            datasets_dict["valid"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "test": DataLoader(
            datasets_dict["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }

    dataset_sizes = {split: len(ds) for split, ds in datasets_dict.items()}
    return loaders, dataset_sizes, class_names


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(backbone: str, num_classes: int, freeze: bool) -> nn.Module:
    """
    Load a pretrained backbone and replace its classification head.

    Supported backbones: resnet18, mobilenet_v3_small, efficientnet_b0.
    When freeze=True all backbone parameters are frozen; only the new head
    is trained in the first phase. Call unfreeze_backbone() later to fine-tune.

    ResNet-18 is the recommended default because:
      - Pretrained on ImageNet (relevant low-level features transfer well)
      - ~11M parameters – trains quickly on CPU or a single GPU
      - Well-understood architecture, easy to explain in reports
      - Superior to training from scratch on a ~30k image dataset
    """
    if backbone == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        head_params = model.fc.parameters()

    elif backbone == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        )
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
        head_params = model.classifier[3].parameters()

    elif backbone == "efficientnet_b0":
        model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        head_params = model.classifier[1].parameters()

    else:
        raise ValueError(f"Unknown backbone: {backbone}")

    if freeze:
        # Freeze everything, then unfreeze the new head
        for param in model.parameters():
            param.requires_grad = False
        for param in head_params:
            param.requires_grad = True
        print(f"\nBackbone frozen. Training head only ({backbone}).")
    else:
        print(f"\nAll layers trainable ({backbone}).")

    total    = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total:,} total  |  {trainable:,} trainable")
    return model


def unfreeze_backbone(model: nn.Module) -> None:
    """Unfreeze all backbone parameters for end-to-end fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Backbone unfrozen. Trainable parameters: {trainable:,}")


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def run_epoch(model, loader, criterion, optimizer, device, train_mode,
              max_batches=0):
    """One epoch of training or evaluation. Returns (loss, f1, labels, preds, probs)."""
    model.train(train_mode)
    running_loss = 0.0
    all_preds, all_labels, all_probs = [], [], []

    total = max_batches if max_batches else len(loader)
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for i, (images, labels) in enumerate(tqdm(loader, leave=False, total=total)):
            if max_batches and i >= max_batches:
                break
            images, labels = images.to(device), labels.to(device)
            if train_mode:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train_mode:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            probs = torch.softmax(outputs, dim=1)
            preds = probs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().detach().numpy())

    avg_loss = running_loss / len(all_labels)
    arr_labels = np.array(all_labels)
    arr_preds  = np.array(all_preds)
    arr_probs  = np.array(all_probs)
    epoch_f1 = f1_score(arr_labels, arr_preds, average="macro", zero_division=0)
    return avg_loss, epoch_f1, arr_labels, arr_preds, arr_probs


# ---------------------------------------------------------------------------
# Evaluation & reporting
# ---------------------------------------------------------------------------
def compute_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
    class_names: list[str],
) -> dict:
    """Compute and return a dict of all evaluation metrics."""
    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average="macro", zero_division=0)
    rec  = recall_score(labels, preds, average="macro", zero_division=0)
    f1   = f1_score(labels, preds, average="macro", zero_division=0)

    # ROC-AUC: use probability of the positive class (index 1 = wildfire)
    wildfire_idx = class_names.index("wildfire") if "wildfire" in class_names else 1
    auc = roc_auc_score(labels, probs[:, wildfire_idx])

    report = classification_report(
        labels, preds, target_names=class_names, zero_division=0
    )
    cm = confusion_matrix(labels, preds)

    return {
        "accuracy":  float(acc),
        "precision": float(prec),
        "recall":    float(rec),
        "f1_macro":  float(f1),
        "roc_auc":   float(auc),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix(
    cm: list,
    class_names: list[str],
    output_path: Path,
) -> None:
    """Save a labelled confusion matrix heatmap."""
    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True", fontsize=12)
    ax.set_title("Confusion Matrix — Test Set", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {output_path}")


def save_training_curves(history: dict, output_path: Path) -> None:
    """Save a 2-panel plot of loss and F1 across epochs."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss")
    ax1.plot(epochs, history["val_loss"],   label="Val Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_f1"], label="Train F1")
    ax2.plot(epochs, history["val_f1"],   label="Val F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Macro F1")
    ax2.set_title("Training & Validation Macro F1")
    ax2.legend()

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {output_path}")


def save_sample_predictions(
    dataset_root: Path,
    model: nn.Module,
    eval_transform: transforms.Compose,
    class_names: list[str],
    output_dir: Path,
    device: torch.device,
    n_each: int = 8,
) -> None:
    """
    Save n_each correctly classified and n_each misclassified test images.
    Images are displayed with their true and predicted labels as titles.
    """
    sample_dir = output_dir / "sample_predictions"
    sample_dir.mkdir(exist_ok=True)

    test_ds = datasets.ImageFolder(
        root=dataset_root / "test", transform=eval_transform
    )

    correct_paths, wrong_paths = [], []
    model.eval()

    with torch.no_grad():
        for idx, (img_tensor, true_label) in enumerate(
            DataLoader(test_ds, batch_size=1, shuffle=True)
        ):
            if len(correct_paths) >= n_each and len(wrong_paths) >= n_each:
                break
            out   = model(img_tensor.to(device))
            pred  = out.argmax(dim=1).item()
            path  = Path(test_ds.samples[idx][0])
            entry = (path, true_label.item(), pred)
            if pred == true_label.item() and len(correct_paths) < n_each:
                correct_paths.append(entry)
            elif pred != true_label.item() and len(wrong_paths) < n_each:
                wrong_paths.append(entry)

    def _save_grid(entries: list, filename: str, title: str) -> None:
        n = len(entries)
        if n == 0:
            return
        cols = min(n, 4)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
        axes = np.array(axes).reshape(-1)
        for ax, (path, true_lbl, pred_lbl) in zip(axes, entries):
            img = Image.open(path).convert("RGB")
            ax.imshow(img)
            ax.axis("off")
            color = "green" if true_lbl == pred_lbl else "red"
            ax.set_title(
                f"True: {class_names[true_lbl]}\nPred: {class_names[pred_lbl]}",
                fontsize=8, color=color,
            )
        for ax in axes[n:]:
            ax.axis("off")
        fig.suptitle(title, fontsize=12)
        plt.tight_layout()
        fig.savefig(sample_dir / filename, dpi=120)
        plt.close(fig)
        print(f"Saved: {sample_dir / filename}")

    _save_grid(correct_paths, "correct.png", "Correctly Classified Samples")
    _save_grid(wrong_paths,   "incorrect.png", "Misclassified Samples")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Wildfire baseline classifier")
    parser.add_argument("--epochs",    type=int,  default=NUM_EPOCHS)
    parser.add_argument("--batch",     type=int,  default=BATCH_SIZE)
    parser.add_argument("--lr",        type=float, default=LR)
    parser.add_argument("--backbone",  type=str,  default=BACKBONE,
                        choices=["resnet18", "mobilenet_v3_small", "efficientnet_b0"])
    parser.add_argument("--max-batches", type=int, default=0,
                        help="Limit each epoch to N batches (0 = full epoch)")
    parser.add_argument("--no-train",  action="store_true",
                        help="Skip training; load existing checkpoint and evaluate only")
    parser.add_argument("--unfreeze",  action="store_true",
                        help="Unfreeze all backbone layers before training")
    args = parser.parse_args()

    set_seed(SEED)

    device = (
        torch.device("mps")  if torch.backends.mps.is_available()  else
        torch.device("cuda") if torch.cuda.is_available()           else
        torch.device("cpu")
    )
    print(f"\nDevice: {device}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Data ---
    tfms    = build_transforms()
    loaders, dataset_sizes, class_names = build_dataloaders(
        DATASET_ROOT, tfms, args.batch,
        0 if args.max_batches else NUM_WORKERS,
        PIN_MEMORY and device.type == "cuda"
    )

    # --- Model ---
    model = build_model(
        backbone=args.backbone,
        num_classes=NUM_CLASSES,
        freeze=FREEZE_BACKBONE and not args.unfreeze,
    )
    if args.unfreeze:
        unfreeze_backbone(model)
    model.to(device)

    # --- Training ---
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=WEIGHT_DECAY,
    )

    history = {"train_loss": [], "val_loss": [], "train_f1": [], "val_f1": []}
    best_val_f1   = -1.0
    epochs_no_imp = 0
    ckpt_path     = OUTPUT_DIR / "best_model.pth"

    if not args.no_train:
        print(f"\nTraining for up to {args.epochs} epochs  |  patience={PATIENCE}  |  device={device}\n")

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            train_loss, train_f1, *_ = run_epoch(
                model, loaders["train"], criterion, optimizer, device,
                train_mode=True, max_batches=args.max_batches,
            )
            val_loss, val_f1, *_ = run_epoch(
                model, loaders["valid"], criterion, optimizer, device,
                train_mode=False, max_batches=args.max_batches,
            )

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["train_f1"].append(train_f1)
            history["val_f1"].append(val_f1)

            elapsed = time.time() - t0
            marker = ""
            if val_f1 > best_val_f1:
                best_val_f1   = val_f1
                epochs_no_imp = 0
                torch.save(model.state_dict(), ckpt_path)
                marker = "  ← best"
            else:
                epochs_no_imp += 1

            print(
                f"Epoch {epoch:2d}/{args.epochs}  "
                f"loss {train_loss:.4f}/{val_loss:.4f}  "
                f"F1 {train_f1:.4f}/{val_f1:.4f}  "
                f"{elapsed:.1f}s{marker}"
            )

            if epochs_no_imp >= PATIENCE:
                print(f"\nEarly stopping after {epoch} epochs (no val F1 improvement for {PATIENCE} epochs).")
                break

        print(f"\nBest val F1: {best_val_f1:.4f}  |  checkpoint saved to {ckpt_path}")

    # Load best checkpoint before test evaluation
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"\nLoaded best checkpoint from {ckpt_path}")
    else:
        print("Warning: no checkpoint found. Evaluating with current weights.")

    # --- Test evaluation (run ONCE) ---
    print("\n" + "="*60)
    print(" FINAL TEST SET EVALUATION")
    print("="*60)
    _, _, test_labels, test_preds, test_probs = run_epoch(
        model, loaders["test"], criterion, optimizer, device,
        train_mode=False, max_batches=args.max_batches,
    )

    metrics = compute_metrics(test_labels, test_preds, test_probs, class_names)

    print(f"\n  Accuracy  : {metrics['accuracy']:.4f}")
    print(f"  Precision : {metrics['precision']:.4f}  (macro)")
    print(f"  Recall    : {metrics['recall']:.4f}  (macro)")
    print(f"  F1 (macro): {metrics['f1_macro']:.4f}")
    print(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")
    print(f"\n{metrics['classification_report']}")

    # --- Save outputs ---
    save_confusion_matrix(
        metrics["confusion_matrix"],
        class_names,
        OUTPUT_DIR / "confusion_matrix.png",
    )

    if history:
        save_training_curves(history, OUTPUT_DIR / "training_history.png")

    # Save metrics JSON (convert numpy types to native for JSON serialisability)
    metrics_out = {k: v for k, v in metrics.items() if k != "classification_report"}
    metrics_out["classification_report"] = metrics["classification_report"]
    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved: {OUTPUT_DIR / 'metrics.json'}")

    # Sample predictions grid
    save_sample_predictions(
        dataset_root=DATASET_ROOT,
        model=model,
        eval_transform=tfms["test"],
        class_names=class_names,
        output_dir=OUTPUT_DIR,
        device=device,
    )

    print("\nAll outputs written to:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
