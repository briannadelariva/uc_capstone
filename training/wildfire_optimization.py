"""
Week 4 — Wildfire Detection: Model Optimization & Explainability
=================================================================
Experiments:
  0. Reload & re-evaluate Week 3 baseline checkpoint
  1. Cosine LR schedule + tuned learning rate
  2. Stronger data augmentation (ResizedCrop, vertical flip, GaussianBlur)
  3. Phase 2 fine-tuning (unfreeze ResNet layer4 + head)

Explainability:
  • Grad-CAM heatmaps on representative test images

Outputs (written to week4/outputs/):
  • cm_*.png          — confusion matrices
  • gradcam_grid.png  — Grad-CAM overlay grid
  • results.json      — all numeric metrics

Run:
  cd bri_capstone_week3/week4
  python wildfire_optimization.py
"""

import json
import random
import warnings
from pathlib import Path

from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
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

warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ──────────────────────────────────────────────────────────────────────
WEEK3_DIR  = Path(__file__).parent.parent / "python"
DATA_DIR   = WEEK3_DIR / "wildfire-prediction-dataset"
WEEK3_CKPT = WEEK3_DIR / "outputs" / "best_model.pth"
OUT_DIR    = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────────────
SEED       = 42
IMG_SIZE   = 224
MAX_EPOCHS = 12
PATIENCE   = 4
CLASSES    = ["nowildfire", "wildfire"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

USE_MPS = torch.backends.mps.is_available()
DEVICE = (
    torch.device("mps")  if USE_MPS                             else
    torch.device("cuda") if torch.cuda.is_available()           else
    torch.device("cpu")
)

# M3 Ultra (80 GPU cores, 24 P-cores, 512 GB unified memory):
# large batches reduce MPS kernel-launch overhead; many workers keep the GPU fed
BATCH_SIZE   = 256 if USE_MPS else 64
NUM_WORKERS  = 10  if USE_MPS else 4
PIN_MEMORY   = not USE_MPS  # pin_memory is CUDA-only; no-op/wasteful on MPS


# ══════════════════════════════════════════════════════════════════════════════
# 1. Reproducibility
# ══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ══════════════════════════════════════════════════════════════════════════════
# 2. Transforms
# ══════════════════════════════════════════════════════════════════════════════

def baseline_transforms():
    """Reproduce Week 3 augmentation exactly."""
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def strong_transforms():
    """Enhanced augmentation for Experiment 2.

    Key additions vs baseline:
      • RandomResizedCrop — forces the model to recognise fire/smoke at varied scales
      • RandomVerticalFlip — satellite imagery is orientation-agnostic
      • GaussianBlur — mimics atmospheric haze and sensor defocus
      • Wider ColorJitter range — accounts for seasonal/diurnal variation
    """
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
        transforms.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


# ══════════════════════════════════════════════════════════════════════════════
# 3. Data loaders
# ══════════════════════════════════════════════════════════════════════════════

def build_loaders(train_tf, eval_tf, batch_size: int = BATCH_SIZE):
    print("  Loading datasets...", end=" ", flush=True)
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "valid", transform=eval_tf)
    test_ds  = datasets.ImageFolder(DATA_DIR / "test",  transform=eval_tf)
    print(f"train={len(train_ds):,}  val={len(val_ds):,}  test={len(test_ds):,}")

    # Weighted sampler — ensures balanced mini-batches without discarding images
    counts  = np.bincount(train_ds.targets)
    weights = 1.0 / counts[np.array(train_ds.targets)]
    sampler = WeightedRandomSampler(torch.from_numpy(weights).float(),
                                    num_samples=len(weights),
                                    replacement=True)

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=4 if NUM_WORKERS > 0 else None,
    )
    train_loader = DataLoader(train_ds, sampler=sampler, **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False,   **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False,   **loader_kwargs)
    return train_loader, val_loader, test_loader


# ══════════════════════════════════════════════════════════════════════════════
# 4. Model builders
# ══════════════════════════════════════════════════════════════════════════════

def build_model(freeze_backbone: bool = True) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model = model.to(DEVICE)
    if USE_MPS:
        model = model.to(memory_format=torch.channels_last)
    return model


def unfreeze_last_block(model: nn.Module) -> None:
    """Unfreeze layer4 + fc for Phase 2 fine-tuning.

    layer4 is the deepest residual block; its features are most domain-specific
    and benefit the most from in-domain fine-tuning.  Lower blocks retain
    generic low-level detectors and are left frozen to avoid overfitting.
    """
    for name, p in model.named_parameters():
        if name.startswith("layer4") or name.startswith("fc"):
            p.requires_grad_(True)


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Evaluation
# ══════════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, desc: str = "Evaluating") -> dict:
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for imgs, labels in tqdm(loader, desc=f"  {desc}", leave=False):
        imgs    = imgs.to(DEVICE)
        logits  = model(imgs)
        probs   = torch.softmax(logits, dim=1)[:, 1]  # P(wildfire)
        preds   = logits.argmax(dim=1)
        all_labels.extend(labels.numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    y, p, prob = np.array(all_labels), np.array(all_preds), np.array(all_probs)
    return {
        "accuracy":  float(accuracy_score(y, p)),
        "precision": float(precision_score(y, p, average="macro", zero_division=0)),
        "recall":    float(recall_score(y, p, average="macro", zero_division=0)),
        "f1":        float(f1_score(y, p, average="macro", zero_division=0)),
        "roc_auc":   float(roc_auc_score(y, prob)),
        "cm":        confusion_matrix(y, p),
        "report":    classification_report(y, p, target_names=CLASSES),
        "labels":    y,
        "preds":     p,
        "probs":     prob,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 6. Training loop
# ══════════════════════════════════════════════════════════════════════════════

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int      = MAX_EPOCHS,
    lr: float        = 5e-4,
    weight_decay: float = 1e-4,
    patience: int    = PATIENCE,
    scheduler_type: str = "cosine",
    save_path: Path  = None,
    label: str       = "exp",
) -> tuple[nn.Module, dict, float]:

    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)

    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=lr / 50)
    elif scheduler_type == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=4, gamma=0.3)
    else:
        scheduler = None

    criterion  = nn.CrossEntropyLoss()
    best_f1    = 0.0
    best_state = None
    no_improve = 0
    history    = {"train_loss": [], "val_f1": []}

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for imgs, labels in tqdm(train_loader,
                                 desc=f"[{label}] epoch {epoch:02d}/{epochs}",
                                 leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        if scheduler:
            scheduler.step()

        train_loss = running_loss / len(train_loader.dataset)
        val_m      = evaluate(model, val_loader)
        val_f1     = val_m["f1"]

        history["train_loss"].append(train_loss)
        history["val_f1"].append(val_f1)

        print(f"  [{label}] epoch {epoch:2d} | "
              f"loss={train_loss:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, no_improve = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            if save_path:
                torch.save(best_state, save_path)
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping after epoch {epoch} (patience={patience})")
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, history, best_f1


# ══════════════════════════════════════════════════════════════════════════════
# 7. Grad-CAM
# ══════════════════════════════════════════════════════════════════════════════

class GradCAM:
    """Selvaraju et al. 2017 — Class Activation Mapping via gradients.

    Registers forward and backward hooks on `target_layer` to capture
    activations A and gradients dL/dA.  The CAM is:

        CAM = ReLU( Σ_k  mean_{i,j}(dL/dA_k) · A_k )

    where k indexes channels and (i,j) indexes spatial positions.
    """

    def __init__(self, model: nn.Module, target_layer: str = "layer4"):
        self.model       = model
        self.activations = None
        self.gradients   = None

        layer = dict(model.named_modules())[target_layer]
        layer.register_forward_hook(self._fwd_hook)
        layer.register_full_backward_hook(self._bwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.activations = out.detach()

    def _bwd_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, img_tensor: torch.Tensor, class_idx: int = None):
        """
        Args:
            img_tensor: (1, 3, H, W) on DEVICE, float, with grad enabled
            class_idx:  class to explain; defaults to predicted class

        Returns:
            cam (H, W) numpy array in [0, 1], predicted class index
        """
        self.model.eval()
        self.model.zero_grad()

        logits = self.model(img_tensor)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        logits[0, class_idx].backward()

        # Global-average-pool the gradients over spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam     = (weights * self.activations).sum(dim=1, keepdim=True)  # (1,1,h,w)
        cam     = F.relu(cam)

        # Normalise
        c_min, c_max = cam.min(), cam.max()
        if c_max > c_min:
            cam = (cam - c_min) / (c_max - c_min)

        return cam.squeeze().cpu().numpy(), class_idx


def visualize_gradcam(
    model: nn.Module,
    test_loader: DataLoader,
    out_dir: Path,
    n_per_class: int = 4,
) -> None:
    """Save a grid of original images + Grad-CAM overlays."""
    gradcam = GradCAM(model, target_layer="layer4")

    mean_t = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std_t  = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    wildfire_imgs, nowildfire_imgs = [], []

    for imgs, labels in test_loader:
        for i in range(len(labels)):
            cls = int(labels[i].item())
            if cls == 1 and len(wildfire_imgs)    < n_per_class:
                wildfire_imgs.append(imgs[i])
            if cls == 0 and len(nowildfire_imgs) < n_per_class:
                nowildfire_imgs.append(imgs[i])
        if len(wildfire_imgs) >= n_per_class and len(nowildfire_imgs) >= n_per_class:
            break

    sample_imgs  = nowildfire_imgs + wildfire_imgs
    sample_cls   = [0] * n_per_class + [1] * n_per_class
    n_cols       = len(sample_imgs)

    fig, axes = plt.subplots(2, n_cols, figsize=(n_cols * 2.8, 6))
    fig.suptitle(
        "Grad-CAM — layer4 activations\n"
        "Top: original image  |  Bottom: class activation overlay (jet)",
        fontsize=11,
    )

    for col, (img_t, cls) in enumerate(zip(sample_imgs, sample_cls)):
        img_tensor = img_t.unsqueeze(0).to(DEVICE).requires_grad_(True)
        cam, pred  = gradcam(img_tensor, class_idx=cls)

        # Denormalise for display
        img_disp = (img_t * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()

        # Upsample CAM to image size
        cam_up = (
            F.interpolate(
                torch.from_numpy(cam).unsqueeze(0).unsqueeze(0),
                size=(IMG_SIZE, IMG_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            .squeeze()
            .numpy()
        )

        label_str = CLASSES[cls]
        color     = "#cc2222" if cls == 1 else "#2266cc"

        axes[0, col].imshow(img_disp)
        axes[0, col].set_title(label_str, fontsize=9, color=color, fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(img_disp)
        axes[1, col].imshow(cam_up, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        axes[1, col].axis("off")

    plt.tight_layout()
    out_path = out_dir / "gradcam_grid.png"
    plt.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Grad-CAM saved → {out_path}")


# ══════════════════════════════════════════════════════════════════════════════
# 8. Plot helpers
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion(cm: np.ndarray, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_training_curves(histories: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for name, h in histories.items():
        axes[0].plot(h["train_loss"], label=name)
        axes[1].plot(h["val_f1"],    label=name)

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Training curves saved → {path}")


def print_results_table(results: dict) -> None:
    header = (f"{'Experiment':<36} {'Acc':>6} {'Prec':>6} "
              f"{'Rec':>6} {'F1':>6} {'AUC':>6}")
    sep = "─" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)
    for name, m in results.items():
        print(
            f"{name:<36} "
            f"{m['accuracy']:.4f} "
            f"{m['precision']:.4f} "
            f"{m['recall']:.4f} "
            f"{m['f1']:.4f} "
            f"{m['roc_auc']:.4f}"
        )
    print(sep + "\n")


# ══════════════════════════════════════════════════════════════════════════════
# 9. Main experiment runner
# ══════════════════════════════════════════════════════════════════════════════

def run_gradcam_only() -> None:
    """Load Exp 3 checkpoint and generate Grad-CAM grid (no training)."""
    import time as _time

    set_seed()
    print("\nGenerating Grad-CAM from saved Exp 3 checkpoint...")

    exp3_ckpt = OUT_DIR / "exp3_finetune.pth"
    if not exp3_ckpt.exists():
        raise FileNotFoundError(f"Exp 3 checkpoint not found at {exp3_ckpt}. Run full pipeline first.")

    _, eval_tf = baseline_transforms()
    test_ds  = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=False)

    model = build_model(freeze_backbone=True)
    unfreeze_last_block(model)
    model.load_state_dict(torch.load(exp3_ckpt, map_location=DEVICE, weights_only=True))
    print(f"  Loaded: {exp3_ckpt}")

    start = _time.time()
    visualize_gradcam(model, test_loader, OUT_DIR, n_per_class=4)
    print(f"  Completed in {_time.time() - start:.1f}s\n")


def main(skip_gradcam: bool = False) -> None:
    import time as _time

    set_seed()
    total_start = _time.time()

    print()
    print("=" * 64)
    print("  WEEK 4 — Wildfire Detection: Optimization & Explainability")
    print("=" * 64)
    print(f"  Device      : {DEVICE}")
    print(f"  Batch size  : {BATCH_SIZE}")
    print(f"  Workers     : {NUM_WORKERS}")
    print(f"  Pin memory  : {PIN_MEMORY}")
    print(f"  Channels    : {'NHWC (channels-last)' if USE_MPS else 'NCHW (default)'}")
    print(f"  Data        : {DATA_DIR}")
    print(f"  Output      : {OUT_DIR}")
    print("=" * 64)
    print()

    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_DIR}.\n"
            "Copy or symlink the wildfire-prediction-dataset folder from python/."
        )

    results   = {}
    histories = {}
    n_experiments = 4  # 0-3

    # ── Experiment 0: Load Week 3 checkpoint and re-evaluate ──────────────────
    exp_start = _time.time()
    print(f"[1/{n_experiments}] Experiment 0: Week 3 Baseline")
    print("-" * 48)
    train_tf_base, eval_tf = baseline_transforms()
    _, val_loader_b, test_loader_b = build_loaders(train_tf_base, eval_tf)

    model_base = build_model(freeze_backbone=True)
    if WEEK3_CKPT.exists():
        model_base.load_state_dict(torch.load(WEEK3_CKPT, map_location=DEVICE))
        print(f"  Loaded checkpoint: {WEEK3_CKPT}")
        m0 = evaluate(model_base, test_loader_b, desc="Testing baseline")
        results["0: Baseline (Week 3)"] = m0
        plot_confusion(m0["cm"], "Baseline Confusion Matrix",
                       OUT_DIR / "cm_baseline.png")
        print(f"  -> Acc={m0['accuracy']:.4f}  F1={m0['f1']:.4f}  AUC={m0['roc_auc']:.4f}")
        print(m0["report"])
    else:
        print(f"  WARNING: checkpoint not found at {WEEK3_CKPT} — skipping baseline eval")
    print(f"  Completed in {_time.time() - exp_start:.1f}s\n")

    # ── Experiment 1: Cosine LR schedule, lr=5e-4 ─────────────────────────────
    exp_start = _time.time()
    print(f"[2/{n_experiments}] Experiment 1: Cosine LR Schedule (lr=5e-4)")
    print("-" * 48)
    train_tf1, eval_tf1 = baseline_transforms()
    train_loader1, val_loader1, test_loader1 = build_loaders(train_tf1, eval_tf1)

    model1 = build_model(freeze_backbone=True)
    print(f"  Trainable params: {count_trainable(model1):,}")

    model1, hist1, _ = train_model(
        model1, train_loader1, val_loader1,
        epochs=MAX_EPOCHS, lr=5e-4, scheduler_type="cosine",
        save_path=OUT_DIR / "exp1_cosine_lr.pth",
        label="Exp1",
    )
    print("  Evaluating on test set...")
    m1 = evaluate(model1, test_loader1, desc="Testing Exp1")
    results["1: Cosine LR (lr=5e-4)"] = m1
    histories["Exp1-CosLR"] = hist1
    plot_confusion(m1["cm"], "Exp 1 — Cosine LR Confusion Matrix",
                   OUT_DIR / "cm_exp1.png")
    print(f"  -> Acc={m1['accuracy']:.4f}  F1={m1['f1']:.4f}  AUC={m1['roc_auc']:.4f}")
    print(m1["report"])
    print(f"  Completed in {_time.time() - exp_start:.1f}s\n")

    # ── Experiment 2: Strong augmentation ─────────────────────────────────────
    exp_start = _time.time()
    print(f"[3/{n_experiments}] Experiment 2: Strong Augmentation")
    print("-" * 48)
    train_tf2, eval_tf2 = strong_transforms()
    train_loader2, val_loader2, test_loader2 = build_loaders(train_tf2, eval_tf2)

    model2 = build_model(freeze_backbone=True)
    print(f"  Trainable params: {count_trainable(model2):,}")

    model2, hist2, _ = train_model(
        model2, train_loader2, val_loader2,
        epochs=MAX_EPOCHS, lr=5e-4, scheduler_type="cosine",
        save_path=OUT_DIR / "exp2_strong_aug.pth",
        label="Exp2",
    )
    print("  Evaluating on test set...")
    m2 = evaluate(model2, test_loader2, desc="Testing Exp2")
    results["2: Strong Augmentation"] = m2
    histories["Exp2-StrongAug"] = hist2
    plot_confusion(m2["cm"], "Exp 2 — Strong Aug Confusion Matrix",
                   OUT_DIR / "cm_exp2.png")
    print(f"  -> Acc={m2['accuracy']:.4f}  F1={m2['f1']:.4f}  AUC={m2['roc_auc']:.4f}")
    print(m2["report"])
    print(f"  Completed in {_time.time() - exp_start:.1f}s\n")

    # ── Experiment 3: Phase 2 fine-tuning (unfreeze layer4) ───────────────────
    exp_start = _time.time()
    print(f"[4/{n_experiments}] Experiment 3: Phase 2 Fine-tuning (unfreeze layer4)")
    print("-" * 48)
    train_tf3, eval_tf3 = baseline_transforms()
    train_loader3, val_loader3, test_loader3 = build_loaders(train_tf3, eval_tf3)

    # Warm-start from Exp 1's head-only checkpoint
    model3 = build_model(freeze_backbone=True)
    exp1_ckpt = OUT_DIR / "exp1_cosine_lr.pth"
    if exp1_ckpt.exists():
        model3.load_state_dict(torch.load(exp1_ckpt, map_location=DEVICE))
        print("  Warm-started from Exp 1 checkpoint")

    unfreeze_last_block(model3)
    print(f"  Trainable params after unfreeze: {count_trainable(model3):,}")

    model3, hist3, _ = train_model(
        model3, train_loader3, val_loader3,
        epochs=8, lr=1e-4, weight_decay=1e-4, scheduler_type="cosine",
        save_path=OUT_DIR / "exp3_finetune.pth",
        label="Exp3",
    )
    print("  Evaluating on test set...")
    m3 = evaluate(model3, test_loader3, desc="Testing Exp3")
    results["3: Phase 2 Fine-tune (layer4)"] = m3
    histories["Exp3-FineTune"] = hist3
    plot_confusion(m3["cm"], "Exp 3 — Fine-tune Confusion Matrix",
                   OUT_DIR / "cm_exp3.png")
    print(f"  -> Acc={m3['accuracy']:.4f}  F1={m3['f1']:.4f}  AUC={m3['roc_auc']:.4f}")
    print(m3["report"])
    print(f"  Completed in {_time.time() - exp_start:.1f}s\n")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 64)
    print("  RESULTS SUMMARY")
    print("=" * 64)
    print_results_table(results)
    plot_training_curves(histories, OUT_DIR / "training_curves.png")

    # ── Save results JSON (strip non-serialisable fields) ─────────────────────
    results_serial = {}
    for name, m in results.items():
        results_serial[name] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in m.items()
            if k not in ("cm", "labels", "preds", "probs", "report")
        }
        results_serial[name]["confusion_matrix"] = m["cm"].tolist()
    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results_serial, f, indent=2)
    print(f"  Results JSON -> {OUT_DIR / 'results.json'}")

    # ── Grad-CAM (use best model = Exp 3) ─────────────────────────────────────
    if not skip_gradcam:
        exp_start = _time.time()
        print()
        print("Generating Grad-CAM visualizations (best model = Exp 3)...")
        visualize_gradcam(model3, test_loader3, OUT_DIR, n_per_class=4)
        print(f"  Completed in {_time.time() - exp_start:.1f}s")

    total_elapsed = _time.time() - total_start
    mins, secs = divmod(int(total_elapsed), 60)
    print()
    print("=" * 64)
    print(f"  Week 4 experiments complete!  Total time: {mins}m {secs}s")
    print(f"  All outputs saved to: {OUT_DIR}")
    print("=" * 64)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Week 4 optimization experiments")
    parser.add_argument("--gradcam-only", action="store_true",
                        help="Skip training; load Exp 3 checkpoint and generate Grad-CAM only")
    parser.add_argument("--skip-gradcam", action="store_true",
                        help="Run all experiments but skip Grad-CAM generation")
    args = parser.parse_args()

    if args.gradcam_only:
        run_gradcam_only()
    else:
        main(skip_gradcam=args.skip_gradcam)
