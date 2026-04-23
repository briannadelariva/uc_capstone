"""
Week 6 — Wildfire Detection: Model Testing & Debugging
========================================================
A/B testing (frozen-backbone vs fine-tuned) with:
  1. Stratified 5-Fold Cross-Validation on the full train+val set
  2. McNemar's test for statistical significance on the held-out test set
  3. Error analysis: confidence distributions, failure-case inspection,
     per-class breakdown, threshold sensitivity

Outputs (written to week6/outputs/):
  • cv_boxplot.png           — fold-wise metric comparison
  • error_confidence.png     — confidence histogram for correct vs incorrect
  • threshold_curve.png      — precision/recall vs threshold
  • hard_examples_grid.png   — most-confused test images
  • results.json             — all numeric metrics

Run:
  cd bri_capstone_week3/week6
  python wildfire_testing.py
"""

import json
import random
import time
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
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import datasets, models, transforms
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ── Paths ──────────────────────────────────────────────────────────────────────
WEEK3_DIR  = Path(__file__).parent.parent / "python"
WEEK4_DIR  = Path(__file__).parent.parent / "week4"
DATA_DIR   = WEEK3_DIR / "wildfire-prediction-dataset"
WEEK3_CKPT = WEEK3_DIR / "outputs" / "best_model.pth"
WEEK4_CKPT = WEEK4_DIR / "outputs" / "exp3_finetune.pth"
OUT_DIR    = Path(__file__).parent / "outputs"
OUT_DIR.mkdir(exist_ok=True)

# ── Hyperparameters ────────────────────────────────────────────────────────────
SEED       = 42
IMG_SIZE   = 224
N_FOLDS    = 5
MAX_EPOCHS = 10
PATIENCE   = 3
CLASSES    = ["nowildfire", "wildfire"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

USE_MPS = torch.backends.mps.is_available()
DEVICE = (
    torch.device("mps")  if USE_MPS                             else
    torch.device("cuda") if torch.cuda.is_available()           else
    torch.device("cpu")
)

BATCH_SIZE   = 256 if USE_MPS else 64
NUM_WORKERS  = 10  if USE_MPS else 4
PIN_MEMORY   = not USE_MPS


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

def get_transforms():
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


# ══════════════════════════════════════════════════════════════════════════════
# 3. Model builders
# ══════════════════════════════════════════════════════════════════════════════

def build_model_a() -> nn.Module:
    """Model A: ResNet-18, frozen backbone, head-only training."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    model = model.to(DEVICE)
    if USE_MPS:
        model = model.to(memory_format=torch.channels_last)
    return model


def build_model_b() -> nn.Module:
    """Model B: ResNet-18, layer4 + head unfrozen (fine-tuned)."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    # Unfreeze layer4 + fc
    for name, p in model.named_parameters():
        if name.startswith("layer4") or name.startswith("fc"):
            p.requires_grad_(True)
    model = model.to(DEVICE)
    if USE_MPS:
        model = model.to(memory_format=torch.channels_last)
    return model


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Training & Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def train_fold(model, train_loader, val_loader, lr, epochs, patience, label):
    """Train one fold, return best model state and validation metrics."""
    trainable_params = filter(lambda p: p.requires_grad, model.parameters())
    optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr / 50)
    criterion = nn.CrossEntropyLoss()

    best_f1    = 0.0
    best_state = None
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader,
                                 desc=f"  [{label}] ep {epoch:02d}/{epochs}",
                                 leave=False):
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        scheduler.step()

        val_m  = evaluate(model, val_loader, desc=f"{label} val")
        val_f1 = val_m["f1"]
        tl = running_loss / len(train_loader.dataset)
        print(f"    [{label}] ep {epoch:2d} | loss={tl:.4f} | val_f1={val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1, no_improve = val_f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"    Early stop after epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)
    return model, best_f1


@torch.no_grad()
def evaluate(model, loader, desc="Eval"):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    for imgs, labels in tqdm(loader, desc=f"  {desc}", leave=False):
        imgs   = imgs.to(DEVICE)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1)[:, 1]
        preds  = logits.argmax(dim=1)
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
# 5. Stratified K-Fold Cross-Validation
# ══════════════════════════════════════════════════════════════════════════════

def run_cross_validation():
    """5-fold stratified CV comparing Model A (head-only) vs Model B (fine-tuned)."""
    print("\n" + "=" * 64)
    print("  PHASE 1: Stratified 5-Fold Cross-Validation")
    print("=" * 64)

    train_tf, eval_tf = get_transforms()

    # Combine train + val for k-fold (test is held out)
    full_train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds_orig   = datasets.ImageFolder(DATA_DIR / "valid", transform=train_tf)

    # Build a combined index
    all_targets_train = full_train_ds.targets
    all_targets_val   = val_ds_orig.targets
    n_train = len(full_train_ds)
    n_val   = len(val_ds_orig)
    combined_targets = np.array(all_targets_train + all_targets_val)
    total = n_train + n_val
    print(f"  Combined train+val: {total:,} images ({n_train:,} + {n_val:,})")

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    configs = {
        "A_HeadOnly":  {"builder": build_model_a, "lr": 5e-4, "epochs": MAX_EPOCHS},
        "B_FineTuned": {"builder": build_model_b, "lr": 1e-4, "epochs": 8},
    }

    cv_results = {name: {"accuracy": [], "f1": [], "roc_auc": [], "precision": [], "recall": []}
                  for name in configs}

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(np.zeros(total), combined_targets)):
        print(f"\n  ── Fold {fold_idx + 1}/{N_FOLDS} "
              f"(train={len(train_idx):,}, val={len(val_idx):,}) ──")

        # Build eval-transform datasets for val split
        train_ds_fold_train = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
        val_ds_fold_train   = datasets.ImageFolder(DATA_DIR / "valid", transform=train_tf)
        train_ds_fold_eval  = datasets.ImageFolder(DATA_DIR / "train", transform=eval_tf)
        val_ds_fold_eval    = datasets.ImageFolder(DATA_DIR / "valid", transform=eval_tf)

        # Map combined indices to (dataset, local_idx)
        def make_subset(indices, train_ds, val_ds):
            train_indices = [i for i in indices if i < n_train]
            val_indices   = [i - n_train for i in indices if i >= n_train]
            return torch.utils.data.ConcatDataset([
                Subset(train_ds, train_indices),
                Subset(val_ds, val_indices),
            ])

        fold_train_ds = make_subset(train_idx, train_ds_fold_train, val_ds_fold_train)
        fold_val_ds   = make_subset(val_idx, train_ds_fold_eval, val_ds_fold_eval)

        # Weighted sampler for training split
        fold_train_targets = combined_targets[train_idx]
        counts = np.bincount(fold_train_targets, minlength=2)
        weights = 1.0 / counts[fold_train_targets]
        sampler = WeightedRandomSampler(torch.from_numpy(weights).float(),
                                        num_samples=len(weights), replacement=True)

        loader_kwargs = dict(
            batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
            pin_memory=PIN_MEMORY, persistent_workers=NUM_WORKERS > 0,
            prefetch_factor=4 if NUM_WORKERS > 0 else None,
        )
        fold_train_loader = DataLoader(fold_train_ds, sampler=sampler, **loader_kwargs)
        fold_val_loader   = DataLoader(fold_val_ds, shuffle=False, **loader_kwargs)

        for name, cfg in configs.items():
            set_seed(SEED + fold_idx)  # different seed per fold for reproducibility
            print(f"\n    Model {name}:")
            model = cfg["builder"]()
            print(f"      Trainable params: {count_trainable(model):,}")

            model, _ = train_fold(
                model, fold_train_loader, fold_val_loader,
                lr=cfg["lr"], epochs=cfg["epochs"], patience=PATIENCE,
                label=f"{name}-F{fold_idx+1}",
            )
            m = evaluate(model, fold_val_loader, desc=f"{name}-F{fold_idx+1}")

            for metric in cv_results[name]:
                cv_results[name][metric].append(m[metric])
            print(f"      -> F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}  AUC={m['roc_auc']:.4f}")

            del model
            torch.mps.empty_cache() if USE_MPS else None

    # Print CV summary
    print("\n" + "=" * 64)
    print("  CROSS-VALIDATION SUMMARY")
    print("=" * 64)
    for name in configs:
        print(f"\n  {name}:")
        for metric in cv_results[name]:
            vals = cv_results[name][metric]
            print(f"    {metric:>10}: {np.mean(vals):.4f} ± {np.std(vals):.4f}  "
                  f"(folds: {', '.join(f'{v:.4f}' for v in vals)})")

    return cv_results


# ══════════════════════════════════════════════════════════════════════════════
# 6. A/B Test on Held-Out Test Set (McNemar's Test)
# ══════════════════════════════════════════════════════════════════════════════

def run_ab_test():
    """Train both models on full train+val, evaluate on test, run McNemar's test."""
    print("\n" + "=" * 64)
    print("  PHASE 2: A/B Test on Held-Out Test Set")
    print("=" * 64)

    train_tf, eval_tf = get_transforms()

    # Full training data = train + val
    train_ds = datasets.ImageFolder(DATA_DIR / "train", transform=train_tf)
    val_ds   = datasets.ImageFolder(DATA_DIR / "valid", transform=train_tf)
    full_ds  = torch.utils.data.ConcatDataset([train_ds, val_ds])
    test_ds  = datasets.ImageFolder(DATA_DIR / "test", transform=eval_tf)

    all_targets = np.array(train_ds.targets + val_ds.targets)
    counts  = np.bincount(all_targets, minlength=2)
    weights = 1.0 / counts[all_targets]
    sampler = WeightedRandomSampler(torch.from_numpy(weights).float(),
                                    num_samples=len(weights), replacement=True)

    loader_kwargs = dict(
        batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY, persistent_workers=NUM_WORKERS > 0,
        prefetch_factor=4 if NUM_WORKERS > 0 else None,
    )
    train_loader = DataLoader(full_ds, sampler=sampler, **loader_kwargs)
    test_loader  = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    # Use a portion of val for early stopping
    val_eval_ds = datasets.ImageFolder(DATA_DIR / "valid", transform=eval_tf)
    val_loader  = DataLoader(val_eval_ds, shuffle=False, **loader_kwargs)

    ab_results = {}

    # ── Model A ──────────────────────────────────────────────────────────────
    print("\n  Training Model A (head-only) on full train+val...")
    set_seed()
    model_a = build_model_a()
    print(f"    Trainable params: {count_trainable(model_a):,}")
    model_a, _ = train_fold(model_a, train_loader, val_loader,
                            lr=5e-4, epochs=MAX_EPOCHS, patience=PATIENCE,
                            label="A_full")
    m_a = evaluate(model_a, test_loader, desc="Model A test")
    ab_results["A_HeadOnly"] = m_a
    print(f"    -> F1={m_a['f1']:.4f}  Acc={m_a['accuracy']:.4f}  AUC={m_a['roc_auc']:.4f}")
    print(m_a["report"])
    torch.save(model_a.state_dict(), OUT_DIR / "model_a_headonly.pth")

    # ── Model B ──────────────────────────────────────────────────────────────
    print("\n  Training Model B (fine-tuned layer4) on full train+val...")
    # Phase 1: head-only warm-start
    set_seed()
    model_b = build_model_a()
    model_b, _ = train_fold(model_b, train_loader, val_loader,
                            lr=5e-4, epochs=MAX_EPOCHS, patience=PATIENCE,
                            label="B_warmup")
    # Phase 2: unfreeze layer4
    for name, p in model_b.named_parameters():
        if name.startswith("layer4") or name.startswith("fc"):
            p.requires_grad_(True)
    print(f"    Phase 2 trainable params: {count_trainable(model_b):,}")
    model_b, _ = train_fold(model_b, train_loader, val_loader,
                            lr=1e-4, epochs=8, patience=PATIENCE,
                            label="B_finetune")
    m_b = evaluate(model_b, test_loader, desc="Model B test")
    ab_results["B_FineTuned"] = m_b
    print(f"    -> F1={m_b['f1']:.4f}  Acc={m_b['accuracy']:.4f}  AUC={m_b['roc_auc']:.4f}")
    print(m_b["report"])
    torch.save(model_b.state_dict(), OUT_DIR / "model_b_finetuned.pth")

    # ── McNemar's Test ───────────────────────────────────────────────────────
    print("\n  McNemar's Test for Statistical Significance")
    print("  " + "-" * 48)
    correct_a = (m_a["preds"] == m_a["labels"])
    correct_b = (m_b["preds"] == m_b["labels"])

    # Contingency: b01 = A wrong & B right, b10 = A right & B wrong
    b01 = int(np.sum(~correct_a &  correct_b))  # A wrong, B right
    b10 = int(np.sum( correct_a & ~correct_b))   # A right, B wrong
    b00 = int(np.sum(~correct_a & ~correct_b))   # both wrong
    b11 = int(np.sum( correct_a &  correct_b))    # both right

    print(f"    Both correct:   {b11}")
    print(f"    Both wrong:     {b00}")
    print(f"    A right, B wrong: {b10}")
    print(f"    A wrong, B right: {b01}")

    # McNemar statistic with continuity correction
    if b01 + b10 > 0:
        chi2 = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    else:
        chi2 = 0.0

    # p-value from chi-squared distribution with df=1
    from scipy.stats import chi2 as chi2_dist
    p_value = 1 - chi2_dist.cdf(chi2, df=1)

    print(f"    McNemar χ² = {chi2:.4f}")
    print(f"    p-value    = {p_value:.6f}")
    sig = "YES" if p_value < 0.05 else "NO"
    print(f"    Significant at α=0.05? {sig}")

    mcnemar = {
        "both_correct": b11, "both_wrong": b00,
        "a_right_b_wrong": b10, "a_wrong_b_right": b01,
        "chi2": chi2, "p_value": p_value,
        "significant_at_005": p_value < 0.05,
    }

    return ab_results, mcnemar, model_a, model_b, test_loader, test_ds


# ══════════════════════════════════════════════════════════════════════════════
# 7. Error Analysis
# ══════════════════════════════════════════════════════════════════════════════

def run_error_analysis(m_a, m_b, test_ds):
    """Analyze failure patterns for both models."""
    print("\n" + "=" * 64)
    print("  PHASE 3: Error Analysis")
    print("=" * 64)

    analysis = {}
    for name, m in [("A_HeadOnly", m_a), ("B_FineTuned", m_b)]:
        y, p, prob = m["labels"], m["preds"], m["probs"]
        correct = (y == p)
        wrong   = ~correct

        # Confidence for correct vs incorrect predictions
        # For binary: confidence = prob if predicted wildfire, else 1-prob
        confidence = np.where(p == 1, prob, 1 - prob)

        conf_correct = confidence[correct]
        conf_wrong   = confidence[wrong]

        # Per-class error rates
        wildfire_mask   = (y == 1)
        nowildfire_mask = (y == 0)
        fn = int(np.sum(wildfire_mask & (p == 0)))  # missed wildfires
        fp = int(np.sum(nowildfire_mask & (p == 1))) # false alarms

        # Hard examples: wrong predictions sorted by confidence (most confident mistakes)
        wrong_idx = np.where(wrong)[0]
        wrong_conf = confidence[wrong_idx]
        hard_order = np.argsort(-wrong_conf)  # highest confidence first
        hardest = wrong_idx[hard_order[:20]]  # top 20 hardest mistakes

        analysis[name] = {
            "n_correct": int(np.sum(correct)),
            "n_wrong": int(np.sum(wrong)),
            "false_negatives": fn,
            "false_positives": fp,
            "mean_conf_correct": float(np.mean(conf_correct)) if len(conf_correct) > 0 else 0,
            "mean_conf_wrong": float(np.mean(conf_wrong)) if len(conf_wrong) > 0 else 0,
            "conf_correct": conf_correct,
            "conf_wrong": conf_wrong,
            "hardest_indices": hardest,
            "hardest_conf": confidence[hardest] if len(hardest) > 0 else np.array([]),
            "hardest_true": y[hardest] if len(hardest) > 0 else np.array([]),
            "hardest_pred": p[hardest] if len(hardest) > 0 else np.array([]),
        }

        print(f"\n  {name}:")
        print(f"    Correct: {analysis[name]['n_correct']:,}  |  Wrong: {analysis[name]['n_wrong']:,}")
        print(f"    False Positives (false alarms): {fp}")
        print(f"    False Negatives (missed fires): {fn}")
        print(f"    Mean confidence on correct: {analysis[name]['mean_conf_correct']:.4f}")
        print(f"    Mean confidence on errors:  {analysis[name]['mean_conf_wrong']:.4f}")

    return analysis


# ══════════════════════════════════════════════════════════════════════════════
# 8. Plotting
# ══════════════════════════════════════════════════════════════════════════════

def plot_cv_boxplot(cv_results, path):
    """Box plot comparing fold-wise metrics for Model A vs B."""
    metrics = ["accuracy", "f1", "roc_auc"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle("Stratified 5-Fold Cross-Validation: Model A vs Model B", fontsize=12)

    for ax, metric in zip(axes, metrics):
        data = [cv_results["A_HeadOnly"][metric], cv_results["B_FineTuned"][metric]]
        bp = ax.boxplot(data, labels=["A: Head-Only", "B: Fine-Tuned"],
                        patch_artist=True, widths=0.5)
        colors = ["#4C72B0", "#DD8452"]
        for patch, color in zip(bp["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        # Overlay individual fold points
        for i, d in enumerate(data):
            ax.scatter([i + 1] * len(d), d, color="black", s=30, zorder=3)
        ax.set_title(metric.replace("_", " ").title(), fontsize=11)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  CV boxplot saved -> {path}")


def plot_confidence_histograms(analysis, path):
    """Histograms of prediction confidence for correct vs incorrect."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle("Prediction Confidence: Correct vs Incorrect", fontsize=12)

    for ax, (name, a) in zip(axes, analysis.items()):
        label = "A: Head-Only" if "A" in name else "B: Fine-Tuned"
        bins = np.linspace(0.5, 1.0, 30)
        ax.hist(a["conf_correct"], bins=bins, alpha=0.6, color="#2ca02c",
                label=f"Correct (n={a['n_correct']:,})", density=True)
        if len(a["conf_wrong"]) > 0:
            ax.hist(a["conf_wrong"], bins=bins, alpha=0.6, color="#d62728",
                    label=f"Wrong (n={a['n_wrong']:,})", density=True)
        ax.set_xlabel("Prediction Confidence")
        ax.set_ylabel("Density")
        ax.set_title(label)
        ax.legend(fontsize=9)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Confidence histograms saved -> {path}")


def plot_threshold_curves(m_b, path):
    """Precision-recall vs threshold curve for the best model (B)."""
    y_true = m_b["labels"]
    y_prob = m_b["probs"]
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, precision[:-1], label="Precision", color="#4C72B0", linewidth=2)
    ax.plot(thresholds, recall[:-1], label="Recall", color="#DD8452", linewidth=2)

    # Mark default threshold
    ax.axvline(x=0.5, color="gray", linestyle="--", alpha=0.5, label="Default threshold (0.5)")

    # Find threshold that maximizes F1
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]
    ax.axvline(x=best_thresh, color="#2ca02c", linestyle="--", alpha=0.7,
               label=f"Best F1 threshold ({best_thresh:.3f})")

    ax.set_xlabel("Threshold (P(wildfire))")
    ax.set_ylabel("Score")
    ax.set_title("Model B: Precision & Recall vs Classification Threshold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)

    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Threshold curve saved -> {path}")

    return float(best_thresh), float(f1_scores[best_idx])


def plot_hard_examples(analysis, test_ds, path, n=8):
    """Grid of most-confident misclassifications from Model B."""
    a = analysis["B_FineTuned"]
    indices = a["hardest_indices"][:n]
    if len(indices) == 0:
        print("  No misclassifications to plot!")
        return

    mean_t = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std_t  = torch.tensor(IMAGENET_STD).view(3, 1, 1)

    n_show = min(n, len(indices))
    fig, axes = plt.subplots(2, n_show // 2 if n_show > 1 else 1,
                             figsize=(3 * (n_show // 2), 6))
    if n_show == 1:
        axes = np.array([[axes]])
    axes = axes.flatten()
    fig.suptitle("Model B: Most-Confident Misclassifications", fontsize=12)

    for i, idx in enumerate(indices[:n_show]):
        img_t, _ = test_ds[idx]
        img_disp = (img_t * std_t + mean_t).clamp(0, 1).permute(1, 2, 0).numpy()

        true_cls = CLASSES[int(a["hardest_true"][i])]
        pred_cls = CLASSES[int(a["hardest_pred"][i])]
        conf = a["hardest_conf"][i]

        axes[i].imshow(img_disp)
        axes[i].set_title(f"True: {true_cls}\nPred: {pred_cls}\nConf: {conf:.3f}",
                          fontsize=8, color="#d62728")
        axes[i].axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Hard examples grid saved -> {path}")


def plot_confusion_comparison(m_a, m_b, path):
    """Side-by-side confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.suptitle("Confusion Matrices: Model A vs Model B", fontsize=12)

    for ax, (title, m) in zip(axes, [("A: Head-Only", m_a), ("B: Fine-Tuned", m_b)]):
        sns.heatmap(m["cm"], annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASSES, yticklabels=CLASSES, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"  Confusion matrices saved -> {path}")


# ══════════════════════════════════════════════════════════════════════════════
# 9. Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    total_start = time.time()
    set_seed()

    print()
    print("=" * 64)
    print("  WEEK 6 — Wildfire Detection: Testing & Debugging")
    print("=" * 64)
    print(f"  Device      : {DEVICE}")
    print(f"  Batch size  : {BATCH_SIZE}")
    print(f"  Workers     : {NUM_WORKERS}")
    print(f"  K-Folds     : {N_FOLDS}")
    print(f"  Data        : {DATA_DIR}")
    print(f"  Output      : {OUT_DIR}")
    print("=" * 64)

    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_DIR}")

    # ── Phase 1: Cross-Validation ────────────────────────────────────────────
    cv_results = run_cross_validation()

    # ── Phase 2: A/B Test ────────────────────────────────────────────────────
    ab_results, mcnemar, model_a, model_b, test_loader, test_ds = run_ab_test()

    # ── Phase 3: Error Analysis ──────────────────────────────────────────────
    analysis = run_error_analysis(ab_results["A_HeadOnly"], ab_results["B_FineTuned"], test_ds)

    # ── Phase 4: Plots ───────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  PHASE 4: Generating Plots")
    print("=" * 64)

    plot_cv_boxplot(cv_results, OUT_DIR / "cv_boxplot.png")
    plot_confidence_histograms(analysis, OUT_DIR / "error_confidence.png")
    best_thresh, best_f1 = plot_threshold_curves(
        ab_results["B_FineTuned"], OUT_DIR / "threshold_curve.png")
    plot_hard_examples(analysis, test_ds, OUT_DIR / "hard_examples_grid.png")
    plot_confusion_comparison(
        ab_results["A_HeadOnly"], ab_results["B_FineTuned"],
        OUT_DIR / "confusion_comparison.png")

    # ── Save Results JSON ────────────────────────────────────────────────────
    results_out = {
        "cross_validation": {
            name: {metric: {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
                            "folds": [float(v) for v in vals]}
                   for metric, vals in metrics.items()}
            for name, metrics in cv_results.items()
        },
        "ab_test": {
            name: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in m.items()
                   if k not in ("cm", "labels", "preds", "probs", "report")}
            for name, m in ab_results.items()
        },
        "mcnemar": {k: (float(v) if isinstance(v, (np.floating, float)) else
                        bool(v) if isinstance(v, (np.bool_,)) else v)
                    for k, v in mcnemar.items()},
        "error_analysis": {
            name: {k: v for k, v in a.items()
                   if k not in ("conf_correct", "conf_wrong", "hardest_indices",
                                "hardest_conf", "hardest_true", "hardest_pred")}
            for name, a in analysis.items()
        },
        "threshold_analysis": {
            "best_threshold": best_thresh,
            "best_f1_at_threshold": best_f1,
        },
    }

    # Add confusion matrices to ab_test
    for name, m in ab_results.items():
        results_out["ab_test"][name]["confusion_matrix"] = m["cm"].tolist()

    with open(OUT_DIR / "results.json", "w") as f:
        json.dump(results_out, f, indent=2)
    print(f"\n  Results JSON -> {OUT_DIR / 'results.json'}")

    # ── Summary ──────────────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    mins, secs = divmod(int(elapsed), 60)
    print()
    print("=" * 64)
    print("  FINAL SUMMARY")
    print("=" * 64)
    print(f"\n  Cross-Validation (5-fold mean ± std):")
    for name in cv_results:
        label = "A: Head-Only" if "A" in name else "B: Fine-Tuned"
        f1_mean = np.mean(cv_results[name]["f1"])
        f1_std  = np.std(cv_results[name]["f1"])
        print(f"    {label:20s}  F1 = {f1_mean:.4f} ± {f1_std:.4f}")

    print(f"\n  A/B Test (held-out test set):")
    for name, m in ab_results.items():
        label = "A: Head-Only" if "A" in name else "B: Fine-Tuned"
        print(f"    {label:20s}  F1={m['f1']:.4f}  Acc={m['accuracy']:.4f}  AUC={m['roc_auc']:.4f}")

    print(f"\n  McNemar's Test: χ²={mcnemar['chi2']:.4f}, p={mcnemar['p_value']:.6f} "
          f"({'significant' if mcnemar['significant_at_005'] else 'not significant'} at α=0.05)")

    print(f"\n  Optimal threshold for Model B: {best_thresh:.3f} (F1={best_f1:.4f})")

    print(f"\n  Total time: {mins}m {secs}s")
    print(f"  Outputs: {OUT_DIR}")
    print("=" * 64)


if __name__ == "__main__":
    main()
