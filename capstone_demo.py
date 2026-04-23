#!/usr/bin/env python3
"""Wildfire Detection — 5-minute presentation demo.

Walks through the three-week build (baseline, optimization, testing) and ends
with live inference + Grad-CAM on a handful of held-out test images.

Run from the uc_capstone folder:
    python capstone_demo.py

- Press Enter at each prompt to move to the next section.
- All figures live in results_handout.pdf — keep it open on a second screen.
- Expect ~5 minutes at a relaxed pace.
"""
import json
import random
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torchvision import models, transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

HERE = Path(__file__).resolve().parent
DATA_TEST = HERE / "data" / "wildfire-prediction-dataset" / "test"
CKPT = HERE / "assets" / "checkpoints" / "model_a.pth"
W4_OUT = HERE / "assets" / "week4"
W6_OUT = HERE / "assets" / "week6"
W4_RESULTS = json.loads((W4_OUT / "results.json").read_text())
W6_RESULTS = json.loads((W6_OUT / "results.json").read_text())

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
CLASSES = ["nowildfire", "wildfire"]
AUTO = "--auto" in sys.argv  # skip pauses (used by smoke test)


def banner(title):
    print("\n" + "=" * 74)
    print(f"  {title}")
    print("=" * 74)


def pause(msg="press Enter to continue"):
    if AUTO:
        return
    try:
        input(f"\n[{msg}] ")
    except EOFError:
        pass


def sample_paths(cls, k, seed=SEED):
    folder = DATA_TEST / cls
    files = sorted(folder.glob("*.jpg"))
    return random.Random(seed).sample(files, k)


# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — The problem & dataset
# ─────────────────────────────────────────────────────────────────────────────
def section_problem():
    banner("1 · The problem & the data")
    print(textwrap.dedent("""
        Wildfire monitoring at scale usually leans on thermal-band satellites
        (VIIRS, MODIS). Those don't help once a fire cools, and they don't
        help when smoke is the only visible cue.

        This project: can we get a usable detector from plain RGB satellite
        chips + an off-the-shelf CNN backbone?

        Dataset: 42,850 satellite chips, binary labels, 30,250 / 6,300 / 6,300
        train / val / test.
    """).strip())


# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — The three-week journey (Week 4 results)
# ─────────────────────────────────────────────────────────────────────────────
def section_journey():
    banner("2 · Three weeks, four models")
    print(textwrap.dedent("""
        Week 3 — Baseline. ResNet-18 pretrained on ImageNet, backbone frozen,
                 only the classifier head (1,026 params) trained.
        Week 4 — Three optimization experiments, each a single knob vs baseline:
                   Exp 1: cosine LR schedule
                   Exp 2: heavy augmentation (RandomResizedCrop, blur, ±30°)
                   Exp 3: Phase-2 fine-tune — unfreeze layer4 (+2.1M params)
    """).strip())

    print("\n  Results on the held-out test set (6,300 images):")
    print(f"  {'':<32s} {'acc':>8s} {'F1':>8s} {'AUC':>8s}")
    for k, r in W4_RESULTS.items():
        print(f"  {k:<32s} {r['accuracy']:>8.4f} {r['f1']:>8.4f} {r['roc_auc']:>8.4f}")

    print(textwrap.dedent("""

        The interesting part is what lost, not what won:
          * Cosine LR (-0.48pp F1): the head's 1,026 params converge so fast
            that a schedule solved a problem that didn't exist.
          * Strong augmentation (-1.80pp F1): too much input noise for a head
            with no capacity to absorb it.
          * Phase-2 fine-tune (+2.84pp F1): added capacity where ImageNet
            features are weakest — the deep semantic layers.

        (Training curves: handout p. 1.)
    """).strip())


# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Statistical validation (Week 6)
# ─────────────────────────────────────────────────────────────────────────────
def section_validation():
    banner("3 · Did it matter? Statistical validation")
    ab = W6_RESULTS["ab_test"]
    mc = W6_RESULTS["mcnemar"]
    cv = W6_RESULTS["cross_validation"]

    print("  A/B test on the held-out test set (N = 6,300):")
    print(f"  {'':<16s} {'Model A':>12s} {'Model B':>12s}")
    for m in ("accuracy", "f1", "roc_auc"):
        print(f"  {m:<16s} {ab['A_HeadOnly'][m]:>12.4f} {ab['B_FineTuned'][m]:>12.4f}")

    print("\n  5-fold CV (F1, mean ± std):")
    print(f"    Model A: {cv['A_HeadOnly']['f1']['mean']:.4f} "
          f"± {cv['A_HeadOnly']['f1']['std']:.4f}")
    print(f"    Model B: {cv['B_FineTuned']['f1']['mean']:.4f} "
          f"± {cv['B_FineTuned']['f1']['std']:.4f}")

    print("\n  McNemar's test on paired predictions:")
    print(f"    A right / B wrong: {mc['a_right_b_wrong']:>4d}")
    print(f"    A wrong / B right: {mc['a_wrong_b_right']:>4d}")
    print(f"    chi-squared      : {mc['chi2']:.2f}")
    print(f"    p-value          : {mc['p_value']:.4g}")
    print(f"    significant at α=0.05: {mc['significant_at_005']}")
    print("\n  Translation: B fixes 218 of A's errors, introduces 14 new ones.")
    print("  (Confusion matrices + CV variance: handout p. 1–2.)")


# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Live inference + Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────
class GradCAM:
    def __init__(self, model, target_layer):
        self.model, self.act, self.grad = model, None, None
        target_layer.register_forward_hook(lambda _m, _i, o: setattr(self, "act", o.detach()))
        target_layer.register_full_backward_hook(lambda _m, _gi, go: setattr(self, "grad", go[0].detach()))

    def __call__(self, x, class_idx):
        self.model.zero_grad()
        logits = self.model(x)
        logits[0, class_idx].backward()
        weights = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.act).sum(dim=1))[0]
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), logits.softmax(1)[0].detach().cpu().numpy()


def section_inference():
    banner("4 · Live inference + Grad-CAM")
    if not CKPT.exists():
        print(f"\n  [!] Checkpoint not found: {CKPT}")
        return

    print(f"  Loading Model A checkpoint ({CKPT.stat().st_size / 1e6:.1f} MB) on {DEVICE}")
    print("  (Model A — head-only. Model B's checkpoint wasn't retained;")
    print("   its metrics live in assets/week6/results.json.)")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE, weights_only=True))
    model = model.to(DEVICE).eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    gradcam = GradCAM(model, model.layer4)

    paths = sample_paths("nowildfire", 2, seed=SEED) + sample_paths("wildfire", 2, seed=SEED)
    print(f"\n  Running inference on {len(paths)} held-out chips:\n")
    print(f"  {'truth':<12s} {'pred':<12s} {'conf':>6s}  {'cam peak':>9s}  result")
    for path in paths:
        pil = Image.open(path).convert("RGB")
        x = preprocess(pil).unsqueeze(0).to(DEVICE)
        with torch.enable_grad():
            pred_idx = int(model(x).argmax(1).item())
            cam, probs = gradcam(x, pred_idx)
        truth = path.parent.name
        pred = CLASSES[pred_idx]
        ok = "ok" if pred == truth else "WRONG"
        cam_peak = f"{cam.max():.2f}"
        print(f"  {truth:<12s} {pred:<12s} {probs[pred_idx]:>6.2f}  {cam_peak:>9s}  [{ok}]")
    print("\n  (Grad-CAM heatmaps over a wider chip grid: handout p. 2.)")


# ─────────────────────────────────────────────────────────────────────────────
# Section 5 — Failure modes & takeaways
# ─────────────────────────────────────────────────────────────────────────────
def section_failures():
    banner("5 · Where it still fails + what's next")
    print(textwrap.dedent("""
        Model B's remaining 39 errors (of 6,300) cluster into six recurring modes:

        False negatives (missed fires):
          * Small / nascent fires < 5% of frame — sit inside a single 7x7 cell
          * Smoke plumes obscured by cloud cover
          * Dawn / dusk imagery with weak visible-spectrum signature

        False positives (false alarms):
          * Industrial smoke (power plants, controlled burns)
          * Cloud shadows on arid red-brown terrain
          * Sun glare on water or metal surfaces

        Next steps (highest ROI first):
          1. Threshold calibration with asymmetric cost (FN penalty > FP penalty)
          2. Test-time augmentation at inference (free ~0.5 pp F1)
          3. Higher-resolution backbone (EfficientNet-B3 at 320x320) — directly
             addresses the small-fire failure mode
          4. Re-run heavy augmentation on Model B — the capacity is there now
          5. Geographic OOD evaluation on underrepresented biomes
          6. Multi-modal ensemble with tabular geospatial features

        (Hard-example grid: handout p. 2.)
    """).strip())


# ─────────────────────────────────────────────────────────────────────────────
def main():
    banner("Wildfire Detection — Capstone Project Demo")
    print("  Press Enter after each section. All figures live in results_handout.pdf.\n")
    pause("Enter to start")

    section_problem();    pause()
    section_journey();    pause()
    section_validation(); pause()
    section_inference();  pause()
    section_failures()

    banner("Done. See final_report.pdf for the full write-up.")


if __name__ == "__main__":
    main()
