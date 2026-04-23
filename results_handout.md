---
title: "Wildfire Detection — Results Handout"
---

# Wildfire Detection from Satellite Imagery

**Capstone demo companion · two-page results summary**

A ResNet-18 transfer-learning classifier for binary wildfire vs. no-wildfire detection on 42,850 overhead satellite chips. Three weeks of iteration took the model from 95.1% to 99.4% test accuracy — but the path was not monotonic, and the interesting lessons live in the experiments that *failed*.

---

## The three-week journey (test-set numbers)

| Stage | Experiment | Accuracy | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|
| Week 3 | Baseline — head-only transfer | 0.9640 | 0.9637 | 0.9943 |
| Week 4 | Exp 1 — cosine LR schedule | 0.9592 | 0.9589 | 0.9933 |
| Week 4 | Exp 2 — heavy augmentation | 0.9462 | 0.9457 | 0.9871 |
| Week 4 | Exp 3 — Phase-2 fine-tune (`layer4`) | **0.9922** | **0.9921** | **0.9993** |
| Week 6 | Model B (retrained on train+val) | **0.9938** | **0.9937** | **0.9994** |

![Training curves across experiments](assets/week4/training_curves.png)

---

## Statistical validation (Week 6)

**5-fold stratified cross-validation** on train+val (36,550 images):

| Metric | Model A (head-only) | Model B (fine-tuned) |
|---|---:|---:|
| F1 | 0.9485 ± 0.0032 | **0.9886 ± 0.0014** |
| Accuracy | 0.9486 ± 0.0032 | **0.9886 ± 0.0014** |
| ROC-AUC | 0.9874 ± 0.0008 | **0.9992 ± 0.0002** |

**McNemar's test** on the 6,300-image held-out test set:

|  | B correct | B wrong |
|---|---:|---:|
| **A correct** | 6,043 | 14 |
| **A wrong** | 218 | 25 |

χ² = 177.6, p < 0.001. B fixes 218 of A's errors and introduces 14 new ones — not a close call.

![Model A vs Model B confusion matrices](assets/week6/confusion_comparison.png)

![5-fold CV variance — Model A vs B](assets/week6/cv_boxplot.png)

---

## What the model learned (Grad-CAM at `layer4`)

![Grad-CAM overlays on representative test chips](assets/week4/gradcam_grid.png)

Heatmaps concentrate on smoke plumes and active fire fronts rather than incidental terrain features — evidence that the gain over baseline isn't a spurious texture-matching artifact.

---

## Takeaways

- **A simple transfer-learning recipe gets to 95% with almost no effort.** Frozen ResNet-18 + retrained FC head (1,026 params) is a useful floor.
- **Not every plausible optimization pays off.** Cosine LR cost 0.48 pp F1 because the head's parameters converge too fast for a schedule to matter. Heavy augmentation cost 1.80 pp because the head has no capacity to absorb it. The bottleneck was *model capacity in domain-specific layers*, not regularization.
- **Two-phase fine-tuning (head first, then `layer4`) added capacity exactly where ImageNet features are weakest** and gained 2.84 pp F1 over the baseline.
- **Single-split metrics oversell.** 5-fold CV halved the estimated variance; McNemar's confirmed the A → B gap isn't a test-set artifact.

## Remaining failure modes (Model B — 39 errors / 6,300)

| Type | Pattern |
|---|---|
| False negative | Small / nascent fires < 5% of frame (7×7 feature map resolution) |
| False negative | Smoke obscured by cloud cover |
| False negative | Dawn / dusk imagery — weak visible-spectrum signature |
| False positive | Industrial emissions, power-plant smoke |
| False positive | Cloud shadows on red-brown arid terrain |
| False positive | Sun glare on water or metal surfaces |

![Hard examples — Model B's most-confident errors](assets/week6/hard_examples_grid.png)

## Next steps (ROI-ordered)

1. **Threshold calibration** with asymmetric cost (FN penalty > FP penalty) — zero extra compute.
2. **Test-time augmentation** at inference — ~0.5 pp F1 for free.
3. **Higher-resolution backbone** (EfficientNet-B3 at 320×320) — addresses small-fire failure mode directly.
4. **Re-run heavy augmentation on Model B** — the 8.4M-parameter fine-tune has the capacity the frozen head didn't.
5. **Geographic OOD evaluation** on underrepresented biomes (peatland, tundra, boreal).
6. **Multi-modal ensemble** with tabular geospatial features (fuel moisture, wind, topography).

## Deployment note

99.4% at continental scale is still hundreds of false alerts per day. The appropriate pattern is human-in-the-loop triage, not autonomous suppression dispatch.

---

*Full write-up: `final_report.pdf`. Reference training scripts: `training/` subdirectory.*
