# Week 8 — Capstone Demo Bundle

Everything you need for a ~5-minute live presentation of the wildfire-detection project.

## What's in here

| File | Role |
|---|---|
| `capstone_demo.py` | The script you run during the talk. Five sections, paced by Enter key + figure-window close. |
| `results_handout.md` / `.pdf` | Audience-facing results summary. Keep the PDF open on a second screen while the script runs. |
| `README.md` / `.pdf` | This file — presenter prep doc and pacing script. PDF version is for printing/handing to a co-presenter. |
| `build_handout.py` | Re-renders a markdown file to PDF. Defaults to `results_handout.md`; pass another path to render it instead (e.g. `python build_handout.py README.md`). |
| `assets/week4/`, `assets/week6/` | Pre-rendered figures and `results.json` files from the Week 4 / 6 runs that the demo reads at runtime. |
| `assets/checkpoints/model_a.pth` | Trained Model A (head-only ResNet-18) used by Section 4 for live inference + Grad-CAM. |
| `data/wildfire-prediction-dataset/` | Test/train/valid image splits. ~1.5 GB; gitignored. |
| `training/` | Reference copies of the Week 3 / 4 / 6 model-building scripts. Read-only — they expect the original week3/4/6 directory layout, not this self-contained one. |

## Prerequisites

- Python 3.10+ with `torch`, `torchvision`, `matplotlib`, `numpy`, `pillow`.
- The dataset at `data/wildfire-prediction-dataset/` (~1.5 GB, gitignored). If missing, re-download from the original Kaggle source and unpack so that `data/wildfire-prediction-dataset/test/{wildfire,nowildfire}/` exists.
- The Model A checkpoint at `assets/checkpoints/model_a.pth` (~43 MB, gitignored). If missing, the live-inference section is skipped — everything else still runs.
- Pre-rendered figures and results JSONs under `assets/week4/` and `assets/week6/` — these *are* committed.

## How to run

```bash
python capstone_demo.py
```

Each section prints narration and numbers to the terminal — no figures pop up. All the visuals (training curves, confusion matrices, CV variance, Grad-CAM examples, hard-example grid) live in `results_handout.pdf`. Keep the PDF open on a second screen and press Enter at each prompt to advance.

To smoke-test without prompts:

```bash
python capstone_demo.py --auto
```

## Suggested 5-minute pacing

| # | Section | Time | What to say |
|---|---|---|---|
| 1 | The problem & data | ~45 s | Thermal satellites miss cooled fires and smoke-only cues. We ask: how far does plain RGB + ResNet-18 get us? Dataset is 42,850 chips, pre-split. |
| 2 | Three weeks, four models | ~75 s | Walk through the results table. The interesting part isn't Exp 3 — it's that **two of three optimizations made things worse**. Cosine LR was a solution to a non-problem (1,026 params converge fast). Heavy augmentation had no capacity to land on. Fine-tuning `layer4` added capacity where ImageNet features are weakest. |
| 3 | Did it matter? | ~60 s | Week 4's numbers are one test split. Week 6 added 5-fold CV (halved the variance) and McNemar's (χ² = 177.6, p < 0.001). B fixes 218 of A's errors, introduces 14 new ones. |
| 4 | Live inference + Grad-CAM | ~75 s | Checkpoint loads, four test images run through the model, predictions and Grad-CAM peak intensities print to the terminal. Point at the handout's Grad-CAM grid (p. 2) — the heatmaps concentrate on smoke plumes and fire fronts, evidence the model learned the right thing. Note: this is Model A. B's checkpoint wasn't retained; its metrics are in the handout. |
| 5 | Failure modes + next | ~45 s | Remaining 39 errors cluster into six patterns. Highest-ROI next steps: threshold calibration, TTA, higher-res backbone to catch small fires. |

**Total script time (code execution only):** ~20 s on M3 Ultra. The rest is talking.

## Known limitations to call out if asked

- Live demo uses Model A (head-only, ~95% accuracy) because only its checkpoint was saved. Model B's 99.4% test-set results come from `assets/week6/results.json`.
- MPS (Apple Silicon) isn't fully deterministic — results can drift ±0.1–0.2% F1 between runs even with a fixed seed.
- The dataset's geographic provenance isn't documented, so OOD performance on underrepresented biomes is unmeasured.

## Full write-up

See `final_report.pdf` for the 7-page technical report.
