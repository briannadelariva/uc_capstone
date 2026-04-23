# Training Scripts — Reference Copies

These are read-only copies of the model-building scripts from Weeks 3, 4, and 6, bundled here so the Week 8 demo folder is self-contained.

| File | Origin | Produces |
|---|---|---|
| `wildfire_baseline.py` | `../../week3/python/` | Head-only ResNet-18 baseline (~95% accuracy) |
| `wildfire_optimization.py` | `../../week4/` | Three optimization experiments + Grad-CAM, saves `exp1_cosine_lr.pth` |
| `wildfire_testing.py` | `../../week6/` | 5-fold CV, McNemar's A/B test, error analysis |

## Important — do not run from this folder

The scripts use relative paths to find the dataset, previous checkpoints, and output directories (e.g., `WEEK3_DIR = Path(__file__).parent`). Those paths resolve correctly only when each script is run from its original week folder:

```bash
# correct
cd week3/python && python wildfire_baseline.py

# will break
cd week8/training && python wildfire_baseline.py
```

Read these copies for reference; run the originals.

## Rough runtimes (M3 Ultra)

- `wildfire_baseline.py` — ~5 minutes
- `wildfire_optimization.py` — ~45 minutes (3 experiments + Grad-CAM)
- `wildfire_testing.py` — ~45 minutes (5-fold CV retrains each model from scratch)
