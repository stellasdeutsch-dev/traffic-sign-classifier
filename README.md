# 🚦 Traffic Sign Classifier — Transfer Learning + Rigorous Error Analysis

Pretrain a CNN on the **GTSRB** German traffic-sign benchmark, then fine-tune on
**real traffic-sign photos collected in Austria**, and interrogate the failures
with a condition-stratified error analysis. The model is the easy part — the
point of this project is the *methodology*: leakage-safe splits, an honest
zero-shot→fine-tuned domain-gap baseline, and failure analysis that goes well
beyond a single accuracy number.

> Relevance: traffic-sign recognition is a core perception task for autonomous
> systems. The same discipline shown here (controlled baselines, leakage-safe
> evaluation, quantified domain gaps) is what makes a perception model
> trustworthy rather than merely accurate.

---

## Highlights

- **Transfer learning across a domain gap.** EfficientNet-B0 (ImageNet →
  GTSRB → my phone photos). A **zero-shot baseline** quantifies the
  clean-benchmark-to-real-world gap *before* any fine-tuning.
- **Leakage-safe grouped split.** All photos of the *same physical sign* are
  kept in the *same* split (`StratifiedGroupKFold` grouped by sign instance),
  with a hard assertion that no instance spans two splits. This is the single
  most common way a project like this is silently broken — here it is enforced
  in code.
- **Condition-stratified robustness.** Photos are tagged (day/dusk/night,
  clear/rain/glare, clean/occluded), so accuracy can be broken down by
  condition — exactly the robustness question a perception system cares about.
- **Explainability.** Grad-CAM overlays show whether the model attends to the
  sign pictogram or drifts onto background.
- **Reproducible.** Single config file, fixed seeds, pinned requirements,
  documented commands.

---

## Results

**Pretraining on GTSRB (EfficientNet-B0 @ 64×64, Apple M3 / MPS):**

| Metric | Value |
|---|---|
| Validation accuracy (split carved from GTSRB-train) | **99.9%** |
| **Official GTSRB test accuracy** (held-out) | **93.4%** |
| Training time | ~14 min (20 epochs, ~50s/epoch) |

![Training curves](outputs/training_curves.png)

Clean convergence; validation tracks training (validation uses the eval
transform, no augmentation, so it sits slightly higher).

![GTSRB test confusion matrix](outputs/confusion_gtsrb.png)

Strong diagonal; the off-diagonal mass sits on visually near-identical signs.

> **A methodological aside worth noting:** the validation split (carved from
> GTSRB-*train*) reaches 99.9%, but the *official* held-out test set only 93.4%.
> The gap is the point — a same-distribution validation split flatters the model;
> the truly held-out test reveals real generalization. The dominant errors are
> between visually near-identical signs (80↔50↔120 km/h speed limits, no-passing
> variants, dangerous-curve left↔right) — see `confusion_gtsrb.png`. This is the
> kind of honest reporting the project is built to surface.

The fine-tuning / error-analysis figures below are produced once you add your own
photos (see **Add your photos**) and run the final three commands:

| Stage | What it measures | Artifact |
|---|---|---|
| Zero-shot baseline | Pretrained model on my photos, no training | `outputs/confusion_zeroshot.png` |
| Fine-tuned | After fine-tuning on my photos | `outputs/confusion_finetuned.png` |
| Domain gap | Improvement from fine-tuning | printed by `src.finetune` |
| Per-class | Weakest classes | `outputs/per_class_f1.png`, `per_class_metrics.csv` |
| Worst cases | Most confidently wrong | `outputs/worst_case_gallery.png` |
| Grad-CAM | Where the model looks | `outputs/gradcam.png` |
| Robustness | Accuracy by condition | `outputs/robustness_by_condition.png` |
| Calibration | Confidence vs accuracy (ECE) | `outputs/reliability_diagram.png` |

Plain-English takeaways are written to **`FINDINGS.md`**.

---

## Dataset

GTSRB: 26,640 training / 12,630 test images across 43 German traffic-sign
classes, with a **~10× class imbalance** (handled via inverse-frequency loss
weights computed from the train split only).

![GTSRB class distribution](outputs/class_distribution.png)
![GTSRB sample grid](outputs/sample_grid.png)

## Methodology

**Pretraining.** `timm` EfficientNet-B0 (ImageNet weights), head resized to
GTSRB's 43 classes. Trained at **64×64** (GTSRB signs are tiny; 64px preserves
detail while keeping training fast on Apple Silicon). Inverse-frequency class
weights for imbalance (computed from the *train* split only), cosine LR,
early stopping on a stratified validation split carved out of GTSRB-train.

**The label space (why the domain-gap story is valid).** The collected classes
are a *subset* of GTSRB's 43, so the pretrained **43-way head is kept**:
- *Zero-shot baseline* = pretrained model with **restricted-logit inference**
  (logits masked to the photographed subset, argmax within it). This measures
  the genuine domain gap in the *same* label space we fine-tune in.
- *Fine-tuning* keeps that same head (early backbone stages frozen, two-group
  LR). A fresh k-way head was **considered and rejected** — it would make
  "zero-shot accuracy" measure an untrained classifier, not the domain gap.

**Leakage-safe split.** `StratifiedGroupKFold` grouped by physical-sign
instance, two-stage 60/20/20, with `verify_no_leakage()` asserting disjoint
instance sets across train/val/test. (See `src/prepare_mine.py`.)

**Augmentation.** Geometry-light, photometric-heavy (affine ≤10°, perspective,
color jitter, blur, random erasing). **No horizontal/vertical flips** — mirroring
turns "Turn left ahead" into "Turn right ahead", a *different* class.

---

## Project structure

```
config.py              # all hyperparams, seed, device
config/class_map.yaml  # your-folder-name -> GTSRB class id (subset definition)
src/
  gtsrb_classes.py     # 43 GTSRB class names
  explore_data.py      # Phase 1: download + class balance + sample grid
  dataset.py           # transforms, loaders, MineDataset
  model.py             # timm backbone, head surgery, freezing, Grad-CAM target
  engine.py            # train/eval loop primitives, class weights
  train.py             # Phase 2: pretrain on GTSRB
  prepare_mine.py      # Phase 3: manifest + leakage-safe grouped split
  finetune.py          # Phase 4: zero-shot baseline + fine-tune
  error_analysis.py    # Phase 5: the analysis centerpiece + FINDINGS.md
  plotting.py          # shared figure helpers
app.py                 # Gradio demo (upload -> prediction + Grad-CAM)
tests/make_synthetic_mine.py  # synthetic fixture to smoke-test the photo pipeline
```

---

## Setup

```bash
python3.14 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTORCH_ENABLE_MPS_FALLBACK=1     # Apple Silicon: CPU-fallback for rare ops
```

## Run

```bash
# Phase 1-2: explore + pretrain on GTSRB (downloads ~275MB on first run)
python -m src.explore_data
python -m src.train --smoke-test      # ~1 min end-to-end sanity check
python -m src.train                   # full pretrain (~30-60 min on an M3 @ 64px)

# Demo works now, on the pretrained model:
python app.py

# Phase 3-5: AFTER adding your photos (see below)
python -m src.prepare_mine            # builds outputs/manifest.csv + leakage check
python -m src.finetune                # zero-shot baseline -> fine-tune
python -m src.error_analysis          # all figures + FINDINGS.md
```

---

## Add your photos

1. Photograph **8–15 sign classes**, **40–100 photos each**, in varied
   conditions (day/dusk/night, clear/rain/glare, clean/occluded, angles).
2. Organize **one subfolder per physical sign instance** — this is what makes
   the leakage-safe split possible:
   ```
   data/mine/stop/stop_sign_01/stop_sign_01_night_rain.jpg
   data/mine/stop/stop_sign_02/stop_sign_02_day_clear.jpg
   data/mine/speed_50/speed_50_01/speed_50_01_dusk_glare.jpg
   ```
   Encode condition tags in the filename: `{day|dusk|night}`,
   `{clear|rain|glare|snow}`, `{clean|occluded}`.
3. Make sure every folder name is mapped to a GTSRB id in
   `config/class_map.yaml` (add new lines as needed).
4. Run the Phase 3–5 commands above.

---

## Reproducibility

- **Seed:** `42` everywhere (`config.set_seed`).
- **Pinned deps:** `requirements.txt`. Python 3.14 + torch 2.12 (cp314 wheels).
- **Device:** Apple-Silicon **MPS** with `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Determinism caveat:** `torch.use_deterministic_algorithms(True)` raises on
  several MPS ops, so it is intentionally left off; runs are seeded but not
  bit-exact across machines. Grad-CAM runs on CPU for backend stability.
- **No leakage:** class weights and statistics are computed from the train split
  only; the GTSRB test split and the grouped test split are untouched until
  final evaluation.

## Limitations & next steps

- The fine-tuning set is small (self-collected), so per-class metrics on rare
  classes are high-variance — reported with support counts.
- "Stratified" grouping is best-effort when a class has few physical instances;
  realized per-split class counts are printed by `src.prepare_mine`.
- Next: test-time augmentation on the night/rain subset; a higher input
  resolution ablation; expanding to more EU-specific sign variants.
