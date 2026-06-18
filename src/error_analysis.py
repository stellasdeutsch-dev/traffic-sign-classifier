"""Comprehensive error analysis on the fine-tuned model + the user's test set.

Produces (all into outputs/):
  1. normalized confusion matrix + top confused pairs
  2. per-class precision/recall/F1 table + bar chart
  3. worst-case gallery (most confidently wrong)
  4. Grad-CAM overlays (correct + incorrect) — run on CPU to avoid MPS hook gaps
  5. robustness-by-condition bar chart (lighting/weather/occlusion tags)
  6. calibration reliability diagram + ECE
And writes FINDINGS.md with plain-English takeaways.

Usage: python -m src.error_analysis
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report

from config import CFG, MODELS, OUTPUTS
from src.dataset import build_transforms
from src.gtsrb_classes import class_names_list
from src.model import build_model, get_gradcam_target_layer
from src.plotting import plot_confusion_matrix, top_confused_pairs


# --- model + data ----------------------------------------------------------
def load_finetuned(smoke: bool):
    ckpt = MODELS / ("smoke_finetuned_mine.pt" if smoke else "finetuned_mine.pt")
    if not ckpt.exists():
        raise FileNotFoundError(f"{ckpt} missing. Run `python -m src.finetune` first.")
    ck = torch.load(ckpt, map_location="cpu")
    model = build_model(ck["backbone"], ck["num_classes"], pretrained=False)
    model.load_state_dict(ck["model_state"])
    model.eval()
    mean, std = tuple(ck["data_config"]["mean"]), tuple(ck["data_config"]["std"])
    return model, ck, mean, std


@torch.no_grad()
def collect_predictions(model, df_test, mean, std, device):
    """Run the test split image-by-image, keeping paths + tags for analysis."""
    tf = build_transforms(CFG.img_size, mean, std, train=False)
    rows, probs = [], []
    model.to(device)
    for _, r in df_test.iterrows():
        img = Image.open(r["filepath"]).convert("RGB")
        x = tf(img).unsqueeze(0).to(device)
        p = torch.softmax(model(x), dim=1)[0].cpu().numpy()
        probs.append(p)
        pred = int(p.argmax())
        rows.append({**r, "pred": pred, "conf": float(p[pred]),
                     "correct": pred == int(r["class_id"])})
    return pd.DataFrame(rows), np.array(probs)


# --- analyses --------------------------------------------------------------
def per_class_prf(y_true, y_pred, labels, names, out_dir: Path) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=labels,
                                target_names=[names[i] for i in labels],
                                output_dict=True, zero_division=0)
    rows = [{"class": names[i], "precision": rep[names[i]]["precision"],
             "recall": rep[names[i]]["recall"], "f1": rep[names[i]]["f1-score"],
             "support": rep[names[i]]["support"]} for i in labels]
    tbl = pd.DataFrame(rows).sort_values("f1")
    tbl.to_csv(out_dir / "per_class_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, max(3, len(tbl) * 0.4)))
    ax.barh(tbl["class"], tbl["f1"], color="#4C72B0")
    ax.set(xlabel="F1", title="Per-class F1 (weakest at top)", xlim=(0, 1))
    fig.tight_layout(); fig.savefig(out_dir / "per_class_f1.png", dpi=130); plt.close(fig)
    return tbl


def worst_case_gallery(df_pred, out_dir: Path, k: int = 12) -> pd.DataFrame:
    wrong = df_pred[~df_pred["correct"]].sort_values("conf", ascending=False).head(k)
    if len(wrong) == 0:
        print("no misclassifications — skipping worst-case gallery")
        return wrong
    cols = min(4, len(wrong)); rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.6, rows * 2.8))
    axes = np.atleast_1d(axes).ravel()
    names = class_names_list()
    for ax, (_, r) in zip(axes, wrong.iterrows()):
        ax.imshow(Image.open(r["filepath"]).convert("RGB")); ax.axis("off")
        ax.set_title(f"true: {names[int(r['class_id'])]}\n"
                     f"pred: {names[int(r['pred'])]} ({r['conf']:.2f})",
                     fontsize=7, color="crimson")
    for ax in axes[len(wrong):]:
        ax.axis("off")
    fig.suptitle("Most confidently WRONG predictions", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "worst_case_gallery.png", dpi=130)
    plt.close(fig)
    return wrong


def gradcam_overlays(model, ck, df_pred, mean, std, out_dir: Path, k: int = 6):
    """Grad-CAM on a mix of correct + incorrect predictions (CPU for stability)."""
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    model_cpu = model.to("cpu"); model_cpu.eval()
    target_layers = get_gradcam_target_layer(model_cpu, ck["backbone"])
    tf = build_transforms(CFG.img_size, mean, std, train=False)
    inv_mean = torch.tensor(mean).view(3, 1, 1)
    inv_std = torch.tensor(std).view(3, 1, 1)

    wrong = df_pred[~df_pred["correct"]].head(k // 2)
    right = df_pred[df_pred["correct"]].head(k - len(wrong))
    sample = pd.concat([wrong, right])
    if len(sample) == 0:
        return
    cam = GradCAM(model=model_cpu, target_layers=target_layers)
    names = class_names_list()
    cols = min(3, len(sample)); rows = int(np.ceil(len(sample) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.8, rows * 3.0))
    axes = np.atleast_1d(axes).ravel()
    for ax, (_, r) in zip(axes, sample.iterrows()):
        x = tf(Image.open(r["filepath"]).convert("RGB")).unsqueeze(0)
        grayscale = cam(input_tensor=x,
                        targets=[ClassifierOutputTarget(int(r["pred"]))])[0]
        rgb = (x[0] * inv_std + inv_mean).clamp(0, 1).permute(1, 2, 0).numpy()
        ax.imshow(show_cam_on_image(rgb, grayscale, use_rgb=True)); ax.axis("off")
        ok = "OK" if r["correct"] else "WRONG"
        ax.set_title(f"[{ok}] pred {names[int(r['pred'])]}", fontsize=7,
                     color="green" if r["correct"] else "crimson")
    for ax in axes[len(sample):]:
        ax.axis("off")
    fig.suptitle("Grad-CAM: where the model looks", fontsize=11)
    fig.tight_layout(); fig.savefig(out_dir / "gradcam.png", dpi=130); plt.close(fig)


def robustness_by_condition(df_pred, out_dir: Path) -> dict:
    """Accuracy broken down by each condition tag (e.g. day/night, clear/rain)."""
    exploded = df_pred.assign(tag=df_pred["tags_str"].str.split(",")).explode("tag")
    grp = exploded.groupby("tag")["correct"].agg(["mean", "count"]).sort_values("mean")
    if len(grp) == 0:
        return {}
    fig, ax = plt.subplots(figsize=(8, max(3, len(grp) * 0.45)))
    ax.barh(grp.index, grp["mean"], color="#55A868")
    for i, (m, c) in enumerate(zip(grp["mean"], grp["count"])):
        ax.text(min(m + 0.02, 0.95), i, f"{m:.2f} (n={c})", va="center", fontsize=7)
    ax.set(xlabel="accuracy", xlim=(0, 1), title="Robustness by condition tag")
    fig.tight_layout(); fig.savefig(out_dir / "robustness_by_condition.png", dpi=130)
    plt.close(fig)
    return grp["mean"].to_dict()


def reliability_diagram(probs, y_true, df_pred, out_dir: Path, n_bins: int = 10):
    conf = df_pred["conf"].to_numpy()
    correct = df_pred["correct"].to_numpy().astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.digitize(conf, bins) - 1
    acc_b, conf_b, ece = [], [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            acc_b.append(np.nan); conf_b.append((bins[b] + bins[b + 1]) / 2); continue
        a, c = correct[m].mean(), conf[m].mean()
        acc_b.append(a); conf_b.append(c)
        ece += (m.sum() / len(conf)) * abs(a - c)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect calibration")
    ax.plot(conf_b, acc_b, "o-", color="#C44E52", label="model")
    ax.set(xlabel="confidence", ylabel="accuracy",
           title=f"Reliability diagram (ECE={ece:.3f})", xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout(); fig.savefig(out_dir / "reliability_diagram.png", dpi=130)
    plt.close(fig)
    return ece


def write_findings(out_dir: Path, overall_acc, prf, confused, robustness, ece):
    weakest = prf.head(3)
    lines = [
        "# Findings — Error Analysis\n",
        f"**Overall test accuracy:** {overall_acc:.3f}\n",
        "## 1. Where errors concentrate",
        "Most-confused class pairs (true → predicted):",
    ]
    for tn, pn, c in confused:
        lines.append(f"- **{tn} → {pn}** ({c} errors)")
    lines += ["", "Weakest classes by F1:"]
    for _, r in weakest.iterrows():
        lines.append(f"- **{r['class']}** — F1 {r['f1']:.2f} "
                     f"(precision {r['precision']:.2f}, recall {r['recall']:.2f}, "
                     f"n={int(r['support'])})")
    lines += ["", "## 2. Robustness by condition"]
    if robustness:
        worst = min(robustness, key=robustness.get)
        best = max(robustness, key=robustness.get)
        lines.append(f"Accuracy ranges from **{robustness[worst]:.2f}** on "
                     f"`{worst}` to **{robustness[best]:.2f}** on `{best}` "
                     f"(drop of {(robustness[best]-robustness[worst])*100:.0f} pts). "
                     "See `robustness_by_condition.png`.")
    else:
        lines.append("_No condition tags found in filenames — tag photos "
                     "(e.g. `_night_rain`) to unlock this analysis._")
    lines += [
        "", "## 3. Calibration",
        f"Expected Calibration Error (ECE) = **{ece:.3f}**. "
        "See `reliability_diagram.png` — points below the diagonal mean the "
        "model is over-confident.",
        "", "## 4. What Grad-CAM reveals",
        "See `gradcam.png`. Inspect whether wrong predictions attend to the "
        "sign pictogram or drift onto background/poles — background attention "
        "is the classic small-data failure mode.",
        "", "## Design note: why not a fresh k-way head?",
        "The target classes are a *subset* of GTSRB's 43, so we kept the "
        "pretrained 43-way head and used restricted-logit inference for the "
        "zero-shot baseline. A fresh k-way head would have made the zero-shot "
        "number measure an untrained classifier rather than the domain gap.",
    ]
    (out_dir / "FINDINGS.md").write_text("\n".join(lines))
    # also drop a copy at repo root for the README to reference
    (Path(MODELS).parent / "FINDINGS.md").write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()
    from config import get_device
    device = get_device()
    out_dir = OUTPUTS / ("smoke" if args.smoke_test else "")
    out_dir.mkdir(parents=True, exist_ok=True)

    model, ck, mean, std = load_finetuned(args.smoke_test)
    manifest = pd.read_csv(OUTPUTS / "manifest.csv")
    df_test = manifest[manifest.split == "test"].reset_index(drop=True)
    subset_ids = sorted(manifest["class_id"].unique().tolist())
    names = class_names_list()

    df_pred, probs = collect_predictions(model, df_test, mean, std, device)
    overall = df_pred["correct"].mean()
    print(f"test accuracy: {overall:.4f}")

    plot_confusion_matrix(df_pred["class_id"], df_pred["pred"], names,
                          out_dir / "confusion_finetuned.png", labels=subset_ids,
                          title="Fine-tuned confusion (normalized)")
    prf = per_class_prf(df_pred["class_id"], df_pred["pred"], subset_ids, names, out_dir)
    confused = top_confused_pairs(df_pred["class_id"], df_pred["pred"], names, k=5)
    worst_case_gallery(df_pred, out_dir)
    gradcam_overlays(model, ck, df_pred, mean, std, out_dir)
    robustness = robustness_by_condition(df_pred, out_dir)
    ece = reliability_diagram(probs, df_pred["class_id"], df_pred, out_dir)
    write_findings(out_dir, overall, prf, confused, robustness, ece)
    print(f"wrote analysis + FINDINGS.md to {out_dir}")


if __name__ == "__main__":
    main()
