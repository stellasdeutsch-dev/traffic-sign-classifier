"""Interactive demo: upload a traffic-sign photo -> top predictions + Grad-CAM.

Loads the fine-tuned model if present, else falls back to the GTSRB-pretrained
model so the demo works the moment pretraining finishes (before you add photos).

Usage: python app.py    then open the printed local URL.
"""
from __future__ import annotations

import numpy as np
import torch
import gradio as gr
from PIL import Image

from config import CFG, MODELS
from src.dataset import build_transforms
from src.gtsrb_classes import class_name, class_names_list
from src.model import build_model, get_gradcam_target_layer


def _load_model():
    for name in ("finetuned_mine.pt", "pretrained_gtsrb.pt"):
        path = MODELS / name
        if path.exists():
            ck = torch.load(path, map_location="cpu")
            model = build_model(ck["backbone"], ck["num_classes"], pretrained=False)
            model.load_state_dict(ck["model_state"]); model.eval()
            mean = tuple(ck["data_config"]["mean"]); std = tuple(ck["data_config"]["std"])
            subset = ck.get("subset_ids")  # restrict labels if fine-tuned
            return model, ck, mean, std, subset, name
    raise FileNotFoundError("No checkpoint found. Run `python -m src.train` first.")


MODEL, CK, MEAN, STD, SUBSET, SRC = _load_model()
TF = build_transforms(CFG.img_size, MEAN, STD, train=False)
TARGET_LAYERS = get_gradcam_target_layer(MODEL, CK["backbone"])
INV_MEAN = torch.tensor(MEAN).view(3, 1, 1)
INV_STD = torch.tensor(STD).view(3, 1, 1)


def predict(image: Image.Image):
    if image is None:
        return {}, None
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    x = TF(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        logits = MODEL(x)
        if SUBSET:  # mask to the classes the model was fine-tuned on
            mask = torch.full((logits.shape[1],), float("-inf"))
            mask[torch.tensor(SUBSET)] = 0.0
            logits = logits + mask
        probs = torch.softmax(logits, dim=1)[0].numpy()

    ids = SUBSET if SUBSET else list(range(len(probs)))
    label_conf = {class_name(i): float(probs[i]) for i in ids}
    top = dict(sorted(label_conf.items(), key=lambda kv: kv[1], reverse=True)[:5])

    cam = GradCAM(model=MODEL, target_layers=TARGET_LAYERS)
    grayscale = cam(input_tensor=x,
                    targets=[ClassifierOutputTarget(int(probs.argmax()))])[0]
    rgb = (x[0] * INV_STD + INV_MEAN).clamp(0, 1).permute(1, 2, 0).numpy()
    overlay = show_cam_on_image(rgb, grayscale, use_rgb=True)
    return top, Image.fromarray(overlay).resize((256, 256), Image.NEAREST)


with gr.Blocks(title="Traffic Sign Classifier") as demo:
    gr.Markdown(f"# 🚦 Traffic Sign Classifier\n"
                f"Transfer-learned on GTSRB, fine-tuned on real photos. "
                f"_Active model: `{SRC}`._")
    with gr.Row():
        inp = gr.Image(type="pil", label="Upload a traffic-sign photo")
        with gr.Column():
            out_label = gr.Label(num_top_classes=5, label="Prediction")
            out_cam = gr.Image(label="Grad-CAM (where the model looks)")
    inp.change(predict, inputs=inp, outputs=[out_label, out_cam])
    gr.Markdown("Grad-CAM highlights the pixels driving the prediction — a sanity "
                "check that the model attends to the sign, not the background.")


if __name__ == "__main__":
    demo.launch()
