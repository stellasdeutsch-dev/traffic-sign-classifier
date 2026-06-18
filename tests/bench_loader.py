"""One-off: measure dataloader throughput to find the augmentation bottleneck."""
import time
import timm
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import GTSRB
from config import DATA_PUBLIC
from src.dataset import build_transforms


def bench(tf, workers, label, n_batches=20):
    ds = GTSRB(root=str(DATA_PUBLIC), split="train", transform=tf, download=False)
    ds = Subset(ds, list(range(64 * n_batches)))
    dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers,
                    persistent_workers=workers > 0)
    it = iter(dl)
    next(it)
    t0, c = time.time(), 0
    for b in it:
        c += b[0].size(0)
    print(f"{label:34s} workers={workers}  {c/(time.time()-t0):6.0f} img/s")


def main():
    m = timm.create_model("resnet18", pretrained=False)
    dc = timm.data.resolve_model_data_config(m)
    mean, std = dc["mean"], dc["std"]
    full = build_transforms(64, mean, std, train=True)
    for w in (0, 4, 8):
        bench(full, w, "full aug")


if __name__ == "__main__":
    main()
