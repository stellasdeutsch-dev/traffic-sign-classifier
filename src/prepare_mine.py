"""Build a manifest of the user's photos with a LEAKAGE-SAFE grouped split.

The cardinal rule: all photos of the SAME physical sign must land in the SAME
split. Otherwise the model memorizes that specific sign and the test number is
fiction. We group by physical-sign instance and stratify by class as far as the
grouping allows, then assert disjointness.

Expected layout:
    data/mine/<class_folder>/<instance_id>/<photo>_<tags...>.jpg

Usage: python -m src.prepare_mine
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from config import CLASS_MAP_PATH, DATA_MINE, OUTPUTS, SEED
from src.gtsrb_classes import class_name

IMG_EXTS = {".jpg", ".jpeg", ".png", ".ppm", ".bmp"}
KNOWN_TAGS = {
    "lighting": {"day", "dusk", "night"},
    "weather": {"clear", "rain", "glare", "snow"},
    "occlusion": {"clean", "occluded"},
}


def load_class_map(path: Path = CLASS_MAP_PATH) -> dict[str, int]:
    with open(path) as f:
        return {str(k): int(v) for k, v in yaml.safe_load(f).items()}


def parse_filename(stem: str) -> list[str]:
    """Extract recognised condition tags from a filename stem (order-free)."""
    tokens = {t.lower() for t in stem.replace("-", "_").split("_")}
    all_known = set().union(*KNOWN_TAGS.values())
    return sorted(tokens & all_known)


def scan_mine(data_mine: Path, class_map: dict[str, int]) -> pd.DataFrame:
    rows = []
    folders = [d for d in sorted(data_mine.iterdir()) if d.is_dir()] \
        if data_mine.exists() else []
    unmapped = [d.name for d in folders if d.name not in class_map]
    if unmapped:
        raise ValueError(
            f"These data/mine/ folders are not in {CLASS_MAP_PATH.name}: "
            f"{unmapped}. Add them to the class map first.")

    for folder in folders:
        cid = class_map[folder.name]
        instance_dirs = [d for d in sorted(folder.iterdir()) if d.is_dir()]
        # Allow flat folders too (treat each photo as its own instance only if
        # no instance subfolders exist — but warn, since that disables grouping).
        if not instance_dirs:
            photos = [p for p in sorted(folder.iterdir())
                      if p.suffix.lower() in IMG_EXTS]
            for p in photos:
                rows.append(_row(p, folder.name, cid, instance_id=p.stem))
            continue
        for inst in instance_dirs:
            for p in sorted(inst.iterdir()):
                if p.suffix.lower() in IMG_EXTS:
                    rows.append(_row(p, folder.name, cid, instance_id=inst.name))

    if not rows:
        raise ValueError(
            f"No images found under {data_mine}. Add photos as "
            f"data/mine/<class>/<instance>/<photo>.jpg, then rerun.")
    return pd.DataFrame(rows)


def _row(path: Path, folder: str, cid: int, instance_id: str) -> dict:
    tags = parse_filename(path.stem)
    return {
        "filepath": str(path),
        "class_folder": folder,
        "class_id": cid,
        "class_name": class_name(cid),
        "instance_id": f"{folder}/{instance_id}",
        "tags": tags,
        "tags_str": ",".join(tags) if tags else "untagged",
    }


def grouped_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """60/20/20 split, grouped by instance_id and class-stratified.

    Uses StratifiedGroupKFold (the only sklearn splitter that is both group-safe
    and stratified). Stage 1 peels off 20% as test; stage 2 peels 25% of the
    remaining 80% as val (0.8 * 0.25 = 0.20 overall).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df = df.reset_index(drop=True).copy()
    X = np.zeros(len(df))
    y = df["class_id"].to_numpy()
    groups = df["instance_id"].to_numpy()

    n_groups = df["instance_id"].nunique()
    if n_groups < 3:
        raise ValueError(
            f"Need >=3 physical-sign instances to make 3 splits; found {n_groups}. "
            "Collect more distinct signs (more instance subfolders).")

    sgkf1 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    trainval_idx, test_idx = next(sgkf1.split(X, y, groups))

    sub = df.iloc[trainval_idx].reset_index(drop=True)
    sgkf2 = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
    tr_local, val_local = next(
        sgkf2.split(np.zeros(len(sub)), sub["class_id"], sub["instance_id"]))

    df["split"] = "?"
    df.loc[test_idx, "split"] = "test"
    df.loc[trainval_idx[tr_local], "split"] = "train"
    df.loc[trainval_idx[val_local], "split"] = "val"
    return df


def verify_no_leakage(df: pd.DataFrame) -> None:
    sets = {s: set(df[df.split == s].instance_id) for s in ("train", "val", "test")}
    assert sets["train"].isdisjoint(sets["val"]), "instance leak train<->val"
    assert sets["train"].isdisjoint(sets["test"]), "instance leak train<->test"
    assert sets["val"].isdisjoint(sets["test"]), "instance leak val<->test"
    assert df["filepath"].is_unique, "duplicate filepath in manifest"
    print("[leakage check] PASSED — no physical-sign instance spans two splits.")


def summarize(df: pd.DataFrame) -> None:
    print(f"\nImages: {len(df)} | classes: {df['class_id'].nunique()} | "
          f"instances: {df['instance_id'].nunique()}")
    print("\nImages per class per split:")
    print(pd.crosstab(df["class_name"], df["split"]).to_string())
    print("\nInstances per split:")
    print(df.groupby("split")["instance_id"].nunique().to_string())
    print("\nCondition-tag counts:")
    print(df["tags_str"].value_counts().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-mine", default=str(DATA_MINE))
    args = ap.parse_args()
    class_map = load_class_map()
    df = scan_mine(Path(args.data_mine), class_map)
    df = grouped_split(df)
    verify_no_leakage(df)
    summarize(df)
    out = OUTPUTS / "manifest.csv"
    df.to_csv(out, index=False)
    print(f"\nsaved manifest -> {out}")


if __name__ == "__main__":
    main()
