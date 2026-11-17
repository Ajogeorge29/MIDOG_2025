"""Gate B: high-recall heatmap proposal detector (CenterNet-style FCN).

A pretrained ResNet18 trunk (strides 4/8/16) with an FPN-lite decoder predicts
a mitosis-centre heatmap at stride 4 on images resampled to 0.5 um/px. Inference
runs on whole MIDOG++ ROIs; local maxima become candidate proposals that feed
the verifier. The detector never sees subtype labels.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .common import (
    MATCH_RADIUS_UM,
    MODEL_ROOT,
    OUT_ROOT,
    WORK_ROOT,
    load_registry,
    match_points,
    open_wsi,
    read_region,
    seed_everything,
    write_json,
)

DET_MPP = 0.5
TILE = 256
STRIDE = 4
SIGMA_CELLS = 1.5
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class HeatmapDetector(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.trunk = timm.create_model(
            "resnet18.a1_in1k", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3)
        )
        channels = self.trunk.feature_info.channels()  # [64, 128, 256]
        width = 96
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.constant_(self.head[-1].bias, -2.19)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c4, c8, c16 = self.trunk(x)
        p = self.lateral[2](c16)
        p = F.interpolate(p, size=c8.shape[-2:], mode="nearest") + self.lateral[1](c8)
        p = F.interpolate(p, size=c4.shape[-2:], mode="nearest") + self.lateral[0](c4)
        return self.head(p)


def focal_heatmap_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    pos_loss = torch.log(pred) * (1 - pred) ** 2 * pos
    neg_loss = torch.log(1 - pred) * pred**2 * (1 - target) ** 4 * neg
    n_pos = pos.sum().clamp(min=1)
    return -(pos_loss.sum() + neg_loss.sum()) / n_pos


def draw_heatmap(points: np.ndarray, size: int) -> np.ndarray:
    """Gaussian centre heatmap at stride ``STRIDE`` with exact peaks of 1."""

    cells = size // STRIDE
    heat = np.zeros((cells, cells), dtype=np.float32)
    if len(points) == 0:
        return heat
    yy, xx = np.mgrid[0:cells, 0:cells]
    for px, py in points:
        cx, cy = px / STRIDE - 0.5, py / STRIDE - 0.5
        ix, iy = int(round(cx)), int(round(cy))
        if not (0 <= ix < cells and 0 <= iy < cells):
            continue
        g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * SIGMA_CELLS**2))
        heat = np.maximum(heat, g.astype(np.float32))
        heat[iy, ix] = 1.0
    return heat


class TileDataset(Dataset):
    """Random 128 um tiles: 50% around mitoses, 20% imposters, 30% uniform."""

    def __init__(self, objects: pd.DataFrame, images: pd.DataFrame, length: int, seed: int,
                 augment: bool = True) -> None:
        self.objects = objects
        self.images = images.set_index("file_name")
        self.files = list(self.images.index)
        self.mitoses = objects[objects["is_mitosis"] == 1][["file_name", "x", "y"]].to_numpy()
        self.imposters = objects[objects["is_mitosis"] == 0][["file_name", "x", "y"]].to_numpy()
        self.by_file = {
            f: g[["x", "y"]].to_numpy(float)
            for f, g in objects[objects["is_mitosis"] == 1].groupby("file_name")
        }
        self.length = length
        self.seed = seed
        self.augment = augment

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + index)
        mode = rng.random()
        if mode < 0.5:
            f, x, y = self.mitoses[rng.integers(len(self.mitoses))]
        elif mode < 0.7:
            f, x, y = self.imposters[rng.integers(len(self.imposters))]
        else:
            f = self.files[rng.integers(len(self.files))]
            meta = self.images.loc[f]
            x, y = rng.uniform(0, meta["width"]), rng.uniform(0, meta["height"])
        mpp = float(self.images.loc[f, "mpp"])
        native = int(round(TILE * DET_MPP / mpp))
        jitter = native * 0.35
        x0 = int(round(float(x) + rng.uniform(-jitter, jitter))) - native // 2
        y0 = int(round(float(y) + rng.uniform(-jitter, jitter))) - native // 2
        region = read_region(f, x0, y0, native, native)
        tile = np.asarray(Image.fromarray(region).resize((TILE, TILE), Image.Resampling.BILINEAR))
        pts = self.by_file.get(f, np.zeros((0, 2)))
        pts = (pts - np.array([x0, y0])) * (TILE / native)
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < TILE) & (pts[:, 1] >= 0) & (pts[:, 1] < TILE)]
        image = tile.astype(np.float32) / 255.0
        if self.augment:
            k = int(rng.integers(4))
            image = np.rot90(image, k)
            for _ in range(k):  # rotate points 90 deg counter-clockwise
                pts = np.stack([pts[:, 1], TILE - pts[:, 0]], axis=1) if len(pts) else pts
            if rng.random() < 0.5:
                image = image[:, ::-1]
                pts = np.stack([TILE - pts[:, 0], pts[:, 1]], axis=1) if len(pts) else pts
            image = stain_jitter(image, rng)
        heat = draw_heatmap(pts, TILE)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return tensor, torch.from_numpy(heat)[None]


def stain_jitter(image: np.ndarray, rng: np.random.Generator, strength: float = 0.05) -> np.ndarray:
    """Bounded optical-density (HED-like) perturbation plus brightness jitter."""

    od = -np.log(np.clip(image, 1 / 255, 1))
    alpha = rng.uniform(1 - strength, 1 + strength, size=3).astype(np.float32)
    beta = rng.uniform(-strength, strength, size=3).astype(np.float32) * 0.2
    od = od * alpha + beta
    out = np.exp(-od) * rng.uniform(0.95, 1.05)
    return np.clip(out, 0, 1).astype(np.float32)


def normalise(batch: torch.Tensor) -> torch.Tensor:
    return (batch - MEAN) / STD


def train(steps: int, batch_size: int, seed: int, workers: int, threads: int) -> dict:
    seed_everything(seed)
    torch.set_num_threads(threads)
    objects, images = load_registry()
    train_images = images[images["partition"] == "train"]
    train_objects = objects[objects["partition"] == "train"]
    dataset = TileDataset(train_objects, train_images, steps * batch_size, seed)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers,
                        persistent_workers=workers > 0, prefetch_factor=4 if workers else None)
    model = HeatmapDetector().to(memory_format=torch.channels_last)
    backbone = list(model.trunk.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("trunk.")]
    optim = torch.optim.AdamW([{"params": backbone, "lr": 4e-4}, {"params": rest, "lr": 1.5e-3}],
                              weight_decay=1e-4)
    base = [g["lr"] for g in optim.param_groups]
    warm = 100
    history = []
    started = time.perf_counter()
    model.train()
    for step, (x, y) in enumerate(loader):
        scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
        for group, lr in zip(optim.param_groups, base, strict=True):
            group["lr"] = lr * scale
        x = normalise(x).contiguous(memory_format=torch.channels_last)
        loss = focal_heatmap_loss(model(x), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        history.append(float(loss))
        if step % 50 == 0 or step == steps - 1:
            elapsed = time.perf_counter() - started
            print(f"step {step}/{steps} loss {np.mean(history[-50:]):.4f} "
                  f"{elapsed / (step + 1):.2f}s/step", flush=True)
    torch.save(model.state_dict(), MODEL_ROOT / "detector_r18_heatmap.pt")
    return {"steps": steps, "batch_size": batch_size, "train_minutes": (time.perf_counter() - started) / 60,
            "final_loss": float(np.mean(history[-100:])), "loss_curve": history[::10]}


@torch.inference_mode()
def predict_image(model: nn.Module, file_name: str, mpp: float, min_score: float = 0.03,
                  nms_cells: int = 5) -> pd.DataFrame:
    array = open_wsi(file_name)[..., :3]
    h, w = array.shape[:2]
    s = mpp / DET_MPP
    new_w, new_h = int(round(w * s)), int(round(h * s))
    resized = np.asarray(Image.fromarray(np.ascontiguousarray(array)).resize((new_w, new_h), Image.Resampling.BILINEAR))
    pad_w, pad_h = (-new_w) % 32, (-new_h) % 32
    x = torch.from_numpy(resized).permute(2, 0, 1).float()[None] / 255.0
    x = F.pad(x, (0, pad_w, 0, pad_h), value=1.0)
    x = normalise(x).contiguous(memory_format=torch.channels_last)
    heat = torch.sigmoid(model(x))[0, 0]
    peaks = heat == F.max_pool2d(heat[None, None], nms_cells, stride=1, padding=nms_cells // 2)[0, 0]
    keep = peaks & (heat >= min_score)
    iy, ix = torch.nonzero(keep, as_tuple=True)
    scores = heat[iy, ix].numpy()
    px = ((ix.numpy() + 0.5) * STRIDE) / s
    py = ((iy.numpy() + 0.5) * STRIDE) / s
    inside = (px < w) & (py < h)
    return pd.DataFrame({"file_name": file_name, "x": px[inside], "y": py[inside],
                         "score": scores[inside]})


def infer_all(threads: int) -> pd.DataFrame:
    torch.set_num_threads(threads)
    objects, images = load_registry()
    model = HeatmapDetector(pretrained=False)
    model.load_state_dict(torch.load(MODEL_ROOT / "detector_r18_heatmap.pt", map_location="cpu"))
    model = model.eval().to(memory_format=torch.channels_last)
    order = images.sort_values(["partition", "file_name"])
    frames = []
    started = time.perf_counter()
    for i, row in enumerate(order.itertuples()):
        frame = predict_image(model, row.file_name, row.mpp)
        frame["partition"] = row.partition
        frames.append(frame)
        if i % 25 == 0:
            print(f"infer {i}/{len(order)} {row.file_name} n={len(frame)} "
                  f"{(time.perf_counter() - started) / (i + 1):.1f}s/img", flush=True)
    proposals = pd.concat(frames, ignore_index=True)
    proposals.to_pickle(WORK_ROOT / "proposals.pkl")
    return proposals


def detection_metrics(proposals: pd.DataFrame, objects: pd.DataFrame, images: pd.DataFrame,
                      threshold: float) -> dict:
    """Image-pooled TP/FP/FN at a score threshold with MIDOG 7.5 um matching."""

    tp = fp = fn = 0
    mpp = images.set_index("file_name")["mpp"]
    for f in images["file_name"]:
        p = proposals[(proposals["file_name"] == f) & (proposals["score"] >= threshold)]
        g = objects[(objects["file_name"] == f) & (objects["is_mitosis"] == 1)]
        pm, gm = match_points(p[["x", "y"]].to_numpy(), p["score"].to_numpy(),
                              g[["x", "y"]].to_numpy(), MATCH_RADIUS_UM / mpp[f])
        tp += int((pm >= 0).sum())
        fp += int((pm < 0).sum())
        fn += int((gm < 0).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "precision": precision,
            "recall": recall, "f1": f1}


def evaluate(proposals: pd.DataFrame) -> dict:
    objects, images = load_registry()
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    val_img = images[images["partition"] == "validation"]
    sweep = [detection_metrics(proposals, objects, val_img, t) for t in thresholds]
    best = max(sweep, key=lambda r: r["f1"])
    high_recall = [r for r in sweep if r["recall"] >= 0.95]
    proposal_threshold = max((r["threshold"] for r in high_recall), default=0.05)
    result = {"validation_sweep": sweep, "f1_threshold": best["threshold"],
              "proposal_threshold": proposal_threshold, "by_partition": {}}
    for part in ("train", "validation", "calibration", "test"):
        part_img = images[images["partition"] == part]
        result["by_partition"][part] = {
            "at_f1_threshold": detection_metrics(proposals, objects, part_img, best["threshold"]),
            "at_proposal_threshold": detection_metrics(proposals, objects, part_img, proposal_threshold),
            "floor_0.03": detection_metrics(proposals, objects, part_img, 0.03),
        }
    test_img = images[images["partition"] == "test"]
    result["test_by_tumor"] = {
        tumor: detection_metrics(proposals, objects, g, best["threshold"])
        for tumor, g in test_img.groupby("tumor_type")
    }
    write_json(OUT_ROOT / "gateB_detector_metrics.json", result)
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args(argv)
    if not args.skip_train:
        info = train(args.steps, args.batch_size, args.seed, args.workers, args.threads)
        write_json(OUT_ROOT / "gateB_detector_training.json", info)
    proposals = infer_all(args.threads)
    result = evaluate(proposals)
    print({k: v for k, v in result.items() if k != "validation_sweep"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
