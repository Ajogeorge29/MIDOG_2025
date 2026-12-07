"""Gate B at GPU scale: full-resolution heatmap proposal detector, 5-fold out-of-fold.

Differences from the laptop-scale detector (``detector.py``):

* native resolution (0.25 um/px) instead of 0.5 um/px, 512 px (128 um) tiles;
* ImageNet-22k ConvNeXt-Small trunk with a four-level FPN decoder (stride-4 heatmap);
* bf16 autocast, channels-last, EMA weights, domain-balanced anchor sampling, scale jitter;
* the development ROIs (train + validation + calibration partitions of the frozen split)
  are divided into five ROI-grouped folds. Every development ROI receives proposals from
  the fold model that never saw it, so stage-2 training candidates carry realistic,
  out-of-sample detector scores. Test ROIs receive the heatmap average of all five fold
  models with flip test-time augmentation.

The output contract is unchanged: ``WORK_ROOT/proposals.pkl`` (file_name, x, y, score,
partition) and ``OUT_ROOT/gateB_detector_metrics.json`` via ``detector.evaluate``.
"""

from __future__ import annotations

import argparse
import hashlib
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
    SPLIT_DIR,
    WORK_ROOT,
    load_registry,
    open_wsi,
    read_region,
    seed_everything,
    write_json,
)
from .detector import focal_heatmap_loss, stain_jitter

DET_MPP = 0.25
TILE = 512
STRIDE = 4
SIGMA_CELLS = 2.0
N_FOLDS = 5
DEV_PARTITIONS = ("train", "validation", "calibration")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
FOLD_FILE = SPLIT_DIR / "mitoguard_gpu_dev_folds_v1.csv"


# ----------------------------------------------------------------------------- folds
def dev_folds(images: pd.DataFrame, seed: int = 2025) -> pd.DataFrame:
    """Deterministic ROI-level 5-fold assignment of development images, stratified by
    tumour x scanner. Test-partition images get fold -1."""

    images = images.copy()
    images["fold"] = -1
    dev = images[images["partition"].isin(DEV_PARTITIONS)].copy()
    dev["stratum"] = dev["tumor_type"] + "|" + dev["scanner"]
    offset = 0
    for stratum, subset in sorted(dev.groupby("stratum"), key=lambda kv: kv[0]):
        files = sorted(subset["file_name"],
                       key=lambda f: hashlib.sha256(f"{seed}|fold|{stratum}|{f}".encode()).hexdigest())
        for i, f in enumerate(files):
            images.loc[images["file_name"] == f, "fold"] = (i + offset) % N_FOLDS
        offset += len(files)  # rotate start so small strata do not all land in fold 0
    return images


def load_folds() -> pd.DataFrame:
    _, images = load_registry()
    folds = dev_folds(images)
    if FOLD_FILE.exists():
        frozen = pd.read_csv(FOLD_FILE)
        merged = folds.merge(frozen[["file_name", "fold"]], on="file_name", suffixes=("", "_frozen"))
        if not (merged["fold"] == merged["fold_frozen"]).all():
            raise RuntimeError(f"Fold assignment differs from frozen {FOLD_FILE}")
    else:
        folds[["file_name", "partition", "tumor_type", "scanner", "fold"]].to_csv(FOLD_FILE, index=False)
    return folds


# ----------------------------------------------------------------------------- model
class FPNHeatmapDetector(nn.Module):
    def __init__(self, trunk: str = "convnext_small.fb_in22k_ft_in1k", width: int = 128,
                 pretrained: bool = True) -> None:
        super().__init__()
        import timm

        self.trunk = timm.create_model(trunk, pretrained=pretrained, features_only=True,
                                       out_indices=(0, 1, 2, 3))
        channels = self.trunk.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.smooth = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.GELU())
            for _ in channels[:-1]
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.GELU(),
            nn.Conv2d(width, 1, 1),
        )
        nn.init.constant_(self.head[-1].bias, -2.19)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.trunk(x)
        p = self.lateral[-1](feats[-1])
        for level in range(len(feats) - 2, -1, -1):
            p = F.interpolate(p, size=feats[level].shape[-2:], mode="nearest") + self.lateral[level](feats[level])
            p = self.smooth[level](p)
        return self.head(p)


def draw_heatmap(points: np.ndarray, size: int, sigma: float = SIGMA_CELLS) -> np.ndarray:
    """Gaussian centre heatmap at stride ``STRIDE`` with an exact peak of 1 per object."""

    cells = size // STRIDE
    heat = np.zeros((cells, cells), dtype=np.float32)
    if len(points) == 0:
        return heat
    radius = int(math.ceil(3 * sigma))
    for px, py in points:
        ix, iy = int(round(px / STRIDE - 0.5)), int(round(py / STRIDE - 0.5))
        if not (0 <= ix < cells and 0 <= iy < cells):
            continue
        x0, x1 = max(0, ix - radius), min(cells, ix + radius + 1)
        y0, y1 = max(0, iy - radius), min(cells, iy + radius + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sigma**2)).astype(np.float32)
        heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], g)
        heat[iy, ix] = 1.0
    return heat


# ----------------------------------------------------------------------------- data
class BalancedTiles(Dataset):
    """Random 128 um tiles at DET_MPP: 50% around mitoses, 20% around imposters, 30% uniform.

    Mitosis/imposter anchors are drawn with weight 1/sqrt(n_tumour) so each tumour's share
    is proportional to sqrt(its object count) (canine lymphoma would otherwise dominate)."""

    def __init__(self, objects: pd.DataFrame, images: pd.DataFrame, length: int, seed: int) -> None:
        self.images = images.set_index("file_name")
        self.files = list(self.images.index)
        self.length, self.seed = length, seed
        self.by_file = {f: g[["x", "y"]].to_numpy(float)
                        for f, g in objects[objects["is_mitosis"] == 1].groupby("file_name")}
        self.anchor = {}
        for flag, key in ((1, "mitosis"), (0, "imposter")):
            sub = objects[objects["is_mitosis"] == flag]
            counts = sub["tumor_type"].map(sub["tumor_type"].value_counts())
            w = 1.0 / np.sqrt(counts.to_numpy(float))
            self.anchor[key] = (sub[["file_name", "x", "y"]].to_numpy(), np.cumsum(w / w.sum()))

    def __len__(self) -> int:
        return self.length

    def _pick(self, key: str, rng: np.random.Generator):
        rows, cdf = self.anchor[key]
        return rows[min(int(np.searchsorted(cdf, rng.random())), len(rows) - 1)]

    def __getitem__(self, index: int):
        rng = np.random.default_rng(self.seed * 1_000_003 + index)
        mode = rng.random()
        if mode < 0.5:
            f, x, y = self._pick("mitosis", rng)
        elif mode < 0.7:
            f, x, y = self._pick("imposter", rng)
        else:
            f = self.files[rng.integers(len(self.files))]
            meta = self.images.loc[f]
            x, y = rng.uniform(0, meta["width"]), rng.uniform(0, meta["height"])
        mpp = float(self.images.loc[f, "mpp"])
        native = int(round(TILE * DET_MPP / mpp * rng.uniform(0.9, 1.1)))  # scale jitter +-10%
        jitter = native * 0.4
        x0 = int(round(float(x) + rng.uniform(-jitter, jitter))) - native // 2
        y0 = int(round(float(y) + rng.uniform(-jitter, jitter))) - native // 2
        region = read_region(f, x0, y0, native, native)
        tile = np.asarray(Image.fromarray(region).resize((TILE, TILE), Image.Resampling.BILINEAR))
        pts = self.by_file.get(f, np.zeros((0, 2)))
        pts = (pts - np.array([x0, y0])) * (TILE / native)
        pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] < TILE) & (pts[:, 1] >= 0) & (pts[:, 1] < TILE)]
        image = tile.astype(np.float32) / 255.0
        k = int(rng.integers(4))
        image = np.rot90(image, k)
        for _ in range(k):  # np.rot90 (counter-clockwise) convention for points
            pts = np.stack([pts[:, 1], TILE - pts[:, 0]], axis=1) if len(pts) else pts
        if rng.random() < 0.5:
            image = image[:, ::-1]
            pts = np.stack([TILE - pts[:, 0], pts[:, 1]], axis=1) if len(pts) else pts
        image = stain_jitter(np.ascontiguousarray(image), rng, strength=0.08)
        if rng.random() < 0.3:  # mild contrast jitter
            mean = image.mean()
            image = np.clip((image - mean) * rng.uniform(0.85, 1.15) + mean, 0, 1)
        heat = draw_heatmap(pts, TILE)
        tensor = torch.from_numpy(np.ascontiguousarray(image.transpose(2, 0, 1)))
        return tensor, torch.from_numpy(heat)[None]


# ----------------------------------------------------------------------------- train
def _normalise(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def model_path(fold: int, trunk: str):
    return MODEL_ROOT / f"detector_gpu_{trunk.split('.')[0]}_fold{fold}.pt"


def train_fold(fold: int, folds: pd.DataFrame, objects: pd.DataFrame, args) -> dict:
    seed_everything(args.seed + fold)
    device = torch.device("cuda")
    train_images = folds[(folds["fold"] >= 0) & (folds["fold"] != fold)]
    train_objects = objects[objects["file_name"].isin(train_images["file_name"])]
    dataset = BalancedTiles(train_objects, train_images, args.steps * args.batch, args.seed + 97 * fold)
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=args.workers, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4, drop_last=True)
    model = FPNHeatmapDetector(args.trunk).to(device).to(memory_format=torch.channels_last)
    trunk_params = list(model.trunk.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("trunk.")]
    optim = torch.optim.AdamW([{"params": trunk_params, "lr": args.lr_trunk},
                               {"params": rest, "lr": args.lr_head}], weight_decay=0.05)
    base = [g["lr"] for g in optim.param_groups]
    from timm.utils import ModelEmaV3

    ema = ModelEmaV3(model, decay=0.999)
    warm = 500
    history = []
    started = time.perf_counter()
    model.train()
    for step, (x, y) in enumerate(loader):
        scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm)))
        for group, lr in zip(optim.param_groups, base, strict=True):
            group["lr"] = lr * scale
        x = _normalise(x.to(device, non_blocking=True)).contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = focal_heatmap_loss(logits.float(), y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optim.step()
        ema.update(model, step=step)
        history.append(float(loss))
        if step % 100 == 0 or step == args.steps - 1:
            elapsed = time.perf_counter() - started
            print(f"fold {fold} step {step}/{args.steps} loss {np.mean(history[-100:]):.4f} "
                  f"{args.batch * (step + 1) / elapsed:.1f} tiles/s "
                  f"mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    torch.save(ema.module.state_dict(), model_path(fold, args.trunk))
    return {"fold": fold, "steps": args.steps, "batch": args.batch, "train_images": len(train_images),
            "train_minutes": (time.perf_counter() - started) / 60,
            "final_loss": float(np.mean(history[-500:])), "loss_curve": history[::50]}


# ----------------------------------------------------------------------------- infer
def load_model(fold: int, trunk: str, device) -> nn.Module:
    model = FPNHeatmapDetector(trunk, pretrained=False)
    model.load_state_dict(torch.load(model_path(fold, trunk), map_location="cpu"))
    return model.eval().to(device).to(memory_format=torch.channels_last)


@torch.inference_mode()
def roi_heatmap(models: list[nn.Module], file_name: str, mpp: float, tta: bool,
                tile: int = 1536, overlap: int = 128) -> tuple[torch.Tensor, float]:
    """Average stride-4 heatmap of ``models`` over the ROI resampled to DET_MPP."""

    device = next(models[0].parameters()).device
    array = np.ascontiguousarray(open_wsi(file_name)[..., :3])
    h, w = array.shape[:2]
    s = mpp / DET_MPP
    img = torch.from_numpy(array).to(device).permute(2, 0, 1)[None].float() / 255.0
    new_h, new_w = int(round(h * s)), int(round(w * s))
    if (new_h, new_w) != (h, w):
        img = F.interpolate(img, size=(new_h, new_w), mode="bilinear", align_corners=False,
                            antialias=s < 1)
    img = _normalise(img)
    pad_h, pad_w = (-new_h) % 32, (-new_w) % 32
    img = F.pad(img, (0, pad_w, 0, pad_h), mode="replicate")
    H, W = img.shape[-2:]
    acc = torch.zeros((H // STRIDE, W // STRIDE), device=device)
    cnt = torch.zeros_like(acc)
    step = tile - overlap
    ys = list(range(0, max(1, H - overlap), step))
    xs = list(range(0, max(1, W - overlap), step))
    flips = [(), (-1,), (-2,), (-2, -1)] if tta else [()]
    for y0 in ys:
        for x0 in xs:
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            y0a, x0a = max(0, y1 - tile), max(0, x1 - tile)
            patch = img[:, :, y0a:y1, x0a:x1].contiguous(memory_format=torch.channels_last)
            heat = torch.zeros(((y1 - y0a) // STRIDE, (x1 - x0a) // STRIDE), device=device)
            for model in models:
                for dims in flips:
                    inp = torch.flip(patch, dims) if dims else patch
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        out = torch.sigmoid(model(inp).float())[0, 0]
                    heat += torch.flip(out, [d + 2 for d in dims]) if dims else out
            heat /= len(models) * len(flips)
            # Down-weight tile borders so overlapping regions favour central predictions.
            wy = torch.ones(heat.shape[0], device=device)
            wx = torch.ones(heat.shape[1], device=device)
            m = overlap // STRIDE // 2
            if m > 0:
                ramp = torch.linspace(0.05, 1.0, m, device=device)
                if y0a > 0:
                    wy[:m] = ramp
                if y1 < H:
                    wy[-m:] = ramp.flip(0)
                if x0a > 0:
                    wx[:m] = ramp
                if x1 < W:
                    wx[-m:] = ramp.flip(0)
            weight = wy[:, None] * wx[None, :]
            sy, sx = y0a // STRIDE, x0a // STRIDE
            acc[sy:sy + heat.shape[0], sx:sx + heat.shape[1]] += heat * weight
            cnt[sy:sy + heat.shape[0], sx:sx + heat.shape[1]] += weight
    heat = acc / cnt.clamp(min=1e-6)
    return heat[: int(math.ceil(new_h / STRIDE)), : int(math.ceil(new_w / STRIDE))], s


def heatmap_peaks(heat: torch.Tensor, s: float, width: int, height: int, min_score: float = 0.02,
                  kernel: int = 7) -> pd.DataFrame:
    peaks = heat == F.max_pool2d(heat[None, None], kernel, stride=1, padding=kernel // 2)[0, 0]
    keep = peaks & (heat >= min_score)
    iy, ix = torch.nonzero(keep, as_tuple=True)
    scores = heat[iy, ix].float().cpu().numpy()
    px = ((ix.cpu().numpy() + 0.5) * STRIDE) / s
    py = ((iy.cpu().numpy() + 0.5) * STRIDE) / s
    inside = (px < width) & (py < height)
    return pd.DataFrame({"x": px[inside], "y": py[inside], "score": scores[inside]})


def point_nms(frame: pd.DataFrame, radius_px: float) -> pd.DataFrame:
    """Greedy score-ordered suppression of peaks closer than ``radius_px``."""

    if radius_px <= 0 or len(frame) < 2:
        return frame
    from scipy.spatial import cKDTree

    order = np.argsort(-frame["score"].to_numpy(), kind="stable")
    xy = frame[["x", "y"]].to_numpy()[order]
    tree = cKDTree(xy)
    removed = np.zeros(len(xy), bool)
    for i in range(len(xy)):
        if removed[i]:
            continue
        for j in tree.query_ball_point(xy[i], r=radius_px):
            if j > i:
                removed[j] = True
    return frame.iloc[order[~removed]].sort_index()


def infer(folds: pd.DataFrame, args) -> pd.DataFrame:
    device = torch.device("cuda")
    frames = []
    started = time.perf_counter()
    done = 0
    for fold in range(N_FOLDS):
        model = load_model(fold, args.trunk, device)
        rows = folds[folds["fold"] == fold]
        for row in rows.itertuples():
            heat, s = roi_heatmap([model], row.file_name, row.mpp, args.tta)
            frame = heatmap_peaks(heat, s, row.width, row.height)
            frame["file_name"], frame["partition"], frame["fold"] = row.file_name, row.partition, fold
            frames.append(frame)
            done += 1
            if done % 25 == 0:
                print(f"OOF infer {done} ROIs {(time.perf_counter() - started) / done:.2f}s/ROI", flush=True)
        del model
        torch.cuda.empty_cache()
    models = [load_model(fold, args.trunk, device) for fold in range(N_FOLDS)]
    for row in folds[folds["fold"] < 0].itertuples():
        heat, s = roi_heatmap(models, row.file_name, row.mpp, args.tta)
        frame = heatmap_peaks(heat, s, row.width, row.height)
        frame["file_name"], frame["partition"], frame["fold"] = row.file_name, row.partition, -1
        frames.append(frame)
        done += 1
        if done % 25 == 0:
            print(f"infer {done} ROIs {(time.perf_counter() - started) / done:.2f}s/ROI", flush=True)
    raw = pd.concat(frames, ignore_index=True)
    raw.to_pickle(WORK_ROOT / "proposals_raw_peaks.pkl")
    return raw


def choose_nms(raw: pd.DataFrame, folds: pd.DataFrame) -> tuple[float, dict]:
    """Pick the point-NMS radius (um) that maximises validation detection F1."""

    from .detector import detection_metrics

    objects, images = load_registry()
    val = images[images["partition"] == "validation"]
    mpp = images.set_index("file_name")["mpp"]
    table = {}
    for radius_um in (0.0, 3.0, 5.0, MATCH_RADIUS_UM):
        frames = [point_nms(g, radius_um / float(mpp[f])) for f, g in raw[raw["partition"] == "validation"].groupby("file_name")]
        prop = pd.concat(frames, ignore_index=True)
        best = max((detection_metrics(prop, objects, val, t) for t in np.round(np.arange(0.1, 0.91, 0.05), 2)),
                   key=lambda r: r["f1"])
        table[radius_um] = best
        print(f"NMS {radius_um} um: val best F1 {best['f1']:.4f} at {best['threshold']}", flush=True)
    radius = max(table, key=lambda k: table[k]["f1"])
    return radius, {str(k): v for k, v in table.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trunk", default="convnext_small.fb_in22k_ft_in1k")
    parser.add_argument("--steps", type=int, default=7000)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--lr-trunk", type=float, default=2e-4)
    parser.add_argument("--lr-head", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--no-tta", dest="tta", action="store_false")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    args = parser.parse_args(argv)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    objects, _ = load_registry()
    folds = load_folds()
    info_path = OUT_ROOT / "gateB_detector_training.json"
    import json

    info = json.loads(info_path.read_text()) if info_path.exists() else {"folds": {}}
    if not args.skip_train:
        for fold in (int(f) for f in args.folds.split(",")):
            if model_path(fold, args.trunk).exists():
                print(f"fold {fold}: checkpoint exists, skipping", flush=True)
                continue
            info["folds"][str(fold)] = train_fold(fold, folds, objects, args)
            info["config"] = {k: v for k, v in vars(args).items()}
            write_json(info_path, info)
    if args.train_only:
        return 0
    raw = infer(folds, args)
    radius_um, nms_table = choose_nms(raw, folds)
    mpp = folds.set_index("file_name")["mpp"]
    proposals = pd.concat([point_nms(g, radius_um / float(mpp[f])) for f, g in raw.groupby("file_name")],
                          ignore_index=True)
    proposals.to_pickle(WORK_ROOT / "proposals.pkl")
    from .detector import evaluate

    result = evaluate(proposals)
    result["nms_radius_um"] = radius_um
    result["nms_selection_validation"] = nms_table
    result["protocol"] = ("5-fold ROI-grouped CV over train+validation+calibration; out-of-fold "
                          "proposals for development ROIs; 5-model heatmap ensemble for test ROIs; "
                          f"flip TTA={args.tta}; trunk={args.trunk}; {DET_MPP} um/px")
    write_json(OUT_ROOT / "gateB_detector_metrics.json", result)
    print({k: v for k, v in result.items() if k not in ("validation_sweep", "nms_selection_validation")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
