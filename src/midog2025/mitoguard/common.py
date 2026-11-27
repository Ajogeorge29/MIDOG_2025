"""Shared I/O, geometry, and device helpers for the MitoGuard pipeline."""

from __future__ import annotations

import json
import os
import random
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..paths import DATA_ROOT, REPO_ROOT, REPORT_ROOT

TRACK1_IMAGES = DATA_ROOT / "track1" / "images"
WORK_ROOT = Path(os.getenv("MITOGUARD_WORK", REPO_ROOT / "data" / "processed" / "mitoguard"))
MODEL_ROOT = Path(os.getenv("MITOGUARD_MODELS", REPO_ROOT / "models" / "mitoguard"))
# Every output location is overridable so a GPU-scale run can live beside the
# laptop-scale results without overwriting them (see scripts/run_gpu_pipeline.sh).
OUT_ROOT = Path(os.getenv("MITOGUARD_OUT", REPORT_ROOT / "mitoguard"))
SPLIT_DIR = REPO_ROOT / "splits"
# Decoded RGB arrays are memory-mapped for random crops. Point this at fast local
# storage (NVMe); the default lives inside the repository's ignored data folder.
DECODED_ROOT = Path(os.getenv("MITOGUARD_DECODED", REPO_ROOT / "data" / "interim" / "decoded_rgb"))


def _decode_one(path: Path) -> str:
    target = DECODED_ROOT / f"{path.name}.npy"
    if target.exists():
        return "cached"
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as pil_image:  # Pillow decodes raw strips and tiled LZW alike
        array = np.ascontiguousarray(np.asarray(pil_image.convert("RGB")))
    partial = target.with_suffix(".partial.npy")
    np.save(partial, array)
    partial.replace(target)
    return "decoded"


def decode_compressed_tiffs() -> int:
    """Decode LZW/tiled TIFFs once into uncompressed RGB .npy for memmap access."""

    import tifffile

    DECODED_ROOT.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(TRACK1_IMAGES.glob("*.tiff")):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.compression == 1 and not page.is_tiled:
                continue
        count += _decode_one(path) == "decoded"
    return count


def decode_all_tiffs(workers: int = 3) -> int:
    """Decode every ROI (raw RGBA strips and LZW pyramids) to RGB .npy.

    Random crops from a spinning disk starve the GPU; decoded arrays on NVMe are
    read at memory-map speed by every data-loader worker.
    """

    from concurrent.futures import ProcessPoolExecutor

    DECODED_ROOT.mkdir(parents=True, exist_ok=True)
    paths = sorted(TRACK1_IMAGES.glob("*.tiff"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        states = list(pool.map(_decode_one, paths))
    return sum(state == "decoded" for state in states)

# Physical fields of view (micrometres). 7.5 um is the MIDOG matching radius
# (30 px at 0.25 um/px); local/context FOVs follow the methodology (sec. 5).
MATCH_RADIUS_UM = 7.5
LOCAL_FOV_UM = 32.0
CONTEXT_FOV_UM = 96.0

for _directory in (WORK_ROOT, MODEL_ROOT, OUT_ROOT, SPLIT_DIR):
    _directory.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def get_device():
    """Prefer Intel XPU, then CUDA, then CPU."""

    import torch

    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=24)
def open_wsi(file_name: str) -> np.ndarray:
    """Memory-map an uncompressed MIDOG++ TIFF as an (H, W, C) uint8 array.

    Falls back to a contiguous-strip ``np.memmap`` and finally to a full read.
    """

    import tifffile

    path = str(TRACK1_IMAGES / file_name)
    decoded = DECODED_ROOT / f"{file_name}.npy"
    if decoded.exists():
        return np.load(decoded, mmap_mode="r")
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        pass
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        offsets, counts = page.dataoffsets, page.databytecounts
        contiguous = all(
            offsets[i + 1] == offsets[i] + counts[i] for i in range(len(offsets) - 1)
        )
        expected = int(np.prod(page.shape)) * page.dtype.itemsize
        if page.compression == 1 and contiguous and sum(counts) == expected and not page.is_tiled:
            return np.memmap(path, dtype=page.dtype, mode="r", offset=offsets[0],
                             shape=page.shape)
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as pil_image:
        return np.asarray(pil_image.convert("RGB"))


def read_region(file_name: str, x0: int, y0: int, width: int, height: int) -> np.ndarray:
    """Read an RGB region with deterministic white padding outside the image."""

    image = open_wsi(file_name)
    h, w = image.shape[:2]
    out = np.full((height, width, 3), 255, dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + width), min(h, y0 + height)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1, :3]
    return out


def physical_crop(
    file_name: str, x: float, y: float, fov_um: float, mpp: float, out_px: int
) -> np.ndarray:
    """Centred crop covering ``fov_um`` micrometres, resampled to ``out_px``."""

    native = max(8, int(round(fov_um / mpp)))
    x0 = int(round(x)) - native // 2
    y0 = int(round(y)) - native // 2
    region = read_region(file_name, x0, y0, native, native)
    if native != out_px:
        region = np.asarray(
            Image.fromarray(region).resize((out_px, out_px), Image.Resampling.BILINEAR)
        )
    return region


def match_points(
    pred_xy: np.ndarray, pred_score: np.ndarray, gt_xy: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    """Greedy score-ordered one-to-one matching (MIDOG convention).

    Returns ``pred_match`` (index of matched GT or -1) and ``gt_match``
    (index of matched prediction or -1).
    """

    pred_match = np.full(len(pred_xy), -1, dtype=np.int64)
    gt_match = np.full(len(gt_xy), -1, dtype=np.int64)
    if len(pred_xy) == 0 or len(gt_xy) == 0:
        return pred_match, gt_match
    from scipy.spatial import cKDTree

    tree = cKDTree(gt_xy)
    order = np.argsort(-pred_score, kind="stable")
    neighbours = tree.query_ball_point(pred_xy[order], r=radius)
    for index, candidates in zip(order, neighbours, strict=True):
        if not candidates:
            continue
        candidates = sorted(
            candidates, key=lambda g: float(np.sum((gt_xy[g] - pred_xy[index]) ** 2))
        )
        for g in candidates:
            if gt_match[g] < 0:
                gt_match[g] = index
                pred_match[index] = g
                break
    return pred_match, gt_match


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=_json_default)


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def load_registry() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (objects, images) from the frozen registry."""

    objects = pd.read_pickle(WORK_ROOT / "registry_objects.pkl")
    images = pd.read_csv(SPLIT_DIR / "mitoguard_split_v1.csv")
    return objects, images
