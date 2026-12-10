import numpy as np
import pandas as pd
import pytest


def test_dev_folds_are_roi_grouped_and_exclude_test() -> None:
    pytest.importorskip("torch")
    from midog2025.mitoguard.gpu_detector import N_FOLDS, dev_folds

    rows = []
    for t in ("a", "b"):
        for i in range(23):
            part = "test" if i < 4 else ("validation" if i < 8 else "train")
            rows.append({"file_name": f"{t}{i:03d}.tiff", "tumor_type": t, "scanner": "s", "partition": part})
    images = pd.DataFrame(rows)
    folds = dev_folds(images)
    assert (folds.loc[folds["partition"] == "test", "fold"] == -1).all()
    dev = folds[folds["partition"] != "test"]
    assert set(dev["fold"]) == set(range(N_FOLDS))
    counts = dev.groupby("fold").size()
    assert counts.max() - counts.min() <= 1  # balanced across folds
    assert dev_folds(images).equals(folds)  # deterministic


def test_heatmap_peak_and_point_nms() -> None:
    torch = pytest.importorskip("torch")
    from midog2025.mitoguard.gpu_detector import STRIDE, draw_heatmap, heatmap_peaks, point_nms

    heat = draw_heatmap(np.array([[101.0, 57.0]]), 256)
    assert heat.max() == 1.0
    iy, ix = np.unravel_index(int(heat.argmax()), heat.shape)
    assert abs((ix + 0.5) * STRIDE - 101) <= STRIDE and abs((iy + 0.5) * STRIDE - 57) <= STRIDE
    peaks = heatmap_peaks(torch.from_numpy(heat), 1.0, 256, 256, min_score=0.5)
    assert len(peaks) == 1
    frame = pd.DataFrame({"x": [0.0, 5.0, 50.0], "y": [0.0, 0.0, 0.0], "score": [0.9, 0.8, 0.7]})
    kept = point_nms(frame, 10.0)
    assert kept["score"].tolist() == [0.9, 0.7]


def test_lora_injection_preserves_function_at_init() -> None:
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    from midog2025.mitoguard.gpu_lora import add_lora

    model = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        before = model(x)
    params = add_lora(model, rank=4, alpha=8.0, scope="all")
    with torch.no_grad():
        after = model(x)
    assert torch.allclose(before, after, atol=1e-5)  # B = 0 at initialisation
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) == len(params) == 4 * 2 * len(model.blocks)  # qkv, proj, fc1, fc2
    mlp_only = timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=0)
    assert len(add_lora(mlp_only, rank=4, alpha=8.0, scope="mlp")) == 2 * 2 * len(mlp_only.blocks)


@pytest.mark.parametrize("swiglu", [False, True])
def test_lora_scopes_match_transformers_dinov2_names(swiglu: bool) -> None:
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from midog2025.mitoguard.gpu_lora import add_lora

    cfg = transformers.Dinov2Config(hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                                    intermediate_size=64, image_size=28, patch_size=14,
                                    use_swiglu_ffn=swiglu)
    mlp_per_block = 3 if swiglu else 2
    for scope, per_block in (("mlp", mlp_per_block), ("all", mlp_per_block + 4)):
        model = transformers.Dinov2Model(cfg)
        assert len(add_lora(model, rank=2, alpha=4.0, scope=scope)) == 2 * per_block * 2


def test_tta_covers_the_eight_dihedral_transforms() -> None:
    torch = pytest.importorskip("torch")
    from midog2025.mitoguard.gpu_tta import dihedral

    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).reshape(2, 3, 4, 4)
    views = [dihedral(x, k) for k in range(8)]
    assert torch.equal(views[0], x)
    assert len({tuple(v[0, 0].flatten().tolist()) for v in views}) == 8  # all distinct
    for v in views:  # spatial permutations only: same values per channel, shape preserved
        assert v.shape == x.shape
        assert torch.equal(v.flatten(2).sort(-1).values, x.flatten(2).sort(-1).values)


def test_fixed_predictor_returns_logits_in_request_order() -> None:
    from midog2025.mitoguard.gpu_ensemble import Fixed

    rows = np.array([10, 3, 7])
    pred = Fixed(rows, np.array([1.0, 2.0, 3.0]), np.array([-1.0, -2.0, -3.0]))
    lm, la = pred(None, np.array([7, 10]))
    assert lm.tolist() == [3.0, 1.0] and la.tolist() == [-3.0, -1.0]
    with pytest.raises(RuntimeError):
        pred(None, np.array([3]), context_override=np.zeros(1))


def test_vote_fractions_follow_matched_ground_truth() -> None:
    pytest.importorskip("torch")
    from midog2025.mitoguard.gpu_lora import vote_fractions

    track2 = pd.DataFrame({"image_id": ["1.png", "2.png"], "expert1": ["AMF", "NMF"],
                           "expert2": ["NMF", "NMF"], "expert3": ["AMF", None]})
    objects = pd.DataFrame({"object_id": [10, 11, 12], "t2_image_id": ["1.png", "2.png", None]})
    cand = pd.DataFrame({"source": ["annotation", "annotation", "annotation", "proposal", "proposal"],
                         "object_id": [10, 11, 12, -1, -1], "gt_object_id": [-1, -1, -1, 10, -1],
                         "subtype_label": [1, 0, -1, 1, -1], "is_mitosis": [1, 1, 0, 1, 0]})
    frac = vote_fractions(cand, objects, track2)
    assert np.allclose(frac, [2 / 3, 0.0, 0.0, 2 / 3, 0.0])
