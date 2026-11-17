import numpy as np
import pytest

from midog2025.mitoguard.common import match_points
from midog2025.mitoguard.evaluate import ece, f1_from_counts, holm, oracle_subtype


def test_match_points_is_one_to_one_and_score_ordered() -> None:
    gt = np.array([[0.0, 0.0], [100.0, 100.0]])
    pred = np.array([[1.0, 0.0], [2.0, 0.0], [300.0, 300.0]])
    score = np.array([0.4, 0.9, 0.8])
    pm, gm = match_points(pred, score, gt, radius=5)
    assert pm.tolist() == [-1, 0, -1]  # the higher-scoring duplicate wins
    assert gm.tolist() == [1, -1]


def test_f1_and_holm() -> None:
    assert f1_from_counts(5, 5, 5) == pytest.approx(0.5)
    assert f1_from_counts(0, 0, 0) == 0
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj["a"] == pytest.approx(0.03)
    assert adj["b"] >= adj["c"] >= adj["a"]


def test_oracle_subtype_and_ece() -> None:
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.6, 0.9])
    res = oracle_subtype(y, p, 0.5)
    assert res["balanced_accuracy"] == 1.0 and res["auroc"] == 1.0
    assert ece(np.array([1, 0]), np.array([1.0, 0.0])) == 0.0


def test_heatmap_rotation_matches_points() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from midog2025.mitoguard.detector import TILE, draw_heatmap

    pts = np.array([[41.3, 203.7]])  # avoid exact rounding ties at cell boundaries
    heat = draw_heatmap(pts, TILE)
    rotated_pts = np.stack([pts[:, 1], TILE - pts[:, 0]], axis=1)  # np.rot90 convention
    assert np.array_equal(np.rot90(heat, 1) == 1, draw_heatmap(rotated_pts, TILE) == 1)


def test_hierarchical_objective_masks_subtype() -> None:
    torch = pytest.importorskip("torch")
    from midog2025.mitoguard.heads import HeadConfig, MitoGuardHead, objective

    cfg = HeadConfig(in_dim=8, width=8, fusion="gate", loss="hier", context_dropout=0.5)
    model = MitoGuardHead(cfg)
    out = model(torch.randn(6, 8), torch.randn(6, 8))
    batch = {"y_m": torch.tensor([1.0, 1, 0, 0, 1, 0]), "m_v": torch.ones(6),
             "y_a": torch.tensor([1.0, 0, 0, 0, 0, 0]), "m_a": torch.zeros(6),
             "group": torch.zeros(6, dtype=torch.long)}
    loss, parts = objective(out, batch, cfg, pos_weight_a=5.0)
    assert parts["a"] == 0.0  # no subtype labels -> no subtype loss
    probs = torch.sigmoid(out["logit_m"])
    pa = torch.sigmoid(out["logit_a"])
    total = (1 - probs) + probs * (1 - pa) + probs * pa
    assert torch.allclose(total, torch.ones_like(total))
