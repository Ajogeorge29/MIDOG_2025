"""Joint verification / subtype heads, residual context gate, and losses.

Notation follows the methodology (sec. 3-4):
    zL = f(xL), zC = f(xC)
    g  = sigmoid(Wg [zL; zC] + bg),  zV = zL + g * Wc zC
    pM = P(M=1 | x)         from zV  (verification)
    pA = P(A=1 | M=1, x)    from zL  (morphology-safe subtype; zV is an ablation)
    P(B) = 1 - pM, P(N) = pM (1 - pA), P(A) = pM pA
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class HeadConfig:
    in_dim: int = 768
    width: int = 256
    fusion: str = "gate"          # local | context | concat | gate
    context_dropout: float = 0.0  # probability of suppressing context per object
    subtype_input: str = "local"  # local | fused
    loss: str = "hier"            # hier | hier_nll | flat3 | verify_only | subtype_only
    adapters: bool = False        # per-task residual adapters on the shared trunk
    subtype_stopgrad_epochs: int = 0
    supcon_weight: float = 0.0
    focal_gamma: float = 0.0
    lambda_v: float = 1.0
    lambda_a: float = 1.0
    dropout: float = 0.3
    use_score: bool = True        # score-aware verification: add detector logit to logit_m
    extra: dict = field(default_factory=dict)


def mlp(in_dim: int, width: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, width), nn.GELU(),
                         nn.Dropout(dropout), nn.Linear(width, width), nn.GELU())


class Adapter(nn.Module):
    def __init__(self, width: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bottleneck), nn.GELU(),
                                 nn.Linear(bottleneck, width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


class MitoGuardHead(nn.Module):
    def __init__(self, cfg: HeadConfig) -> None:
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.trunk_local = mlp(cfg.in_dim, w, cfg.dropout)
        if cfg.fusion in ("context", "concat", "gate"):
            self.trunk_context = mlp(cfg.in_dim, w, cfg.dropout)
        if cfg.fusion == "concat":
            self.fuse = nn.Sequential(nn.Linear(2 * w, w), nn.GELU())
        if cfg.fusion == "gate":
            self.gate = nn.Linear(2 * w, w)
            self.context_proj = nn.Linear(w, w)
            nn.init.constant_(self.gate.bias, -1.0)
        self.adapter_v = Adapter(w) if cfg.adapters else nn.Identity()
        self.adapter_a = Adapter(w) if cfg.adapters else nn.Identity()
        out = 3 if cfg.loss == "flat3" else 1
        self.verify = nn.Linear(w, out)
        self.subtype = nn.Linear(w, 1)
        self.project = nn.Sequential(nn.Linear(w, 128), nn.GELU(), nn.Linear(128, 64))
        self.score_weight = nn.Parameter(torch.ones(1))

    def forward(self, local: torch.Tensor, context: torch.Tensor | None,
                context_keep: torch.Tensor | None = None, detach_subtype: bool = False,
                score: torch.Tensor | None = None) -> dict:
        cfg = self.cfg
        z_l = self.trunk_local(local)
        gate_value = None
        if cfg.fusion == "local":
            z_v = z_l
        elif cfg.fusion == "context":
            z_v = self.trunk_context(context)
        else:
            z_c = self.trunk_context(context)
            if context_keep is not None:
                z_c = z_c * context_keep[:, None]
            if cfg.fusion == "concat":
                z_v = self.fuse(torch.cat([z_l, z_c], 1))
            else:
                gate_value = torch.sigmoid(self.gate(torch.cat([z_l, z_c], 1)))
                z_v = z_l + gate_value * self.context_proj(z_c)
        z_a = z_l if cfg.subtype_input == "local" else z_v
        if detach_subtype:
            z_a = z_a.detach()
        z_v = self.adapter_v(z_v)
        z_a = self.adapter_a(z_a)
        logits_v = self.verify(z_v)
        if cfg.use_score and score is not None:
            # Residual on the proposal detector's logit: the verifier refines, not replaces.
            bonus = self.score_weight * score
            logits_v = logits_v + (bonus[:, None] if logits_v.shape[1] == 1 else
                                   torch.stack([torch.zeros_like(bonus), bonus, bonus], 1))
        result = {"logit_a": self.subtype(z_a)[:, 0], "z_a": z_a, "gate": gate_value,
                  "proj": self.project(z_a)}
        if cfg.loss == "flat3":
            result["logits3"] = logits_v
            log_p = F.log_softmax(logits_v, 1)
            # Hierarchical read-out of a flat head: pM = 1 - P(B), pA = P(A)/(P(N)+P(A))
            p_m = 1 - log_p[:, 0].exp()
            result["logit_m"] = torch.logit(p_m.clamp(1e-6, 1 - 1e-6))
            result["logit_a"] = log_p[:, 2] - log_p[:, 1]
        else:
            result["logit_m"] = logits_v[:, 0]
        return result


def _bce(logits, target, weight=None, gamma: float = 0.0):
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if gamma > 0:
        p = torch.sigmoid(logits)
        pt = p * target + (1 - p) * (1 - target)
        loss = loss * (1 - pt) ** gamma
    if weight is not None:
        loss = loss * weight
    return loss


def supcon(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1,
           bank_z: torch.Tensor | None = None, bank_y: torch.Tensor | None = None) -> torch.Tensor:
    """Supervised contrastive loss with an optional detached memory bank."""

    z = F.normalize(z, dim=1)
    keys, key_y = z, labels
    if bank_z is not None and len(bank_z):
        keys = torch.cat([z, bank_z], 0)
        key_y = torch.cat([labels, bank_y], 0)
    sim = z @ keys.T / temperature
    self_mask = torch.zeros_like(sim, dtype=torch.bool)
    self_mask[:, : len(z)] = torch.eye(len(z), dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    pos = (labels[:, None] == key_y[None, :]) & ~self_mask
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    n_pos = pos.sum(1)
    valid = n_pos > 0
    if not valid.any():
        return z.sum() * 0
    loss = -(log_prob * pos).sum(1)[valid] / n_pos[valid]
    return loss.mean()


def objective(out: dict, batch: dict, cfg: HeadConfig, pos_weight_a: float,
              group_weights: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """Masked hierarchical (and alternative) objectives.

    batch: y_m (0/1), m_v (verification mask), y_a (0/1), m_a (subtype mask),
           group (int domain id), sample_weight (optional).
    """

    y_m, m_v, y_a, m_a = batch["y_m"], batch["m_v"], batch["y_a"], batch["m_a"]
    sw = batch.get("sample_weight")
    if group_weights is not None:
        gw = group_weights[batch["group"]]
        sw = gw if sw is None else sw * gw
    parts = {}
    a_weight = torch.where(y_a > 0.5, torch.full_like(y_a, pos_weight_a), torch.ones_like(y_a))
    if cfg.loss in ("hier", "verify_only", "subtype_only"):
        lv = _bce(out["logit_m"], y_m, sw, cfg.focal_gamma) * m_v
        la = _bce(out["logit_a"], y_a, a_weight if sw is None else a_weight * sw, cfg.focal_gamma) * m_a
        loss_v = lv.sum() / m_v.sum().clamp(min=1)
        loss_a = la.sum() / (m_a * a_weight).sum().clamp(min=1)
        wv = 0.0 if cfg.loss == "subtype_only" else cfg.lambda_v
        wa = 0.0 if cfg.loss == "verify_only" else cfg.lambda_a
        loss = wv * loss_v + wa * loss_a
        parts = {"v": float(loss_v), "a": float(loss_a)}
    elif cfg.loss == "hier_nll":
        # Coupled hierarchical NLL: -log P(class) under P(B), P(N), P(A).
        log_pm = F.logsigmoid(out["logit_m"])
        log_1m = F.logsigmoid(-out["logit_m"])
        log_pa = F.logsigmoid(out["logit_a"])
        log_1a = F.logsigmoid(-out["logit_a"])
        nll = torch.where(y_m > 0.5, -log_pm, -log_1m)
        nll = nll + m_a * y_m * torch.where(y_a > 0.5, -log_pa * pos_weight_a, -log_1a)
        if sw is not None:
            nll = nll * sw
        loss = (nll * m_v).sum() / m_v.sum().clamp(min=1)
        parts = {"nll": float(loss)}
    elif cfg.loss == "flat3":
        log_p = F.log_softmax(out["logits3"], 1)
        weights = torch.tensor([1.0, 1.0, pos_weight_a], device=log_p.device)
        target = torch.where(y_m < 0.5, torch.zeros_like(y_m), 1 + y_a).long()
        ce = -log_p.gather(1, target[:, None])[:, 0] * weights[target]
        # Masked flat head: a mitosis with unknown subtype supervises P(N)+P(A).
        unknown = (y_m > 0.5) & (m_a < 0.5)
        marginal = -torch.logsumexp(log_p[:, 1:], 1)
        ce = torch.where(unknown, marginal, ce)
        if sw is not None:
            ce = ce * sw
        loss = (ce * m_v).sum() / m_v.sum().clamp(min=1)
        parts = {"ce3": float(loss)}
    else:  # pragma: no cover
        raise ValueError(cfg.loss)
    if cfg.supcon_weight > 0:
        sel = (m_a > 0.5) & (y_m > 0.5)
        if sel.sum() > 4:
            z = out["proj"][sel]
            lc = supcon(z, y_a[sel].long(), bank_z=batch.get("bank_z"), bank_y=batch.get("bank_y"))
            loss = loss + cfg.supcon_weight * lc
            parts["supcon"] = float(lc)
    return loss, parts


def per_sample_losses(out: dict, batch: dict, pos_weight_a: float) -> torch.Tensor:
    """Unreduced verification + subtype losses, used for group-DRO updates."""

    lv = _bce(out["logit_m"], batch["y_m"]) * batch["m_v"]
    a_weight = torch.where(batch["y_a"] > 0.5, torch.full_like(batch["y_a"], pos_weight_a),
                           torch.ones_like(batch["y_a"]))
    la = _bce(out["logit_a"], batch["y_a"], a_weight) * batch["m_a"]
    return lv + la
