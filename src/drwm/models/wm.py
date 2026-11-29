"""Three world-model variants sharing one backbone; only the heads differ.

    variant "full"  : predicts future occupancy grid + structured state (heavy)
    variant "state" : predicts future structured state vector (medium)
    variant "dr"    : predicts only collision risk, goal progress, and its own
                      uncertainty per rollout step (decision-relevant, light)

For the fair-comparison requirement, `width` can be set per variant in the
config so total parameter counts match; `count_params()` reports them.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..state import GRID_DIM, VEC_DIM
from ..envs.env import N_ACTIONS

VARIANTS = ("full", "state", "dr")


def mlp(sizes, act=nn.SiLU, out_act=None):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(act())
    if out_act is not None:
        layers.append(out_act())
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    def __init__(self, variant: str, width: int = 128, latent: int = 128,
                 vec_dim: int = VEC_DIM):
        super().__init__()
        assert variant in VARIANTS
        self.variant = variant
        self.latent_dim = latent
        self.width = width
        self.vec_dim = vec_dim

        self.vec_enc = mlp([vec_dim, width, latent // 2])
        self.grid_enc = mlp([GRID_DIM, width, latent // 2])
        self.action_emb = nn.Embedding(N_ACTIONS, 32)
        self.dynamics = nn.GRUCell(32, latent)

        # Heads shared by all variants (needed for control):
        self.head_risk = mlp([latent, width, 1])          # collision by step k (logit)
        self.head_progress = mlp([latent, width, 2])      # progress mean, log-var
        # Auxiliary geometric-risk head (MPC distillation). Train-time only:
        # mixing geometric targets into head_risk contradicts the real
        # collision labels (geometry ramps at 0.38m clearance, real crashes
        # need <0.30m) and wrecked closed-loop success 0.68 -> 0.22. As a
        # separate head it shapes the latent like the reconstruction losses
        # do, and is dropped at deployment.
        self.head_geo = mlp([latent, width, 1])
        # Decision-relevance head: P(must change action now) from the encoded
        # state. Targets the late-binding failure directly — fires when
        # continuing the current action loses recoverability while an
        # alternative keeps it. Trained only when intervene labels are present;
        # unused at deployment unless the controller opts in.
        self.head_intervene = mlp([latent, width, 1])
        # Decision-value head: Q(s,a) for every primitive from the encoded
        # state. The controller can act on argmax Q directly — the follow-up
        # method's core (predict action consequences, not just danger).
        self.head_q = mlp([latent, width, N_ACTIONS])
        # Week-4b residual track predictor: per rollout step, the residual of
        # each t=0 track's position w.r.t. the analytic constant-velocity
        # extrapolation, in the robot frame at that step (K_TRACKS x 2, metres).
        # Trained alone on top of the frozen latent; absent from older
        # checkpoints (load_checkpoint uses strict=False).
        from ..state import K_TRACKS as _K
        self.head_resid = mlp([latent, width, _K * 2])

        if variant in ("state", "full"):
            self.head_state = mlp([latent, width, vec_dim])
        if variant == "full":
            self.head_grid = mlp([latent, width, width, GRID_DIM])

    # --------------------------------------------------------------- forward
    def encode(self, vec: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.vec_enc(vec), self.grid_enc(grid)], dim=-1)

    def intervene(self, h0: torch.Tensor) -> torch.Tensor:
        """P(must change action now) logit from the encoded state (B,)."""
        return self.head_intervene(h0).squeeze(-1)

    def q_values(self, h0: torch.Tensor) -> torch.Tensor:
        """Decision-value Q(s,a) for every primitive from the encoded state
        (B, N_ACTIONS)."""
        return self.head_q(h0)

    def rollout(self, h0: torch.Tensor, actions: torch.Tensor,
                decode: bool = True, with_geo: bool = False, with_resid: bool = False) -> dict:
        """h0: (B, latent); actions: (B, T) long. Returns per-step head outputs.

        All variants roll the same latent dynamics; they differ in what is
        decoded (and therefore in what gradients shape the latent).
        decode=False skips the reconstruction heads — the controller only
        consumes risk/progress, so at deployment the aux decoders are wasted
        compute and can be dropped without changing any decision.
        """
        B, T = actions.shape
        h = h0
        out = {"risk": [], "prog_mu": [], "prog_logvar": [], "geo": [],
               "state": [], "grid": [], "resid": []}
        for t in range(T):
            h = self.dynamics(self.action_emb(actions[:, t]), h)
            if with_resid:
                out["resid"].append(self.head_resid(h))
            out["risk"].append(self.head_risk(h).squeeze(-1))
            pm = self.head_progress(h)
            out["prog_mu"].append(pm[:, 0])
            out["prog_logvar"].append(pm[:, 1])
            if with_geo:
                out["geo"].append(self.head_geo(h).squeeze(-1))
            if decode and self.variant in ("state", "full"):
                out["state"].append(self.head_state(h))
            if decode and self.variant == "full":
                out["grid"].append(self.head_grid(h))
        return {k: torch.stack(v, dim=1) for k, v in out.items() if v}

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def make_model(variant: str, cfg: dict | None = None) -> WorldModel:
    cfg = cfg or {}
    widths = cfg.get("widths", {})
    return WorldModel(
        variant,
        width=int(widths.get(variant, cfg.get("width", 128))),
        latent=int(cfg.get("latent", 128)),
        vec_dim=int(cfg.get("vec_dim", VEC_DIM)),
    )
