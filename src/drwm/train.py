"""Multi-step latent-rollout training for all three WM variants.

Loss terms (per rollout step, averaged over the horizon):
  risk     : BCE on cumulative collision            (all variants)
  progress : Gaussian NLL with learned variance     (all variants)
  state    : MSE on the future state vector         (state, full)
  grid     : BCE on the future occupancy grid       (full)

The "dr" variant's latent is shaped ONLY by decision-relevant losses; the
others must also carry reconstruction. Same trunk, same data, same steps.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import WindowDataset
from .models.wm import make_model


def train_wm(
    variant: str,
    data: dict,
    horizon: int = 10,
    epochs: int = 10,
    batch_size: int = 256,
    lr: float = 3e-4,
    model_cfg: dict | None = None,
    device: str = "cpu",
    seed: int = 0,
    geo_weight: float = 0.0,
    interv_weight: float = 0.0,
    q_weight: float = 0.0,
    pos_weight_override: float | None = None,
    verbose: bool = True,
):
    torch.manual_seed(seed)
    # vec_dim follows the data (action history extends the state vector).
    model_cfg = {**(model_cfg or {}), "vec_dim": int(data["vec"].shape[1])}
    model = make_model(variant, model_cfg).to(device)
    ds = WindowDataset(data, horizon=horizon)
    if geo_weight > 0:
        if verbose:
            print("  precomputing MPC-distillation labels ...")
        ds.attach_geo(seed=seed, verbose=verbose)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    # Collision labels are rare; estimate their frequency from actual window
    # labels (absorbing padding changes it vs. the per-step rate) and upweight.
    if pos_weight_override is not None:
        pw = float(pos_weight_override)
    else:
        rng = np.random.default_rng(0)
        sample = rng.choice(len(ds), size=min(2000, len(ds)), replace=False)
        pos_frac = max(float(np.mean([ds[int(i)]["collision"].mean() for i in sample])), 1e-4)
        pw = float(np.clip(1.0 / pos_frac, 1.0, 30.0))
    pos_weight = torch.tensor(pw, device=device, dtype=torch.float32)
    if verbose:
        print(f"  pos_weight = {pw:.1f}")

    history = []
    for ep in range(epochs):
        model.train()
        sums, nb = {}, 0
        t0 = time.time()
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            h0 = model.encode(batch["vec"], batch["grid"])
            out = model.rollout(h0, batch["actions"])

            losses = {
                "risk": F.binary_cross_entropy_with_logits(
                    out["risk"], batch["collision"], pos_weight=pos_weight
                ),
                "progress": F.gaussian_nll_loss(
                    out["prog_mu"], batch["progress"], out["prog_logvar"].exp()
                ),
            }
            if "state" in out:
                losses["state"] = F.mse_loss(out["state"], batch["state_tgt"])
            if "grid" in out:
                losses["grid"] = F.binary_cross_entropy_with_logits(
                    out["grid"], batch["grid_tgt"]
                )
            if geo_weight > 0:
                # MPC distillation: counterfactual random sequences labeled by
                # the geometric scorer (soft BCE targets in [0,1]).
                ga, gr = batch["geo_actions"], batch["geo_risk"]  # (B,G,H)
                B, G, H = ga.shape
                out_g = model.rollout(
                    h0.repeat_interleave(G, dim=0), ga.reshape(B * G, H),
                    decode=False, with_geo=True,
                )
                losses["geo"] = geo_weight * F.binary_cross_entropy_with_logits(
                    out_g["geo"], gr.reshape(B * G, H)
                )
            if interv_weight > 0 and "intervene" in batch:
                # Decision-relevance head: P(must change action now), from the
                # encoded state. Boundary-counterfactual labels are sparse, so
                # upweight positives.
                tgt = batch["intervene"]
                pw = torch.tensor(float(np.clip(
                    1.0 / max(float(tgt.mean()), 1e-3), 1.0, 20.0)), device=device)
                losses["interv"] = interv_weight * F.binary_cross_entropy_with_logits(
                    model.intervene(h0), tgt, pos_weight=pw)
            if q_weight > 0 and "q_values" in batch:
                # Exact-action decision-value regression; rows without
                # counterfactual labels are NaN-masked.
                qt = batch["q_values"]                # (B, 7)
                mask = ~torch.isnan(qt)
                if mask.any():
                    qp = model.q_values(h0)[:, :qt.shape[1]]
                    losses["q"] = q_weight * F.mse_loss(qp[mask], qt[mask])
            loss = sum(losses.values())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()

            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            nb += 1
        avg = {k: v / max(nb, 1) for k, v in sums.items()}
        history.append(avg)
        if verbose:
            terms = "  ".join(f"{k}={v:.4f}" for k, v in avg.items())
            print(f"[{variant}] epoch {ep + 1}/{epochs}  {terms}  ({time.time() - t0:.1f}s)")
    return model, history


def save_checkpoint(model, path: str, extra: dict | None = None) -> None:
    torch.save(
        {"variant": model.variant, "state_dict": model.state_dict(),
         "latent": model.latent_dim, "width": model.width,
         "vec_dim": model.vec_dim, **(extra or {})},
        path,
    )


def load_checkpoint(path: str, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = make_model(
        ckpt["variant"],
        {"width": ckpt.get("width", 128), "latent": ckpt.get("latent", 128),
         "vec_dim": ckpt.get("vec_dim", 32)},
    )
    # strict=False: older checkpoints predate the aux geo head; it is unused
    # at inference so random init is harmless.
    model.load_state_dict(ckpt["state_dict"], strict=False)
    return model.to(device)
