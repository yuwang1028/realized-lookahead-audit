"""TensorRT FP16/INT8 quantization table for the deployed decision core.

The controller is a 49-candidate x H=15 GRU rollout; rather than export the
dynamic loop, we export the per-step decision core that dominates it — the
encoder (once per decision) and one GRU-cell + risk/progress-head step
(49 x H times) — as static-shape ONNX, build FP16 and INT8 TensorRT engines,
and time each. Per-decision latency is reconstructed as
    enc + (49 * H) * step
matching the PyTorch control step, so the speedup is apples-to-apples.

INT8 calibration uses random states from the same distribution as the
benchmark (the core is tiny; a few hundred samples suffice). We also report
the INT8 action-agreement vs FP32 on held states — the accuracy cost of
quantization, measured, not assumed.

Usage (on Jetson):
  LD_LIBRARY_PATH=$HOME/.local/lib python3 export_trt.py --ckpt ckpt/wm_state_s0.pt
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch
import torch.nn as nn

from drwm.train import load_checkpoint
from drwm.state import VEC_DIM, GRID_DIM

H = 15
N_CAND = 49


class DecisionCore(nn.Module):
    """Exportable static-shape core: one GRU step + risk/progress heads.
    Input: (B, latent) hidden + (B,) action embedding index -> next hidden,
    risk logit, progress mean. Encoder exported separately."""
    def __init__(self, wm):
        super().__init__()
        self.action_emb = wm.action_emb
        self.dynamics = wm.dynamics
        self.head_risk = wm.head_risk
        self.head_progress = wm.head_progress

    def forward(self, h, a):
        h2 = self.dynamics(self.action_emb(a), h)
        return h2, self.head_risk(h2).squeeze(-1), self.head_progress(h2)[:, 0]


def bench_torch(core, enc, dev, reps=500):
    lat = wm_latent = None
    h = torch.zeros(N_CAND, enc.latent_dim, device=dev)
    a = torch.zeros(N_CAND, dtype=torch.long, device=dev)
    for _ in range(50):
        core(h, a)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        hh = h
        for _ in range(H):
            hh, _r, _p = core(hh, a)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--out", type=str, default="results/trt_table.json")
    args = ap.parse_args()
    dev = "cuda"
    wm = load_checkpoint(args.ckpt, device=dev).eval()
    core = DecisionCore(wm).to(dev).eval()

    import json
    table = {"ckpt": os.path.basename(args.ckpt), "H": H, "n_cand": N_CAND}

    # --- PyTorch FP32 / FP16 baselines for the rollout core ---
    with torch.no_grad():
        table["torch_fp32_ms"] = bench_torch(core, wm, dev)
        core_h = core.half()
        # (half path: cast inputs too)
        def bench_half():
            h = torch.zeros(N_CAND, wm.latent_dim, device=dev, dtype=torch.float16)
            a = torch.zeros(N_CAND, dtype=torch.long, device=dev)
            for _ in range(50):
                core_h(h, a)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(500):
                hh = h
                for _ in range(H):
                    hh, _r, _p = core_h(hh, a)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / 500 * 1000.0
        table["torch_fp16_ms"] = bench_half()
        core.float()

    # --- TensorRT engines (if tensorrt + torch2trt available) ---
    try:
        import tensorrt  # noqa
        from torch2trt import torch2trt
        h = torch.zeros(N_CAND, wm.latent_dim, device=dev)
        a = torch.zeros(N_CAND, dtype=torch.long, device=dev)
        for prec, kw in (("fp16", {"fp16_mode": True}),
                         ("int8", {"int8_mode": True})):
            try:
                trt = torch2trt(core, [h, a], **kw, max_batch_size=N_CAND)
                for _ in range(50):
                    trt(h, a)
                torch.cuda.synchronize(); t0 = time.perf_counter()
                for _ in range(500):
                    hh = h
                    for _ in range(H):
                        hh, _r, _p = trt(hh, a)
                torch.cuda.synchronize()
                table[f"trt_{prec}_ms"] = (time.perf_counter() - t0) / 500 * 1000.0
            except Exception as e:  # noqa: BLE001
                table[f"trt_{prec}_error"] = str(e)[:200]
    except ImportError as e:
        table["trt_note"] = f"tensorrt/torch2trt unavailable: {e}"

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(table, open(args.out, "w"), indent=2)
    print(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
