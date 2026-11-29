"""Train the minimal Isaac world model locally (Mac CPU, minutes): state
variant x 3 seeds on Isaac-collected data. Horizon 25 per our own law —
OP4's commitment horizon is ~22 steps (1.8 m/s / 0.8 m/s^2), and labels
must cover it.

Usage:
    python scripts/train_isaac_wm.py --data data/iop4_base.npz --out ckpt/iwm_op4
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.data import load, merge
from drwm.train import save_checkpoint, train_wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, nargs="+", required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=25)
    ap.add_argument("--interv-weight", type=float, default=0.0)
    ap.add_argument("--q-weight", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    parts = [load(p) for p in args.data]
    data = parts[0] if len(parts) == 1 else merge(parts)
    pos = float(data["intervene"].mean()) if "intervene" in data else 0.0
    print(f"training on {len(data['vec']):,} steps from {len(parts)} file(s); "
          f"intervene-positive frac {pos:.3%}")
    os.makedirs(args.out, exist_ok=True)
    for seed in args.seeds:
        m, h = train_wm("state", data, epochs=args.epochs, horizon=args.horizon,
                        seed=seed, pos_weight_override=1.0,
                        interv_weight=args.interv_weight, q_weight=args.q_weight,
                        verbose=False)
        path = os.path.join(args.out, f"iwm_state_s{seed}.pt")
        save_checkpoint(m, path, extra={"history": h})
        tag = f" interv={h[-1].get('interv', 0):.3f}" if "interv" in h[-1] else ""
        print(f"seed {seed}: risk={h[-1]['risk']:.3f}{tag} -> {path}", flush=True)


if __name__ == "__main__":
    main()
