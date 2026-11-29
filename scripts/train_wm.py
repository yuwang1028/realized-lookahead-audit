"""Train one (or all) world-model variants.  Usage:
    python scripts/train_wm.py --data data/train.npz --variant dr --out ckpt/
    python scripts/train_wm.py --data data/train.npz --variant all
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.data import load
from drwm.models.wm import VARIANTS, make_model
from drwm.train import save_checkpoint, train_wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="data/train.npz")
    ap.add_argument("--variant", type=str, default="all", choices=[*VARIANTS, "all"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=str, default="ckpt")
    # On Apple Silicon, --device mps --batch-size 1024 trains ~3x faster;
    # at batch 256 MPS ties CPU (GRU kernel-launch overhead), so raise both
    # together or neither.
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    data = load(args.data)
    os.makedirs(args.out, exist_ok=True)
    variants = list(VARIANTS) if args.variant == "all" else [args.variant]

    for v in variants:
        print(f"== {v}  params={make_model(v).count_params():,} ==")
        model, history = train_wm(
            v, data, horizon=args.horizon, epochs=args.epochs, seed=args.seed,
            device=args.device, batch_size=args.batch_size,
        )
        path = os.path.join(args.out, f"wm_{v}_s{args.seed}.pt")
        save_checkpoint(model, path, extra={"history": history})
        print(f"saved -> {path}")


if __name__ == "__main__":
    main()
