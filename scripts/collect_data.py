"""Collect training trajectories.  Usage:
    python scripts/collect_data.py --episodes 500 --out data/train.npz
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.data import collect, save


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    # Held-action exploration is potent: epsilon 0.05 already yields a
    # ~50/50 success/collision episode mix (see README).
    ap.add_argument("--epsilon", type=float, default=0.05)
    ap.add_argument("--random-ep-frac", type=float, default=0.10)
    ap.add_argument("--out", type=str, default="data/train.npz")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    data = collect(args.episodes, seed=args.seed, epsilon=args.epsilon,
                   random_ep_frac=args.random_ep_frac)
    save(data, args.out)
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
