"""One DAgger round: collect on-policy episodes with each trained WM
controller, merge with the base dataset, retrain all variants on the
aggregate. Fixes policy confounding (risk heads trained only on reactive-mix
data learn 'turning is dangerous, forward is safe' from correlation) and
covers the controller's own failure modes (freezing in a cart's path).

Usage:
    python scripts/dagger_round.py --base data/train.npz --ckpt ckpt \
        --episodes-per-variant 150 --round 1
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from drwm.controller import WMController
from drwm.data import collect, load, merge, save
from drwm.models.wm import VARIANTS
from drwm.train import load_checkpoint, save_checkpoint, train_wm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=str, default="data/train.npz")
    ap.add_argument("--ckpt", type=str, default="ckpt")
    ap.add_argument("--episodes-per-variant", type=int, default=150)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    # On-policy collection needs HIGH held-action exploration: the controller
    # scores 50 candidate sequences of which 49 are counterfactual, and
    # counterfactual actions from the controller's own state distribution
    # only enter the data through these held perturbations.
    ap.add_argument("--epsilon", type=float, default=0.20)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--batch-size", type=int, default=256)
    args = ap.parse_args()

    parts = [load(args.base)]
    for i, v in enumerate(VARIANTS):
        model = load_checkpoint(os.path.join(args.ckpt, f"wm_{v}_s{args.seed}.pt"))
        ctrl = WMController(model)
        print(f"== on-policy collection with wm_{v} ==")
        d = collect(
            args.episodes_per_variant,
            seed=args.seed + 7000 * args.round + 1000 * i,
            epsilon=args.epsilon,
            random_ep_frac=0.0,
            policy=ctrl,
        )
        parts.append(d)

    agg = merge(parts)
    out_data = args.base.replace(".npz", f"_dagger{args.round}.npz")
    save(agg, out_data)
    print(f"aggregate: {len(agg['vec']):,} steps -> {out_data}")

    for v in VARIANTS:
        print(f"== retrain {v} ==")
        model, history = train_wm(v, agg, epochs=args.epochs, seed=args.seed,
                                  device=args.device, batch_size=args.batch_size)
        save_checkpoint(
            model, os.path.join(args.ckpt, f"wm_{v}_s{args.seed}.pt"),
            extra={"history": history, "dagger_round": args.round},
        )


if __name__ == "__main__":
    main()
