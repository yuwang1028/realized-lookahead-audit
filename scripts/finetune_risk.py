"""Week-3 Step 2c — fine-tune ONLY head_risk of each ensemble member on
learner-visited states with per-step ramp labels for all 48 candidates.
Encoder, dynamics and every other head are frozen; no new heads; no
architecture change. Hyper-parameters fixed in advance (PAPER_EVIDENCE):
8 epochs, AdamW lr 3e-4, 256 states x 8 random candidates per batch, 10%
of COLLECTION episodes held out for the early-stopping criterion (val BCE);
nothing from the dev gate seeds or the frozen test seeds is touched.
Optionally re-scores the Phase A states (diagnosis only).
Usage: python scripts/finetune_risk.py --states results/w3_states.npz --labels results/w3_labels.npz \
          --ckpt-in ckpt/iwm_op3b_bc --ckpt-out ckpt/iwm_op3b_w3 [--phaseA isaac/results/diag_week3_offline.json]
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
import torch
import torch.nn.functional as F

from drwm.train import load_checkpoint, save_checkpoint

ap = argparse.ArgumentParser()
ap.add_argument("--states", required=True); ap.add_argument("--labels", required=True)
ap.add_argument("--ckpt-in", required=True); ap.add_argument("--ckpt-out", required=True)
ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--batch", type=int, default=256); ap.add_argument("--cands", type=int, default=8)
ap.add_argument("--phaseA", type=str, default="")
args = ap.parse_args()
DEV = "cuda" if torch.cuda.is_available() else "cpu"

ds = [np.load(p) for p in args.states.split(",")]; Ls = [np.load(p) for p in args.labels.split(",")]
seqs = torch.as_tensor(Ls[0]["seqs"], device=DEV)
ramp = np.concatenate([L["ramp"] for L in Ls])                           # (n, 48, H) float16
vec = torch.as_tensor(np.concatenate([d["vec"] for d in ds]), device=DEV)
grid = torch.as_tensor(np.concatenate([d["grid"] for d in ds]), device=DEV)
ep, off = [], 0
for d in ds:                                                             # episode ids disjoint across sources
    ep.append(d["episode"] + off); off = int(ep[-1].max()) + 1
ep = np.concatenate(ep); eps = np.unique(ep)
assert len(ep) == len(ramp) == len(vec)
rng = np.random.default_rng(0)
val_eps = rng.choice(eps, size=max(1, len(eps) // 10), replace=False)
val_mask = np.isin(ep, val_eps); tr_idx = np.where(~val_mask)[0]; va_idx = np.where(val_mask)[0]
print(f"{len(tr_idx)} train states / {len(va_idx)} val states; {len(eps)} episodes; "
      f"frac infeasible candidates {(ramp.max(-1) >= 1).mean():.3f}")
ramp_t = torch.as_tensor(ramp.astype(np.float32), device=DEV)
os.makedirs(args.ckpt_out, exist_ok=True)


def batch_loss(m, idx, cands):
    h0 = m.encode(vec[idx], grid[idx])                                 # (B, latent)
    B = len(idx)
    ci = torch.randint(0, seqs.shape[0], (B, cands), device=DEV)       # random candidates per state
    acts = seqs[ci.reshape(-1)]                                        # (B*c, H)
    out = m.rollout(h0.repeat_interleave(cands, dim=0), acts, decode=False)
    tgt = ramp_t[torch.as_tensor(idx, device=DEV).repeat_interleave(cands), ci.reshape(-1)]
    return F.binary_cross_entropy_with_logits(out["risk"], tgt)


@torch.no_grad()
def val_loss(m):
    m.eval(); tot, n = 0.0, 0
    for s in range(0, len(va_idx), 512):
        idx = va_idx[s:s + 512]; tot += float(batch_loss(m, idx, 16)) * len(idx); n += len(idx)
    return tot / max(n, 1)


summary = {}
for p in sorted(glob.glob(os.path.join(args.ckpt_in, "iwm_state_s*.pt"))):
    name = os.path.basename(p); seed = int(name.split("_s")[-1].split(".")[0])
    torch.manual_seed(seed)
    m = load_checkpoint(p, device=DEV)
    for n_, prm in m.named_parameters():
        prm.requires_grad_(n_.startswith("head_risk"))
    opt = torch.optim.AdamW([q for q in m.parameters() if q.requires_grad], lr=args.lr)
    v0 = val_loss(m); best, best_state, hist = v0, {k: v.clone() for k, v in m.state_dict().items()}, [v0]
    print(f"[{name}] val BCE before {v0:.4f}", flush=True)
    for e in range(args.epochs):
        m.train(); perm = rng.permutation(tr_idx); tl, nb = 0.0, 0
        for s in range(0, len(perm), args.batch):
            idx = perm[s:s + args.batch]
            loss = batch_loss(m, idx, args.cands)
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss); nb += 1
        v = val_loss(m); hist.append(v)
        if v < best:
            best, best_state = v, {k: q.clone() for k, q in m.state_dict().items()}
        print(f"[{name}] epoch {e+1}/{args.epochs} train {tl/max(nb,1):.4f} val {v:.4f}", flush=True)
    m.load_state_dict(best_state)
    save_checkpoint(m, os.path.join(args.ckpt_out, name),
                    extra={"finetune": "week3 head_risk ramp on learner-visited states", "val_hist": hist})
    summary[name] = {"val_before": v0, "val_best": best, "hist": hist}

    if args.phaseA:
        A = json.load(open(args.phaseA)); first = np.array(A["seqs"])[:, 0]; sq = torch.as_tensor(A["seqs"], device=DEV)
        rows = []
        with torch.no_grad():
            m.eval()
            for st in A["states"]:
                v_ = torch.as_tensor(st["vec"], device=DEV).unsqueeze(0); g_ = torch.as_tensor(st["grid"], device=DEV).unsqueeze(0)
                o = m.rollout(m.encode(v_, g_).repeat(len(sq), 1), sq, decode=False)
                r = torch.sigmoid(o["risk"]).max(dim=1).values.cpu().numpy()
                for a in range(7):
                    rows.append((float(r[first == a].min()), 0 if st["true"][str(a)] else 1, st["step"]))
        t = np.array(rows); pos, neg = t[t[:, 1] == 1, 0], t[t[:, 1] == 0, 0]
        auc = (pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()
        late = t[t[:, 2] > 32]; pl, nl = late[late[:, 1] == 1, 0], late[late[:, 1] == 0, 0]
        auc_l = (pl[:, None] > nl[None, :]).mean() + 0.5 * (pl[:, None] == nl[None, :]).mean()
        summary[name]["phaseA"] = {"auc": float(auc), "gate_recall": float((pos >= 0.9).mean()),
                                   "false_reject": float((neg >= 0.9).mean()), "auc_late": float(auc_l),
                                   "gate_recall_late": float((pl >= 0.9).mean())}
        print(f"[{name}] Phase A after finetune: AUC {auc:.3f} gate recall {(pos>=0.9).mean():.2f} "
              f"false-reject {(neg>=0.9).mean():.2f} | late AUC {auc_l:.3f} recall {(pl>=0.9).mean():.2f}", flush=True)
json.dump(summary, open(os.path.join(args.ckpt_out, "finetune_summary.json"), "w"), indent=1)
print("FINETUNE DONE", flush=True)
