"""Week-4b — train the residual track predictor head (pre-registered in
PAPER_EVIDENCE 2026-11-08). Only head_resid trains; encoder, GRU and every
other head are frozen. Targets: observed track positions at t+k (robot frame
at t+k) minus the analytic constant-velocity extrapolation of the t=0 tracks
converted into that frame via the nominal unicycle rollout of the executed
actions; nearest assignment within 1.5 m; unmatched masked.
Usage (A10):  ~/isaac-venv/bin/python scripts/train_residual.py --out ckpt/iwm_op3b_w4
Reports validation residual RMSE by step against the zero-residual CV baseline.
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch
import torch.nn.functional as F
from drwm.state import K_TRACKS, TRACK_DIM
from drwm.envs.env import ACTIONS
from drwm.train import load_checkpoint

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
H, DT, MATCH = 25, 0.1, 1.5
DATASETS = ["data/iop3b_base.npz", "data/iop3b_boundary.npz", "data/iop3b_clean.npz", "data/iop3b_dagger.npz",
            "data/iop3b_dagger2.npz", "results/w3_mpc_states.npz", "results/w3_states.npz"]
V_CMD = np.array([ACTIONS[a][1] for a in range(len(ACTIONS))]); W_CMD = np.array([ACTIONS[a][2] for a in range(len(ACTIONS))])


def ego_rollout(actions, v0, speed_scale, accel=1.0, brake=3.0):
    """Vectorised nominal unicycle (same as GeometricScorer.rollout_pose): actions (N,H) -> x,y,theta (N,H)."""
    N, Hh = actions.shape
    v = v0.astype(np.float64).copy(); th = np.zeros(N); x = np.zeros(N); y = np.zeros(N)
    X, Y, TH = np.zeros((N, Hh)), np.zeros((N, Hh)), np.zeros((N, Hh))
    for t in range(Hh):
        a = actions[:, t]; vc = V_CMD[a] * speed_scale; w = W_CMD[a]
        v = np.where(vc > v, np.minimum(v + accel * DT, vc), np.maximum(v - brake * DT, vc))
        th = th + w * DT; x = x + v * np.cos(th) * DT; y = y + v * np.sin(th) * DT
        X[:, t], Y[:, t], TH[:, t] = x, y, th
    return X, Y, TH


def build_targets(vec, episode, speed_scale, max_starts=None, seed=0):
    """Returns starts (N,), actions (N,H), target residual (N,H,K,2), mask (N,H,K), present (N,K)."""
    n = len(vec); last = np.zeros(n, dtype=np.int64)
    ends = np.flatnonzero(np.r_[np.diff(episode) != 0, True])
    s = 0
    for e in ends:
        last[s:e + 1] = e; s = e + 1
    starts = np.flatnonzero(last - np.arange(n) >= 2)          # at least 2 future rows
    if max_starts and len(starts) > max_starts:
        starts = np.sort(np.random.default_rng(seed).choice(starts, max_starts, replace=False))
    return starts, last


def sample_batch(vec, action, starts, last, speed_scale, idx):
    """Builds one batch of targets for start indices idx."""
    N = len(idx); t0 = idx
    ks = np.arange(1, H + 1)
    j = np.minimum(t0[:, None] + ks[None] - 1, last[t0][:, None])          # transition rows (absorbing)
    jn = np.minimum(t0[:, None] + ks[None], last[t0][:, None])             # next-state rows
    valid = (t0[:, None] + ks[None]) <= last[t0][:, None]                   # (N,H) inside the episode
    acts = action[j]                                                       # (N,H)
    v0 = vec[t0, 3]
    X, Y, TH = ego_rollout(acts, v0, speed_scale)                           # (N,H)
    rows0 = vec[t0, 8:8 + K_TRACKS * TRACK_DIM].reshape(N, K_TRACKS, TRACK_DIM)
    present = np.any(rows0 != 0, axis=2)                                   # (N,K)
    cv = rows0[:, None, :, 0:2] + rows0[:, None, :, 2:4] * (ks[None, :, None, None] * DT)   # (N,H,K,2) frame t0
    # convert into the robot frame at step k: p' = R(-th) (p - [x,y])
    dx = cv[..., 0] - X[:, :, None]; dy = cv[..., 1] - Y[:, :, None]
    c, s_ = np.cos(-TH)[:, :, None], np.sin(-TH)[:, :, None]
    cvk = np.stack([c * dx - s_ * dy, s_ * dx + c * dy], axis=-1)           # (N,H,K,2)
    obs = vec[jn][..., 8:8 + K_TRACKS * TRACK_DIM].reshape(N, H, K_TRACKS, TRACK_DIM)
    obs_pos = obs[..., 0:2]; obs_present = np.any(obs != 0, axis=3)        # (N,H,K)
    d = np.linalg.norm(cvk[:, :, :, None, :] - obs_pos[:, :, None, :, :], axis=-1)   # (N,H,Kcv,Kobs)
    d = np.where(obs_present[:, :, None, :], d, np.inf)
    nearest = d.argmin(axis=3); dmin = d.min(axis=3)                        # (N,H,K)
    matched = np.take_along_axis(obs_pos, nearest[..., None], axis=2)       # (N,H,K,2)
    resid = matched - cvk
    mask = present[:, None, :] & valid[:, :, None] & (dmin <= MATCH)
    return acts, cvk, resid.astype(np.float32), mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default=os.path.join(ROOT, "ckpt", "iwm_op3b_bc"))
    ap.add_argument("--out", default=os.path.join(ROOT, "ckpt", "iwm_op3b_w4"))
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--speed-scale", type=float, default=0.6)
    ap.add_argument("--max-starts", type=int, default=0); ap.add_argument("--members", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0, help="training seed (head init + data order); Week-4b used 0")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # ---- data
    vecs, acts_all, eps = [], [], []; off = 0
    for f in DATASETS:
        z = np.load(os.path.join(ROOT, f)); vecs.append(z["vec"].astype(np.float32)); acts_all.append(z["action"].astype(np.int64))
        eps.append(z["episode"].astype(np.int64) + off); off += int(z["episode"].max()) + 1
        print(f"  {f}: {len(z['vec'])} rows, {len(np.unique(z['episode']))} episodes", flush=True)
    vec = np.concatenate(vecs); action = np.concatenate(acts_all); episode = np.concatenate(eps)
    starts, last = build_targets(vec, episode, args.speed_scale, args.max_starts or None)
    rng = np.random.default_rng(args.seed); ep_ids = np.unique(episode); val_eps = set(rng.choice(ep_ids, max(1, len(ep_ids) // 10), replace=False).tolist())
    is_val = np.array([episode[s] in val_eps for s in starts]); tr, va = starts[~is_val], starts[is_val]
    print(f"starts train {len(tr)} val {len(va)}; episodes {len(ep_ids)} (val {len(val_eps)})", flush=True)
    # CV baseline RMSE by step on validation
    sq = np.zeros(H); cnt = np.zeros(H)
    for b0 in range(0, len(va), 2048):
        _, _, r, m = sample_batch(vec, action, va, last, args.speed_scale, va[b0:b0 + 2048])
        sq += ((r ** 2).sum(-1) * m).sum(axis=(0, 2)); cnt += m.sum(axis=(0, 2))
    cv_rmse = np.sqrt(sq / np.maximum(cnt, 1)); print("CV baseline val RMSE by step:", cv_rmse.round(3).tolist(), flush=True)
    os.makedirs(args.out, exist_ok=True)
    report = {"cv_val_rmse_by_step": cv_rmse.round(4).tolist(), "n_train_starts": int(len(tr)), "n_val_starts": int(len(va)), "members": []}
    paths = sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))[:args.members]
    for mi, p in enumerate(paths):
        torch.manual_seed(1000 * args.seed + mi); m = load_checkpoint(p, device=dev)
        for prm in m.parameters(): prm.requires_grad_(False)
        for prm in m.head_resid.parameters(): prm.requires_grad_(True)
        opt = torch.optim.AdamW(m.head_resid.parameters(), lr=args.lr, weight_decay=1e-4)
        best = (np.inf, None); hist = []
        for ep in range(args.epochs):
            m.train(); perm = rng.permutation(tr); tl, tn = 0.0, 0; t0 = time.time()
            for b0 in range(0, len(perm), args.batch):
                idx = perm[b0:b0 + args.batch]
                a, _, r, mk = sample_batch(vec, action, tr, last, args.speed_scale, idx)
                vt = torch.as_tensor(vec[idx], device=dev); gt = torch.as_tensor(grid_lookup(idx), device=dev)
                with torch.no_grad():
                    h0 = m.encode(vt, gt)
                out = m.rollout(h0, torch.as_tensor(a, device=dev), decode=False, with_resid=True)["resid"].reshape(len(idx), H, K_TRACKS, 2)
                rt = torch.as_tensor(r, device=dev); mt = torch.as_tensor(mk, device=dev).float()
                loss = ((out - rt) ** 2).sum(-1).mul(mt).sum() / mt.sum().clamp_min(1)
                opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss) * len(idx); tn += len(idx)
            # validation
            m.eval(); vs = np.zeros(H); vc = np.zeros(H)
            with torch.no_grad():
                for b0 in range(0, len(va), 1024):
                    idx = va[b0:b0 + 1024]
                    a, _, r, mk = sample_batch(vec, action, va, last, args.speed_scale, idx)
                    h0 = m.encode(torch.as_tensor(vec[idx], device=dev), torch.as_tensor(grid_lookup(idx), device=dev))
                    out = m.rollout(h0, torch.as_tensor(a, device=dev), decode=False, with_resid=True)["resid"].reshape(len(idx), H, K_TRACKS, 2).cpu().numpy()
                    vs += (((out - r) ** 2).sum(-1) * mk).sum(axis=(0, 2)); vc += mk.sum(axis=(0, 2))
            vr = np.sqrt(vs / np.maximum(vc, 1)); vloss = float((vs.sum() / max(vc.sum(), 1)))
            hist.append({"epoch": ep + 1, "train_loss": tl / max(tn, 1), "val_mse": vloss, "val_rmse_by_step": vr.round(4).tolist()})
            print(f"member {mi} epoch {ep+1}: train {tl/max(tn,1):.4f} val mse {vloss:.4f} rmse@1/10/25 {vr[0]:.3f}/{vr[9]:.3f}/{vr[24]:.3f} "
                  f"(CV {cv_rmse[0]:.3f}/{cv_rmse[9]:.3f}/{cv_rmse[24]:.3f}) {time.time()-t0:.0f}s", flush=True)
            if vloss < best[0]:
                best = (vloss, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}); best_ep = ep + 1
        ck = torch.load(p, map_location="cpu", weights_only=False); ck["state_dict"] = best[1]; ck["w4_resid"] = {"best_epoch": best_ep, "val_mse": best[0], "train_seed": args.seed}
        torch.save(ck, os.path.join(args.out, os.path.basename(p)))
        report["members"].append({"src": p, "best_epoch": best_ep, "history": hist})
        json.dump(report, open(os.path.join(args.out, "train_report.json"), "w"), indent=1)
    print("TRAIN RESID DONE", flush=True)


# grids are large (256 floats/row); keep them memory-mapped per dataset and look up by global row index
_GRIDS = None
def grid_lookup(idx):
    global _GRIDS
    if _GRIDS is None:
        _GRIDS = np.concatenate([np.load(os.path.join(ROOT, f))["grid"].astype(np.float32) for f in DATASETS])
    return _GRIDS[idx]

if __name__ == "__main__":
    main()
