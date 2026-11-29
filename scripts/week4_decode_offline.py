"""Week-4 Step 2 — offline decode test (pre-registered in PAPER_EVIDENCE).

For every collected state (learner-visited w3_states / MPC-collected
w3_mpc_states) roll all 48 two-phase candidates through the 5 "state"
members with decode=True, read the DECODED track rows (rel pos, rel vel,
radius) at every rollout step, compute the dynamic clearance
    clear_k(t) = ||decoded rel-pos_k(t)|| - radius_k   (running min over t, k)
and the static clearance from the analytic rollout against the current grid,
and compare min(static, dynamic) with the stored analytic ramp labels.
No training. CPU is fine (batched GRU rollouts).

Outputs (results/week4_decode_offline.json):
  per dataset: candidate-level corr with analytic ramp (per state, mean +
  episode-clustered CI), gate recall on analytically-infeasible candidates
  (ramp == 1 <=> clearance < hard), false-reject on feasible, decoded track
  position RMSE vs the analytic constant-velocity extrapolation by rollout
  step (the quantity Step 1's sigma* is compared with), and the same for the
  ensemble mean vs single members.
Usage: ~/ICLR/.venv2d/bin/python scripts/week4_decode_offline.py [--limit N]
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
import torch
from drwm.controller import GeometricScorer, candidate_sequences, REOBSERVE
from drwm.state import K_TRACKS, TRACK_DIM, GRID_SIZE, GRID_EXTENT
from drwm.train import load_checkpoint
from drwm.envs.env import ACTIONS
ACTIONS_W = {a: ACTIONS[a][2] for a in ACTIONS}

HARD, SOFT, ROBOT_R = 0.38, 0.70, 0.30
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")


def decoded_tracks(state_pred):
    """state_pred: (B, C, T, 32) decoded vecs -> rel pos (B,C,T,K,2), radius (B,C,T,K), present mask."""
    rows = state_pred[..., 8:8 + K_TRACKS * TRACK_DIM].reshape(*state_pred.shape[:-1], K_TRACKS, TRACK_DIM)
    pos, vel, rad = rows[..., 0:2], rows[..., 2:4], rows[..., 4]
    return pos, vel, rad


def analytic_future(vec, T, dt=0.1):
    """Constant-velocity extrapolation of the INPUT tracks in the robot frame at t=0: (T,K,2), present (K,)."""
    rows = vec[8:8 + K_TRACKS * TRACK_DIM].reshape(K_TRACKS, TRACK_DIM)
    present = np.any(rows != 0, axis=1)
    steps = np.arange(1, T + 1)[:, None, None] * dt
    return rows[None, :, 0:2] + rows[None, :, 2:4] * steps, rows[:, 4], present


def static_clearance(scorer, seqs, vec, grid, v0):
    """Running-min static clearance per candidate (C,T) from the analytic unicycle rollout vs current grid, tracks excluded."""
    g = grid.reshape(GRID_SIZE, GRID_SIZE); cell = GRID_EXTENT / GRID_SIZE
    occ = np.argwhere(g > 0.5)
    C, T = seqs.shape
    out = np.full((C, T), np.inf)
    if not len(occ):
        return out
    pts = (occ[:, ::-1] + 0.5) * cell - GRID_EXTENT / 2
    rows = vec[8:8 + K_TRACKS * TRACK_DIM].reshape(K_TRACKS, TRACK_DIM)
    static = np.ones(len(pts), bool)
    for r in rows:
        if np.any(r):
            static &= np.linalg.norm(pts - r[:2], axis=-1) > 0.75
    if not static.any():
        return out
    P = pts[static]
    for i, s in enumerate(seqs):
        traj = scorer.rollout_pose(s, v0=v0)
        d = np.linalg.norm(traj[:, None, :] - P[None], axis=-1).min(axis=1)
        out[i] = np.minimum.accumulate(d)
    return out


def analyse(ds_name, vec_all, grid_all, ramp_all, ep_all, seqs, members, scorer, args):
    N = len(vec_all); C, T = seqs.shape
    seqs_t = torch.as_tensor(seqs)
    # In the robot frame the analytic scorer's clearance to a track is ||traj_t - future_t|| - r;
    # the decoded state gives the track's position RELATIVE TO THE ROBOT at step t directly.
    rec = dict(n=N, corr=[], ep=[], recall_hit=[0, 0], falsereject=[0, 0], recall_hit_mem=[0, 0],
               pos_err_sq=np.zeros(T), pos_err_n=np.zeros(T), pos_err_sq_mem=np.zeros(T),
               pos_err_sq_matched=np.zeros(T), clear_abs_err=np.zeros(T), clear_err_n=np.zeros(T),
               dyn_gate_agree=[0, 0], hard_dec_rate_decoded=[], hard_dec_rate_analytic=[],
               dyn_recall=[0, 0], dyn_falsereject=[0, 0], dyn_corr=[], static_binding=[0, 0], vanish=[0, 0])
    t0 = time.time()
    B = 64
    for b0 in range(0, N, B):
        sl = slice(b0, min(N, b0 + B)); vec = vec_all[sl]; grid = grid_all[sl]; nb = len(vec)
        with torch.no_grad():
            vt = torch.as_tensor(vec); gt = torch.as_tensor(grid)
            preds = []
            for m in members:
                h0 = m.encode(vt, gt)                                   # (nb, L)
                h0 = h0.unsqueeze(1).expand(nb, C, h0.shape[-1]).reshape(nb * C, -1)
                out = m.rollout(h0, seqs_t.repeat(nb, 1), decode=True, with_resid=(args.mode == "resid"))
                preds.append((out["resid"] if args.mode == "resid" else out["state"]).reshape(nb, C, T, -1).numpy())
        preds = np.stack(preds)                                          # (M, nb, C, T, 32) or (M, nb, C, T, K*2)
        mean_pred = preds.mean(0)
        if args.mode == "resid":
            # positions = frame-converted CV extrapolation + residual; radius = the t=0 radius
            pos_m = np.zeros((nb, C, T, K_TRACKS, 2)); pos_each = np.zeros((len(members), nb, C, T, K_TRACKS, 2)); rad_m = np.zeros((nb, C, T, K_TRACKS))
            for i in range(nb):
                rows0 = vec[i, 8:8 + K_TRACKS * TRACK_DIM].reshape(K_TRACKS, TRACK_DIM); v0 = float(vec[i, 3])
                cv0 = rows0[None, :, 0:2] + rows0[None, :, 2:4] * (np.arange(1, T + 1)[:, None, None] * 0.1)
                for ci, s_ in enumerate(seqs):
                    tr = scorer.rollout_pose(s_, v0=v0); th = np.cumsum([ACTIONS_W[int(a)] * 0.1 for a in s_])
                    dx = cv0[..., 0] - tr[:, None, 0]; dy = cv0[..., 1] - tr[:, None, 1]
                    c_, sn = np.cos(-th)[:, None], np.sin(-th)[:, None]
                    cvk = np.stack([c_ * dx - sn * dy, sn * dx + c_ * dy], axis=-1)
                    pos_m[i, ci] = cvk + mean_pred[i, ci].reshape(T, K_TRACKS, 2)
                    pos_each[:, i, ci] = cvk[None] + preds[:, i, ci].reshape(len(members), T, K_TRACKS, 2)
                rad_m[i] = rows0[None, None, :, 4]
        else:
            pos_m, _, rad_m = decoded_tracks(mean_pred)                     # (nb,C,T,K,2), (nb,C,T,K)
            pos_each, _, _ = decoded_tracks(preds)                          # (M,nb,C,T,K,2)
        for i in range(nb):
            v = vec[i]; v0 = float(v[3])
            fut, rad0, present = analytic_future(v, T)                  # (T,K,2)
            if not present.any():
                continue                                                # no tracked hazard: nothing to compare
            # analytic dynamic clearance per candidate (C,T): robot traj (C,T,2) vs future (T,K,2)
            trajs = np.stack([scorer.rollout_pose(s, v0=v0) for s in seqs])   # (C,T,2)
            d_an = np.linalg.norm(trajs[:, :, None, :] - fut[None], axis=-1) - rad0[None, None]   # (C,T,K)
            d_an = np.where(present[None, None], d_an, np.inf)
            dyn_an = np.minimum.accumulate(d_an.min(axis=2), axis=1)   # (C,T)
            # decoded dynamic clearance: ||decoded rel pos|| - decoded radius, only for tracks present at t=0
            d_de = np.linalg.norm(pos_m[i], axis=-1) - np.clip(rad_m[i], 0.05, 1.0)             # (C,T,K)
            d_de = np.where(present[None, None], d_de, np.inf)
            dyn_de = np.minimum.accumulate(d_de.min(axis=2), axis=1)
            stat = static_clearance(scorer, seqs, v, grid[i], v0)
            cl_an_t = np.minimum(stat, dyn_an); cl_de_t = np.minimum(stat, dyn_de)          # (C,T) running-min clearances
            fin = np.isfinite(cl_an_t) & np.isfinite(cl_de_t)
            rec["clear_abs_err"] += np.where(fin, np.abs(cl_an_t - cl_de_t), 0).sum(axis=0); rec["clear_err_n"] += fin.sum(axis=0)
            cl_an = cl_an_t[:, -1]; cl_de = cl_de_t[:, -1]
            ramp_an = np.where(cl_an < HARD, 1.0, np.clip((SOFT - cl_an) / (SOFT - HARD), 0, 1))
            ramp_de = np.where(cl_de < HARD, 1.0, np.clip((SOFT - cl_de) / (SOFT - HARD), 0, 1))
            if ramp_an.std() > 1e-6 and ramp_de.std() > 1e-6:
                rec["corr"].append(float(np.corrcoef(ramp_an, ramp_de)[0, 1])); rec["ep"].append(int(ep_all[sl][i]))
            inf_an = cl_an < HARD; inf_de = cl_de < HARD
            # DYNAMIC-ONLY view: pairs where the static term is NOT binding (static >= hard), so the gate decision
            # rests on the track prediction alone
            dstat = stat[:, -1]; free = dstat >= HARD
            da, dd = dyn_an[:, -1], dyn_de[:, -1]
            rec["static_binding"][0] += int((~free).sum()); rec["static_binding"][1] += int(len(free))
            if free.any():
                ia, idd = da[free] < HARD, dd[free] < HARD
                rec["dyn_recall"][0] += int((ia & idd).sum()); rec["dyn_recall"][1] += int(ia.sum())
                rec["dyn_falsereject"][0] += int((~ia & idd).sum()); rec["dyn_falsereject"][1] += int((~ia).sum())
                ra = np.where(da[free] < HARD, 1.0, np.clip((SOFT - da[free]) / (SOFT - HARD), 0, 1))
                rd = np.where(dd[free] < HARD, 1.0, np.clip((SOFT - dd[free]) / (SOFT - HARD), 0, 1))
                if ra.std() > 1e-6 and rd.std() > 1e-6:
                    rec["dyn_corr"].append(float(np.corrcoef(ra, rd)[0, 1]))
            # decoded slots that "vanish" (norm < 0.1 m) for tracks present at t=0, over all candidates/steps
            nz = np.linalg.norm(pos_m[i][..., present, :], axis=-1)
            rec["vanish"][0] += int((nz < 0.1).sum()); rec["vanish"][1] += int(nz.size)
            rec["recall_hit"][0] += int((inf_an & inf_de).sum()); rec["recall_hit"][1] += int(inf_an.sum())
            rec["falsereject"][0] += int((~inf_an & inf_de).sum()); rec["falsereject"][1] += int((~inf_an).sum())
            rec["hard_dec_rate_decoded"].append(float(inf_de.mean())); rec["hard_dec_rate_analytic"].append(float(inf_an.mean()))
            # ensemble-member gate (any member says infeasible) for reference
            d_mem = np.linalg.norm(pos_each[:, i], axis=-1) - 0.3                                  # (M,C,T,K) approx radius
            d_mem = np.where(present[None, None, None], d_mem, np.inf).min(axis=3).min(axis=2)       # (M,C)
            inf_mem = (d_mem < HARD).any(axis=0)
            rec["recall_hit_mem"][0] += int((inf_an & inf_mem).sum()); rec["recall_hit_mem"][1] += int(inf_an.sum())
            # decoded track position error vs constant-velocity extrapolation, by step (tracks present only)
            # Note: the analytic future is in the t=0 robot frame while decoded positions are in the robot frame
            # at step t; convert the analytic future into the step-t frame using the candidate's rolled pose.
            for ci in range(0, C, 7):                                  # subsample candidates for the RMSE (every 7th)
                traj = trajs[ci]; head = np.zeros(T)
                # recover heading from the unicycle rollout: integrate w of the sequence
                from drwm.envs.env import ACTIONS
                th = 0.0
                for t in range(T):
                    th += ACTIONS[int(seqs[ci, t])][2] * 0.1; head[t] = th
                rel = fut - traj[:, None, :]                             # (T,K,2) in t=0 frame
                c, s = np.cos(-head), np.sin(-head)
                rel_t = np.stack([c[:, None] * rel[..., 0] - s[:, None] * rel[..., 1],
                                  s[:, None] * rel[..., 0] + c[:, None] * rel[..., 1]], axis=-1)
                err = np.linalg.norm(pos_m[i, ci] - rel_t, axis=-1)[:, present]     # (T, Kp)
                rec["pos_err_sq"] += (err ** 2).sum(axis=1); rec["pos_err_n"] += present.sum()
                # nearest-assignment error (decoded track slots may reorder): each analytic track to its nearest decoded slot
                dm = np.linalg.norm(pos_m[i, ci][:, None, :, :] - rel_t[:, :, None, :], axis=-1)   # (T, K_an, K_de)
                rec["pos_err_sq_matched"] += (dm[:, present, :].min(axis=2) ** 2).sum(axis=1)
                err_m = np.linalg.norm(pos_each[:, i, ci] - rel_t[None], axis=-1)[:, :, present]
                rec["pos_err_sq_mem"] += (err_m ** 2).mean(axis=0).sum(axis=1)
        if (b0 // B) % 20 == 0:
            print(f"  [{ds_name}] {min(N, b0 + B)}/{N}  {time.time() - t0:.0f}s", flush=True)
    corr = np.array(rec["corr"]); eps = np.array(rec["ep"])
    def clustered_ci(x, groups, B_=4000, seed=0):
        rng = np.random.default_rng(seed); ug = np.unique(groups); idx = [np.where(groups == g)[0] for g in ug]
        ms = []
        for _ in range(B_):
            pick = rng.integers(0, len(ug), len(ug)); sel = np.concatenate([idx[p] for p in pick]); ms.append(x[sel].mean())
        return float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))
    res = {
        "n_states": N, "n_states_with_tracks": len(rec["hard_dec_rate_decoded"]),
        "corr_mean": float(corr.mean()) if len(corr) else None, "corr_ci": clustered_ci(corr, eps) if len(corr) else None,
        "gate_recall_on_analytic_infeasible": rec["recall_hit"][0] / max(rec["recall_hit"][1], 1),
        "gate_recall_any_member": rec["recall_hit_mem"][0] / max(rec["recall_hit_mem"][1], 1),
        "false_reject_on_analytic_feasible": rec["falsereject"][0] / max(rec["falsereject"][1], 1),
        "n_infeasible_pairs": rec["recall_hit"][1], "n_feasible_pairs": rec["falsereject"][1],
        "frac_candidates_infeasible_analytic": float(np.mean(rec["hard_dec_rate_analytic"])),
        "DYN_frac_pairs_static_binding": rec["static_binding"][0] / max(rec["static_binding"][1], 1),
        "DYN_gate_recall_on_dynamic_infeasible": rec["dyn_recall"][0] / max(rec["dyn_recall"][1], 1),
        "DYN_n_dynamic_infeasible_pairs": rec["dyn_recall"][1],
        "DYN_false_reject_on_dynamic_feasible": rec["dyn_falsereject"][0] / max(rec["dyn_falsereject"][1], 1),
        "DYN_corr_mean": float(np.mean(rec["dyn_corr"])) if rec["dyn_corr"] else None,
        "decoded_slot_vanish_frac": rec["vanish"][0] / max(rec["vanish"][1], 1),
        "frac_candidates_infeasible_decoded": float(np.mean(rec["hard_dec_rate_decoded"])),
        "track_pos_rmse_by_step_mean": np.sqrt(rec["pos_err_sq"] / np.maximum(rec["pos_err_n"], 1)).round(3).tolist(),
        "track_pos_rmse_by_step_member": np.sqrt(rec["pos_err_sq_mem"] / np.maximum(rec["pos_err_n"], 1)).round(3).tolist(),
        "track_pos_rmse_by_step_matched": np.sqrt(rec["pos_err_sq_matched"] / np.maximum(rec["pos_err_n"], 1)).round(3).tolist(),
        "clearance_abs_err_by_step": (rec["clear_abs_err"] / np.maximum(rec["clear_err_n"], 1)).round(3).tolist(),
    }
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="states per dataset (0 = all)")
    ap.add_argument("--ckpt-dir", default=os.path.join(ROOT, "ckpt", "iwm_op3b_bc"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "week4_decode_offline.json"))
    ap.add_argument("--datasets", nargs="+", default=["w3_states", "w3_mpc_states"])
    ap.add_argument("--mode", default="decode", choices=["decode", "resid"], help="resid = analytic CV + learned residual head (Week-4b)")
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() - 1))
    members = [load_checkpoint(p, device="cpu").eval() for p in sorted(glob.glob(os.path.join(args.ckpt_dir, "iwm_state_s*.pt")))]
    print("members", len(members), flush=True)
    # OP3b brake/speed: same as diag_week2 LadderController (brake_limit, speed_cap from ops)
    sys.path.insert(0, os.path.join(ROOT, "isaac")); from ops import OPS; op = OPS[3]
    scorer = GeometricScorer(robot_radius=ROBOT_R, accel=1.0, brake=float(op.brake_limit), speed_scale=op.speed_cap)
    seqs, _ = candidate_sequences(25); seqs = seqs[seqs[:, 0] != REOBSERVE]
    out = {"ckpt": args.ckpt_dir, "members": len(members), "hard": HARD, "soft": SOFT, "mode": args.mode}
    for ds in args.datasets:
        z = np.load(os.path.join(ROOT, "results", f"{ds}.npz"))
        vec, grid, ep = z["vec"], z["grid"], z["episode"]
        if args.limit:
            rng = np.random.default_rng(0); idx = np.sort(rng.choice(len(vec), min(args.limit, len(vec)), replace=False))
            vec, grid, ep = vec[idx], grid[idx], ep[idx]
        out[ds] = analyse(ds, vec, grid, None, ep, seqs, members, scorer, args)
        print(ds, json.dumps(out[ds], indent=1), flush=True)
        json.dump(out, open(args.out, "w"), indent=1)
    print("WEEK4 OFFLINE DONE", flush=True)


if __name__ == "__main__":
    main()
