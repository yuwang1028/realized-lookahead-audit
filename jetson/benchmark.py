"""Edge inference benchmark — runs ON the Jetson. Measures the real hardware
cost of a control decision for each WM configuration, turning the paper's
simulated decide_ms into measured latency / memory / energy.

Pre-registered measurement matrix (see jetson/README.md):
  variant   : full / state / dr         (decode-head cost)
  decode    : on / off                   (deploy-selectively claim)
  ensemble K: 1 / 2 / 3                   (Q3 allocation on real silicon)
  metrics   : per-decision latency p50/p90/p99, peak GPU mem, energy (mJ),
              throughput -> achievable replan frequency f

Discipline: lock clocks (jetson_clocks), fix power mode, warm up before
timing (first calls include CUDA init + clock ramp), sample power via
tegrastats in a side thread, report thermal state so throttling is visible.

Usage (on Jetson):
  sudo jetson_clocks && sudo nvpmodel -q     # record mode
  python3 benchmark.py --ckpt-dir ckpt --reps 1000 --out results/jetson.json
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import torch

from drwm.controller import WMController, ControllerConfig
from drwm.train import load_checkpoint
from drwm.state import VEC_DIM, GRID_DIM


# ----------------------------------------------------------------- power
class PowerSampler(threading.Thread):
    """Sample board power from tegrastats (mW) until stopped."""
    def __init__(self, period_ms=50):
        super().__init__(daemon=True)
        self.period_ms = period_ms
        self.samples = []       # (t, milliwatts)
        self._stop = threading.Event()

    def run(self):
        try:
            p = subprocess.Popen(
                ["tegrastats", "--interval", str(self.period_ms)],
                stdout=subprocess.PIPE, text=True)
        except FileNotFoundError:
            return
        for line in p.stdout:
            if self._stop.is_set():
                break
            mw = self._parse_power(line)
            if mw is not None:
                self.samples.append((time.time(), mw))
        p.terminate()

    @staticmethod
    def _parse_power(line):
        # tegrastats power fields vary by board: VDD_IN, POM_5V_IN, VDD_GPU_SOC...
        import re
        for key in ("VDD_IN", "POM_5V_IN", "VDD_GPU_SOC"):
            m = re.search(rf"{key} (\d+)mW", line)
            if m:
                return int(m.group(1))
        return None

    def stop(self):
        self._stop.set()

    def avg_mw(self, t0, t1):
        w = [mw for t, mw in self.samples if t0 <= t <= t1]
        return float(np.mean(w)) if w else float("nan")


def thermal_state():
    out = {}
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            out[os.path.dirname(z).split("/")[-1]] = int(open(z).read()) / 1000.0
        except Exception:
            pass
    return out


# ----------------------------------------------------------------- bench
def make_state(device):
    return {"vec": np.random.randn(VEC_DIM).astype(np.float32),
            "grid": (np.random.rand(GRID_DIM) > 0.9).astype(np.float32)}


def time_controller(ctrl, reps, warmup=100):
    state = make_state(ctrl.cfg.device)
    for _ in range(warmup):
        ctrl.act(state)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    lat = np.empty(reps)
    t_start = time.time()
    for i in range(reps):
        t0 = time.perf_counter()
        ctrl.act(state)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat[i] = (time.perf_counter() - t0) * 1000.0   # ms
    t_end = time.time()
    return lat, t_start, t_end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", type=str, default="ckpt")
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--out", type=str, default="results/jetson.json")
    ap.add_argument("--device", type=str,
                    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = args.device

    # one checkpoint per variant (param-matched widths from configs/default.yaml)
    variants = {}
    for v in ("full", "state", "dr"):
        hits = sorted(glob.glob(os.path.join(args.ckpt_dir, f"*{v}*s0.pt")))
        if hits:
            variants[v] = hits[0]
    if not variants:
        raise SystemExit(f"no checkpoints found under {args.ckpt_dir}")

    pw = PowerSampler()
    pw.start()
    time.sleep(1.0)
    results = {"device": dev, "reps": args.reps,
               "thermal_start": thermal_state(), "configs": []}

    for v, path in variants.items():
        base = load_checkpoint(path, device=dev)
        for decode in (True, False):
            for K in (1, 2, 3):
                members = [load_checkpoint(path, device=dev) for _ in range(K)]
                cfg = ControllerConfig(horizon=15, device=dev, bench_decode=decode)
                ctrl = WMController(members, cfg)
                lat, t0, t1 = time_controller(ctrl, args.reps)
                mem = (torch.cuda.max_memory_allocated() / 1e6
                       if dev == "cuda" else float("nan"))
                if dev == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                avg_mw = pw.avg_mw(t0, t1)
                decisions_per_s = args.reps / (t1 - t0)
                row = {
                    "variant": v, "decode": decode, "K": K,
                    "lat_p50_ms": float(np.percentile(lat, 50)),
                    "lat_p90_ms": float(np.percentile(lat, 90)),
                    "lat_p99_ms": float(np.percentile(lat, 99)),
                    "peak_mem_mb": mem,
                    "avg_power_mw": avg_mw,
                    "energy_mj_per_decision": (avg_mw * (t1 - t0) / args.reps),
                    "throughput_hz": decisions_per_s,
                    "max_replan_hz": min(decisions_per_s, 1000.0 /
                                         max(np.percentile(lat, 90), 1e-6)),
                }
                results["configs"].append(row)
                print(f"{v:5s} decode={int(decode)} K={K}  "
                      f"p50={row['lat_p50_ms']:.2f}ms p90={row['lat_p90_ms']:.2f}ms "
                      f"mem={mem:.0f}MB {avg_mw:.0f}mW "
                      f"{row['energy_mj_per_decision']:.1f}mJ", flush=True)

    results["thermal_end"] = thermal_state()
    pw.stop()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
