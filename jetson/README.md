# Jetson edge-inference benchmark

Turns the paper's simulated `decide_ms` into measured latency / memory /
energy on real edge silicon. NOT closed-loop robot control — inference cost
of one control decision per WM configuration.

## Why it matters to the paper
- **Q3 allocation on real silicon**: the K×f Pareto frontier under a true
  power envelope (replaces Mac ms).
- **Deploy-selectively, quantified on edge**: latency saved by dropping the
  decode heads (decode on vs off).
- **Resource-constrained made literal**: the "compute sets decision latency"
  term in the Q1 law gets hardware numbers.

## Pre-registered expectations (write before running)
- latency dr < state < full (decode-head cost)
- decode-off collapses the three toward equal latency (decode heads are a
  train-time-only cost)
- INT8 ≈ 2–4× faster than FP32 (accuracy delta TBD, measure it)
- energy ordering follows latency

## Protocol (discipline)
1. Record board + mode: `sudo nvpmodel -q`, note Jetson model (Nano / Orin
   Nano / AGX Orin — numbers are meaningless without it).
2. Lock clocks: `sudo jetson_clocks`.
3. Warm up before timing (first calls include CUDA init + clock ramp) — the
   script does 100 warmup calls.
4. Power via `tegrastats` in a side thread; report thermal zones at start and
   end so throttling is visible.
5. `python3 benchmark.py --ckpt-dir ckpt --reps 1000 --out results/jetson.json`

## Backends (in order of effort)
- **PyTorch-GPU** (benchmark.py): the relative-latency and decode-drop table.
  Works if torch-for-Jetson is installed. Start here.
- **ONNX → TensorRT FP16/INT8** (export_trt.py, TODO): the absolute
  edge-feasibility + quantization table. The GRU rollout loop exports as a
  fixed-horizon unroll; the per-candidate batch is static (49 candidates ×
  H=15), so no dynamic shapes needed.

## Analysis
`analyze.py` (TODO) joins measured latency with the sim success curves:
achievable f = min(throughput, 1000/p90_latency); plot success(B) where the
compute budget B is now real Jetson ms, and the K×f frontier at fixed power.
