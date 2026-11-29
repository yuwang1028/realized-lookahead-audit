"""Figure 2 (measurement framework): how the foresight gain is measured.
Not an architecture. One observation contract, two training-free
instruments, paired episodes under a held-action interval, a closed-loop
success difference; then the learned world model and the edge budget as
second-stage evaluations on the same contract. Emits SVG + draw.io + PDF."""
from diagram import Scene, INK, MUTED, ROLE
S = Scene(330, 246, "framework")
# ---------- stage 1: the measurement ----------
S.box(6, 6, 318, 150, "", role="panel", r=8, lw=0.8)
S.text(14, 18, "Stage 1 · the measurement (training-free)", fs=8.5, bold=True, color=INK)
obs = S.box(14, 30, 302, 24, "same observation contract: lidar / depth → detections → tracker (constant velocity)", role="obs", fs=6.8)
rea = S.box(14, 66, 140, 36, "reference planner\nVFH-style reactive, braking-aware", role="react", fs=6.8)
mpc = S.box(176, 66, 140, 36, "lookahead planner\nnominal MPC, hazards extrapolated", role="recv", fs=6.8)
S.arrow([(84, 54), (84, 66)]); S.arrow([(246, 54), (246, 66)])
pair = S.box(14, 112, 302, 20, "paired episodes · identical seeds · actions held for  τ_decide  between replans", role="plain", fs=6.6)
S.arrow([(84, 102), (84, 112)]); S.arrow([(246, 102), (246, 112)])
gain = S.box(60, 138, 210, 14, "realized value of lookahead   Δ = success(planner) − success(reference)", role="gain", fs=6.8, bold=True)
S.arrow([(165, 132), (165, 138)])
# ---------- stage 2 & 3 ----------
S.box(6, 162, 156, 62, "", role="panel", r=8, lw=0.8, dashed=True)
S.text(14, 174, "Stage 2 · realization", fs=8, bold=True, color=ROLE["learn"][1])
S.box(14, 184, 140, 34, "learned predictor on the\nsame contract → does it recover Δ?", role="learn", fs=6.6)
S.box(168, 162, 156, 62, "", role="panel", r=8, lw=0.8, dashed=True)
S.text(176, 174, "Stage 3 · edge budget", fs=8, bold=True, color=ROLE["edge"][1])
S.box(176, 184, 140, 34, "measured inference latency + imposed\n15 ms/step allocation → evaluated replan rate", role="edge", fs=6.2)
# ---------- experimental dimensions ----------
S.text(14, 230, "swept dimensions", fs=7.2, color=MUTED, italic=True)
S.box(86, 222, 74, 18, "Physics\ncommitment · hazard speed", role="plain", fs=5.8)
S.box(166, 222, 74, 18, "Information\nfield of view · recency", role="plain", fs=5.8)
S.box(246, 222, 74, 18, "Compute\nK · f · latency", role="plain", fs=5.8)
S.text(165, 243, "every number closed-loop, paired by seed, with bootstrap intervals", fs=6.6, color=MUTED, anchor="middle", italic=True)
S.save("fig2_framework")
