#!/bin/bash
# Rebuttal Isaac queue (pre-registered PAPER_EVIDENCE 2026-10-21).
#   A: hold-aware reactive baselines at OP2 (idx 1) and OP4 (idx 4), n=100, same seeds.
#   D: observability 2x2 at OP3b (idx 3), 87/120/180 deg, governor OFF, n=60.
# Usage: bash run_rebuttal.sh A   |   bash run_rebuttal.sh D
# Each cell writes results/isaac_q1_op<idx><tag>.json; cells already present are skipped.
set -x
cd ~/drwm/isaac
export PYTHONPATH=~/drwm/src OMNI_KIT_ACCEPT_EULA=YES
PY="xvfb-run -a $HOME/isaac-venv/bin/python run_validation.py --est-vel"
run() { tag=$1; shift; [ -f "results/isaac_q1_op${OPI}${tag}.json" ] && { echo "skip $tag"; return; }; $PY --op $OPI "$@" --tag $tag > ~/reb_op${OPI}${tag}.log 2>&1; }
if [ "$1" = "A" ]; then
  for OPI in 4 1; do
    run _A_hold        --episodes 100 --reactive-variant hold                       # deployed baseline + MPC (same seeds)
    run _A_naive       --episodes 100 --reactive-variant naive       --skip-mpc
    run _A_holdmargin  --episodes 100 --reactive-variant hold-margin --skip-mpc
    run _A_dwa         --episodes 100 --reactive-variant dwa         --skip-mpc
    run _A_vo          --episodes 100 --reactive-variant vo          --skip-mpc
  done
  echo "REBUTTAL A DONE"
else
  OPI=3
  for fov in 87 120 180; do
    run _D_${fov}_nolook   --episodes 60 --fov $fov --log-visibility                                           # VFH, MPC
    run _D_${fov}_look     --episodes 60 --fov $fov --log-visibility --rotate-escape --rotate-escape-reactive  # VFH+look, MPC+look
  done
  echo "REBUTTAL D DONE"
fi
