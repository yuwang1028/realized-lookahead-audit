#!/bin/bash
# Experiment 3 — FOV dose-response at OP3b (op index 3), pre-registered.
# 20 cells: FOV x {plain, aware}; + 8 cells: replan 5 at FOV 87 / 360.
# Each cell runs both controllers (Reactive, MPC) for 40 episodes.
export PYTHONPATH=~/drwm/src OMNI_KIT_ACCEPT_EULA=YES
cd ~/drwm/isaac
EP=40
run() {  # tag, extra args...
  tag=$1; shift
  echo "### START $tag $(date)"
  xvfb-run -a ~/isaac-venv/bin/python run_validation.py --op 3 --episodes $EP \
      --sensor lidar --est-vel --tag "$tag" "$@" > ~/fov_$tag.log 2>&1
  grep -E "reactive:|mpc:|OP DONE|Traceback" ~/fov_$tag.log | tail -4
}
for fov in 87 360 120 180 60; do
  run "_fov${fov}"        --fov $fov
  run "_fov${fov}_aware"  --fov $fov --governor --rotate-escape
done
for fov in 87 360; do
  run "_fov${fov}_r5"        --fov $fov --replan 5
  run "_fov${fov}_r5_aware"  --fov $fov --replan 5 --governor --rotate-escape
done
echo "### FOV CHAIN DONE $(date)"
