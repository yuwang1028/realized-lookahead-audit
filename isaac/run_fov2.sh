#!/bin/bash
# Q2 observability analysis — pre-registered FOV rerun (PAPER_EVIDENCE 2026-10-21).
# Two streams on one A10: stream A = plain cells, stream B = aware cells + ablations.
# Usage: bash run_fov2.sh A   |   bash run_fov2.sh B
set -x
cd ~/drwm/isaac
export PYTHONPATH=~/drwm/src OMNI_KIT_ACCEPT_EULA=YES
PY="xvfb-run -a $HOME/isaac-venv/bin/python run_validation.py --op 3 --episodes 60 --est-vel --log-visibility"
if [ "$1" = "A" ]; then
  for fov in 87 105 120 135 150 180; do
    $PY --fov $fov --tag _fov2_${fov}_plain > ~/fov2_${fov}_plain.log 2>&1
  done
  echo "STREAM A DONE"
else
  for fov in 87 105 120 135 150 180; do
    $PY --fov $fov --governor --rotate-escape --tag _fov2_${fov}_aware > ~/fov2_${fov}_aware.log 2>&1
  done
  for fov in 120 180; do
    $PY --fov $fov --governor --tag _fov2_${fov}_govonly > ~/fov2_${fov}_govonly.log 2>&1
    $PY --fov $fov --rotate-escape --skip-reactive --tag _fov2_${fov}_rotonly > ~/fov2_${fov}_rotonly.log 2>&1
  done
  echo "STREAM B DONE"
fi
