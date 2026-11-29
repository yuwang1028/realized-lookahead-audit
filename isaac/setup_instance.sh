#!/bin/bash
# One-shot Lambda instance setup for Isaac Sim 4.5 (Lambda Stack 22.04, A10).
# Distilled from the 2026-09 debugging campaign — see README "Porting lessons".
set -e
sudo apt-get update -q
sudo apt-get install -y -q libsm6 libxt6 libglu1-mesa libgl1 libxrandr2 \
    libxinerama1 libxcursor1 libxi6 libvulkan1 vulkan-tools xvfb \
    libnvidia-gl-580-server
python3 -m venv ~/isaac-venv
~/isaac-venv/bin/pip install --upgrade pip -q
~/isaac-venv/bin/pip install "isaacsim[all,extscache]==4.5.0" \
    --extra-index-url https://pypi.nvidia.com
~/isaac-venv/bin/pip install -q requests pillow
echo "verify (expect: deviceName = NVIDIA A10):"
xvfb-run -a vulkaninfo --summary 2>/dev/null | grep deviceName | head -2
echo "SETUP DONE — run everything under: OMNI_KIT_ACCEPT_EULA=YES xvfb-run -a ~/isaac-venv/bin/python ..."
