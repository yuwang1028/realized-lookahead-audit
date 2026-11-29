"""Compose the Isaac Sim apparatus figure from rendered stills:
(a) overview render, (b) funnel close-up with a mover entering from the
robot's blind side, (c) the robot's own forward depth view at that moment.
Usage: python scripts/fig_isaac.py <dir with overview_funnel.png,
funnel_closeup.png, robot_depth_view.png> -> paper/fig/isaac_scene.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

src = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = os.path.join(os.path.dirname(__file__), "..", "paper", "fig", "isaac_scene")
panels = [("overview_funnel.png", "(a) corridor: Carter, boxes, movers (red)"),
          ("funnel_closeup.png", "(b) the funnel: a mover beside the robot"),
          ("robot_depth_view.png", "(c) the robot's 87° depth view, same moment")]

fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.2))
fig.subplots_adjust(left=0.004, right=0.996, top=0.90, bottom=0.01, wspace=0.025)
for ax, (fn, title) in zip(axs, panels):
    p = os.path.join(src, fn)
    if os.path.exists(p):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        target = 16 / 9
        if abs(w / h - target) > 0.02:   # crop to 16:9 so panels align
            if w / h > target:
                nw = int(h * target); im = im.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
            else:
                nh = int(w / target); im = im.crop((0, (h - nh) // 2, w, (h + nh) // 2))
        ax.imshow(im)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#999"); s.set_linewidth(0.6)
    ax.set_title(title, fontsize=6.6, pad=2.5)
fig.savefig(OUT + ".png", dpi=220); fig.savefig(OUT + ".pdf"); fig.savefig(OUT + ".svg")
print("saved", OUT + ".png/.pdf/.svg")
