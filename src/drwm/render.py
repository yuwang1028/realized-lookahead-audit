"""Episode visualization: trajectory summary PNGs and animated GIFs.

render_episode() runs a controller in the env while recording every frame,
then writes:
  <out>_traj.png  — one figure: walls, agent paths, robot path colored by
                    action, collision/goal markers
  <out>.gif       — animation with the live scan, tracks, and action label
"""
from __future__ import annotations

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation

from .envs.env import ACTIONS, DynamicNavEnv, EnvConfig, REOBSERVE
from .state import ObstacleTracker, build_state

ACTION_COLORS = {
    0: "#2a9d8f", 1: "#8ab17d", 2: "#8ab17d", 3: "#e9c46a",
    4: "#e76f51", 5: "#f4a261", 6: "#f4a261", 7: "#9b5de5",
}


def _draw_static(ax, layout):
    for x1, y1, x2, y2 in layout.walls:
        ax.plot([x1, x2], [y1, y2], color="#333333", lw=1.5)
    ax.plot(*layout.goal, marker="*", ms=18, color="#f9c74f", mec="#333", zorder=5)
    ax.set_aspect("equal")
    xmin, ymin, xmax, ymax = layout.bounds
    ax.set_xlim(xmin - 0.5, xmax + 0.5)
    ax.set_ylim(ymin - 0.5, ymax + 0.5)


def render_episode(
    controller,
    out_prefix: str,
    env_cfg: EnvConfig | None = None,
    seed: int = 0,
    needs_obs: bool = False,
    replan_interval: int = 1,
    gif: bool = True,
    gif_stride: int = 2,
) -> dict:
    env = DynamicNavEnv(env_cfg or EnvConfig(), seed=seed)
    obs = env.reset(seed=seed)
    tracker = ObstacleTracker(dt=env.cfg.dt)
    tracker.update(obs["detections"])

    frames = []
    done, step, action = False, 0, 4
    while not done:
        if step % replan_interval == 0:
            state = build_state(obs, tracker)
            action = controller.act(state, obs) if needs_obs else controller.act(state)
        frames.append({
            "pose": env.pose.copy(),
            "agents": [(a.pos.copy(), a.radius) for a in env.layout.agents],
            "scan": obs["scan"].copy(),
            "action": action,
        })
        obs, _r, done, info = env.step(action)
        tracker.update(obs["detections"],
                       substeps=env.cfg.reobserve_substeps if action == REOBSERVE else 1)
        step += 1
    layout = env.layout

    # ---- trajectory summary PNG
    fig, ax = plt.subplots(figsize=(9, 9 * (layout.bounds[3] / layout.bounds[2] + 0.1)))
    _draw_static(ax, layout)
    for i in range(len(layout.agents)):
        pts = np.array([f["agents"][i][0] for f in frames])
        ax.plot(pts[:, 0], pts[:, 1], color="#b56576", lw=1, alpha=0.6)
        ax.plot(*pts[-1], "o", color="#b56576", ms=8)
    for f0, f1 in zip(frames, frames[1:]):
        ax.plot([f0["pose"][0], f1["pose"][0]], [f0["pose"][1], f1["pose"][1]],
                color=ACTION_COLORS[f0["action"]], lw=2.5)
    end = frames[-1]["pose"]
    outcome = "success" if info["success"] else ("collision" if info["collision"] else "timeout")
    ax.plot(end[0], end[1], "X" if outcome == "collision" else "o",
            ms=14, color="#d62828" if outcome == "collision" else "#2a9d8f", zorder=6)
    handles = [plt.Line2D([0], [0], color=c, lw=3) for c in
               ["#2a9d8f", "#8ab17d", "#e9c46a", "#e76f51", "#f4a261", "#9b5de5"]]
    ax.legend(handles, ["forward", "turn", "slow", "stop", "rotate", "reobserve"],
              loc="upper left", fontsize=8, ncol=3)
    ax.set_title(f"{layout.name}  |  {outcome}  |  t={info['time']:.1f}s")
    fig.tight_layout()
    fig.savefig(f"{out_prefix}_traj.png", dpi=140)
    plt.close(fig)

    # ---- animation GIF
    if gif:
        sub = frames[::gif_stride]
        fig, ax = plt.subplots(figsize=(7, 7 * (layout.bounds[3] / layout.bounds[2] + 0.1)))
        _draw_static(ax, layout)
        robot_dot, = ax.plot([], [], "o", ms=10, color="#264653", zorder=6)
        heading, = ax.plot([], [], "-", lw=2, color="#264653", zorder=6)
        agent_dots = [ax.plot([], [], "o", ms=9, color="#b56576", zorder=5)[0]
                      for _ in layout.agents]
        scan_pts, = ax.plot([], [], ".", ms=2, color="#4a4e69", alpha=0.5)
        label = ax.set_title("")

        n_beams = len(frames[0]["scan"])
        rel_angles = np.linspace(-np.pi, np.pi, n_beams, endpoint=False)

        def update(i):
            f = sub[i]
            x, y, th = f["pose"]
            robot_dot.set_data([x], [y])
            heading.set_data([x, x + 0.5 * np.cos(th)], [y, y + 0.5 * np.sin(th)])
            for dot, (p, _r) in zip(agent_dots, f["agents"]):
                dot.set_data([p[0]], [p[1]])
            ang = th + rel_angles
            r = f["scan"]
            scan_pts.set_data(x + r * np.cos(ang), y + r * np.sin(ang))
            label.set_text(f"t={i * gif_stride * 0.1:.1f}s  action={ACTIONS[f['action']][0]}")
            return []

        ani = animation.FuncAnimation(fig, update, frames=len(sub), interval=100)
        ani.save(f"{out_prefix}.gif", writer=animation.PillowWriter(fps=10))
        plt.close(fig)

    return {"outcome": outcome, "time": info["time"], "frames": len(frames)}
