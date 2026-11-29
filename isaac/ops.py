"""The four operating points, with pre-registered predictions.

speed_cap / hazard_speed choose the regime; brake authority comes from the
CALIBRATED robot (calibrate.py fits a_brake, v_max from hard-stop runs) —
OP2's commitment deficit is created by raising speed against fixed braking
authority, not by editing physics.
"""
from dataclasses import dataclass, field


@dataclass
class OpConfig:
    name: str
    speed_cap: float          # m/s multiplier ceiling for linear commands
    hazard_speed: float       # kinematic mover speed, m/s
    replan_interval: int      # decisions held this many control steps
    prediction: str
    detect_range: float = 8.0
    max_time: float = 120.0
    goal: tuple = (18.5, 2.0)
    n_hazards: int = 2  # 2D corridor parity (1-2 agents)
    max_wheel_effort: float = 400.0  # high: turning must overcome caster friction
    accel_limit: float = 1.0   # m/s^2 command ramp up (motor-controller style)
    brake_limit: float = 3.0   # m/s^2 command ramp down -> commitment distance


OPS = [
    OpConfig("OP1_reactive_sufficient", speed_cap=0.5, hazard_speed=0.4,
             replan_interval=1, brake_limit=3.0,
             prediction="gain(MPC-reactive) < 0.10 — neither deficit binds"),
    OpConfig("OP2_commitment_deficit", speed_cap=1.8, hazard_speed=0.4,
             replan_interval=1, brake_limit=0.8,
             prediction="gain large — cannot stop within detection envelope"),
    OpConfig("OP3_evasion_deficit", speed_cap=0.6, hazard_speed=1.2,
             replan_interval=1, brake_limit=3.0,
             prediction="gain large — hazards outrun maneuvering authority "
                        "(the surprising arm; its reproduction carries the "
                        "most external validity)"),
    OpConfig("OP3b_evasion_gain", speed_cap=0.6, hazard_speed=0.9,
             replan_interval=1, brake_limit=3.0,
             prediction="gain large — 1.5x hazard/robot ratio, the 2D "
                        "peak-gain column; OP3 at 2.0x lands in the "
                        "capability-ceiling corner instead"),
    OpConfig("OP4_compute_constrained", speed_cap=1.8, hazard_speed=0.4,
             replan_interval=5, brake_limit=0.8,
             prediction="MPC degrades vs OP2 under staleness; reactive "
                        "barely moves"),
]
