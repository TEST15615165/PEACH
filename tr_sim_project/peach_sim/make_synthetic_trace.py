"""Generate a synthetic 'recorded' run for Stage-3 pipeline validation.

This does NOT replace real gameplay logs. It creates a trace on the large flat
platform around checkpoint 5 using a hidden ('real game') config, adds optional
position noise, and stores per-frame inputs + positions in the trace schema so
the replay / calibration tools can be exercised end-to-end.

Run:
    python make_synthetic_trace.py --out synthetic_trace.json
    python make_synthetic_trace.py --noise 3 --frames 420 --seed 7
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import peach_physics  # noqa: E402
import trace_io  # noqa: E402
from config_tools import apply_config, config_to_dict  # noqa: E402

# Simulated difference between this 'real' recording and the current defaults.
TRUE_CONFIG = {
    "gravity": 12500.0,
    "max_speed": 4600.0,
    "ground_accel": 30000.0,
    "air_accel": 8500.0,
    "jump_speed": 3200.0,
    "double_jump_speed": 2950.0,
    "dash_speed": 9800.0,
    "dash_duration": 0.17,
    "slide_min_speed": 6000.0,
    "slide_duration": 0.65,
    "ground_friction": 9.5,
    "air_drag": 0.30,
    "turn_rate": 15.0,
}

DIRS = [(0.0, 1.0), (1.0, 0.4), (1.0, -0.4), (0.4, -1.0),
        (-1.0, -0.4), (-1.0, 0.4), (-0.4, 1.0), (0.0, 1.0)]


def scripted_inputs(n, fps):
    """Deterministic input script: direction changes, jump/double, dash, slide."""
    inputs = np.zeros((n, 6), dtype=float)
    jumps = {int(round(0.80 * fps)), int(round(1.05 * fps)), int(round(3.40 * fps))}
    dashes = {int(round(1.80 * fps)), int(round(4.00 * fps))}
    slides = {int(round(2.60 * fps)), int(round(4.60 * fps))}
    for i in range(n):
        t = i / fps
        seg = int(t / 0.70) % len(DIRS)
        mx, my = DIRS[seg]
        cam = 0.25 * math.sin(2.0 * math.pi * t / 3.0)
        inputs[i] = [mx, my, cam,
                     1.0 if i in jumps else 0.0,
                     1.0 if i in dashes else 0.0,
                     1.0 if i in slides else 0.0]
    inputs[0, 3:] = 0.0
    return inputs


def generate(map_bin, out_path, frames=300, fps=60.0, noise=1.5, seed=0,
             true_cfg=None, start_checkpoint=5, offset=(0.0, 0.0)):
    true_cfg = dict(TRUE_CONFIG if true_cfg is None else true_cfg)
    sim = peach_physics.PeachSim(map_bin)
    apply_config(sim, true_cfg)
    cp = sim.checkpoints[start_checkpoint]
    cx, cy, _cz, ground = cp[0], cp[1], cp[2], cp[3]
    sim.set_state(cx, cy, ground, 0.0, 0.0, 0.0, 0.0, True, 0)

    inputs = scripted_inputs(frames, fps)
    pos = np.zeros((frames, 3))
    vel = np.zeros((frames, 3))
    yaw = np.zeros(frames)
    p = sim.position
    pos[0] = [p.x, p.y, p.z]
    v = sim.velocity
    vel[0] = [v.x, v.y, v.z]
    yaw[0] = sim.yaw
    for i in range(1, frames):
        mx, my, cam, j, d, s = inputs[i]
        sim.step(float(mx), float(my), float(cam), bool(j > 0.5), bool(d > 0.5),
                 bool(s > 0.5), 1.0 / fps)
        p = sim.position
        v = sim.velocity
        pos[i] = [p.x, p.y, p.z]
        vel[i] = [v.x, v.y, v.z]
        yaw[i] = sim.yaw

    if not np.all(np.isfinite(pos)):
        raise RuntimeError("synthetic run produced NaN positions")

    rng = np.random.default_rng(seed)
    noisy = pos.copy()
    if noise > 0:
        noisy += rng.normal(0.0, noise, size=noisy.shape)
    noisy[:, 0] += offset[0]
    noisy[:, 1] += offset[1]

    t = np.arange(frames, dtype=float) / fps
    meta = {
        "map": "momo-01",
        "synthetic": True,
        "fps": fps,
        "units_per_meter": 180.0,
        "start_checkpoint": start_checkpoint,
        "noise_std_units": noise,
        "seed": seed,
        "offset_xy": list(offset),
        "generator_config": true_cfg,
        "notes": "synthetic trace for replay/calibration pipeline validation; "
                 "replace with real gameplay logs for true validation",
    }
    initial = {
        "position": pos[0].tolist(),
        "velocity": vel[0].tolist(),
        "yaw": float(yaw[0]),
        "on_ground": True,
        "jumps": 0,
    }
    trace = trace_io.Trace(t, noisy, inputs, vel=vel, yaw=yaw,
                           meta=meta, initial=initial, source=out_path)
    trace_io.save_trace(out_path, trace)
    return trace


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=os.path.join(HERE, "peach_map.bin"))
    ap.add_argument("--out", default=os.path.join(HERE, "synthetic_trace.json"))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start-checkpoint", type=int, default=5)
    ap.add_argument("--offset-x", type=float, default=0.0)
    ap.add_argument("--offset-y", type=float, default=0.0)
    ap.add_argument("--config", default=None,
                    help="optional JSON with generator config overrides")
    args = ap.parse_args()
    cfg = dict(TRUE_CONFIG)
    if args.config:
        with open(args.config, encoding="utf-8") as f:
            user = json.load(f)
        cfg.update(user.get("config", user))
    tr = generate(args.map, args.out, frames=args.frames, fps=args.fps,
                  noise=args.noise, seed=args.seed, true_cfg=cfg,
                  start_checkpoint=args.start_checkpoint,
                  offset=(args.offset_x, args.offset_y))
    p0, p1 = tr.pos[0], tr.pos[-1]
    print(f"wrote {args.out}: {tr.n} frames, duration {tr.duration:.2f}s, "
          f"start=({p0[0]:.1f},{p0[1]:.1f},{p0[2]:.1f}) "
          f"end=({p1[0]:.1f},{p1[1]:.1f},{p1[2]:.1f})")


if __name__ == "__main__":
    main()
