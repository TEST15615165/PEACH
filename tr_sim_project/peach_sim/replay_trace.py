"""Replay a recorded PEACH run and compare the simulated path to the real one.

Trace schema: see trace_io.py.  Usage examples:

    python replay_trace.py run.json
    python replay_trace.py run.csv --dt-mode recorded --align
    python replay_trace.py run.json --config tune_best.json --out out/run1
    python replay_trace.py run.json --time-scale 1.02 --input-lag -1

Outputs (in --out directory):
    replay_report.json, replay_positions.csv, replay_compare.png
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
from config_tools import apply_config, config_to_dict, load_config  # noqa: E402


def _p(sim):
    p = sim.position
    return np.array([p.x, p.y, p.z], dtype=float)


def _v(sim):
    v = sim.velocity
    return np.array([v.x, v.y, v.z], dtype=float)


def infer_on_ground(sim, p0, v0):
    if abs(v0[2]) > 50:
        return False
    g = sim.ground_height(p0[0], p0[1], p0[2] + 100.0)
    return bool(math.isfinite(g) and abs(p0[2] - g) < 5.0)


def replay(trace, sim, cfg=None, dt_mode="recorded", time_scale=1.0,
           edge=True, input_lag=0, max_dt=0.1):
    """Apply trace inputs to sim and return real/sim position arrays + config."""
    applied = apply_config(sim, cfg)
    sim.reset()
    init = trace.initial_state()
    p0 = np.asarray(init["position"], dtype=float)
    v0 = np.asarray(init["velocity"], dtype=float)
    yaw0 = init["yaw"] if init["yaw"] is not None else float(sim.spawn_yaw)
    on_ground = init["on_ground"]
    if on_ground is None:
        on_ground = infer_on_ground(sim, p0, v0)
    sim.set_state(float(p0[0]), float(p0[1]), float(p0[2]),
                  float(v0[0]), float(v0[1]), float(v0[2]), float(yaw0),
                  bool(on_ground), int(init["jumps"]))

    n = trace.n
    sim_pos = np.zeros((n, 3))
    sim_vel = np.zeros((n, 3))
    sim_yaw = np.zeros(n)
    sim_pos[0] = _p(sim)
    sim_vel[0] = _v(sim)
    sim_yaw[0] = sim.yaw

    fps = trace.fps
    if dt_mode == "fixed":
        base_dt = 1.0 / fps
    elif dt_mode == "recorded":
        base_dt = None
    else:
        raise ValueError(f"unknown dt_mode {dt_mode}")

    for i in range(1, n):
        idx = min(max(i + input_lag, 0), n - 1)
        mx, my, cam, j, d, s = trace.inputs[idx]
        if edge:
            prev = trace.inputs[max(0, idx - 1)]
            j = 1.0 if (j > 0.5 and prev[3] <= 0.5) else 0.0
            d = 1.0 if (d > 0.5 and prev[4] <= 0.5) else 0.0
            s = 1.0 if (s > 0.5 and prev[5] <= 0.5) else 0.0
        dt = base_dt if base_dt is not None else (trace.t[i] - trace.t[i - 1])
        dt = float(np.clip(dt * time_scale, 1e-4, max_dt))
        sim.step(float(mx), float(my), float(cam), bool(j > 0.5), bool(d > 0.5),
                 bool(s > 0.5), dt)
        sim_pos[i] = _p(sim)
        sim_vel[i] = _v(sim)
        sim_yaw[i] = sim.yaw

    return {
        "t": trace.t.copy(),
        "real_pos": trace.pos.copy(),
        "sim_pos": sim_pos,
        "real_vel": trace.vel.copy() if trace.vel is not None else None,
        "sim_vel": sim_vel,
        "sim_yaw": sim_yaw,
        "applied_config": applied,
        "config": config_to_dict(sim),
    }


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def umeyama_2d(src, dst, with_scale=True):
    """Rigid/similarity transform mapping src XY -> dst XY (Umeyama 1991)."""
    n = len(src)
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    xs = src - mu_s
    xd = dst - mu_d
    cov = (xd.T @ xs) / n
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1.0
    R = U @ D @ Vt
    var_s = (xs ** 2).sum() / n
    scale = float((S * np.diag(D)).sum() / var_s) if with_scale and var_s > 1e-9 else 1.0
    t = mu_d - scale * (R @ mu_s)
    return R, scale, t


def apply_sim2d(sim_xy, R, scale, t):
    return (scale * (R @ sim_xy.T).T) + t


def path_length(p):
    if len(p) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def compute_metrics(t, real, sim, divergence_threshold=500.0):
    d = sim - real
    err3 = np.linalg.norm(d, axis=1)
    errxy = np.linalg.norm(d[:, :2], axis=1)
    errz = np.abs(d[:, 2])
    m = {
        "frames": int(len(t)),
        "duration_s": float(t[-1] - t[0]),
        "rmse_3d": float(np.sqrt(np.mean(err3 ** 2))),
        "rmse_xy": float(np.sqrt(np.mean(errxy ** 2))),
        "rmse_z": float(np.sqrt(np.mean(errz ** 2))),
        "mae_3d": float(np.mean(err3)),
        "mae_xy": float(np.mean(errxy)),
        "mae_z": float(np.mean(errz)),
        "max_3d": float(np.max(err3)),
        "max_xy": float(np.max(errxy)),
        "max_z": float(np.max(errz)),
        "p95_3d": float(np.percentile(err3, 95)),
        "final_3d": float(err3[-1]),
        "final_xy": float(errxy[-1]),
        "final_z": float(errz[-1]),
        "path_len_real": path_length(real),
        "path_len_sim": path_length(sim),
        "path_len_ratio": (path_length(sim) / path_length(real)) if path_length(real) > 1e-6 else None,
        "divergence_threshold": float(divergence_threshold),
        "divergence_frame": None,
        "divergence_time_s": None,
    }
    over = np.where(errxy > divergence_threshold)[0]
    if len(over):
        m["divergence_frame"] = int(over[0])
        m["divergence_time_s"] = float(t[over[0]])
    return m, err3, errxy, errz


def time_shift_search(t, real, sim, max_lag_frames=60):
    n = len(t)
    max_lag = int(min(max_lag_frames, n // 4))
    best = {"lag_frames": 0, "rmse_xy": None, "overlap": n}
    r_xy = real[:, :2]
    s_xy = sim[:, :2]
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            a, b = s_xy[lag:], r_xy[:n - lag]
        else:
            a, b = s_xy[:n + lag], r_xy[-lag:]
        if len(a) < 10:
            continue
        rmse = float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=1))))
        if best["rmse_xy"] is None or rmse < best["rmse_xy"]:
            best = {"lag_frames": int(lag), "rmse_xy": rmse, "overlap": int(len(a))}
    return best


def evaluate_arrays(t, real, sim, divergence_threshold=500.0,
                    align=False, time_shift_search_enabled=False):
    metrics, err3, errxy, errz = compute_metrics(t, real, sim, divergence_threshold)
    out = {"metrics": metrics,
           "arrays": {"err3": err3, "errxy": errxy, "errz": errz}}
    if align:
        R, scale, trans = umeyama_2d(sim[:, :2], real[:, :2], with_scale=True)
        aligned = sim.copy()
        aligned[:, :2] = apply_sim2d(sim[:, :2], R, scale, trans)
        am, ae3, aexy, aez = compute_metrics(t, real, aligned, divergence_threshold)
        angle = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        out["alignment"] = {
            "rotation_deg": angle, "scale": scale,
            "translation_xy": trans.tolist(),
            "aligned_pos": aligned,
            "aligned_metrics": am,
        }
    if time_shift_search_enabled:
        out["time_shift"] = time_shift_search(t, real, sim)
    return out


# ---------------------------------------------------------------------------
# reporting
# ---------------------------------------------------------------------------
def write_outputs(out_dir, trace, result, args):
    os.makedirs(out_dir, exist_ok=True)
    ev = evaluate_arrays(result["t"], result["real_pos"], result["sim_pos"],
                         args.divergence, args.align, args.time_shift_search)
    report = {
        "trace": trace.source,
        "trace_meta": trace.meta,
        "map_bin": args.map,
        "dt_mode": args.dt_mode,
        "time_scale": args.time_scale,
        "edge_events": not args.no_edge,
        "input_lag": args.input_lag,
        "options": {"divergence_threshold": args.divergence, "align": args.align},
        "metrics": ev["metrics"],
        "alignment": {k: v for k, v in ev.get("alignment", {}).items()
                      if k != "aligned_pos"} if "alignment" in ev else None,
        "time_shift": ev.get("time_shift"),
        "applied_config": result["applied_config"],
        "config": result["config"],
    }
    with open(os.path.join(out_dir, "replay_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    real = result["real_pos"]
    sim = result["sim_pos"]
    t = result["t"]
    np.savetxt(
        os.path.join(out_dir, "replay_positions.csv"),
        np.column_stack([t, real, sim, ev["arrays"]["err3"],
                         ev["arrays"]["errxy"], ev["arrays"]["errz"]]),
        delimiter=",", fmt="%.6f",
        header="t,real_x,real_y,real_z,sim_x,sim_y,sim_z,err3,errxy,errz",
        comments="",
    )

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        ax = axes[0, 0]
        ax.plot(real[:, 0], real[:, 1], color="black", lw=1.8, label="real")
        ax.plot(sim[:, 0], sim[:, 1], color="tab:red", lw=1.2, alpha=0.85, label="sim")
        ax.scatter(real[0, 0], real[0, 1], c="lime", s=70, marker="o", label="start")
        ax.scatter(real[-1, 0], real[-1, 1], c="black", s=70, marker="s", label="real end")
        ax.scatter(sim[-1, 0], sim[-1, 1], c="tab:red", s=70, marker="X", label="sim end")
        df = ev["metrics"]["divergence_frame"]
        if df is not None:
            ax.scatter(sim[df, 0], sim[df, 1], facecolors="none", edgecolors="orange",
                       s=160, lw=2, label=f"diverge f{df}")
        if "alignment" in ev:
            al = ev["alignment"]["aligned_pos"]
            ax.plot(al[:, 0], al[:, 1], color="tab:blue", lw=1.0, ls="--",
                    alpha=0.8, label="sim (aligned)")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_title("XY path")
        ax.set_aspect("equal", adjustable="box"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

        ax = axes[0, 1]
        ax.plot(t, ev["arrays"]["errxy"], label="XY error", color="tab:red")
        ax.plot(t, ev["arrays"]["errz"], label="Z error", color="tab:blue", alpha=0.8)
        ax.plot(t, ev["arrays"]["err3"], label="3D error", color="black", alpha=0.5)
        ax.axhline(args.divergence, color="orange", ls="--", lw=1, label="divergence threshold")
        ax.set_xlabel("time (s)"); ax.set_ylabel("error (units)"); ax.set_title("Position error")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        ax = axes[1, 0]
        ax.plot(t, real[:, 2], color="black", label="real Z")
        ax.plot(t, sim[:, 2], color="tab:red", alpha=0.85, label="sim Z")
        ax.set_xlabel("time (s)"); ax.set_ylabel("Z (up)"); ax.set_title("Height")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        ax = axes[1, 1]
        def speed(pos):
            if len(pos) < 2:
                return np.zeros(len(pos))
            return np.linalg.norm(np.gradient(pos, t, axis=0), axis=1)
        ax.plot(t, speed(real), color="black", label="real speed")
        ax.plot(t, speed(sim), color="tab:red", alpha=0.85, label="sim speed")
        ax.set_xlabel("time (s)"); ax.set_ylabel("speed (units/s)"); ax.set_title("Speed")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "replay_compare.png"), dpi=110)
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] plot skipped: {exc}")

    return report, ev


def print_summary(trace, report):
    m = report["metrics"]
    print(f"trace: {trace.source}  frames={m['frames']}  duration={m['duration_s']:.2f}s")
    print(f"  RMSE  3D={m['rmse_3d']:.2f}  XY={m['rmse_xy']:.2f}  Z={m['rmse_z']:.2f} units")
    print(f"  MAE   3D={m['mae_3d']:.2f}  XY={m['mae_xy']:.2f}  Z={m['mae_z']:.2f} units")
    print(f"  MAX   3D={m['max_3d']:.2f}  XY={m['max_xy']:.2f}  Z={m['max_z']:.2f} units")
    print(f"  FINAL 3D={m['final_3d']:.2f}  XY={m['final_xy']:.2f}  Z={m['final_z']:.2f} units")
    print(f"  path length real={m['path_len_real']:.1f}  sim={m['path_len_sim']:.1f}"
          + (f"  ratio={m['path_len_ratio']:.3f}" if m['path_len_ratio'] else ""))
    if m["divergence_frame"] is not None:
        print(f"  divergence at frame {m['divergence_frame']} (t={m['divergence_time_s']:.2f}s)")
    else:
        print("  no divergence beyond threshold")
    if report.get("alignment"):
        a = report["alignment"]
        print(f"  aligned sim->real: rot={a['rotation_deg']:.2f}deg scale={a['scale']:.4f}"
              f" trans=({a['translation_xy'][0]:.1f},{a['translation_xy'][1]:.1f})")
        am = a["aligned_metrics"]
        print(f"  aligned RMSE XY={am['rmse_xy']:.2f}  Z={am['rmse_z']:.2f} units")
    if report.get("time_shift"):
        ts = report["time_shift"]
        print(f"  best time shift: {ts['lag_frames']} frames "
              f"(RMSE XY={ts['rmse_xy']:.2f}, overlap={ts['overlap']})")


def main():
    ap = argparse.ArgumentParser(description="Replay a recorded PEACH run")
    ap.add_argument("trace", help="trace .json or .csv")
    ap.add_argument("--map", default=os.path.join(HERE, "peach_map.bin"))
    ap.add_argument("--config", default=None, help="config JSON to apply before replay")
    ap.add_argument("--out", default=os.path.join(HERE, "replay_out"))
    ap.add_argument("--dt-mode", choices=("recorded", "fixed"), default="recorded")
    ap.add_argument("--time-scale", type=float, default=1.0,
                    help="multiply every trace dt (diagnose game-tick mismatch)")
    ap.add_argument("--input-lag", type=int, default=0,
                    help="index offset for the input applied on each interval")
    ap.add_argument("--no-edge", action="store_true",
                    help="treat recorded jump/dash/slide as already edge-triggered")
    ap.add_argument("--divergence", type=float, default=500.0)
    ap.add_argument("--align", action="store_true",
                    help="report 2D similarity alignment (diagnostic)")
    ap.add_argument("--time-shift-search", action="store_true")
    args = ap.parse_args()

    trace = trace_io.load_trace(args.trace)
    sim = peach_physics.PeachSim(args.map)
    cfg = load_config(args.config) if args.config else None
    result = replay(trace, sim, cfg=cfg, dt_mode=args.dt_mode,
                    time_scale=args.time_scale, edge=not args.no_edge,
                    input_lag=args.input_lag)
    report, _ = write_outputs(args.out, trace, result, args)
    print_summary(trace, report)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
