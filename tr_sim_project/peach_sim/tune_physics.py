"""Calibrate sim.config against recorded runs (Stage 3).

The loss is the mean path error over all traces:

    score = rmse_xy + 0.35*rmse_z   (engine units)

Parameters are searched as multipliers around the base config (default: current
sim defaults), which keeps the result physically plausible.

Run:
    python tune_physics.py synthetic_trace.json --maxiter 12 --popsize 6
    python tune_physics.py run1.json run2.json --params gravity,max_speed,jump_speed
    python tune_physics.py run.json --evaluate tune_best.json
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
from replay_trace import compute_metrics, replay  # noqa: E402

DEFAULT_PARAMS = [
    "gravity", "max_speed", "ground_accel", "air_accel",
    "jump_speed", "double_jump_speed", "dash_speed", "dash_duration",
    "slide_min_speed", "slide_duration", "ground_friction", "air_drag",
]

# score weights
W_XY = 1.0
W_Z = 0.35


def evaluate_config(traces, sims, cfg, divergence_threshold=500.0,
                    dt_mode="recorded", time_scale=1.0, verbose=False):
    per_trace = []
    for tr, sim in zip(traces, sims):
        res = replay(tr, sim, cfg=cfg, dt_mode=dt_mode, time_scale=time_scale,
                     edge=True, input_lag=0)
        m, _, _, _ = compute_metrics(res["t"], res["real_pos"], res["sim_pos"],
                                     divergence_threshold)
        if not np.all(np.isfinite(res["sim_pos"])):
            score = 1e12
        else:
            score = W_XY * m["rmse_xy"] + W_Z * m["rmse_z"]
            if m["divergence_frame"] is not None:
                frac = 1.0 - m["divergence_frame"] / max(1, m["frames"])
                score += 0.05 * divergence_threshold * frac
        per_trace.append({"trace": tr.source, "score": float(score),
                          "rmse_xy": m["rmse_xy"], "rmse_z": m["rmse_z"],
                          "max_xy": m["max_xy"], "final_xy": m["final_xy"],
                          "divergence_frame": m["divergence_frame"]})
        if verbose:
            print(f"  {os.path.basename(str(tr.source))}: score={score:.2f} "
                  f"rmse_xy={m['rmse_xy']:.2f} rmse_z={m['rmse_z']:.2f} "
                  f"max_xy={m['max_xy']:.2f}")
    total = float(np.mean([p["score"] for p in per_trace])) if per_trace else 1e12
    return total, per_trace


def calibrate(traces, sims, params, low=0.6, high=1.5, maxiter=12, popsize=6,
              seed=0, polish=False, reg=0.0, base_config=None,
              divergence_threshold=500.0, dt_mode="recorded", time_scale=1.0,
              progress=True):
    base = config_to_dict(sims[0]) if base_config is None else dict(base_config)
    if base_config is not None:
        apply_config(sims[0], base)
    base_score, base_details = evaluate_config(
        traces, sims, base, divergence_threshold, dt_mode, time_scale)
    if progress:
        print(f"baseline score={base_score:.2f}")

    history = []

    def make_cfg(mults):
        cfg = dict(base)
        for p, m in zip(params, mults):
            cfg[p] = base[p] * float(m)
        return cfg

    def objective(mults):
        mults = np.asarray(mults, dtype=float)
        cfg = make_cfg(mults)
        score, _ = evaluate_config(traces, sims, cfg, divergence_threshold,
                                   dt_mode, time_scale)
        if reg > 0 and base_score > 0:
            score += reg * base_score * float(np.mean(np.log(np.clip(mults, 1e-6, None)) ** 2))
        history.append({"score": float(score), "mults": mults.tolist()})
        return float(score)

    from scipy.optimize import differential_evolution
    de = differential_evolution(
        objective, [(low, high)] * len(params), maxiter=maxiter, popsize=popsize,
        seed=seed, tol=1e-4, polish=False, updating="immediate", workers=1,
        disp=progress,
    )
    best_mults = np.asarray(de.x, dtype=float)
    best_cfg = make_cfg(best_mults)
    best_score, best_details = evaluate_config(
        traces, sims, best_cfg, divergence_threshold, dt_mode, time_scale)

    if polish:
        try:
            from scipy.optimize import minimize
            res = minimize(objective, best_mults, method="Nelder-Mead",
                           options={"maxiter": max(20, len(params) * 8)})
            if res.fun < best_score:
                best_mults = np.asarray(res.x, dtype=float)
                best_cfg = make_cfg(best_mults)
                best_score, best_details = evaluate_config(
                    traces, sims, best_cfg, divergence_threshold, dt_mode, time_scale)
        except Exception as exc:
            if progress:
                print(f"[warn] polish skipped: {exc}")

    result = {
        "base_config": base,
        "config": best_cfg,
        "params": list(params),
        "multipliers": {p: float(m) for p, m in zip(params, best_mults)},
        "bounds": [low, high],
        "baseline_score": float(base_score),
        "best_score": float(best_score),
        "improvement": (1.0 - best_score / base_score) if base_score > 0 else None,
        "baseline_details": base_details,
        "best_details": best_details,
        "evaluations": len(history),
        "seed": seed,
        "loss": "rmse_xy + 0.35*rmse_z",
    }
    return result, history


def save_tuning(out_dir, result, history):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "tune_best.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "tune_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        scores = [h["score"] for h in history]
        if scores:
            running = np.minimum.accumulate(scores)
            fig, ax = plt.subplots(figsize=(9, 4.5))
            ax.plot(scores, color="tab:gray", lw=0.7, alpha=0.5, label="candidate")
            ax.plot(running, color="tab:red", lw=1.8, label="best so far")
            ax.set_xlabel("evaluation"); ax.set_ylabel("loss")
            ax.set_title("Config calibration")
            ax.legend(); ax.grid(alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "tune_convergence.png"), dpi=110)
            plt.close(fig)
    except Exception as exc:
        print(f"[warn] plot skipped: {exc}")


def print_result(result):
    print(f"\nbaseline score = {result['baseline_score']:.2f}")
    print(f"best score     = {result['best_score']:.2f}"
          + (f"  ({result['improvement']*100:.1f}% better)" if result["improvement"] is not None else ""))
    print(f"evaluations    = {result['evaluations']}")
    print("tuned config (multiplier):")
    for p in result["params"]:
        print(f"  {p:20} {result['config'][p]:12.4f}  x{result['multipliers'][p]:.3f}")
    print("per-trace best:")
    for d in result["best_details"]:
        print(f"  {os.path.basename(str(d['trace']))}: score={d['score']:.2f} "
              f"rmse_xy={d['rmse_xy']:.2f} rmse_z={d['rmse_z']:.2f} "
              f"max_xy={d['max_xy']:.2f}")


def main():
    ap = argparse.ArgumentParser(description="Calibrate PeachSim config from traces")
    ap.add_argument("traces", nargs="+", help="one or more .json/.csv traces")
    ap.add_argument("--map", default=os.path.join(HERE, "peach_map.bin"))
    ap.add_argument("--params", default=",".join(DEFAULT_PARAMS),
                    help="comma-separated config fields to calibrate")
    ap.add_argument("--low", type=float, default=0.6, help="min multiplier")
    ap.add_argument("--high", type=float, default=1.5, help="max multiplier")
    ap.add_argument("--maxiter", type=int, default=12)
    ap.add_argument("--popsize", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reg", type=float, default=0.0,
                    help="regularization toward the base config")
    ap.add_argument("--polish", action="store_true")
    ap.add_argument("--base-config", default=None,
                    help="start from this config JSON instead of sim defaults")
    ap.add_argument("--dt-mode", choices=("recorded", "fixed"), default="recorded")
    ap.add_argument("--time-scale", type=float, default=1.0)
    ap.add_argument("--divergence", type=float, default=500.0)
    ap.add_argument("--out", default=os.path.join(HERE, "tune_out"))
    ap.add_argument("--evaluate", default=None,
                    help="only evaluate this config on the given traces")
    args = ap.parse_args()

    traces = [trace_io.load_trace(p) for p in args.traces]
    sims = [peach_physics.PeachSim(args.map) for _ in traces]
    params = [p.strip() for p in args.params.split(",") if p.strip()]

    if args.evaluate:
        cfg = load_config(args.evaluate)
        cfg = cfg.get("config", cfg)
        score, details = evaluate_config(traces, sims, cfg, args.divergence,
                                         args.dt_mode, args.time_scale, verbose=True)
        print(f"score={score:.2f}")
        return

    base_cfg = None
    if args.base_config:
        base_cfg = load_config(args.base_config)
        base_cfg = base_cfg.get("config", base_cfg)
    result, history = calibrate(
        traces, sims, params, low=args.low, high=args.high,
        maxiter=args.maxiter, popsize=args.popsize, seed=args.seed,
        polish=args.polish, reg=args.reg, base_config=base_cfg,
        divergence_threshold=args.divergence, dt_mode=args.dt_mode,
        time_scale=args.time_scale,
    )
    save_tuning(args.out, result, history)
    print_result(result)
    print(f"\nwrote {args.out}/tune_best.json (+ tune_history.json, tune_convergence.png)")


if __name__ == "__main__":
    main()
