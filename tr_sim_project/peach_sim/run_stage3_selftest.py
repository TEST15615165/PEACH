"""Stage-3 end-to-end self-test (synthetic trace, no Gym).

1. Generates a synthetic 'recorded' run using a hidden config.
2. Replays it with that hidden config -> validates replay fidelity.
3. Replays with current default config -> baseline error.
4. Calibrates the config from the trace -> tuned error + improvement.
5. Writes reports/plots under stage3_selftest/.

The same commands work unchanged on real gameplay traces; only the trace file
supplied to replay_trace.py / tune_physics.py changes.

Run:
    python run_stage3_selftest.py
    python run_stage3_selftest.py --frames 360 --noise 2.0 --maxiter 16
"""
import argparse
import json
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import peach_physics  # noqa: E402
import trace_io  # noqa: E402
from config_tools import config_to_dict, load_config  # noqa: E402
from make_synthetic_trace import TRUE_CONFIG, generate  # noqa: E402
from replay_trace import replay, write_outputs, print_summary  # noqa: E402
from tune_physics import DEFAULT_PARAMS, calibrate, evaluate_config, save_tuning  # noqa: E402

OUT = os.path.join(HERE, "stage3_selftest")


def _ns(**kw):
    base = dict(map=os.path.join(HERE, "peach_map.bin"), dt_mode="recorded",
                time_scale=1.0, no_edge=False, input_lag=0, divergence=500.0,
                align=True, time_shift_search=True)
    base.update(kw)
    return SimpleNamespace(**base)


def run_case(name, trace, map_bin, cfg):
    sim = peach_physics.PeachSim(map_bin)
    result = replay(trace, sim, cfg=cfg)
    out = os.path.join(OUT, name)
    report, _ = write_outputs(out, trace, result, _ns())
    print(f"\n[{name}]")
    print_summary(trace, report)
    return report, result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", default=os.path.join(HERE, "peach_map.bin"))
    ap.add_argument("--trace", default=os.path.join(OUT, "synthetic_trace.json"))
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--noise", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--maxiter", type=int, default=14)
    ap.add_argument("--popsize", type=int, default=5)
    ap.add_argument("--low", type=float, default=0.6)
    ap.add_argument("--high", type=float, default=1.5)
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    trace_path = args.trace
    if not args.skip_generate:
        tr = generate(args.map, trace_path, frames=args.frames, fps=60.0,
                      noise=args.noise, seed=args.seed)
        print(f"generated {trace_path}: {tr.n} frames, noise={args.noise}")
    else:
        tr = trace_io.load_trace(trace_path)
        print(f"loaded {trace_path}: {tr.n} frames")

    true_cfg = dict(tr.meta.get("generator_config", TRUE_CONFIG))
    base_cfg = config_to_dict(peach_physics.PeachSim(args.map))

    truth_report, _ = run_case("truth_config", tr, args.map, true_cfg)
    base_report, _ = run_case("default_config", tr, args.map, None)
    # baseline config explicitly (so tuning starts from the same values)
    base_report2, _ = run_case("baseline_config", tr, args.map, base_cfg)

    print("\ncalibrating...")
    sims = [peach_physics.PeachSim(args.map)]
    result, history = calibrate(
        [tr], sims, DEFAULT_PARAMS, low=args.low, high=args.high,
        maxiter=args.maxiter, popsize=args.popsize, seed=args.seed,
        base_config=base_cfg, progress=True,
    )
    save_tuning(os.path.join(OUT, "tune"), result, history)
    tuned_report, _ = run_case("tuned_config", tr, args.map, result["config"])

    truth_m = truth_report["metrics"]
    base_m = base_report["metrics"]
    tuned_m = tuned_report["metrics"]

    def ratio(a, b):
        return (a / b) if b else None

    summary = {
        "trace": trace_path,
        "noise_std_units": args.noise,
        "frames": tr.n,
        "params": DEFAULT_PARAMS,
        "bounds": [args.low, args.high],
        "maxiter": args.maxiter,
        "popsize": args.popsize,
        "seed": args.seed,
        "truth": truth_m,
        "baseline": base_m,
        "tuned": tuned_m,
        "baseline_score": result["baseline_score"],
        "tuned_score": result["best_score"],
        "improvement": result["improvement"],
        "recovered_config": result["config"],
        "multipliers": result["multipliers"],
        "true_config": true_cfg,
        "true_over_default": {p: true_cfg[p] / base_cfg[p] for p in DEFAULT_PARAMS},
        "checks": {
            "replay_fidelity_rmse3d_lt_3x_noise": bool(truth_m["rmse_3d"] < max(3 * args.noise, 5.0)),
            "tuned_rmse_xy_improved_30pct": bool(tuned_m["rmse_xy"] < 0.7 * base_m["rmse_xy"]),
            "tuned_score_improved_30pct": bool(result["best_score"] < 0.7 * result["baseline_score"]),
        },
        "paths": {
            "truth": os.path.join(OUT, "truth_config"),
            "baseline": os.path.join(OUT, "default_config"),
            "tuned": os.path.join(OUT, "tuned_config"),
        },
    }
    with open(os.path.join(OUT, "stage3_selftest_report.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("STAGE 3 SELF-TEST SUMMARY")
    print("=" * 72)
    print(f"  replay fidelity (hidden cfg): RMSE 3D = {truth_m['rmse_3d']:.2f} units")
    print(f"  baseline default cfg       : RMSE XY = {base_m['rmse_xy']:.2f}, "
          f"RMSE Z = {base_m['rmse_z']:.2f}")
    print(f"  tuned cfg                  : RMSE XY = {tuned_m['rmse_xy']:.2f}, "
          f"RMSE Z = {tuned_m['rmse_z']:.2f}")
    print(f"  score improvement          : {result['improvement']*100:.1f}%")
    print("  recovered multipliers (value vs true/default):")
    for p in DEFAULT_PARAMS:
        print(f"    {p:20} x{result['multipliers'][p]:.3f}   "
              f"true x{summary['true_over_default'][p]:.3f}")
    for k, v in summary["checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nreport: {os.path.join(OUT, 'stage3_selftest_report.json')}")
    if not all(summary["checks"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
