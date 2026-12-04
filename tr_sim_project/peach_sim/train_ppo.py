"""Stage 5: parallel PPO training for the PEACH (momo-01) environment.

Locked stats:
    max_speed=17, acceleration=16, control=8,
    dash_speed_bonus=+10%, propulsion=+30%.

Examples
--------
Sanity run (100k-300k):
    python train_ppo.py --steps 200000 --run-name sanity

Continue the full run:
    python train_ppo.py --steps 2000000 --resume runs/sanity/final_model.zip \
        --run-name full

Outputs (under runs/<run-name>/):
    final_model.zip, best_model.zip, best_finish_model.zip,
    vecnormalize? (not used), training_log.csv, best_meta.json,
    monitor.csv, checkpoints/, tensorboard/
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import deque

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback  # noqa: E402
from stable_baselines3.common.vec_env import (DummyVecEnv, SubprocVecEnv,  # noqa: E402
                                              VecMonitor)

from peach_env import PeachGymEnv, RewardConfig  # noqa: E402
from stats import LOCKED_TRAINING_STATS  # noqa: E402

MAP = os.path.join(HERE, "peach_map.bin")


class RandomCheckpointStart(gym.Wrapper):
    """Optional curriculum: sometimes start a training episode at a checkpoint.

    Successes that did not start from spawn are excluded from full-run metrics.
    """

    def __init__(self, env, prob=0.0, max_checkpoint=9, seed=0):
        super().__init__(env)
        self.prob = float(prob)
        self.max_checkpoint = int(max_checkpoint)
        self.rng = np.random.default_rng(seed)

    def reset(self, **kwargs):
        opts = dict(kwargs.get("options") or {})
        if ("checkpoint" not in opts and "teleport" not in opts
                and self.prob > 0.0 and self.rng.random() < self.prob):
            k = int(self.rng.integers(1, self.max_checkpoint + 1))
            opts["checkpoint"] = k
            kwargs["options"] = opts
        return self.env.reset(**kwargs)


def make_env(rank: int, seed: int, args):
    def _init():
        env = PeachGymEnv(
            MAP,
            stats=LOCKED_TRAINING_STATS,
            enforce_locked_stats=True,
            max_episode_steps=args.max_episode_steps,
            reward_config=RewardConfig(
                progress_scale=args.progress_scale,
                time_penalty=args.time_penalty,
                checkpoint_bonus=args.checkpoint_bonus,
                finish_bonus=args.finish_bonus,
                fall_penalty=args.fall_penalty,
                stagnation_penalty=args.stagnation_penalty,
                stagnation_steps=args.stagnation_steps,
                stagnation_min_progress=args.stagnation_min_progress,
                shu_activation_bonus=args.shu_bonus,
            ),
            button_mode="edge",
            fall_z=args.fall_z,
        )
        env.reset(seed=seed + rank)
        env.action_space.seed(seed + rank)
        if args.curriculum_prob > 0.0:
            env = RandomCheckpointStart(
                env, prob=args.curriculum_prob,
                max_checkpoint=args.curriculum_max_cp, seed=seed + rank + 991)
        return env
    return _init


class MetricsCallback(BaseCallback):
    """Logs learning metrics and saves best models.

    best_model.zip          : fastest finish, or best mean episode return if no finish
    best_finish_model.zip   : fastest finish only
    best_reward_model.zip   : best rolling mean episode return
    """

    def __init__(self, run_dir, log_freq=5000, window=50, verbose=0):
        super().__init__(verbose)
        self.run_dir = run_dir
        self.log_freq = int(log_freq)
        self.window = int(window)
        self.csv_path = os.path.join(run_dir, "training_log.csv")
        self.best_meta_path = os.path.join(run_dir, "best_meta.json")
        self.ep_returns = deque(maxlen=window)
        self.ep_cps = deque(maxlen=window)
        self.ep_success = deque(maxlen=window)
        self.ep_times = deque(maxlen=window)
        self.active_cp = {}
        self.best_score = -float("inf")
        self.best_finish_time = float("inf")
        self.best_mean_return = -float("inf")
        self.best_meta = {}
        self.start_wall = time.time()
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "timesteps", "wall_s", "ep_rew_mean", "ep_len_mean",
                "success_rate", "avg_checkpoints", "avg_finish_time_s",
                "best_finish_time_s", "fps",
            ])

    def _write_log(self, ep_rew_mean, ep_len_mean):
        success = float(np.mean(self.ep_success)) if self.ep_success else 0.0
        cps = float(np.mean(self.ep_cps)) if self.ep_cps else 0.0
        times = [float(t) for t in self.ep_times if t is not None]
        avg_time = float(np.mean(times)) if times else -1.0
        wall = time.time() - self.start_wall
        fps = self.num_timesteps / max(wall, 1e-9)
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                self.num_timesteps, round(wall, 2), round(float(ep_rew_mean), 4),
                round(float(ep_len_mean), 2), round(success, 4), round(cps, 3),
                round(avg_time, 4),
                "" if self.best_finish_time == float("inf") else round(self.best_finish_time, 4),
                round(fps, 1),
            ])
        self.logger.record("train/success_rate", success)
        self.logger.record("train/avg_checkpoints", cps)
        self.logger.record("train/avg_finish_time_s", avg_time)
        if self.best_finish_time != float("inf"):
            self.logger.record("train/best_finish_time_s", self.best_finish_time)
        self.logger.record("train/fps", fps)
        if self.verbose:
            print(f"[{self.num_timesteps:>9}] rew={ep_rew_mean:8.2f} "
                  f"len={ep_len_mean:7.1f} succ={success:5.1%} "
                  f"cp={cps:4.2f} best_t={self.best_finish_time:7.2f} fps={fps:.0f}")

    def _save_meta(self, reason):
        meta = {
            "reason": reason,
            "timesteps": int(self.num_timesteps),
            "best_finish_time_s": (None if self.best_finish_time == float("inf")
                                   else float(self.best_finish_time)),
            "best_mean_return": float(self.best_mean_return),
            "success_rate": float(np.mean(self.ep_success)) if self.ep_success else 0.0,
            "avg_checkpoints": float(np.mean(self.ep_cps)) if self.ep_cps else 0.0,
            "wall_s": round(time.time() - self.start_wall, 2),
            "locked_stats": LOCKED_TRAINING_STATS.to_dict(),
        }
        with open(self.best_meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    def _on_step(self):
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for i, info in enumerate(infos):
            cp = info.get("checkpoints_passed")
            if cp is not None:
                self.active_cp[i] = max(self.active_cp.get(i, 0), int(cp))
            if i < len(dones) and bool(dones[i]):
                success = bool(info.get("is_success", False))
                full_run = bool(info.get("started_from_spawn", True))
                race_time = float(info.get("race_time", 0.0))
                episode = info.get("episode", {}) or {}
                ret = float(episode.get("r", info.get("episode_reward", 0.0)))
                cp_val = int(info.get("checkpoints_passed", self.active_cp.get(i, 0)))
                self.ep_returns.append(ret)
                if full_run:
                    self.ep_cps.append(cp_val)
                    self.ep_success.append(1.0 if success else 0.0)
                    self.ep_times.append(race_time if success else None)
                    if success and race_time < self.best_finish_time:
                        self.best_finish_time = race_time
                        self.model.save(os.path.join(self.run_dir, "best_finish_model"))
                        gain = 1e6 - race_time
                        if gain > self.best_score:
                            self.best_score = gain
                            self.model.save(os.path.join(self.run_dir, "best_model"))
                            self._save_meta("fastest_finish")
                self.active_cp[i] = 0

        if self.n_calls % self.log_freq == 0:
            buf = getattr(self.model, "ep_info_buffer", None)
            if buf:
                ep_rew_mean = float(np.mean([e["r"] for e in buf]))
                ep_len_mean = float(np.mean([e["l"] for e in buf]))
            elif self.ep_returns:
                ep_rew_mean = float(np.mean(self.ep_returns))
                ep_len_mean = 0.0
            else:
                ep_rew_mean, ep_len_mean = 0.0, 0.0
            self._write_log(ep_rew_mean, ep_len_mean)
            if self.ep_returns and ep_rew_mean > self.best_mean_return:
                self.best_mean_return = ep_rew_mean
                self.model.save(os.path.join(self.run_dir, "best_reward_model"))
                if not os.path.exists(os.path.join(self.run_dir, "best_model.zip")):
                    self.model.save(os.path.join(self.run_dir, "best_model"))
                    self._save_meta("best_mean_return")
        return True


def build_vec_env(args, seed):
    if args.n_envs <= 1:
        venv = DummyVecEnv([make_env(0, seed, args)])
    else:
        venv = SubprocVecEnv(
            [make_env(i, seed, args) for i in range(args.n_envs)],
            start_method="spawn",
        )
    return VecMonitor(venv, filename=os.path.join(args.run_dir, "monitor.csv"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--run-name", default="sanity")
    p.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--n-steps", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--n-epochs", type=int, default=10)
    p.add_argument("--learning-rate", type=float, default=2.5e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--gae-lambda", type=float, default=0.97)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--max-episode-steps", type=int, default=7200)
    p.add_argument("--log-freq", type=int, default=5000)
    p.add_argument("--checkpoint-freq", type=int, default=50000)
    p.add_argument("--progress-scale", type=float, default=0.01)
    p.add_argument("--time-penalty", type=float, default=0.002)
    p.add_argument("--checkpoint-bonus", type=float, default=20.0)
    p.add_argument("--finish-bonus", type=float, default=100.0)
    p.add_argument("--fall-penalty", type=float, default=20.0)
    p.add_argument("--stagnation-penalty", type=float, default=20.0)
    p.add_argument("--stagnation-steps", type=int, default=1500)
    p.add_argument("--stagnation-min-progress", type=float, default=150.0)
    p.add_argument("--shu-bonus", type=float, default=2.0)
    p.add_argument("--fall-z", type=float, default=-3000.0)
    p.add_argument("--curriculum-prob", type=float, default=0.0)
    p.add_argument("--curriculum-max-cp", type=int, default=9)
    p.add_argument("--tensorboard", default=None)
    p.add_argument("--verbose", type=int, default=1)
    args = p.parse_args()

    args.run_dir = os.path.join(args.runs_dir, args.run_name)
    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(os.path.join(args.run_dir, "checkpoints"), exist_ok=True)
    tb = args.tensorboard or os.path.join(args.run_dir, "tensorboard")
    os.makedirs(tb, exist_ok=True)

    print("=" * 74)
    print("PEACH PARALLEL PPO")
    print("=" * 74)
    print("locked stats:", json.dumps(LOCKED_TRAINING_STATS.to_dict(), ensure_ascii=False))
    print("run dir     :", args.run_dir)
    print("envs        :", args.n_envs)
    print("steps       :", args.steps)
    print("device      :", args.device)
    print("resume      :", args.resume or "(fresh)")

    rng = np.random.default_rng(args.seed)
    seed = int(rng.integers(0, 2**31 - 1))
    venv = build_vec_env(args, seed)
    print("obs/action  :", venv.observation_space.shape, venv.action_space.shape)

    if args.resume and os.path.exists(args.resume):
        model = PPO.load(args.resume, env=venv, device=args.device)
        print("resumed model at", model.num_timesteps, "timesteps")
    else:
        model = PPO(
            "MlpPolicy", venv,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            clip_range=0.2,
            ent_coef=args.ent_coef,
            vf_coef=0.5,
            max_grad_norm=0.5,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
            tensorboard_log=tb,
            verbose=args.verbose,
            seed=args.seed,
            device=args.device,
        )

    callbacks = [
        MetricsCallback(args.run_dir, log_freq=args.log_freq, verbose=args.verbose),
        CheckpointCallback(
            save_freq=max(args.checkpoint_freq // max(1, args.n_envs), 1),
            save_path=os.path.join(args.run_dir, "checkpoints"),
            name_prefix="ckpt",
        ),
    ]

    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=callbacks,
                reset_num_timesteps=not bool(args.resume), progress_bar=False)
    final_path = os.path.join(args.run_dir, "final_model")
    model.save(final_path)
    dt = time.time() - t0
    print(f"\ntraining done in {dt:.1f}s ({(args.steps/dt):.0f} steps/s)")
    print("final model:", final_path + ".zip")
    venv.close()

    best = os.path.join(args.run_dir, "best_model.zip")
    meta = os.path.join(args.run_dir, "best_meta.json")
    if not os.path.exists(best):
        model.save(os.path.join(args.run_dir, "best_model"))
        with open(meta, "w", encoding="utf-8") as f:
            json.dump({"reason": "final_fallback", "timesteps": int(model.num_timesteps),
                       "locked_stats": LOCKED_TRAINING_STATS.to_dict()}, f, indent=2)
        print("no best checkpoint yet; saved final as best_model.zip")
    else:
        print("best model:", best)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
