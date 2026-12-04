"""Gymnasium-compatible PEACH (momo-01) environment for Stage 4.

Observation (float32 vector, 59 dims by default)
    position (3, normalized to map bounds)
    velocity (3, normalized by max speed)
    on_ground, jumps_remaining, dash_ready, slide_active (4)
    dash_gauge, shu_gauge, shu_active, shu_time_remaining (4)
    target distance / horizontal distance / vertical delta (3)
    target direction unit vector (3)
    target_is_finish (1)
    character yaw sin/cos, camera yaw sin/cos (4)
    8 directions x 2 ranges terrain sight samples (delta, hit) (32)
    downward ground clearance (delta, hit) (2)

Action (default Box(-1, 1, (7,)))
    [move_x, move_y]           camera-relative planar movement
    [cam_delta]                camera yaw change, scaled by the control stat
    [jump, dash, slide, shu]   buttons (>0.5), rising-edge by default

Stats are applied on every reset and immediately when set_stats() is called.

Usage:
    from peach_env import PeachGymEnv
    env = PeachGymEnv(preset="tales_default")
    obs, info = env.reset(seed=0)
    obs, rew, term, trunc, info = env.step(env.action_space.sample())
"""
import math
import os
import sys
from dataclasses import dataclass, fields

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    import gymnasium as gym
    from gymnasium import spaces
    GYMNASIUM = True
except ImportError:  # pragma: no cover - old gym fallback
    import gym
    from gym import spaces
    GYMNASIUM = False

import peach_physics  # noqa: E402
from config_tools import apply_config, config_to_dict  # noqa: E402
from stats import (DEFAULT_PRESET, LOCKED_TRAINING_MAPPED_CONFIG,  # noqa: E402
                   StatMapper, StatProfile, is_locked_training_profile,
                   resolve_profile, validate_locked_mapped_config,
                   validate_locked_training_profile)


@dataclass
class RewardConfig:
    progress_scale: float = 0.02
    time_penalty: float = 0.005
    checkpoint_bonus: float = 10.0
    finish_bonus: float = 50.0
    fall_penalty: float = 10.0
    stagnation_penalty: float = 10.0
    stagnation_steps: int = 900
    stagnation_min_progress: float = 200.0
    shu_activation_bonus: float = 2.0
    reward_clip: float = None


SIGHT_ANGLES_DEG = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)


def _wrap_pi(a):
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class PeachGymEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, map_bin=None, preset=None, stats=None, base_config=None,
                 dt=1.0 / 60.0, max_episode_steps=3600,
                 reward_config=None, action_mode="box", button_mode="edge",
                 sight_directions=8, sight_ranges=(600.0, 1500.0),
                 sight_vertical_reach=800.0, sight_scale=1000.0,
                 normalize_obs=True, fall_z=None, render_mode=None,
                 enforce_locked_stats=True):
        super().__init__()
        self.map_bin = map_bin or os.path.join(HERE, "peach_map.bin")
        self.sim = peach_physics.PeachSim(self.map_bin)
        self.base_config = config_to_dict(self.sim)
        if base_config:
            self.base_config.update(base_config)
        self.mapper = StatMapper(self.base_config)
        self.enforce_locked_stats = bool(enforce_locked_stats)
        self.stats = resolve_profile(stats, preset)
        if self.enforce_locked_stats:
            validate_locked_training_profile(self.stats)
        if reward_config is None:
            self.reward_cfg = RewardConfig()
        elif isinstance(reward_config, RewardConfig):
            self.reward_cfg = reward_config
        else:
            self.reward_cfg = RewardConfig(**dict(reward_config))
        self.dt = float(dt)
        self.max_episode_steps = int(max_episode_steps)
        self.action_mode = action_mode
        self.button_mode = button_mode
        self.normalize_obs = bool(normalize_obs)
        self.render_mode = render_mode
        bounds = self.sim.bounds
        self.map_min = np.array(bounds[:3], dtype=float)
        self.map_max = np.array(bounds[3:], dtype=float)
        self.obs_center = (self.map_min + self.map_max) * 0.5
        self.obs_extent = np.maximum((self.map_max - self.map_min) * 0.5, 1.0)
        self.fall_z = float(fall_z) if fall_z is not None else float(self.map_min[2] - 200.0)

        n_dirs = int(sight_directions)
        if n_dirs == 8:
            self.sight_angles_deg = SIGHT_ANGLES_DEG
            self.sight_names = ("front", "front_left", "left", "back_left",
                                "back", "back_right", "right", "front_right")
        else:
            self.sight_angles_deg = tuple(i * 360.0 / n_dirs for i in range(n_dirs))
            self.sight_names = tuple(f"dir{i}" for i in range(n_dirs))
        self.sight_ranges = tuple(float(r) for r in sight_ranges)
        self.sight_vertical_reach = float(sight_vertical_reach)
        self.sight_scale = float(sight_scale)

        self.obs_layout = self._build_obs_layout()
        self.obs_dim = len(self.obs_layout)
        if self.normalize_obs:
            self.observation_space = spaces.Box(-10.0, 10.0, (self.obs_dim,), np.float32)
        else:
            self.observation_space = spaces.Box(-1e9, 1e9, (self.obs_dim,), np.float32)

        if action_mode == "box":
            self.action_space = spaces.Box(-1.0, 1.0, (7,), np.float32)
        elif action_mode == "dict":
            self.action_space = spaces.Dict({
                "move": spaces.Box(-1.0, 1.0, (2,), np.float32),
                "cam_delta": spaces.Box(-1.0, 1.0, (1,), np.float32),
                "buttons": spaces.MultiBinary(4),
            })
        else:
            raise ValueError("action_mode must be 'box' or 'dict'")

        self.cam_yaw = 0.0
        self.cam_turn_rate = 0.0
        self.mapped_config = {}
        self.target = np.zeros(3)
        self.target_index = 0
        self.target_is_finish = False
        self.prev_dist = 0.0
        self.best_dist = 0.0
        self.steps_since_progress = 0
        self.episode_steps = 0
        self.episode_reward = 0.0
        self._prev_buttons = [False, False, False, False]
        self._last_cp_passed = 0
        self._finished_seen = False
        self._shu_seen = False
        self.start_checkpoint = 0
        self.last_input = {}
        self._apply_stats()

    # ------------------------------------------------------------------
    # stats
    # ------------------------------------------------------------------
    def _apply_stats(self):
        mapped = self.mapper.to_config(self.stats, self.base_config)
        if self.enforce_locked_stats:
            validate_locked_training_profile(self.stats)
            validate_locked_mapped_config(mapped)
        full = dict(self.base_config)
        full.update(mapped)
        apply_config(self.sim, full)
        self.mapped_config = mapped
        self.cam_turn_rate = self.mapper.camera_turn_rate(full)
        return mapped

    def set_stats(self, profile=None, preset=None, reset=False):
        new_profile = resolve_profile(profile, preset)
        if self.enforce_locked_stats:
            validate_locked_training_profile(new_profile)
        self.stats = new_profile
        self._apply_stats()
        if reset:
            return self.reset()
        return self.stats

    def get_stats_config(self):
        return dict(self.mapped_config)

    def assert_locked_config(self):
        """Raise if the live sim config has been tampered with."""
        if not self.enforce_locked_stats:
            return True
        live = {
            "max_speed": float(self.sim.config.max_speed),
            "ground_accel": float(self.sim.config.ground_accel),
            "air_accel": float(self.sim.config.air_accel),
            "turn_rate": float(self.sim.config.turn_rate),
            "dash_speed": float(self.sim.config.dash_speed),
        }
        validate_locked_mapped_config(live)
        return True

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _build_obs_layout(self):
        names = ["pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
                 "on_ground", "jumps_remaining", "dash_ready", "slide_active",
                 "dash_gauge", "shu_gauge", "shu_active", "shu_time_remaining",
                 "target_dist", "target_dist_xy", "target_dz",
                 "target_dir_x", "target_dir_y", "target_dir_z", "target_is_finish",
                 "yaw_sin", "yaw_cos", "cam_sin", "cam_cos"]
        for name in self.sight_names:
            for r in self.sight_ranges:
                names.append(f"sight_{name}_{int(r)}_delta")
                names.append(f"sight_{name}_{int(r)}_hit")
        names.extend(["down_clearance", "down_hit"])
        return tuple(names)

    def _pos(self):
        p = self.sim.position
        return np.array([p.x, p.y, p.z], dtype=float)

    def _target_from_sim(self):
        n = len(self.sim.checkpoints)
        idx = int(self.sim.next_checkpoint)
        if idx < n:
            cp = self.sim.checkpoints[idx]
            return np.array([cp[0], cp[1], cp[2]], dtype=float), idx, False
        f = self.sim.finish
        return np.array([f.x, f.y, f.z], dtype=float), n, True

    def _dist_to(self, p):
        return float(np.linalg.norm(self._pos() - np.asarray(p, dtype=float)))

    def _yaw_towards(self, p):
        d = np.asarray(p, dtype=float) - self._pos()
        if math.hypot(d[0], d[1]) < 1e-6:
            return self.cam_yaw
        return math.atan2(float(d[0]), float(d[1]))

    def set_camera_yaw(self, yaw):
        self.cam_yaw = _wrap_pi(float(yaw))

    def _refresh_tracking(self):
        self.target, self.target_index, self.target_is_finish = self._target_from_sim()
        self.prev_dist = self._dist_to(self.target)
        self.best_dist = self.prev_dist
        self.steps_since_progress = 0
        self._last_cp_passed = int(self.sim.checkpoints_passed)

    def _parse_action(self, action):
        if self.action_mode == "box":
            a = np.asarray(action, dtype=float).reshape(-1)
            if a.size != 7:
                raise ValueError(f"box action must have 7 elements, got {a.size}")
            return (float(np.clip(a[0], -1, 1)), float(np.clip(a[1], -1, 1)),
                    float(np.clip(a[2], -1, 1)),
                    bool(a[3] > 0.5), bool(a[4] > 0.5), bool(a[5] > 0.5),
                    bool(a[6] > 0.5))
        move = np.asarray(action["move"], dtype=float).reshape(-1)
        cam = np.asarray(action["cam_delta"], dtype=float).reshape(-1)
        buttons = np.asarray(action["buttons"]).reshape(-1)
        return (float(np.clip(move[0], -1, 1)), float(np.clip(move[1], -1, 1)),
                float(np.clip(cam[0], -1, 1)),
                bool(buttons[0] > 0.5), bool(buttons[1] > 0.5),
                bool(buttons[2] > 0.5), bool(buttons[3] > 0.5))

    def _obs(self):
        st = self.sim.state()
        pos = np.array(st["pos"], dtype=float)
        vel = np.array(st["vel"], dtype=float)
        target = self.target
        d = target - pos
        dist = float(np.linalg.norm(d))
        dist_xy = float(math.hypot(d[0], d[1]))
        dz = float(d[2])
        direction = d / dist if dist > 1e-6 else np.zeros(3)

        if self.normalize_obs:
            pos_f = np.clip((pos - self.obs_center) / self.obs_extent, -1.0, 1.0)
            vmax = max(1.0, float(self.sim.config.max_speed))
            vel_f = np.clip(vel / vmax, -4.0, 4.0)
            dist_f = min(dist / 10000.0, 10.0)
            dist_xy_f = min(dist_xy / 10000.0, 10.0)
            dz_f = float(np.clip(dz / 3000.0, -3.0, 3.0))
        else:
            pos_f, vel_f, dist_f, dist_xy_f, dz_f = pos, vel, dist, dist_xy, dz

        max_jumps = max(1, int(self.sim.config.max_jumps))
        jumps_remaining = max(0, max_jumps - int(st["jumps"])) / max_jumps
        dash_ready = 1.0 if float(st["dash_cooldown"]) <= 0.0 else 0.0
        slide_active = 1.0 if float(st["slide_time"]) > 0.0 else 0.0

        dash_max = max(1e-6, float(st["dash_gauge_max"]))
        shu_max = max(1e-6, float(st["shu_gauge_max"]))
        if self.normalize_obs:
            dash_gauge_f = float(np.clip(float(st["dash_gauge"]) / dash_max, 0.0, 1.0))
            shu_gauge_f = float(np.clip(float(st["shu_gauge"]) / shu_max, 0.0, 1.0))
            shu_time_f = float(np.clip(float(st["shu_time"]) / max(1e-6, float(self.sim.config.shu_duration)),
                                       0.0, 1.0))
        else:
            dash_gauge_f = float(st["dash_gauge"])
            shu_gauge_f = float(st["shu_gauge"])
            shu_time_f = float(st["shu_time"])

        yaw = float(st["yaw"])
        cam = float(self.cam_yaw)
        feats = list(pos_f) + list(vel_f) + [
            float(bool(st["on_ground"])), jumps_remaining, dash_ready, slide_active,
            dash_gauge_f, shu_gauge_f, 1.0 if bool(st["is_shu"]) else 0.0, shu_time_f,
            dist_f, dist_xy_f, dz_f,
            float(direction[0]), float(direction[1]), float(direction[2]),
            1.0 if self.target_is_finish else 0.0,
            math.sin(yaw), math.cos(yaw), math.sin(cam), math.cos(cam),
        ]

        cy, sy = math.cos(cam), math.sin(cam)
        forward = np.array([sy, cy])
        right = np.array([cy, -sy])
        for ang_deg in self.sight_angles_deg:
            a = math.radians(ang_deg)
            dvec = forward * math.cos(a) + right * math.sin(a)
            for r in self.sight_ranges:
                x = float(pos[0] + dvec[0] * r)
                y = float(pos[1] + dvec[1] * r)
                g = self.sim.ground_height(x, y, float(pos[2] + self.sight_vertical_reach))
                if math.isfinite(g):
                    delta = float(np.clip((g - pos[2]) / self.sight_scale, -4.0, 4.0))
                    if not self.normalize_obs:
                        delta = float(g - pos[2])
                    feats.extend([delta, 1.0])
                else:
                    feats.extend([0.0, 0.0])

        g = self.sim.ground_height(float(pos[0]), float(pos[1]), float(pos[2] + 50.0))
        if math.isfinite(g):
            clearance = float(np.clip((pos[2] - g) / self.sight_scale, 0.0, 10.0))
            if not self.normalize_obs:
                clearance = float(pos[2] - g)
            feats.extend([clearance, 1.0])
        else:
            feats.extend([0.0, 0.0])

        obs = np.asarray(feats, dtype=np.float32)
        if self.normalize_obs:
            obs = np.clip(obs, -10.0, 10.0)
        return obs

    def _info(self, extra=None):
        st = self.sim.state()
        p = np.array(st["pos"], dtype=float)
        info = {
            "position": tuple(float(v) for v in p),
            "velocity": tuple(float(v) for v in st["vel"]),
            "on_ground": bool(st["on_ground"]),
            "yaw": float(st["yaw"]),
            "camera_yaw": float(self.cam_yaw),
            "next_checkpoint": int(st["next_checkpoint"]),
            "checkpoints_passed": int(st["checkpoints_passed"]),
            "num_checkpoints": int(st["num_checkpoints"]),
            "finished": bool(st["finished"]),
            "race_time": float(st["race_time"]),
            "dash_gauge": float(st["dash_gauge"]),
            "dash_gauge_max": float(st["dash_gauge_max"]),
            "shu_gauge": float(st["shu_gauge"]),
            "shu_gauge_max": float(st["shu_gauge_max"]),
            "shu_active": bool(st["is_shu"]),
            "is_shu": bool(st["is_shu"]),
            "shu_time": float(st["shu_time"]),
            "shu_ready": bool(st["shu_ready"]),
            "shu_duration": float(self.sim.config.shu_duration),
            "locked_stats": self.enforce_locked_stats,
            "start_checkpoint": int(self.start_checkpoint),
            "started_from_spawn": int(self.start_checkpoint) == 0,
            "target": [float(v) for v in self.target],
            "target_index": int(self.target_index),
            "target_is_finish": bool(self.target_is_finish),
            "distance": self._dist_to(self.target),
            "episode_steps": int(self.episode_steps),
            "episode_reward": float(self.episode_reward),
            "stats": self.stats.to_dict(),
            "mapped_config": dict(self.mapped_config),
            "last_input": dict(self.last_input),
        }
        if extra:
            info.update(extra)
        return info

    # ------------------------------------------------------------------
    # gym API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        if GYMNASIUM:
            super().reset(seed=seed)
        elif seed is not None:  # pragma: no cover
            self.seed(seed)
        opts = dict(options or {})

        if "stats" in opts or "preset" in opts:
            new_profile = resolve_profile(opts.get("stats"), opts.get("preset"))
            if self.enforce_locked_stats:
                validate_locked_training_profile(new_profile)
            self.stats = new_profile
        self._apply_stats()
        self.sim.reset()
        self.cam_yaw = float(self.sim.spawn_yaw)
        self.episode_steps = 0
        self.episode_reward = 0.0
        self._prev_buttons = [False, False, False, False]
        self._finished_seen = False
        self._shu_seen = False
        self.start_checkpoint = 0
        self.last_input = {}

        if "checkpoint" in opts:
            k = int(opts["checkpoint"])
            if not (0 <= k < len(self.sim.checkpoints)):
                raise ValueError(f"checkpoint index {k} out of range")
            self.start_checkpoint = int(k)
            self.sim.teleport_to_checkpoint(k)
            cp = self.sim.checkpoints[k]
            g = self.sim.ground_height(cp[0], cp[1], cp[2])
            if math.isfinite(g):
                self.sim.set_state(cp[0], cp[1], float(g) + 2.0, 0, 0, 0,
                                   float(self.sim.yaw), True)
        elif "teleport" in opts:
            self.start_checkpoint = -1
            x, y, z = opts["teleport"]
            self.sim.teleport(float(x), float(y), float(z))

        self._refresh_tracking()
        if "camera_yaw" in opts:
            self.cam_yaw = float(opts["camera_yaw"])
        else:
            self.cam_yaw = self._yaw_towards(self.target)
        self.cam_yaw = _wrap_pi(self.cam_yaw)

        obs = self._obs()
        info = self._info({"reset": True})
        if GYMNASIUM:
            return obs, info
        return obs  # pragma: no cover

    def step(self, action):
        self.episode_steps += 1
        mx, my, cam_delta, jump_raw, dash_raw, slide_raw, shu_raw = self._parse_action(action)
        self.cam_yaw = _wrap_pi(self.cam_yaw + cam_delta * self.cam_turn_rate * self.dt)

        raw_buttons = [jump_raw, dash_raw, slide_raw, shu_raw]
        if self.button_mode == "edge":
            buttons = [raw_buttons[i] and not self._prev_buttons[i] for i in range(4)]
        else:
            buttons = raw_buttons
        self._prev_buttons = raw_buttons

        old_target = self.target.copy()
        old_dist = self._dist_to(old_target)
        self.last_input = {
            "move_x": float(mx), "move_y": float(my), "cam_yaw": float(self.cam_yaw),
            "jump": bool(buttons[0]), "dash": bool(buttons[1]),
            "slide": bool(buttons[2]), "shu": bool(buttons[3]), "dt": float(self.dt),
        }
        self.sim.step(mx, my, self.cam_yaw, buttons[0], buttons[1], buttons[2],
                      buttons[3], self.dt)
        st = self.sim.state()
        pos = np.array(st["pos"], dtype=float)
        progress = old_dist - float(np.linalg.norm(pos - old_target))

        rc = self.reward_cfg
        comps = {
            "progress": progress * rc.progress_scale,
            "time": -rc.time_penalty,
            "checkpoint": 0.0,
            "finish": 0.0,
            "fall": 0.0,
            "stagnation": 0.0,
            "shu": 0.0,
        }

        if bool(st["is_shu"]):
            if not self._shu_seen:
                comps["shu"] += rc.shu_activation_bonus
                self._shu_seen = True
        else:
            self._shu_seen = False

        passed = int(st["checkpoints_passed"])
        if passed > self._last_cp_passed:
            comps["checkpoint"] += rc.checkpoint_bonus * (passed - self._last_cp_passed)
            self._last_cp_passed = passed
        if bool(st["finished"]) and not self._finished_seen:
            comps["finish"] += rc.finish_bonus
            self._finished_seen = True

        new_target, new_idx, new_finish = self._target_from_sim()
        target_changed = (new_idx != self.target_index) or (new_finish != self.target_is_finish)
        if target_changed:
            self.target = new_target
            self.target_index = new_idx
            self.target_is_finish = new_finish
            self.prev_dist = float(np.linalg.norm(pos - new_target))
            self.best_dist = self.prev_dist
            self.steps_since_progress = 0
        else:
            self.prev_dist = float(np.linalg.norm(pos - new_target))
            if self.prev_dist < self.best_dist - rc.stagnation_min_progress:
                self.best_dist = self.prev_dist
                self.steps_since_progress = 0
            else:
                self.steps_since_progress += 1

        terminated = False
        reason = ""
        if bool(st["finished"]):
            terminated = True
            reason = "finished"
        if pos[2] < self.fall_z:
            comps["fall"] -= rc.fall_penalty
            terminated = True
            reason = "fell"
        if self.steps_since_progress >= rc.stagnation_steps:
            comps["stagnation"] -= rc.stagnation_penalty
            terminated = True
            reason = reason or "stagnated"

        truncated = (not terminated) and self.episode_steps >= self.max_episode_steps
        if truncated:
            reason = "max_steps"

        reward = float(sum(comps.values()))
        if rc.reward_clip is not None:
            reward = float(np.clip(reward, -abs(rc.reward_clip), abs(rc.reward_clip)))
        self.episode_reward += reward

        obs = self._obs()
        info = self._info({
            "reward_components": comps,
            "termination_reason": reason,
            "is_success": reason == "finished",
            "is_fall": reason == "fell",
            "is_stagnation": reason == "stagnated",
        })
        if GYMNASIUM:
            return obs, reward, terminated, truncated, info
        return obs, reward, terminated or truncated, info  # pragma: no cover

    def render(self):
        if self.render_mode is None:
            return None
        raise NotImplementedError("PEACH gym rendering is not implemented")

    def close(self):
        pass
