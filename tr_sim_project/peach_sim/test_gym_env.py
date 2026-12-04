"""Stage-4 tests: stat mapping + Gymnasium environment behaviour (no PPO).

Run:
    python test_gym_env.py
"""
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gymnasium as gym  # noqa: E402
from peach_env import PeachGymEnv, RewardConfig  # noqa: E402
from stats import (DEFAULT_BASE_CONFIG, PRESETS, StatMapper,  # noqa: E402
                   StatProfile)

MAP = os.path.join(HERE, "peach_map.bin")
PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"[FAIL] {name}" + (f"  ({detail})" if detail else ""))


def close(a, b, tol=1e-3):
    return abs(float(a) - float(b)) <= tol


def main():
    print("=" * 74)
    print("STAGE 4: STAT MAPPING")
    print("=" * 74)
    mapper = StatMapper(DEFAULT_BASE_CONFIG)
    preset = PRESETS["tales_default"]
    cfg = mapper.to_config(preset)
    print("tales_default ->", {k: round(v, 3) for k, v in cfg.items()})
    check("preset max_speed == 4200", close(cfg["max_speed"], 4200.0), cfg["max_speed"])
    check("preset ground_accel == 33800", close(cfg["ground_accel"], 33800.0), cfg["ground_accel"])
    check("preset air_accel == 11700", close(cfg["air_accel"], 11700.0), cfg["air_accel"])
    check("preset turn_rate == 18", close(cfg["turn_rate"], 18.0), cfg["turn_rate"])
    check("preset dash_speed == 10345.5", close(cfg["dash_speed"], 10345.5), cfg["dash_speed"])

    profile2 = StatProfile(max_speed=20, acceleration=18, control=10,
                           dash_speed_bonus_pct=20, propulsion_pct=50)
    cfg2 = mapper.to_config(profile2)
    check("higher stats raise speed", cfg2["max_speed"] > cfg["max_speed"])
    check("propulsion raises accel", cfg2["ground_accel"] > cfg["ground_accel"])
    check("control raises turn_rate", cfg2["turn_rate"] > cfg["turn_rate"])
    check("dash bonus raises dash", cfg2["dash_speed"] > cfg["dash_speed"])

    extra = StatProfile(extras={"jump_speed": 3333, "dash_cooldown": 0.7})
    cfg3 = mapper.to_config(extra)
    check("extra jump override", close(cfg3["jump_speed"], 3333.0))
    check("extra cooldown override", close(cfg3["dash_cooldown"], 0.7))

    alias = StatProfile.from_dict({"top_speed": 18, "accel": 17, "handling": 9,
                                   "dash_bonus": 15, "propulsion": 25})
    check("stat aliases parsed",
          alias.max_speed == 18 and alias.acceleration == 17 and alias.control == 9
          and alias.dash_speed_bonus_pct == 15 and alias.propulsion_pct == 25)

    try:
        StatProfile(max_speed=999)
        bad_range = False
    except ValueError:
        bad_range = True
    check("out-of-range stat rejected", bad_range)

    try:
        StatProfile(extras={"not_a_field": 1})
        bad_extra = False
    except ValueError:
        bad_extra = True
    check("unknown extra field rejected", bad_extra)

    print("\n" + "=" * 74)
    print("STAGE 4: GYM ENVIRONMENT")
    print("=" * 74)
    env = PeachGymEnv(MAP, preset="tales_default", max_episode_steps=120)
    check("is gymnasium Env", isinstance(env, gym.Env))
    check("observation space is Box", isinstance(env.observation_space, gym.spaces.Box))
    check("action space is Box", isinstance(env.action_space, gym.spaces.Box))
    check("action shape (7,)", env.action_space.shape == (7,), env.action_space.shape)
    check("observation dim == 59", env.observation_space.shape == (59,),
          env.observation_space.shape)

    obs, info = env.reset(seed=0)
    check("reset returns obs/info", obs is not None and isinstance(info, dict))
    check("reset obs shape", obs.shape == env.observation_space.shape, obs.shape)
    check("reset obs dtype float32", obs.dtype == np.float32, obs.dtype)
    check("reset obs inside space", env.observation_space.contains(obs))
    check("reset info target", info["target_index"] == 1 and not info["target_is_finish"])
    check("reset on ground info present", "on_ground" in info)
    check("obs dash gauge starts full", close(obs[10], 1.0), obs[10])
    check("obs shu gauge starts empty", close(obs[11], 0.0), obs[11])
    check("obs shu starts inactive", close(obs[12], 0.0) and close(obs[13], 0.0),
          (obs[12], obs[13]))

    cfg = env.get_stats_config()
    check("stats applied to sim max_speed", close(env.sim.config.max_speed, cfg["max_speed"]),
          f"{env.sim.config.max_speed} vs {cfg['max_speed']}")
    check("stats applied to sim ground_accel",
          close(env.sim.config.ground_accel, cfg["ground_accel"]))
    check("stats applied to sim dash_speed", close(env.sim.config.dash_speed, cfg["dash_speed"]))
    check("locked training config exact",
          close(env.sim.config.max_speed, 4200.0)
          and close(env.sim.config.ground_accel, 33800.0)
          and close(env.sim.config.air_accel, 11700.0)
          and close(env.sim.config.turn_rate, 18.0)
          and close(env.sim.config.dash_speed, 10345.5))

    try:
        env.set_stats(StatProfile(max_speed=20, acceleration=18, control=10))
        cheat_rejected = False
    except ValueError:
        cheat_rejected = True
    check("locked env rejects higher stats", cheat_rejected)

    try:
        PeachGymEnv(MAP, stats=StatProfile(extras={"jump_speed": 9999}))
        extra_rejected = False
    except ValueError:
        extra_rejected = True
    check("locked env rejects extra overrides", extra_rejected)

    env_init = PeachGymEnv(MAP, preset="tales_default", enforce_locked_stats=False)
    check("init applies stats immediately",
          close(env_init.sim.config.max_speed, 4200.0)
          and close(env_init.sim.config.ground_accel, 33800.0),
          env_init.sim.config.max_speed)
    env_init.reset(options={"preset": "reference"})
    check("reset preset override applied",
          close(env_init.sim.config.dash_speed, 9000.0)
          and close(env_init.sim.config.ground_accel, 26000.0),
          env_init.sim.config.dash_speed)

    env_u = PeachGymEnv(MAP, preset="tales_default", enforce_locked_stats=False)
    env_u.set_stats(StatProfile(max_speed=20, acceleration=18, control=10,
                                dash_speed_bonus_pct=20, propulsion_pct=50))
    check("set_stats immediate max_speed", close(env_u.sim.config.max_speed, cfg2["max_speed"]),
          env_u.sim.config.max_speed)
    env_u.sim.config.max_speed = 1.0
    env_u.reset()
    check("reset reapplies stats", close(env_u.sim.config.max_speed, cfg2["max_speed"]),
          env_u.sim.config.max_speed)

    # random step loop
    env = PeachGymEnv(MAP, preset="tales_default", max_episode_steps=120)
    env.reset(seed=1)
    finite = True
    ok_shapes = True
    for _ in range(120):
        a = env.action_space.sample()
        obs, rew, term, trunc, info = env.step(a)
        finite = finite and np.isfinite(rew) and np.all(np.isfinite(obs))
        ok_shapes = ok_shapes and obs.shape == env.observation_space.shape
        if term or trunc:
            obs, info = env.reset()
    check("random step loop finite", finite)
    check("random step obs shape", ok_shapes)

    print("\n-- checkpoint reset options --")
    env = PeachGymEnv(MAP, preset="tales_default")
    obs, info = env.reset(options={"checkpoint": 7})
    p = env.sim.position
    check("cp7 reset uses walkable floor (not 4711 slope sample)",
          4150.0 < p.z < 4180.0, p.z)
    check("cp7 reset targets cp8", info["target_index"] == 8, info["target_index"])

    print("\n-- progress reward --")
    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset(options={"checkpoint": 4})  # big flat platform, target cp5
    d0 = env._dist_to(env.target)
    total_progress = 0.0
    for _ in range(20):
        obs, rew, term, trunc, info = env.step(np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.float32))
        total_progress += info["reward_components"]["progress"]
        if term or trunc:
            break
    d1 = env._dist_to(env.target)
    check("moving toward target reduces distance", d1 < d0, f"{d0:.1f} -> {d1:.1f}")
    check("progress reward positive", total_progress > 0, total_progress)
    check("time penalty applied", info["reward_components"]["time"] < 0)

    print("\n-- checkpoint bonus --")
    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset(options={"checkpoint": 4})  # next target cp5
    env.sim.config.checkpoint_radius = 1e6
    cp5 = env.sim.checkpoints[5]
    env.sim.set_state(cp5[0], cp5[1], cp5[3], 0, 0, 0, env.sim.yaw, True)
    before = env.sim.checkpoints_passed
    obs, rew, term, trunc, info = env.step(np.zeros(7, dtype=np.float32))
    check("checkpoint advanced", info["checkpoints_passed"] == before + 1,
          f"{before} -> {info['checkpoints_passed']}")
    check("checkpoint bonus awarded", close(info["reward_components"]["checkpoint"], 10.0),
          info["reward_components"]["checkpoint"])

    print("\n-- finish bonus --")
    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset(options={"checkpoint": 9})  # all checkpoints passed, target finish
    env.sim.config.finish_radius = 1e6
    f = env.sim.finish
    fg = env.sim.finish  # finish point; ground is finish_ground, use a point above floor
    ground = env.sim.ground_height(f.x, f.y, f.z)
    env.sim.set_state(f.x, f.y, float(ground) + 2.0, 0, 0, 0, env.sim.yaw, True)
    obs, rew, term, trunc, info = env.step(np.zeros(7, dtype=np.float32))
    check("finish triggered", info["is_success"] and term, info["termination_reason"])
    check("finish bonus awarded", close(info["reward_components"]["finish"], 50.0),
          info["reward_components"]["finish"])

    print("\n-- fall termination --")
    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset()
    env.fall_z = 500.0
    env.sim.teleport(float(env.map_max[0]) + 5000.0, float(env.sim.spawn.y), 450.0)
    obs, rew, term, trunc, info = env.step(np.zeros(7, dtype=np.float32))
    check("fall terminates", term and info["is_fall"], info["termination_reason"])
    check("fall penalty applied", close(info["reward_components"]["fall"], -10.0),
          info["reward_components"]["fall"])

    print("\n-- stagnation termination --")
    env = PeachGymEnv(MAP, preset="tales_default", reward_config=RewardConfig(
        stagnation_steps=3, stagnation_min_progress=1e9))
    env.reset(options={"checkpoint": 4})
    term = False
    info = {}
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(np.zeros(7, dtype=np.float32))
    check("stagnation terminates", term and info["is_stagnation"], info["termination_reason"])
    check("stagnation penalty applied", close(info["reward_components"]["stagnation"], -10.0),
          info["reward_components"]["stagnation"])

    print("\n-- truncation --")
    env = PeachGymEnv(MAP, preset="tales_default", max_episode_steps=3,
                      reward_config=RewardConfig(stagnation_steps=1000))
    env.reset()
    trunc = False
    term = False
    for _ in range(3):
        obs, rew, term, trunc, info = env.step(np.zeros(7, dtype=np.float32))
    check("max episode steps truncates", trunc and not term, info["termination_reason"])

    print("\n-- jump / double jump edge buttons --")
    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset()
    for _ in range(60):
        env.step(np.zeros(7, dtype=np.float32))
    check("settled on ground", env.sim.on_ground, env.sim.position)
    for _ in range(1):
        env.step(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32))
    j1 = env.sim.jumps
    for _ in range(2):
        env.step(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32))
    j_hold = env.sim.jumps
    check("single jump on press", j1 == 1, j1)
    check("held jump does not auto double", j_hold == 1, j_hold)
    env.step(np.zeros(7, dtype=np.float32))
    env.step(np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.float32))
    check("second press triggers double jump", env.sim.jumps == 2, env.sim.jumps)

    print("\n-- dash gauge / SHU transformation --")
    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset()
    for _ in range(60):
        env.step(np.zeros(7, dtype=np.float32))
    p = env.sim.position
    env.sim.set_state(p.x, p.y, p.z, 0, 0, 0, env.sim.yaw, True,
                      0, 0, 0, 0, 100.0, 100.0, 0.0)
    obs, rew, term, trunc, info = env.step(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32))
    check("SHU activates at full gauge", info["is_shu"], info["shu_time"])
    check("SHU consumes gauge to zero", close(info["shu_gauge"], 0.0), info["shu_gauge"])
    check("obs SHU active/time updated", obs[12] > 0.5 and obs[13] > 0.9,
          (obs[12], obs[13]))
    g_before = info["dash_gauge"]
    obs, rew, term, trunc, info2 = env.step(np.array([0, 1, 0, 0, 1, 0, 0],
                                                     dtype=np.float32))
    check("SHU dash does not consume dash gauge",
          close(info2["dash_gauge"], g_before), f"{g_before} -> {info2['dash_gauge']}")
    speed = math.hypot(info2["velocity"][0], info2["velocity"][1])
    check("SHU dash reaches boosted speed", speed > 9000.0, speed)

    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset()
    for _ in range(60):
        env.step(np.zeros(7, dtype=np.float32))
    g0 = env.sim.dash_gauge
    obs, rew, term, trunc, info = env.step(np.array([1, 0, 0, 0, 1, 0, 0],
                                                     dtype=np.float32))
    check("normal dash consumes dash gauge", info["dash_gauge"] < g0,
          f"{g0} -> {info['dash_gauge']}")

    env = PeachGymEnv(MAP, preset="tales_default")
    env.reset()
    for _ in range(60):
        env.step(np.zeros(7, dtype=np.float32))
    for _ in range(120):
        env.step(np.array([0, 1, 0, 0, 0, 0, 0], dtype=np.float32))
    check("running charges SHU gauge", env.sim.shu_gauge > 0.0, env.sim.shu_gauge)

    print("\n-- dict action mode --")
    envd = PeachGymEnv(MAP, preset="tales_default", action_mode="dict")
    check("dict action space", isinstance(envd.action_space, gym.spaces.Dict))
    obs, info = envd.reset(seed=2)
    a = envd.action_space.sample()
    obs, rew, term, trunc, info = envd.step(a)
    check("dict action step", obs.shape == envd.observation_space.shape
          and np.isfinite(rew) and isinstance(info, dict))

    print("\n" + "=" * 74)
    print(f"RESULT: {PASS} passed, {FAIL} failed")
    print("=" * 74)
    if FAIL:
        sys.exit(1)


if __name__ == "__main__":
    main()
