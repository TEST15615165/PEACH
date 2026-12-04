"""Shared helpers for reading/writing PeachSim Config objects."""
import json

CONFIG_FIELDS = [
    "gravity", "max_fall_speed", "radius", "height", "slide_height",
    "max_speed", "ground_accel", "air_accel", "ground_friction", "air_drag",
    "turn_rate", "jump_speed", "double_jump_speed", "max_jumps",
    "dash_speed", "dash_duration", "dash_cooldown",
    "slide_min_speed", "slide_duration", "slide_friction",
    "dash_gauge_max", "dash_gauge_cost", "dash_gauge_regen",
    "shu_gauge_max", "shu_charge_run", "shu_charge_dash", "shu_charge_land",
    "shu_charge_slide", "shu_duration", "shu_dash_cooldown",
    "shu_speed_mult", "shu_accel_mult", "shu_dash_speed_mult", "shu_friction_mult",
    "step_height", "snap_distance", "max_slope_deg", "fixed_dt",
    "checkpoint_radius", "finish_radius",
]

INT_FIELDS = {"max_jumps"}

# units are documentation only; all values are in engine units (Z-up, seconds).
CONFIG_UNITS = {
    "gravity": "units/s^2", "max_fall_speed": "units/s", "radius": "units",
    "height": "units", "slide_height": "units", "max_speed": "units/s",
    "ground_accel": "units/s^2", "air_accel": "units/s^2",
    "ground_friction": "1/s", "air_drag": "1/s", "turn_rate": "rad/s",
    "jump_speed": "units/s", "double_jump_speed": "units/s", "max_jumps": "count",
    "dash_speed": "units/s", "dash_duration": "s", "dash_cooldown": "s",
    "slide_min_speed": "units/s", "slide_duration": "s", "slide_friction": "1/s",
    "dash_gauge_max": "gauge", "dash_gauge_cost": "gauge", "dash_gauge_regen": "gauge/s",
    "shu_gauge_max": "gauge", "shu_charge_run": "gauge/s",
    "shu_charge_dash": "gauge", "shu_charge_land": "gauge", "shu_charge_slide": "gauge",
    "shu_duration": "s", "shu_dash_cooldown": "s",
    "shu_speed_mult": "x", "shu_accel_mult": "x", "shu_dash_speed_mult": "x",
    "shu_friction_mult": "x",
    "step_height": "units", "snap_distance": "units", "max_slope_deg": "deg",
    "fixed_dt": "s", "checkpoint_radius": "units", "finish_radius": "units",
}


def config_to_dict(sim):
    c = sim.config
    out = {}
    for name in CONFIG_FIELDS:
        val = getattr(c, name)
        out[name] = int(val) if name in INT_FIELDS else float(val)
    return out


def apply_config(sim, cfg, strict=False):
    """Apply a flat or {'config': {...}} dict to sim.config. Returns applied dict."""
    if cfg is None:
        return {}
    if "config" in cfg and isinstance(cfg["config"], dict):
        cfg = cfg["config"]
    if "best_config" in cfg and isinstance(cfg["best_config"], dict):
        cfg = cfg["best_config"]
    applied = {}
    c = sim.config
    for k, v in cfg.items():
        if k not in CONFIG_FIELDS:
            if strict:
                raise KeyError(f"unknown config field: {k}")
            continue
        setattr(c, k, int(v) if k in INT_FIELDS else float(v))
        applied[k] = int(v) if k in INT_FIELDS else float(v)
    return applied


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_config(path, sim_or_dict, extra_meta=None):
    d = config_to_dict(sim_or_dict) if hasattr(sim_or_dict, "config") else dict(sim_or_dict)
    payload = {"config": d}
    if extra_meta:
        payload["meta"] = extra_meta
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return path
