"""TalesRunner-style stat profile -> PeachSim Config mapping (Stage 4).

The mapping is a transparent, tunable model expressed as multipliers around a
reference profile (top speed 17 / acceleration 16 / control 8 / no dash bonus /
no propulsion) that reproduces the current simulator defaults.

Fields
------
max_speed             -> Config.max_speed
acceleration          -> Config.ground_accel, Config.air_accel
control               -> Config.turn_rate (also drives camera steering in the env)
dash_speed_bonus_pct  -> Config.dash_speed
propulsion_pct        -> Config.ground_accel / Config.air_accel (+ partial dash)
extras                -> any additional Config field override (jump_speed, ...)
"""
import math
from dataclasses import dataclass, field
from typing import Dict, Mapping

from config_tools import CONFIG_FIELDS, INT_FIELDS

REFERENCE_STATS = {
    "max_speed": 17.0,
    "acceleration": 16.0,
    "control": 8.0,
    "dash_speed_bonus_pct": 0.0,
    "propulsion_pct": 0.0,
}

DEFAULT_BASE_CONFIG = {
    "max_speed": 4200.0,
    "ground_accel": 26000.0,
    "air_accel": 9000.0,
    "turn_rate": 18.0,
    "dash_speed": 9000.0,
    "jump_speed": 3000.0,
    "double_jump_speed": 2800.0,
}

STAT_RANGES = {
    "max_speed": (1.0, 40.0),
    "acceleration": (0.0, 40.0),
    "control": (0.0, 30.0),
    "dash_speed_bonus_pct": (-50.0, 200.0),
    "propulsion_pct": (-50.0, 300.0),
}

CLAMPS = {
    "max_speed": (300.0, 40000.0),
    "ground_accel": (500.0, 400000.0),
    "air_accel": (50.0, 200000.0),
    "turn_rate": (0.5, 120.0),
    "dash_speed": (300.0, 60000.0),
}

STATE_ALIASES = {
    "max_speed": ("max_speed", "top_speed", "speed"),
    "acceleration": ("acceleration", "accel", "acceleration_stat"),
    "control": ("control", "handling", "control_stat"),
    "dash_speed_bonus_pct": ("dash_speed_bonus_pct", "dash_bonus", "dash_speed_bonus"),
    "propulsion_pct": ("propulsion_pct", "propulsion", "thrust", "propulsion_bonus"),
    "extras": ("extras", "additional", "extra", "overrides"),
}
EXTRAS_ALIASES = ("extras", "additional", "extra", "overrides")


def _pick(d, keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


@dataclass
class StatProfile:
    max_speed: float = 17.0
    acceleration: float = 16.0
    control: float = 8.0
    dash_speed_bonus_pct: float = 10.0
    propulsion_pct: float = 30.0
    extras: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        for name, (lo, hi) in STAT_RANGES.items():
            v = float(getattr(self, name))
            if not math.isfinite(v) or not (lo <= v <= hi):
                raise ValueError(f"{name}={v} outside [{lo}, {hi}]")
            setattr(self, name, v)
        clean = {}
        for k, v in dict(self.extras or {}).items():
            if k not in CONFIG_FIELDS:
                raise ValueError(f"unknown extra config field: {k}")
            if not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"extra {k} must be a finite number")
            clean[k] = int(v) if k in INT_FIELDS else float(v)
        self.extras = clean

    @classmethod
    def from_dict(cls, d: Mapping) -> "StatProfile":
        d = dict(d)
        kwargs = {}
        for name, aliases in STATE_ALIASES.items():
            if name == "extras":
                continue
            v = _pick(d, aliases)
            if v is not None:
                kwargs[name] = float(v)
        extras = _pick(d, EXTRAS_ALIASES, {})
        kwargs["extras"] = dict(extras or {})
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return {
            "max_speed": self.max_speed,
            "acceleration": self.acceleration,
            "control": self.control,
            "dash_speed_bonus_pct": self.dash_speed_bonus_pct,
            "propulsion_pct": self.propulsion_pct,
            "extras": dict(self.extras),
        }

    def copy(self, **overrides) -> "StatProfile":
        d = self.to_dict()
        d.update(overrides)
        return StatProfile.from_dict(d)


@dataclass
class StatMapping:
    speed_per_point: float = 0.035
    acceleration_per_point: float = 0.045
    control_per_point: float = 0.06
    propulsion_dash_gain: float = 0.15
    camera_turn_scale: float = 0.15
    camera_turn_max: float = 4.0


# Teached/training runs are locked to the official values requested for this
# project.  A profile that differs in any field (or adds an extra override) is
# rejected unless the caller explicitly disables enforcement.
LOCKED_TRAINING_STATS = StatProfile(17.0, 16.0, 8.0, 10.0, 30.0)
LOCKED_STAT_VALUES = {
    "max_speed": 17.0,
    "acceleration": 16.0,
    "control": 8.0,
    "dash_speed_bonus_pct": 10.0,
    "propulsion_pct": 30.0,
}

PRESETS = {
    "tales_default": StatProfile(17.0, 16.0, 8.0, 10.0, 30.0),
    "reference": StatProfile(17.0, 16.0, 8.0, 0.0, 0.0),
    "speed_20": StatProfile(20.0, 16.0, 8.0, 10.0, 30.0),
    "control_12": StatProfile(17.0, 16.0, 12.0, 10.0, 30.0),
}
DEFAULT_PRESET = "tales_default"


def is_locked_training_profile(profile) -> bool:
    p = resolve_profile(profile) if not isinstance(profile, StatProfile) else profile
    if p.extras:
        return False
    return all(math.isclose(float(getattr(p, k)), v, rel_tol=0.0, abs_tol=1e-9)
               for k, v in LOCKED_STAT_VALUES.items())


def validate_locked_training_profile(profile) -> StatProfile:
    p = resolve_profile(profile) if not isinstance(profile, StatProfile) else profile
    if p.extras:
        raise ValueError("locked training stats do not allow extra config overrides")
    bad = [k for k, v in LOCKED_STAT_VALUES.items()
           if not math.isclose(float(getattr(p, k)), v, rel_tol=0.0, abs_tol=1e-9)]
    if bad:
        raise ValueError(
            "locked training stats require max_speed=17, acceleration=16, "
            "control=8, dash_speed_bonus_pct=10, propulsion_pct=30; "
            f"bad fields: {bad}")
    return p


def resolve_profile(profile=None, preset=None) -> StatProfile:
    if isinstance(profile, StatProfile):
        return profile
    if isinstance(profile, Mapping):
        return StatProfile.from_dict(profile)
    if profile is not None and isinstance(profile, str):
        preset = profile
    name = preset or DEFAULT_PRESET
    if name not in PRESETS:
        raise KeyError(f"unknown stat preset {name!r}; available: {sorted(PRESETS)}")
    return PRESETS[name].copy()


class StatMapper:
    def __init__(self, base_config=None, mapping=None):
        base = dict(DEFAULT_BASE_CONFIG)
        if base_config:
            base.update({k: float(v) for k, v in base_config.items()
                         if k in CONFIG_FIELDS})
        self.base_config = base
        self.mapping = mapping or StatMapping()

    def to_config(self, profile, base_config=None) -> dict:
        profile = resolve_profile(profile) if not isinstance(profile, StatProfile) else profile
        b = dict(self.base_config)
        if base_config:
            b.update(base_config)
        m = self.mapping
        speed_mult = 1.0 + m.speed_per_point * (profile.max_speed - REFERENCE_STATS["max_speed"])
        accel_mult = 1.0 + m.acceleration_per_point * (profile.acceleration - REFERENCE_STATS["acceleration"])
        control_mult = 1.0 + m.control_per_point * (profile.control - REFERENCE_STATS["control"])
        prop = 1.0 + profile.propulsion_pct / 100.0
        dash_mult = (1.0 + profile.dash_speed_bonus_pct / 100.0) * (
            1.0 + m.propulsion_dash_gain * profile.propulsion_pct / 100.0)

        cfg = {
            "max_speed": float(b["max_speed"]) * speed_mult,
            "ground_accel": float(b["ground_accel"]) * accel_mult * prop,
            "air_accel": float(b["air_accel"]) * accel_mult * prop,
            "turn_rate": float(b["turn_rate"]) * control_mult,
            "dash_speed": float(b["dash_speed"]) * dash_mult,
        }
        cfg.update(profile.extras)
        for k, (lo, hi) in CLAMPS.items():
            if k in cfg:
                cfg[k] = min(hi, max(lo, float(cfg[k])))
        return cfg

    def camera_turn_rate(self, config) -> float:
        return min(self.mapping.camera_turn_max,
                   self.mapping.camera_turn_scale * float(config["turn_rate"]))

    def apply_to_sim(self, sim, profile, base_config=None) -> dict:
        """Apply mapped stats to sim immediately (no reset). Returns mapped config."""
        from config_tools import apply_config
        cfg = self.to_config(profile, base_config)
        apply_config(sim, cfg)
        return cfg


LOCKED_TRAINING_MAPPED_CONFIG = StatMapper(DEFAULT_BASE_CONFIG).to_config(
    LOCKED_TRAINING_STATS)


def validate_locked_mapped_config(mapped: Mapping) -> dict:
    """Reject a mapped config that would grant cheat-level core physics."""
    bad = []
    for k, expected in LOCKED_TRAINING_MAPPED_CONFIG.items():
        got = float(mapped.get(k, float("nan")))
        if not math.isclose(got, expected, rel_tol=0.0, abs_tol=1e-4):
            bad.append((k, got, expected))
    if bad:
        raise ValueError(f"mapped config does not match locked training values: {bad}")
    return dict(mapped)
