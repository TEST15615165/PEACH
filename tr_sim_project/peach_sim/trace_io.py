"""Recording/trace I/O for Stage-3 replay and calibration.

Frame semantics
---------------
``frames[0]`` is the initial state before any input is applied.
For i >= 1, ``frames[i]`` is the state reached by applying ``frames[i].input``
for the interval ``t[i] - t[i-1]`` (unless replay is run with an input lag).

Accepted JSON
-------------
    {"meta": {...}, "initial": {...}, "frames": [frame, ...]}
or a bare ``[frame, ...]`` list.

A frame may look like any of:
    {"t": 0.1, "pos": [x, y, z], "vel": [vx, vy, vz], "yaw": 0.0,
     "input": {"move_x": 1, "move_y": 0, "cam_yaw": 0.0,
               "jump": 1, "dash": 0, "slide": 0}}
    {"t": 0.1, "x": .., "y": .., "z": .., "mx": .., "my": .., ...}
    {"time": .., "position": [..], "move_x": .., "jump": true, ...}

Accepted CSV columns (aliases in parentheses):
    t(time), x, y, z, yaw, move_x(mx), move_y(my), cam_yaw(camyaw),
    jump, dash, slide, optional vx, vy, vz
"""
import csv
import json
import math
import os

import numpy as np

POS_KEYS = ("pos", "position", "p", "xyz")
VEL_KEYS = ("vel", "velocity", "v", "vxyz")
YAW_KEYS = ("yaw", "heading", "rotation")
TIME_KEYS = ("t", "time", "timestamp")
INPUT_KEYS = {
    "mx": ("move_x", "mx", "input_x", "x_axis"),
    "my": ("move_y", "my", "input_y", "y_axis"),
    "cam": ("cam_yaw", "camyaw", "camera_yaw", "cam", "camera"),
    "jump": ("jump", "jump_pressed", "jump_key"),
    "dash": ("dash", "dash_pressed", "dash_key"),
    "slide": ("slide", "slide_pressed", "slide_key"),
}


def _first(d, keys, default=None):
    for k in keys:
        if k in d:
            return d[k]
    return default


def _as_vec3(v):
    if isinstance(v, dict):
        return np.array([float(v["x"]), float(v["y"]), float(v["z"])], dtype=float)
    a = np.asarray(v, dtype=float).reshape(-1)
    if a.size < 3:
        raise ValueError(f"expected 3 components, got {a}")
    return a[:3].astype(float)


def _parse_pos(fr):
    v = _first(fr, POS_KEYS)
    if v is not None:
        return _as_vec3(v)
    if all(k in fr for k in ("x", "y", "z")):
        return np.array([float(fr["x"]), float(fr["y"]), float(fr["z"])])
    raise KeyError(f"frame has no position: {sorted(fr.keys())}")


def _parse_opt_vec3(fr, keys):
    v = _first(fr, keys)
    if v is None:
        if all(k in fr for k in ("vx", "vy", "vz")):
            return np.array([float(fr["vx"]), float(fr["vy"]), float(fr["vz"])])
        return None
    return _as_vec3(v)


def _parse_opt_float(fr, keys):
    v = _first(fr, keys)
    return None if v is None else float(v)


def _parse_input(fr):
    src = fr.get("input", fr)
    if not isinstance(src, dict):
        raise ValueError("frame.input must be an object")
    out = []
    for key in ("mx", "my", "cam"):
        v = _first(src, INPUT_KEYS[key], 0.0)
        out.append(float(v))
    for key in ("jump", "dash", "slide"):
        v = _first(src, INPUT_KEYS[key], 0.0)
        out.append(1.0 if float(v) > 0.5 else 0.0)
    return out


def estimate_velocity(t, pos):
    t = np.asarray(t, dtype=float)
    pos = np.asarray(pos, dtype=float)
    if len(t) < 2:
        return np.zeros_like(pos)
    tt = t.copy()
    for i in range(1, len(tt)):
        if tt[i] <= tt[i - 1]:
            tt[i] = tt[i - 1] + 1e-6
    return np.gradient(pos, tt, axis=0)


class Trace:
    def __init__(self, t, pos, inputs, vel=None, yaw=None, meta=None,
                 initial=None, source=None):
        self.t = np.asarray(t, dtype=float)
        self.pos = np.asarray(pos, dtype=float)
        self.inputs = np.asarray(inputs, dtype=float)
        self.meta = dict(meta or {})
        self.initial = dict(initial) if initial else None
        self.source = source
        self.vel = np.asarray(vel, dtype=float) if vel is not None else None
        self.yaw = np.asarray(yaw, dtype=float) if yaw is not None else None
        if self.pos.ndim != 2 or self.pos.shape[1] != 3:
            raise ValueError("pos must be N x 3")
        if self.inputs.ndim != 2 or self.inputs.shape[1] != 6:
            raise ValueError("inputs must be N x 6")
        if not (len(self.t) == len(self.pos) == len(self.inputs)):
            raise ValueError("t / pos / inputs length mismatch")
        if len(self.t) < 2:
            raise ValueError("trace needs at least 2 frames")
        if not np.all(np.isfinite(self.pos)) or not np.all(np.isfinite(self.inputs)):
            raise ValueError("trace contains NaN/Inf")
        d = np.diff(self.t)
        if np.any(d <= 0):
            raise ValueError("timestamps must be strictly increasing")

    @property
    def n(self):
        return len(self.t)

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0])

    @property
    def fps(self):
        return float(self.meta.get("fps", 1.0 / np.median(np.diff(self.t))))

    def initial_state(self):
        vel0 = None
        yaw0 = None
        on_ground = None
        jumps = 0
        if self.initial:
            if "position" in self.initial or "pos" in self.initial:
                p0 = _first(self.initial, POS_KEYS)
                p0 = _as_vec3(p0)
            else:
                p0 = self.pos[0].copy()
            v0 = _first(self.initial, VEL_KEYS)
            vel0 = _as_vec3(v0) if v0 is not None else None
            yaw0 = _parse_opt_float(self.initial, YAW_KEYS)
            on_ground = self.initial.get("on_ground")
            jumps = int(self.initial.get("jumps", 0))
        else:
            p0 = self.pos[0].copy()
        if vel0 is None:
            vel0 = self.vel[0].copy() if self.vel is not None else estimate_velocity(self.t, self.pos)[0]
        if yaw0 is None:
            yaw0 = float(self.yaw[0]) if self.yaw is not None else None
        return {"position": p0, "velocity": vel0, "yaw": yaw0,
                "on_ground": on_ground, "jumps": jumps}


def _load_json(path, fps_default):
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if isinstance(raw, dict) and "frames" in raw:
        meta = dict(raw.get("meta", {}))
        initial = raw.get("initial")
        frames = raw["frames"]
    elif isinstance(raw, list):
        meta, initial, frames = {}, None, raw
    else:
        raise ValueError("JSON trace must be a list or {'frames': [...]}")
    fps = float(meta.get("fps", fps_default))
    t, pos, inputs, vel, yaw = [], [], [], [], []
    have_vel, have_yaw = True, True
    for i, fr in enumerate(frames):
        ti = _first(fr, TIME_KEYS)
        t.append(float(ti) if ti is not None else i / fps)
        pos.append(_parse_pos(fr))
        inputs.append(_parse_input(fr))
        v = _parse_opt_vec3(fr, VEL_KEYS)
        have_vel = have_vel and v is not None
        vel.append(v if v is not None else np.zeros(3))
        y = _parse_opt_float(fr, YAW_KEYS)
        have_yaw = have_yaw and y is not None
        yaw.append(y if y is not None else 0.0)
    return Trace(t, pos, inputs,
                 vel=np.array(vel) if have_vel else None,
                 yaw=np.array(yaw) if have_yaw else None,
                 meta=meta, initial=initial, source=path)


def _load_csv(path, fps_default):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("empty CSV trace")
    def col(row, names):
        for n in names:
            if n in row and row[n] not in ("", None):
                return row[n]
        return None
    t, pos, inputs, vel, yaw = [], [], [], [], []
    have_vel, have_yaw = True, True
    for i, row in enumerate(rows):
        ti = col(row, TIME_KEYS)
        t.append(float(ti) if ti is not None else i / fps_default)
        pos.append([float(col(row, ("x",))), float(col(row, ("y",))), float(col(row, ("z",)))])
        mx = float(col(row, INPUT_KEYS["mx"]) or 0.0)
        my = float(col(row, INPUT_KEYS["my"]) or 0.0)
        cam = float(col(row, INPUT_KEYS["cam"]) or 0.0)
        j = float(col(row, INPUT_KEYS["jump"]) or 0.0)
        d = float(col(row, INPUT_KEYS["dash"]) or 0.0)
        s = float(col(row, INPUT_KEYS["slide"]) or 0.0)
        inputs.append([mx, my, cam, 1.0 if j > 0.5 else 0.0,
                       1.0 if d > 0.5 else 0.0, 1.0 if s > 0.5 else 0.0])
        vx = col(row, ("vx",)); vy = col(row, ("vy",)); vz = col(row, ("vz",))
        if vx is not None and vy is not None and vz is not None:
            vel.append([float(vx), float(vy), float(vz)])
        else:
            have_vel = False
            vel.append([0.0, 0.0, 0.0])
        yy = col(row, YAW_KEYS)
        if yy is not None:
            yaw.append(float(yy))
        else:
            have_yaw = False
            yaw.append(0.0)
    return Trace(t, pos, inputs,
                 vel=np.array(vel) if have_vel else None,
                 yaw=np.array(yaw) if have_yaw else None,
                 meta={"source_format": "csv"}, initial=None, source=path)


def load_trace(path, fps_default=60.0):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return _load_json(path, fps_default)
    if ext == ".csv":
        return _load_csv(path, fps_default)
    raise ValueError(f"unsupported trace extension: {ext}")


def save_trace(path, trace):
    frames = []
    for i in range(trace.n):
        fr = {"t": float(trace.t[i]), "pos": trace.pos[i].tolist()}
        if trace.vel is not None:
            fr["vel"] = trace.vel[i].tolist()
        if trace.yaw is not None:
            fr["yaw"] = float(trace.yaw[i])
        inp = trace.inputs[i]
        fr["input"] = {
            "move_x": float(inp[0]), "move_y": float(inp[1]),
            "cam_yaw": float(inp[2]),
            "jump": int(inp[3] > 0.5), "dash": int(inp[4] > 0.5),
            "slide": int(inp[5] > 0.5),
        }
        frames.append(fr)
    init = trace.initial_state()
    initial = {
        "position": np.asarray(init["position"]).tolist(),
        "velocity": np.asarray(init["velocity"]).tolist(),
        "yaw": float(init["yaw"]) if init["yaw"] is not None else None,
        "on_ground": init["on_ground"], "jumps": init["jumps"],
    }
    payload = {"meta": trace.meta, "initial": initial, "frames": frames}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=1)
    return path


def press_events(vals):
    """Convert held/0-1 key values to rising-edge press events."""
    a = np.asarray(vals, dtype=float) > 0.5
    out = a.copy()
    if len(a) > 1:
        out[1:] = a[1:] & ~a[:-1]
    return out.astype(float)
