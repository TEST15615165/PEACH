"""Stage 1-2 verification suite for the Peach simulator (no core-code changes).

What it checks
--------------
1. Raw map fidelity
   Independently re-parses ``momo-01.trv_sm`` / ``momo-01.trv`` and compares
   triangle count, vertices, normals, bounds, spawn, 10 checkpoints and finish
   against the exported ``peach_map.bin`` and ``peach_map.json``.
2. 3D / top-down / side visualization
   Renders the collision mesh colour-coded by height with the spawn, checkpoint
   path, gate verticals and finish point to ``verify_map_3d.png``.
3. Coordinate sanity
   Every checkpoint / finish / spawn lies inside the mesh bounds, every gate
   is above its ground by a plausible amount, and spawn sits on terrain.
4. Physics configuration and units
   Dumps every ``sim.config`` field with its unit and writes
   ``verify_config.json``.  Also converts to metres using --units-per-meter
   and prints derived quantities (jump apex, dash distance, time-to-max-speed,
   slide distance) with plausibility checks.
5. Runtime behaviour
   Determinism, fixed-step invariance, 8-direction / camera-relative input
   mapping, and landing-on-terrain coverage at all gates.

Run:
    python verify_stage12.py
    python verify_stage12.py --units-per-meter 180 --no-render
"""
import argparse
import json
import math
import os
import struct
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_DIR = os.path.join(HERE, "..", "map list", "peach")
BIN_PATH = os.path.join(HERE, "peach_map.bin")
JSON_PATH = os.path.join(HERE, "peach_map.json")
SM_PATH = os.path.join(MAP_DIR, "momo-01.trv_sm")
TRV_PATH = os.path.join(MAP_DIR, "momo-01.trv")

import peach_physics  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    return ok


# ---------------------------------------------------------------------------
# independent raw parsers
# ---------------------------------------------------------------------------
def parse_sm_raw(path):
    d = open(path, "rb").read()
    n_obj = struct.unpack_from("<i", d, 20)[0]
    off = 24
    for _ in range(n_obj):
        ln = struct.unpack_from("<H", d, off)[0]
        off += 2 + ln + 36
    n_tri = struct.unpack_from("<i", d, off)[0]
    off += 4
    tris = []
    for _ in range(n_tri):
        flag = struct.unpack_from("<i", d, off)[0]
        vals = struct.unpack_from("<12f", d, off + 4)
        tris.append((flag, vals[:9], vals[9:12]))
        off += 148
    return tris


def raw_checkpoints(path):
    d = open(path, "rb").read()
    needle = "goal_check_point".encode("cp949")
    out, occ, i = [], [], 0
    while True:
        j = d.find(needle, i)
        if j < 0:
            break
        occ.append(j)
        vals = struct.unpack_from("<15f", d, j - 62)
        out.append(vals)
        i = j + 1
    st = d.find("stepped_dokebi".encode("cp949"))
    finish = struct.unpack_from("<15f", d, st - 62)
    return out, finish, occ


def parse_bin(path):
    d = open(path, "rb").read()
    assert d[:4] == b"PCM1"
    version, n_tri, n_cp = struct.unpack_from("<III", d, 4)
    off = 16
    bounds = struct.unpack_from("<6f", d, off)
    off += 24
    spawn = struct.unpack_from("<3f", d, off)
    off += 12
    finish = struct.unpack_from("<3f", d, off)
    off += 12
    spawn_yaw, fin_ground = struct.unpack_from("<2f", d, off)
    off += 8
    cps = []
    for _ in range(n_cp):
        p = struct.unpack_from("<3f", d, off)
        g = struct.unpack_from("<f", d, off + 12)[0]
        off += 16
        cps.append((p, g))
    tris = []
    for _ in range(n_tri):
        flag = struct.unpack_from("<i", d, off)[0]
        vals = struct.unpack_from("<12f", d, off + 4)
        off += 52
        tris.append((flag, vals[:9], vals[9:12]))
    return {
        "version": version, "bounds": bounds, "spawn": spawn, "finish": finish,
        "spawn_yaw": spawn_yaw, "finish_ground": fin_ground, "cps": cps, "tris": tris,
    }


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def interpolate_z(v, x, y):
    x1, y1, z1, x2, y2, z2, x3, y3, z3 = v
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(det) < 1e-9:
        return None
    l1 = ((y2 - y3) * (x - x3) + (x3 - x2) * (y - y3)) / det
    l2 = ((y3 - y1) * (x - x3) + (x1 - x3) * (y - y3)) / det
    l3 = 1.0 - l1 - l2
    if l1 < -1e-4 or l2 < -1e-4 or l3 < -1e-4:
        return None
    return l1 * z1 + l2 * z2 + l3 * z3


def ground_below(tris, x, y, z_ref):
    best = None
    for _f, v, _n in tris:
        z = interpolate_z(v, x, y)
        if z is not None and z <= z_ref + 1e-2:
            if best is None or z > best:
                best = z
    return best


def walkable_ground_below(tris, x, y, z_ref, min_nz=0.25):
    best = None
    for _f, v, n in tris:
        if abs(n[2]) < min_nz:
            continue
        z = interpolate_z(v, x, y)
        if z is not None and z <= z_ref + 1e-2:
            if best is None or z > best:
                best = z
    return best


def render(binmap, cps, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tris = binmap["tris"]
    n = len(tris)
    idx = np.arange(0, n, max(1, n // 7000))
    verts = np.array([[t[1][0:3], t[1][3:6], t[1][6:9]] for t in (tris[i] for i in idx)])
    zmean = verts[:, :, 2].mean(axis=1)
    zmin, zmax = zmean.min(), zmean.max()
    colors = plt.cm.viridis((zmean - zmin) / max(1e-6, zmax - zmin))

    fig = plt.figure(figsize=(19, 6.5))
    ax = fig.add_subplot(131, projection="3d")
    pc = Poly3DCollection(verts, facecolors=colors, edgecolors="none", alpha=0.85)
    ax.add_collection3d(pc)
    ax.set_xlim(binmap["bounds"][0], binmap["bounds"][3])
    ax.set_ylim(binmap["bounds"][1], binmap["bounds"][4])
    ax.set_zlim(binmap["bounds"][2], binmap["bounds"][5])
    ax.set_box_aspect((binmap["bounds"][3] - binmap["bounds"][0],
                       binmap["bounds"][4] - binmap["bounds"][1],
                       binmap["bounds"][5] - binmap["bounds"][2]))
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z (up)")
    ax.set_title("Peach collision mesh (3D)")

    # top-down
    ax2 = fig.add_subplot(132)
    cxy = verts.mean(axis=1)
    ax2.scatter(cxy[:, 0], cxy[:, 1], c=cxy[:, 2], cmap="viridis", s=1.0, linewidths=0)
    ax2.set_xlabel("X"); ax2.set_ylabel("Y"); ax2.set_title("Top-down (colour = Z)")
    ax2.set_aspect("equal", adjustable="box")

    # side
    ax3 = fig.add_subplot(133)
    ax3.scatter(cxy[:, 1], cxy[:, 2], c=cxy[:, 2], cmap="viridis", s=1.0, linewidths=0)
    ax3.set_xlabel("Y"); ax3.set_ylabel("Z (up)"); ax3.set_title("Side (Y-Z)")
    ax3.set_aspect("equal", adjustable="box")

    px = [c[0][0] for c in cps]
    py = [c[0][1] for c in cps]
    pz = [c[0][2] for c in cps]
    for axx in (ax2, ax3):
        if axx is ax2:
            axx.plot(px, py, "-o", color="red", ms=4, lw=1.2, label="checkpoints")
            axx.plot(binmap["spawn"][0], binmap["spawn"][1], "s", color="lime", ms=8, label="spawn")
            axx.plot(binmap["finish"][0], binmap["finish"][1], "*", color="gold", ms=14, label="finish")
        else:
            axx.plot(py, pz, "-o", color="red", ms=4, lw=1.2, label="checkpoints")
            axx.plot(binmap["spawn"][1], binmap["spawn"][2], "s", color="lime", ms=8, label="spawn")
            axx.plot(binmap["finish"][1], binmap["finish"][2], "*", color="gold", ms=14, label="finish")
        axx.legend(loc="best", fontsize=7)

    ax.plot(px, py, pz, "-o", color="red", ms=3, lw=1.0, label="checkpoint path")
    ax.scatter([binmap["spawn"][0]], [binmap["spawn"][1]], [binmap["spawn"][2]],
               marker="s", color="lime", s=40, label="spawn")
    ax.scatter([binmap["finish"][0]], [binmap["finish"][1]], [binmap["finish"][2]],
               marker="*", color="gold", s=120, label="finish")
    for i, (p, g) in enumerate(binmap["cps"]):
        ax.plot([p[0], p[0]], [p[1], p[1]], [g, p[2]], color="red", lw=0.8, alpha=0.7)
        ax.text(p[0], p[1], p[2], f"cp{i}", fontsize=6, color="black")
    ax.legend(loc="best", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
    return out_png


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units-per-meter", type=float, default=180.0,
                    help="engine units per metre used only for display conversion")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()
    upm = args.units_per_meter

    print("=" * 78)
    print("STAGE 1-2 VERIFICATION")
    print("=" * 78)

    # 1. raw vs exported ------------------------------------------------
    print("\n[1] Raw map vs exported binary")
    raw_tris = parse_sm_raw(SM_PATH)
    raw_cps, raw_fin, raw_occ = raw_checkpoints(TRV_PATH)
    b = parse_bin(BIN_PATH)
    meta = json.load(open(JSON_PATH, encoding="utf-8"))

    check("triangle count raw == binary", len(raw_tris) == len(b["tris"]),
          f"{len(raw_tris)} vs {len(b['tris'])}")
    check("checkpoint count raw == binary", len(raw_cps) == len(b["cps"]),
          f"{len(raw_cps)} vs {len(b['cps'])}")

    rng = np.random.default_rng(1234)
    sample = rng.choice(len(raw_tris), size=min(300, len(raw_tris)), replace=False)
    max_dv = max_dn = 0.0
    flag_ok = True
    for i in sample:
        rf, rv, rn = raw_tris[i]
        bf, bv, bn = b["tris"][i]
        if rf != bf:
            flag_ok = False
        max_dv = max(max_dv, max(abs(rv[k] - bv[k]) for k in range(9)))
        max_dn = max(max_dn, max(abs(rn[k] - bn[k]) for k in range(3)))
    check("triangle flags match", flag_ok, "300 sampled")
    check("triangle vertices match", max_dv < 1e-3, f"max delta {max_dv:.2e}")
    check("triangle normals match", max_dn < 1e-3, f"max delta {max_dn:.2e}")

    xs = [v for _f, vv, _n in raw_tris for v in (vv[0], vv[3], vv[6])]
    ys = [v for _f, vv, _n in raw_tris for v in (vv[1], vv[4], vv[7])]
    zs = [v for _f, vv, _n in raw_tris for v in (vv[2], vv[5], vv[8])]
    raw_bounds = [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]
    bd = max(abs(raw_bounds[k] - b["bounds"][k]) for k in range(6))
    check("bounds match", bd < 1e-2, f"max delta {bd:.2e}")
    check("json triangle count matches", meta["num_triangles"] == len(raw_tris))
    check("json checkpoint count matches", len(meta["checkpoints"]) == len(raw_cps))

    cp_delta = 0.0
    for i, (rv, (bp, bg)) in enumerate(zip(raw_cps, b["cps"])):
        cp_delta = max(cp_delta, abs(rv[0] - bp[0]), abs(rv[1] - bp[1]), abs(rv[2] - bp[2]))
    fin_delta = max(abs(raw_fin[k] - b["finish"][k]) for k in range(3))
    check("checkpoint transforms match", cp_delta < 1e-2, f"max delta {cp_delta:.2e}")
    check("finish transform matches", fin_delta < 1e-2, f"max delta {fin_delta:.2e}")

    # 2. coordinates / gate heights -------------------------------------
    print("\n[2] Coordinate sanity")
    print(f"  triangles: {len(b['tris'])}  bounds: "
          f"X[{b['bounds'][0]:.1f},{b['bounds'][3]:.1f}] "
          f"Y[{b['bounds'][1]:.1f},{b['bounds'][4]:.1f}] "
          f"Z[{b['bounds'][2]:.1f},{b['bounds'][5]:.1f}]")
    print(f"  spawn : ({b['spawn'][0]:.2f}, {b['spawn'][1]:.2f}, {b['spawn'][2]:.2f})"
          f"  yaw={b['spawn_yaw']:.4f} rad")
    for i, (p, g) in enumerate(b["cps"]):
        print(f"  cp{i:<2}  : ({p[0]:10.2f}, {p[1]:10.2f}, {p[2]:10.2f})"
              f"  ground_z={g:9.2f}  gap={p[2]-g:7.1f}")
    print(f"  finish: ({b['finish'][0]:.2f}, {b['finish'][1]:.2f}, {b['finish'][2]:.2f})"
          f"  ground_z={b['finish_ground']:.2f}")
    bmin, bmax = b["bounds"][:3], b["bounds"][3:]
    def inside(p):
        return all(bmin[i] - 1 <= p[i] <= bmax[i] + 1 for i in range(3))
    check("spawn inside bounds", inside(b["spawn"]), str(tuple(round(x, 2) for x in b["spawn"])))
    check("finish inside bounds", inside(b["finish"]), str(tuple(round(x, 2) for x in b["finish"])))
    check("all checkpoints inside bounds", all(inside(c[0]) for c in b["cps"]))
    check("all gates above terrain",
          all(0 <= c[0][2] - c[1] <= 3600 for c in b["cps"]),
          f"gap range {min(c[0][2]-c[1] for c in b['cps']):.0f}..{max(c[0][2]-c[1] for c in b['cps']):.0f}")
    sp_ground = ground_below(raw_tris, b["spawn"][0], b["spawn"][1], b["spawn"][2] + 50)
    check("spawn is on terrain", sp_ground is not None and abs(b["spawn"][2] - 1 - sp_ground) < 5,
          f"spawn.z={b['spawn'][2]:.2f} ground={sp_ground}")
    gaps = []
    for i, (p, g) in enumerate(b["cps"]):
        rg = ground_below(raw_tris, p[0], p[1], p[2])
        gaps.append(abs(rg - g) if rg is not None else 1e9)
    check("checkpoint ground_z matches raw mesh", max(gaps) < 5, f"max delta {max(gaps):.3f}")

    wgaps, wbad = [], []
    for i, (p, g) in enumerate(b["cps"]):
        wg = walkable_ground_below(raw_tris, p[0], p[1], p[2])
        d = abs(wg - g) if wg is not None else 1e9
        wgaps.append(d)
        if d >= 5:
            wbad.append(f"cp{i}: json={g:.1f} walkable={wg:.1f}")
    check("checkpoint ground_z is a walkable surface", max(wgaps) < 5,
          "; ".join(wbad) if wbad else "all walkable")

    # 3. render ----------------------------------------------------------
    if not args.no_render:
        out_png = os.path.join(HERE, "verify_map_3d.png")
        try:
            render(b, b["cps"], out_png)
            check("3D map render written", os.path.exists(out_png), out_png)
        except Exception as exc:  # rendering is optional
            check("3D map render written", False, repr(exc))

    # 4. config / units --------------------------------------------------
    print("\n[3] Physics config and units")
    sim = peach_physics.PeachSim(BIN_PATH)
    c = sim.config
    cfg_fields = [
        ("gravity", c.gravity, "units/s^2", "downward acceleration"),
        ("max_fall_speed", c.max_fall_speed, "units/s", "terminal fall speed"),
        ("radius", c.radius, "units", "capsule radius"),
        ("height", c.height, "units", "standing capsule height"),
        ("slide_height", c.slide_height, "units", "sliding capsule height"),
        ("max_speed", c.max_speed, "units/s", "run speed cap"),
        ("ground_accel", c.ground_accel, "units/s^2", "ground acceleration"),
        ("air_accel", c.air_accel, "units/s^2", "air acceleration"),
        ("ground_friction", c.ground_friction, "1/s", "ground velocity decay"),
        ("air_drag", c.air_drag, "1/s", "air velocity decay"),
        ("turn_rate", c.turn_rate, "rad/s", "facing rotation speed"),
        ("jump_speed", c.jump_speed, "units/s", "first jump impulse"),
        ("double_jump_speed", c.double_jump_speed, "units/s", "second jump impulse"),
        ("max_jumps", c.max_jumps, "count", "jumps per airtime"),
        ("dash_speed", c.dash_speed, "units/s", "dash horizontal speed"),
        ("dash_duration", c.dash_duration, "s", "dash active time"),
        ("dash_cooldown", c.dash_cooldown, "s", "dash cooldown"),
        ("slide_min_speed", c.slide_min_speed, "units/s", "slide entry boost"),
        ("slide_duration", c.slide_duration, "s", "slide active time"),
        ("slide_friction", c.slide_friction, "1/s", "slide decay"),
        ("step_height", c.step_height, "units", "max step-up"),
        ("snap_distance", c.snap_distance, "units", "ground snap reach"),
        ("max_slope_deg", c.max_slope_deg, "deg", "walkable slope limit"),
        ("fixed_dt", c.fixed_dt, "s", "fixed physics timestep"),
        ("checkpoint_radius", c.checkpoint_radius, "units", "gate trigger radius"),
        ("finish_radius", c.finish_radius, "units", "finish trigger radius"),
    ]
    print(f"  {'field':20} {'value':>12}  {'unit':10}  meaning")
    for name, val, unit, meaning in cfg_fields:
        print(f"  {name:20} {val:12.4g}  {unit:10}  {meaning}")

    g = c.gravity
    jump_apex = c.jump_speed * c.jump_speed / (2 * g)
    dbl_apex = c.double_jump_speed * c.double_jump_speed / (2 * g)
    air_time = 2 * c.jump_speed / g
    dash_dist = c.dash_speed * c.dash_duration
    slide_dist = c.slide_min_speed * (1 - math.exp(-c.slide_friction * c.slide_duration)) / c.slide_friction
    t_max = c.max_speed / c.ground_accel
    derived = {
        "jump_apex_units": jump_apex, "jump_apex_m": jump_apex / upm,
        "double_jump_apex_units": dbl_apex, "air_time_s": air_time,
        "dash_distance_units": dash_dist, "dash_distance_m": dash_dist / upm,
        "time_to_max_speed_s": t_max,
        "slide_distance_units": slide_dist, "slide_distance_m": slide_dist / upm,
        "capsule_diameter_units": 2 * c.radius, "capsule_height_m": c.height / upm,
        "units_per_meter": upm,
        "gravity_m_s2": g / upm, "max_speed_m_s": c.max_speed / upm,
        "jump_speed_m_s": c.jump_speed / upm,
    }
    print("\n  Derived (using units_per_meter=%.1f):" % upm)
    for k, v in derived.items():
        print(f"    {k:28} {v:.4g}")

    inter = [math.hypot(b["cps"][i + 1][0][0] - b["cps"][i][0][0],
                        b["cps"][i + 1][0][1] - b["cps"][i][0][1])
             for i in range(len(b["cps"]) - 1)]
    cfg_checks = [
        ("jump apex clears step height", jump_apex > c.step_height * 1.5),
        ("jump apex > half capsule height", jump_apex > c.height * 0.5),
        ("time to max speed < 0.30 s", t_max < 0.30),
        ("dash distance > 2 radii", dash_dist > 2 * c.radius),
        ("slide travels forward", slide_dist > c.radius),
        ("max slope is walkable range", 25 <= c.max_slope_deg <= 75),
        ("checkpoint radius < half min gate spacing",
         c.checkpoint_radius < min(inter) * 0.5 if inter else True),
        ("fixed_dt is small (<=1/120)", c.fixed_dt <= 1.0 / 120.0),
        ("slide_height < height", c.slide_height < c.height),
        ("double jump apex positive", dbl_apex > 0),
    ]
    for name, ok in cfg_checks:
        check(name, ok)
    json.dump({"config_fields": cfg_fields, "derived": derived, "checks": cfg_checks},
              open(os.path.join(HERE, "verify_config.json"), "w", encoding="utf-8"),
              indent=2)

    # 5. runtime behaviour ----------------------------------------------
    print("\n[4] Runtime behaviour")
    def settle(s):
        s.reset()
        for _ in range(60):
            s.step_fixed(0, 0, 0)
        return s

    def posdist(a, b):
        pa, pb = a.position, b.position
        return math.sqrt((pa.x - pb.x) ** 2 + (pa.y - pb.y) ** 2 + (pa.z - pb.z) ** 2)

    a = settle(peach_physics.PeachSim(BIN_PATH))
    bb = settle(peach_physics.PeachSim(BIN_PATH))
    for i in range(400):
        mx, my = math.sin(i * 0.05), math.cos(i * 0.07)
        jmp, dsh, sld = i % 97 == 0, i % 151 == 0, i % 211 == 0
        a.step(mx, my, 0.3, jmp, dsh, sld, 1 / 60)
        bb.step(mx, my, 0.3, jmp, dsh, sld, 1 / 60)
    det = posdist(a, bb)
    check("deterministic replay", det < 1e-4, f"delta {det:.2e}")

    # fixed-step invariance: same total simulated time, same substep size
    sim1 = settle(peach_physics.PeachSim(BIN_PATH))
    sim2 = settle(peach_physics.PeachSim(BIN_PATH))
    for _ in range(60):
        sim1.step(1.0, 0.5, 0.0, False, False, False, 1 / 60)
    for _ in range(30):
        sim2.step(1.0, 0.5, 0.0, False, False, False, 1 / 30)
    dd = posdist(sim1, sim2)
    check("fixed-step invariance (1/60 vs 1/30)", dd < 1e-3, f"delta {dd:.2e}")

    # 8-direction mapping on fresh spawn
    dirs = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]
    ok8 = True
    details = []
    for dx, dy in dirs:
        s = settle(peach_physics.PeachSim(BIN_PATH))
        s.step(dx, dy, 0.0, False, False, False, 1 / 240)
        v = s.velocity
        vl = math.hypot(v.x, v.y)
        want = math.hypot(dx, dy)
        cosang = (v.x * dx + v.y * dy) / (vl * want) if vl > 1e-3 else 0
        good = cosang > 0.75
        ok8 = ok8 and good
        details.append(f"({dx},{dy})->cos={cosang:.2f}")
    check("8-direction input mapping", ok8, ", ".join(details))

    # camera-relative mapping
    s = settle(peach_physics.PeachSim(BIN_PATH))
    s.step(0, 1, 0.0, False, False, False, 1 / 240)
    v0 = s.velocity
    s = settle(peach_physics.PeachSim(BIN_PATH))
    s.step(0, 1, math.pi / 2, False, False, False, 1 / 240)
    v90 = s.velocity
    check("camera-relative 90deg rotation",
          v0.y > v0.x and v90.x > v90.y,
          f"cam0 vel=({v0.x:.0f},{v0.y:.0f}) cam90 vel=({v90.x:.0f},{v90.y:.0f})")

    # landing coverage at spawn, every gate, finish
    coverage_pts = [("spawn", b["spawn"][0], b["spawn"][1], b["spawn"][2])]
    for i, (p, gz) in enumerate(b["cps"]):
        coverage_pts.append((f"cp{i}", p[0], p[1], gz))
    coverage_pts.append(("finish", b["finish"][0], b["finish"][1], b["finish_ground"]))
    cover_ok = True
    worst = 0.0
    for name, x, y, gz in coverage_pts:
        s = peach_physics.PeachSim(BIN_PATH)
        target = s.ground_height(x, y, gz + 500)
        if not math.isfinite(target):
            target = gz
        s.teleport(x, y, target + 250)
        landed = False
        for _ in range(240):
            s.step_fixed(0, 0, 0)
            if s.on_ground:
                landed = True
                break
        err = abs(s.position.z - target) if landed else 1e9
        worst = max(worst, err)
        cover_ok = cover_ok and landed and err < 300
        if not (landed and err < 300):
            print(f"   landing issue at {name}: landed={landed} z={s.position.z:.1f} target={target:.1f}")
    check("lands on terrain at spawn/all gates/finish", cover_ok, f"worst |dz|={worst:.1f}")

    # summary ------------------------------------------------------------
    n_pass = sum(1 for r in RESULTS if r["ok"])
    n_fail = len(RESULTS) - n_pass
    report = {"passed": n_pass, "failed": n_fail,
              "units_per_meter": upm, "results": RESULTS}
    json.dump(report, open(os.path.join(HERE, "verify_report.json"), "w", encoding="utf-8"),
              indent=2)
    print("\n" + "=" * 78)
    print(f"RESULT: {n_pass} passed, {n_fail} failed  -> verify_report.json")
    print("=" * 78)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
