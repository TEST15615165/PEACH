import math
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import peach_physics

HERE = os.path.dirname(os.path.abspath(__file__))
MAP = os.path.join(HERE, "peach_map.bin")


def norm(v):
    l = math.hypot(v[0], v[1]) or 1.0
    return (v[0] / l, v[1] / l)


def main():
    sim = peach_physics.PeachSim(MAP)
    print("triangles:", sim.triangle_count)
    print("bounds   :", [round(x, 1) for x in sim.bounds])
    print("spawn    :", sim.spawn, "yaw", round(sim.spawn_yaw, 3))
    print("finish   :", sim.finish)
    print("checkpoints:")
    for i, cp in enumerate(sim.checkpoints):
        print(f"  cp{i}: pos=({cp[0]:.1f},{cp[1]:.1f},{cp[2]:.1f}) ground_z={cp[3]:.1f}")

    print("\n-- spawn settle --")
    sim.reset()
    for _ in range(60):
        sim.step_fixed(0, 0, 0)
    st = sim.state()
    print("state:", {k: st[k] for k in ("pos", "vel", "on_ground", "anim")})
    assert st["on_ground"], "character should settle on ground"
    assert abs(st["pos"][2] - sim.spawn.z) < 250, "spawn height drifted"

    print("\n-- fall from height, no tunneling --")
    sim.teleport(sim.spawn.x, sim.spawn.y, sim.spawn.z + 400)
    landed = False
    for _ in range(240):
        sim.step_fixed(0, 0, 0)
        if sim.on_ground:
            landed = True
            break
    print("landed:", landed, "pos:", sim.position, "vel:", sim.velocity)
    assert landed and abs(sim.position.z - sim.spawn.z) < 300

    # A big drop must also end on *some* surface, never below the map.
    sim.teleport(sim.spawn.x, sim.spawn.y, sim.spawn.z + 3000)
    for _ in range(400):
        sim.step_fixed(0, 0, 0)
        if sim.on_ground:
            break
    print("big-drop landed:", sim.on_ground, "z:", round(sim.position.z, 1))
    assert sim.on_ground and sim.position.z > sim.bounds[2] - 1.0

    print("\n-- jump + double jump --")
    sim.reset()
    for _ in range(30):
        sim.step_fixed(0, 0, 0)
    z0 = sim.position.z
    sim.step_fixed(0, 0, 0, jump=True)
    for _ in range(12):
        sim.step_fixed(0, 0, 0)
    z1 = sim.position.z
    j1 = sim.jumps
    sim.step_fixed(0, 0, 0, jump=True)
    for _ in range(4):
        sim.step_fixed(0, 0, 0)
    print(f"z0={z0:.1f} z1={z1:.1f} jumps_after_first={j1} jumps_after_second={sim.jumps} vz={sim.velocity.z:.1f}")
    assert z1 > z0 + 100, "jump should gain height"
    assert sim.jumps == 2 and sim.velocity.z > 0, "double jump should re-boost upward"

    print("\n-- dash --")
    sim.reset()
    for _ in range(20):
        sim.step_fixed(0, 0, 0)
    g0 = sim.dash_gauge
    sim.step_fixed(1, 0, 0, dash=True)
    sp = math.hypot(sim.velocity.x, sim.velocity.y)
    print("dash speed:", round(sp, 1), "dash_time:", sim.state()["dash_time"],
          "gauge:", round(g0, 1), "->", round(sim.dash_gauge, 1))
    assert sp > 7000, "dash should reach dash speed"
    assert sim.dash_gauge < g0, "normal dash should consume dash gauge"

    print("\n-- slide --")
    sim.reset()
    for _ in range(20):
        sim.step_fixed(0, 0, 0)
    sim.step_fixed(0, 1, 0, slide=True)
    st = sim.state()
    print("slide_time:", st["slide_time"], "height:", st["height"], "anim:", st["anim"])
    assert st["slide_time"] > 0 and st["height"] < sim.config.height

    print("\n-- dash gauge / SHU --")
    sim.reset()
    for _ in range(20):
        sim.step_fixed(0, 0, 0)
    p = sim.position
    sim.set_state(p.x, p.y, p.z, 0, 0, 0, sim.yaw, True, 0, 0, 0, 0,
                  sim.config.dash_gauge_max, sim.config.shu_gauge_max, 0.0)
    assert sim.shu_ready
    sim.step_fixed(0, 0, 0, shu=True)
    st = sim.state()
    print("shu:", st["is_shu"], "time:", round(st["shu_time"], 2),
          "gauge:", st["shu_gauge"], "anim:", st["anim"])
    assert st["is_shu"] and st["shu_gauge"] == 0.0
    dg = sim.dash_gauge
    sim.step_fixed(1, 0, 0, dash=True)
    sp = math.hypot(sim.velocity.x, sim.velocity.y)
    print("shu dash speed:", round(sp, 1), "gauge:", round(dg, 1), "->",
          round(sim.dash_gauge, 1), "anim:", sim.anim)
    assert abs(sim.dash_gauge - dg) < 1e-3, "SHU dash must not consume gauge"
    assert sp > sim.config.dash_speed, "SHU dash should be boosted"
    assert sim.anim.startswith("shu")

    print("\n-- sequential checkpoints + finish --")
    sim.reset()
    n = len(sim.checkpoints)
    for i in range(1, n):
        cp = sim.checkpoints[i]
        sim.teleport(cp[0], cp[1], cp[3] + 2.0)
        for _ in range(3):
            sim.step_fixed(0, 0, 0)
        print(f"  after cp{i}: next={sim.next_checkpoint} passed={sim.checkpoints_passed}")
        assert sim.next_checkpoint == i + 1, f"checkpoint {i} did not register"
    fg = sim.ground_height(sim.finish.x, sim.finish.y)
    sim.teleport(sim.finish.x, sim.finish.y, fg + 2.0)
    for _ in range(3):
        sim.step_fixed(0, 0, 0)
    print("finished:", sim.finished, "time:", round(sim.finish_time, 2))
    assert sim.finished, "finish should trigger after all checkpoints"

    print("\n-- traverse toward first checkpoint (ground movement) --")
    sim.reset()
    for _ in range(20):
        sim.step_fixed(0, 0, 0)
    cp = sim.checkpoints[1]
    for frame in range(600):
        p = sim.position
        d = norm((cp[0] - p.x, cp[1] - p.y))
        sim.step_fixed(d[0], d[1], 0.0, jump=frame in (10, 60), dash=frame % 180 == 30)
        if frame % 120 == 0:
            s = sim.state()
            print(f"  f{frame}: pos=({p.x:.0f},{p.y:.0f},{p.z:.0f}) next={s['next_checkpoint']} anim={s['anim']}")
        if sim.next_checkpoint > 1:
            print("  reached near cp1 at frame", frame)
            break

    print("\n-- performance --")
    sim.reset()
    frames = 1200
    substeps_per_frame = round((1.0 / 60.0) / sim.config.fixed_dt)
    t0 = time.perf_counter()
    for i in range(frames):
        sim.step(1, 1, 0.3, jump=(i % 120 == 0), dash=(i % 240 == 60),
                 slide=(i % 300 == 120), dt=1.0 / 60.0)
    dt = time.perf_counter() - t0
    print(f"{frames} frames in {dt*1000:.1f} ms  -> {frames/dt:.0f} frames/s, "
          f"{frames*substeps_per_frame/dt:.0f} fixed substeps/s")
    print("\nALL TESTS PASSED")


if __name__ == "__main__":
    main()
