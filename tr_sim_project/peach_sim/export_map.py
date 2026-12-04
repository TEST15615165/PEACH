"""Export the Peach (momo-01) TalesRunner map into a compact PCM1 binary.

Data sources
------------
* ``momo-01.trv_sm`` : static/collision mesh.  Layout (version 67):
    u32 version @0
    ...
    i32 nObj @20
    repeated nObj times: u16 nameLen, name bytes (cp949), 36 bytes
    i32 nTri
    nTri * 148-byte triangle records:
        i32 flag
        f32 x1,y1,z1, x2,y2,z2, x3,y3,z3
        f32 nx,ny,nz           (stored unit face normal)
        24 more floats (tangents / uv / per-vertex normals)
* ``momo-01.trv``    : logic objects.  Checkpoint records are 148 bytes with
    a 60-byte transform (15 floats) followed by u16 len + name at +62.

Coordinate system: X right, Y forward, Z up.
"""
import json
import math
import os
import struct
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

MAP_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "map list", "peach")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SM_NAME = "momo-01.trv_sm"
TRV_NAME = "momo-01.trv"


def read_sm(path):
    d = open(path, "rb").read()
    n_obj = struct.unpack_from("<i", d, 20)[0]
    off = 24
    objects = []
    for _ in range(n_obj):
        ln = struct.unpack_from("<H", d, off)[0]
        name = d[off + 2:off + 2 + ln].decode("cp949", errors="replace")
        objects.append(name)
        off += 2 + ln + 36
    n_tri = struct.unpack_from("<i", d, off)[0]
    off += 4
    tris = []
    for _ in range(n_tri):
        flag = struct.unpack_from("<i", d, off)[0]
        vals = struct.unpack_from("<12f", d, off + 4)
        tris.append((flag, vals[:9], vals[9:12]))
        off += 148
    return objects, tris


def find_transform_before(d, name):
    """Record layout: [60-byte transform][u16 len][name].  Return 15 floats."""
    needle = name.encode("cp949")
    occ = []
    i = 0
    while True:
        j = d.find(needle, i)
        if j < 0:
            break
        occ.append(j)
        i = j + 1
    out = []
    for j in occ:
        start = j - 62
        if start < 0:
            continue
        vals = struct.unpack_from("<15f", d, start)
        out.append(vals)
    return out, occ


def find_transform_after(d, name, offset):
    """Read 15 floats located `offset` bytes after the name start."""
    return struct.unpack_from("<15f", d, offset)


def interpolate_z(verts, x, y):
    x1, y1, z1, x2, y2, z2, x3, y3, z3 = verts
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
    for _flag, verts, _n in tris:
        z = interpolate_z(verts, x, y)
        if z is None:
            continue
        if z <= z_ref + 1e-2:
            if best is None or z > best:
                best = z
    return best


def main():
    sm_path = os.path.join(MAP_DIR, SM_NAME)
    trv_path = os.path.join(MAP_DIR, TRV_NAME)
    objects, tris = read_sm(sm_path)
    print(f"sm objects: {len(objects)}  triangles: {len(tris)}")

    d = open(trv_path, "rb").read()
    cps, occ = find_transform_before(d, "goal_check_point")
    print(f"goal_check_point records: {len(cps)}")
    checkpoints = []
    for vals in cps:
        checkpoints.append([round(vals[0], 4), round(vals[1], 4), round(vals[2], 4)])

    # result_ceremony's finish transform is the one that precedes the following
    # 'stepped_dokebi' record.  Fall back to the known +85 byte offset.
    fin_vals = None
    st_vals, st_occ = find_transform_before(d, "stepped_dokebi")
    if st_vals:
        fin_vals = st_vals[0]
    if fin_vals is None:
        r_occ = d.find(b"result_ceremony")
        fin_vals = find_transform_after(d, "result_ceremony", r_occ + 85)
    finish = [round(fin_vals[0], 4), round(fin_vals[1], 4), round(fin_vals[2], 4)]

    # Ground height (feet/floor) beneath every gate.
    cp_ground = []
    for (x, y, z) in checkpoints:
        g = ground_below(tris, x, y, z)
        cp_ground.append(round(g if g is not None else z - 3000.0, 3))
    fin_ground = ground_below(tris, finish[0], finish[1], finish[2])
    if fin_ground is None:
        fin_ground = finish[2] - 100.0

    # Spawn: checkpoint 0 is the start gate.  Spawn on the ground slightly
    # behind it (opposite the direction to checkpoint 1).
    p0 = checkpoints[0]
    p1 = checkpoints[1]
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    ln = math.hypot(dx, dy) or 1.0
    fwd = (dx / ln, dy / ln)
    spawn_offset = 600.0
    sx = p0[0] - fwd[0] * spawn_offset
    sy = p0[1] - fwd[1] * spawn_offset
    sg = ground_below(tris, sx, sy, cp_ground[0] + 100.0)
    if sg is None:
        sx, sy = p0[0], p0[1]
        sg = cp_ground[0]
    spawn = [round(sx, 4), round(sy, 4), round(sg + 1.0, 4)]
    spawn_yaw = math.atan2(fwd[1], fwd[0])

    xs = [v for _f, verts, _n in tris for v in (verts[0], verts[3], verts[6])]
    ys = [v for _f, verts, _n in tris for v in (verts[1], verts[4], verts[7])]
    zs = [v for _f, verts, _n in tris for v in (verts[2], verts[5], verts[8])]
    bounds = [min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)]

    # ---- write PCM1 binary ----
    import numpy as np
    header = bytearray()
    header += b"PCM1"
    header += struct.pack("<III", 1, len(tris), len(checkpoints))
    header += struct.pack("<6f", *bounds)
    header += struct.pack("<3f", *spawn)
    header += struct.pack("<3f", *finish)
    header += struct.pack("<f", spawn_yaw)
    header += struct.pack("<f", fin_ground)
    for i, cp in enumerate(checkpoints):
        header += struct.pack("<3f", *cp)
        header += struct.pack("<f", cp_ground[i])

    tri_bytes = bytearray()
    for flag, verts, n in tris:
        tri_bytes += struct.pack("<i", flag)
        tri_bytes += struct.pack("<12f", *(list(verts) + list(n)))

    bin_path = os.path.join(OUT_DIR, "peach_map.bin")
    with open(bin_path, "wb") as f:
        f.write(header)
        f.write(tri_bytes)
    print(f"wrote {bin_path} ({os.path.getsize(bin_path)} bytes)")

    meta = {
        "map": "momo-01 (Peach, 06-01 Tales)",
        "source": {"sm": SM_NAME, "trv": TRV_NAME},
        "up_axis": "Z",
        "num_triangles": len(tris),
        "num_sm_objects": len(objects),
        "bounds": {"min": bounds[0:3], "max": bounds[3:6]},
        "spawn": spawn,
        "spawn_yaw_rad": spawn_yaw,
        "finish": finish,
        "finish_ground_z": fin_ground,
        "checkpoints": [
            {"index": i, "pos": checkpoints[i], "ground_z": cp_ground[i]}
            for i in range(len(checkpoints))
        ],
        "material_flags": sorted({f for f, _v, _n in tris}),
    }
    json_path = os.path.join(OUT_DIR, "peach_map.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"wrote {json_path}")
    print("bounds", [round(x, 1) for x in bounds])
    print("spawn", spawn, "yaw", round(spawn_yaw, 4))
    print("finish", finish, "ground", round(fin_ground, 2))
    for i, cp in enumerate(checkpoints):
        print(f"  cp{i}: {cp}  ground_z={cp_ground[i]}")


if __name__ == "__main__":
    main()
