"""Build a walkable waypoint route over the PCM1 collision mesh.

The checkpoint-to-checkpoint straight line is often over a gap (the real PEACH
track curves).  This module builds an A* path over upward-facing triangles and
exports a compact waypoint list used by training and rendering.

Run:
    python nav_route.py --check
    python nav_route.py --out best_route.json
"""
import argparse
import heapq
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
MAP_BIN = os.path.join(HERE, "peach_map.bin")
MAP_JSON = os.path.join(HERE, "peach_map.json")


def load_pcm1(path=MAP_BIN):
    with open(path, "rb") as f:
        if f.read(4) != b"PCM1":
            raise ValueError("bad PCM1 magic")
        version, n_tri, n_cp = np.frombuffer(f.read(12), dtype=np.uint32)
        bounds = np.frombuffer(f.read(24), dtype=np.float32).reshape(3, 2)
        spawn = np.frombuffer(f.read(12), dtype=np.float32)
        finish = np.frombuffer(f.read(12), dtype=np.float32)
        spawn_yaw, finish_ground = np.frombuffer(f.read(8), dtype=np.float32)
        cps = np.frombuffer(f.read(int(n_cp) * 16), dtype=np.float32).reshape(-1, 4)
        raw = np.frombuffer(f.read(int(n_tri) * 52), dtype=np.uint8)
    # Each triangle record: int32 flag, 9 float32 vertices, 3 float32 normal
    rec = raw.reshape(int(n_tri), 52)
    flags = np.frombuffer(rec[:, :4].tobytes(), dtype=np.int32)
    floats = np.frombuffer(rec[:, 4:].tobytes(), dtype=np.float32).reshape(int(n_tri), 12)
    verts = floats[:, :9].reshape(int(n_tri), 3, 3).astype(np.float64)
    normals = floats[:, 9:12].astype(np.float64)
    return {
        "version": int(version), "bounds": bounds, "spawn": spawn,
        "finish": finish, "spawn_yaw": float(spawn_yaw),
        "finish_ground": float(finish_ground), "checkpoints": cps,
        "tris": verts, "normals": normals, "flags": flags,
    }


def triangle_centroids(tris):
    return tris.mean(axis=1)


def build_graph(tris, normals, max_slope_deg=58.0, bridge=900.0):
    cos_lim = math.cos(math.radians(max_slope_deg))
    walk = np.where(normals[:, 2] >= cos_lim)[0]
    walk_set = set(int(i) for i in walk)
    centers = triangle_centroids(tris)
    vert_to_tri = {}
    for ti in walk:
        for vi in range(3):
            key = tuple(np.round(tris[ti, vi], 2).tolist())
            vert_to_tri.setdefault(key, []).append(int(ti))
    adj = {int(i): set() for i in walk}
    for ti in walk:
        for vi in range(3):
            key = tuple(np.round(tris[ti, vi], 2).tolist())
            for tj in vert_to_tri[key]:
                if tj != ti:
                    adj[int(ti)].add(tj)

    # Bridge small gaps/steps between otherwise disconnected walkable islands.
    # Only nearby triangle *vertices* are considered, so this cannot jump a
    # large void.
    cell = max(100.0, float(bridge))
    grid = {}
    for ti in walk:
        for vi in range(3):
            p = tris[ti, vi]
            key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)),
                   int(math.floor(p[2] / cell)))
            grid.setdefault(key, []).append((p, int(ti)))
    r2 = float(bridge) ** 2
    for ti in walk:
        ti = int(ti)
        for vi in range(3):
            p = tris[ti, vi]
            cx, cy, cz = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)),
                          int(math.floor(p[2] / cell)))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        for q, tj in grid.get((cx + dx, cy + dy, cz + dz), ()):
                            if tj == ti:
                                continue
                            d2 = float(np.sum((p - q) ** 2))
                            if d2 <= r2:
                                adj[ti].add(tj)
    return walk, adj, centers, walk_set


def nearest_tri(centers, walk_set, point):
    p = np.asarray(point, dtype=np.float64)
    best, best_d = None, float("inf")
    for ti in walk_set:
        d = float(np.linalg.norm(centers[ti] - p))
        if d < best_d:
            best, best_d = ti, d
    return best, best_d


def astar(adj, centers, start, goal, max_expand=200000, max_edge=4000.0):
    if start == goal:
        return [start]
    h = lambda i: float(np.linalg.norm(centers[i] - centers[goal]))
    open_heap = [(h(start), 0.0, start)]
    came = {start: -1}
    g = {start: 0.0}
    expanded = 0
    while open_heap:
        f, gc, cur = heapq.heappop(open_heap)
        if cur == goal:
            path = [cur]
            while came[cur] != -1:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        if gc > g.get(cur, float("inf")) + 1e-9:
            continue
        expanded += 1
        if expanded > max_expand:
            break
        for nb in adj.get(cur, ()):
            step = float(np.linalg.norm(centers[nb] - centers[cur]))
            # discourage huge jumps between disconnected islands
            if step > max_edge:
                continue
            ng = gc + step
            if ng < g.get(nb, float("inf")) - 1e-9:
                g[nb] = ng
                came[nb] = cur
                heapq.heappush(open_heap, (ng + h(nb), ng, nb))
    return None


def resample_path(points, spacing=450.0):
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    acc = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = float(np.linalg.norm(b - a))
        if seg < 1e-9:
            continue
        remain = seg
        while acc + remain >= spacing:
            need = spacing - acc
            out.append(a + (b - a) * (need / seg))
            acc = 0.0
            a = out[-1]
            remain = float(np.linalg.norm(b - a))
        acc += remain
    if np.linalg.norm(out[-1] - pts[-1]) > spacing * 0.35:
        out.append(pts[-1])
    else:
        out[-1] = pts[-1]
    return np.asarray(out)


def build_route(map_bin=MAP_BIN, map_json=MAP_JSON, max_slope_deg=58.0,
                spacing=450.0, bridge=900.0, max_edge=4000.0, verbose=True):
    data = load_pcm1(map_bin)
    meta = json.load(open(map_json, encoding="utf-8"))
    tris, normals = data["tris"], data["normals"]
    walk, adj, centers, walk_set = build_graph(tris, normals, max_slope_deg, bridge)
    if verbose:
        print(f"walkable triangles: {len(walk)} / {len(tris)}")
    targets = []
    cps = meta["checkpoints"]
    for cp in cps:
        targets.append(np.array([cp["pos"][0], cp["pos"][1], cp["ground_z"]], dtype=float))
    targets.append(np.array([meta["finish"][0], meta["finish"][1],
                             meta["finish_ground_z"]], dtype=float))
    start = np.array([meta["spawn"][0], meta["spawn"][1],
                      meta["checkpoints"][0]["ground_z"]], dtype=float)
    # spawn point itself may be slightly before cp0
    all_points = [start]
    route_meta = []
    prev_tri, _ = nearest_tri(centers, walk_set, start)
    for i, tgt in enumerate(targets):
        goal_tri, gd = nearest_tri(centers, walk_set, tgt)
        if verbose:
            print(f"segment {i}: nearest goal triangle distance {gd:.1f}")
        path = astar(adj, centers, prev_tri, goal_tri, max_edge=max_edge)
        if path is None:
            raise RuntimeError(f"no walkable route to target {i}")
        pts = centers[path]
        all_points.extend(pts[1:].tolist())
        route_meta.append({
            "target_index": i,
            "checkpoint_index": i if i < len(cps) else len(cps),
            "triangle_count": len(path),
            "path_length": float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
                             if len(pts) > 1 else 0.0,
            "target": tgt.tolist(),
        })
        prev_tri = goal_tri
    # remove immediate duplicates then resample
    uniq = [all_points[0]]
    for p in all_points[1:]:
        if np.linalg.norm(np.asarray(p) - np.asarray(uniq[-1])) > 1e-6:
            uniq.append(p)
    waypoints = resample_path(uniq, spacing)
    # assign each waypoint to the nearest segment target for metadata/HUD
    labels = []
    for p in waypoints:
        best = min(range(len(targets)), key=lambda i: np.linalg.norm(p - targets[i]))
        labels.append(int(best))
    route = {
        "map": meta.get("map"),
        "spacing": spacing,
        "max_slope_deg": max_slope_deg,
        "bounds": meta["bounds"],
        "spawn": meta["spawn"],
        "finish": meta["finish"],
        "finish_ground_z": meta["finish_ground_z"],
        "checkpoints": meta["checkpoints"],
        "waypoints": waypoints.tolist(),
        "labels": labels,
        "segments": route_meta,
    }
    if verbose:
        print(f"route waypoints: {len(waypoints)}")
        print(f"route length: {np.sum(np.linalg.norm(np.diff(waypoints, axis=0), axis=1)):.1f}")
    return route


def check_route(route):
    data = load_pcm1()
    tris = data["tris"]
    bad = 0
    for i, p in enumerate(route["waypoints"]):
        # nearest triangle centroid distance is a rough on-mesh check
        d = float(np.min(np.linalg.norm(tris.mean(axis=1) - np.asarray(p), axis=1)))
        if d > 800.0:
            bad += 1
            if bad <= 10:
                print(f"  off-mesh waypoint {i}: {p} d={d:.1f}")
    print(f"waypoints off-mesh (>800u): {bad}/{len(route['waypoints'])}")
    return bad


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(HERE, "best_route.json"))
    p.add_argument("--spacing", type=float, default=450.0)
    p.add_argument("--max-slope", type=float, default=58.0)
    p.add_argument("--bridge", type=float, default=900.0)
    p.add_argument("--max-edge", type=float, default=4000.0)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    route = build_route(spacing=args.spacing, max_slope_deg=args.max_slope,
                        bridge=args.bridge, max_edge=args.max_edge)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(route, f, indent=2)
    print("saved:", args.out)
    if args.check:
        check_route(route)


if __name__ == "__main__":
    main()
