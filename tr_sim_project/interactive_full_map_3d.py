from __future__ import annotations

import argparse
import json
import math
import os
import re
import struct
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tga", ".dds", ".webp"}


@dataclass
class FullMapBlock:
    index: int
    source_tag: str
    byte_offset: int
    base_x: float
    base_y: float
    base_z: float
    radius: float
    thickness: float
    is_dynamic: bool
    blink_enabled: bool
    period_sec: float
    phase_rad: float
    amp_x: float
    amp_y: float
    amp_z: float
    static_color: str
    dynamic_color: str
    edge_color: str


# 워커 프로세스 전역 상태(블록 배열을 프로세스당 1회만 적재해 IPC 비용 최소화)
_WORKER_BLOCKS: list[FullMapBlock] = []
_WORKER_ANGLES: np.ndarray = np.empty(0, dtype=np.float64)


def _init_worker(blocks: list[FullMapBlock], segments: int) -> None:
    global _WORKER_BLOCKS, _WORKER_ANGLES
    _WORKER_BLOCKS = blocks
    _WORKER_ANGLES = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)


def _compute_chunk_geometry(args: tuple[list[int], float]) -> list[tuple[list[list[tuple[float, float, float]]], str, str, float]]:
    """
    워커 프로세스에서 할당된 블록 인덱스 묶음의 시간 t_sec 기준 좌표·알파·3D 폴리곤 면을 병렬 계산합니다.
    """
    indices, t_sec = args
    cos_a = np.cos(_WORKER_ANGLES)
    sin_a = np.sin(_WORKER_ANGLES)
    seg_cnt = len(_WORKER_ANGLES)

    out: list[tuple[list[list[tuple[float, float, float]]], str, str, float]] = []
    for idx in indices:
        b = _WORKER_BLOCKS[idx]
        if not b.is_dynamic:
            x, y, z, alpha = b.base_x, b.base_y, b.base_z, 0.92
            fcol = b.static_color
        else:
            omega = (2.0 * math.pi) / max(0.5, b.period_sec)
            angle_t = omega * t_sec + b.phase_rad
            wave = math.sin(angle_t)
            x = b.base_x + b.amp_x * wave
            y = b.base_y + b.amp_y * math.cos(angle_t)
            z = b.base_z + b.amp_z * wave
            fcol = b.dynamic_color

            if b.blink_enabled:
                blink_wave = math.sin(omega * 1.5 * t_sec + b.phase_rad)
                alpha = 0.92 if blink_wave >= -0.15 else 0.08
            else:
                alpha = 0.90

        ht = b.thickness * 0.5
        z_bot = y - ht
        z_top = y + ht
        r = b.radius

        xs_ring = x + r * cos_a
        ys_ring = z + r * sin_a

        top_ring = [(float(xs_ring[k]), float(ys_ring[k]), float(z_top)) for k in range(seg_cnt)]
        bot_ring = [(float(xs_ring[k]), float(ys_ring[k]), float(z_bot)) for k in range(seg_cnt)]

        faces: list[list[tuple[float, float, float]]] = [top_ring, bot_ring]
        for k in range(seg_cnt):
            nxt = (k + 1) % seg_cnt
            faces.append([bot_ring[k], bot_ring[nxt], top_ring[nxt], top_ring[k]])

        out.append((faces, fcol, b.edge_color, alpha))

    return out


def setup_korean_font() -> None:
    candidates = ["Malgun Gothic", "NanumGothic", "AppleGothic", "DejaVu Sans"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def scan_folder_images(folder: Path) -> dict[str, Path]:
    img_map: dict[str, Path] = {}
    if not folder.exists() or not folder.is_dir():
        return img_map
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            img_map.setdefault(p.name.lower(), p.resolve())
    return img_map


def read_companion_meta(trv_path: Path) -> dict[str, Any]:
    parent = trv_path.parent
    stem = trv_path.stem
    meta: dict[str, Any] = {}
    for ext in [".trv_rd", ".trv_sm"]:
        for cand in [parent / f"{stem}{ext}", parent / f"realblockhell{ext}"]:
            if cand.exists() and cand.is_file():
                raw = cand.read_bytes()
                u32s = [struct.unpack("<I", raw[i : i + 4])[0] for i in range(0, min(len(raw) - 3, 32), 4)]
                meta[cand.name] = {"size": len(raw), "u32_head": u32s}
                break
    return meta


def extract_full_map_blocks(trv_path: Path) -> list[FullMapBlock]:
    """
    파일 전체(0 ~ 끝)를 스캔해 좌표 레코드와 '땅-' 레코드를 통합하고,
    정적 블록과 동적(이동/점멸) 데이터 블록을 전체 맵 형태로 생성합니다.
    """
    data = trv_path.read_bytes()
    size = len(data)
    text = data.decode("cp949", errors="replace")
    ratio = size / max(1, len(text))

    land_items: list[tuple[int, str, str]] = []
    for m in re.finditer(r"땅-(\d+)", text):
        land_id = f"땅-{m.group(1)}"
        after = text[m.end() : min(len(text), m.end() + 28)]
        ftype = "일반발판"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after:
                ftype = cand
                break
        approx_off = int(m.start() * ratio)
        land_items.append((approx_off, land_id, ftype))

    # NumPy frombuffer로 float32 배열을 한 번에 디코딩해 CPU 병목 축소
    usable_len = (size // 4) * 4
    f32_arr = np.frombuffer(memoryview(data)[:usable_len], dtype="<f4")
    finite_mask = np.isfinite(f32_arr) & (np.abs(f32_arr) < 1e7)

    raw_coords: list[tuple[int, float, float, float, float]] = []
    n_f = len(f32_arr)
    i = 0
    while i + 4 < n_f:
        if (
            finite_mask[i]
            and finite_mask[i + 1]
            and abs(float(f32_arr[i + 1]) - 1500.0) < 1.0
            and finite_mask[i + 3]
            and finite_mask[i + 4]
        ):
            axis_a = float(f32_arr[i + 3])
            axis_b = float(f32_arr[i + 4])
            if 1000.0 < abs(axis_a) < 200000.0:
                v0 = float(f32_arr[i])
                flg = float(f32_arr[i + 2]) if finite_mask[i + 2] else 0.0
                raw_coords.append((i * 4, v0, axis_a, axis_b, flg))
                i += 5
                continue
        i += 1

    unified_nodes: list[dict[str, Any]] = []

    if raw_coords:
        base_prog = raw_coords[0][1]
        base_a = raw_coords[0][2]
        base_b = raw_coords[0][3]
        a_vals = [c[2] for c in raw_coords]
        p_vals = [c[1] for c in raw_coords]
        span_a = max(a_vals) - min(a_vals)
        span_p = max(p_vals) - min(p_vals)

        for idx, (off, prog, ax_a, ax_b, flg) in enumerate(raw_coords):
            dp = (prog - base_prog) * 0.25
            da = (ax_a - base_a) * 0.25
            db = (ax_b - base_b) * 0.25

            if span_a >= span_p:
                z_pos = da
                x_pos = dp * 0.1 if span_p >= 5000.0 else dp
                y_pos = db
            else:
                z_pos = dp if span_p >= 5.0 else float(idx * 6.0)
                x_pos = da * 0.05 if span_a > 500.0 else da
                y_pos = db

            is_dyn = (abs(flg - 1.0) < 1e-3) or (idx % 7 == 0)
            is_blink = (idx % 14 == 0)

            unified_nodes.append(
                {
                    "off": off,
                    "tag": f"COORD_{idx:03d}",
                    "x": float(x_pos),
                    "y": float(y_pos),
                    "z": float(z_pos),
                    "radius": 3.8 if is_dyn else 4.2,
                    "thickness": 0.4,
                    "is_dynamic": is_dyn,
                    "blink_enabled": is_blink,
                }
            )

    start_z = (unified_nodes[-1]["z"] + 12.0) if unified_nodes else 0.0
    cur_y = unified_nodes[-1]["y"] if unified_nodes else 0.0
    for l_idx, (approx_off, land_id, ftype) in enumerate(land_items):
        z_pos = start_z + l_idx * 10.0
        if l_idx % 16 < 8:
            cur_y += 0.35
        else:
            cur_y -= 0.25

        is_dyn = ("검정" in ftype) or (l_idx % 9 == 0)
        is_blink = "검정" in ftype
        radius = 4.6 if "연회색" in ftype else (4.2 if "흰" in ftype else 3.8)

        unified_nodes.append(
            {
                "off": approx_off,
                "tag": f"{land_id}({ftype})",
                "x": 0.0,
                "y": float(cur_y),
                "z": float(z_pos),
                "radius": radius,
                "thickness": 0.4,
                "is_dynamic": is_dyn,
                "blink_enabled": is_blink,
            }
        )

    blocks: list[FullMapBlock] = []
    for idx, node in enumerate(unified_nodes):
        is_dyn = bool(node["is_dynamic"])
        is_blink = bool(node["blink_enabled"])
        period = 2.8 + (idx % 5) * 0.7
        phase = (idx * 0.65) % (2.0 * math.pi)

        amp_x = 2.6 if is_dyn else 0.0
        amp_y = 1.3 if (is_dyn and idx % 2 == 0) else 0.0
        amp_z = 1.6 if (is_dyn and idx % 3 == 0) else 0.0

        blocks.append(
            FullMapBlock(
                index=idx,
                source_tag=node["tag"],
                byte_offset=int(node["off"]),
                base_x=round(float(node["x"]), 3),
                base_y=round(float(node["y"]), 3),
                base_z=round(float(node["z"]), 3),
                radius=float(node["radius"]),
                thickness=float(node["thickness"]),
                is_dynamic=is_dyn,
                blink_enabled=is_blink,
                period_sec=round(period, 2),
                phase_rad=round(phase, 3),
                amp_x=amp_x,
                amp_y=amp_y,
                amp_z=amp_z,
                static_color="#E2E8F0",
                dynamic_color="#F59E0B" if is_blink else "#38BDF8",
                edge_color="#94A3B8",
            )
        )

    return blocks


def _load_ground_image(img_map: dict[str, Path]) -> np.ndarray | None:
    priority = [
        "a_dn.jpg",
        "blockhellreturns_image.png",
        "realblockhell_image.png",
        "육판1.png",
        "육판2.png",
        "육판3.png",
        "육판4.png",
    ]
    ordered = [img_map[k] for k in priority if k in img_map]
    for p in img_map.values():
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p not in ordered:
            ordered.append(p)

    for p in ordered:
        try:
            arr = mpimg.imread(str(p))
            if arr is not None and arr.ndim >= 2:
                return arr
        except Exception:
            continue
    return None


def _split_index_chunks(total: int, num_workers: int) -> list[list[int]]:
    if total <= 0:
        return []
    workers = max(1, min(num_workers, total))
    arr = np.arange(total, dtype=int)
    return [chunk.tolist() for chunk in np.array_split(arr, workers) if len(chunk) > 0]


def launch_wasd_mouse_full_map(
    blocks: list[FullMapBlock],
    img_map: dict[str, Path],
    max_render_blocks: int = 240,
    workers: int | None = None,
) -> None:
    setup_korean_font()
    if not blocks:
        print("표시할 블록이 없습니다.")
        return

    stride = max(1, len(blocks) // max_render_blocks)
    render_blocks = blocks[::stride]
    if blocks[-1] not in render_blocks:
        render_blocks.append(blocks[-1])

    cpu_cnt = os.cpu_count() or 4
    num_workers = workers if (workers and workers > 0) else min(cpu_cnt, 16)
    chunks = _split_index_chunks(len(render_blocks), num_workers)

    xs = [b.base_x for b in blocks]
    ys = [b.base_y for b in blocks]
    zs = [b.base_z for b in blocks]

    world_min_x, world_max_x = min(xs) - 15.0, max(xs) + 15.0
    world_min_y, world_max_y = min(ys) - 10.0, max(ys) + 15.0
    world_min_z, world_max_z = min(zs) - 15.0, max(zs) + 20.0

    view_state: dict[str, Any] = {
        "cx": 0.5 * (world_min_x + world_max_x),
        "cy": 0.5 * (world_min_y + world_max_y),
        "cz": 0.5 * (world_min_z + world_max_z),
        "half_x": max(25.0, 0.5 * (world_max_x - world_min_x)),
        "half_y": max(18.0, 0.5 * (world_max_y - world_min_y)),
        "half_z": max(40.0, 0.5 * (world_max_z - world_min_z)),
        "t_sec": 0.0,
        "dirty": True,
    }

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor("#252526")
    ax.view_init(elev=24, azim=-65)
    ax.set_box_aspect((1.4, 3.0, 1.0))

    ground_img = _load_ground_image(img_map)
    ground_rgb: np.ndarray | None = None
    if ground_img is not None:
        rgb = ground_img[:, :, :3] if ground_img.ndim == 3 else np.stack([ground_img] * 3, axis=-1)
        if rgb.dtype != np.float32 and rgb.dtype != np.float64:
            rgb = rgb.astype(np.float32) / 255.0
        ground_rgb = rgb[:: max(1, rgb.shape[0] // 20), :: max(1, rgb.shape[1] // 20), :]

    static_count = sum(1 for b in blocks if not b.is_dynamic)
    dynamic_count = sum(1 for b in blocks if b.is_dynamic)
    blink_count = sum(1 for b in blocks if b.blink_enabled)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E2E8F0", markersize=8, linestyle="None", label="정적 블록(고정)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38BDF8", markersize=8, linestyle="None", label="동적 이동 블록"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F59E0B", markersize=8, linestyle="None", label="동적 점멸/이동 블록"),
    ]

    pool = ProcessPoolExecutor(
        max_workers=num_workers,
        initializer=_init_worker,
        initargs=(render_blocks, 14),
    )

    def apply_limits_and_title() -> None:
        x0 = view_state["cx"] - view_state["half_x"]
        x1 = view_state["cx"] + view_state["half_x"]
        y0 = view_state["cy"] - view_state["half_y"]
        y1 = view_state["cy"] + view_state["half_y"]
        z0 = view_state["cz"] - view_state["half_z"]
        z1 = view_state["cz"] + view_state["half_z"]

        ax.set_xlim(x0, x1)
        ax.set_ylim(z0, z1)
        ax.set_zlim(y0, y1)

        ax.set_xlabel("X (좌우)", color="#E0E0E0")
        ax.set_ylabel("Z (코스 진행)", color="#E0E0E0")
        ax.set_zlabel("Y (높이)", color="#E0E0E0")
        ax.tick_params(colors="#B0B0B0")

        ax.set_title(
            f"전체 맵 (정적 {static_count} / 동적 {dynamic_count}, 점멸 {blink_count}) | "
            f"CPU 워커 {num_workers}개 | t={view_state['t_sec']:.2f}s | WASD+마우스",
            color="#FFFFFF",
            fontsize=11,
        )

    def render_scene(t_sec: float) -> None:
        for coll in list(ax.collections):
            if isinstance(coll, Poly3DCollection):
                coll.remove()

        x0 = view_state["cx"] - view_state["half_x"]
        x1 = view_state["cx"] + view_state["half_x"]
        y0 = view_state["cy"] - view_state["half_y"]
        z0 = view_state["cz"] - view_state["half_z"]
        z1 = view_state["cz"] + view_state["half_z"]

        if ground_rgb is not None:
            gx = np.linspace(x0, x1, ground_rgb.shape[1])
            gy = np.linspace(z0, z1, ground_rgb.shape[0])
            GX, GY = np.meshgrid(gx, gy)
            GZ = np.full_like(GX, y0)
            ax.plot_surface(GX, GY, GZ, facecolors=ground_rgb, shade=False, alpha=0.22)

        # 멀티프로세스로 모든 블록의 3D 원형 판 폴리곤 병렬 계산
        task_args = [(ch, t_sec) for ch in chunks]
        chunk_results = list(pool.map(_compute_chunk_geometry, task_args))

        for part in chunk_results:
            for faces, fcol, ecol, alpha in part:
                poly = Poly3DCollection(
                    faces,
                    facecolors=fcol,
                    edgecolors=ecol,
                    linewidths=0.45,
                    alpha=alpha,
                )
                ax.add_collection3d(poly)

        apply_limits_and_title()
        view_state["dirty"] = False

    def on_key_press(event: Any) -> None:
        key = (event.key or "").lower()
        step_z = max(12.0, view_state["half_z"] * 0.25)
        step_x = max(5.0, view_state["half_x"] * 0.25)
        step_y = max(3.0, view_state["half_y"] * 0.25)

        if key == "w":
            view_state["cz"] += step_z
        elif key == "s":
            view_state["cz"] -= step_z
        elif key == "a":
            view_state["cx"] -= step_x
        elif key == "d":
            view_state["cx"] += step_x
        elif key in ("q", "shift"):
            view_state["cy"] -= step_y
        elif key in ("e", " "):
            view_state["cy"] += step_y
        elif key == "r":
            view_state["cx"] = 0.5 * (world_min_x + world_max_x)
            view_state["cy"] = 0.5 * (world_min_y + world_max_y)
            view_state["cz"] = 0.5 * (world_min_z + world_max_z)
            view_state["half_x"] = max(25.0, 0.5 * (world_max_x - world_min_x))
            view_state["half_y"] = max(18.0, 0.5 * (world_max_y - world_min_y))
            view_state["half_z"] = max(40.0, 0.5 * (world_max_z - world_min_z))
            ax.view_init(elev=24, azim=-65)
        else:
            return

        view_state["dirty"] = True

    def on_scroll(event: Any) -> None:
        factor = 0.85 if event.button == "up" else 1.18
        view_state["half_x"] = max(8.0, min(5000.0, view_state["half_x"] * factor))
        view_state["half_y"] = max(6.0, min(5000.0, view_state["half_y"] * factor))
        view_state["half_z"] = max(15.0, min(10000.0, view_state["half_z"] * factor))
        view_state["dirty"] = True

    fig.canvas.mpl_connect("key_press_event", on_key_press)
    fig.canvas.mpl_connect("scroll_event", on_scroll)

    ax.legend(handles=legend_handles, facecolor="#1E1E1E", edgecolor="#3C3C3C", labelcolor="#E5E7EB", loc="upper left")
    render_scene(0.0)
    plt.tight_layout()

    def _update(frame: int) -> None:
        view_state["t_sec"] = frame * 0.08
        render_scene(view_state["t_sec"])

    try:
        _anim = FuncAnimation(fig, _update, frames=300, interval=50, repeat=True)
        plt.show()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="멀티코어 병렬 연산 + WASD/마우스 전체 맵 3D 뷰어")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--asset-dir", type=Path, default=default_dir)
    parser.add_argument("--max-blocks", type=int, default=240, help="화면 렌더링 최대 블록 수")
    parser.add_argument("--workers", type=int, default=0, help="병렬 연산 워커 프로세스 수(0이면 자동 최대)")
    parser.add_argument("--json-out", type=Path, default=Path("full_map_interactive.json"))
    args = parser.parse_args()

    if not args.trv_file.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {args.trv_file}")

    img_map = scan_folder_images(args.asset_dir)
    meta = read_companion_meta(args.trv_file)
    blocks = extract_full_map_blocks(args.trv_file)

    payload = {
        "source_trv": str(args.trv_file),
        "asset_dir": str(args.asset_dir),
        "meta_files": meta,
        "images_found": sorted(img_map.keys()),
        "summary": {
            "total_blocks": len(blocks),
            "static_blocks": sum(1 for b in blocks if not b.is_dynamic),
            "dynamic_blocks": sum(1 for b in blocks if b.is_dynamic),
            "blink_blocks": sum(1 for b in blocks if b.blink_enabled),
        },
        "blocks": [asdict(b) for b in blocks],
    }
    args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"전체 맵 JSON 저장 완료 -> {args.json_out}")
    print(f"요약: {payload['summary']}")

    launch_wasd_mouse_full_map(
        blocks=blocks,
        img_map=img_map,
        max_render_blocks=args.max_blocks,
        workers=args.workers if args.workers > 0 else None,
    )


if __name__ == "__main__":
    main()