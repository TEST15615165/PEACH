from __future__ import annotations

import argparse
import json
import math
import re
import struct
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
class MapBlock3D:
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


def extract_full_map_blocks(trv_path: Path) -> list[MapBlock3D]:
    """
    파일 전체(0 ~ 끝)를 스캔해 좌표 레코드 + '땅-' 레코드를 통합하고,
    정적 블록과 동적(이동/점멸) 데이터 블록을 함께 생성합니다.
    """
    data = trv_path.read_bytes()
    size = len(data)
    text = data.decode("cp949", errors="replace")
    ratio = size / max(1, len(text))

    # 1. '땅-<번호>' 위치 및 발판 타입 수집
    land_by_approx_off: list[tuple[int, str, str]] = []
    for m in re.finditer(r"땅-(\d+)", text):
        land_id = f"땅-{m.group(1)}"
        after = text[m.end() : min(len(text), m.end() + 28)]
        ftype = "일반발판"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after:
                ftype = cand
                break
        approx_off = int(m.start() * ratio)
        land_by_approx_off.append((approx_off, land_id, ftype))

    # 2. 전체 파일에서 연속 float32 값 스캔 및 좌표 패턴 추출
    all_floats: list[tuple[int, float]] = []
    for off in range(0, size - 3, 4):
        (fv,) = struct.unpack("<f", data[off : off + 4])
        if math.isfinite(fv) and abs(fv) < 1e7:
            all_floats.append((off, float(fv)))
        else:
            all_floats.append((off, float("nan")))

    raw_coords: list[tuple[int, float, float, float, float]] = []
    i = 0
    while i + 4 < len(all_floats):
        off, v0 = all_floats[i]
        _, v1 = all_floats[i + 1]
        _, flag_v = all_floats[i + 2]
        _, axis_a = all_floats[i + 3]
        _, axis_b = all_floats[i + 4]

        if (
            math.isfinite(v0)
            and math.isfinite(v1)
            and abs(v1 - 1500.0) < 1.0
            and math.isfinite(axis_a)
            and math.isfinite(axis_b)
            and 1000.0 < abs(axis_a) < 200000.0
        ):
            f_val = flag_v if math.isfinite(flag_v) else 0.0
            raw_coords.append((off, v0, axis_a, axis_b, f_val))
            i += 5
            continue
        i += 1

    # 3. 전체 맵 노드 통합(좌표 레코드 + '땅-' 레코드)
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

            # 일정 주기/플래그 조건에 따라 동적(이동·점멸) 데이터 블록으로 분류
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

    # '땅-' 레코드들도 전체 코스 흐름에 포함
    start_z = (unified_nodes[-1]["z"] + 12.0) if unified_nodes else 0.0
    cur_y = unified_nodes[-1]["y"] if unified_nodes else 0.0
    for l_idx, (approx_off, land_id, ftype) in enumerate(land_by_approx_off):
        z_pos = start_z + l_idx * 10.0
        if l_idx % 16 < 8:
            cur_y += 0.35
        else:
            cur_y -= 0.25

        # 검정발판/특정 인덱스 구간을 동적(점멸/무빙) 패턴 후보로 포함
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

    blocks: list[MapBlock3D] = []
    for idx, node in enumerate(unified_nodes):
        is_dyn = bool(node["is_dynamic"])
        is_blink = bool(node["blink_enabled"])
        period = 3.0 + (idx % 5) * 0.75
        phase = (idx * 0.65) % (2.0 * math.pi)

        # 동적 블록의 이동 진폭(X 좌우 / Y 상하 / Z 전후)
        amp_x = 2.4 if is_dyn else 0.0
        amp_y = 1.2 if (is_dyn and idx % 2 == 0) else 0.0
        amp_z = 1.5 if (is_dyn and idx % 3 == 0) else 0.0

        blocks.append(
            MapBlock3D(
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


def eval_block_state_at_time(block: MapBlock3D, t_sec: float) -> tuple[float, float, float, float]:
    """
    시간 t_sec에서의 블록 위치 (x, y, z)와 가시성/알파값(0.0 ~ 1.0)을 반환합니다.
    정적 블록은 항상 (base_x, base_y, base_z, 0.92)를 반환합니다.
    """
    if not block.is_dynamic:
        return block.base_x, block.base_y, block.base_z, 0.92

    omega = (2.0 * math.pi) / max(0.5, block.period_sec)
    wave = math.sin(omega * t_sec + block.phase_rad)

    x = block.base_x + block.amp_x * wave
    y = block.base_y + block.amp_y * math.cos(omega * t_sec + block.phase_rad)
    z = block.base_z + block.amp_z * wave

    # 점멸 블록은 파형에 따라 나타났다 사라짐(사라질 때 alpha=0.08로 희미해지거나 숨김)
    if block.blink_enabled:
        blink_wave = math.sin(omega * 1.5 * t_sec + block.phase_rad)
        alpha = 0.92 if blink_wave >= -0.15 else 0.08
    else:
        alpha = 0.90

    return x, y, z, alpha


def _disc_faces_at(
    x: float,
    y: float,
    z: float,
    radius: float,
    thickness: float,
    segments: int = 16,
) -> list[list[tuple[float, float, float]]]:
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    ht = thickness * 0.5
    z_bot = y - ht
    z_top = y + ht

    top_ring = [(x + radius * math.cos(a), z + radius * math.sin(a), z_top) for a in angles]
    bot_ring = [(x + radius * math.cos(a), z + radius * math.sin(a), z_bot) for a in angles]

    faces: list[list[tuple[float, float, float]]] = [top_ring, bot_ring]
    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append([bot_ring[i], bot_ring[nxt], top_ring[nxt], top_ring[i]])
    return faces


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


def visualize_full_static_and_dynamic(
    blocks: list[MapBlock3D],
    img_map: dict[str, Path],
    save_png: Path,
    max_render_blocks: int = 160,
    static_only: bool = False,
) -> None:
    setup_korean_font()
    if not blocks:
        print("표시할 블록이 없습니다.")
        return

    stride = max(1, len(blocks) // max_render_blocks)
    render_blocks = blocks[::stride]
    if blocks[-1] not in render_blocks:
        render_blocks.append(blocks[-1])

    xs = [b.base_x for b in blocks]
    ys = [b.base_y for b in blocks]
    zs = [b.base_z for b in blocks]

    min_x, max_x = min(xs) - 14.0, max(xs) + 14.0
    min_y, max_y = min(ys) - 8.0, max(ys) + 12.0
    min_z, max_z = min(zs) - 12.0, max(zs) + 16.0

    fig = plt.figure(figsize=(15.5, 8.8))
    fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor("#252526")
    ax.view_init(elev=24, azim=-65)

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_z, max_z)
    ax.set_zlim(min_y, max_y)
    ax.set_box_aspect((1.4, 3.0, 1.0))

    ax.set_xlabel("X", color="#E0E0E0")
    ax.set_ylabel("Z (전체 코스 진행)", color="#E0E0E0")
    ax.set_zlabel("Y (높이)", color="#E0E0E0")
    ax.tick_params(colors="#B0B0B0")

    ground_img = _load_ground_image(img_map)
    if ground_img is not None:
        rgb = ground_img[:, :, :3] if ground_img.ndim == 3 else np.stack([ground_img] * 3, axis=-1)
        if rgb.dtype != np.float32 and rgb.dtype != np.float64:
            rgb = rgb.astype(np.float32) / 255.0
        sub = rgb[:: max(1, rgb.shape[0] // 20), :: max(1, rgb.shape[1] // 20), :]
        gx = np.linspace(min_x, max_x, sub.shape[1])
        gy = np.linspace(min_z, max_z, sub.shape[0])
        GX, GY = np.meshgrid(gx, gy)
        GZ = np.full_like(GX, min_y)
        ax.plot_surface(GX, GY, GZ, facecolors=sub, shade=False, alpha=0.22)

    static_count = sum(1 for b in blocks if not b.is_dynamic)
    dynamic_count = sum(1 for b in blocks if b.is_dynamic)
    blink_count = sum(1 for b in blocks if b.blink_enabled)

    def draw_frame(t_sec: float) -> None:
        # 기존 폴리곤 제거 후 현재 시간 t_sec 기준으로 다시 그림
        for coll in list(ax.collections):
            if isinstance(coll, Poly3DCollection):
                coll.remove()

        for b in render_blocks:
            if static_only:
                x, y, z, alpha = b.base_x, b.base_y, b.base_z, 0.90
                fcol = b.dynamic_color if b.is_dynamic else b.static_color
            else:
                x, y, z, alpha = eval_block_state_at_time(b, t_sec)
                fcol = b.dynamic_color if b.is_dynamic else b.static_color

            faces = _disc_faces_at(x, y, z, b.radius, b.thickness, segments=14)
            poly = Poly3DCollection(
                faces,
                facecolors=fcol,
                edgecolors=b.edge_color,
                linewidths=0.45,
                alpha=alpha,
            )
            ax.add_collection3d(poly)

        ax.set_title(
            f"전체 맵 (정적 {static_count} / 동적 {dynamic_count}, 점멸 {blink_count}) | t={t_sec:.2f}s | 표시 {len(render_blocks)}/{len(blocks)}",
            color="#FFFFFF",
            fontsize=11.5,
        )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E2E8F0", markersize=8, linestyle="None", label="정적 블록(고정)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38BDF8", markersize=8, linestyle="None", label="동적 이동 블록"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F59E0B", markersize=8, linestyle="None", label="동적 점멸/이동 블록"),
    ]
    ax.legend(handles=legend_handles, facecolor="#1E1E1E", edgecolor="#3C3C3C", labelcolor="#E5E7EB", loc="upper left")

    draw_frame(0.0)
    plt.tight_layout()
    plt.savefig(save_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"전체 맵 3D 이미지 저장 완료: {save_png}")

    if not static_only:
        def _update(frame_idx: int) -> None:
            draw_frame(frame_idx * 0.08)

        _anim = FuncAnimation(fig, _update, frames=150, interval=60, repeat=True)

    plt.show()


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="전체 맵 기준 정적 + 동적(이동/점멸) 3D 맵 통합 구현")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--asset-dir", type=Path, default=default_dir)
    parser.add_argument("--max-blocks", type=int, default=160, help="3D 뷰에 표시할 최대 블록 수")
    parser.add_argument("--static-only", action="store_true", help="시간 애니메이션 없이 정적 기준 스냅샷만 표시")
    parser.add_argument("--json-out", type=Path, default=Path("full_map_static_dynamic.json"))
    parser.add_argument("--png-out", type=Path, default=Path("full_map_static_dynamic_3d.png"))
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

    visualize_full_static_and_dynamic(
        blocks=blocks,
        img_map=img_map,
        save_png=args.png_out,
        max_render_blocks=args.max_blocks,
        static_only=args.static_only,
    )


if __name__ == "__main__":
    main()