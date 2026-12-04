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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tga", ".dds", ".webp"}


@dataclass
class DiscBlock:
    index: int
    land_id: str
    floor_type: str
    chunk_id: int
    x: float
    y: float
    z: float
    radius: float
    thickness: float
    color_hex: str
    edge_hex: str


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


def read_meta_flags(trv_path: Path) -> dict[str, Any]:
    parent = trv_path.parent
    stem = trv_path.stem
    meta_info: dict[str, Any] = {}
    for ext in [".trv_rd", ".trv_sm"]:
        for cand in [parent / f"{stem}{ext}", parent / f"realblockhell{ext}"]:
            if cand.exists() and cand.is_file():
                raw = cand.read_bytes()
                words = [struct.unpack("<I", raw[i : i + 4])[0] for i in range(0, min(len(raw) - 3, 32), 4)]
                meta_info[cand.name] = {"bytes": len(raw), "u32_head": words}
                break
    return meta_info


def extract_land_sequence(trv_path: Path) -> list[tuple[str, str]]:
    data = trv_path.read_bytes()
    text = data.decode("cp949", errors="replace")
    pat = re.compile(r"땅-(\d+)")

    seq: list[tuple[str, str]] = []
    for m in pat.finditer(text):
        land_id = f"땅-{m.group(1)}"
        after = text[m.end() : min(len(text), m.end() + 28)]
        floor_type = "일반발판"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after:
                floor_type = cand
                break
        seq.append((land_id, floor_type))
    return seq


def build_straight_disc_world(
    seq: list[tuple[str, str]],
    grid_spacing: float = 10.0,
    allow_wave: bool = False,
) -> list[DiscBlock]:
    """
    리턴즈 맵 특성에 맞춰 직선(Z축 진행) 위주로 정렬된 넓적한 원형 판 블록 월드를 생성합니다.
    (radius를 넓게, thickness를 얇게 설정해 판 형태를 유지)
    """
    style_map: dict[str, tuple[float, float, str, str]] = {
        "흰발판": (4.6, 0.35, "#F8F9FA", "#CBD5E1"),
        "연회색발판": (5.0, 0.35, "#94A3B8", "#E2E8F0"),
        "진회색발판": (4.4, 0.35, "#475569", "#94A3B8"),
        "검정발판": (4.0, 0.40, "#1E293B", "#64748B"),
        "일반발판": (4.5, 0.35, "#38BDF8", "#BAE6FD"),
    }

    blocks: list[DiscBlock] = []
    cur_y = 0.0
    cur_z = 0.0

    for idx, (land_id, floor_type) in enumerate(seq):
        radius, thickness, color_hex, edge_hex = style_map.get(
            floor_type, (4.5, 0.35, "#38BDF8", "#BAE6FD")
        )
        chunk_id = idx // 16

        if allow_wave:
            cur_x = round(math.sin(idx * 0.15) * 3.0, 2)
        else:
            cur_x = 0.0

        if idx > 0:
            # 직선 진행 거리(Z): 넓적한 판들이 겹치지 않고 이어지도록 간격 확보
            dz = grid_spacing * (1.15 if "검정" in floor_type else 1.0)
            cur_z += dz

            # 완만한 높이 단차(Y)
            if idx % 16 < 8:
                cur_y += 0.45
            else:
                cur_y = max(-6.0, cur_y - 0.35)

        blocks.append(
            DiscBlock(
                index=idx,
                land_id=land_id,
                floor_type=floor_type,
                chunk_id=chunk_id,
                x=cur_x,
                y=round(cur_y, 2),
                z=round(cur_z, 2),
                radius=radius,
                thickness=thickness,
                color_hex=color_hex,
                edge_hex=edge_hex,
            )
        )

    return blocks


def _flat_disc_faces(block: DiscBlock, segments: int = 18) -> list[list[tuple[float, float, float]]]:
    """
    넓적한 원형 판(X-Z 평면에 넓게 퍼지고 Y 두께가 얇은 원판) 폴리곤을 생성합니다.
    matplotlib 3D 축 매핑:
      plot X = world X (좌우 폭)
      plot Y = world Z (직선 진행 길이)
      plot Z = world Y (수직 높이)
    """
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    r = block.radius
    half_t = block.thickness * 0.5
    z_bot = block.y - half_t
    z_top = block.y + half_t

    top_ring = [(block.x + r * math.cos(a), block.z + r * math.sin(a), z_top) for a in angles]
    bot_ring = [(block.x + r * math.cos(a), block.z + r * math.sin(a), z_bot) for a in angles]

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


def simulate_straight_path(blocks: list[DiscBlock]) -> list[tuple[float, float, float]]:
    """원형 판 중심들을 따라 직선 주행(점프 아크 포함) 경로 좌표를 생성합니다."""
    if not blocks:
        return []
    path: list[tuple[float, float, float]] = []
    for i in range(len(blocks) - 1):
        b0 = blocks[i]
        b1 = blocks[i + 1]
        top0 = b0.y + b0.thickness * 0.5 + 0.35
        top1 = b1.y + b1.thickness * 0.5 + 0.35
        for s in range(5):
            t = s / 5.0
            px = b0.x + (b1.x - b0.x) * t
            pz = b0.z + (b1.z - b0.z) * t
            jump_arc = math.sin(t * math.pi) * 0.9
            py = top0 + (top1 - top0) * t + jump_arc
            path.append((px, py, pz))
    last = blocks[-1]
    path.append((last.x, last.y + last.thickness * 0.5 + 0.35, last.z))
    return path


def visualize_straight_discs(
    blocks: list[DiscBlock],
    trajectory: list[tuple[float, float, float]],
    img_map: dict[str, Path],
    save_png: Path,
    max_render_blocks: int = 120,
) -> None:
    setup_korean_font()
    if not blocks:
        print("표시할 원형 판 블록이 없습니다.")
        return

    fig = plt.figure(figsize=(15, 8.5))
    fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor("#252526")
    # 직선 코스 전체를 넓적한 판 형태로 조망하기 좋은 시점
    ax.view_init(elev=22, azim=-72)

    xs = [b.x for b in blocks]
    ys = [b.y for b in blocks]
    zs = [b.z for b in blocks]

    min_x, max_x = min(xs) - 10.0, max(xs) + 10.0
    min_y, max_y = min(ys) - 6.0, max(ys) + 10.0
    min_z, max_z = min(zs) - 10.0, max(zs) + 15.0

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_z, max_z)
    ax.set_zlim(min_y, max_y)

    # 축 비율을 설정해 직선 길이가 과도하게 늘어나 판이 막대기처럼 찌그러지는 현상 완화
    ax.set_box_aspect((1.0, 4.5, 1.2))

    ax.set_xlabel("X (좌우)", color="#E0E0E0")
    ax.set_ylabel("Z (직선 진행)", color="#E0E0E0")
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

    stride = max(1, len(blocks) // max_render_blocks)
    render_list = blocks[::stride]
    if blocks[-1] not in render_list:
        render_list.append(blocks[-1])

    for b in render_list:
        faces = _flat_disc_faces(b, segments=18)
        poly = Poly3DCollection(
            faces,
            facecolors=b.color_hex,
            edgecolors=b.edge_hex,
            linewidths=0.5,
            alpha=0.92,
        )
        ax.add_collection3d(poly)

    # 주행 경로(시안색 선 + 시작/끝 마커)를 발판 위에 명확히 표시
    if trajectory:
        tx = [p[0] for p in trajectory]
        ty_prog = [p[2] for p in trajectory]
        tz_height = [p[1] for p in trajectory]
        ax.plot(tx, ty_prog, tz_height, color="#00FFFF", linewidth=2.6, zorder=10, label="주행 경로 (직선 진행)")
        ax.scatter([tx[0]], [ty_prog[0]], [tz_height[0]], color="#4ADE80", s=70, zorder=11, label="시작점")
        ax.scatter([tx[-1]], [ty_prog[-1]], [tz_height[-1]], color="#F87171", s=80, zorder=11, label="종료점")

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#F8F9FA", markersize=8, linestyle="None", label="흰발판(넓적한 원형판)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#94A3B8", markersize=8, linestyle="None", label="연회색발판(넓적한 원형판)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#475569", markersize=8, linestyle="None", label="진회색발판(넓적한 원형판)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#1E293B", markersize=8, linestyle="None", label="검정발판(넓적한 원형판)"),
        plt.Line2D([0], [0], color="#00FFFF", lw=2.6, label="주행 경로"),
    ]
    ax.legend(handles=legend_handles, facecolor="#1E1E1E", edgecolor="#3C3C3C", labelcolor="#E5E7EB", loc="upper left")
    ax.set_title(
        f"직선 리턴즈 원형 판 3D 맵 | 전체 블록: {len(blocks)}개 (표시: {len(render_list)}개)",
        color="#FFFFFF",
        fontsize=12,
    )

    plt.tight_layout()
    plt.savefig(save_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"3D 이미지 저장 완료: {save_png}")
    plt.show()


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="직선 리턴즈 원형 판 3D 맵 및 주행 경로 시각화")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--asset-dir", type=Path, default=default_dir)
    parser.add_argument("--spacing", type=float, default=10.0, help="직선 진행 방향(Z) 블록 간격")
    parser.add_argument("--wave", action="store_true", help="직선 대신 완만한 좌우 굴곡 적용")
    parser.add_argument("--max-blocks", type=int, default=120, help="3D 뷰에 표시할 최대 원형 판 수")
    parser.add_argument("--json-out", type=Path, default=Path("mc_disc_world.json"))
    parser.add_argument("--png-out", type=Path, default=Path("mc_disc_world_3d.png"))
    args = parser.parse_args()

    if not args.trv_file.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {args.trv_file}")

    img_map = scan_folder_images(args.asset_dir)
    meta_info = read_meta_flags(args.trv_file)
    seq = extract_land_sequence(args.trv_file)
    blocks = build_straight_disc_world(seq, grid_spacing=args.spacing, allow_wave=args.wave)
    trajectory = simulate_straight_path(blocks)

    payload = {
        "source_trv": str(args.trv_file),
        "asset_dir": str(args.asset_dir),
        "straight_mode": not args.wave,
        "meta_info": meta_info,
        "images_found": sorted(img_map.keys()),
        "total_blocks": len(blocks),
        "trajectory_points": len(trajectory),
        "blocks": [asdict(b) for b in blocks],
    }
    args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"원형 판 월드 JSON 저장 완료: {args.json_out}")
    print(f"직선 모드: {not args.wave} | 전체 블록: {len(blocks)} | 주행 경로 포인트: {len(trajectory)}")
    for b in blocks[:6]:
        print(f"  #{b.index:03d} {b.land_id:<8} | {b.floor_type:<8} | pos=({b.x}, {b.y}, {b.z}) | r={b.radius}, t={b.thickness}")

    visualize_straight_discs(
        blocks=blocks,
        trajectory=trajectory,
        img_map=img_map,
        save_png=args.png_out,
        max_render_blocks=args.max_blocks,
    )


if __name__ == "__main__":
    main()