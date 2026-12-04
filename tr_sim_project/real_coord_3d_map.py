from __future__ import annotations

import argparse
import json
import math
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
class ExtractedPointBlock:
    index: int
    byte_offset: int
    raw_x: float
    raw_y: float
    raw_z: float
    flag_val: float
    # 시각화에 쓰이는 정규화된 정적 좌표 (원본 좌표도 함께 JSON에 저장)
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


def extract_dense_float_records(
    trv_path: Path,
    start_offset: int = 0x159ADC,
    end_offset: int = 0x1C28E7,
) -> list[dict[str, Any]]:
    """
    이름표 없이 FLOAT_DENSE 구간에 나열된 float32 시퀀스에서
    실제 진행 좌표 패턴을 추출합니다.
    """
    data = trv_path.read_bytes()
    s_off = max(0, min(len(data) - 4, start_offset))
    e_off = max(s_off + 4, min(len(data), end_offset))

    floats: list[tuple[int, float]] = []
    for off in range(s_off, e_off - 3, 4):
        (fv,) = struct.unpack("<f", data[off : off + 4])
        if math.isfinite(fv) and abs(fv) < 1e7:
            floats.append((off, float(fv)))
        else:
            floats.append((off, float("nan")))

    # `-79xxx` (횡/진행 축) 또는 `43xx` (높이/기준 축) 또는 `20, 40, 60...` (진행 축) 값이
    # 등장하는 위치를 기준으로 좌표 레코드 후보를 묶습니다.
    records: list[dict[str, Any]] = []
    i = 0
    while i < len(floats) - 3:
        off, v0 = floats[i]
        _, v1 = floats[i + 1]
        _, v2 = floats[i + 2]
        _, v3 = floats[i + 3]

        # 패턴 예시: [..., prog_step(20,40,60...), 1500.0, flag(0/1), axis_a(-79036...), axis_b(4373...), ...]
        if math.isfinite(v0) and math.isfinite(v1) and abs(v1 - 1500.0) < 1.0 and i + 5 < len(floats):
            _, flag_v = floats[i + 2]
            _, axis_a = floats[i + 3]
            _, axis_b = floats[i + 4]
            if math.isfinite(axis_a) and math.isfinite(axis_b) and 1000.0 < abs(axis_a) < 200000.0:
                records.append(
                    {
                        "offset": off,
                        "progress": v0,
                        "axis_a": axis_a,
                        "axis_b": axis_b,
                        "flag": flag_v if math.isfinite(flag_v) else 0.0,
                    }
                )
                i += 5
                continue
        i += 1

    # 만약 위 특정 패턴이 적게 잡히면, 큰 좌표값(1000~200000)이 포함된 float3 묶음으로 fallback
    if len(records) < 10:
        records.clear()
        for j in range(0, len(floats) - 2, 3):
            off, a = floats[j]
            _, b = floats[j + 1]
            _, c = floats[j + 2]
            if all(math.isfinite(x) for x in (a, b, c)) and any(1000.0 < abs(x) < 200000.0 for x in (a, b, c)):
                records.append(
                    {
                        "offset": off,
                        "progress": a,
                        "axis_a": b,
                        "axis_b": c,
                        "flag": 0.0,
                    }
                )

    return records


def build_static_blocks_from_records(records: list[dict[str, Any]]) -> list[ExtractedPointBlock]:
    """
    추출된 좌표 레코드들을 정적인 3D 원형 판 블록으로 변환합니다.
    (원본 좌표 raw_x/raw_y/raw_z는 보존하고, 3D 뷰에서 보기 좋게 기준점 상대좌표로 정렬)
    """
    if not records:
        return []

    base_prog = records[0]["progress"]
    base_a = records[0]["axis_a"]
    base_b = records[0]["axis_b"]

    # 좌표 변화량이 큰 축을 판별해 직선 진행축/높이축/좌우축에 매핑
    prog_vals = [r["progress"] for r in records]
    a_vals = [r["axis_a"] for r in records]
    b_vals = [r["axis_b"] for r in records]

    span_prog = max(prog_vals) - min(prog_vals)
    span_a = max(a_vals) - min(a_vals)
    span_b = max(b_vals) - min(b_vals)

    blocks: list[ExtractedPointBlock] = []
    for idx, r in enumerate(records):
        dp = (r["progress"] - base_prog) * 0.25
        da = (r["axis_a"] - base_a) * 0.25
        db = (r["axis_b"] - base_b) * 0.25

        # 가장 크게 변하는 축을 진행(Z)으로 두고, 그다음 축을 좌우/높이로 배치
        if span_a >= span_prog and span_a >= span_b:
            z_coord = da
            x_coord = dp if span_prog < 5000.0 else dp * 0.1
            y_coord = db
        else:
            z_coord = dp if span_prog >= 5.0 else float(idx * 5.0)
            x_coord = da * 0.05 if span_a > 500.0 else da
            y_coord = db

        flag_active = abs(r["flag"] - 1.0) < 1e-3
        color_hex = "#38BDF8" if flag_active else "#E2E8F0"
        edge_hex = "#BAE6FD" if flag_active else "#94A3B8"

        blocks.append(
            ExtractedPointBlock(
                index=idx,
                byte_offset=r["offset"],
                raw_x=round(r["progress"], 4),
                raw_y=round(r["axis_b"], 4),
                raw_z=round(r["axis_a"], 4),
                flag_val=round(r["flag"], 4),
                x=round(float(x_coord), 3),
                y=round(float(y_coord), 3),
                z=round(float(z_coord), 3),
                radius=3.6,
                thickness=0.35,
                color_hex=color_hex,
                edge_hex=edge_hex,
            )
        )

    return blocks


def _static_disc_faces(block: ExtractedPointBlock, segments: int = 18) -> list[list[tuple[float, float, float]]]:
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    r = block.radius
    ht = block.thickness * 0.5
    z_bot = block.y - ht
    z_top = block.y + ht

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


def visualize_static_extracted_map(
    blocks: list[ExtractedPointBlock],
    img_map: dict[str, Path],
    save_png: Path,
    max_render_blocks: int = 120,
) -> None:
    setup_korean_font()
    if not blocks:
        print("추출된 좌표 블록이 없습니다.")
        return

    fig = plt.figure(figsize=(15, 8.5))
    fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor("#252526")
    ax.view_init(elev=22, azim=-68)

    xs = [b.x for b in blocks]
    ys = [b.y for b in blocks]
    zs = [b.z for b in blocks]

    min_x, max_x = min(xs) - 12.0, max(xs) + 12.0
    min_y, max_y = min(ys) - 8.0, max(ys) + 12.0
    min_z, max_z = min(zs) - 10.0, max(zs) + 15.0

    ax.set_xlim(min_x, max_x)
    ax.set_ylim(min_z, max_z)
    ax.set_zlim(min_y, max_y)
    ax.set_box_aspect((1.4, 2.8, 1.0))

    ax.set_xlabel("X", color="#E0E0E0")
    ax.set_ylabel("Z", color="#E0E0E0")
    ax.set_zlabel("Y", color="#E0E0E0")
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
        faces = _static_disc_faces(b, segments=18)
        poly = Poly3DCollection(
            faces,
            facecolors=b.color_hex,
            edgecolors=b.edge_hex,
            linewidths=0.5,
            alpha=0.92,
        )
        ax.add_collection3d(poly)

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#E2E8F0", markersize=8, linestyle="None", label="정적 원형판 (flag=0)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#38BDF8", markersize=8, linestyle="None", label="정적 원형판 (flag=1)"),
    ]
    ax.legend(handles=legend_handles, facecolor="#1E1E1E", edgecolor="#3C3C3C", labelcolor="#E5E7EB", loc="upper left")
    ax.set_title(
        f"FLOAT_DENSE 추출 정적 원형 판 3D 맵 | 레코드: {len(blocks)}개 (표시: {len(render_list)}개)",
        color="#FFFFFF",
        fontsize=12,
    )

    plt.tight_layout()
    plt.savefig(save_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"정적 3D 맵 이미지 저장 완료: {save_png}")
    plt.show()


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="FLOAT_DENSE 좌표 시퀀스 기반 정적 3D 맵 생성기")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--asset-dir", type=Path, default=default_dir)
    parser.add_argument("--start-hex", type=str, default="0x159ADC", help="시작 오프셋(16진수)")
    parser.add_argument("--end-hex", type=str, default="0x1C28E7", help="종료 오프셋(16진수)")
    parser.add_argument("--max-blocks", type=int, default=120, help="최대 표시 블록 수")
    parser.add_argument("--json-out", type=Path, default=Path("extracted_dense_3d_map.json"))
    parser.add_argument("--png-out", type=Path, default=Path("extracted_dense_3d_map.png"))
    args = parser.parse_args()

    if not args.trv_file.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {args.trv_file}")

    s_off = int(args.start_hex, 16)
    e_off = int(args.end_hex, 16)

    records = extract_dense_float_records(args.trv_file, start_offset=s_off, end_offset=e_off)
    blocks = build_static_blocks_from_records(records)
    img_map = scan_folder_images(args.asset_dir)

    payload = {
        "source_file": str(args.trv_file),
        "range_hex": f"0x{s_off:06X} ~ 0x{e_off:06X}",
        "total_records": len(records),
        "sample_raw_records": records[:15],
        "blocks": [asdict(b) for b in blocks],
    }
    args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"추출된 좌표 레코드 수: {len(records)} | 저장 JSON: {args.json_out}")
    for b in blocks[:8]:
        print(
            f"  #{b.index:03d} @0x{b.byte_offset:06X} | raw=({b.raw_x}, {b.raw_y}, {b.raw_z}) flag={b.flag_val} "
            f"-> view=({b.x}, {b.y}, {b.z})"
        )

    visualize_static_extracted_map(
        blocks=blocks,
        img_map=img_map,
        save_png=args.png_out,
        max_render_blocks=args.max_blocks,
    )


if __name__ == "__main__":
    main()