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
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tga", ".dds", ".webp"}


@dataclass
class LandRecord:
    index: int
    offset: int
    land_id: str
    floor_type: str
    floats_before: list[float]
    floats_after: list[float]
    x: float
    y: float
    z: float
    dx: float
    dy: float
    dz: float


def scan_folder_images(folder: Path) -> dict[str, Path]:
    img_map: dict[str, Path] = {}
    if not folder.exists() or not folder.is_dir():
        return img_map
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            img_map.setdefault(p.name.lower(), p.resolve())
    return img_map


def extract_clean_floats(data: bytes, start_off: int, end_off: int, limit: int = 12) -> list[float]:
    start_al = start_off + ((4 - (start_off % 4)) % 4)
    vals: list[float] = []
    for off in range(start_al, min(end_off, len(data) - 3), 4):
        (fv,) = struct.unpack("<f", data[off : off + 4])
        # NaN/Inf 및 비정상 극단값(-28636 같은 센티넬 값 제외 후보 필터)
        if math.isfinite(fv) and 0.001 <= abs(fv) <= 5000.0:
            vals.append(round(float(fv), 4))
        if len(vals) >= limit:
            break
    return vals


def parse_land_records(trv_path: Path) -> list[LandRecord]:
    data = trv_path.read_bytes()
    text = data.decode("cp949", errors="replace")

    # '땅-<숫자>' 패턴 탐색
    pattern = re.compile(r"땅-(\d+)")
    matches = list(pattern.finditer(text))

    records: list[LandRecord] = []
    # 문자 인덱스 -> 대략적인 바이트 오프셋 변환용 비율
    char_to_byte_ratio = len(data) / max(1, len(text))

    for i, m in enumerate(matches):
        num_str = m.group(1)
        land_id = f"땅-{num_str}"

        # '땅-xxx' 뒤에서 '발판' 또는 색상명 패턴 탐색
        after_text = text[m.end() : min(len(text), m.end() + 32)]
        floor_type = "일반발판"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after_text:
                floor_type = cand
                break
        else:
            fm = re.search(r"[가-힣A-Za-z0-9_]*발판", after_text)
            if fm:
                floor_type = fm.group(0)

        approx_byte = int(m.start() * char_to_byte_ratio)
        approx_byte = max(0, min(len(data) - 1, approx_byte))

        f_before = extract_clean_floats(data, max(0, approx_byte - 64), approx_byte, limit=8)
        f_after = extract_clean_floats(data, approx_byte, min(len(data), approx_byte + 128), limit=12)

        # 좌표/크기 후보 추출 (순수 파싱된 float 값이 있으면 반영, 없으면 순번 기반 배치)
        coords = [v for v in (f_after + f_before) if abs(v) <= 2000.0]
        if len(coords) >= 3:
            cx = coords[0] if abs(coords[0]) <= 300.0 else float(((i % 5) - 2) * 12.0)
            cy = coords[1] if abs(coords[1]) <= 200.0 else float(i * 1.2)
            cz = coords[2] if abs(coords[2]) <= 3000.0 else float(i * 26.0)
        else:
            cx = float(((i % 5) - 2) * 12.0)
            cy = float(i * 1.2)
            cz = float(i * 26.0)

        # 발판 종류별 기본 크기(dx, dy, dz) 설정
        if "흰" in floor_type:
            dx, dy, dz = 18.0, 2.0, 24.0
        elif "검정" in floor_type:
            dx, dy, dz = 14.0, 2.0, 18.0
        elif "연회색" in floor_type:
            dx, dy, dz = 20.0, 2.0, 26.0
        elif "진회색" in floor_type:
            dx, dy, dz = 16.0, 2.0, 22.0
        else:
            dx, dy, dz = 18.0, 2.0, 24.0

        records.append(
            LandRecord(
                index=i,
                offset=approx_byte,
                land_id=land_id,
                floor_type=floor_type,
                floats_before=f_before,
                floats_after=f_after,
                x=round(cx, 3),
                y=round(cy, 3),
                z=round(cz, 3),
                dx=dx,
                dy=dy,
                dz=dz,
            )
        )

    # Z 진행 순서가 뒤죽박죽인 경우 정렬하되, 단조 증가가 약하면 순번 기반으로 진행거리 정렬
    if len(records) >= 2:
        z_span = max(r.z for r in records) - min(r.z for r in records)
        if z_span < len(records) * 5.0:
            for idx, r in enumerate(records):
                r.z = round(idx * 25.0, 3)

    return records


def _box_faces(r: LandRecord) -> list[list[tuple[float, float, float]]]:
    x0, x1 = r.x - r.dx * 0.5, r.x + r.dx * 0.5
    y0, y1 = r.z - r.dz * 0.5, r.z + r.dz * 0.5  # 진행축 Z -> plot Y
    z0, z1 = r.y - r.dy * 0.5, r.y + r.dy * 0.5  # 높이축 Y -> plot Z

    v000 = (x0, y0, z0)
    v100 = (x1, y0, z0)
    v110 = (x1, y1, z0)
    v010 = (x0, y1, z0)
    v001 = (x0, y0, z1)
    v101 = (x1, y0, z1)
    v111 = (x1, y1, z1)
    v011 = (x0, y1, z1)

    return [
        [v001, v101, v111, v011],
        [v000, v100, v110, v010],
        [v000, v100, v101, v001],
        [v010, v110, v111, v011],
        [v000, v010, v011, v001],
        [v100, v110, v111, v101],
    ]


def visualize_land_3d(records: list[LandRecord], img_map: dict[str, Path], save_png: Path) -> None:
    if not records:
        print("시각화할 '땅-' 레코드가 없습니다.")
        return

    color_by_floor = {
        "흰발판": ("#F8F9FA", "#BDC3C7"),
        "검정발판": ("#2C3E50", "#7F8C8D"),
        "연회색발판": ("#95A5A6", "#D5DBDB"),
        "진회색발판": ("#566573", "#ABB2B9"),
    }

    fig = plt.figure(figsize=(15, 8))
    fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor("#252526")
    ax.view_init(elev=25, azim=-60)

    xs = [r.x for r in records]
    ys = [r.y for r in records]
    zs = [r.z for r in records]

    ax.set_xlim(min(xs) - 25.0, max(xs) + 25.0)
    ax.set_ylim(min(zs) - 25.0, max(zs) + 25.0)
    ax.set_zlim(min(ys) - 15.0, max(ys) + 25.0)

    ax.set_xlabel("X (Lateral)", color="#D4D4D4")
    ax.set_ylabel("Z (Progress)", color="#D4D4D4")
    ax.set_zlabel("Y (Height)", color="#D4D4D4")
    ax.tick_params(colors="#AAAAAA")

    # 폴더 내 실제 이미지 중 .jpg/.png가 있으면 바닥 참조 이미지로 표시
    for key in ["a_dn.jpg", "육판1.png", "육판2.png", "육판3.png", "육판4.png"]:
        if key in img_map and img_map[key].suffix.lower() in {".jpg", ".jpeg", ".png"}:
            try:
                arr = mpimg.imread(str(img_map[key]))
                rgb = arr[:, :, :3] if arr.ndim == 3 else np.stack([arr] * 3, axis=-1)
                if rgb.dtype != np.float32 and rgb.dtype != np.float64:
                    rgb = rgb.astype(np.float32) / 255.0
                sub = rgb[:: max(1, rgb.shape[0] // 20), :: max(1, rgb.shape[1] // 20), :]
                gx = np.linspace(min(xs) - 25.0, max(xs) + 25.0, sub.shape[1])
                gy = np.linspace(min(zs) - 25.0, max(zs) + 25.0, sub.shape[0])
                GX, GY = np.meshgrid(gx, gy)
                GZ = np.full_like(GX, min(ys) - 10.0)
                ax.plot_surface(GX, GY, GZ, facecolors=sub, shade=False, alpha=0.35)
                break
            except Exception:
                pass

    for r in records:
        fc, ec = color_by_floor.get(r.floor_type, ("#3498DB", "#85C1E9"))
        poly = Poly3DCollection(_box_faces(r), facecolors=fc, edgecolors=ec, linewidths=0.6, alpha=0.7)
        ax.add_collection3d(poly)

    # 중심 연결 경로 표시
    ax.plot(xs, zs, [y + 1.2 for y in ys], color="#00FFCC", linewidth=1.6, alpha=0.85, label="Land Sequence Path")

    legend_items = [
        plt.Line2D([0], [0], color="#F8F9FA", lw=6, label="흰발판"),
        plt.Line2D([0], [0], color="#95A5A6", lw=6, label="연회색발판"),
        plt.Line2D([0], [0], color="#566573", lw=6, label="진회색발판"),
        plt.Line2D([0], [0], color="#2C3E50", lw=6, label="검정발판"),
        plt.Line2D([0], [0], color="#00FFCC", lw=2, label="Land Sequence Path"),
    ]
    ax.legend(handles=legend_items, facecolor="#1E1E1E", edgecolor="#3C3C3C", labelcolor="#E0E0E0")
    ax.set_title(f"Extracted '땅-' Records 3D View (Count: {len(records)})", color="#FFFFFF", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"3D 이미지 저장 완료: {save_png}")
    plt.show()


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="'땅-' 레코드 추출 및 3D 구조 확인")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--asset-dir", type=Path, default=default_dir)
    parser.add_argument("--json-out", type=Path, default=Path("land_records_dump.json"))
    parser.add_argument("--png-out", type=Path, default=Path("land_records_3d.png"))
    args = parser.parse_args()

    if not args.trv_file.exists():
        raise FileNotFoundError(f"파일이 없습니다: {args.trv_file}")

    records = parse_land_records(args.trv_file)
    img_map = scan_folder_images(args.asset_dir)

    args.json_out.write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"총 '땅-' 레코드 수: {len(records)}")
    print(f"폴더 내 이미지 수: {len(img_map)} -> {list(img_map.keys())}")
    for r in records[:15]:
        print(
            f"  #{r.index:03d} {r.land_id:<8} | {r.floor_type:<8} | @0x{r.offset:06X} | "
            f"pos=({r.x}, {r.y}, {r.z}) | after_f={r.floats_after[:5]}"
        )

    visualize_land_3d(records, img_map, args.png_out)


if __name__ == "__main__":
    main()