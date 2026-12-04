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
class LandTile3D:
    index: int
    offset: int
    land_id: str
    floor_type: str
    has_raw_coords: bool
    raw_floats: list[tuple[int, float]]
    # 3D 월드 좌표 (중심 X, Y, Z 및 크기 dx, dy, dz)
    cx: float
    cy: float
    cz: float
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


def find_exact_land_offsets(data: bytes) -> list[tuple[int, str, str]]:
    text = data.decode("cp949", errors="replace")
    pat = re.compile(r"땅-(\d+)")
    results: list[tuple[int, str, str]] = []

    for m in pat.finditer(text):
        land_id = f"땅-{m.group(1)}"
        after_str = text[m.end() : min(len(text), m.end() + 24)]
        floor_type = "기타발판"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after_str:
                floor_type = cand
                break

        prefix_bytes = len(text[: m.start()].encode("cp949", errors="replace"))
        search_start = max(0, prefix_bytes - 24)
        search_end = min(len(data), prefix_bytes + 24)
        raw_idx = data.find(b"\xb5\xa5-", search_start, search_end)
        exact_off = raw_idx if raw_idx != -1 else prefix_bytes
        results.append((exact_off, land_id, floor_type))

    return results


def extract_record_floats_any_align(data: bytes, start_off: int, end_off: int, limit: int = 24) -> list[tuple[int, float]]:
    """
    이름 길이 차이에 의한 바이트 밀림을 감안해, 레코드 구간 내 유효 float32 값들을
    (상대오프셋, 값) 형태로 추출합니다.
    """
    found: list[tuple[int, float]] = []
    # 4바이트 스텝으로 스캔하되, 레코드 시작 직후 문자열 끝 이후부터 탐색
    scan_from = max(0, start_off + 8)
    scan_to = min(len(data) - 3, end_off)
    for p in range(scan_from, scan_to, 4):
        (fv,) = struct.unpack("<f", data[p : p + 4])
        if math.isfinite(fv) and 0.05 <= abs(fv) <= 100000.0:
            found.append((p - start_off, round(float(fv), 4)))
        if len(found) >= limit:
            break
    return found


def _pick_xyz_from_floats(floats: list[tuple[int, float]]) -> tuple[float, float, float] | None:
    """
    레코드 내 float32 후보들 중 월드 좌표/위치로 보이는 값(연속된 세 값 또는 큰 좌표값 클러스터)을 고릅니다.
    """
    vals = [v for _, v in floats if -50000.0 <= v <= 50000.0 and abs(v) >= 0.5]
    if len(vals) < 3:
        return None

    # 28000~31000 / 4000~6000 같은 월드 좌표 영역이 포함된 연속 3개 조합 우선 탐색
    for i in range(len(vals) - 2):
        a, b, c = vals[i], vals[i + 1], vals[i + 2]
        if any(abs(x) > 500.0 for x in (a, b, c)) and all(abs(x) < 60000.0 for x in (a, b, c)):
            return float(a), float(b), float(c)

    # 그 외에는 첫 3개 유효 float 반환
    return float(vals[0]), float(vals[1]), float(vals[2])


def build_tiles_from_trv(trv_path: Path) -> list[LandTile3D]:
    data = trv_path.read_bytes()
    offsets = find_exact_land_offsets(data)
    if not offsets:
        return []

    raw_entries: list[dict[str, Any]] = []
    for idx, (off, land_id, floor_type) in enumerate(offsets):
        next_off = offsets[idx + 1][0] if idx + 1 < len(offsets) else min(len(data), off + 260)
        # 다음 레코드 직전까지를 레코드 범위로 제한(간격 253~257B 기준)
        rec_end = min(next_off, off + 264)
        r_floats = extract_record_floats_any_align(data, off, rec_end, limit=28)
        picked = _pick_xyz_from_floats(r_floats)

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

        raw_entries.append(
            {
                "index": idx,
                "offset": off,
                "land_id": land_id,
                "floor_type": floor_type,
                "has_raw_coords": picked is not None,
                "raw_floats": r_floats,
                "picked": picked,
                "dx": dx,
                "dy": dy,
                "dz": dz,
            }
        )

    # 좌표가 직접 잡힌 인덱스 목록
    known_indices = [i for i, item in enumerate(raw_entries) if item["picked"] is not None]

    tiles: list[LandTile3D] = []
    if not known_indices:
        # 좌표가 하나도 잡히지 않은 경우 순번 기반 배치
        for item in raw_entries:
            i = item["index"]
            tiles.append(
                LandTile3D(
                    index=i,
                    offset=item["offset"],
                    land_id=item["land_id"],
                    floor_type=item["floor_type"],
                    has_raw_coords=False,
                    raw_floats=item["raw_floats"],
                    cx=round(math.sin(i * 0.35) * 15.0, 3),
                    cy=round(i * 0.8, 3),
                    cz=round(i * 25.0, 3),
                    dx=item["dx"],
                    dy=item["dy"],
                    dz=item["dz"],
                )
            )
        return tiles

    # 직접 추출된 좌표들 사이의 간격/스케일 추정
    known_coords = [raw_entries[i]["picked"] for i in known_indices]
    xs_k = [c[0] for c in known_coords]
    ys_k = [c[1] for c in known_coords]
    zs_k = [c[2] for c in known_coords]

    # 좌표가 잡힌 레코드들은 실제 추출값을 사용하고, 사이 구간은 선형 보간
    interp_x = np.interp(np.arange(len(raw_entries)), known_indices, xs_k)
    interp_y = np.interp(np.arange(len(raw_entries)), known_indices, ys_k)
    interp_z = np.interp(np.arange(len(raw_entries)), known_indices, zs_k)

    # 만약 보간된 Z가 거의 변하지 않는 경우(예: 좌표가 X, Y, 스케일 등인 경우) 인덱스 진행축 반영
    if float(np.max(interp_z) - np.min(interp_z)) < 1.0:
        interp_z = np.arange(len(raw_entries), dtype=float) * 25.0

    # 발판 크기를 좌표 스케일에 맞춰 자동 비례 조정(좌표가 수천 단위일 때 발판이 점처럼 보이지 않도록)
    span_xy = max(float(np.max(interp_x) - np.min(interp_x)), float(np.max(interp_y) - np.min(interp_y)), 1.0)
    scale_factor = max(1.0, span_xy / 250.0)

    for i, item in enumerate(raw_entries):
        tiles.append(
            LandTile3D(
                index=i,
                offset=item["offset"],
                land_id=item["land_id"],
                floor_type=item["floor_type"],
                has_raw_coords=item["has_raw_coords"],
                raw_floats=item["raw_floats"],
                cx=round(float(interp_x[i]), 3),
                cy=round(float(interp_y[i]), 3),
                cz=round(float(interp_z[i]), 3),
                dx=round(item["dx"] * scale_factor, 2),
                dy=round(item["dy"] * scale_factor, 2),
                dz=round(item["dz"] * scale_factor, 2),
            )
        )

    return tiles


def _box_faces(t: LandTile3D) -> list[list[tuple[float, float, float]]]:
    x0, x1 = t.cx - t.dx * 0.5, t.cx + t.dx * 0.5
    y0, y1 = t.cz - t.dz * 0.5, t.cz + t.dz * 0.5
    z0, z1 = t.cy - t.dy * 0.5, t.cy + t.dy * 0.5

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


def visualize_tiles_3d(tiles: list[LandTile3D], img_map: dict[str, Path], save_png: Path) -> None:
    if not tiles:
        print("시각화할 타일이 없습니다.")
        return

    color_by_floor = {
        "흰발판": ("#F8F9FA", "#BDC3C7"),
        "검정발판": ("#2C3E50", "#85929E"),
        "연회색발판": ("#95A5A6", "#D5DBDB"),
        "진회색발판": ("#566573", "#ABB2B9"),
    }

    fig = plt.figure(figsize=(15, 8))
    fig.patch.set_facecolor("#1E1E1E")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    ax.set_facecolor("#252526")
    ax.view_init(elev=25, azim=-55)

    xs = [t.cx for t in tiles]
    ys = [t.cy for t in tiles]
    zs = [t.cz for t in tiles]

    pad_x = max(25.0, (max(xs) - min(xs)) * 0.12)
    pad_y = max(20.0, (max(ys) - min(ys)) * 0.15)
    pad_z = max(25.0, (max(zs) - min(zs)) * 0.1)

    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(zs) - pad_z, max(zs) + pad_z)
    ax.set_zlim(min(ys) - pad_y, max(ys) + pad_y)

    ax.set_xlabel("X", color="#D4D4D4")
    ax.set_ylabel("Z", color="#D4D4D4")
    ax.set_zlabel("Y", color="#D4D4D4")
    ax.tick_params(colors="#AAAAAA")

    for key in ["a_dn.jpg", "육판1.png", "육판2.png", "육판3.png", "육판4.png"]:
        if key in img_map and img_map[key].suffix.lower() in {".jpg", ".jpeg", ".png"}:
            try:
                arr = mpimg.imread(str(img_map[key]))
                rgb = arr[:, :, :3] if arr.ndim == 3 else np.stack([arr] * 3, axis=-1)
                if rgb.dtype != np.float32 and rgb.dtype != np.float64:
                    rgb = rgb.astype(np.float32) / 255.0
                sub = rgb[:: max(1, rgb.shape[0] // 20), :: max(1, rgb.shape[1] // 20), :]
                gx = np.linspace(min(xs) - pad_x, max(xs) + pad_x, sub.shape[1])
                gy = np.linspace(min(zs) - pad_z, max(zs) + pad_z, sub.shape[0])
                GX, GY = np.meshgrid(gx, gy)
                GZ = np.full_like(GX, min(ys) - pad_y * 0.7)
                ax.plot_surface(GX, GY, GZ, facecolors=sub, shade=False, alpha=0.3)
                break
            except Exception:
                pass

    # 성능과 가독성을 위해 타일이 매우 많을 경우 대표 샘플링 옵션 적용
    step = max(1, len(tiles) // 180)
    for t in tiles[::step]:
        fc, ec = color_by_floor.get(t.floor_type, ("#3498DB", "#85C1E9"))
        poly = Poly3DCollection(_box_faces(t), facecolors=fc, edgecolors=ec, linewidths=0.55, alpha=0.68)
        ax.add_collection3d(poly)

    ax.plot(xs, zs, [y + 1.0 for y in ys], color="#00FFCC", linewidth=1.8, label="Extracted Trajectory")
    ax.scatter([xs[0]], [zs[0]], [ys[0] + 1.0], color="#2ECC71", s=50, label="Start")
    ax.scatter([xs[-1]], [zs[-1]], [ys[-1] + 1.0], color="#E74C3C", s=60, label="End")

    ax.legend(facecolor="#1E1E1E", edgecolor="#3C3C3C", labelcolor="#E0E0E0")
    ax.set_title(
        f"blockhellreturns '땅-' 3D Reconstruction (Total: {len(tiles)}, Raw Coords: {sum(1 for t in tiles if t.has_raw_coords)})",
        color="#FFFFFF",
        fontsize=11,
    )

    plt.tight_layout()
    plt.savefig(save_png, dpi=160, facecolor=fig.get_facecolor())
    print(f"3D 이미지 저장 완료: {save_png}")
    plt.show()


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="실제 추출 좌표 기반 3D 맵 재구성 및 시각화")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--asset-dir", type=Path, default=default_dir)
    parser.add_argument("--json-out", type=Path, default=Path("tiles_3d_reconstructed.json"))
    parser.add_argument("--png-out", type=Path, default=Path("tiles_3d_reconstructed.png"))
    args = parser.parse_args()

    if not args.trv_file.exists():
        raise FileNotFoundError(f"파일이 없습니다: {args.trv_file}")

    tiles = build_tiles_from_trv(args.trv_file)
    img_map = scan_folder_images(args.asset_dir)

    args.json_out.write_text(
        json.dumps([asdict(t) for t in tiles], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    raw_cnt = sum(1 for t in tiles if t.has_raw_coords)
    print(f"총 타일 수: {len(tiles)} | 직접 좌표 추출된 타일 수: {raw_cnt}")
    for t in tiles[:15]:
        print(
            f"  #{t.index:03d} {t.land_id:<8} | {t.floor_type:<8} | raw={str(t.has_raw_coords):<5} | "
            f"pos=({t.cx}, {t.cy}, {t.cz}) | size=({t.dx}, {t.dy}, {t.dz})"
        )

    visualize_tiles_3d(tiles, img_map, args.png_out)


if __name__ == "__main__":
    main()