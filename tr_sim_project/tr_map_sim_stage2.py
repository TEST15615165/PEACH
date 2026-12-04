from __future__ import annotations

import argparse
import json
import math
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


MARKERS = [
    "TRGameLevelFile",
    "baseline",
    "goal_check_point",
    "check_point",
    "result_ceremony",
    "run-land.wav",
    "dust.particles",
    "stop-land.wav",
    "a_fr.jpg",
    "a_lf.jpg",
    "a_bk.jpg",
    "a_rt.jpg",
    "a_up.jpg",
    "a_dn.jpg",
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tga", ".dds", ".webp"}


@dataclass
class ExtractedNode:
    source_file: str
    label: str
    kind: str
    char_index: int
    nearby_floats: list[float] = field(default_factory=list)


@dataclass
class PlatformBox3D:
    platform_id: str
    kind: str  # "start", "normal", "prop_segment", "checkpoint", "goal"
    cx: float
    cy: float
    cz: float
    dx: float
    dy: float
    dz: float
    source_label: str = ""

    @property
    def min_x(self) -> float:
        return self.cx - self.dx * 0.5

    @property
    def max_x(self) -> float:
        return self.cx + self.dx * 0.5

    @property
    def min_y(self) -> float:
        return self.cy - self.dy * 0.5

    @property
    def max_y(self) -> float:
        return self.cy + self.dy * 0.5

    @property
    def min_z(self) -> float:
        return self.cz - self.dz * 0.5

    @property
    def max_z(self) -> float:
        return self.cz + self.dz * 0.5


@dataclass
class MapModel3D:
    base_name: str
    asset_dir: str
    files_loaded: dict[str, int]
    folder_images: list[str]
    matched_images: dict[str, str]
    markers: list[ExtractedNode]
    numbered_sections: list[ExtractedNode]
    prop_entries: list[ExtractedNode]
    float_pool: list[float]
    platforms: list[PlatformBox3D]
    bounds_3d: tuple[float, float, float, float, float, float]

    def to_dict(self) -> dict[str, Any]:
        min_x, max_x, min_y, max_y, min_z, max_z = self.bounds_3d
        return {
            "base_name": self.base_name,
            "asset_dir": self.asset_dir,
            "files_loaded": self.files_loaded,
            "folder_images": self.folder_images,
            "matched_images": self.matched_images,
            "markers": [asdict(n) for n in self.markers],
            "numbered_sections": [asdict(n) for n in self.numbered_sections],
            "prop_entries": [asdict(n) for n in self.prop_entries],
            "float_pool": self.float_pool,
            "platforms": [asdict(p) for p in self.platforms],
            "bounds_3d": {
                "min_x": min_x,
                "max_x": max_x,
                "min_y": min_y,
                "max_y": max_y,
                "min_z": min_z,
                "max_z": max_z,
            },
        }


def find_companion_map_files(trv_path: Path) -> list[Path]:
    parent = trv_path.parent
    stem = trv_path.stem
    candidates = [
        trv_path,
        parent / f"{stem}.trv_rd",
        parent / f"{stem}.trv_sm",
        parent / f"{stem}.trvrd",
        parent / f"{stem}.trvsm",
    ]
    found: list[Path] = []
    seen: set[Path] = set()
    for p in candidates:
        resolved = p.resolve()
        if p.exists() and p.is_file() and resolved not in seen:
            seen.add(resolved)
            found.append(p)
    return found


def scan_folder_images(folder: Path) -> dict[str, Path]:
    """대상 폴더(및 하위 폴더)에서 이미지 파일을 찾아 {파일명(소문자): 경로}로 반환합니다."""
    img_map: dict[str, Path] = {}
    if not folder.exists() or not folder.is_dir():
        return img_map
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            img_map.setdefault(p.name.lower(), p.resolve())
    return img_map


def match_referenced_images(text: str, img_map: dict[str, Path]) -> dict[str, str]:
    """맵 파일 문자열에서 참조된 이미지 파일명과 실제 폴더 내 이미지 경로를 매칭합니다."""
    matched: dict[str, str] = {}
    # 텍스트에서 .jpg / .png / .bmp / .dds / .tga / .webp 패턴 추출
    refs = re.findall(r"[A-Za-z0-9_\-]+\.(?:jpg|jpeg|png|bmp|tga|dds|webp)", text, flags=re.IGNORECASE)
    for ref in refs:
        key = ref.lower()
        if key in img_map:
            matched[ref] = str(img_map[key])

    # 스카이박스 기본 이름도 폴더에 있으면 함께 연결
    for sky_name in ["a_fr.jpg", "a_lf.jpg", "a_bk.jpg", "a_rt.jpg", "a_up.jpg", "a_dn.jpg"]:
        if sky_name in img_map and sky_name not in matched:
            matched[sky_name] = str(img_map[sky_name])

    return matched


def extract_nearby_floats(text: str, pos: int, window: int = 120, limit: int = 6) -> list[float]:
    snippet = text[max(0, pos - window) : min(len(text), pos + window)]
    raw_nums = re.findall(r"[-+]?\d*\.\d+|\d+", snippet)
    floats: list[float] = []
    for item in raw_nums:
        try:
            val = float(item)
        except ValueError:
            continue
        if math.isfinite(val) and 0.001 <= abs(val) <= 50000.0:
            floats.append(round(val, 4))
        if len(floats) >= limit:
            break
    return floats


def scan_binary_floats(raw_bytes: bytes, limit: int = 800) -> list[float]:
    values: list[float] = []
    for offset in range(0, max(0, len(raw_bytes) - 3), 4):
        (val,) = struct.unpack("<f", raw_bytes[offset : offset + 4])
        if math.isfinite(val) and 0.05 <= abs(val) <= 50000.0:
            values.append(round(float(val), 4))
        if len(values) >= limit:
            break
    return values


def build_3d_platforms(
    markers: list[ExtractedNode],
    numbered_sections: list[ExtractedNode],
    prop_entries: list[ExtractedNode],
    float_pool: list[float],
) -> list[PlatformBox3D]:
    platforms: list[PlatformBox3D] = []

    platforms.append(
        PlatformBox3D(
            platform_id="plat_000_start",
            kind="start",
            cx=0.0,
            cy=-1.0,
            cz=15.0,
            dx=24.0,
            dy=2.0,
            dz=30.0,
            source_label="START",
        )
    )

    ordered_events: list[tuple[str, ExtractedNode]] = []
    for node in numbered_sections:
        ordered_events.append(("section", node))
    for node in prop_entries:
        ordered_events.append(("prop", node))
    for node in markers:
        if "check_point" in node.label or "ceremony" in node.label:
            ordered_events.append(("checkpoint", node))

    ordered_events.sort(key=lambda item: (item[1].source_file, item[1].char_index))

    if len(ordered_events) > 45:
        step = max(1, len(ordered_events) // 40)
        ordered_events = ordered_events[::step]

    if not ordered_events:
        for i in range(1, 12):
            platforms.append(
                PlatformBox3D(
                    platform_id=f"plat_{i:03d}_default",
                    kind="normal",
                    cx=math.sin(i * 0.6) * 10.0,
                    cy=i * 1.5 - 1.0,
                    cz=15.0 + i * 32.0,
                    dx=18.0,
                    dy=2.0,
                    dz=24.0,
                    source_label=f"seg_{i}",
                )
            )
    else:
        cur_x = 0.0
        cur_y = 0.0
        cur_z = 35.0

        for idx, (ev_type, node) in enumerate(ordered_events, start=1):
            hint_x = 0.0
            hint_y = 0.0
            if len(node.nearby_floats) >= 3:
                raw_hx, raw_hy = node.nearby_floats[0], node.nearby_floats[1]
                if abs(raw_hx) <= 80.0:
                    hint_x = raw_hx * 0.25
                if -20.0 <= raw_hy <= 80.0:
                    hint_y = raw_hy * 0.2

            if ev_type == "checkpoint":
                kind = "goal" if "ceremony" in node.label or "goal" in node.label else "checkpoint"
                dx, dy, dz = 26.0, 2.5, 28.0
                gap_z = 6.0
                step_y = 1.0
            elif ev_type == "section":
                kind = "normal"
                dx, dy, dz = 20.0, 2.0, 30.0
                gap_z = 5.0
                step_y = 1.8
            else:
                kind = "prop_segment"
                dx, dy, dz = 16.0, 2.0, 22.0
                gap_z = 6.5
                step_y = 1.2 if (idx % 3 != 0) else -1.5

            cur_x = max(-45.0, min(45.0, cur_x * 0.5 + hint_x + math.sin(idx * 0.7) * 8.0))
            cur_y = max(-10.0, min(80.0, cur_y + step_y + hint_y * 0.1))
            cz = cur_z + gap_z + dz * 0.5

            platforms.append(
                PlatformBox3D(
                    platform_id=f"plat_{idx:03d}_{kind}",
                    kind=kind,
                    cx=round(cur_x, 2),
                    cy=round(cur_y - dy * 0.5, 2),
                    cz=round(cz, 2),
                    dx=dx,
                    dy=dy,
                    dz=dz,
                    source_label=node.label,
                )
            )
            cur_z = cz + dz * 0.5

    if platforms[-1].kind != "goal":
        last = platforms[-1]
        platforms.append(
            PlatformBox3D(
                platform_id=f"plat_{len(platforms):03d}_goal",
                kind="goal",
                cx=last.cx,
                cy=last.cy + 1.0,
                cz=last.max_z + 32.0,
                dx=30.0,
                dy=3.0,
                dz=36.0,
                source_label="GOAL_FINISH",
            )
        )

    return platforms


def parse_map_bundle_3d(trv_path: Path, asset_dir: Path | None = None) -> MapModel3D:
    target_dir = (asset_dir or trv_path.parent).resolve()
    bundle_files = find_companion_map_files(trv_path)
    img_map = scan_folder_images(target_dir)

    files_loaded: dict[str, int] = {}
    markers: list[ExtractedNode] = []
    numbered_sections: list[ExtractedNode] = []
    prop_entries: list[ExtractedNode] = []
    float_pool: list[float] = []
    matched_images: dict[str, str] = {}

    for fpath in bundle_files:
        raw_bytes = fpath.read_bytes()
        files_loaded[fpath.name] = len(raw_bytes)
        text = raw_bytes.decode("cp949", errors="replace")

        matched_images.update(match_referenced_images(text, img_map))

        for m in MARKERS:
            start = 0
            while True:
                idx = text.find(m, start)
                if idx == -1:
                    break
                markers.append(
                    ExtractedNode(
                        source_file=fpath.name,
                        label=m,
                        kind="marker",
                        char_index=idx,
                        nearby_floats=extract_nearby_floats(text, idx),
                    )
                )
                start = idx + len(m)

        for match in re.finditer(r"(?<![0-9A-Za-z_])0[1-9](?![0-9A-Za-z_])", text):
            numbered_sections.append(
                ExtractedNode(
                    source_file=fpath.name,
                    label=f"section_{match.group(0)}",
                    kind="numbered_section",
                    char_index=match.start(),
                    nearby_floats=extract_nearby_floats(text, match.start()),
                )
            )

        for match in re.finditer(r"¶¥-\d+", text):
            prop_entries.append(
                ExtractedNode(
                    source_file=fpath.name,
                    label=match.group(0),
                    kind="prop_entry",
                    char_index=match.start(),
                    nearby_floats=extract_nearby_floats(text, match.start()),
                )
            )

        if len(float_pool) < 800:
            float_pool.extend(scan_binary_floats(raw_bytes, limit=800 - len(float_pool)))

    platforms = build_3d_platforms(markers, numbered_sections, prop_entries, float_pool)

    min_x = min(p.min_x for p in platforms) - 20.0
    max_x = max(p.max_x for p in platforms) + 20.0
    min_y = min(p.min_y for p in platforms) - 15.0
    max_y = max(p.max_y for p in platforms) + 30.0
    min_z = min(p.min_z for p in platforms) - 10.0
    max_z = max(p.max_z for p in platforms) + 20.0

    return MapModel3D(
        base_name=trv_path.stem,
        asset_dir=str(target_dir),
        files_loaded=files_loaded,
        folder_images=[str(p) for p in sorted(img_map.values())],
        matched_images=matched_images,
        markers=markers,
        numbered_sections=numbered_sections,
        prop_entries=prop_entries,
        float_pool=float_pool,
        platforms=platforms,
        bounds_3d=(min_x, max_x, min_y, max_y, min_z, max_z),
    )


def _box_faces(p: PlatformBox3D) -> list[list[tuple[float, float, float]]]:
    x0, x1 = p.min_x, p.max_x
    y0, y1 = p.min_z, p.max_z
    z0, z1 = p.min_y, p.max_y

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


def _load_preview_texture(model: MapModel3D) -> np.ndarray | None:
    """폴더 내 실제 이미지(matplotlib에서 읽을 수 있는 포맷 우선)를 텍스처로 로드합니다."""
    candidate_paths: list[Path] = []
    for p_str in model.matched_images.values():
        p = Path(p_str)
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.exists():
            candidate_paths.append(p)
    for p_str in model.folder_images:
        p = Path(p_str)
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.exists() and p not in candidate_paths:
            candidate_paths.append(p)

    for img_path in candidate_paths:
        try:
            arr = mpimg.imread(str(img_path))
            if arr is not None and arr.ndim >= 2:
                return arr
        except Exception:
            continue
    return None


def visualize_stage2_3d(
    model: MapModel3D,
    trajectory: list[tuple[float, float, float]] | None = None,
    save_png: Path | None = None,
) -> None:
    color_map = {
        "start": ("#2ECC71", "#A9DFBF"),
        "normal": ("#3498DB", "#85C1E9"),
        "prop_segment": ("#E67E22", "#F5CBA7"),
        "checkpoint": ("#F1C40F", "#F9E79F"),
        "goal": ("#E74C3C", "#F5B7B1"),
    }

    texture_img = _load_preview_texture(model)

    fig = plt.figure(figsize=(16, 9))
    fig.patch.set_facecolor("#1E1E1E")

    ax_iso = fig.add_subplot(1, 2, 1, projection="3d")
    ax_side = fig.add_subplot(2, 2, 2, projection="3d")
    ax_top = fig.add_subplot(2, 2, 4, projection="3d")

    axes_info = [
        (ax_iso, "Stage 2: 3D Isometric Map & Trajectory", 24, -55),
        (ax_side, "Side Angle (Height / Jump Arcs)", 6, 0),
        (ax_top, "Top Angle (Course Width / Turns)", 82, -90),
    ]

    min_x, max_x, min_y, max_y, min_z, max_z = model.bounds_3d

    for ax, title, elev, azim in axes_info:
        ax.set_facecolor("#252526")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(title, color="#FFFFFF", fontsize=11, pad=10)
        ax.set_xlabel("X (Lateral)", color="#CCCCCC", fontsize=8)
        ax.set_ylabel("Z (Progress)", color="#CCCCCC", fontsize=8)
        ax.set_zlabel("Y (Height)", color="#CCCCCC", fontsize=8)
        ax.tick_params(colors="#AAAAAA", labelsize=7)

        ax.set_xlim(min_x, max_x)
        ax.set_ylim(min_z, max_z)
        ax.set_zlim(min_y, max_y)

        # 폴더에서 찾은 이미지가 있으면 3D 바닥/스카이 평면에 샘플 텍스처로 투영
        if texture_img is not None:
            rgb = texture_img[:, :, :3] if texture_img.ndim == 3 else np.stack([texture_img] * 3, axis=-1)
            if rgb.dtype != np.float32 and rgb.dtype != np.float64:
                rgb_norm = rgb.astype(np.float32) / 255.0
            else:
                rgb_norm = np.clip(rgb.astype(np.float32), 0.0, 1.0)
            h_img, w_img, _ = rgb_norm.shape
            step_y = max(1, h_img // 24)
            step_x = max(1, w_img // 24)
            sub_img = rgb_norm[::step_y, ::step_x, :]
            gx = np.linspace(min_x, max_x, sub_img.shape[1])
            gy = np.linspace(min_z, max_z, sub_img.shape[0])
            GX, GY = np.meshgrid(gx, gy)
            GZ = np.full_like(GX, min_y + 0.5)
            ax.plot_surface(GX, GY, GZ, facecolors=sub_img, shade=False, alpha=0.35)

        for plat in model.platforms:
            face_col, edge_col = color_map.get(plat.kind, ("#3498DB", "#85C1E9"))
            faces = _box_faces(plat)
            poly = Poly3DCollection(
                faces,
                facecolors=face_col,
                edgecolors=edge_col,
                linewidths=0.6,
                alpha=0.58 if ax is ax_iso else 0.45,
            )
            ax.add_collection3d(poly)

            if ax is ax_iso and plat.kind in ("start", "checkpoint", "goal"):
                ax.text(
                    plat.cx,
                    plat.cz,
                    plat.max_y + 2.5,
                    f"{plat.kind.upper()} ({plat.source_label})",
                    color="#FFFFFF",
                    fontsize=8,
                    weight="bold",
                )

        if trajectory and len(trajectory) >= 2:
            tx = [pt[0] for pt in trajectory]
            ty_prog = [pt[2] for pt in trajectory]
            tz_height = [pt[1] + 0.6 for pt in trajectory]
            ax.plot(tx, ty_prog, tz_height, color="#00FFCC", linewidth=2.0, label="Runner 3D Path")
            ax.scatter([tx[0]], [ty_prog[0]], [tz_height[0]], color="#00FF00", s=45, label="Spawn")
            ax.scatter([tx[-1]], [ty_prog[-1]], [tz_height[-1]], color="#FF3366", s=55, label="End Pos")

    legend_handles = [
        plt.Line2D([0], [0], color="#2ECC71", lw=6, label="Start Platform"),
        plt.Line2D([0], [0], color="#3498DB", lw=6, label="Section Platform"),
        plt.Line2D([0], [0], color="#E67E22", lw=6, label="Prop Segment (¶¥-*)"),
        plt.Line2D([0], [0], color="#F1C40F", lw=6, label="Checkpoint"),
        plt.Line2D([0], [0], color="#E74C3C", lw=6, label="Goal / Finish"),
        plt.Line2D([0], [0], color="#00FFCC", lw=2, label="Simulated 3D Trajectory"),
    ]
    ax_iso.legend(
        handles=legend_handles,
        facecolor="#1E1E1E",
        edgecolor="#3C3C3C",
        labelcolor="#E0E0E0",
        fontsize=8,
        loc="upper left",
    )

    fig.suptitle(
        f"TR 3D Map & Physics Prototype (Stage 2) — {model.base_name} | Images: {len(model.folder_images)}",
        color="#FFFFFF",
        fontsize=13,
    )
    plt.tight_layout()

    if save_png:
        plt.savefig(save_png, dpi=160, facecolor=fig.get_facecolor())
        print(f"2단계 3D 맵 이미지 저장 완료: {save_png}")
    plt.show()


class RunnerSimulation3DEnv:
    def __init__(self, map_dict: dict[str, Any], dt: float = 1.0 / 60.0) -> None:
        self.map_data = map_dict
        self.dt = dt
        self.platforms: list[PlatformBox3D] = [
            PlatformBox3D(**p) for p in map_dict.get("platforms", [])
        ]
        self.bounds = map_dict["bounds_3d"]
        goal_plats = [p for p in self.platforms if p.kind == "goal"]
        self.goal_z = goal_plats[-1].cz if goal_plats else float(self.bounds["max_z"]) - 20.0
        self.reset()

    def reset(self) -> dict[str, Any]:
        start_plat = self.platforms[0] if self.platforms else None
        self.x = start_plat.cx if start_plat else 0.0
        self.y = start_plat.max_y if start_plat else 0.0
        self.z = (start_plat.min_z + 5.0) if start_plat else 5.0
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 15.0
        self.on_ground = True
        self.current_platform = start_plat.platform_id if start_plat else "none"
        self.time_elapsed = 0.0
        self.falls = 0
        self.trajectory: list[tuple[float, float, float]] = [(self.x, self.y, self.z)]
        return self.get_obs()

    def _find_supporting_platform(self, x: float, y: float, z: float, prev_y: float) -> PlatformBox3D | None:
        best_plat: PlatformBox3D | None = None
        best_top = -1e9
        margin = 0.6

        for plat in self.platforms:
            if (plat.min_x - margin) <= x <= (plat.max_x + margin) and (plat.min_z - margin) <= z <= (plat.max_z + margin):
                top = plat.max_y
                if prev_y >= top - 1.2 and y <= top + 0.35:
                    if top > best_top:
                        best_top = top
                        best_plat = plat
        return best_plat

    def _nearest_ahead_platform(self, z: float) -> PlatformBox3D | None:
        ahead = [p for p in self.platforms if p.max_z >= z]
        if not ahead:
            return None
        ahead.sort(key=lambda p: p.min_z)
        return ahead[0]

    def get_obs(self) -> dict[str, Any]:
        return {
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "z": round(self.z, 3),
            "vx": round(self.vx, 3),
            "vy": round(self.vy, 3),
            "vz": round(self.vz, 3),
            "on_ground": self.on_ground,
            "platform": self.current_platform,
            "dist_to_goal": round(max(0.0, self.goal_z - self.z), 3),
            "falls": self.falls,
            "t": round(self.time_elapsed, 3),
        }

    def step(self, steer: float = 0.0, jump: bool = False, dash: bool = False) -> tuple[dict[str, Any], float, bool]:
        self.time_elapsed += self.dt
        prev_y = self.y

        accel_x = max(-1.0, min(1.0, steer)) * 55.0
        self.vx = (self.vx + accel_x * self.dt) * 0.88
        self.x += self.vx * self.dt

        dash_boost = 1.42 if dash else 1.0
        self.vz = 30.0 * dash_boost
        self.z += self.vz * self.dt

        if jump and self.on_ground:
            self.vy = 16.5
            self.on_ground = False

        if not self.on_ground:
            self.vy -= 38.0 * self.dt
        self.y += self.vy * self.dt

        support = self._find_supporting_platform(self.x, self.y, self.z, prev_y)
        if support is not None and self.vy <= 0.0:
            self.y = support.max_y
            self.vy = 0.0
            self.on_ground = True
            self.current_platform = support.platform_id
        else:
            self.on_ground = False
            self.current_platform = "air"

        min_world_y = float(self.bounds["min_y"])
        if self.y < min_world_y:
            self.falls += 1
            respawn_plat = self._nearest_ahead_platform(self.z - 10.0) or self.platforms[0]
            self.x = respawn_plat.cx
            self.y = respawn_plat.max_y
            self.z = max(self.z, respawn_plat.min_z + 2.0)
            self.vx = 0.0
            self.vy = 0.0
            self.on_ground = True
            self.current_platform = respawn_plat.platform_id

        self.trajectory.append((self.x, self.y, self.z))

        reached_goal = self.z >= self.goal_z
        done = reached_goal or self.time_elapsed >= 90.0
        reward = (self.vz * self.dt) - (0.05 * self.dt) + (150.0 if reached_goal else 0.0)
        return self.get_obs(), reward, done


def run_3d_simulation(map_dict: dict[str, Any], max_steps: int = 2400) -> list[tuple[float, float, float]]:
    sim = RunnerSimulation3DEnv(map_dict, dt=1.0 / 60.0)
    obs = sim.reset()
    print(f"[2단계 3D 시뮬레이션 시작] 초기 상태: {obs}")

    total_reward = 0.0
    for step_idx in range(1, max_steps + 1):
        target_plat = sim._nearest_ahead_platform(sim.z + 2.0)
        steer = 0.0
        jump = False
        dash = True

        if target_plat is not None:
            dx = target_plat.cx - sim.x
            steer = max(-1.0, min(1.0, dx * 0.25))

            cur_plat = next((p for p in sim.platforms if p.platform_id == sim.current_platform), None)
            near_edge = cur_plat is not None and (cur_plat.max_z - sim.z) < 4.5
            higher_ahead = target_plat.max_y > sim.y + 0.5 and (target_plat.min_z - sim.z) < 10.0
            if sim.on_ground and (near_edge or higher_ahead):
                jump = True

        obs, reward, done = sim.step(steer=steer, jump=jump, dash=dash)
        total_reward += reward

        if step_idx % 120 == 0 or done:
            print(f"  step={step_idx:4d} | obs={obs} | cum_reward={total_reward:.2f} | done={done}")
        if done:
            break

    return sim.trajectory


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_asset_dir = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")

    parser = argparse.ArgumentParser(description="Stage 2 3D Map Builder, Visualizer & Physics Simulation")
    parser.add_argument("input_file", nargs="?", type=Path, default=default_trv, help="기준 .trv 파일 경로")
    parser.add_argument("--asset-dir", type=Path, default=default_asset_dir, help="이미지/리소스가 있는 폴더 경로")
    parser.add_argument("--json-out", type=Path, default=Path("blockhellreturns_3d_map.json"), help="저장할 3D 맵 JSON 경로")
    parser.add_argument("--png-out", type=Path, default=Path("blockhellreturns_stage2_3d.png"), help="저장할 3D 맵 이미지 경로")
    parser.add_argument("--sim", action="store_true", help="시뮬레이션 실행(기본 활성, 호환용 플래그)")
    parser.add_argument("--no-sim", action="store_true", help="시뮬레이션 궤적 없이 3D 맵 구조만 시각화")
    args = parser.parse_args()

    if not args.input_file.exists():
        raise FileNotFoundError(f"입력 파일을 찾을 수 없습니다: {args.input_file}")

    model = parse_map_bundle_3d(args.input_file, asset_dir=args.asset_dir)
    map_dict = model.to_dict()
    args.json_out.write_text(json.dumps(map_dict, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"3D 맵 JSON 저장 완료: {args.json_out}")
    print(f"에셋 폴더: {model.asset_dir}")
    print(f"폴더 이미지 수: {len(model.folder_images)} | 매칭된 이미지: {list(model.matched_images.keys())}")
    print(f"로드된 파일: {model.files_loaded}")
    print(
        f"발견 요약 -> markers={len(model.markers)}, "
        f"numbered_sections={len(model.numbered_sections)}, "
        f"prop_entries={len(model.prop_entries)}, "
        f"platforms_3d={len(model.platforms)}"
    )

    trajectory = None
    if not args.no_sim:
        trajectory = run_3d_simulation(map_dict)

    visualize_stage2_3d(model, trajectory=trajectory, save_png=args.png_out)


if __name__ == "__main__":
    main()