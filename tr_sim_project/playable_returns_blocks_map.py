from __future__ import annotations

import argparse
import json
import math
import re
import time
import tkinter as tk
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    from PIL import Image, ImageTk

    HAS_PIL = True
except Exception:
    HAS_PIL = False


CHUNK_SIZE = 10
SPEED_SCALE = 0.25
PLAYER_SPEED_MULTIPLIER = 4.0
BLOCK_SIZE_SCALE = 0.25
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".webp", ".gif"}
RETURNS_MAP_DIR = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns")


@dataclass
class DataMapBlock:
    index: int
    chunk_id: int
    source_tag: str
    floor_type: str
    asset_name: str
    byte_offset: int
    raw_x: float
    raw_y: float
    raw_z: float
    x: float
    y: float
    z: float
    half_w: float
    half_d: float
    thickness: float
    is_dynamic: bool
    blink_enabled: bool
    period_sec: float
    phase_rad: float
    move_x: float
    move_y: float
    move_z: float
    fill_color: str
    top_color: str
    outline_color: str


def load_returns_map_file(map_dir: Path) -> Path:
    if not map_dir.exists() or not map_dir.is_dir():
        raise FileNotFoundError(f"리턴즈 맵 폴더를 찾을 수 없습니다: {map_dir}")

    preferred = map_dir / "blockhellreturns.trv"
    if preferred.exists() and preferred.is_file():
        return preferred.resolve()

    trv_files = sorted(map_dir.rglob("*.trv"), key=lambda p: p.name.lower())
    if not trv_files:
        raise FileNotFoundError(f"리턴즈 맵(.trv) 파일이 없습니다: {map_dir}")
    return trv_files[0].resolve()


def scan_returns_assets(folder: Path) -> dict[str, Path]:
    assets: dict[str, Path] = {}
    if not folder.exists() or not folder.is_dir():
        return assets
    for p in sorted(folder.rglob("*"), key=lambda item: str(item).lower()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            assets.setdefault(p.name.lower(), p.resolve())
            assets.setdefault(p.stem.lower(), p.resolve())
    return assets


def choose_asset_for_floor(floor_type: str, idx: int, assets: dict[str, Path]) -> str:
    if not assets:
        return ""

    unique_keys = list(dict.fromkeys(assets.keys()))
    keywords_by_type: dict[str, list[str]] = {
        "흰발판": ["white", "흰", "1", "tile", "block", "floor", "panel"],
        "연회색발판": ["lgray", "light", "연회색", "회색", "2", "tile", "block"],
        "진회색발판": ["dgray", "dark", "진회색", "회색", "3", "tile", "block"],
        "검정발판": ["black", "검정", "4", "tile", "block", "floor"],
        "일반발판": ["tile", "block", "floor", "panel", "육판", "판"],
    }

    matched: list[str] = []
    for kw in keywords_by_type.get(floor_type, []):
        for k in unique_keys:
            if kw in k and k not in matched:
                matched.append(k)

    for k in unique_keys:
        if k not in matched:
            matched.append(k)

    return matched[idx % len(matched)]


def extract_data_driven_blocks(
    trv_path: Path,
    assets: dict[str, Path],
) -> tuple[list[DataMapBlock], bool]:
    data = trv_path.read_bytes()
    size = len(data)
    text = data.decode("cp949", errors="replace")
    ratio = size / max(1, len(text))

    land_meta: list[tuple[int, str, str]] = []
    for m in re.finditer(r"땅-(\d+)", text):
        land_id = f"땅-{m.group(1)}"
        after = text[m.end() : min(len(text), m.end() + 28)]
        ftype = "일반발판"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after:
                ftype = cand
                break
        approx_off = int(m.start() * ratio)
        land_meta.append((approx_off, land_id, ftype))

    usable_len = (size // 4) * 4
    f32_arr = np.frombuffer(memoryview(data)[:usable_len], dtype="<f4")
    finite_mask = np.isfinite(f32_arr) & (np.abs(f32_arr) < 1e7)

    raw_records: list[tuple[int, float, float, float, float]] = []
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
            v0 = float(f32_arr[i])
            flg = float(f32_arr[i + 2]) if finite_mask[i + 2] else 0.0
            ax_a = float(f32_arr[i + 3])
            ax_b = float(f32_arr[i + 4])
            if 1000.0 < abs(ax_a) < 200000.0:
                raw_records.append((i * 4, v0, ax_b, ax_a, flg))
                i += 5
                continue
        i += 1

    if not raw_records:
        return [], False

    base_ry = raw_records[0][2]
    base_rz = raw_records[0][3]
    base_y_val = base_ry * 0.25

    rz_vals = [r[3] for r in raw_records]
    z_sign = 1.0 if (rz_vals[-1] - rz_vals[0]) >= 0.0 else -1.0
    coord_scale = 0.25

    ordered_records: list[tuple[int, float, float, float, float]] = sorted(
        raw_records,
        key=lambda r: (r[3] - base_rz) * z_sign,
    )

    palette: dict[str, tuple[str, str, str]] = {
        "흰발판": ("#94A3B8", "#F8FAFC", "#E2E8F0"),
        "연회색발판": ("#64748B", "#CBD5E1", "#F1F5F9"),
        "진회색발판": ("#334155", "#64748B", "#94A3B8"),
        "검정발판": ("#1E293B", "#475569", "#F59E0B"),
        "일반발판": ("#475569", "#94A3B8", "#CBD5E1"),
    }

    z_positions: list[float] = []
    running_z = 0.0
    for idx, (_, _, _, rz, _) in enumerate(ordered_records):
        if idx == 0:
            running_z = 0.0
        else:
            prev_rz = ordered_records[idx - 1][3]
            raw_step = abs(rz - prev_rz) * coord_scale
            step_z = max(2.2, min(8.0, raw_step)) if raw_step > 0.05 else 3.2
            running_z += step_z
        z_positions.append(running_z)

    blocks: list[DataMapBlock] = []
    for idx, (off, rx, ry, rz, flg) in enumerate(ordered_records):
        if idx < len(land_meta):
            _, land_id, ftype = land_meta[idx]
            tag = f"{land_id}({ftype})"
        else:
            ftype = "검정발판" if abs(flg - 1.0) < 1e-3 else "흰발판"
            tag = f"DATA_{idx:03d}({ftype})"

        dx = 0.0
        dy = max(-2.0, min(2.0, (ry * coord_scale - base_y_val) * 0.05))
        dz = z_positions[idx]

        half_w = 3.2 * BLOCK_SIZE_SCALE
        half_d = 3.2 * BLOCK_SIZE_SCALE
        thickness = 0.75 * BLOCK_SIZE_SCALE

        is_dyn = (abs(flg - 1.0) < 1e-3) or ("검정" in ftype) or (idx % 6 == 0)
        is_blink = ("검정" in ftype) or (idx % 12 == 0)

        fill_c, top_c, out_c = palette.get(ftype, ("#475569", "#94A3B8", "#CBD5E1"))
        if is_dyn and not is_blink:
            top_c = "#38BDF8"
            out_c = "#BAE6FD"
        elif is_blink:
            out_c = "#F59E0B"

        asset_name = choose_asset_for_floor(ftype, idx, assets)
        period = 2.4 + (idx % 4) * 0.6
        phase = (idx * 0.8) % (2.0 * math.pi)

        move_x = 0.6 * BLOCK_SIZE_SCALE if is_dyn else 0.0
        move_y = 0.5 * BLOCK_SIZE_SCALE if is_dyn else 0.0
        move_z = 0.4 * BLOCK_SIZE_SCALE if is_dyn else 0.0

        blocks.append(
            DataMapBlock(
                index=idx,
                chunk_id=idx // CHUNK_SIZE,
                source_tag=tag,
                floor_type=ftype,
                asset_name=asset_name,
                byte_offset=int(off),
                raw_x=round(rx, 4),
                raw_y=round(ry, 4),
                raw_z=round(rz, 4),
                x=round(float(dx), 3),
                y=round(float(dy), 3),
                z=round(float(dz), 3),
                half_w=round(float(half_w), 4),
                half_d=round(float(half_d), 4),
                thickness=round(float(thickness), 4),
                is_dynamic=is_dyn,
                blink_enabled=is_blink,
                period_sec=round(period, 2),
                phase_rad=round(phase, 3),
                move_x=round(float(move_x), 4),
                move_y=round(float(move_y), 4),
                move_z=round(float(move_z), 4),
                fill_color=fill_c,
                top_color=top_c,
                outline_color=out_c,
            )
        )

    return blocks, True


def eval_block_6dof_and_blink(block: DataMapBlock, sim_t: float) -> tuple[float, float, float, bool]:
    if not block.is_dynamic:
        return block.x, block.y, block.z, True

    omega = (2.0 * math.pi) / max(0.4, block.period_sec)
    ang = omega * sim_t + block.phase_rad

    cur_x = block.x + block.move_x * math.sin(ang)
    cur_y = block.y + block.move_y * math.sin(ang * 1.25 + 0.5)
    cur_z = block.z + block.move_z * math.cos(ang)

    if block.blink_enabled:
        blink_sig = math.sin(omega * 1.2 * sim_t + block.phase_rad)
        visible = blink_sig >= -0.25
    else:
        visible = True

    return cur_x, cur_y, cur_z, visible


class Returns3DMapPlayer:
    def __init__(
        self,
        root: tk.Tk,
        blocks: list[DataMapBlock],
        assets: dict[str, Path],
        has_data: bool,
        chunk_radius: int = 2,
        source_label: str = "",
    ) -> None:
        self.root = root
        self.blocks = blocks
        self.assets = assets
        self.has_data = has_data
        self.source_label = source_label
        self.chunk_radius = max(1, chunk_radius)

        self.width = 1280
        self.height = 780
        title_suffix = f" - {source_label}" if source_label else ""
        self.root.title(f"리턴즈 3D 맵 플레이어{title_suffix}")
        self.root.configure(bg="#1E1E1E")

        self.canvas = tk.Canvas(
            root,
            width=self.width,
            height=self.height,
            bg="#0F172A",
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self._pil_cache: dict[str, Any] = {}
        self._raw_tk_cache: dict[str, tk.PhotoImage] = {}
        self._tk_cache: dict[tuple[str, int, int], Any] = {}
        self._load_image_assets()

        self.chunk_map: dict[int, list[DataMapBlock]] = {}
        for b in self.blocks:
            self.chunk_map.setdefault(b.chunk_id, []).append(b)

        self.player_move_speed = 150.0 * PLAYER_SPEED_MULTIPLIER
        self.player_radius_world = 3.2 * BLOCK_SIZE_SCALE

        if self.blocks:
            start_b = self.blocks[0]
            end_b = self.blocks[-1]
            self.px = start_b.x
            self.py = start_b.y + start_b.thickness * 0.5 + 0.15
            self.pz = start_b.z
            self.goal_z = end_b.z
        else:
            self.px = 0.0
            self.py = 0.0
            self.pz = 0.0
            self.goal_z = 0.0

        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.on_ground = True
        self.jumps_used = 0
        self.max_jumps = 2
        self.cleared = False

        self.cam_dist_back = 10.5
        self.cam_height_offset = 4.6
        self.cam_look_ahead_z = 22.0

        self.safe_x = self.px
        self.safe_y = self.py
        self.safe_z = self.pz

        self.pressed_keys: set[str] = set()
        self.last_frame_time = time.perf_counter()
        self.sim_time = 0.0
        self.run_elapsed = 0.0
        self.fps = 60.0

        self.root.bind("<KeyPress>", self._on_key_down)
        self.root.bind("<KeyRelease>", self._on_key_up)
        self.canvas.bind("<Button-1>", lambda _e: self.canvas.focus_set())
        self.canvas.focus_set()

        self._loop()

    def _load_image_assets(self) -> None:
        unique_paths = list(dict.fromkeys(self.assets.values()))
        for p in unique_paths:
            key = p.name.lower()
            stem_key = p.stem.lower()
            if HAS_PIL:
                try:
                    img = Image.open(p).convert("RGBA")
                    self._pil_cache[key] = img
                    self._pil_cache[stem_key] = img
                    continue
                except Exception:
                    pass
            try:
                raw = tk.PhotoImage(file=str(p))
                self._raw_tk_cache[key] = raw
                self._raw_tk_cache[stem_key] = raw
            except Exception:
                pass

    def _resolve_asset_key(self, asset_name: str, fallback_idx: int) -> str:
        key = (asset_name or "").lower()
        if key in self._pil_cache or key in self._raw_tk_cache:
            return key
        available = list(dict.fromkeys(list(self._pil_cache.keys()) + list(self._raw_tk_cache.keys())))
        if available:
            return available[fallback_idx % len(available)]
        return ""

    def _get_resized_texture(self, asset_name: str, w_px: int, h_px: int, fallback_idx: int = 0) -> Any:
        key_name = self._resolve_asset_key(asset_name, fallback_idx)
        if not key_name:
            return None

        w_clamped = max(14, min(420, int(round(w_px / 4.0) * 4)))
        h_clamped = max(12, min(260, int(round(h_px / 4.0) * 4)))

        if key_name in self._pil_cache:
            cache_key = (key_name, w_clamped, h_clamped)
            if cache_key not in self._tk_cache:
                if len(self._tk_cache) > 600:
                    self._tk_cache.clear()
                resized = self._pil_cache[key_name].resize(
                    (w_clamped, h_clamped),
                    Image.Resampling.BILINEAR,
                )
                self._tk_cache[cache_key] = ImageTk.PhotoImage(resized)
            return self._tk_cache[cache_key]

        raw_img = self._raw_tk_cache.get(key_name)
        if raw_img is None:
            return None
        cache_key = (key_name, w_clamped, h_clamped)
        if cache_key not in self._tk_cache:
            if len(self._tk_cache) > 600:
                self._tk_cache.clear()
            img_w = max(1, raw_img.width())
            img_h = max(1, raw_img.height())
            zx = max(1, round(w_clamped / img_w))
            zy = max(1, round(h_clamped / img_h))
            sx = max(1, round(img_w / w_clamped))
            sy = max(1, round(img_h / h_clamped))
            scaled = raw_img.zoom(zx, zy).subsample(sx, sy)
            self._tk_cache[cache_key] = scaled
        return self._tk_cache[cache_key]

    def _on_key_down(self, event: tk.Event) -> None:
        k = (event.keysym or "").lower()
        if k == "r":
            self._respawn_safe()
            return
        if k == "space" and k not in self.pressed_keys:
            self._try_jump()
        self.pressed_keys.add(k)

    def _on_key_up(self, event: tk.Event) -> None:
        k = (event.keysym or "").lower()
        self.pressed_keys.discard(k)

    def _try_jump(self) -> None:
        if self.on_ground or self.jumps_used < self.max_jumps:
            self.vy = 18.0 * PLAYER_SPEED_MULTIPLIER
            self.on_ground = False
            self.jumps_used += 1

    def _respawn_safe(self) -> None:
        self.px = self.safe_x
        self.py = self.safe_y + 0.6
        self.pz = self.safe_z
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.on_ground = False
        self.jumps_used = 0
        self.cleared = False

    def _current_player_chunk(self) -> int:
        if not self.blocks:
            return 0
        best_b = min(
            self.blocks,
            key=lambda b: (b.x - self.px) ** 2 + (b.y - self.py) ** 2 + (b.z - self.pz) ** 2,
        )
        return best_b.chunk_id

    def _get_loaded_blocks(self) -> list[DataMapBlock]:
        if not self.blocks:
            return []
        cur_chunk = self._current_player_chunk()
        loaded: list[DataMapBlock] = []
        for cid in range(cur_chunk - self.chunk_radius, cur_chunk + self.chunk_radius + 1):
            if cid in self.chunk_map:
                loaded.extend(self.chunk_map[cid])
        return loaded

    def _project_3d_front(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        cam_x = self.px * 0.5
        cam_y = self.py + self.cam_height_offset
        cam_z = self.pz - self.cam_dist_back

        target_x = self.px * 0.5
        target_y = self.py - 0.8
        target_z = self.pz + self.cam_look_ahead_z

        fx = target_x - cam_x
        fy = target_y - cam_y
        fz = target_z - cam_z
        f_len = max(1e-6, math.sqrt(fx * fx + fy * fy + fz * fz))
        fx /= f_len
        fy /= f_len
        fz /= f_len

        rx = fy * 0.0 - fz * 1.0
        ry = fz * 0.0 - fx * 0.0
        rz = fx * 1.0 - fy * 0.0
        r_len = max(1e-6, math.sqrt(rx * rx + ry * ry + rz * rz))
        rx /= r_len
        ry /= r_len
        rz /= r_len

        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx

        vx = x - cam_x
        vy = y - cam_y
        vz = z - cam_z

        depth = vx * fx + vy * fy + vz * fz
        cam_right = vx * rx + vy * ry + vz * rz
        cam_up = vx * ux + vy * uy + vz * uz

        safe_depth = max(0.8, depth)
        scale = 820.0 / safe_depth
        sx = self.width * 0.5 + cam_right * scale
        sy = self.height * 0.58 - cam_up * scale
        return sx, sy, depth

    def _update_physics(self, real_dt: float, sim_dt: float, active_blocks: list[DataMapBlock]) -> None:
        if not self.has_data or not active_blocks:
            return

        if not self.cleared:
            self.run_elapsed += real_dt

        dir_x = 0.0
        dir_z = 0.0
        if "a" in self.pressed_keys or "left" in self.pressed_keys:
            dir_x -= 1.0
        if "d" in self.pressed_keys or "right" in self.pressed_keys:
            dir_x += 1.0
        if "w" in self.pressed_keys or "up" in self.pressed_keys:
            dir_z += 1.0
        if "s" in self.pressed_keys or "down" in self.pressed_keys:
            dir_z -= 1.0

        if dir_x != 0.0 and dir_z != 0.0:
            inv = 1.0 / math.sqrt(2.0)
            dir_x *= inv
            dir_z *= inv

        self.vx = dir_x * self.player_move_speed
        self.vz = dir_z * self.player_move_speed

        substeps = 4
        sub_real_dt = real_dt / substeps
        sub_sim_dt = sim_dt / substeps
        gravity = -42.0 * PLAYER_SPEED_MULTIPLIER
        landed = False

        for s in range(substeps):
            t_step = self.sim_time - sim_dt + (s + 1) * sub_sim_dt
            prev_y = self.py
            self.vy += gravity * sub_real_dt

            self.px += self.vx * sub_real_dt
            self.py += self.vy * sub_real_dt
            self.pz += self.vz * sub_real_dt

            step_landed = False
            for b in active_blocks:
                bx, by, bz, visible = eval_block_6dof_and_blink(b, t_step)
                if not visible:
                    continue

                top_y = by + b.thickness * 0.5
                bot_y = by - b.thickness * 0.5
                in_x = abs(self.px - bx) <= (b.half_w + self.player_radius_world)
                in_z = abs(self.pz - bz) <= (b.half_d + self.player_radius_world)

                if in_x and in_z and self.vy <= 0.0:
                    if prev_y >= top_y - 1.0 and self.py <= top_y + 0.2:
                        self.py = top_y
                        self.vy = 0.0
                        step_landed = True
                        self.jumps_used = 0
                        if not b.blink_enabled:
                            self.safe_x = self.px
                            self.safe_y = self.py
                            self.safe_z = self.pz
                        break
                elif in_x and in_z and bot_y <= self.py <= top_y and self.vy > 0.0:
                    self.vy = -1.5 * PLAYER_SPEED_MULTIPLIER

            if step_landed:
                landed = True

        self.on_ground = landed

        if self.goal_z > 0.0 and self.pz >= self.goal_z:
            self.cleared = True

        lowest_y = min((b.y for b in active_blocks), default=0.0) - 15.0
        if self.py < lowest_y:
            self._respawn_safe()

    def _render(self, active_blocks: list[DataMapBlock]) -> None:
        self.canvas.delete("all")

        if not self.has_data or not self.blocks:
            self.canvas.create_text(
                self.width * 0.5,
                self.height * 0.5,
                text="XYZ 좌표 데이터가 없습니다.",
                fill="#F87171",
                font=("Malgun Gothic", 20, "bold"),
            )
            return

        line_start = self._project_3d_front(0.0, self.py - 0.05, max(0.0, self.pz - 6.0))
        line_end = self._project_3d_front(0.0, self.py - 0.05, min(self.goal_z, self.pz + 28.0))
        self.canvas.create_line(
            line_start[0],
            line_start[1],
            line_end[0],
            line_end[1],
            fill="#38BDF8",
            width=2,
            dash=(6, 4),
        )

        goal_sx, goal_sy, goal_depth = self._project_3d_front(0.0, self.py + 0.4, self.goal_z)
        if goal_depth > 0.5:
            gr = max(8.0, min(28.0, 220.0 / goal_depth))
            self.canvas.create_oval(
                goal_sx - gr,
                goal_sy - gr,
                goal_sx + gr,
                goal_sy + gr,
                outline="#22C55E",
                width=3,
            )
            self.canvas.create_text(
                goal_sx,
                goal_sy - gr - 10,
                text="GOAL",
                fill="#4ADE80",
                font=("Malgun Gothic", 10, "bold"),
            )

        draw_items: list[tuple[float, DataMapBlock, float, float, float]] = []
        for b in active_blocks:
            bx, by, bz, visible = eval_block_6dof_and_blink(b, self.sim_time)
            if not visible:
                continue
            _, _, depth = self._project_3d_front(bx, by, bz)
            if depth < -4.0:
                continue
            draw_items.append((depth, b, bx, by, bz))

        draw_items.sort(key=lambda item: item[0], reverse=True)

        for _, b, bx, by, bz in draw_items:
            top_y = by + b.thickness * 0.5
            bot_y = by - b.thickness * 0.5

            corners_top = [
                self._project_3d_front(bx - b.half_w, top_y, bz - b.half_d),
                self._project_3d_front(bx + b.half_w, top_y, bz - b.half_d),
                self._project_3d_front(bx + b.half_w, top_y, bz + b.half_d),
                self._project_3d_front(bx - b.half_w, top_y, bz + b.half_d),
            ]
            corners_bot = [
                self._project_3d_front(bx - b.half_w, bot_y, bz - b.half_d),
                self._project_3d_front(bx + b.half_w, bot_y, bz - b.half_d),
                self._project_3d_front(bx + b.half_w, bot_y, bz + b.half_d),
                self._project_3d_front(bx - b.half_w, bot_y, bz + b.half_d),
            ]

            for k in range(4):
                nxt = (k + 1) % 4
                side_pts = [
                    corners_bot[k][0],
                    corners_bot[k][1],
                    corners_bot[nxt][0],
                    corners_bot[nxt][1],
                    corners_top[nxt][0],
                    corners_top[nxt][1],
                    corners_top[k][0],
                    corners_top[k][1],
                ]
                self.canvas.create_polygon(side_pts, fill=b.fill_color, outline=b.outline_color, width=1)

            top_pts = [p for pt in corners_top for p in (pt[0], pt[1])]
            xs_2d = [pt[0] for pt in corners_top]
            ys_2d = [pt[1] for pt in corners_top]
            w_px = max(14.0, max(xs_2d) - min(xs_2d))
            h_px = max(12.0, max(ys_2d) - min(ys_2d))
            cx_2d = 0.5 * (min(xs_2d) + max(xs_2d))
            cy_2d = 0.5 * (min(ys_2d) + max(ys_2d))

            self.canvas.create_polygon(top_pts, fill=b.top_color, outline=b.outline_color, width=1)
            tex = self._get_resized_texture(b.asset_name, w_px, h_px, fallback_idx=b.index)
            if tex is not None:
                self.canvas.create_image(cx_2d, cy_2d, image=tex)
                self.canvas.create_polygon(top_pts, fill="", outline=b.outline_color, width=1.5)

        foot_sx, foot_sy, p_depth = self._project_3d_front(self.px, self.py, self.pz)
        head_sx, head_sy, _ = self._project_3d_front(self.px, self.py + 1.4, self.pz)
        p_scale = max(8.0, 820.0 / max(1.0, p_depth))
        pr = max(8.0, min(22.0, self.player_radius_world * p_scale * 0.9))

        self.canvas.create_oval(
            foot_sx - pr,
            foot_sy - pr * 1.4,
            foot_sx + pr,
            foot_sy + pr * 0.4,
            fill="#22D3EE",
            outline="#FFFFFF",
            width=2,
        )
        self.canvas.create_oval(
            head_sx - pr * 0.75,
            head_sy - pr * 0.75,
            head_sx + pr * 0.75,
            head_sy + pr * 0.75,
            fill="#FACC15",
            outline="#FFFFFF",
            width=1.5,
        )

        progress_pct = min(100.0, max(0.0, (self.pz / max(1.0, self.goal_z)) * 100.0))
        clear_tag = f" | 완주! ({self.run_elapsed:.1f}s)" if self.cleared else ""
        unique_img_ids = {id(v) for v in self._pil_cache.values()} | {id(v) for v in self._raw_tk_cache.values()}
        loaded_img_count = len(unique_img_ids)

        hud_text = (
            f"FPS: {self.fps:.0f} | 이미지: {loaded_img_count}장 | 속도: {PLAYER_SPEED_MULTIPLIER:.1f}x | "
            f"블록: {BLOCK_SIZE_SCALE:.2f}x | 청크: {CHUNK_SIZE}블록/반경±{self.chunk_radius} "
            f"(활성 {len(active_blocks)}/{len(self.blocks)}) | 진행: {progress_pct:.1f}%{clear_tag} | "
            f"[W/↑ 전진 · A/D/←/→ 좌우 · Space 점프 · R 리스폰]"
        )
        self.canvas.create_rectangle(12, 12, self.width - 12, 42, fill="#111827", outline="#374151")
        self.canvas.create_text(
            24,
            27,
            text=hud_text,
            fill="#F3F4F6",
            font=("Malgun Gothic", 9, "bold"),
            anchor="w",
        )

    def _loop(self) -> None:
        now = time.perf_counter()
        real_dt = min(0.05, max(0.001, now - self.last_frame_time))
        self.last_frame_time = now
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / real_dt)

        block_dt = real_dt * SPEED_SCALE
        self.sim_time += block_dt

        active_blocks = self._get_loaded_blocks()
        self._update_physics(real_dt, block_dt, active_blocks)
        self._render(active_blocks)

        self.root.after(16, self._loop)


def main() -> None:
    parser = argparse.ArgumentParser(description="리턴즈 3D 맵 플레이어")
    parser.add_argument("--chunk-radius", type=int, default=2, help="현재 청크 기준 앞뒤 로딩 청크 반경")
    args = parser.parse_args()

    target_trv = load_returns_map_file(RETURNS_MAP_DIR)
    assets = scan_returns_assets(RETURNS_MAP_DIR)
    blocks, has_data = extract_data_driven_blocks(target_trv, assets)

    if not has_data or not blocks:
        print("XYZ 좌표 데이터가 없습니다.")

    Path("returns_3d_scaled_map.json").write_text(
        json.dumps(
            {
                "source_file": str(target_trv),
                "has_xyz_data": has_data,
                "speed_scale": SPEED_SCALE,
                "player_speed_multiplier": PLAYER_SPEED_MULTIPLIER,
                "block_size_scale": BLOCK_SIZE_SCALE,
                "chunk_size": CHUNK_SIZE,
                "chunk_radius": args.chunk_radius,
                "total_blocks": len(blocks),
                "blocks": [asdict(b) for b in blocks],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    root = tk.Tk()
    Returns3DMapPlayer(
        root,
        blocks=blocks,
        assets=assets,
        has_data=has_data,
        chunk_radius=args.chunk_radius,
        source_label=target_trv.name,
    )
    root.mainloop()


if __name__ == "__main__":
    main()