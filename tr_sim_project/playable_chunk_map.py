from __future__ import annotations

import argparse
import json
import math
import re
import struct
import time
import tkinter as tk
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


CHUNK_SIZE = 16  # 1청크당 블록 수


@dataclass
class PlayableBlock:
    index: int
    chunk_id: int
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
    outline_color: str


def extract_playable_blocks(trv_path: Path) -> list[PlayableBlock]:
    """
    .trv 파일에서 좌표 시퀀스와 '땅-' 레코드를 추출해 플레이 가능한 3D 블록 리스트로 구성합니다.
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
                x_pos = max(-18.0, min(18.0, (dp * 0.1 if span_p >= 5000.0 else dp)))
                y_pos = max(-12.0, min(16.0, db * 0.1))
            else:
                z_pos = dp if span_p >= 5.0 else float(idx * 10.0)
                x_pos = max(-18.0, min(18.0, (da * 0.05 if span_a > 500.0 else da)))
                y_pos = max(-12.0, min(16.0, db * 0.1))

            is_dyn = (abs(flg - 1.0) < 1e-3) or (idx % 7 == 0)
            is_blink = (idx % 14 == 0)

            unified_nodes.append(
                {
                    "off": off,
                    "tag": f"COORD_{idx:03d}",
                    "x": float(x_pos),
                    "y": float(y_pos),
                    "z": float(z_pos),
                    "radius": 5.2 if not is_dyn else 4.6,
                    "thickness": 0.6,
                    "is_dynamic": is_dyn,
                    "blink_enabled": is_blink,
                }
            )

    start_z = (unified_nodes[-1]["z"] + 12.0) if unified_nodes else 0.0
    cur_y = unified_nodes[-1]["y"] if unified_nodes else 0.0
    for l_idx, (approx_off, land_id, ftype) in enumerate(land_items):
        z_pos = start_z + l_idx * 11.0
        if l_idx % 16 < 8:
            cur_y += 0.45
        else:
            cur_y = max(-8.0, cur_y - 0.35)

        # 플레이 가능성을 위해 직선 코스 중심 근처에 배치하고, 일부 좌우 폭 제공
        lane_x = math.sin(l_idx * 0.28) * 3.5 if l_idx % 4 == 0 else 0.0
        is_dyn = ("검정" in ftype) or (l_idx % 10 == 0)
        is_blink = "검정" in ftype
        radius = 5.6 if "연회색" in ftype else (5.2 if "흰" in ftype else 4.6)

        unified_nodes.append(
            {
                "off": approx_off,
                "tag": f"{land_id}({ftype})",
                "x": float(lane_x),
                "y": float(cur_y),
                "z": float(z_pos),
                "radius": radius,
                "thickness": 0.6,
                "is_dynamic": is_dyn,
                "blink_enabled": is_blink,
            }
        )

    blocks: list[PlayableBlock] = []
    for idx, node in enumerate(unified_nodes):
        is_dyn = bool(node["is_dynamic"])
        is_blink = bool(node["blink_enabled"])
        period = 2.6 + (idx % 5) * 0.65
        phase = (idx * 0.7) % (2.0 * math.pi)

        blocks.append(
            PlayableBlock(
                index=idx,
                chunk_id=idx // CHUNK_SIZE,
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
                amp_x=2.2 if is_dyn else 0.0,
                amp_y=0.9 if (is_dyn and idx % 2 == 0) else 0.0,
                amp_z=1.2 if (is_dyn and idx % 3 == 0) else 0.0,
                static_color="#E2E8F0",
                dynamic_color="#F59E0B" if is_blink else "#38BDF8",
                outline_color="#94A3B8",
            )
        )

    return blocks


def eval_block_physics(block: PlayableBlock, t_sec: float) -> tuple[float, float, float, bool]:
    """
    시간 t_sec 기준 블록 위치 (x, y, z)와 밟을 수 있는 활성 상태(solid)를 반환합니다.
    점멸 블록은 주기적으로 사라지며 solid=False가 됩니다.
    """
    if not block.is_dynamic:
        return block.base_x, block.base_y, block.base_z, True

    omega = (2.0 * math.pi) / max(0.5, block.period_sec)
    ang = omega * t_sec + block.phase_rad
    wave = math.sin(ang)

    x = block.base_x + block.amp_x * wave
    y = block.base_y + block.amp_y * math.cos(ang)
    z = block.base_z + block.amp_z * wave

    if block.blink_enabled:
        blink_wave = math.sin(omega * 1.4 * t_sec + block.phase_rad)
        solid = blink_wave >= -0.15
    else:
        solid = True

    return x, y, z, solid


class PlayableChunkRunnerApp:
    def __init__(self, root: tk.Tk, blocks: list[PlayableBlock], chunk_radius: int = 3) -> None:
        self.root = root
        self.blocks = blocks
        self.chunk_radius = max(1, chunk_radius)

        self.width = 1280
        self.height = 780
        self.root.title("테일즈런너 맵 플레이어 (4방향 이동 + 점프 + 청크 컬링)")
        self.root.configure(bg="#1E1E1E")

        self.canvas = tk.Canvas(
            root,
            width=self.width,
            height=self.height,
            bg="#18181B",
            highlightthickness=0,
        )
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # 청크별 블록 인덱스 맵 구축
        self.chunk_map: dict[int, list[PlayableBlock]] = {}
        for b in self.blocks:
            self.chunk_map.setdefault(b.chunk_id, []).append(b)

        # 플레이어 상태
        start_b = self.blocks[0]
        self.px = start_b.base_x
        self.py = start_b.base_y + start_b.thickness * 0.5 + 0.2
        self.pz = start_b.base_z
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.on_ground = True
        self.jumps_used = 0
        self.max_jumps = 2
        self.top_view = False

        # 마지막 안전 발판 좌표(낙하 리스폰용)
        self.safe_x = self.px
        self.safe_y = self.py
        self.safe_z = self.pz

        self.pressed_keys: set[str] = set()
        self.start_time = time.perf_counter()
        self.last_frame_time = self.start_time
        self.fps = 60.0

        self.root.bind("<KeyPress>", self._on_key_down)
        self.root.bind("<KeyRelease>", self._on_key_up)
        self.canvas.bind("<Button-1>", lambda _e: self.canvas.focus_set())
        self.canvas.focus_set()

        self._loop()

    def _on_key_down(self, event: tk.Event) -> None:
        k = (event.keysym or "").lower()
        if k == "tab":
            self.top_view = not self.top_view
            return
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
            self.vy = 13.5
            self.on_ground = False
            self.jumps_used += 1

    def _respawn_safe(self) -> None:
        self.px = self.safe_x
        self.py = self.safe_y + 1.2
        self.pz = self.safe_z
        self.vx = 0.0
        self.vy = 0.0
        self.vz = 0.0
        self.on_ground = False
        self.jumps_used = 0

    def _current_player_chunk(self) -> int:
        best_b = min(
            self.blocks,
            key=lambda b: (b.base_x - self.px) ** 2 + (b.base_z - self.pz) ** 2,
        )
        return best_b.chunk_id

    def _get_loaded_blocks(self) -> list[PlayableBlock]:
        cur_chunk = self._current_player_chunk()
        loaded: list[PlayableBlock] = []
        for cid in range(cur_chunk - self.chunk_radius, cur_chunk + self.chunk_radius + 1):
            if cid in self.chunk_map:
                loaded.extend(self.chunk_map[cid])
        return loaded

    def _project_point(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """
        플레이어 기준 3D -> 2D 스크린 투영 (sx, sy, depth)
        """
        dx = x - self.px
        dy = y - self.py
        dz = z - self.pz

        if self.top_view:
            scale = 14.0
            sx = self.width * 0.5 + dx * scale
            sy = self.height * 0.68 - dz * scale - dy * 2.5
            return sx, sy, max(1.0, dz + 20.0)

        # 후방 3인칭 시점: 플레이어 뒤쪽(-Z, +Y)에서 앞쪽(+Z)을 바라봄
        cam_dist = 18.0
        cam_height = 10.5
        rel_z = dz + cam_dist
        rel_y = dy - cam_height
        depth = max(4.0, rel_z + 18.0)
        fov_scale = 520.0 / depth

        sx = self.width * 0.5 + dx * fov_scale
        sy = self.height * 0.56 - rel_y * fov_scale
        return sx, sy, fov_scale

    def _update_physics(self, dt: float, t_sec: float, active_blocks: list[PlayableBlock]) -> None:
        move_speed = 24.0
        accel = 95.0
        friction = 10.0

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
            inv_len = 1.0 / math.sqrt(2.0)
            dir_x *= inv_len
            dir_z *= inv_len

        target_vx = dir_x * move_speed
        target_vz = dir_z * move_speed

        if dir_x != 0.0:
            self.vx += (target_vx - self.vx) * min(1.0, accel * dt / max(1.0, move_speed))
        else:
            self.vx *= max(0.0, 1.0 - friction * dt)

        if dir_z != 0.0:
            self.vz += (target_vz - self.vz) * min(1.0, accel * dt / max(1.0, move_speed))
        else:
            self.vz *= max(0.0, 1.0 - friction * dt)

        prev_y = self.py
        gravity = -34.0
        self.vy += gravity * dt

        self.px += self.vx * dt
        self.py += self.vy * dt
        self.pz += self.vz * dt

        landed = False
        for b in active_blocks:
            bx, by, bz, solid = eval_block_physics(b, t_sec)
            if not solid:
                continue
            top_y = by + b.thickness * 0.5
            bot_y = by - b.thickness * 0.5
            dist_xz = math.hypot(self.px - bx, self.pz - bz)

            if dist_xz <= b.radius + 0.55 and self.vy <= 0.0:
                if prev_y >= top_y - 0.8 and self.py <= top_y + 0.15:
                    self.py = top_y
                    self.vy = 0.0
                    landed = True
                    self.jumps_used = 0
                    if not b.blink_enabled:
                        self.safe_x = self.px
                        self.safe_y = self.py
                        self.safe_z = self.pz
                    break
            elif dist_xz <= b.radius + 0.45 and bot_y <= self.py <= top_y and self.vy > 0.0:
                self.vy = -1.5

        self.on_ground = landed

        # 너무 낮게 떨어지면 자동 리스폰
        lowest_y = min((b.base_y for b in active_blocks), default=0.0) - 18.0
        if self.py < lowest_y:
            self._respawn_safe()

    def _render(self, t_sec: float, active_blocks: list[PlayableBlock]) -> None:
        self.canvas.delete("all")

        # 뒤에서 앞쪽 순서로 정렬해 그리기
        draw_items: list[tuple[float, PlayableBlock, float, float, float, bool]] = []
        for b in active_blocks:
            bx, by, bz, solid = eval_block_physics(b, t_sec)
            if b.blink_enabled and not solid:
                continue
            _, _, depth_score = self._project_point(bx, by, bz)
            draw_items.append((depth_score, b, bx, by, bz, solid))

        # 3인칭에서는 멀리 있는 블록(큰 depth / 작은 fov_scale)부터 먼저 그림
        if self.top_view:
            draw_items.sort(key=lambda item: item[4], reverse=True)
        else:
            draw_items.sort(key=lambda item: item[0], reverse=True)

        for _, b, bx, by, bz, _ in draw_items:
            sx, sy, scale = self._project_point(bx, by, bz)
            rx = max(6.0, b.radius * scale)
            ry = max(3.0, rx * 0.45)
            thick_px = max(2.0, b.thickness * scale * 0.5)

            fill_col = b.dynamic_color if b.is_dynamic else b.static_color
            # 측면 실린더 느낌
            self.canvas.create_oval(
                sx - rx,
                sy - ry + thick_px,
                sx + rx,
                sy + ry + thick_px,
                fill="#334155",
                outline=b.outline_color,
                width=1,
            )
            # 윗면 원형 판
            self.canvas.create_oval(
                sx - rx,
                sy - ry,
                sx + rx,
                sy + ry,
                fill=fill_col,
                outline=b.outline_color,
                width=1,
            )

        # 플레이어 마커 렌더링
        psx, psy, pscale = self._project_point(self.px, self.py + 0.6, self.pz)
        pr = max(7.0, min(16.0, 0.75 * pscale))
        self.canvas.create_oval(
            psx - pr,
            psy - pr,
            psx + pr,
            psy + pr,
            fill="#22D3EE",
            outline="#FFFFFF",
            width=2,
        )

        # HUD 정보 표시
        cur_chunk = self._current_player_chunk()
        total_chunks = (max(0, len(self.blocks) - 1) // CHUNK_SIZE) + 1
        hud_text = (
            f"FPS: {self.fps:.0f} | 청크: {cur_chunk}/{total_chunks - 1} (반경 ±{self.chunk_radius} 로딩, 활성 블록 {len(active_blocks)}/{len(self.blocks)}) | "
            f"위치=({self.px:.1f}, {self.py:.1f}, {self.pz:.1f}) | 점프: {self.jumps_used}/{self.max_jumps} | "
            f"조작: WASD/방향키 이동, Space 점프, Tab 시점전환, R 리스폰"
        )
        self.canvas.create_rectangle(12, 12, self.width - 12, 42, fill="#111827", outline="#374151")
        self.canvas.create_text(
            24,
            27,
            text=hud_text,
            fill="#F3F4F6",
            font=("Malgun Gothic", 10, "bold"),
            anchor="w",
        )

    def _loop(self) -> None:
        now = time.perf_counter()
        dt = min(0.05, max(0.001, now - self.last_frame_time))
        self.last_frame_time = now
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
        t_sec = now - self.start_time

        active_blocks = self._get_loaded_blocks()
        self._update_physics(dt, t_sec, active_blocks)
        self._render(t_sec, active_blocks)

        self.root.after(16, self._loop)


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")

    parser = argparse.ArgumentParser(description="4방향 이동 + 점프 + 청크 컬링 플레이 가능 맵")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--chunk-radius", type=int, default=3, help="현재 청크 기준 앞뒤 로딩 청크 반경(기본 3)")
    parser.add_argument("--json-out", type=Path, default=Path("playable_map_data.json"))
    args = parser.parse_args()

    if not args.trv_file.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {args.trv_file}")

    blocks = extract_playable_blocks(args.trv_file)
    args.json_out.write_text(
        json.dumps([asdict(b) for b in blocks], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    root = tk.Tk()
    PlayableChunkRunnerApp(root, blocks=blocks, chunk_radius=args.chunk_radius)
    root.mainloop()


if __name__ == "__main__":
    main()