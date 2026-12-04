from __future__ import annotations

import argparse
import math
import re
import struct
from collections import Counter
from pathlib import Path


MOTION_KEYWORDS = [
    b"move",
    b"anim",
    b"blink",
    b"hide",
    b"show",
    b"visible",
    b"alpha",
    b"speed",
    b"time",
    b"loop",
    b"cycle",
    b"interval",
    b"trigger",
    b"event",
    b"platform",
    b"block",
]


def find_land_offsets(data: bytes) -> list[int]:
    text = data.decode("cp949", errors="replace")
    pat = re.compile(r"땅-\d+")
    offsets: list[int] = []
    for m in pat.finditer(text):
        prefix_bytes = len(text[: m.start()].encode("cp949", errors="replace"))
        raw_idx = data.find(b"\xb5\xa5-", max(0, prefix_bytes - 24), min(len(data), prefix_bytes + 24))
        offsets.append(raw_idx if raw_idx != -1 else prefix_bytes)
    return offsets


def inspect_varying_slots_in_land_records(data: bytes, offsets: list[int], window: int = 256) -> None:
    """
    '땅-' 레코드 시작 기준 상대 바이트 오프셋(0 ~ window-4)별로
    레코드 간 값이 달라지는 int32 / float32 슬롯을 찾아냅니다.
    """
    print("=" * 80)
    print(f"[1] '땅-' 레코드({len(offsets)}개) 내부 가변 int32/float32 슬롯 분석")

    varying_int_offsets: list[tuple[int, int, list[int]]] = []
    varying_float_offsets: list[tuple[int, int, list[float]]] = []

    for rel in range(0, window - 3, 4):
        i_vals: list[int] = []
        f_vals: list[float] = []
        for off in offsets:
            p = off + rel
            if p + 4 > len(data):
                continue
            (iv,) = struct.unpack("<i", data[p : p + 4])
            (fv,) = struct.unpack("<f", data[p : p + 4])
            i_vals.append(iv)
            if math.isfinite(fv) and abs(fv) < 1e7:
                f_vals.append(round(float(fv), 4))

        uniq_i = len(set(i_vals))
        if 2 <= uniq_i <= 60:
            varying_int_offsets.append((rel, uniq_i, i_vals[:12]))

        uniq_f = len(set(f_vals))
        if 2 <= uniq_f <= 80:
            varying_float_offsets.append((rel, uniq_f, f_vals[:12]))

    print(f"\n  - 가변 int32 슬롯 후보 ({len(varying_int_offsets)}개, 상위 15개):")
    for rel, uniq_cnt, sample in varying_int_offsets[:15]:
        print(f"    +0x{rel:02X} ({rel:3d}B) | 고유값 {uniq_cnt:2d}종 | 샘플={sample}")

    print(f"\n  - 가변 float32 슬롯 후보 ({len(varying_float_offsets)}개, 상위 15개):")
    for rel, uniq_cnt, sample in varying_float_offsets[:15]:
        print(f"    +0x{rel:02X} ({rel:3d}B) | 고유값 {uniq_cnt:2d}종 | 샘플={sample}")


def scan_motion_keywords_in_files(files: list[Path]) -> None:
    print("\n" + "=" * 80)
    print("[2] 파일 내 움직임/점멸/타이머 관련 ASCII 키워드 검색")
    for fpath in files:
        if not fpath.exists():
            continue
        data = fpath.read_bytes()
        lower_data = data.lower()
        print(f"\n파일: {fpath.name} ({len(data):,} bytes)")
        hits: list[str] = []
        for kw in MOTION_KEYWORDS:
            cnt = lower_data.count(kw)
            if cnt > 0:
                idx = lower_data.find(kw)
                ctx = re.sub(r"[^\x20-\x7E]", ".", data[max(0, idx - 16) : min(len(data), idx + len(kw) + 24)].decode("latin1"))
                hits.append(f"{kw.decode()}={cnt}회 (예: '{ctx}')")
        if hits:
            for h in hits:
                print(f"  - {h}")
        else:
            print("  - 관련 영문 키워드 미발견")


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_rd = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\realblockhell.trv_rd")
    default_sm = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\realblockhell.trv_sm")

    parser = argparse.ArgumentParser(description="TR 맵 파일 내 블록 이동/점멸 데이터 흔적 탐색")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--rd", type=Path, default=default_rd)
    parser.add_argument("--sm", type=Path, default=default_sm)
    args = parser.parse_args()

    if args.trv_file.exists():
        data = args.trv_file.read_bytes()
        offsets = find_land_offsets(data)
        inspect_varying_slots_in_land_records(data, offsets, window=256)

    scan_motion_keywords_in_files([args.trv_file, args.rd, args.sm])


if __name__ == "__main__":
    main()