from __future__ import annotations

import argparse
import math
import re
import struct
from pathlib import Path


def parse_small_meta(path: Path) -> None:
    data = path.read_bytes()
    print("=" * 80)
    print(f"[메타 파일] {path.name} ({len(data)} bytes)")
    print(f"HEX: {data.hex(' ')}")

    ints: list[tuple[int, int]] = []
    floats: list[tuple[int, float]] = []
    for off in range(0, len(data) - 3, 4):
        (iv,) = struct.unpack("<i", data[off : off + 4])
        (fv,) = struct.unpack("<f", data[off : off + 4])
        ints.append((off, iv))
        if math.isfinite(fv) and 1e-6 < abs(fv) < 1e6:
            floats.append((off, round(float(fv), 4)))

    print("  4바이트 int32 해석:", [(f"0x{o:02X}", v) for o, v in ints])
    print("  4바이트 float32 해석:", [(f"0x{o:02X}", v) for o, v in floats])


def dump_string_contexts(data: bytes, pattern: bytes, label: str, limit: int = 20) -> None:
    print(f"\n--- [{label}] (패턴: {pattern.decode('cp949', errors='replace')}) ---")
    start = 0
    count = 0
    while count < limit:
        idx = data.find(pattern, start)
        if idx == -1:
            break
        start = idx + len(pattern)
        count += 1

        # 문자열 앞쪽 길이 필드(uint32/uint16) 및 앞뒤 40바이트 float32 후보 확인
        len_u32 = struct.unpack("<I", data[idx - 4 : idx])[0] if idx >= 4 else None
        len_u16 = struct.unpack("<H", data[idx - 2 : idx])[0] if idx >= 2 else None

        before_start = max(0, idx - 36)
        before_aligned = before_start + ((4 - (before_start % 4)) % 4)
        before_floats: list[float] = []
        for off in range(before_aligned, min(idx, len(data) - 3), 4):
            (fv,) = struct.unpack("<f", data[off : off + 4])
            if math.isfinite(fv) and 0.01 <= abs(fv) <= 50000.0:
                before_floats.append(round(float(fv), 3))

        after_start = idx + len(pattern)
        after_aligned = after_start + ((4 - (after_start % 4)) % 4)
        after_floats: list[float] = []
        for off in range(after_aligned, min(after_aligned + 48, len(data) - 3), 4):
            (fv,) = struct.unpack("<f", data[off : off + 4])
            if math.isfinite(fv) and 0.01 <= abs(fv) <= 50000.0:
                after_floats.append(round(float(fv), 3))

        snippet = data[max(0, idx - 16) : min(len(data), idx + len(pattern) + 32)].decode("cp949", errors="replace")
        snippet_clean = re.sub(r"[\x00-\x1f]", ".", snippet)
        print(
            f"  #{count:02d} @0x{idx:06X} ({idx}) | prev_u32={len_u32}, prev_u16={len_u16} | "
            f"before_f={before_floats[:6]} | after_f={after_floats[:6]} | ctx='{snippet_clean}'"
        )

    if count == 0:
        print("  발견된 항목 없음")


def find_float_dense_regions(data: bytes, chunk_size: int = 4096) -> None:
    print(f"\n--- [파일 전체 float32 밀집 구간 (청크 {chunk_size}B)] ---")
    regions: list[tuple[int, int, int]] = []
    for off in range(0, len(data) - 3, chunk_size):
        chunk = data[off : min(len(data), off + chunk_size)]
        valid_cnt = 0
        for i in range(0, len(chunk) - 3, 4):
            (fv,) = struct.unpack("<f", chunk[i : i + 4])
            if math.isfinite(fv) and 0.05 <= abs(fv) <= 20000.0:
                valid_cnt += 1
        total_slots = max(1, len(chunk) // 4)
        ratio = valid_cnt / total_slots
        if ratio >= 0.45:
            regions.append((off, valid_cnt, total_slots))

    print(f"  유효 float32 비율 45% 이상 청크 수: {len(regions)}")
    for off, v_cnt, t_cnt in regions[:25]:
        # 해당 청크 시작점의 float32 샘플 6개 출력
        sample_f: list[float] = []
        for i in range(off, min(off + 48, len(data) - 3), 4):
            (fv,) = struct.unpack("<f", data[i : i + 4])
            if math.isfinite(fv) and 0.05 <= abs(fv) <= 20000.0:
                sample_f.append(round(float(fv), 2))
        print(f"  @0x{off:06X} ({off:7d}) : {v_cnt:3d}/{t_cnt:3d} floats | sample={sample_f[:6]}")


def inspect_trv_main(trv_path: Path) -> None:
    data = trv_path.read_bytes()
    print("=" * 80)
    print(f"[메인 맵 파일] {trv_path} ({len(data):,} bytes)")

    # 텍스처 / 체크포인트 / 발판 관련 문자열 주변 구조 확인
    for pat, lbl in [
        (b".png", "PNG 텍스처 참조"),
        (b".dds", "DDS 텍스처 참조"),
        (b".jpg", "JPG 텍스처 참조"),
        (b"check_point", "체크포인트 마커"),
        (b"ceremony", "세레모니/결승 마커"),
        ("발판".encode("cp949"), "한글 '발판' 포함 문자열"),
        ("메쉬".encode("cp949"), "한글 '메쉬' 포함 문자열"),
    ]:
        dump_string_contexts(data, pat, lbl, limit=15)

    find_float_dense_regions(data)


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    default_rd = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\realblockhell.trv_rd")
    default_sm = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\realblockhell.trv_sm")

    parser = argparse.ArgumentParser(description="TR 맵 바이너리 구조 정밀 덤프")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--rd", type=Path, default=default_rd)
    parser.add_argument("--sm", type=Path, default=default_sm)
    args = parser.parse_args()

    if args.rd.exists():
        parse_small_meta(args.rd)
    if args.sm.exists():
        parse_small_meta(args.sm)
    if args.trv_file.exists():
        inspect_trv_main(args.trv_file)


if __name__ == "__main__":
    main()