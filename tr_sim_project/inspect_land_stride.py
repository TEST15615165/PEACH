from __future__ import annotations

import argparse
import math
import re
import struct
from pathlib import Path


def find_exact_land_offsets(data: bytes) -> list[tuple[int, str, str]]:
    """바이트 열에서 '땅-<숫자>'의 실제 바이트 오프셋을 직접 찾습니다."""
    text = data.decode("cp949", errors="replace")
    pat = re.compile(r"땅-(\d+)")
    results: list[tuple[int, str, str]] = []

    for m in pat.finditer(text):
        land_id = f"땅-{m.group(1)}"
        after_str = text[m.end() : min(len(text), m.end() + 24)]
        floor_type = "기타"
        for cand in ["흰발판", "검정발판", "연회색발판", "진회색발판", "회색발판"]:
            if cand in after_str:
                floor_type = cand
                break

        # CP949 기준으로 m.start() 이전까지의 실제 바이트 길이를 정확히 계산
        prefix_bytes = len(text[: m.start()].encode("cp949", errors="replace"))
        # 오차 보정을 위해 prefix_bytes 주변 +-16바이트 내에서 b"땅-" 실제 위치 탐색
        search_start = max(0, prefix_bytes - 24)
        search_end = min(len(data), prefix_bytes + 24)
        raw_idx = data.find(b"\xb5\xa5-", search_start, search_end)  # CP949 '땅' = 0xB5 0xA5
        exact_off = raw_idx if raw_idx != -1 else prefix_bytes
        results.append((exact_off, land_id, floor_type))

    return results


def dump_record_floats(data: bytes, offsets: list[tuple[int, str, str]], count: int = 12) -> None:
    print(f"총 '땅-' 항목 수: {len(offsets)}")
    if len(offsets) >= 2:
        diffs = [offsets[i + 1][0] - offsets[i][0] for i in range(min(30, len(offsets) - 1))]
        print(f"상위 레코드 간 바이트 간격(delta): {diffs}")

    print("\n[상위 레코드별 4바이트 정렬 float32 후보 (레코드 시작 ~ +260B)]")
    for idx, (off, land_id, floor_type) in enumerate(offsets[:count]):
        start_al = off + ((4 - (off % 4)) % 4)
        end_al = min(len(data) - 3, off + 260)
        valid_floats: list[tuple[int, float]] = []
        for p in range(start_al, end_al, 4):
            (fv,) = struct.unpack("<f", data[p : p + 4])
            if math.isfinite(fv) and 0.0001 <= abs(fv) <= 50000.0:
                valid_floats.append((p - off, round(float(fv), 3)))

        print(f"\n#{idx:02d} {land_id} ({floor_type}) @0x{off:06X} ({off})")
        # 상대 오프셋과 float 값을 6개씩 묶어서 출력
        chunk_str = ", ".join([f"+0x{rel:02X}:{val}" for rel, val in valid_floats[:18]])
        print(f"    {chunk_str}")


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    parser = argparse.ArgumentParser(description="'땅-' 레코드 실제 바이트 간격 및 내부 float32 덤프")
    parser.add_argument("trv_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()

    data = args.trv_file.read_bytes()
    offsets = find_exact_land_offsets(data)
    dump_record_floats(data, offsets, count=args.count)


if __name__ == "__main__":
    main()