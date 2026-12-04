from __future__ import annotations

import argparse
import math
import re
import struct
from pathlib import Path


KEYWORDS = [
    "TRGameLevelFile",
    "baseline",
    "goal_check_point",
    "check_point",
    "result_ceremony",
    "run-land.wav",
    "dust.particles",
    "stop-land.wav",
    ".jpg",
    ".png",
    ".dds",
    ".tga",
]


def inspect_file(path: Path, max_hits: int = 15) -> None:
    data = path.read_bytes()
    print("=" * 80)
    print(f"파일: {path} | 크기: {len(data):,} bytes")
    print(f"헤더(앞 64바이트 HEX): {data[:64].hex(' ')}")

    text = data.decode("cp949", errors="replace")

    # 1. ¶¥- 패턴 주변 float32 / ASCII 조각 확인
    prop_matches = list(re.finditer(r"¶¥-\d+", text))
    print(f"\n[¶¥-* 발견 수: {len(prop_matches)}] (상위 {min(max_hits, len(prop_matches))}개 샘플)")
    for m in prop_matches[:max_hits]:
        idx = m.start()
        # 문자 인덱스를 대략 바이트 오프셋에 맞춰 주변 float32 읽기
        approx_byte = min(max(0, idx - 16), max(0, len(data) - 48))
        aligned_byte = approx_byte - (approx_byte % 4)
        floats: list[float] = []
        for off in range(aligned_byte, min(len(data) - 3, aligned_byte + 48), 4):
            (val,) = struct.unpack("<f", data[off : off + 4])
            if math.isfinite(val) and 0.0001 < abs(val) < 100000.0:
                floats.append(round(float(val), 3))
        ctx = re.sub(r"[^\x20-\x7E가-힣¶¥\-]", ".", text[max(0, idx - 20) : min(len(text), idx + 45)])
        print(f"  - {m.group(0)} @char={idx} | 주변문자='{ctx}' | 주변float32={floats[:8]}")

    # 2. 주요 키워드 등장 위치 및 주변 문자열
    print("\n[주요 키워드 샘플]")
    for kw in KEYWORDS:
        pos = text.find(kw)
        if pos != -1:
            ctx = re.sub(r"[^\x20-\x7E가-힣._/-]", ".", text[max(0, pos - 25) : min(len(text), pos + 45)])
            print(f"  - {kw:<18} @char={pos:<8} | '{ctx}'")


def main() -> None:
    parser = argparse.ArgumentParser(description="TR 맵 파일(.trv, .trv_rd, .trv_sm) 실제 구조 덤프")
    parser.add_argument("files", nargs="+", type=Path, help="확인할 파일 경로들")
    args = parser.parse_args()

    for f in args.files:
        if not f.exists():
            print(f"[경고] 파일 없음: {f}")
            continue
        inspect_file(f)


if __name__ == "__main__":
    main()