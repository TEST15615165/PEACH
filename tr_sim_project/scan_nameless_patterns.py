from __future__ import annotations

import argparse
import math
import struct
from collections import Counter, defaultdict
from pathlib import Path


def analyze_segments_by_density(data: bytes, block_size: int = 256) -> list[tuple[int, int, str, float]]:
    """
    파일을 block_size 단위로 쪼개 각 구간이 어떤 성격(0-패딩, 바이너리/정수, float32 밀집)인지 분류합니다.
    """
    segments: list[tuple[int, int, str, float]] = []
    for off in range(0, len(data), block_size):
        chunk = data[off : min(len(data), off + block_size)]
        if not chunk:
            continue

        zero_ratio = chunk.count(0) / len(chunk)
        valid_floats = 0
        total_slots = max(1, len(chunk) // 4)
        for i in range(0, len(chunk) - 3, 4):
            (fv,) = struct.unpack("<f", chunk[i : i + 4])
            if math.isfinite(fv) and 1e-4 <= abs(fv) <= 1e6:
                valid_floats += 1
        float_ratio = valid_floats / total_slots

        if zero_ratio >= 0.85:
            kind = "ZERO_PAD"
        elif float_ratio >= 0.55:
            kind = "FLOAT_DENSE"
        else:
            kind = "BIN_MIXED"

        if not segments or segments[-1][2] != kind:
            segments.append((off, off + len(chunk), kind, round(float_ratio, 2)))
        else:
            prev_start, _, prev_kind, prev_fr = segments[-1]
            avg_fr = round((prev_fr + float_ratio) / 2.0, 2)
            segments[-1] = (prev_start, off + len(chunk), prev_kind, avg_fr)

    return segments


def find_repeating_4byte_patterns(data: bytes, sample_limit: int = 15) -> list[tuple[bytes, int, list[int]]]:
    """
    0이 아닌 4바이트 패턴 중 파일 내에서 여러 번 반복 등장하는 패턴과 오프셋 간격(delta)을 찾습니다.
    """
    positions: dict[bytes, list[int]] = defaultdict(list)
    for off in range(0, len(data) - 3, 4):
        word = data[off : off + 4]
        if word == b"\x00\x00\x00\x00" or word == b"\xff\xff\xff\xff":
            continue
        if len(positions[word]) < 64:
            positions[word].append(off)

    repeated: list[tuple[bytes, int, list[int]]] = []
    for word, offs in positions.items():
        if len(offs) >= 4:
            deltas = [offs[i + 1] - offs[i] for i in range(min(12, len(offs) - 1))]
            repeated.append((word, len(offs), deltas))

    repeated.sort(key=lambda x: (-x[1], x[0]))
    return repeated[:sample_limit]


def dump_float_runs(data: bytes, min_run: int = 6, max_runs: int = 20) -> list[tuple[int, int, list[float]]]:
    """
    이름표 없이 float32 값이 연속으로 이어지는 구간(run)을 찾아냅니다.
    """
    runs: list[tuple[int, int, list[float]]] = []
    cur_start: int | None = None
    cur_vals: list[float] = []

    for off in range(0, len(data) - 3, 4):
        (fv,) = struct.unpack("<f", data[off : off + 4])
        is_plausible = math.isfinite(fv) and (fv == 0.0 or (1e-4 <= abs(fv) <= 1e5))
        if is_plausible:
            if cur_start is None:
                cur_start = off
            cur_vals.append(round(float(fv), 4))
        else:
            if cur_start is not None and len(cur_vals) >= min_run:
                runs.append((cur_start, off, cur_vals))
                if len(runs) >= max_runs:
                    return runs
            cur_start = None
            cur_vals = []

    if cur_start is not None and len(cur_vals) >= min_run and len(runs) < max_runs:
        runs.append((cur_start, len(data), cur_vals))

    return runs


def scan_file(path: Path, out_txt: Path | None = None) -> None:
    data = path.read_bytes()
    lines: list[str] = []
    lines.append("=" * 90)
    lines.append(f"이름표 없는 바이너리 패턴 분석: {path.name} ({len(data):,} bytes)")
    lines.append("=" * 90)

    segments = analyze_segments_by_density(data, block_size=256)
    lines.append(f"\n[1] 구간별 성격 변화 요약 (총 {len(segments)}개 구간, 상위 50개)")
    for s_off, e_off, kind, fr in segments[:50]:
        lines.append(f"  0x{s_off:06X} ~ 0x{e_off:06X} ({e_off - s_off:6d}B) | {kind:<11} | avg_float_ratio={fr}")

    repeated = find_repeating_4byte_patterns(data, sample_limit=15)
    lines.append(f"\n[2] 반복 등장하는 4바이트 패턴 (상위 {len(repeated)}개)")
    for word, cnt, deltas in repeated:
        as_u32 = struct.unpack("<I", word)[0]
        as_f32 = struct.unpack("<f", word)[0]
        f_str = f"{as_f32:.4f}" if math.isfinite(as_f32) and abs(as_f32) < 1e7 else "nan/inf"
        lines.append(
            f"  HEX={word.hex(' ')} | u32={as_u32:<10d} | f32={f_str:<10} | 등장={cnt:2d}+ | 간격(delta)={deltas}"
        )

    runs = dump_float_runs(data, min_run=6, max_runs=25)
    lines.append(f"\n[3] 연속 float32 숫자 배열 구간 (6연속 이상, 상위 {len(runs)}개)")
    for r_start, r_end, vals in runs:
        lines.append(
            f"  @0x{r_start:06X} ~ 0x{r_end:06X} (개수={len(vals):2d}) | 앞 12개={vals[:12]}"
        )

    report = "\n".join(lines)
    print(report)

    if out_txt is not None:
        out_txt.write_text(report, encoding="utf-8")
        print(f"\n리포트 저장 완료 -> {out_txt}")


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    parser = argparse.ArgumentParser(description="이름표 없이 바이너리 구조/반복 주기/연속 float 배열 탐색")
    parser.add_argument("input_file", nargs="?", type=Path, default=default_trv)
    parser.add_argument("-o", "--out", type=Path, default=Path("nameless_pattern_report.txt"))
    args = parser.parse_args()

    if not args.input_file.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {args.input_file}")

    scan_file(args.input_file, out_txt=args.out)


if __name__ == "__main__":
    main()