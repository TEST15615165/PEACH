from __future__ import annotations

import argparse
import re
import struct
from pathlib import Path


CLEAN_TOKEN_RE = re.compile(r"[A-Za-z0-9_./\-]{2,}|[가-힣]{2,}")


def sanitize_text_clean(raw_str: str) -> str:
    """
    깨진 문자(\ufffd), 제어문자, 단일 바이너리 한글 찌꺼기를 제거하고
    읽기 좋은 토큰(영문/숫자/경로/2글자 이상 한글) 위주로 정제합니다.
    """
    no_replace = raw_str.replace("\ufffd", " ")
    tokens = CLEAN_TOKEN_RE.findall(no_replace)
    return " ".join(tokens)


def format_hex_ascii_dump(data: bytes, max_bytes: int = 65536, start_offset: int = 0) -> str:
    """지정된 오프셋부터 최대 max_bytes까지 16진수(HEX) + 순수 ASCII(32~126) 덤프를 생성합니다."""
    end_offset = min(len(data), start_offset + max_bytes)
    lines: list[str] = []

    for off in range(start_offset, end_offset, 16):
        chunk = data[off : min(end_offset, off + 16)]
        hex_part = " ".join(f"{b:02X}" for b in chunk).ljust(47)
        ascii_part = "".join(chr(b) if 32 <= b <= 126 else "." for b in chunk)
        lines.append(f"0x{off:06X} | {hex_part} | {ascii_part}")

    if end_offset < len(data):
        lines.append(
            f"... (총 {len(data):,} bytes 중 0x{start_offset:06X}~0x{end_offset:06X} 표시, 나머지 {len(data) - end_offset:,} bytes 생략)"
        )
    return "\n".join(lines)


def extract_clean_strings(data: bytes, min_len: int = 3) -> list[tuple[int, str]]:
    """파일에서 깨진 문자 없이 읽을 수 있는 문자열 목록을 오프셋과 함께 추출합니다."""
    text = data.decode("cp949", errors="replace").replace("\ufffd", "\n")
    ratio = len(data) / max(1, len(text))

    results: list[tuple[int, str]] = []
    seen: set[str] = set()

    for m in CLEAN_TOKEN_RE.finditer(text):
        token = m.group(0).strip()
        if len(token) < min_len:
            continue
        # 순수 숫자만 있는 짧은 잡음은 제외(단, 땅-305 같은 형태는 이미 매치됨)
        if token.isdigit() and len(token) <= 3:
            continue
        if token not in seen:
            seen.add(token)
            approx_off = int(m.start() * ratio)
            results.append((approx_off, token))

    return results


def convert_trv_to_readable_txt(
    input_file: Path,
    out_txt: Path,
    dump_bytes: int = 65536,
    dump_from_tail: bool = False,
) -> None:
    data = input_file.read_bytes()
    size = len(data)

    u32_words = [
        struct.unpack("<I", data[i : i + 4])[0]
        for i in range(0, min(size - (size % 4), 64), 4)
    ]

    text_cp949 = data.decode("cp949", errors="replace")
    land_matches = list(re.finditer(r"땅-\d+", text_cp949))
    clean_strings = extract_clean_strings(data, min_len=3)

    lines: list[str] = []
    lines.append("=" * 90)
    lines.append(f"TR 맵 파일 텍스트 변환 리포트 (깨짐 문자 정제본): {input_file.name}")
    lines.append(f"원본 경로: {input_file}")
    lines.append(f"파일 크기: {size:,} bytes (0x{size:06X})")
    lines.append(f"앞 64바이트 HEX: {data[:64].hex(' ')}")
    lines.append(f"앞 uint32 워드(최대 16개): {u32_words}")
    lines.append("=" * 90)

    lines.append(f"\n[1] '땅-<번호>' 항목 요약 (총 {len(land_matches)}개)")
    for idx, m in enumerate(land_matches):
        land_id = m.group(0)
        raw_ctx = text_cp949[max(0, m.start() - 12) : min(len(text_cp949), m.end() + 28)]
        cleaned_ctx = sanitize_text_clean(raw_ctx)
        lines.append(f"  #{idx:03d} {land_id:<8} | 주변 정제: {cleaned_ctx}")

    lines.append(f"\n[2] 정제된 읽을 수 있는 문자열 목록 (고유 {len(clean_strings)}개, 상위 500개 표시)")
    for off, s in clean_strings[:500]:
        lines.append(f"  @0x{off:06X} | {s}")

    start_off = max(0, size - dump_bytes) if dump_from_tail else 0
    lines.append(f"\n[3] HEX + 순수 ASCII 덤프 (시작: 0x{start_off:06X}, 크기: {min(size, dump_bytes):,} bytes)")
    lines.append(format_hex_ascii_dump(data, max_bytes=dump_bytes, start_offset=start_off))

    out_txt.write_text("\n".join(lines), encoding="utf-8")
    print(f"정제 변환 완료 -> {out_txt} ({out_txt.stat().st_size:,} bytes)")


def main() -> None:
    default_trv = Path(r"C:\Users\junp8\Desktop\tr_sim_project\map list\returns\blockhellreturns.trv")
    parser = argparse.ArgumentParser(description=".trv 파일을 깨짐 없이 읽기 쉬운 .txt 리포트로 변환")
    parser.add_argument("input_file", nargs="?", type=Path, default=default_trv, help="변환할 .trv 파일 경로")
    parser.add_argument("-o", "--out", type=Path, default=None, help="저장할 .txt 파일 경로")
    parser.add_argument("--dump-bytes", type=int, default=65536, help="HEX+ASCII 덤프 바이트 수(기본 65536)")
    parser.add_argument("--tail", action="store_true", help="파일 뒷부분 위주로 덤프")
    args = parser.parse_args()

    if not args.input_file.exists():
        raise FileNotFoundError(f"파일을 찾을 수 없습니다: {args.input_file}")

    out_path = args.out or args.input_file.with_name(f"{args.input_file.stem}_readable.txt")
    convert_trv_to_readable_txt(
        input_file=args.input_file,
        out_txt=out_path,
        dump_bytes=args.dump_bytes,
        dump_from_tail=args.tail,
    )


if __name__ == "__main__":
    main()