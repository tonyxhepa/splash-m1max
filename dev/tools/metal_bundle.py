#!/usr/bin/env python3
"""Bundle preprocessed Metal 4.0 shader sources into a zero-Xcode SMSB archive.

Supports:
  - Inlining local quoted #include "..." headers with #pragma once tracking,
    while preserving system angle-bracket headers (<metal_stdlib>,
    <MetalPerformancePrimitives/MetalPerformancePrimitives.h>) for the macOS
    runtime Metal compiler.
  - Emitting an SMSB0001 binary bundle (or merging existing bundles) that
    MetalBackend.mm can load natively without Xcode's offline metal tool.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import struct
import sys
from pathlib import Path

MAGIC_V1 = b"SMSB0001"
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"\s*(?://.*)?$')
PRAGMA_ONCE_RE = re.compile(r'^\s*#\s*pragma\s+once\s*(?://.*)?$')


def resolve_include(header: str, current_file: Path, include_dirs: list[Path]) -> Path:
    local = (current_file.parent / header).resolve()
    if local.is_file():
        return local
    for inc in include_dirs:
        candidate = (inc / header).resolve()
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f'Cannot find quoted include "{header}" from {current_file}')


def inline_metal_file(path: Path, include_dirs: list[Path], seen: set[Path] | None = None) -> str:
    if seen is None:
        seen = set()
    resolved = path.resolve()
    lines = resolved.read_text(encoding="utf-8").splitlines(keepends=True)

    has_pragma_once = any(PRAGMA_ONCE_RE.match(line) for line in lines)
    if has_pragma_once:
        if resolved in seen:
            return ""
        seen.add(resolved)

    out: list[str] = []
    for line in lines:
        if PRAGMA_ONCE_RE.match(line):
            continue
        m = INCLUDE_RE.match(line)
        if m:
            inc_path = resolve_include(m.group(1), resolved, include_dirs)
            inlined = inline_metal_file(inc_path, include_dirs, seen)
            if inlined:
                out.append(f"// >>> begin {m.group(1)}\n")
                out.append(inlined)
                if not inlined.endswith("\n"):
                    out.append("\n")
                out.append(f"// <<< end {m.group(1)}\n")
            continue
        out.append(line)
    return "".join(out)


def read_units_from_bundle(path: Path) -> list[tuple[str, bytes]]:
    data = path.read_bytes()
    if len(data) < 16 or data[:8] not in (MAGIC_V1, b"SMSB0002"):
        raise ValueError(f"{path} is not an SMSB bundle")
    unit_count, _flags = struct.unpack_from("<II", data, 8)
    offset = 16
    units: list[tuple[str, bytes]] = []
    for _ in range(unit_count):
        name_len, src_len = struct.unpack_from("<II", data, offset)
        offset += 8
        name = data[offset : offset + name_len].decode("utf-8")
        offset += name_len
        src = data[offset : offset + src_len]
        offset += src_len
        units.append((name, src))
    return units


def write_bundle_v1(out_path: Path, units: list[tuple[str, bytes]], flags: int = 0) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("wb") as f:
        f.write(MAGIC_V1)
        f.write(struct.pack("<II", len(units), flags))
        for name, src in units:
            name_b = name.encode("utf-8")
            f.write(struct.pack("<II", len(name_b), len(src)))
            f.write(name_b)
            f.write(src)
    os.replace(tmp_path, out_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Bundle Metal 4.0 sources for zero-Xcode runtime compilation.")
    parser.add_argument("-I", "--include", action="append", default=[], help="Include search directory")
    parser.add_argument("-D", "--define", action="append", default=[], help="Preprocessor macro (NAME or NAME=VAL)")
    parser.add_argument("--flags", type=int, default=0, help="Bundle flags")
    parser.add_argument("-o", "--output", required=True, help="Output bundle path")
    parser.add_argument("inputs", nargs="+", help="Input .metal or .air/.metallib SMSB files")
    args = parser.parse_args()

    include_dirs = [Path(d).resolve() for d in args.include]
    define_prefix = ""
    for d in args.define:
        if "=" in d:
            k, v = d.split("=", 1)
            define_prefix += f"#define {k} {v}\n"
        else:
            define_prefix += f"#define {d} 1\n"

    units: list[tuple[str, bytes]] = []
    seen_names: set[str] = set()
    for inp in args.inputs:
        p = Path(inp)
        if p.suffix == ".metal":
            src = define_prefix + inline_metal_file(p, include_dirs)
            name = p.as_posix()
            if name not in seen_names:
                seen_names.add(name)
                units.append((name, src.encode("utf-8")))
        else:
            for name, src_b in read_units_from_bundle(p):
                if name not in seen_names:
                    seen_names.add(name)
                    units.append((name, src_b))

    out = Path(args.output)
    write_bundle_v1(out, units, flags=args.flags)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()[:12]
    print(f"Bundled {len(units)} Metal unit(s) -> {out} ({out.stat().st_size // 1024} KiB, sha256={digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
