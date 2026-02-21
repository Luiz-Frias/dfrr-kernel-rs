#!/usr/bin/env python3
"""Parse samply Firefox-profiler JSON into an interpretable C1 report.

This parser focuses on DFRR search hot-path signals:
- DFRR-internal sample share
- materialization/bookkeeping share within DFRR samples
- allocation share within DFRR samples
- distance-computation share within DFRR samples

It supports unsymbolicated samply outputs by symbolizing main-binary frame offsets
with `atos` (macOS) and demangling Rust symbols with `rustfilt` when available.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

HEX_NAME_RE = re.compile(r"^0x[0-9a-fA-F]+$")
RUST_MANGLED_RE = re.compile(r"(_R[A-Za-z0-9_]+)")

# Stack-level markers for classifying DFRR context and subcategories.
DFRR_MARKERS = (
    "dfrr::search::",
    "dfrr_search_with_strategy",
)
MATERIALIZATION_MARKERS = (
    "bucketedfrontier",
    "push_with_rank",
    "pull_small",
    "median_split",
    "requeue_live_entry",
    "bestcandidates",
    "candidate_views",
    "insert_candidate",
    "partition_point",
    "vec::insert",
    "btreeset",
    "hashmap",
    "sort",
    "memmove",
    "memcpy",
    "bzero",
)
ALLOCATION_MARKERS = (
    "malloc",
    "free",
    "realloc",
    "__rust_alloc",
    "__rust_dealloc",
    "alloc::alloc",
    "alloc::raw_vec",
    "reserve",
    "grow_amortized",
)
DISTANCE_MARKERS = (
    "cosine_distance",
    "distance_eval",
    "distance",
    "dot",
    "inner_product",
)


@dataclass(frozen=True)
class FrameView:
    text: str
    lib: str | None


@dataclass
class Report:
    profile_path: str
    thread_name: str
    thread_index: int
    sample_interval_ms: float
    total_samples: int
    dfrr_samples: int
    materialization_samples: int
    allocation_samples: int
    distance_samples: int
    materialization_pct: float
    allocation_pct: float
    distance_pct: float
    dfrr_wall_ms: float
    materialization_wall_ms: float
    allocation_wall_ms: float
    distance_wall_ms: float
    top_dfrr_frames: list[tuple[str, int]]
    trigger_threshold_materialization_pct: float
    trigger_threshold_allocation_pct: float
    trigger_passed: bool
    baseline_materialization_pct: float | None
    baseline_dfrr_wall_ms: float | None
    baseline_reduction_materialization_pct: float | None
    baseline_reduction_dfrr_wall_pct: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "profile_path": self.profile_path,
            "thread_name": self.thread_name,
            "thread_index": self.thread_index,
            "sample_interval_ms": self.sample_interval_ms,
            "total_samples": self.total_samples,
            "dfrr_samples": self.dfrr_samples,
            "materialization_samples": self.materialization_samples,
            "allocation_samples": self.allocation_samples,
            "distance_samples": self.distance_samples,
            "materialization_pct": self.materialization_pct,
            "allocation_pct": self.allocation_pct,
            "distance_pct": self.distance_pct,
            "dfrr_wall_ms": self.dfrr_wall_ms,
            "materialization_wall_ms": self.materialization_wall_ms,
            "allocation_wall_ms": self.allocation_wall_ms,
            "distance_wall_ms": self.distance_wall_ms,
            "top_dfrr_frames": [
                {"frame": frame, "samples": count}
                for frame, count in self.top_dfrr_frames
            ],
            "trigger_threshold_materialization_pct": self.trigger_threshold_materialization_pct,
            "trigger_threshold_allocation_pct": self.trigger_threshold_allocation_pct,
            "trigger_passed": self.trigger_passed,
            "baseline_materialization_pct": self.baseline_materialization_pct,
            "baseline_dfrr_wall_ms": self.baseline_dfrr_wall_ms,
            "baseline_reduction_materialization_pct": self.baseline_reduction_materialization_pct,
            "baseline_reduction_dfrr_wall_pct": self.baseline_reduction_dfrr_wall_pct,
        }


def _run(cmd: list[str], stdin: str | None = None) -> tuple[int, str, str]:
    proc = subprocess.run(
        cmd,
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr


def _pick_thread(profile: dict[str, Any], thread_name: str | None, thread_index: int | None) -> tuple[int, dict[str, Any]]:
    threads = profile.get("threads") or []
    if not threads:
        raise ValueError("profile has no threads")
    if thread_index is not None:
        if thread_index < 0 or thread_index >= len(threads):
            raise ValueError(
                f"thread index {thread_index} out of bounds (threads={len(threads)})"
            )
        return thread_index, threads[thread_index]

    if thread_name:
        for i, thread in enumerate(threads):
            if str(thread.get("name", "")).lower() == thread_name.lower():
                return i, thread

    # Fallback: prefer declared main thread if present.
    for i, thread in enumerate(threads):
        if bool(thread.get("isMainThread")):
            return i, thread

    return 0, threads[0]


def _safe_array(table: dict[str, Any], key: str) -> list[Any]:
    values = table.get(key)
    if not isinstance(values, list):
        return []
    return values


def _string_at(strings: list[str], idx: int | None) -> str | None:
    if idx is None or idx < 0 or idx >= len(strings):
        return None
    return strings[idx]


def _build_resource_to_lib_name(thread: dict[str, Any], libs: list[dict[str, Any]]) -> list[str | None]:
    resource = thread.get("resourceTable") or {}
    resource_libs = _safe_array(resource, "lib")
    out: list[str | None] = [None] * len(resource_libs)
    for resource_idx, lib_idx in enumerate(resource_libs):
        if lib_idx is None or lib_idx < 0 or lib_idx >= len(libs):
            continue
        lib = libs[lib_idx]
        lib_name = lib.get("debugName") or lib.get("name") or lib.get("path")
        out[resource_idx] = str(lib_name) if lib_name is not None else None
    return out


def _collect_symbolization_targets(
    thread: dict[str, Any],
    resource_to_lib: list[str | None],
    target_debug_name: str | None,
) -> dict[int, int]:
    """Return frame_idx -> frame_offset for candidate frames to symbolize with atos."""
    if not target_debug_name:
        return {}

    frame = thread.get("frameTable") or {}
    func = thread.get("funcTable") or {}
    strings = thread.get("stringArray") or []

    frame_len = int(frame.get("length") or 0)
    frame_func = _safe_array(frame, "func")
    frame_addr = _safe_array(frame, "address")

    func_name = _safe_array(func, "name")
    func_resource = _safe_array(func, "resource")

    targets: dict[int, int] = {}
    for frame_idx in range(frame_len):
        if frame_idx >= len(frame_func):
            continue
        func_idx = frame_func[frame_idx]
        if func_idx is None or func_idx < 0:
            continue
        if func_idx >= len(func_name):
            continue

        name_idx = func_name[func_idx]
        name = _string_at(strings, name_idx)
        if not name or not HEX_NAME_RE.match(name):
            continue

        if func_idx >= len(func_resource):
            continue
        resource_idx = func_resource[func_idx]
        if resource_idx is None or resource_idx < 0 or resource_idx >= len(resource_to_lib):
            continue
        lib_name = resource_to_lib[resource_idx]
        if lib_name != target_debug_name:
            continue

        if frame_idx >= len(frame_addr):
            continue
        addr = frame_addr[frame_idx]
        if addr is None:
            continue
        try:
            addr_int = int(addr)
        except (TypeError, ValueError):
            continue
        targets[frame_idx] = addr_int

    return targets


def _symbolize_with_atos(
    binary: Path,
    addresses: list[int],
    arch: str,
    load_base: int,
) -> dict[int, str]:
    if not addresses:
        return {}
    if not binary.is_file():
        return {}

    abs_addrs = [hex(load_base + addr) for addr in addresses]
    cmd = ["atos", "-o", str(binary), "-arch", arch, *abs_addrs]
    code, stdout, _stderr = _run(cmd)
    if code != 0:
        return {}

    lines = [line.strip() for line in stdout.splitlines()]
    if len(lines) != len(addresses):
        return {}

    mapping: dict[int, str] = {}
    for rel_addr, symbol in zip(addresses, lines, strict=True):
        mapping[rel_addr] = symbol if symbol else hex(rel_addr)
    return mapping


def _demangle_lines(lines: list[str]) -> dict[str, str]:
    tokens: list[str] = []
    seen = set()
    for line in lines:
        for token in RUST_MANGLED_RE.findall(line):
            if token not in seen:
                seen.add(token)
                tokens.append(token)

    if not tokens:
        return {}

    code, stdout, _stderr = _run(["rustfilt"], stdin="\n".join(tokens) + "\n")
    if code != 0:
        return {}

    demangled = [line.strip() for line in stdout.splitlines()]
    if len(demangled) != len(tokens):
        return {}

    return {mangled: plain for mangled, plain in zip(tokens, demangled, strict=True)}


def _make_frame_resolver(
    profile: dict[str, Any],
    thread: dict[str, Any],
    binary: Path | None,
    binary_debug_name: str | None,
    arch: str,
    load_base: int,
) -> tuple[callable[[int], FrameView], dict[int, str]]:
    libs = profile.get("libs") or []
    strings = thread.get("stringArray") or []
    frame = thread.get("frameTable") or {}
    func = thread.get("funcTable") or {}

    resource_to_lib = _build_resource_to_lib_name(thread, libs)

    frame_func = _safe_array(frame, "func")
    frame_addr = _safe_array(frame, "address")
    func_name = _safe_array(func, "name")
    func_resource = _safe_array(func, "resource")

    frame_symbolized: dict[int, str] = {}
    if binary is not None:
        targets = _collect_symbolization_targets(thread, resource_to_lib, binary_debug_name)
        by_addr = _symbolize_with_atos(binary, sorted(set(targets.values())), arch, load_base)
        frame_symbolized = {
            frame_idx: by_addr[addr]
            for frame_idx, addr in targets.items()
            if addr in by_addr
        }

        demangle_map = _demangle_lines(list(frame_symbolized.values()))
        if demangle_map:
            frame_symbolized = {
                frame_idx: _replace_mangled_tokens(symbol, demangle_map)
                for frame_idx, symbol in frame_symbolized.items()
            }

    def resolve_frame(frame_idx: int) -> FrameView:
        lib_name: str | None = None
        text: str = f"frame:{frame_idx}"

        if frame_idx < len(frame_func):
            func_idx = frame_func[frame_idx]
        else:
            func_idx = None

        if func_idx is not None and func_idx >= 0:
            if func_idx < len(func_name):
                name_idx = func_name[func_idx]
                raw_name = _string_at(strings, name_idx)
                if raw_name:
                    text = raw_name

            if func_idx < len(func_resource):
                resource_idx = func_resource[func_idx]
                if (
                    resource_idx is not None
                    and resource_idx >= 0
                    and resource_idx < len(resource_to_lib)
                ):
                    lib_name = resource_to_lib[resource_idx]

        symbolized = frame_symbolized.get(frame_idx)
        if symbolized:
            text = symbolized

        if text.startswith("_R"):
            demangle_map = _demangle_lines([text])
            text = _replace_mangled_tokens(text, demangle_map)

        return FrameView(text=text, lib=lib_name)

    return resolve_frame, frame_symbolized


def _replace_mangled_tokens(text: str, demangle_map: dict[str, str]) -> str:
    out = text
    for mangled, plain in demangle_map.items():
        out = out.replace(mangled, plain)
    return out


def _iter_stack_frames(thread: dict[str, Any], resolve_frame: callable[[int], FrameView]):
    samples = thread.get("samples") or {}
    stacks = _safe_array(samples, "stack")

    stack_table = thread.get("stackTable") or {}
    stack_prefix = _safe_array(stack_table, "prefix")
    stack_frame = _safe_array(stack_table, "frame")

    cache: dict[int, list[FrameView]] = {}

    for stack_idx in stacks:
        if stack_idx is None or stack_idx < 0:
            yield []
            continue
        if stack_idx in cache:
            yield cache[stack_idx]
            continue

        chain: list[FrameView] = []
        cursor = stack_idx
        while cursor is not None and cursor >= 0:
            if cursor >= len(stack_frame):
                break
            frame_idx = stack_frame[cursor]
            if frame_idx is not None and frame_idx >= 0:
                chain.append(resolve_frame(frame_idx))

            if cursor >= len(stack_prefix):
                break
            cursor = stack_prefix[cursor]

        # Keep leaf -> root ordering for top-frame attribution.
        cache[stack_idx] = chain
        yield chain


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    return any(marker in text for marker in markers)


def _is_dfrr_query_frame(text: str) -> bool:
    # Keep query-path attribution strict to avoid mixing graph-build helper
    # symbols (for example `build::search_level`) into DFRR time.
    return "dfrr::search::" in text and "::build::" not in text


def _classify_sample(frames: list[FrameView]) -> tuple[bool, bool, bool, bool, str | None]:
    if not frames:
        return False, False, False, False, None

    lowered = []
    for frame in frames:
        lib = frame.lib.lower() if frame.lib else ""
        lowered.append(f"{frame.text.lower()} || {lib}")
    stack_text = " | ".join(lowered)

    is_dfrr = any(_is_dfrr_query_frame(frame.text.lower()) for frame in frames)
    if not is_dfrr:
        return False, False, False, False, None

    materialization = _contains_any(stack_text, MATERIALIZATION_MARKERS)
    allocation = _contains_any(stack_text, ALLOCATION_MARKERS) or (
        "libsystem_malloc" in stack_text
    )
    distance = _contains_any(stack_text, DISTANCE_MARKERS)

    # Attribute one top frame for hotspot reporting: first DFRR-ish leaf frame.
    top_frame = None
    for frame in frames:
        text = frame.text
        low = text.lower()
        if _is_dfrr_query_frame(low):
            top_frame = text
            break
    if top_frame is None and frames:
        top_frame = frames[0].text

    return is_dfrr, materialization, allocation, distance, top_frame


def _pct(numerator: int, denominator: int) -> float:
    if denominator <= 0:
        return 0.0
    return (100.0 * float(numerator)) / float(denominator)


def parse_profile(args: argparse.Namespace) -> Report:
    with Path(args.profile).open("r", encoding="utf-8") as fh:
        profile = json.load(fh)

    thread_index, thread = _pick_thread(profile, args.thread_name, args.thread_index)

    meta = profile.get("meta") or {}
    interval = float(meta.get("interval") or 1.0)

    binary: Path | None = None
    binary_debug_name: str | None = args.binary_debug_name
    if args.binary:
        binary = Path(args.binary)
        if binary_debug_name is None:
            binary_debug_name = binary.name

    resolve_frame, _symbolized = _make_frame_resolver(
        profile,
        thread,
        binary=binary,
        binary_debug_name=binary_debug_name,
        arch=args.arch,
        load_base=int(args.load_base, 0),
    )

    samples = _safe_array(thread.get("samples") or {}, "stack")
    total_samples = len(samples)

    dfrr_samples = 0
    materialization_samples = 0
    allocation_samples = 0
    distance_samples = 0
    top_frames = Counter()

    for stack_frames in _iter_stack_frames(thread, resolve_frame):
        is_dfrr, is_materialization, is_allocation, is_distance, top_frame = _classify_sample(
            stack_frames
        )
        if not is_dfrr:
            continue

        dfrr_samples += 1
        if is_materialization:
            materialization_samples += 1
        if is_allocation:
            allocation_samples += 1
        if is_distance:
            distance_samples += 1
        if top_frame:
            top_frames[top_frame] += 1

    materialization_pct = _pct(materialization_samples, dfrr_samples)
    allocation_pct = _pct(allocation_samples, dfrr_samples)
    distance_pct = _pct(distance_samples, dfrr_samples)

    dfrr_wall_ms = dfrr_samples * interval
    materialization_wall_ms = materialization_samples * interval
    allocation_wall_ms = allocation_samples * interval
    distance_wall_ms = distance_samples * interval

    trigger_passed = (
        materialization_pct >= args.materialization_threshold
        or allocation_pct >= args.allocation_threshold
    )

    baseline_reduction_materialization_pct = None
    if args.baseline_materialization_pct is not None and args.baseline_materialization_pct > 0:
        baseline_reduction_materialization_pct = (
            (args.baseline_materialization_pct - materialization_pct)
            / args.baseline_materialization_pct
            * 100.0
        )

    baseline_reduction_dfrr_wall_pct = None
    if args.baseline_dfrr_wall_ms is not None and args.baseline_dfrr_wall_ms > 0:
        baseline_reduction_dfrr_wall_pct = (
            (args.baseline_dfrr_wall_ms - dfrr_wall_ms) / args.baseline_dfrr_wall_ms * 100.0
        )

    return Report(
        profile_path=str(args.profile),
        thread_name=str(thread.get("name", "thread")),
        thread_index=thread_index,
        sample_interval_ms=interval,
        total_samples=total_samples,
        dfrr_samples=dfrr_samples,
        materialization_samples=materialization_samples,
        allocation_samples=allocation_samples,
        distance_samples=distance_samples,
        materialization_pct=materialization_pct,
        allocation_pct=allocation_pct,
        distance_pct=distance_pct,
        dfrr_wall_ms=dfrr_wall_ms,
        materialization_wall_ms=materialization_wall_ms,
        allocation_wall_ms=allocation_wall_ms,
        distance_wall_ms=distance_wall_ms,
        top_dfrr_frames=top_frames.most_common(args.top_frames),
        trigger_threshold_materialization_pct=args.materialization_threshold,
        trigger_threshold_allocation_pct=args.allocation_threshold,
        trigger_passed=trigger_passed,
        baseline_materialization_pct=args.baseline_materialization_pct,
        baseline_dfrr_wall_ms=args.baseline_dfrr_wall_ms,
        baseline_reduction_materialization_pct=baseline_reduction_materialization_pct,
        baseline_reduction_dfrr_wall_pct=baseline_reduction_dfrr_wall_pct,
    )


def print_human(report: Report) -> None:
    status = "PASSED" if report.trigger_passed else "FAILED"
    threshold_ratio = (
        report.materialization_pct / report.trigger_threshold_materialization_pct
        if report.trigger_threshold_materialization_pct > 0
        else 0.0
    )

    print("---")
    print("Profile Analysis Results")
    print()
    print("Summary")
    print()
    print(
        f"The C1 decision gate is {status}. "
        f"Candidate materialization consumes {report.materialization_pct:.1f}% "
        f"of DFRR search time ({threshold_ratio:.1f}x the "
        f"{report.trigger_threshold_materialization_pct:.1f}% threshold)."
    )
    print()
    print("Profile Details")
    print()
    print(f"- Profile: {report.profile_path}")
    print(f"- Thread: #{report.thread_index} ({report.thread_name})")
    print(f"- Sampling interval: {report.sample_interval_ms:.3f} ms")
    print(f"- Total thread samples: {report.total_samples:,}")
    print(f"- DFRR-attributed samples: {report.dfrr_samples:,}")
    print()
    print("DFRR Time Breakdown")
    print()
    print(
        f"- Materialization: {report.materialization_samples:,} samples "
        f"({report.materialization_pct:.1f}%, {report.materialization_wall_ms:.1f} ms)"
    )
    print(
        f"- Allocation: {report.allocation_samples:,} samples "
        f"({report.allocation_pct:.1f}%, {report.allocation_wall_ms:.1f} ms)"
    )
    print(
        f"- Distance: {report.distance_samples:,} samples "
        f"({report.distance_pct:.1f}%, {report.distance_wall_ms:.1f} ms)"
    )
    print(f"- Total DFRR wall-time estimate: {report.dfrr_wall_ms:.1f} ms")

    if (
        report.baseline_materialization_pct is not None
        and report.baseline_reduction_materialization_pct is not None
    ):
        print()
        print("Baseline Comparison")
        print()
        print(
            f"- Materialization baseline: {report.baseline_materialization_pct:.1f}% "
            f"-> current {report.materialization_pct:.1f}% "
            f"({report.baseline_reduction_materialization_pct:+.1f}% reduction)"
        )
    if report.baseline_dfrr_wall_ms is not None and report.baseline_reduction_dfrr_wall_pct is not None:
        print(
            f"- DFRR wall baseline: {report.baseline_dfrr_wall_ms:.1f} ms "
            f"-> current {report.dfrr_wall_ms:.1f} ms "
            f"({report.baseline_reduction_dfrr_wall_pct:+.1f}% reduction)"
        )

    print()
    print("Top DFRR Frames")
    print()
    for frame, count in report.top_dfrr_frames:
        pct = _pct(count, report.dfrr_samples)
        print(f"- {count:>6} samples ({pct:>5.1f}%): {frame}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Parse samply profile JSON into DFRR C1 materialization report"
    )
    parser.add_argument("profile", type=Path, help="Path to samply JSON profile")
    parser.add_argument("--thread-name", default="main", help="Preferred thread name")
    parser.add_argument("--thread-index", type=int, default=None, help="Explicit thread index")
    parser.add_argument(
        "--binary",
        type=Path,
        default=None,
        help="Path to binary for atos symbolication (macOS)",
    )
    parser.add_argument(
        "--binary-debug-name",
        default=None,
        help="Library debugName in profile that maps to --binary (defaults to binary basename)",
    )
    parser.add_argument("--arch", default="arm64", help="Architecture for atos (default: arm64)")
    parser.add_argument(
        "--load-base",
        default="0x100000000",
        help="Load base for relative frame addresses (default: 0x100000000)",
    )
    parser.add_argument(
        "--materialization-threshold",
        type=float,
        default=3.0,
        help="C1 trigger threshold for materialization pct (default: 3.0)",
    )
    parser.add_argument(
        "--allocation-threshold",
        type=float,
        default=1.0,
        help="C1 trigger threshold for allocation pct (default: 1.0)",
    )
    parser.add_argument(
        "--baseline-materialization-pct",
        type=float,
        default=None,
        help="Optional baseline materialization pct for reduction report",
    )
    parser.add_argument(
        "--baseline-dfrr-wall-ms",
        type=float,
        default=None,
        help="Optional baseline DFRR wall-time ms for reduction report",
    )
    parser.add_argument(
        "--top-frames",
        type=int,
        default=15,
        help="Top attributed DFRR frames to print (default: 15)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        report = parse_profile(args)
    except Exception as exc:  # noqa: BLE001
        print(f"error: failed to parse profile: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    else:
        print_human(report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
