"""Benchmark settings and GPU identity shared by runners and result readers."""

import os


# Jobs that never finish must be cancelled so they cannot block the batch indefinitely.
BENCHMARK_JOB_TIMEOUT_SECONDS = int(os.environ.get("BENCHMARK_JOB_TIMEOUT_SECONDS", 3600))

# Minimum gold (target) mean speedup over source for an entry to pass the
# benchmark gate. Entries with target mean speedup >= this value are benchmark
# candidates; below it, solution generation/benchmarking is skipped. This is the
# single source of truth for the gate threshold — do not hardcode it elsewhere.
GATE_MIN_SPEEDUP = 1.0

# How close to the gold target a solution must get, as a percentage of gold speed, to count as
# having REPRODUCED the PR's optimization. Correctness is a separate, prior condition. Lives here
# rather than in leaderboard_scoring.py because benchmark_entry.reproduced_gold is the other reader and
# leaderboard_scoring imports benchmark_entry — a constant in a leaf module serves both.
REPRODUCTION_THRESHOLD = 1.00  # raw solution_vs_gold_speedup ratio (1.00 = matches or beats gold speed)

# Which source timing the speedup is measured against, everywhere downstream (gate,
# UI, manifest, analysis). The driver records the direct (uncompiled) source and every
# torch.compile mode as RAW timings; this only selects which is treated as "the source baseline"
# when deriving speedups, so changing it needs no re-benchmark. See BenchmarkEntry.
#   "direct"          — the source invoked as written, uncompiled (benchmark_solo(source_fn))
#   "compile_default" — torch.compile(default), direct fallback if compile failed or was not timed
#   "min_source"      — fastest of direct + all compile modes (most conservative)
#
# compile_default, not direct, because the gate's question is "is this kernel worth solving" and a
# speedup a reader could get by typing `torch.compile` does not make it one. A direct denominator
# would credit the target with the compiler's win as well as its own. compile_default sits between
# that and min_source: `torch.compile` with no tuning is what a reader would actually reach for,
# whereas min_source also demands the target beat max-autotune, a stronger claim than the benchmark
# makes. Where no compile_default timing exists the speedup falls back to the direct denominator
# (bench_utils.resolve_baseline_ms) — a compile failure worth reading, not a baseline choice.
#
# This mode applies only to a pytorch source. torch.compile cannot accelerate a hand-written
# CUDA/Triton/cupy kernel — it only wraps it in dispatch overhead — so a non-pytorch source is
# always measured against its direct timing regardless of this setting, both at read time and by
# skipping the compile passes at measurement time (bench_utils.effective_baseline_mode).
SOURCE_BASELINE = "compile_default"
VALID_SOURCE_BASELINES = {"direct", "compile_default", "min_source"}

# Entry `architecture` -> minimum GPU arch level required to run it.
ENTRY_ARCH_MIN_LEVEL = {
    "sm70+": 70,
    "sm75+": 75,
    "sm80+": 80,
    "sm90+": 90,
    "sm100+": 100,
}


def gpu_token_from_device(device: str | None) -> str | None:
    """Map a benchmark run's recorded device string (e.g. 'NVIDIA A100-SXM4-80GB',
    'NVIDIA H100 80GB HBM3') to its tier token. Substring match on the chip family, since the
    device string spelling differs from the configured GPU model. None for 'N/A' or an unknown device."""
    if not device:
        return None
    upper = device.upper()
    for family, token in (("V100", "v100"), ("A100", "a100"), ("H100", "h100"), ("B200", "b200")):
        if family in upper:
            return token
    return None
