"""Infrastructure fingerprint for benchmark result invalidation."""

from __future__ import annotations

import hashlib
from pathlib import Path

try:
    from swe_kernel_bench import output_layout
except ImportError:
    import output_layout

_INFRA_FILES = ("bench_utils.py", "driver_utils.py", "benchmark_config.py", "benchmark_worker.py", "output_layout.py")


def infra_files() -> tuple[Path, ...]:
    """The sources the fingerprint is computed over, in hashing order.

    Exposed so a caller that reports a fingerprint mismatch can say when these files last changed
    without keeping its own copy of the list.
    """
    infra_dir = Path(__file__).resolve().parent
    return tuple(
        Path(output_layout.__file__) if filename == "output_layout.py" else infra_dir / filename
        for filename in sorted(_INFRA_FILES)
    )


def compute_infra_fingerprint() -> str:
    """SHA-256 (first 16 hex chars) of the shared benchmarking infrastructure sources.

    Recorded with every result so the audit system can spot results produced by different
    timing/correctness/memory-profiling logic: any edit to these files changes the digest
    and invalidates prior results. Add a file here if it can affect measurements.
    """
    hasher = hashlib.sha256()
    for filepath in infra_files():
        if filepath.exists():
            # Package relocation preserves measurement identity; timing-code edits still change it.
            source = filepath.read_bytes().replace(b"swe_kernel_bench_harness.", b"swe_kernel_bench.")
            hasher.update(source)
    return hasher.hexdigest()[:16]
