# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Configuration serialized by launchers and consumed by the benchmark worker."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

try:
    from swe_kernel_bench.output_layout import OutputLayout, parse_output_layouts
except ModuleNotFoundError:
    from output_layout import OutputLayout, parse_output_layouts


@dataclass
class BenchmarkConfig:
    """The single home for a run's timing/correctness defaults. The driver passes these
    into the benchmark_solo/benchmark_paired primitives (which require the counts)."""
    entry_name: str
    impl: str
    quick: bool
    results_dir: str
    # The launcher supplies the scoring baseline so driver logs and host reports agree.
    source_baseline: str
    # None selects all source compilation modes; an empty list selects none.
    source_compile_modes: list[str] | None = None
    # Non-pytorch sources skip compilation baselines to avoid dispatch overhead.
    source_type: str | None = None
    output_layouts: list[OutputLayout] = field(default_factory=list)
    num_warmup: int = 10
    num_iters: int = 100  # match KernelBench's 100 perf trials
    discard_first: int = 1
    n_correctness: int = 10
    seed: int = 42
    device: str = "cuda"
    output: str | None = None
    # Extractor self-verification: compile + correctness (target vs source), skipping all timing.
    # Used by the extraction loop's verify tool; quick selects QUICK_WORKLOADS.
    correctness_only: bool = False
    # Candidate-only layout validation can run without a CPU-compatible reference.
    output_layouts_only: bool = False
    workload_names: list[str] | None = None
    # Skip timing the source baseline in a paired solution run. Set from
    # config.SKIP_PAIRED_SOURCE_BASELINE by the job launcher for solution jobs only; source-vs-gold
    # validation still runs, only source timing is dropped. The row then omits source_baseline_* and
    # reports target/solution speedups as None, exactly like the source-OOM path.
    skip_source_baseline: bool = False

    def __post_init__(self) -> None:
        self.output_layouts = parse_output_layouts(self.output_layouts)

    @classmethod
    def load(cls, path: Path) -> "BenchmarkConfig":
        config = cls(**json.loads(path.read_text()))
        if not config.correctness_only and not config.output_layouts_only and config.source_type is None:
            raise ValueError("source_type is required for a timing run")
        return config

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self)))
