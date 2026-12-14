"""Remote driver wrapper — single entry point for running any benchmark entry on a cluster.

The job launcher prepends --data-dir and --results-dir to the command. This wrapper:
1. Parses all CLI arguments into a BenchmarkConfig dataclass
2. Calls driver_utils.run_entry with the config
3. Writes a failure results.json if the driver raises an exception
"""

import json
import sys
import traceback
from dataclasses import dataclass, field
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
    # Which source option the driver's printed table and average are measured against
    # (config.SOURCE_BASELINE, passed by the job launcher). A CLI argument rather
    # than an import because config.py is not among the files uploaded to the cluster, and
    # required rather than defaulted so a printed speedup cannot mean different things
    # depending on how the job was launched.
    source_baseline: str
    # Source-baseline compile modes (None => all). From metadata.yaml via a CLI arg, like
    # source_baseline, since metadata.yaml is not uploaded to the cluster.
    source_compile_modes: list[str] | None = None
    # The entry's source_type ("pytorch"/"triton"/"cuda"/"cupy"), from EntryMetadata via
    # the job launcher. Crosses the SSH boundary as a CLI arg for the same reason as
    # source_baseline (config.py is not uploaded). A non-pytorch source is always measured against
    # its direct timing regardless of source_baseline, so the driver skips the torch.compile passes
    # for it (bench_utils.effective_baseline_mode). Required for any run that times a baseline
    # (enforced in _parse_args) so a non-pytorch source cannot be silently scored as pytorch; only a
    # --correctness-only run, which times nothing, may omit it.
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
    # Used by the extraction loop's verify tool, which runs the full workload set; --quick narrows
    # it to QUICK_WORKLOADS for a fast manual smoke check.
    correctness_only: bool = False
    # Candidate-only layout validation can run without a CPU-compatible reference.
    output_layouts_only: bool = False
    workload_names: list[str] | None = None
    # Skip timing the source baseline in a paired (--impl solution) run. Set from
    # config.SKIP_PAIRED_SOURCE_BASELINE by the job launcher for solution jobs only; source-vs-gold
    # validation still runs, only source timing is dropped. The row then omits source_baseline_* and
    # reports target/solution speedups as None, exactly like the source-OOM path.
    skip_source_baseline: bool = False

    def __post_init__(self) -> None:
        self.output_layouts = parse_output_layouts(self.output_layouts)


def _write_failure(results_dir: str | None, error_msg: str) -> None:
    if not results_dir:
        return
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    target_file = results_path / "results.json"
    target_file.write_text(json.dumps({
        "status": "failed",
        "error_msg": error_msg,
    }))


def _parse_args() -> BenchmarkConfig:
    parsed: dict = {"quick": False}

    args_iter = iter(sys.argv[1:])
    for arg in args_iter:
        if arg == "--entry":
            parsed["entry_name"] = next(args_iter)
        elif arg == "--impl":
            parsed["impl"] = next(args_iter)
        elif arg == "--quick":
            parsed["quick"] = True
        elif arg == "--correctness-only":
            parsed["correctness_only"] = True
        elif arg == "--check-only":
            print("ERROR: --check-only was renamed to --correctness-only", file=sys.stderr)
            sys.exit(1)
        elif arg == "--skip-source-baseline":
            parsed["skip_source_baseline"] = True
        elif arg == "--num-warmup":
            parsed["num_warmup"] = int(next(args_iter))
        elif arg == "--num-iters":
            parsed["num_iters"] = int(next(args_iter))
        elif arg == "--n-correctness":
            parsed["n_correctness"] = int(next(args_iter))
        elif arg == "--seed":
            parsed["seed"] = int(next(args_iter))
        elif arg == "--device":
            parsed["device"] = next(args_iter)
        elif arg == "--source-baseline":
            parsed["source_baseline"] = next(args_iter)
        elif arg == "--source-compile-modes":
            # Comma-separated labels; the job launcher only passes the flag when the entry narrows the set.
            parsed["source_compile_modes"] = next(args_iter).split(",")
        elif arg == "--source-type":
            parsed["source_type"] = next(args_iter)
        elif arg == "--output-layouts":
            parsed["output_layouts"] = json.loads(next(args_iter))
        elif arg == "--results-dir":
            parsed["results_dir"] = next(args_iter)
        elif arg == "--output":
            parsed["output"] = next(args_iter)
        elif arg == "--data-dir":
            next(args_iter)  # consumed but unused

    for required in ("entry_name", "impl", "results_dir", "source_baseline"):
        if required not in parsed:
            print(f"ERROR: --{required.replace('_', '-')} is required", file=sys.stderr)
            sys.exit(1)
    # A timing run must declare the source type so a non-pytorch source cannot be silently scored
    # against a torch.compile baseline. A --correctness-only run times nothing and needs no baseline.
    if not parsed.get("correctness_only") and "source_type" not in parsed:
        print("ERROR: --source-type is required (except with --correctness-only)", file=sys.stderr)
        sys.exit(1)

    return BenchmarkConfig(**parsed)


def main():
    config = _parse_args()

    try:
        from nvrtc_patch import apply as apply_nvrtc_patch
        apply_nvrtc_patch()
    except Exception:
        pass

    try:
        from driver_utils import run_entry
        run_entry(config)
    except Exception as exc:
        tb = traceback.format_exc()
        # A failed diagnostic stream must not discard the benchmark's error record.
        _write_failure(config.results_dir, f"{type(exc).__name__}: {exc}\n{tb}")
        print(f"DRIVER EXCEPTION: {exc}\n{tb}", file=sys.stderr)


if __name__ == "__main__":
    main()
