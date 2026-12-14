"""Shared benchmark driver logic for swe-kernel-bench entries."""

from __future__ import annotations

import importlib
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Literal, Sequence, TYPE_CHECKING

try:
    from swe_kernel_bench.output_layout import output_layout_error
except ModuleNotFoundError:
    from output_layout import output_layout_error

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised only in torch-free test envs
    torch = None  # see bench_utils: import-time optional, required at run time

if TYPE_CHECKING:
    try:
        from swe_kernel_bench_harness.node_driver_wrapper import BenchmarkConfig
    except ImportError:
        from node_driver_wrapper import BenchmarkConfig

try:
    from swe_kernel_bench_harness.bench_utils import (
        DIRECT_BASELINE, OUTCOME_FAULTED, OUTCOME_NOT_ATTEMPTED, OUTCOME_OOM, OUTCOME_RAN,
        all_verified, benchmark_solo, benchmark_paired, check_correctness, clone_args,
        collect_environment, compiled, effective_baseline_mode, ensure_cuda,
        inputs_vary_across_seeds, invoke, make_seeded_input_fn, resolve_baseline_ms,
        rollup_all_correct, solution_correctness_on_gold_workloads, write_results,
    )
except ImportError:
    from bench_utils import (
        DIRECT_BASELINE, OUTCOME_FAULTED, OUTCOME_NOT_ATTEMPTED, OUTCOME_OOM, OUTCOME_RAN,
        all_verified, benchmark_solo, benchmark_paired, check_correctness, clone_args,
        collect_environment, compiled, effective_baseline_mode, ensure_cuda,
        inputs_vary_across_seeds, invoke, make_seeded_input_fn, resolve_baseline_ms,
        rollup_all_correct, solution_correctness_on_gold_workloads, write_results,
    )


_IMPL_FUNC = {"source": "source_impl", "target": "optimized_impl", "solution": "solution_impl"}


@dataclass
class RunContext:
    """Everything one benchmark run needs that is the same for every mode and workload.

    The three run modes (target / solution / correctness-only) differ only in which impl fns
    they exercise, so this bundles the invariant part -- the run's config, where the entry
    lives, the source impl, the workloads to sweep, how to build inputs, and the resolved
    device -- and each mode takes its impl fns separately.

    A plain dataclass, not a pydantic model: this module runs ON the cluster, whose env
    (cluster_setup.BENCHMARK_ENV_DEPS) deliberately has no pydantic.
    """

    config: "BenchmarkConfig"
    entry_dir: Path
    source_fn: Callable
    active_workloads: Sequence
    generate_inputs: Callable
    device_name: str
    # Source-baseline compile modes to time: _COMPILE_MODES, or the subset metadata.yaml narrows to.
    compile_modes: Sequence

# torch.compile baselines timed alongside the direct source for every pytorch-source measurement.
# label -> torch.compile(mode=...) argument (None = default mode). Only compile_default: max-autotune
# re-autotunes per workload shape for hours and its CUDA-graph replay distorts single-call event timing.
_COMPILE_MODES = (
    ("compile_default", None),
)


def _resolve_compile_modes(requested) -> tuple:
    """Source-baseline compile modes: all of _COMPILE_MODES, or the subset `requested` names.

    `requested` is metadata.yaml's `source_compile_modes` (None => all). Direct is always timed
    and not selectable here. An unknown label raises rather than being skipped."""
    if requested is None:
        return _COMPILE_MODES
    known = {label for label, _ in _COMPILE_MODES}
    unknown = [label for label in requested if label not in known]
    if unknown:
        raise ValueError(f"metadata source_compile_modes has unknown mode(s) {unknown}; "
                         f"valid labels are {sorted(known)}")
    selected = set(requested)
    return tuple((label, mode) for label, mode in _COMPILE_MODES if label in selected)


def _baseline_mode(config) -> str:
    """The baseline mode this run reports against — config.source_baseline, forced to the direct
    timing for a non-pytorch source (bench_utils.effective_baseline_mode)."""
    return effective_baseline_mode(config.source_baseline, config.source_type)


def _skip_source_baseline(config) -> bool:
    """Whether this run omits source-baseline timing (config.SKIP_PAIRED_SOURCE_BASELINE, set only
    for solution jobs). getattr-guarded so a config without the field reads as False."""
    return getattr(config, "skip_source_baseline", False)


def _times_compile_baselines(config) -> bool:
    """Whether to time the torch.compile source baselines. Skipped for a non-pytorch source, whose
    compile passes only add dispatch overhead and no compilation win — see effective_baseline_mode.
    An unknown/absent source_type keeps timing them (the pre-plumbing default)."""
    return config.source_type in (None, "pytorch")


def _timing_kwargs(config) -> dict:
    """Map the run's BenchmarkConfig to the timing knobs the primitives take.

    Passes the knobs explicitly rather than the whole config to keep bench_utils decoupled from
    the config type: bench_utils <- driver_utils <- node_driver_wrapper(BenchmarkConfig), so
    importing the config into the primitive would be circular.
    """
    return dict(
        num_warmup=config.num_warmup,
        num_iters=config.num_iters,
        discard_first=config.discard_first,
        device=config.device,
    )


def _build_make_inputs(workload, generate_inputs, config):
    """Build the per-workload make_inputs(index) fn shared by every timing call.

    All timing for a workload (direct source + compile modes, target, solution) uses this
    one fn, so every implementation sees the identical input at a given index. Warns if the
    workload's generate_inputs ignores the seed — those inputs never vary, so an
    output-memoizing solution cannot be caught for that workload.

    Returns ``(make_inputs, varies, inputs_variance_check_error)`` where ``varies`` is the tri-state
    seed-variance verdict —
    True (inputs differ across seeds, so a memoized output would be caught), False (deterministic:
    every sampled seed yields identical inputs), or None (the probe could not establish variation).
    ``inputs_variance_check_error`` is present only when the probe raised OOM.
    The caller records the unknown state and reason on the row and keeps the measurement.

    Cannot cost a workload the measurement it was about to take: ``make_seeded_input_fn`` is lazy,
    and the variance probe — the one allocation made here — is guarded.
    """
    make_inputs = make_seeded_input_fn(
        generate_inputs, workload, base_seed=config.seed, device=config.device)
    inputs_variance_check_error = None
    try:
        varies = inputs_vary_across_seeds(make_inputs)
    except torch.cuda.OutOfMemoryError as exc:
        # The probe holds two input sets live to compare them, so it can be refused where the single
        # set a timing iteration builds still fits. All it decides is whether the warning below
        # prints, which is not worth the workload's numbers. Keep only the message: holding `exc`
        # would pin the probe's input sets alive through its traceback, defeating the reclaim below.
        message = _classify_exception(exc)[1]
        print(f"  WARNING: {workload.name} input variance unprobed: {message}")
        varies = None
        inputs_variance_check_error = message
    finally:
        _free_cuda_cache()
    if varies is None and inputs_variance_check_error is None:
        print(f"  WARNING: {workload.name} inputs are of a type this driver cannot compare, so "
              f"whether generate_inputs varies them across seeds is unknown — this workload's "
              f"numbers are not established as cache-proof.")
    elif varies is False:
        print(f"  WARNING: {workload.name} generate_inputs is deterministic (ignores seed); "
              f"timing reuses identical inputs — output-memoizing solutions cannot be detected here.")
    return make_inputs, varies, inputs_variance_check_error


def _input_variance_fields(varies: bool | None, inputs_variance_check_error: str | None) -> dict:
    """Serialize the input-variation check's outcome.

    A varying result adds no fields. Identical inputs across sampled seeds set
    ``inputs_deterministic``. An inconclusive check sets ``inputs_uncomparable``; if it ran out of
    memory, ``inputs_variance_check_error`` records the reason. These diagnostics leave usable
    timing measurements intact.
    """
    if varies is None:
        fields = {"inputs_uncomparable": True}
        if inputs_variance_check_error is not None:
            fields["inputs_variance_check_error"] = inputs_variance_check_error
        return fields
    if varies is False:
        return {"inputs_deterministic": True}
    return {}


def _time_source_baselines(source_fn, make_inputs, *, config, compile_modes=_COMPILE_MODES,
                           track_memory: bool = False):
    """Time the source directly (uncompiled) AND, for a pytorch source, under each configured
    torch.compile mode (`compile_modes`, default all of _COMPILE_MODES).

    The compiled-source baseline is part of the default benchmark for a pytorch source: every run
    that times such a source also times it compiled, using the SAME cold-L2-flush + CUDA-event
    methodology (benchmark_solo), so the numbers stay comparable. Compilation / runtime failures for
    a compile mode are recorded per-workload, never fatal. A non-pytorch source skips the compile
    modes entirely (_times_compile_baselines), since torch.compile cannot accelerate a hand-written
    kernel and its wrapped timing would only overstate the target's speedup.

    Returns (direct_stats, compile_variants, phase_seconds) where compile_variants maps
    each label to a stats dict (median, mean, ...) or {"error": "<msg>"} (empty when the compile
    modes were skipped), and phase_seconds maps "direct"/each timed compile label to that phase's
    WALL-CLOCK seconds (the compile phases include torch.compile + autotune warmup, so they capture
    the real cost of each mode).
    """
    phase_seconds: dict[str, float] = {}

    t0 = time.perf_counter()
    try:
        direct_stats = benchmark_solo(
            source_fn, make_inputs,
            **_timing_kwargs(config),
            track_memory=track_memory,
        )
    except torch.cuda.OutOfMemoryError as exc:
        # A source that fits three untimed correctness trials can still not fit the timing loop,
        # which holds a 256 MB L2-flush buffer alongside the workload. Recorded in the same
        # {"error": ...} shape the compile modes use, so _source_baseline_fields maps
        # source_baseline_ms[DIRECT_BASELINE] to None and the workload's speedups become None.
        # Only OOM: a sticky CUDA fault or a bug in source.py must still be fatal.
        direct_stats = {"error": f"{type(exc).__name__}: {exc}"}
        # Release the failed attempt's partial allocations before the compile modes and the target
        # timing run, so its fragmentation doesn't make them OOM in turn.
        _free_cuda_cache()
    phase_seconds[DIRECT_BASELINE] = time.perf_counter() - t0

    compile_variants: dict[str, dict] = {}
    if not _times_compile_baselines(config):
        return direct_stats, compile_variants, phase_seconds
    for label, mode in compile_modes:
        t0 = time.perf_counter()
        try:
            # `as _dynamo` and not a bare `import torch._dynamo`: the bare form binds the name
            # `torch` locally for this whole function, which would make the `except
            # torch.cuda.OutOfMemoryError` above raise UnboundLocalError instead of catching.
            import torch._dynamo as _dynamo
            # Compile each workload independently so shape guards from another workload don't leak in.
            _dynamo.reset()
            compiled_fn = torch.compile(source_fn, mode=mode) if mode else torch.compile(source_fn)
            compile_variants[label] = benchmark_solo(
                compiled_fn, make_inputs,
                **_timing_kwargs(config),
            )
        except Exception as exc:  # noqa: BLE001 — record any compile/runtime failure, keep going
            compile_variants[label] = {"error": f"{type(exc).__name__}: {exc}"}
            # Same reason as the direct branch: a mode that died out of memory leaves its partial
            # allocations reserved, and the next mode (and then the target) would inherit them.
            _free_cuda_cache()
        phase_seconds[label] = time.perf_counter() - t0
    return direct_stats, compile_variants, phase_seconds


def _source_baseline_fields(direct_stats: dict, compile_variants: dict) -> dict:
    """Flatten all source options — the direct timing AND each torch.compile mode — into the
    unified RAW result fields, keyed uniformly by option name (no option is structurally special).

    We store only the measurements (per-option full stats + median ms). The min-source
    baseline (fastest of direct + compile modes) and its speedup are DERIVED downstream
    in scripts/min_source_report.py from these raw timings — the persisted result keeps
    a single (direct) speedup family, never a parallel derived one.
    """
    stats_by_option = {DIRECT_BASELINE: direct_stats, **compile_variants}
    return {
        "source_baseline_stats": stats_by_option,
        "source_baseline_ms": {
            option: (stats.get("median") if isinstance(stats, dict) else None)
            for option, stats in stats_by_option.items()
        },
    }


def _reported_baseline(baseline_fields: dict, config) -> tuple[float | None, str]:
    """The (ms, option) this run REPORTS the source as, i.e. the configured baseline's choice
    (forced to the direct timing for a non-pytorch source; see _baseline_mode).

    Every persisted speedup — the printed headline and each row's stored ``speedup`` family — is
    resolved through here, so no number on disk is measured against a baseline other than the
    effective one. The raw per-option timings in ``source_baseline_ms`` are what a reader
    re-resolves a different mode from; the scalar is the one baseline's answer, not a second source
    of truth.

    Accepts a row with no source baseline at all: an unverifiable workload omits the
    ``source_baseline_*`` keys, since a speedup needs both sides.
    """
    return resolve_baseline_ms(baseline_fields.get("source_baseline_ms") or {},
                               _baseline_mode(config))


def _speedup(baseline_ms: float | None, optimized_ms: float | None) -> float | None:
    """A speedup ratio, or None when either side has no measurement: whichever of the two verified
    and then OOMed under the timing loop leaves the ratio unknown while the other side's own figure
    still stands. Absence and zero are distinguished — a measured 0.0 ms is an infinite speedup, not
    a missing one."""
    if baseline_ms is None or optimized_ms is None:
        return None
    return baseline_ms / optimized_ms if optimized_ms > 0 else float("inf")


def make_load_impl() -> Callable[[str], Callable]:
    """Create a standard load_impl using fixed function names (source_impl / optimized_impl / solution_impl)."""
    def load_impl(impl_name: str) -> Callable:
        func_name = _IMPL_FUNC.get(impl_name)
        if func_name is None:
            raise ValueError(f"Unknown impl_name: {impl_name!r}. Expected one of {list(_IMPL_FUNC)}.")
        mod = importlib.import_module(impl_name)
        return getattr(mod, func_name)
    return load_impl


def _resolve_entry_dir(entry_name: str) -> Path:
    """Locate the directory holding source/target/infra for this run.

    Works for both registered entries and ad-hoc submissions (e.g. the extraction loop's
    self-verify, which uploads a scratch workdir's files flat into the job dir):
    1. a registered entry (local dev / installed package) whose dir has infra.py;
    2. otherwise the current working dir — where a cluster job's uploaded files live flat
       (cwd is on sys.path, so `import infra` resolves there).
    Robust to the package being absent (cluster) or the name being unregistered (scratch)."""
    try:
        from swe_kernel_bench.entries import get_entry_dir
        registered = get_entry_dir(entry_name)
        if (registered / "infra.py").exists():
            return registered
    except (ImportError, ValueError):
        pass
    if (Path.cwd() / "infra.py").exists():
        return Path.cwd()
    raise FileNotFoundError(
        f"Cannot locate entry files for '{entry_name}': no infra.py in the cwd ({Path.cwd()}) "
        "and it is not a registered entry with infra.py. For a cluster job, the entry files "
        "must be uploaded flat into the job directory.")


def run_entry(config: BenchmarkConfig) -> None:
    """Run the benchmark for a named entry. This is the single entry point for all drivers."""
    entry_dir = _resolve_entry_dir(config.entry_name)

    sys.path.insert(0, str(entry_dir))
    infra = importlib.import_module("infra")

    run_benchmark(
        config=config,
        entry_dir=entry_dir,
        load_impl=make_load_impl(),
        workloads=infra.FULL_WORKLOADS,
        quick_workloads=getattr(infra, "QUICK_WORKLOADS", infra.FULL_WORKLOADS),
        generate_inputs=infra.generate_inputs,
        compile_modes=_resolve_compile_modes(config.source_compile_modes),
    )


def _free_cuda_cache() -> None:
    """Return the caching allocator's freed blocks to the driver.

    Called between correctness trials so a trial's tensors can't accumulate as reserved memory
    and OOM the next one. Correctness is untimed, so the reclaim cost doesn't matter.
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _classify_exception(exc: Exception) -> tuple[str, str]:
    """(outcome, message) for an exception raised by a participant's own call.

    Only an allocator refusal is a memory outcome. Anything else is a fault: a sticky CUDA error
    poisons the context, and a plain bug is a defect in the code that raised it — neither is
    excused by the shapes being large.
    """
    outcome = (OUTCOME_OOM if isinstance(exc, torch.cuda.OutOfMemoryError)
               else OUTCOME_FAULTED)
    return outcome, f"{type(exc).__name__}: {exc}"


def _inputs_refused(workload, exc: Exception, *, copying: bool = False) -> str:
    """Report an allocator refusal on the workload's inputs — generating them, or copying them for
    one participant — and return its message. Either is a property of the shape, not of anyone's
    code."""
    message = ("copying the inputs: " if copying else "") + _classify_exception(exc)[1]
    print(f"  {workload.name:<23} INPUTS OOM: {message}")
    return message


def _probe_impls(impls: dict, workload, generate_inputs, config) -> tuple[dict, bool]:
    """Run each impl once on fresh inputs, without a reference to compare against.

    Used when the reference produced no output: the comparison is lost either way, but whether
    each impl runs on this shape is a result in its own right — an entry can exist precisely
    because the target fits where the source does not.

    Each impl gets inputs generated for it alone, so none runs on another's writes; nothing is
    compared, so regenerating needs no copy and no reproducibility.

    Returns ({impl label: (outcome, error message)}, inputs_fit). When input generation itself
    doesn't fit, nothing was attempted and no impl is blamed for it.
    """
    outcomes = {label: (OUTCOME_NOT_ATTEMPTED, None) for label in impls}
    for label, impl_fn in impls.items():
        try:
            torch.manual_seed(config.seed)
            inputs_probe = generate_inputs(workload, device=config.device)
        except torch.cuda.OutOfMemoryError:
            _free_cuda_cache()
            return outcomes, False
        try:
            with torch.no_grad():
                invoke(impl_fn, inputs_probe)
                torch.cuda.synchronize()
            outcomes[label] = (OUTCOME_RAN, None)
        except Exception as exc:  # noqa: BLE001 — record any impl failure, keep going
            outcomes[label] = _classify_exception(exc)
            print(f"  {workload.name:<23} {label} {outcomes[label][0].upper()}: "
                  f"{outcomes[label][1]}")
            traceback.print_exc()
        finally:
            del inputs_probe
            _free_cuda_cache()
    return outcomes, True


def _summarize_trials(trial_results: list[dict], impl_outcome: tuple[str, str | None],
                      sweep_complete: bool) -> dict:
    """Reduce one impl's per-trial check_correctness dicts to its row-level summary.

    ``passed`` is the comparison's verdict, so it is None whenever no comparison happened —
    including when this impl produced no output of its own. The impl's own ``outcome`` says why,
    and the two are read independently.

    ``sweep_complete`` is whether every planned trial was judged. It is False when the shared side
    stopped the sweep early — the inputs or the reference ran out of memory — which no impl's own
    outcome records.

    ``error`` is the impl's own exception message, else the reason a comparison failed when
    check_correctness names one (an output count or shape mismatch, an output sharing the
    reference's memory) — a bare value mismatch carries none, its numbers being the reason.
    """
    outcome, error = impl_outcome
    if error is None:
        error = next((trial["error"] for trial in trial_results if trial.get("error")), None)
    if outcome == OUTCOME_FAULTED:
        return {
            "passed": False,
            "outcome": outcome,
            "error": error,
            # inf, not None: the impl produced no output at all, which is maximally wrong rather
            # than unmeasured, and the run summary ranks rows by this.
            "max_abs_error": float("inf"),
            "mean_abs_error": float("inf"),
            "atol": None,
            "rtol": None,
            "n_trials": len(trial_results),
        }

    if not trial_results:
        # Ran out of memory, or was never attempted: nothing to compare, nobody at fault.
        return {
            "passed": None,
            "outcome": outcome,
            "error": error,
            "max_abs_error": None,
            "mean_abs_error": None,
            "atol": None,
            "rtol": None,
            "n_trials": 0,
        }

    # A mismatch in any completed trial is a real failure. A clean run of trials, though, certifies
    # a pass only if it was the whole sweep: trials left unjudged — because this impl stopped
    # producing output, or because the shared reference or inputs did — are not evidence, and
    # asserting a pass from the surviving ones would hand the gate a speedup nothing verified.
    mismatched = any(not trial["passed"] for trial in trial_results)
    return {
        "passed": False if mismatched else (
            True if outcome == OUTCOME_RAN and sweep_complete else None),
        "outcome": outcome,
        "error": error,
        "max_abs_error": max(trial["max_abs_error"] for trial in trial_results),
        "mean_abs_error": max(trial["mean_abs_error"] for trial in trial_results),
        "atol": trial_results[0]["atol"],
        "rtol": trial_results[0]["rtol"],
        # The trials this impl actually contributed, which is every trial unless the reference
        # stopped producing output partway through the sweep.
        "n_trials": len(trial_results),
    }


# The observed error AND the tolerance it was judged against. Both halves are needed to read a
# verdict after the fact: `max_abs_error` alone cannot distinguish a rounding tie from a wrong
# kernel, because check_correctness derives atol/rtol from the output dtypes (fp8 gets rtol=0.125,
# one relative ULP) and nothing else on the row records what they resolved to.
_CORRECTNESS_NUMBERS = ("max_abs_error", "mean_abs_error", "atol", "rtol")


def _correctness_fields(summary: dict, prefix: str = "") -> dict:
    """Project a `_summarize_trials` summary onto the row fields, optionally per-impl prefixed."""
    return {f"{prefix}{name}": summary[name] for name in _CORRECTNESS_NUMBERS}


def _participant_fields(prefix: str, summary: dict) -> dict:
    """The execution record for one participant: what happened to it, and why if it went wrong.

    Written per participant under its own prefix, so a row says which side of the comparison ran
    out of memory instead of leaving the reader to guess from a blank cell.

    The outcome is the stored fact; whether the participant built and launched is ``compiled()`` of
    it, derived at read time rather than stored alongside — two fields for one fact can disagree,
    and only correctness-only mode, whose entire output is that bit, writes it down.
    """
    return {
        f"{prefix}outcome": summary["outcome"],
        f"{prefix}error": summary["error"],
        **({f"{prefix}correctness_basis": summary["correctness_basis"]}
           if "correctness_basis" in summary else {}),
    }


def _worth_timing(summary: dict) -> bool:
    """Whether an impl's measurement would mean anything on this workload.

    It must have produced output of its own — there is nothing to time otherwise — and must have
    a verified-correct verdict. Unverified output earns neither timing nor speed credit. Every mode asks
    this one question, so solo and paired cannot drift into timing different sets of impls.
    """
    return summary["outcome"] == OUTCOME_RAN and summary["passed"] is True


def _timed_participant_fields(prefix: str, summary: dict, timing_oom: str | None) -> dict:
    """``_participant_fields`` with a timing-phase OOM taking over the participant's record.

    An impl that produced output during the untimed correctness trials and then could not be
    measured did run out of memory on this workload: the timing loop repeats the allocation and
    additionally holds a 256 MB L2-flush buffer. ``compiled()`` of that outcome is still True, so
    recording it costs nothing about the impl having built and launched.
    """
    if timing_oom is not None and _worth_timing(summary):
        return {**_participant_fields(prefix, summary),
                f"{prefix}outcome": OUTCOME_OOM, f"{prefix}error": timing_oom}
    return _participant_fields(prefix, summary)


def _source_fields(reference_state: dict) -> dict:
    """The reference side's execution record, for a row whose reference was the source.

    ``inputs_oom`` is a property of the workload rather than of any participant: when the inputs
    don't fit — alone, or once more as a participant's copy — no implementation is implicated.
    """
    return {
        "source_outcome": reference_state["reference_outcome"],
        "source_error": reference_state["reference_error"],
        "inputs_oom": reference_state["inputs_oom"],
        "inputs_error": reference_state["inputs_error"],
    }


def _check_impls_against_reference(
    reference_fn, impls: dict, workload, generate_inputs, config, *, tolerance_from_reference_only: bool,
) -> tuple[dict, dict]:
    """Run correctness trials for one or more impls against a single reference.

    Returns ``(reference_state, {impl label: summary})`` — the workload-and-reference facts that
    no single impl owns (did the inputs fit, did the reference produce output) separately from each
    impl's own record, because those are answers to different questions and a reader that has to
    infer one from the other gets it wrong.

    The reference output is produced ONCE per trial seed and every impl is compared against that
    same output, so the reference runs ``n_correctness`` times no matter how many impls are being
    checked. Each participant runs on its own ``clone_args`` copy of the trial's inputs, so while an
    impl runs the trial holds the inputs twice over plus a copy of the reference's output — for an
    out-buffer task, three copies of that buffer.

    Gold is validated against the source using both output dtypes. Solutions are checked against
    accepted gold with ``tolerance_from_reference_only=True``, so gold defines their accuracy requirement.

    Running out of memory is NOT fatal, on either side. It is an allocator refusal: the CUDA
    context stays intact, so freeing and moving on is sound — and for this benchmark the reference
    is frequently the memory-hungry side, being memory-hungry often the very thing the PR fixes.
    Each participant's outcome is recorded against that participant, and a comparison missing
    either of its two outputs yields ``passed: None``: unverifiable, neither pass nor fail. Only
    ``OutOfMemoryError`` is treated this way; a sticky CUDA fault (illegal address, misaligned
    address) poisons the context so every later workload would fail bogusly, and a plain bug is a
    defect in the code that raised it — a fault on the reference path stays fatal to the run.
    """
    torch.manual_seed(config.seed)
    trial_seeds = [torch.randint(0, 2**32 - 1, (1,)).item() for _ in range(config.n_correctness)]

    trials_by_impl = {label: [] for label in impls}
    outcomes_by_impl = {label: (OUTCOME_NOT_ATTEMPTED, None) for label in impls}
    reference = (OUTCOME_NOT_ATTEMPTED, None)
    inputs_error = None
    inputs_generated = False

    for trial_seed in trial_seeds:
        inputs_check = reference_inputs = reference_out = impl_inputs = impl_out = None
        try:
            torch.manual_seed(trial_seed)
            try:
                inputs_check = generate_inputs(workload, device=config.device)
            except torch.cuda.OutOfMemoryError as exc:
                # The inputs alone don't fit this shape, so nothing ran and nothing is knowable
                # about any participant here — least of all whose code is at fault.
                inputs_error = _inputs_refused(workload, exc)
                break
            inputs_generated = True
            try:
                reference_inputs = clone_args(inputs_check)
            except torch.cuda.OutOfMemoryError as exc:
                inputs_error = _inputs_refused(workload, exc, copying=True)
                break
            # A participant may launch on a side stream, which does not wait for this stream's copy.
            torch.cuda.synchronize()

            # Each participant runs on its own copy of `inputs_check`, which is never passed to
            # anyone: an impl that fills a caller-supplied buffer and returns it would otherwise
            # return the very tensor the reference returned, and be compared with itself.
            with torch.no_grad():
                reference = (OUTCOME_NOT_ATTEMPTED, None)
                reference_out = invoke(reference_fn, reference_inputs)
                torch.cuda.synchronize()
                layout_error = output_layout_error(reference_out, config.output_layouts)
                if layout_error is not None:
                    raise ValueError(f"reference on {workload.name}: {layout_error}")
                reference = (OUTCOME_RAN, None)
                # Freed before the copy below: the output keeps alive only what it aliases.
                reference_inputs = None
                # Copied before any impl runs, so nothing an impl reaches (a shared workspace, a
                # cache, an address held as data) can rewrite the answer it is judged against.
                try:
                    reference_out = clone_args(reference_out)
                except torch.cuda.OutOfMemoryError as exc:
                    reference = (OUTCOME_OOM, "copying the reference output: "
                                 + _classify_exception(exc)[1])
                    print(f"  {workload.name:<23} REFERENCE OOM: {reference[1]}")
                    break

                for label, impl_fn in impls.items():
                    if outcomes_by_impl[label][0] not in (OUTCOME_NOT_ATTEMPTED, OUTCOME_RAN):
                        continue        # already failed on an earlier trial; don't retry it
                    try:
                        impl_inputs = clone_args(inputs_check)
                    except torch.cuda.OutOfMemoryError as exc:
                        inputs_error = _inputs_refused(workload, exc, copying=True)
                        break           # the impls that already ran this trial were judged
                    torch.cuda.synchronize()    # see the reference's copy above
                    try:
                        impl_out = invoke(impl_fn, impl_inputs)
                        torch.cuda.synchronize()
                        outcomes_by_impl[label] = (OUTCOME_RAN, None)
                    except Exception as exc:  # noqa: BLE001 — one impl's failure is its own
                        outcomes_by_impl[label] = _classify_exception(exc)
                        print(f"  {workload.name:<23} {label} "
                              f"{outcomes_by_impl[label][0].upper()}: {outcomes_by_impl[label][1]}")
                        traceback.print_exc()
                        impl_inputs = None
                        continue
                    impl_inputs = None
                    # Judged before the next impl runs, and then dropped: a held output keeps its
                    # copy of a returned buffer alive, and two impls returning one library
                    # workspace would overwrite each other's answer before either was compared.
                    trials_by_impl[label].append(check_correctness(
                        reference_out, impl_out, tolerance_from_reference_only=tolerance_from_reference_only,
                        output_layouts=config.output_layouts))
                    impl_out = None
        except torch.cuda.OutOfMemoryError as exc:
            # Attributed to the reference: its own call or the comparison against it, which upcasts
            # both sides and is dominated by the reference's. Either way the verdict is what's
            # lost, and the message says which it was. Keep only the message —
            # holding the exception object would pin this frame's tensors alive through its
            # traceback, defeating the empty_cache below.
            comparison_oom = reference[0] == OUTCOME_RAN
            reference = _classify_exception(exc)
            if comparison_oom:
                reference = (reference[0], "comparing the reference output: " + reference[1])
            print(f"  {workload.name:<23} REFERENCE OOM: {reference[1]}")
        finally:
            del inputs_check, reference_inputs, reference_out, impl_inputs, impl_out
            _free_cuda_cache()

        if inputs_error is not None or reference[0] != OUTCOME_RAN:
            break       # same shapes every trial, so the next one would refuse too

    # Comparisons that did happen are kept, whatever stopped the sweep afterwards: a verdict from
    # a completed trial is evidence in hand, and discarding it would turn a recorded mismatch into
    # "unverifiable". Only impls with no outcome at all are probed, so that an entry whose target
    # fits a shape its reference cannot still records that fact. A probe needs no copy, so it runs
    # wherever the inputs fit once — also when a copy of them was what got refused.
    unprobed = {label: impl_fn for label, impl_fn in impls.items()
                if outcomes_by_impl[label][0] == OUTCOME_NOT_ATTEMPTED}
    if unprobed and inputs_generated:
        probed, probe_inputs_fit = _probe_impls(unprobed, workload, generate_inputs, config)
        if probe_inputs_fit:
            outcomes_by_impl.update(probed)
        # A probe whose inputs didn't fit leaves those impls not_attempted, which is what they
        # are. It does not set inputs_oom: the trial loop did get inputs on this workload, and
        # only that authoritative path decides whether the shape is generatable at all.
    if reference[0] == OUTCOME_NOT_ATTEMPTED and inputs_generated:
        # Its own copy was refused. Whether the reference fits the shape alone is recorded as the
        # impls' is; a fault stays fatal, as on the trial path.
        probed, probe_inputs_fit = _probe_impls({"REFERENCE": reference_fn}, workload,
                                                generate_inputs, config)
        if probe_inputs_fit:
            reference = probed["REFERENCE"]
        if reference[0] == OUTCOME_FAULTED:
            raise RuntimeError(f"reference faulted on {workload.name}: {reference[1]}")

    reference_state = {
        "reference_outcome": reference[0],
        "reference_error": reference[1],
        "inputs_oom": inputs_error is not None,
        "inputs_error": inputs_error,
    }
    # The two ways the loop above breaks early, neither of them visible in an impl's own outcome.
    sweep_complete = inputs_error is None and reference[0] == OUTCOME_RAN
    return reference_state, {
        label: _summarize_trials(trials_by_impl[label], outcomes_by_impl[label], sweep_complete)
        for label in impls
    }


def _format_max_error(max_abs_error) -> str:
    """Render a row's max_abs_error for the console. A source-OOM workload has none."""
    return f"{max_abs_error:<12.2e}" if max_abs_error is not None else f"{'—':<12}"


def _unverified_marker(reference_state: dict, impl_outcome: str) -> str:
    """Console token naming which side of an unverifiable comparison produced no output.

    A blank cell can't distinguish "the shape doesn't fit at all" from "the reference doesn't fit
    it but the implementation does" — and for this benchmark that difference is the result.
    """
    if reference_state["inputs_oom"]:
        return "INPUTS-OOM"
    if reference_state["reference_outcome"] != OUTCOME_RAN:
        return "SRC-OOM"
    if impl_outcome == OUTCOME_OOM:
        return "IMPL-OOM"
    return "UNVERIFIED"


@dataclass
class WorkloadTimings:
    """Participant measurements and the timing method that produced them."""

    participants: dict[str, tuple[dict | None, str | None]]
    method: Literal["paired", "solo"] | None
    paired_error: str | None

    def result_fields(self) -> dict:
        """Timing provenance saved on a solution workload."""
        return {"timing_method": self.method, "paired_timing_error": self.paired_error}


def _measure_impls(workload, make_inputs, participants: dict, config) -> WorkloadTimings:
    """Time measurable participants and retain paired-to-solo recovery provenance.

    ``participants`` maps a label to ``(fn, correctness summary)``; ``_worth_timing`` reads the
    summary to decide which are measurable, so solo and paired modes cannot drift into timing
    different sets of impls.

    Two measurable impls are interleaved in one loop, so correlated clock and thermal drift cancels
    in their ratio — the leaderboard's metric. A refused loop is retried impl by impl: the refusal
    belongs to whichever one made it, and a single message covering both would report an impl as
    refusing an allocation it was never asked for. The retry usually earns a number as well: the
    paired loop holds two input sets (the second impl's copy), a solo loop one.
    """
    measurable = {label: fn for label, (fn, summary) in participants.items()
                  if _worth_timing(summary)}
    measured: dict[str, tuple[dict | None, str | None]] = {}
    method: Literal["paired", "solo"] | None = "solo" if measurable else None
    paired_error = None

    if len(measurable) > 1:
        (label_a, fn_a), (label_b, fn_b) = measurable.items()
        paired_stats, paired_error = _time_catching_oom(workload, lambda: benchmark_paired(
            fn_a, fn_b, make_inputs, **_timing_kwargs(config)))
        if paired_stats is not None:
            method = "paired"
            stats_a, stats_b = paired_stats
            measured = {label_a: (stats_a, None), label_b: (stats_b, None)}
        else:
            print(f"  {workload.name:<23} retiming {label_a} and {label_b} separately, to attribute "
                  f"the refusal to whichever of them cannot fit alone")

    if not measured:
        for label, fn in measurable.items():
            measured[label] = _time_catching_oom(workload, lambda: benchmark_solo(
                fn, make_inputs, **_timing_kwargs(config), track_memory=True))

    return WorkloadTimings(
        participants={label: measured.get(label, (None, None)) for label in participants},
        method=method, paired_error=paired_error,
    )


def _time_catching_oom(workload, measure: Callable):
    """Run one measurement, returning ``(result, oom_message)``.

    Measurement repeats the allocation and additionally holds a 256 MB L2-flush buffer, so it can
    refuse where the untimed correctness trials did not, on any workload rather than only on one
    whose reference was already missing. Losing a measurement must
    not cost the rows already computed, which is the whole point of recording this sweep per
    workload, so the refusal comes back for the caller to attribute and the sweep goes on.

    Guards one measurement and not a whole phase, because the message it returns is attributed to a
    participant: a guard around several impls at once could only name them all.
    """
    try:
        return measure(), None
    except torch.cuda.OutOfMemoryError as exc:
        message = _classify_exception(exc)[1]
        print(f"  {workload.name:<23} TIMING OOM: {message}")
        return None, message
    finally:
        _free_cuda_cache()


def _checked_workloads(run: RunContext, impls: dict):
    """Check every workload before inferring gold correctness, independent of workload order."""
    checked = []
    for workload in run.active_workloads:
        started = time.perf_counter()
        reference_state, summaries = _check_impls_against_reference(
            run.source_fn, impls, workload, run.generate_inputs, run.config,
            tolerance_from_reference_only=False)
        checked.append((workload, reference_state, summaries, time.perf_counter() - started))
    direct_verdicts = [summaries["TARGET"]["passed"]
                       for _, reference_state, summaries, _ in checked
                       if reference_state["reference_outcome"] == OUTCOME_RAN]
    gold_supported = (bool(direct_verdicts)
                      and all(verdict is True for verdict in direct_verdicts)
                      and not any(summaries["TARGET"]["passed"] is False
                                  for _, _, summaries, _ in checked))
    for workload, reference_state, summaries, correctness_seconds in checked:
        target_summary = summaries["TARGET"]
        if (gold_supported and reference_state["reference_outcome"] == OUTCOME_OOM
                and not reference_state["inputs_oom"]
                and not (reference_state["reference_error"] or "").startswith(
                    ("copying the reference output:", "comparing the reference output:"))
                and target_summary["outcome"] == OUTCOME_RAN
                and target_summary["passed"] is None):
            target_summary["passed"] = True
            target_summary["correctness_basis"] = "source_comparable_workloads"
        yield workload, reference_state, summaries, correctness_seconds


def _run_benchmark_target(run: RunContext, target_fn: Callable) -> None:
    """Benchmark mode: source solo + target solo."""
    results = []

    source_column = f"Source {_baseline_mode(run.config)} (ms)"
    print(f"\n{'Workload':<25} {source_column:<28} {'Target (ms)':<14} {'Speedup':<10} {'Mem (MB)':<10} {'MaxErr':<12} {'OK'}")
    print("-" * 109)

    for workload, reference_state, summaries, correctness_s in _checked_workloads(
            run, {"TARGET": target_fn}):
        correctness = summaries["TARGET"]

        if (correctness["passed"] is None
                or "correctness_basis" in correctness):
            # Nothing was compared here, because one side of the comparison produced no output —
            # most often the reference, whose memory appetite is frequently the very thing the PR
            # fixes. Unverifiable, not failed: keep whatever measurement can still be taken and
            # leave the run's verdict to the workloads that did compare. No source_baseline_*
            # fields, because a speedup needs both sides.
            t0 = time.perf_counter()
            make_inputs, inputs_varies, inputs_variance_check_error = _build_make_inputs(
                workload, run.generate_inputs, run.config)
            target_stats, timing_oom = _measure_impls(
                workload, make_inputs,
                {"TARGET": (target_fn, correctness)}, run.config).participants["TARGET"]
            target_s = time.perf_counter() - t0
            target_ms = target_stats["median"] if target_stats else None
            target_ms_str = f"{target_ms:<14.3f}" if target_ms else f"{'—':<14}"
            peak_mb_str = (f"{target_stats['memory']['median_peak_mb']:<10.1f}"
                           if target_stats else f"{'—':<10}")
            source_ms_str = f"{'OOM':<28}" if reference_state["reference_outcome"] == OUTCOME_OOM \
                else f"{'—':<28}"
            marker = _unverified_marker(reference_state, correctness["outcome"])
            print(f"  {workload.name:<23} {source_ms_str}{target_ms_str}{'—':<10} {peak_mb_str} {'—':<12} {marker}")
            results.append({
                "workload": workload.name,
                "target_ms": target_ms,
                "speedup": None,
                "target_stats": target_stats,
                **_correctness_fields(correctness),      # all None: nothing was compared
                "correct": correctness["passed"],
                **_source_fields(reference_state),
                # No bare `error` key: the message lives with the participant it belongs to
                # (target_error / source_error / inputs_error), so a reader never has to guess
                # whose failure an unlabelled message was.
                **_timed_participant_fields("target_", correctness, timing_oom),
                **_input_variance_fields(inputs_varies, inputs_variance_check_error),
                "n_correctness_trials": correctness["n_trials"],
                "phase_seconds": {"correctness": correctness_s, "target": target_s},
            })
            continue

        if correctness["passed"] is False:
            print(f"  {workload.name:<23} {'—':<28} {'—':<14} {'—':<10} {'—':<10} {_format_max_error(correctness['max_abs_error'])} FAIL")
            results.append({
                "workload": workload.name,
                "target_ms": None,
                "speedup": None,
                **_correctness_fields(correctness),
                "correct": False,
                **_source_fields(reference_state),
                **_participant_fields("target_", correctness),
                "n_correctness_trials": correctness["n_trials"],
                "phase_seconds": {"correctness": correctness_s},
            })
            continue

        make_inputs, inputs_varies, inputs_variance_check_error = _build_make_inputs(
            workload, run.generate_inputs, run.config)

        source_stats, compile_variants, source_phase_s = _time_source_baselines(
            run.source_fn, make_inputs, config=run.config, compile_modes=run.compile_modes)
        t0 = time.perf_counter()
        target_stats, timing_oom = _measure_impls(
            workload, make_inputs, {"TARGET": (target_fn, correctness)}, run.config).participants["TARGET"]
        target_s = time.perf_counter() - t0

        baseline_fields = _source_baseline_fields(source_stats, compile_variants)
        # None when the target verified but then OOMed under the timing loop; the speedup is then
        # unknown while the source's own measurements still stand.
        target_ms = target_stats["median"] if target_stats else None
        target_peak_mb = target_stats["memory"]["median_peak_mb"] if target_stats else None

        reported_ms, reported_option = _reported_baseline(baseline_fields, run.config)
        reported_speedup = _speedup(reported_ms, target_ms)
        # Every baseline mode falls back to direct, so nothing to report means direct itself OOMed.
        reported_ms_str = (f"{reported_ms:.3f} ({reported_option})" if reported_ms is not None
                           else "OOM")
        target_ms_str = f"{target_ms:<14.3f}" if target_ms is not None else f"{'OOM':<14}"
        reported_speedup_str = (f"{reported_speedup:<10.2f}x" if reported_speedup is not None
                                else f"{'—':<10} ")
        peak_mb_str = f"{target_peak_mb:<10.1f}" if target_peak_mb is not None else f"{'—':<10}"

        print(f"  {workload.name:<23} {reported_ms_str:<28} {target_ms_str}{reported_speedup_str}{peak_mb_str} {_format_max_error(correctness['max_abs_error'])} PASS")

        results.append({
            "workload": workload.name,
            "target_ms": target_ms,
            # Resolved against config.SOURCE_BASELINE, the one baseline any speedup is measured
            # against; the raw per-option timings live in source_baseline_ms for a reader to
            # re-resolve a different mode without re-benchmarking.
            "speedup": reported_speedup,
            "target_stats": target_stats,
            **baseline_fields,
            **_correctness_fields(correctness),
            "correct": True,
            **_source_fields(reference_state),
            **_timed_participant_fields("target_", correctness, timing_oom),
            **_input_variance_fields(inputs_varies, inputs_variance_check_error),
            "n_correctness_trials": correctness["n_trials"],
            "phase_seconds": {"correctness": correctness_s, **source_phase_s, "target": target_s},
        })

    _write_and_summarize(run, results, environment=collect_environment())


def _run_benchmark_solution(run: RunContext, target_fn: Callable, solution_fn: Callable) -> None:
    """Benchmark mode: source solo + target⟷solution paired."""
    results = []

    source_column = f"Source {_baseline_mode(run.config)} (ms)"
    print(f"\n{'Workload':<25} {source_column:<28} {'Target (ms)':<14} {'Solution (ms)':<14} {'T spd':<8} {'S spd':<8} {'MaxErr':<12} {'OK'}")
    print("-" * 129)

    for workload, reference_state, summaries, correctness_s in _checked_workloads(
            run, {"TARGET": target_fn}):
        t0 = time.perf_counter()
        source_missing = (reference_state["reference_outcome"] != OUTCOME_RAN)
        solution_correctness = _summarize_trials([], (OUTCOME_NOT_ATTEMPTED, None), False)
        if summaries["TARGET"]["passed"] is True:
            solution_reference_state, solution_summaries = _check_impls_against_reference(
                target_fn, {"SOLUTION": solution_fn},
                workload, run.generate_inputs, run.config, tolerance_from_reference_only=True)
            solution_correctness = solution_summaries["SOLUTION"]
            # Gold validation and solution comparison have separate memory peaks. Preserve the
            # second phase's unavailable-reference reason without changing gold's earlier verdict.
            if solution_correctness["error"] is None:
                if solution_reference_state["inputs_error"]:
                    solution_correctness["error"] = (
                        "solution correctness inputs: " + solution_reference_state["inputs_error"])
                elif solution_reference_state["reference_error"]:
                    solution_correctness["error"] = (
                        "gold reference unavailable: " + solution_reference_state["reference_error"])
        correctness_s += time.perf_counter() - t0

        target_correctness = summaries["TARGET"]
        target_passed = target_correctness["passed"]
        solution_passed = solution_correctness["passed"]

        # Preserve each implementation's TRUE error and exception message, regardless
        # of whether it passed. `max_abs_error` is the real max across impls (an impl
        # that raised contributes inf) — never masked to 0. Both are None for an impl that had no
        # reference to be compared against.
        measured_errors = [error for error in (target_correctness["max_abs_error"],
                                               solution_correctness["max_abs_error"])
                           if error is not None]
        correctness_fields = {
            # Gold uses both extracted output dtypes; solution tolerance is set by gold alone.
            **_correctness_fields(target_correctness, "target_"),
            **_correctness_fields(solution_correctness, "solution_"),
            "max_abs_error": max(measured_errors) if measured_errors else None,
            # Each comparison can stop early if its own inputs or participants OOM.
            "n_correctness_trials": max(target_correctness["n_trials"],
                                        solution_correctness["n_trials"]),
            "solution_oracle": "target",
        }
        row_failed = (target_passed is False or solution_passed is False)
        participants = {"TARGET": (target_fn, target_correctness),
                        "SOLUTION": (solution_fn, solution_correctness)}

        if source_missing:
            t0 = time.perf_counter()
            make_inputs, inputs_varies, inputs_variance_check_error = _build_make_inputs(
                workload, run.generate_inputs, run.config)
            measured = _measure_impls(workload, make_inputs, participants, run.config)
            (target_stats, target_timing_oom), (solution_stats, solution_timing_oom) = (
                measured.participants["TARGET"], measured.participants["SOLUTION"])
            measure_s = time.perf_counter() - t0

            target_ms = target_stats["median"] if target_stats else None
            solution_ms = solution_stats["median"] if solution_stats else None
            source_ms_str = f"{'OOM':<28}" if reference_state["reference_outcome"] == OUTCOME_OOM \
                else f"{'—':<28}"
            target_ms_str = f"{target_ms:<14.3f}" if target_ms is not None else f"{'—':<14}"
            solution_ms_str = f"{solution_ms:<14.3f}" if solution_ms is not None else f"{'—':<14}"
            status = ("FAIL" if row_failed
                      else _unverified_marker(reference_state, target_correctness["outcome"]))
            print(f"  {workload.name:<23} {source_ms_str}{target_ms_str}{solution_ms_str}{'—':<8} {'—':<8} {_format_max_error(correctness_fields['max_abs_error'])} {status}")

            # No source_baseline_* fields: there is no baseline, hence no speedup. The
            # leaderboard's metric is solution_vs_gold_speedup_variant (target_ms / solution_ms), which these
            # two measurements still give.
            results.append({
                "workload": workload.name,
                "target_ms": target_ms,
                "solution_ms": solution_ms,
                "target_speedup": None,
                "solution_speedup": None,
                "target_stats": target_stats,
                "solution_stats": solution_stats,
                **measured.result_fields(),
                **correctness_fields,
                **_timed_participant_fields("target_", target_correctness, target_timing_oom),
                **_timed_participant_fields("solution_", solution_correctness,
                                            solution_timing_oom),
                **_input_variance_fields(inputs_varies, inputs_variance_check_error),
                "target_passed": target_passed,
                "solution_passed": solution_passed,
                "correct": solution_correctness_on_gold_workloads([
                    (target_passed, solution_passed,
                     OUTCOME_OOM if solution_timing_oom else solution_correctness["outcome"]),
                ]),
                **_source_fields(reference_state),
                "phase_seconds": {"correctness": correctness_s, "measure": measure_s},
            })
            continue

        if target_passed is False:
            print(f"  {workload.name:<23} {'—':<28} {'—':<14} {'—':<14} {'—':<8} {'—':<8} {_format_max_error(correctness_fields['max_abs_error'])} FAIL")
            results.append({
                "workload": workload.name,
                "target_ms": None, "solution_ms": None,
                "target_speedup": None, "solution_speedup": None,
                **correctness_fields,
                **_participant_fields("target_", target_correctness),
                **_participant_fields("solution_", solution_correctness),
                "target_passed": False, "solution_passed": solution_passed,
                "correct": None,
                **_source_fields(reference_state),
                "phase_seconds": {"correctness": correctness_s},
            })
            continue

        make_inputs, inputs_varies, inputs_variance_check_error = _build_make_inputs(
            workload, run.generate_inputs, run.config)

        if _skip_source_baseline(run.config):
            baseline_fields, source_phase_s = {}, {}
        else:
            source_stats, compile_variants, source_phase_s = _time_source_baselines(
                run.source_fn, make_inputs, config=run.config, compile_modes=run.compile_modes)
            baseline_fields = _source_baseline_fields(source_stats, compile_variants)

        t0 = time.perf_counter()
        measured = _measure_impls(workload, make_inputs, participants, run.config)
        (target_stats, target_timing_oom), (solution_stats, solution_timing_oom) = (
            measured.participants["TARGET"], measured.participants["SOLUTION"])
        measure_s = time.perf_counter() - t0

        target_ms = target_stats["median"] if target_stats else None
        solution_ms = solution_stats["median"] if solution_stats else None

        reported_ms, reported_option = _reported_baseline(baseline_fields, run.config)
        reported_target_spd = _speedup(reported_ms, target_ms)
        reported_solution_spd = _speedup(reported_ms, solution_ms)

        # Every baseline mode falls back to direct, so with the source timed nothing to report means
        # direct itself OOMed; with the source skipped there is deliberately no baseline.
        reported_ms_str = (f"{reported_ms:.3f} ({reported_option})" if reported_ms is not None
                           else ("skipped" if _skip_source_baseline(run.config) else "OOM"))
        target_ms_str = f"{target_ms:<14.3f}" if target_ms is not None else f"{'—':<14}"
        solution_ms_str = f"{solution_ms:<14.3f}" if solution_ms is not None else f"{'—':<14}"
        t_spd_str = (f"{reported_target_spd:<8.2f}x" if reported_target_spd is not None
                     else f"{'—':<8} ")
        s_spd_str = (f"{reported_solution_spd:<8.2f}x" if reported_solution_spd is not None
                     else f"{'—':<8} ")
        # Accepted gold's measurement stands when the solution fails or is unverified.
        status = ("PASS" if (target_passed and solution_passed)
                  else ("PARTIAL" if row_failed else "UNVERIFIED"))

        print(f"  {workload.name:<23} {reported_ms_str:<28} {target_ms_str}{solution_ms_str}{t_spd_str}{s_spd_str}{_format_max_error(correctness_fields['max_abs_error'])} {status}")

        results.append({
            "workload": workload.name,
            "target_ms": target_ms,
            "solution_ms": solution_ms,
            # Resolved against config.SOURCE_BASELINE; source_baseline_ms holds the raw per-option
            # timings for a reader to re-resolve a different mode without re-benchmarking.
            "target_speedup": reported_target_spd,
            "solution_speedup": reported_solution_spd,
            **baseline_fields,
            "target_stats": target_stats,
            "solution_stats": solution_stats,
            **measured.result_fields(),
            **correctness_fields,
            **_timed_participant_fields("target_", target_correctness, target_timing_oom),
            **_timed_participant_fields("solution_", solution_correctness, solution_timing_oom),
            **_input_variance_fields(inputs_varies, inputs_variance_check_error),
            "target_passed": target_passed,
            "solution_passed": solution_passed,
            "correct": solution_correctness_on_gold_workloads([
                (target_passed, solution_passed,
                 OUTCOME_OOM if solution_timing_oom else solution_correctness["outcome"]),
            ]),
            **_source_fields(reference_state),
            "phase_seconds": {"correctness": correctness_s, **source_phase_s, "measure": measure_s},
        })

    _write_and_summarize(run, results, environment=collect_environment())


def _results_path(run: RunContext) -> str:
    """Where this run's results.json goes: the job's --results-dir when the cluster supplied
    one (creating it), else an explicit --output, else alongside the entry."""
    if run.config.results_dir:
        Path(run.config.results_dir).mkdir(parents=True, exist_ok=True)
        return str(Path(run.config.results_dir) / "results.json")
    return run.config.output or str(run.entry_dir / "results.json")


def _write_and_summarize(run: RunContext, results, *, environment: dict | None = None):
    """Write the results with the run's correctness verdict and print its timing summary."""
    if run.config.output_layouts:
        environment = {**(environment or {}),
                       "output_layouts": [asdict(requirement) for requirement in run.config.output_layouts]}
    write_results(_results_path(run), run.config.entry_name, run.device_name, results,
                  rollup_all_correct(results), environment=environment)

    timed = [r for r in results if r.get("target_ms") or r.get("solution_ms")]
    if not timed:
        return

    baseline = _baseline_mode(run.config)

    def average_against_baseline(impl_ms_key: str) -> float | None:
        """Mean of per-workload (reported baseline / impl) ratios, over the workloads that have both."""
        ratios = []
        for workload_result in timed:
            impl_ms = workload_result.get(impl_ms_key)
            reported_ms, _option = _reported_baseline(workload_result, run.config)
            if impl_ms and reported_ms:
                ratios.append(reported_ms / impl_ms)
        return sum(ratios) / len(ratios) if ratios else None

    if "speedup" in timed[0]:
        average = average_against_baseline("target_ms")
        if average is not None:
            print(f"\nAverage speedup vs {baseline}: {average:.2f}x "
                  f"({len(timed)}/{len(results)} workloads passed)")
    else:
        target_average = average_against_baseline("target_ms")
        solution_average = average_against_baseline("solution_ms")
        if target_average is not None:
            print(f"\nAverage target speedup vs {baseline}: {target_average:.2f}x")
        if solution_average is not None:
            print(f"Average solution speedup vs {baseline}: {solution_average:.2f}x")


def _run_correctness_only(run: RunContext, target_fn: Callable) -> None:
    """Extractor self-verify: compile + correctness of target vs source, NO timing.

    Runs ``_check_impls_against_reference`` per workload (the first call builds+launches each
    kernel, so a build/launch failure surfaces as ``compiles=False``) and writes the standard
    results.json envelope via ``write_results`` — with a per-workload ``compiles`` flag added.

    A workload whose source runs out of memory reports ``correct: None`` with ``compiles`` still
    established by the impl probe, so an extraction is not forced to shrink the PR's own
    benchmark shapes down to what the unfused reference can fit. ``compiles`` is None where nothing
    was even attempted — the inputs themselves didn't fit, so the target's own buildability was
    never put to the test.

    The seed-variance probe runs here too, stamping ``inputs_deterministic``/``inputs_uncomparable``
    onto the row exactly as the timing path does, so the reviewer sees a workload whose inputs are
    not cache-proof at extraction time rather than the gate discovering it after a benchmark. This
    path never times anything, so the probe is the only reason ``_build_make_inputs`` is called.
    """
    # Self-verify runs the full correctness trial count: _check_impls_against_reference frees each
    # trial's tensors between trials (peak stays ~one trial's footprint), and empty_cache between
    # workloads keeps a heavy workload from starving the next.
    results = []
    print(f"\n{'Workload':<25} {'Compiles':<10} {'Correct':<10} {'MaxErr':<12}")
    print("-" * 60)
    for workload in run.active_workloads:
        reference_state, summaries = _check_impls_against_reference(
            run.source_fn, {"TARGET": target_fn}, workload, run.generate_inputs, run.config,
            tolerance_from_reference_only=False,
        )
        correctness = summaries["TARGET"]
        # A target that faulted already carries passed=False, so there is no special case here: the
        # verdict is read as recorded, and running out of memory is not read as failing to build.
        compiles = compiled(correctness["outcome"])
        correct = correctness["passed"]
        print(f"  {workload.name:<23} {str(compiles):<10} {str(correct):<10} "
              f"{_format_max_error(correctness['max_abs_error'])}")
        _, inputs_varies, inputs_variance_check_error = _build_make_inputs(
            workload, run.generate_inputs, run.config)
        results.append({
            "workload": workload.name,
            "compiles": compiles,
            "correct": correct,
            **_correctness_fields(correctness),
            **_source_fields(reference_state),
            **_participant_fields("target_", correctness),
            **_input_variance_fields(inputs_varies, inputs_variance_check_error),
            "n_correctness_trials": correctness["n_trials"],
        })
        _free_cuda_cache()

    # No environment block here: correctness-only is a compile/correctness gate, not a measurement,
    # so there is no timing for a library-version record to contextualise.
    _write_and_summarize(run, results)


def _run_output_layouts_only(config, load_impl, workloads, generate_inputs) -> None:
    """A layout violation disproves correctness; a layout pass leaves numerics unverified."""
    if config.device != "cpu" or config.impl != "solution" or not config.output_layouts:
        raise ValueError("Layout-only validation requires CPU, a solution, and output_layouts")
    if config.n_correctness < 1 or not workloads:
        raise ValueError("Layout checking requires workloads and at least one correctness trial")
    solution_fn = load_impl("solution")
    results = []
    for workload in workloads:
        row = {
            "workload": workload.name, "passed": None, "solution_passed": None,
            "target_passed": None, "target_outcome": OUTCOME_NOT_ATTEMPTED,
            "source_outcome": OUTCOME_NOT_ATTEMPTED, "solution_oracle": None,
            "solution_outcome": OUTCOME_NOT_ATTEMPTED, "solution_error": None,
            "n_correctness_trials": 0,
        }
        make_inputs = make_seeded_input_fn(
            generate_inputs, workload, base_seed=config.seed, device=config.device,
        )
        for trial_index in range(config.n_correctness):
            try:
                inputs = make_inputs(trial_index)
            except Exception as exception:
                input_outcome, input_error = _classify_exception(exception)
                row["inputs_error"] = input_error
                row["inputs_oom"] = input_outcome == OUTCOME_OOM
                break
            try:
                with torch.no_grad():
                    outputs = invoke(solution_fn, inputs)
                row["solution_outcome"] = OUTCOME_RAN
                row["n_correctness_trials"] += 1
                layout_error = output_layout_error(outputs, config.output_layouts)
                del outputs, inputs
            except Exception as exception:
                row["solution_outcome"], row["solution_error"] = _classify_exception(exception)
                del inputs
                break
            if layout_error:
                row.update(passed=False, solution_passed=False, solution_error=layout_error)
                break
        row["compiles"] = compiled(row["solution_outcome"])
        results.append(row)
    environment = {
        "python": sys.version.split()[0], "torch": torch.__version__,
        "validation": "output_layouts_only", "seed": config.seed,
        "output_layouts": [asdict(requirement) for requirement in config.output_layouts],
    }
    Path(config.results_dir).mkdir(parents=True, exist_ok=True)
    write_results(Path(config.results_dir) / "results.json", config.entry_name, "cpu", results,
                  rollup_all_correct(results), environment=environment)


def run_benchmark(
    *,
    config: BenchmarkConfig,
    entry_dir: Path,
    load_impl: Callable[[str], Callable],
    workloads: Sequence,
    quick_workloads: Sequence,
    generate_inputs: Callable,
    compile_modes: Sequence = _COMPILE_MODES,
) -> None:
    active_workloads = quick_workloads if config.quick else workloads
    if config.workload_names is not None:
        selected = set(config.workload_names)
        unknown = selected - {workload.name for workload in active_workloads}
        if not selected or unknown:
            raise ValueError(f"Empty or unknown workload selection: {sorted(unknown)}")
        active_workloads = [workload for workload in active_workloads if workload.name in selected]
    if config.output_layouts_only:
        _run_output_layouts_only(config, load_impl, active_workloads, generate_inputs)
        return
    device_name = ensure_cuda()
    source_fn = load_impl("source")
    print(f"Running {'quick' if config.quick else 'full'} benchmark ({len(active_workloads)} workloads)")
    print(f"Device: {device_name}")
    print(f"Mode: --impl {config.impl}")

    run = RunContext(
        config=config, entry_dir=entry_dir, source_fn=source_fn,
        active_workloads=active_workloads, generate_inputs=generate_inputs,
        device_name=device_name, compile_modes=compile_modes,
    )

    if config.correctness_only:
        _run_correctness_only(run, load_impl("target"))
    elif config.impl == "solution":
        _run_benchmark_solution(run, load_impl("target"), load_impl("solution"))
    else:
        _run_benchmark_target(run, load_impl(config.impl))
