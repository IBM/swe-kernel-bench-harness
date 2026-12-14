"""Shared utilities for swe-kernel-bench entries."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence

try:
    from swe_kernel_bench.output_layout import OutputLayout, output_layout_error
except ModuleNotFoundError:
    from output_layout import OutputLayout, output_layout_error

# torch is optional AT IMPORT TIME only. The timing/correctness functions all need it and only
# ever run on a GPU cluster, but the pure-Python parts — write_results, _summarize,
# _correctness_error — don't touch it. Degrading to None keeps those importable in a torch-free
# process; a torch-dependent function called without torch raises below.
try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised only in torch-free test envs
    torch = None


def _compute_infra_fingerprint() -> str:
    """Lazy import so merely importing bench_utils doesn't require infra_fingerprint.

    Only write_results() needs it, so lean consumers (e.g. the blind verify driver, which reuses
    check_correctness/benchmark_* but writes its own results) needn't bundle that module.
    """
    try:
        from swe_kernel_bench_harness.infra_fingerprint import compute_infra_fingerprint
    except ModuleNotFoundError:
        from infra_fingerprint import compute_infra_fingerprint
    return compute_infra_fingerprint()


def _clear_l2_cache(device: str = "cuda") -> None:
    """Thrash L2 cache with a 256MB fill to measure cold-cache performance."""
    dummy = torch.empty((32, 1024, 1024), dtype=torch.int64, device=device)
    dummy.fill_(42)
    del dummy


def _prepare_timing(device: str) -> None:
    """Queue launch headroom and clear L2 before the timed event interval."""
    # Give the CPU time to queue asynchronous work and event records before GPU timing starts,
    # reducing measured GPU idle time while waiting for CPU submission.
    torch.cuda._sleep(2_000_000)
    _clear_l2_cache(device=device)


# The uncompiled source timing's option key — `benchmark_solo(source_fn)` with no torch.compile.
# Written under "direct"; "eager" is the same measurement's key in result files written before the
# rename, and every reader accepts either (DIRECT_BASELINE_KEYS, _direct_baseline). "direct" is also
# a SOURCE_BASELINE mode value; passing the legacy "eager" as a mode resolves identically.
DIRECT_BASELINE = "direct"
DIRECT_BASELINE_KEYS = ("direct", "eager")


def _direct_baseline(options: dict) -> tuple[float | None, str]:
    """The uncompiled (direct) source timing and the option key it was stored under.

    Resolves whichever of the direct-baseline keys a result file used, so a reader asking for the
    direct baseline never misses an old file's timing. A key present with a None value (the direct
    timing itself OOMed) is returned as (None, key), not skipped.
    """
    for option in DIRECT_BASELINE_KEYS:
        if option in options:
            return options[option], option
    return None, DIRECT_BASELINE


def effective_baseline_mode(configured_mode: str, source_type: str | None) -> str:
    """The baseline mode a speedup is actually measured against, given the source's type.

    torch.compile only meaningfully accelerates a PyTorch source; wrapping a hand-written
    CUDA/Triton/cupy kernel in it adds dispatch overhead and no compilation win, so a compile-mode
    baseline runs slower than the kernel's own native runtime and overstates the target's speedup.
    A non-pytorch source is therefore always measured against the direct (uncompiled) timing,
    whatever the configured mode; a pytorch source (or an unknown/absent source_type) keeps the
    configured mode. Idempotent, so resolving an already-effective mode is a no-op.
    """
    if source_type is not None and source_type != "pytorch":
        return DIRECT_BASELINE
    return configured_mode


def resolve_baseline_ms(source_baseline_ms: dict, mode: str) -> tuple[float | None, str]:
    """The source timing (ms) a speedup is measured against, and which source option it was.

    One definition with two readers on opposite sides of the SSH boundary: the driver prints
    against it on the cluster, where config.py is not uploaded and the mode therefore arrives as
    ``--source-baseline``; ``benchmark_result._WorkloadResult.baseline_ms`` reads persisted results
    against it locally. A compile mode that is missing or failed falls back to the direct timing, so
    a per-workload compile failure degrades the denominator instead of dropping the workload.
    """
    options = source_baseline_ms or {}
    direct_ms, direct_option = _direct_baseline(options)
    if mode in DIRECT_BASELINE_KEYS:
        return direct_ms, direct_option
    if mode == "compile_default":
        value = options.get("compile_default")
        return (value, "compile_default") if value is not None else (direct_ms, direct_option)
    if mode == "min_source":
        candidates = [(option, ms) for option, ms in options.items() if ms is not None]
        if not candidates:
            return None, "none"
        option, ms = min(candidates, key=lambda option_ms: option_ms[1])
        return ms, option
    raise ValueError(f"Unknown SOURCE_BASELINE mode: {mode!r}")


def _summarize(times: list[float]) -> dict:
    times_sorted = sorted(times)
    median = times_sorted[len(times_sorted) // 2]
    mean = sum(times_sorted) / len(times_sorted)
    variance = sum((t - mean) ** 2 for t in times_sorted) / len(times_sorted)
    return {
        "median": median,
        "mean": mean,
        "std": variance ** 0.5,
        "min": times_sorted[0],
        "max": times_sorted[-1],
        "num_iters": len(times_sorted),
        "times": times_sorted,
    }


def _summarize_memory(memory_mb: list[float]) -> dict:
    memory_sorted = sorted(memory_mb)
    return {
        "median_peak_mb": memory_sorted[len(memory_sorted) // 2],
        "max_peak_mb": memory_sorted[-1],
        "min_peak_mb": memory_sorted[0],
    }


def invoke(fn, args):
    """Call fn with args unpacked as kwargs (dict) or positionally (tuple/list)."""
    return fn(**args) if isinstance(args, dict) else fn(*args)


def clone_args(args):
    """A copy of ``args`` sharing no array memory with it, so one participant cannot see another's writes.

    torch tensors go through torch's own deepcopy with one memo for the whole structure: leaves that
    view one buffer still view one (new) buffer, with their offsets, strides and requires_grad. A
    tensor with autograd history (an output computed under ``enable_grad``) is copied detached, as
    torch's deepcopy refuses it. numpy/cupy arrays keep their memory layout; scipy/cupyx sparse
    matrices use their own ``copy()``; dict/tuple/list are rebuilt; anything else (scalars, None,
    strings, dtypes) is returned as is.

    Not isolated by any copy: an address stored as data (a tensor of ``data_ptr()`` values) still
    points into the original buffers. Pinned host memory comes back pageable.
    """
    return _copy_value(args, {})


def _copy_value(value, memo: dict):
    """``clone_args`` for one value. Module-level with ``memo`` passed in: a self-recursive closure
    is a reference cycle, which would keep the memo — every original and copy — alive on the device
    until the garbage collector happened to run."""
    if isinstance(value, dict):
        return {key: _copy_value(item, memo) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_copy_value(item, memo) for item in value)
    if isinstance(value, list):
        return [_copy_value(item, memo) for item in value]
    if torch is not None and isinstance(value, torch.Tensor):
        return copy.deepcopy(value if value.is_leaf else value.detach(), memo)
    if all(hasattr(value, attr) for attr in ("shape", "dtype", "copy")):
        if isinstance(getattr(value, "format", None), str):
            return value.copy()         # a sparse matrix, which takes no layout argument
        return value.copy(order="K")
    return value


def make_seeded_input_fn(generate_inputs, workload, *, base_seed: int, device: str = "cuda"):
    """Build ``make_inputs(index) -> args``, reseeding torch RNG per index before generating.

    This is what makes the benchmark cache-proof: every *measured* iteration gets a distinct
    input, so a solution memoizing its output on a repeated input can't post a fake speedup.
    Generation happens outside the CUDA timing window and so costs nothing in the reported number.

    Deterministic in ``index`` (``manual_seed(base_seed + index)``), so source, target, and
    solution all see the identical input at a given index and the speedup ratios stay
    apples-to-apples.

    A ``generate_inputs`` that ignores the RNG defeats this — see ``inputs_vary_across_seeds``.
    """
    def make_inputs(index: int):
        torch.manual_seed(base_seed + index)
        return generate_inputs(workload, device=device)
    return make_inputs


# Sparse containers, whose value lives in component arrays rather than in an elementwise `==`.
# Keyed by the `format` attribute scipy.sparse and cupyx.scipy.sparse both expose. `lil`/`dok`
# are absent: they publish no array triple, so they stay undecidable.
_SPARSE_COMPONENTS = {
    "coo": ("data", "row", "col"),
    "csr": ("data", "indices", "indptr"),
    "csc": ("data", "indices", "indptr"),
    "bsr": ("data", "indices", "indptr"),
    "dia": ("data", "offsets"),
}


def _sparse_components(operand) -> tuple | None:
    """The arrays defining a sparse matrix's value, or None if this is not one we can decompose."""
    sparse_format = getattr(operand, "format", None)
    names = _SPARSE_COMPONENTS.get(sparse_format) if isinstance(sparse_format, str) else None
    if names is None or not all(hasattr(operand, name) for name in names):
        return None
    return tuple(getattr(operand, name) for name in names)


def _all_equal(verdicts) -> bool | None:
    """Three-valued AND over the part-wise verdicts of one structural comparison.

    A definite mismatch in any part decides the whole; short of that, a single undecidable part
    leaves the whole undecided. Distinct from ``all_verified``, which *drops* its unknowns: an
    unverified workload is excluded from a correctness rollup, whereas an uncomparable part is
    precisely what a caller must not be told is equal.
    """
    result: bool | None = True
    for verdict in verdicts:
        if verdict is False:
            return False
        if verdict is None:
            result = None
    return result


def _decide(compare) -> bool | None:
    """One leaf comparison, reducing any failure to answer into None (undecidable).

    Totality is the invariant: the array library is the entry's choice, so the set of types
    reaching here is open-ended, and several define ``==`` as something other than an elementwise
    comparison or leave it unimplemented. A guard that cannot answer must cost its caller the
    answer alone and never the run's measurements. A memory refusal is not an undecidable
    comparison but a fact about these shapes, which the caller attributes, so it propagates.
    """
    try:
        return bool(compare())
    except Exception as exc:
        # Read off the module attribute rather than a constant bound at import: torch is optional
        # here, and where it is stood in for the substitute defines its own refusal class.
        if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
            raise
        return None


def _args_equal(a, b) -> bool | None:
    """Structural equality for generate_inputs outputs, or None where the types cannot be compared.

    Total by construction: dict / tuple / list / torch tensor / sparse matrix / duck-typed array /
    scalar each either decide or reduce to None, and nothing escapes but a memory refusal.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return False
        return _all_equal(_args_equal(a[key], b[key]) for key in a)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            return False
        return _all_equal(_args_equal(left, right) for left, right in zip(a, b))
    if torch is not None and isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        # Undecidable for the sparse layouts, where torch.equal is unimplemented.
        return _decide(lambda: torch.equal(a, b))
    # Sparse matrices before the duck-typed branch below: they carry `.shape` and `.dtype`, so they
    # would enter it, and `(a == b).all()` is unimplemented for them.
    a_components, b_components = _sparse_components(a), _sparse_components(b)
    if a_components is not None or b_components is not None:
        if a_components is None or b_components is None:
            return False
        if a.shape != b.shape or a.dtype != b.dtype or a.nnz != b.nnz:
            return False
        return _all_equal(_args_equal(left, right)
                          for left, right in zip(a_components, b_components))
    # cupy/numpy arrays, duck-typed because the array library is the entry's choice and this module
    # must import neither. They cannot fall through to the scalar path: there `a == b` is
    # elementwise, and bool() of a multi-element array raises instead of answering.
    if all(hasattr(operand, attr) for operand in (a, b) for attr in ("shape", "dtype")):
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        return _decide(lambda: (a == b).all())
    return _decide(lambda: a == b)


def inputs_vary_across_seeds(make_inputs, *, num_samples: int = 3) -> bool | None:
    """Whether ``make_inputs`` yields different inputs for different indices; None if undecidable.

    False means ``generate_inputs`` is deterministic (ignores the seed), so the timing
    loop reuses identical inputs and an output-memoizing solution cannot be caught for
    that workload. None means the inputs are of a type ``_args_equal`` cannot compare, so neither
    can be established. Callers should surface both as un-protectable rather than
    treat their speedups as cache-proof.
    """
    first = make_inputs(0)
    verdicts = [_args_equal(first, make_inputs(index)) for index in range(1, num_samples + 1)]
    if any(verdict is False for verdict in verdicts):
        return True
    return False if all(verdict is True for verdict in verdicts) else None


def _warmup(fn, make_inputs, num_warmup: int, label: str) -> None:
    """Run one function's untimed warmup iterations, naming it if it fails to run at all.

    A memory refusal propagates with its class intact: ``OutOfMemoryError`` subclasses
    ``RuntimeError``, and callers dispatch on the class to record the refusal and keep the run
    going, so re-raising it as a plain ``RuntimeError`` would erase what separates "this shape does
    not fit" from "this kernel is broken". Warmup is where that matters most, being a
    memory-limited impl's first allocation.
    """
    try:
        for warmup_idx in range(num_warmup):
            invoke(fn, make_inputs(warmup_idx))
        torch.cuda.synchronize()
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError as exc:
        raise RuntimeError(f"{label} failed during warmup: {exc}") from exc


def benchmark_solo(
    fn,
    make_inputs,
    *,
    num_warmup: int,
    num_iters: int,
    discard_first: int = 1,
    device: str = "cuda",
    track_memory: bool = False,
) -> dict:
    """Time one function in its own back-to-back loop with L2 flush between iterations.

    ``make_inputs(index)`` supplies the arguments for each call. Warmup uses indices
    ``0..num_warmup-1``; each measured iteration uses a distinct index
    ``num_warmup + trial_idx``, so measured inputs never coincide with warmup inputs and
    an output cache warmed during warmup cannot hit a measured call. Input generation runs
    before the CUDA event window, so it is excluded from the reported timing.

    Returns stats dict (median, mean, std, min, max, num_iters, times).
    If track_memory=True, adds a "memory" sub-dict with peak GPU memory stats.
    """
    _warmup(fn, make_inputs, num_warmup, "Kernel")

    torch.cuda.empty_cache()

    times = []
    memory_mb = []

    for trial_idx in range(num_iters + discard_first):
        args = make_inputs(num_warmup + trial_idx)
        torch.cuda.synchronize()  # ensure input generation is complete before timing
        _prepare_timing(device=device)

        if track_memory:
            torch.cuda.reset_peak_memory_stats(device)

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        invoke(fn, args)
        end.record()
        torch.cuda.synchronize()

        if trial_idx >= discard_first:
            times.append(start.elapsed_time(end))
            if track_memory:
                memory_mb.append(torch.cuda.max_memory_allocated(device) / (1024 ** 2))

        # Drop this iteration's tensors only after synchronization and peak collection. The next
        # make_inputs call must not overlap its allocation with the previous input set.
        del args

    stats = _summarize(times)
    if track_memory:
        stats["memory"] = _summarize_memory(memory_mb)
    return stats


def benchmark_paired(
    fn_a,
    fn_b,
    make_inputs,
    *,
    num_warmup: int,
    num_iters: int,
    discard_first: int = 1,
    device: str = "cuda",
) -> tuple[dict, dict]:
    """Interleave two same-type kernels for head-to-head comparison.

    Each iteration: fresh input → L2 flush → A (with memory) → L2 flush → B (with memory).
    Both kernels experience symmetric I-cache conditions since they are the same type, and
    both start from the SAME input in a given iteration (one ``make_inputs`` call per iteration)
    so the A-vs-B comparison stays exact while the input still varies across iterations. B runs
    on a ``clone_args`` copy taken before A can write into the inputs (a KV cache, an in-place
    add), so it never times A's leftovers. A's inputs stay live through B, as the copy may hold
    addresses into them; each peak is one input set plus that kernel's own allocations, the other
    kernel's set being excluded.

    Returns (a_stats, b_stats), each with timing and memory sub-dicts.
    """
    _warmup(fn_a, make_inputs, num_warmup, "Kernel A")
    _warmup(fn_b, make_inputs, num_warmup, "Kernel B")

    torch.cuda.empty_cache()

    times_a = []
    times_b = []
    memory_a_mb = []
    memory_b_mb = []

    for trial_idx in range(num_iters + discard_first):
        args = make_inputs(num_warmup + trial_idx)
        allocated_before_copy = torch.cuda.memory_allocated(device)
        args_b = clone_args(args)
        copy_mb = (torch.cuda.memory_allocated(device) - allocated_before_copy) / (1024 ** 2)
        torch.cuda.synchronize()  # ensure input generation is complete before timing

        # --- A ---
        _prepare_timing(device=device)
        torch.cuda.reset_peak_memory_stats(device)
        start_a = torch.cuda.Event(enable_timing=True)
        end_a = torch.cuda.Event(enable_timing=True)
        start_a.record()
        invoke(fn_a, args)
        end_a.record()
        torch.cuda.synchronize()

        peak_a = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - copy_mb

        # --- B ---
        _prepare_timing(device=device)
        torch.cuda.reset_peak_memory_stats(device)
        start_b = torch.cuda.Event(enable_timing=True)
        end_b = torch.cuda.Event(enable_timing=True)
        start_b.record()
        invoke(fn_b, args_b)
        end_b.record()
        torch.cuda.synchronize()

        peak_b = torch.cuda.max_memory_allocated(device) / (1024 ** 2) - copy_mb
        del args, args_b

        if trial_idx >= discard_first:
            times_a.append(start_a.elapsed_time(end_a))
            times_b.append(start_b.elapsed_time(end_b))
            memory_a_mb.append(peak_a)
            memory_b_mb.append(peak_b)

    stats_a = _summarize(times_a)
    stats_a["memory"] = _summarize_memory(memory_a_mb)

    stats_b = _summarize(times_b)
    stats_b["memory"] = _summarize_memory(memory_b_mb)

    return stats_a, stats_b


DEFAULT_TOLERANCE = 1e-2

# Keyed by real torch.dtype objects, not strings: a mistyped `torch.floast32` is an immediate
# AttributeError, whereas a mistyped string key would silently miss and fall back to
# DEFAULT_TOLERANCE — 100x looser for fp32, letting a wrong kernel pass correctness.
# Built on first use rather than at import, so the torch-free paths above stay importable.
_TOLERANCES: dict[str, dict] | None = None


def _tolerance_tables() -> dict[str, dict]:
    """Build (once) the atol/rtol tables keyed by torch.dtype.

    atol is the fixed error floor that dominates near zero, where the relative term
    rtol*|expected| vanishes. rtol scales the allowed error with the value's magnitude.
    Inspired by torchbench (PyTorch Benchmark Suite).
    """
    global _TOLERANCES
    if _TOLERANCES is None:
        if torch is None:
            raise RuntimeError(
                "torch is required for correctness tolerances but is not installed")
        _TOLERANCES = {
            "atol": {
                # fp64 carries ~15-16 significant digits; hold it an order of magnitude
                # tighter than fp32 so a genuinely double-precision kernel isn't validated
                # at fp32 slack. Not so tight that legitimate fp64 reduction-order
                # differences (~1e-12) fail.
                torch.float64: 1e-6,
                torch.float32: 1e-4,
                torch.float16: 1e-2,
                torch.bfloat16: 1e-2,
                # fp8 stays tight near zero — its smallest representable steps there are
                # tiny (~2**-9 subnormal for e4m3), so the coarse relative spacing must NOT
                # leak into the absolute floor or a wrong near-zero output would pass.
                torch.float8_e4m3fn: 1e-2,
                torch.float8_e5m2: 1e-2,
            },
            # fp8 is extremely coarse — adjacent representable values are ~1 mantissa step
            # apart (2**-3 for e4m3, 2**-2 for e5m2), so two correct fp8 kernels can round a
            # value to neighboring codes and differ by a full ULP. Using the format's
            # relative precision lets such ties pass while genuinely wrong outputs (off by
            # many ULPs) still fail.
            "rtol": {
                torch.float64: 1e-6,
                torch.float32: 1e-4,
                torch.float16: 1e-2,
                torch.bfloat16: 1e-2,
                torch.float8_e4m3fn: 0.125,
                torch.float8_e5m2: 0.25,
            },
        }
    return _TOLERANCES


def _discrete_output_kind(dtype) -> str | None:
    """Identify bool and integer dtypes without classifying unknown dtypes as integers."""
    if torch is None:
        raise RuntimeError("torch is required for correctness comparisons but is not installed")
    if dtype == torch.bool:
        return "boolean"
    try:
        torch.iinfo(dtype)
    except TypeError:
        return None
    return "integer"


def _get_tolerance(dtype, tolerance_name: str) -> float:
    if dtype is None:
        return DEFAULT_TOLERANCE
    if _discrete_output_kind(dtype) is not None:
        return 0.0
    return _tolerance_tables()[tolerance_name].get(dtype, DEFAULT_TOLERANCE)


def get_atol(dtype) -> float:
    """Return the absolute tolerance floor for a torch dtype."""
    return _get_tolerance(dtype, "atol")


def get_rtol(dtype) -> float:
    """Return the magnitude-relative tolerance for a torch dtype."""
    return _get_tolerance(dtype, "rtol")


def _to_torch(tensor) -> torch.Tensor:
    """Convert a tensor-like object or numeric scalar to a PyTorch tensor for comparison.

    Handles CuPy ndarrays, CuPy sparse matrices, and NumPy arrays via
    the __cuda_array_interface__ / __array__ protocols.
    """
    if isinstance(tensor, torch.Tensor):
        return tensor
    if isinstance(tensor, (bool, int, float, complex)):
        return torch.as_tensor(tensor)
    # CuPy sparse matrices (csr_matrix, csc_matrix, etc.) — densify first
    if hasattr(tensor, "toarray"):
        tensor = tensor.toarray()
    # CuPy ndarrays expose __cuda_array_interface__
    if hasattr(tensor, "__cuda_array_interface__"):
        return torch.as_tensor(tensor, device="cuda")
    # NumPy arrays or anything with __array__
    if hasattr(tensor, "__array__"):
        return torch.from_numpy(tensor.__array__())
    return tensor


def _buffer_spans(value) -> list[tuple[int, int]]:
    """``[start, end)`` address ranges of the buffers behind every array leaf of ``value``.

    A torch tensor contributes its whole storage, and a numpy/cupy view its root array, so two views
    of one buffer overlap even where the views themselves do not. Ranges carry no device: CUDA's
    unified virtual addressing puts host and device allocations in one address space. A leaf whose
    buffer cannot be read contributes nothing.
    """
    if isinstance(value, dict):
        return [span for item in value.values() for span in _buffer_spans(item)]
    if isinstance(value, (tuple, list)):
        return [span for item in value for span in _buffer_spans(item)]
    components = _sparse_components(value)
    if components is not None:
        return _buffer_spans(components)
    try:
        if torch is not None and isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            start, size = storage.data_ptr(), storage.nbytes()
        else:
            while getattr(value, "base", None) is not None and hasattr(value.base, "nbytes"):
                value = value.base
            interface = getattr(value, "__cuda_array_interface__", None)
            # A 0-d host value (a numpy scalar) exposes a temporary buffer whose address is reused.
            if interface is None and getattr(value, "shape", None) != ():
                interface = getattr(value, "__array_interface__", None)
            if interface is None:
                return []
            start, size = interface["data"][0], value.nbytes
    except Exception:  # noqa: BLE001 — a guard must not cost the comparison it guards
        return []
    return [(start, start + size)] if size > 0 else []


def _shares_memory(reference_out, impl_out) -> bool:
    """Whether any buffer behind ``impl_out`` overlaps one behind ``reference_out``."""
    impl_spans = _buffer_spans(impl_out)
    return any(start < impl_end and impl_start < end
               for start, end in _buffer_spans(reference_out)
               for impl_start, impl_end in impl_spans)


def _correctness_error(message: str) -> dict:
    """A failed-correctness result (infinite error, zero tolerance) with a message."""
    return {
        "passed": False,
        "max_abs_error": float("inf"),
        "mean_abs_error": float("inf"),
        "atol": 0.0,
        "rtol": 0.0,
        "error": message,
    }


def check_correctness(source_out, target_out, *, tolerance_from_reference_only: bool,
                      output_layouts: Sequence[OutputLayout] = ()) -> dict:
    """Compare outputs and return correctness metrics.

    Accepts single tensors, numeric scalars, or tuples/lists of outputs (multi-output kernels).
    Also handles NumPy/CuPy ndarrays and sparse matrices by converting to torch.

    Source-vs-gold validation uses the max tolerance over both output dtypes, accommodating
    precision changes in the extracted optimization. Solution checks set
    ``tolerance_from_reference_only=True``: only ``source_out`` (the reference) sets the tolerance,
    so a solution cannot loosen its accuracy requirement by returning a coarser dtype.
    See _tolerance_tables: fp64→1e-6, fp32→1e-4, fp16/bf16→1e-2,
    fp8 coarse rtol, unknown→1e-2. Integer and boolean outputs require exact equality before
    floating conversion, with zero tolerance. Integer widths may differ; boolean outputs must
    remain boolean, and discrete outputs cannot be compared to floating/complex outputs.
    There are no caller-supplied tolerance overrides — the tensors decide. See
    docs/benchmarking_methodology.md.

    output_layouts checks declared candidate layouts before conversion. Drivers must
    validate the original reference before snapshotting it with output_layout_error.

    Returns dict with: passed, max_abs_error, mean_abs_error, atol, rtol, error.
    On shape mismatch or exception, passed=False with an error message. So too when the two outputs
    share memory: the comparison would then read one buffer twice and pass whatever it holds.
    """
    layout_error = output_layout_error(target_out, output_layouts)
    if layout_error is not None:
        return _correctness_error(layout_error)
    if _shares_memory(source_out, target_out):
        return _correctness_error(
            "output shares memory with the reference output, so the comparison cannot fail")

    source_values = source_out if isinstance(source_out, (tuple, list)) else (source_out,)
    target_values = target_out if isinstance(target_out, (tuple, list)) else (target_out,)
    source_outs = [_to_torch(value) for value in source_values if value is not None]
    target_outs = [_to_torch(value) for value in target_values if value is not None]

    if len(source_outs) != len(target_outs):
        return _correctness_error(
            f"Output count mismatch: expected {len(source_outs)}, got {len(target_outs)}")

    max_err = 0.0
    mean_err = 0.0
    passed = True
    max_atol = 0.0
    max_rtol = 0.0
    for output_index, (source_tensor, target_tensor) in enumerate(zip(source_outs, target_outs)):
        if not isinstance(source_tensor, torch.Tensor) or not isinstance(target_tensor, torch.Tensor):
            return _correctness_error(f"Unsupported output type at output {output_index}")
        if source_tensor.shape != target_tensor.shape:
            return _correctness_error(
                f"Shape mismatch at output {output_index}: expected {source_tensor.shape}, got {target_tensor.shape}")
        source_kind = _discrete_output_kind(source_tensor.dtype)
        target_kind = _discrete_output_kind(target_tensor.dtype)
        if source_kind is not None or target_kind is not None:
            if source_kind != target_kind:
                return _correctness_error(
                    f"Output kind mismatch at output {output_index}: expected {source_tensor.dtype}, "
                    f"got {target_tensor.dtype}; integer/boolean outputs require matching kinds")
            source_is_signed = source_kind == "integer" and torch.iinfo(source_tensor.dtype).min < 0
            if source_kind == "boolean" or (
                source_tensor.dtype == target_tensor.dtype
                and (source_is_signed or source_tensor.dtype == torch.uint8)
            ):
                # Compare native matching dtypes without allocating widened copies of large caches.
                exact_match = torch.equal(source_tensor, target_tensor)
            else:
                # int64 preserves every signed integer and the bits of uint64. A wrapped uint64
                # must not compare equal to a negative signed integer with the same bits.
                source_integer = source_tensor.to(torch.int64)
                target_integer = target_tensor.to(torch.int64)
                target_is_signed = torch.iinfo(target_tensor.dtype).min < 0
                if source_is_signed != target_is_signed:
                    signed_tensor = source_integer if source_is_signed else target_integer
                    if (signed_tensor < 0).any().item():
                        return _correctness_error(
                            f"Exact integer mismatch at output {output_index}: "
                            "negative signed values cannot equal unsigned values")
                exact_match = torch.equal(source_integer, target_integer)
            if not exact_match:
                return _correctness_error(
                    f"Exact {source_kind} mismatch at output {output_index}: values must match "
                    "elementwise with zero tolerance")
            continue
        out_atol = get_atol(source_tensor.dtype)
        out_rtol = get_rtol(source_tensor.dtype)
        if not tolerance_from_reference_only:
            out_atol = max(out_atol, get_atol(target_tensor.dtype))
            out_rtol = max(out_rtol, get_rtol(target_tensor.dtype))
        max_atol = max(max_atol, out_atol)
        max_rtol = max(max_rtol, out_rtol)

        if source_tensor.numel() == 0:
            continue

        source_float = source_tensor.float()
        target_float = target_tensor.float()
        diff = (source_float - target_float).abs()
        max_err = max(max_err, diff.max().item())
        mean_err = max(mean_err, diff.mean().item())

        # torch.allclose(a, b) checks |a - b| <= atol + rtol * |b|, so passing the source
        # as the second argument scales the relative term off the reference value.
        if not torch.allclose(target_float, source_float, atol=out_atol, rtol=out_rtol):
            passed = False

    return {
        "passed": passed,
        "max_abs_error": max_err,
        "mean_abs_error": mean_err,
        "atol": max_atol,
        "rtol": max_rtol,
    }


def ensure_cuda() -> str:
    """Check CUDA availability; exit if not available. Returns device name.

    Every benchmark run enters through here (driver_utils.run_benchmark), so this is also where
    a torch-free environment is caught (see the optional import at the top).
    """
    if torch is None:
        print("ERROR: torch is not installed. This benchmark requires torch on a GPU node.")
        sys.exit(1)
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available. This benchmark requires a GPU.")
        sys.exit(1)
    return torch.cuda.get_device_name(0)




_PROBE_PACKAGES = ["torch", "triton"]


def collect_environment() -> dict:
    """Collect versions of key GPU libraries installed in the current environment."""
    import importlib as _importlib

    environment = {"python": sys.version.split()[0]}
    for package_name in _PROBE_PACKAGES:
        try:
            module = _importlib.import_module(package_name)
            environment[package_name] = getattr(module, "__version__", "unknown")
        except ImportError:
            pass
    try:
        environment["cuda"] = torch.version.cuda or "N/A"
    except AttributeError:
        pass
    return environment


# --- Per-participant execution outcome ------------------------------------------------
# What happened when one participant (the source, the gold target, a solution) was run on one
# workload. Recorded per participant rather than as a single per-workload flag: running out of
# memory is a property of the code that ran, and for many entries the whole point is that the
# target fits a shape the source cannot.
OUTCOME_RAN = "ran"                      # built, launched, returned a result
OUTCOME_OOM = "oom"                      # launched, then the allocator refused
OUTCOME_FAULTED = "faulted"              # raised for a non-memory reason
OUTCOME_NOT_ATTEMPTED = "not_attempted"  # never run, so nothing about it is known


def compiled(outcome: str | None) -> bool | None:
    """Did this participant's code build and launch on this workload? Tri-state.

    Separate from memory: an implementation that builds fine and then runs out of memory reads
    True here, and one that was never attempted reads None — nothing can be asserted about code
    that did not run, in either direction. Only a non-memory fault is evidence against it.

    An OOM raised from inside a JIT's own autotuning is not distinguished from one raised by the
    kernel it was compiling; the recorded error message is the only witness to which it was.
    """
    if outcome in (OUTCOME_RAN, OUTCOME_OOM):
        return True
    if outcome == OUTCOME_FAULTED:
        return False
    return None


def all_verified(verdicts) -> bool | None:
    """Reduce per-workload correctness verdicts to one, keeping the tri-state.

    Used for gold correctness and compilation rollups. Solution acceptance separately requires
    every gold-accepted workload to be verified.

    A ``None`` verdict means the comparison never happened — one of its two sides produced no
    output, because the reference ran out of memory on these shapes or the implementation itself
    did (see ``driver_utils._check_impls_against_reference``). That is neither a pass nor a
    failure, so it is excluded. ``all([])`` is ``True``, so a set with nothing verified reduces to
    ``None`` rather than to a clean pass; it is each caller's business whether that counts as
    correct.

    Also used for the ``compiles`` bit, whose tri-state is the same shape and has the same trap.
    """
    verified = [verdict for verdict in verdicts if verdict is not None]
    return all(verified) if verified else None


def solution_correctness_on_gold_workloads(
    verdicts: Iterable[tuple[bool | None, bool | None, str | None]],
) -> bool | None:
    """Require a passing, OOM-free solution on every workload with accepted gold."""
    required_verdicts = [
        False if solution_outcome == OUTCOME_OOM else solution_passed
        for gold_passed, solution_passed, solution_outcome in verdicts
        if gold_passed is True
    ]
    return _all_equal(required_verdicts) if required_verdicts else None


def rollup_all_correct(rows: list[dict]) -> bool:
    """Whether a run satisfies its gold or solution correctness policy.

    Solo verdicts come from passed/correct; a source OOM never erases a recorded gold failure.
    """
    if any("solution_passed" in row for row in rows):
        return solution_correctness_on_gold_workloads(
            (row.get("target_passed"), row.get("solution_passed"), row.get("solution_outcome"))
            for row in rows
        ) is True
    return all_verified(row.get("passed", row.get("correct")) for row in rows) is True


def write_results(
    path: str | Path,
    entry_name: str,
    device_name: str,
    results: list[dict],
    all_correct: bool,
    *,
    environment: dict | None = None,
) -> None:
    """Write benchmark results to JSON (CCC-compatible format)."""
    benchmarks = []
    for result in results:
        record = dict(result)
        if "correct" in record:
            record["passed"] = record.pop("correct")
        benchmarks.append(record)

    if not all_correct:
        # `is False` and not `not b.get("passed", True)`: passed=None means the workload was
        # never verified (reference OOM), and `not None` would misreport it as a failure.
        failed_workloads = [benchmark for benchmark in benchmarks
                            if benchmark.get("passed") is False]
        error_details = []
        for workload_result in failed_workloads:
            workload_name = workload_result.get("workload", "?")
            # Prefer an explicit exception message from the failing implementation. Every message
            # on a row is prefixed with whoever raised it; the solution's comes first because on a
            # paired row both may be set and the solution is what that run is about.
            workload_error = (
                workload_result.get("solution_error")
                or workload_result.get("target_error")
            )
            if workload_error:
                error_details.append(f"{workload_name}: {workload_error}")
            else:
                # No exception: max_abs_error is the true max across impls, not masked to 0 for a
                # failing impl, so it reflects the real deviation.
                max_err = workload_result.get("max_abs_error")
                error_details.append(f"{workload_name}: correctness check failed (max_abs_error={max_err})")
        unverified = [benchmark for benchmark in benchmarks if benchmark.get("passed") is None]
        missing_solution_checks = [
            benchmark for benchmark in benchmarks
            if benchmark.get("target_passed") is True and benchmark.get("solution_passed") is None
        ]
        if error_details:
            error_msg = "; ".join(error_details)
        elif missing_solution_checks:
            workload_names = ", ".join(
                benchmark.get("workload", "?") for benchmark in missing_solution_checks)
            error_msg = f"solution verification incomplete on gold-accepted workloads: {workload_names}"
        elif benchmarks and len(unverified) == len(benchmarks):
            error_msg = (f"no workload was verified: nothing was comparable on any of the "
                         f"{len(benchmarks)} workloads")
        else:
            error_msg = "correctness check failed"
    else:
        error_msg = None

    output = {
        "status": "success" if all_correct else "failed",
        "entry_name": entry_name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "device": device_name,
        "all_correct": all_correct,
        "infra_fingerprint": _compute_infra_fingerprint(),
        "benchmarks": benchmarks,
    }
    if error_msg:
        output["error_msg"] = error_msg
    if environment is not None:
        output["environment"] = environment
    with open(path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\nResults written to: {path}")
