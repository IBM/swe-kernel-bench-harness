"""Contract tests for the ``driver_utils`` run modes and the rows they emit.

``driver_utils`` runs ON the GPU cluster and builds every per-workload result row as a plain
dict (no pydantic there — see ``cluster_setup.BENCHMARK_ENV_DEPS``). Those rows are the wire
format that ``benchmark_cluster._write_benchmark_record`` and the ``benchmark_result`` models read
back, and the reading models are ``extra="ignore"`` — so a renamed or dropped key vanishes
silently instead of raising. Hence the per-mode row keys are pinned here.

The timing/correctness primitives are stubbed, leaving only dispatch and record assembly under
test; ``tests/test_timing_anticache.py`` and ``tests/test_input_sequence.py`` cover the real
primitives on a GPU.

torch is stubbed module-locally via monkeypatch (``driver_utils`` and ``bench_utils`` both import
it optionally), so this file runs off-cluster without perturbing the ``importorskip("torch")``
modules.
"""

from __future__ import annotations

import json
import types

import numpy
import pytest
from fake_torch import FakeOutOfMemoryError, stub_driver_torch

from swe_kernel_bench_harness import bench_utils
from swe_kernel_bench_harness import driver_utils as du
from swe_kernel_bench_harness.node_driver_wrapper import BenchmarkConfig


def _fake_stats(median_ms):
    return {"median": median_ms, "mean": median_ms, "std": 0.0, "min": median_ms,
            "max": median_ms, "num_iters": 1, "times": [median_ms],
            "memory": {"median_peak_mb": 8.0, "max_peak_mb": 8.0, "min_peak_mb": 8.0}}


# The real function, captured before any fixture stubs it, for the one test that exercises its
# own OOM guard rather than the loops that call it.
_REAL_TIME_SOURCE_BASELINES = du._time_source_baselines


def _stub_torch_and_primitives(monkeypatch):
    """Stub torch + the bench_utils timing/correctness primitives on the driver module."""
    stub_driver_torch(monkeypatch)
    # make_seeded_input_fn is left real: it is pure Python over torch.manual_seed, and stubbing it
    # would decouple the timing path from the test's generate_inputs — hiding that a shape whose
    # inputs don't fit cannot be timed either. inputs_vary_across_seeds compares real tensors, so
    # that one is stubbed.
    monkeypatch.setattr(du, "inputs_vary_across_seeds", lambda *a, **k: True)
    # Source 4ms; target 2ms (2x); solution 1ms (4x) — distinct so speedups are checkable. Each
    # stub generates its inputs first, as the real primitive does, so an OOM in generate_inputs
    # surfaces on the timing path where it would in a real run.
    def time_source_baselines(fn, make_inputs, *, config, compile_modes=None, track_memory=False):
        make_inputs(0)
        return _fake_stats(4.0), {}, {"direct": 0.01}

    def benchmark_solo(fn, make_inputs, **kwargs):
        make_inputs(0)
        return _fake_stats(2.0)

    def benchmark_paired(target_fn, solution_fn, make_inputs, **kwargs):
        make_inputs(0)
        return _fake_stats(2.0), _fake_stats(1.0)

    monkeypatch.setattr(du, "_time_source_baselines", time_source_baselines)
    monkeypatch.setattr(du, "benchmark_solo", benchmark_solo)
    monkeypatch.setattr(du, "benchmark_paired", benchmark_paired)


@pytest.fixture
def captured(monkeypatch):
    """Stub torch + the bench_utils primitives; capture the write_results call."""
    calls = {}
    _stub_torch_and_primitives(monkeypatch)

    def fake_write(path, entry_name, device_name, results, all_correct, environment=None):
        calls.update(path=str(path), entry_name=entry_name, device_name=device_name,
                     results=results, all_correct=all_correct, environment=environment)
    monkeypatch.setattr(du, "write_results", fake_write)
    return calls


@pytest.fixture
def real_writer(monkeypatch):
    """Stub the primitives but keep write_results real, so the on-disk envelope is under test."""
    _stub_torch_and_primitives(monkeypatch)


def _run(tmp_path, impl="target", *, correctness_only=False, n_workloads=2,
         load_impl=None, generate_inputs=None, **cfg_kw):
    workloads = [types.SimpleNamespace(name=f"w{i}") for i in range(n_workloads)]
    cfg_kw.setdefault("source_baseline", "compile_default")
    config = BenchmarkConfig(entry_name="owner_repo/123_0", impl=impl, quick=True,
                             results_dir=str(tmp_path), correctness_only=correctness_only, **cfg_kw)
    du.run_benchmark(
        config=config, entry_dir=tmp_path,
        load_impl=load_impl or (lambda name: (lambda *a, **k: None)),
        workloads=workloads, quick_workloads=workloads,
        # The workload's name is the single generated input, so a stubbed impl can behave
        # per-workload (e.g. OOM on one of two) — the impls are called with the inputs, not
        # with the workload.
        generate_inputs=generate_inputs or (lambda wl, device: (wl.name,)),
    )


def _oom(workload_name: str) -> FakeOutOfMemoryError:
    return FakeOutOfMemoryError(
        f"CUDA out of memory. Tried to allocate 32.00 GiB ({workload_name})")


def _impls_with_oom_source(oom_workloads, *, source_out=None, **overrides):
    """A load_impl whose source raises the OOM class for the named workloads.

    The source receives the workload name as its only argument (see _run), so one stub covers
    "OOMs on w0 but not w1", and returns `source_out` on the workloads it survives. `overrides`
    replaces an impl by name ("target"/"solution").
    """
    def source_impl(workload_name):
        if workload_name in oom_workloads:
            raise _oom(workload_name)
        return source_out

    def load_impl(name):
        if name in overrides:
            return overrides[name]
        return source_impl if name == "source" else (lambda *a, **k: None)
    return load_impl


# --- RunContext plumbing: the values the modes read off the context ------------------

def test_context_values_reach_the_writer(tmp_path, captured):
    _run(tmp_path, "target")

    assert captured["entry_name"] == "owner_repo/123_0"
    assert captured["device_name"] == "STUB-GPU"          # from ensure_cuda via the context
    assert captured["environment"] == {"python": "3.11.9"}
    assert captured["all_correct"] is True
    assert captured["path"] == str(tmp_path / "results.json")


def test_quick_selects_quick_workloads(tmp_path, captured, monkeypatch):
    full = [types.SimpleNamespace(name=f"full{i}") for i in range(3)]
    quick = [types.SimpleNamespace(name="quick0")]
    config = BenchmarkConfig(entry_name="e/1_0", impl="target", quick=True,
                             results_dir=str(tmp_path), source_baseline="compile_default")
    du.run_benchmark(config=config, entry_dir=tmp_path,
                     load_impl=lambda name: (lambda *a, **k: None),
                     workloads=full, quick_workloads=quick,
                     generate_inputs=lambda wl, device: ())
    assert [r["workload"] for r in captured["results"]] == ["quick0"]

    captured.clear()
    config = BenchmarkConfig(entry_name="e/1_0", impl="target", quick=False,
                             results_dir=str(tmp_path), source_baseline="compile_default")
    du.run_benchmark(config=config, entry_dir=tmp_path,
                     load_impl=lambda name: (lambda *a, **k: None),
                     workloads=full, quick_workloads=quick,
                     generate_inputs=lambda wl, device: ())
    assert [r["workload"] for r in captured["results"]] == ["full0", "full1", "full2"]


def test_output_path_falls_back_to_entry_dir(tmp_path, captured):
    """An empty results_dir falls back to config.output, then entry_dir/results.json."""
    workloads = [types.SimpleNamespace(name="w0")]
    config = BenchmarkConfig(entry_name="e/1_0", impl="target", quick=True, results_dir="",
                             source_baseline="compile_default")
    du.run_benchmark(config=config, entry_dir=tmp_path,
                     load_impl=lambda name: (lambda *a, **k: None),
                     workloads=workloads, quick_workloads=workloads,
                     generate_inputs=lambda wl, device: ())
    assert captured["path"] == str(tmp_path / "results.json")


# --- Per-mode row shape: the wire format ---------------------------------------------

# On every row in every mode: what happened to the reference side, and separately whether the
# workload's inputs fit at all. `passed: None` is only readable next to these — a reader has to be
# able to tell "the shape doesn't fit anyone" from "the reference doesn't fit it but the impl does",
# and `inputs_oom` belongs to the workload rather than to any implementation.
SOURCE_FIELD_KEYS = {"source_outcome", "source_error", "inputs_oom", "inputs_error"}

# Keys benchmark_result.SoloWorkload / the aggregate builder read back.
SOLO_ROW_KEYS = {
    "workload", "target_ms", "speedup", "target_stats",
    "source_baseline_ms", "source_baseline_stats",
    "max_abs_error", "mean_abs_error", "atol", "rtol",
    "correct", "target_outcome", "target_error",
    "n_correctness_trials", "phase_seconds",
} | SOURCE_FIELD_KEYS
PAIRED_ROW_KEYS = {
    "workload", "target_ms", "solution_ms", "target_speedup", "solution_speedup",
    "source_baseline_ms", "source_baseline_stats", "target_stats", "solution_stats",
    "timing_method", "paired_timing_error",
    "target_max_abs_error", "target_mean_abs_error", "target_atol", "target_rtol",
    "solution_max_abs_error", "solution_mean_abs_error", "solution_atol", "solution_rtol",
    "target_outcome", "target_error", "solution_outcome", "solution_error",
    "max_abs_error", "target_passed", "solution_passed", "correct", "solution_oracle",
    "n_correctness_trials", "phase_seconds",
} | SOURCE_FIELD_KEYS
# `compiles` is the whole point of this mode, so it is the one row that writes the bit down; the
# other modes store outcomes and leave bench_utils.compiled() to derive it.
CORRECTNESS_ONLY_ROW_KEYS = {
    "workload", "compiles", "correct",
    "max_abs_error", "mean_abs_error", "atol", "rtol",
    "target_outcome", "target_error", "n_correctness_trials",
} | SOURCE_FIELD_KEYS

# An unverifiable row carries no source_baseline_* fields — there is no baseline to record. No row
# in any mode carries a bare `error`: every message travels under the prefix of whoever raised it.
SOLO_UNVERIFIED_ROW_KEYS = SOLO_ROW_KEYS - {"source_baseline_ms", "source_baseline_stats"}
PAIRED_UNVERIFIED_ROW_KEYS = PAIRED_ROW_KEYS - {"source_baseline_ms", "source_baseline_stats"}


def test_solo_target_row_shape_and_speedup(tmp_path, captured):
    _run(tmp_path, "target")
    rows = captured["results"]

    assert len(rows) == 2
    assert set(rows[0]) == SOLO_ROW_KEYS
    assert rows[0]["target_ms"] == 2.0
    assert rows[0]["speedup"] == 2.0                       # source 4ms / target 2ms
    assert rows[0]["source_baseline_ms"] == {"direct": 4.0}
    assert rows[0]["correct"] is True


def test_paired_solution_row_shape_and_speedups(tmp_path, captured):
    _run(tmp_path, "solution")
    rows = captured["results"]

    assert set(rows[0]) == PAIRED_ROW_KEYS
    assert rows[0]["target_ms"] == 2.0
    assert rows[0]["solution_ms"] == 1.0
    assert rows[0]["target_speedup"] == 2.0                # 4/2
    assert rows[0]["solution_speedup"] == 4.0              # 4/1
    assert rows[0]["target_passed"] is True
    assert rows[0]["solution_passed"] is True


def test_paired_rows_have_no_bare_speedup_key(tmp_path, captured):
    """Paired results name each participant's speedup explicitly."""
    _run(tmp_path, "solution")
    assert "speedup" not in captured["results"][0]


def test_correctness_only_row_shape_and_no_timing(tmp_path, captured):
    _run(tmp_path, "target", correctness_only=True)
    rows = captured["results"]

    assert set(rows[0]) == CORRECTNESS_ONLY_ROW_KEYS
    assert rows[0]["compiles"] is True
    assert rows[0]["correct"] is True
    # No timing in correctness-only: no *_ms, no stats, no phase_seconds.
    assert not {"target_ms", "speedup", "target_stats", "phase_seconds"} & set(rows[0])


def test_correctness_only_omits_environment(tmp_path, captured):
    _run(tmp_path, "target", correctness_only=True)
    assert captured["environment"] is None


def test_correctness_only_runs_full_correctness_trial_count(tmp_path, captured):
    """correctness-only runs the FULL requested trial count — no cap. Memory is bounded instead by
    freeing each trial's tensors between trials and empty_cache between workloads, which the
    benchmark can rely on because it holds the GPU exclusively."""
    _run(tmp_path, "target", correctness_only=True, n_correctness=10)
    assert captured["results"][0]["n_correctness_trials"] == 10


def test_correctness_only_takes_precedence_over_impl(tmp_path, captured):
    """correctness_only wins even when impl=='solution' (the extraction loop's verify path)."""
    _run(tmp_path, "solution", correctness_only=True)
    assert set(captured["results"][0]) == CORRECTNESS_ONLY_ROW_KEYS


# --- Correctness failures ------------------------------------------------------------

def test_failed_correctness_skips_timing_and_marks_all_correct_false(tmp_path, captured,
                                                                    monkeypatch):
    monkeypatch.setattr(du, "check_correctness", lambda reference_out, impl_out, **kwargs: {
        "passed": False, "max_abs_error": 0.5, "mean_abs_error": 0.1,
        "atol": 1e-4, "rtol": 1e-4})

    _run(tmp_path, "target", n_workloads=1)
    row = captured["results"][0]

    assert captured["all_correct"] is False
    assert row["correct"] is False
    assert row["target_ms"] is None                        # never timed
    assert row["speedup"] is None
    assert row["max_abs_error"] == 0.5
    assert "target_stats" not in row                       # timing keys absent on this branch
    assert set(row["phase_seconds"]) == {"correctness"}


def test_a_row_records_the_tolerance_its_verdict_was_reached_under(tmp_path, captured,
                                                                  monkeypatch):
    """An error is only interpretable next to the tolerance it was judged against — atol/rtol
    come from the output dtypes, so a 0.5 that fails an fp32 output would pass an fp8 one. The
    row is the only place they are recorded; without them a failure cannot be diagnosed from the
    result file, only re-run."""
    monkeypatch.setattr(du, "check_correctness", lambda reference_out, impl_out, **kwargs: {
        "passed": False, "max_abs_error": 0.5, "mean_abs_error": 0.125,
        "atol": 1e-2, "rtol": 0.125})

    _run(tmp_path, "target", n_workloads=1)
    row = captured["results"][0]

    assert (row["atol"], row["rtol"]) == (1e-2, 0.125)
    # mean far below max is the signature of a single disagreeing element rather than a
    # systematically wrong kernel — the distinction max_abs_error alone cannot make.
    assert row["mean_abs_error"] == 0.125


def test_a_paired_row_records_each_impl_tolerance_separately(tmp_path, captured, monkeypatch):
    """Gold uses both extracted output dtypes, while solution tolerance is set by gold alone.
    One shared atol/rtol pair would misreport these separate comparison contracts."""
    _run(tmp_path, "solution", n_workloads=1)
    row = captured["results"][0]

    assert (row["target_atol"], row["target_rtol"]) == (1e-4, 1e-4)
    assert (row["solution_atol"], row["solution_rtol"]) == (1e-4, 1e-4)
    assert row["target_mean_abs_error"] == 0.0 and row["solution_mean_abs_error"] == 0.0
    # No bare atol/rtol on a paired row: there is no single tolerance for two verdicts.
    assert not {"atol", "rtol", "mean_abs_error"} & set(row)


def test_correctness_exception_is_recorded_in_the_row(tmp_path, captured, monkeypatch):
    """An impl that raises yields correct=False with the message under its own prefix, and
    max_abs_error=inf — write_results turns that into the job's error_msg."""
    def boom(*a, **k):
        raise RuntimeError("kernel launch failed")

    _run_workloads = [types.SimpleNamespace(name="w0")]
    config = BenchmarkConfig(entry_name="e/1_0", impl="target", quick=True,
                             results_dir=str(tmp_path), source_baseline="compile_default")
    du.run_benchmark(
        config=config, entry_dir=tmp_path,
        # source loads fine; the target impl raises when invoked
        load_impl=lambda name: (boom if name == "target" else (lambda *a, **k: None)),
        workloads=_run_workloads, quick_workloads=_run_workloads,
        generate_inputs=lambda wl, device: (),
    )
    row = captured["results"][0]

    assert captured["all_correct"] is False
    assert row["correct"] is False
    assert row["target_outcome"] == "faulted"        # it did not build/launch, which is not an OOM
    assert "kernel launch failed" in row["target_error"]
    assert row["max_abs_error"] == float("inf")


def test_partial_failure_keeps_passing_workloads_timed(tmp_path, captured, monkeypatch):
    """One bad workload must not discard the others' measurements."""
    seen = {"n": 0}

    def flaky(reference_out, impl_out, **kwargs):
        seen["n"] += 1
        passed = seen["n"] > 1          # first workload's trials fail, rest pass
        return {"passed": passed, "max_abs_error": 0.0 if passed else 0.5,
                "mean_abs_error": 0.0, "atol": 1e-4, "rtol": 1e-4}
    monkeypatch.setattr(du, "check_correctness", flaky)

    _run(tmp_path, "target", n_workloads=2, n_correctness=1)
    rows = captured["results"]

    assert captured["all_correct"] is False
    assert rows[0]["correct"] is False and rows[0]["target_ms"] is None
    assert rows[1]["correct"] is True and rows[1]["target_ms"] == 2.0


# --- A memory outcome is recorded per participant, not fatal --------------------------
#
# The reference (source) side is frequently the memory-hungry one here, and being memory-hungry
# is often the very thing the PR fixes. So a workload whose reference does not fit is a recorded
# state — unverifiable, neither pass nor fail — with no timing credit and the run
# continuing. Each side carries its OWN outcome, and an input-generation OOM is the workload's
# rather than anyone's. Only torch.cuda.OutOfMemoryError qualifies; see the propagation test below.

def test_solo_source_oom_keeps_the_run_and_the_other_workload(tmp_path, captured):
    _run(tmp_path, "target", n_workloads=2, load_impl=_impls_with_oom_source({"w0"}))
    oom_row, normal_row = captured["results"]

    # w1 had a reference and passed; w0 is unverifiable, which is not a failure.
    assert captured["all_correct"] is True
    assert set(oom_row) == SOLO_UNVERIFIED_ROW_KEYS | {"target_correctness_basis"}
    assert oom_row["source_outcome"] == "oom"
    assert "out of memory" in oom_row["source_error"]
    assert oom_row["inputs_oom"] is False       # the inputs fit; only the reference did not
    assert oom_row["target_ms"] == 2.0           # accepted from comparable workloads
    assert oom_row["speedup"] is None           # no baseline to divide by
    assert oom_row["correct"] is True
    assert oom_row["target_correctness_basis"] == "source_comparable_workloads"
    assert oom_row["max_abs_error"] is None
    assert oom_row["n_correctness_trials"] == 0
    # The target ran fine on the shape — recorded against the target, not left to be inferred
    # from the reference's blank.
    assert oom_row["target_outcome"] == "ran" and oom_row["target_error"] is None

    assert set(normal_row) == SOLO_ROW_KEYS
    assert normal_row["correct"] is True and normal_row["speedup"] == 2.0
    assert normal_row["source_outcome"] == "ran" and normal_row["source_error"] is None


def test_a_run_where_nothing_was_verified_fails(tmp_path, real_writer):
    """`all([])` is True — the trap the "at least one row must have had a reference" half of
    rollup_all_correct exists to close. Every workload OOMing is not a clean run."""
    _run(tmp_path, "target", n_workloads=2, load_impl=_impls_with_oom_source({"w0", "w1"}))

    data = json.loads((tmp_path / "results.json").read_text())
    assert data["status"] == "failed"
    assert "no workload was verified" in data["error_msg"]
    assert "2 workloads" in data["error_msg"]
    # The rows are still there — the point of the change is not losing them.
    assert [row["passed"] for row in data["benchmarks"]] == [None, None]
    assert [row["target_ms"] for row in data["benchmarks"]] == [None, None]


def test_solo_source_oom_with_a_broken_target_stays_a_failure(tmp_path, captured):
    """The reference didn't fit AND the target raises on the shape: a broken target, not an
    unverifiable workload, so it must not hide behind source_oom."""
    def target_impl(workload_name):
        raise RuntimeError("kernel launch failed")

    _run(tmp_path, "target", n_workloads=1,
         load_impl=_impls_with_oom_source({"w0"}, target=target_impl))
    row = captured["results"][0]

    assert captured["all_correct"] is False
    assert row["correct"] is False
    # Two independent outcomes on one row: the reference ran out of memory, and separately the
    # target faulted. Neither is derivable from the other, and the reference's does not excuse it.
    assert row["source_outcome"] == "oom"
    assert row["target_outcome"] == "faulted"
    assert "kernel launch failed" in row["target_error"]
    assert row["target_ms"] is None              # never timed


def test_paired_solution_is_scored_against_accepted_gold_on_every_workload(
        tmp_path, captured, monkeypatch):
    """A solution accepted against gold passes with a runnable or OOMing source."""
    monkeypatch.setattr(du, "check_correctness", lambda reference_out, impl_out, **kwargs: {
        "passed": abs(reference_out - impl_out) <= 0.1,
        "max_abs_error": abs(reference_out - impl_out),
        "mean_abs_error": abs(reference_out - impl_out), "atol": 0.1, "rtol": 0.0})

    _run(tmp_path, "solution", n_workloads=2,
         load_impl=_impls_with_oom_source({"w1"}, source_out=1.0,
                                          target=lambda *a, **k: 1.05,
                                          solution=lambda *a, **k: 1.125))
    verified_row, oom_row = captured["results"]

    assert verified_row["source_outcome"] == "ran"
    assert verified_row["target_passed"] is True
    assert verified_row["solution_passed"] is True
    assert verified_row["solution_oracle"] == "target"

    assert set(oom_row) == PAIRED_UNVERIFIED_ROW_KEYS | {"target_correctness_basis"}
    assert oom_row["source_outcome"] == "oom"
    assert oom_row["solution_oracle"] == "target"
    # Both impls fit the shape the reference could not — which is the result the workload records.
    assert (oom_row["target_outcome"], oom_row["solution_outcome"]) == ("ran", "ran")
    assert oom_row["target_passed"] is True               # inferred from comparable workloads
    assert oom_row["solution_passed"] is True             # scored against the gold target instead
    assert oom_row["correct"] is True
    # Both accepted participants enter paired timing, including on the inferred-gold workload.
    assert oom_row["target_ms"] == 2.0 and oom_row["solution_ms"] == 1.0
    assert oom_row["target_speedup"] is None and oom_row["solution_speedup"] is None


def test_paired_source_oom_with_a_broken_target_leaves_the_solution_unjudged(tmp_path, captured):
    """With no reference AND no runnable gold target there is no oracle at all: the substitution is
    not attempted, because a target that faulted can no more be a reference than the source could.

    The solution's verdict is therefore None and it is not timed.
    No accepted gold remains, so the solution cannot be accepted.
    """
    def target_impl(workload_name):
        raise RuntimeError("kernel launch failed")

    _run(tmp_path, "solution", n_workloads=1,
         load_impl=_impls_with_oom_source({"w0"}, target=target_impl))
    row = captured["results"][0]

    assert captured["all_correct"] is False
    assert row["source_outcome"] == "oom"
    assert row["target_outcome"] == "faulted" and row["solution_outcome"] == "not_attempted"
    assert row["target_passed"] is False
    assert row["solution_passed"] is None        # nothing left to score it against
    assert row["correct"] is None
    assert row["target_ms"] is None              # a faulted impl is not timed
    assert row["solution_ms"] is None             # unjudged output is not timed
    assert row["target_speedup"] is None and row["solution_speedup"] is None
    assert "kernel launch failed" in row["target_error"]


def test_correctness_only_source_oom_row_is_excluded_from_the_verdict(tmp_path, captured):
    _run(tmp_path, "target", correctness_only=True, n_workloads=2,
         load_impl=_impls_with_oom_source({"w0"}))
    oom_row, normal_row = captured["results"]

    assert captured["all_correct"] is True
    assert set(oom_row) == CORRECTNESS_ONLY_ROW_KEYS
    assert oom_row["source_outcome"] == "oom"
    assert oom_row["correct"] is None
    # Compile is a separate bit from memory: the probe ran the target with no reference, which
    # answers buildability on its own.
    assert oom_row["compiles"] is True
    assert oom_row["n_correctness_trials"] == 0
    assert normal_row["correct"] is True and normal_row["source_outcome"] == "ran"


def test_correctness_only_target_that_raises_on_a_source_oom_workload_is_a_failure(tmp_path, captured):
    """Correctness-only is what the extraction agent self-verifies with, so this is the row that
    decides whether a broken extraction reaches review. A target that raises has failed, and
    `source_oom` does not excuse it — recording None here would drop the row from the verdict's
    rollup and let the extraction verify as passing on the strength of no evidence."""
    def target_impl(workload_name):
        raise RuntimeError("kernel launch failed")

    _run(tmp_path, "target", correctness_only=True, n_workloads=1,
         load_impl=_impls_with_oom_source({"w0"}, target=target_impl))
    row = captured["results"][0]

    assert captured["all_correct"] is False
    assert row["compiles"] is False
    assert row["correct"] is False
    assert row["source_outcome"] == "oom"
    assert row["target_outcome"] == "faulted"
    assert "kernel launch failed" in row["target_error"]


def test_a_faulted_gold_never_executes_the_solution(tmp_path, captured, monkeypatch):
    """A solution cannot earn a correctness verdict from a gold implementation that faulted."""
    solution_calls = {"n": 0}

    def target_impl(*args, **kwargs):
        raise RuntimeError("kernel launch failed")

    def solution_impl(*args, **kwargs):
        solution_calls["n"] += 1
        return 1.0

    _run(tmp_path, "solution", n_workloads=1, n_correctness=3,
         load_impl=_impls_with_oom_source(set(), source_out=1.0,
                                          target=target_impl, solution=solution_impl))
    row = captured["results"][0]

    assert solution_calls["n"] == 0
    assert row["target_passed"] is False
    assert row["solution_passed"] is None
    assert row["target_outcome"] == "faulted" and row["solution_outcome"] == "not_attempted"
    assert row["n_correctness_trials"] == 0
    assert row["target_ms"] is None and row["solution_ms"] is None


def test_oom_in_check_correctness_is_recorded_as_unverifiable(tmp_path, captured, monkeypatch):
    """12 of the 54 corpus runs this asymmetry killed died inside check_correctness — which
    upcasts both outputs to compare them — not on the source call, so the whole trial body is
    guarded and not just the reference invocation."""
    def check_correctness(reference_out, impl_out, **kwargs):
        if impl_out == "w0":
            raise _oom("w0")
        return {"passed": True, "max_abs_error": 0.0, "mean_abs_error": 0.0,
                "atol": 1e-4, "rtol": 1e-4}
    monkeypatch.setattr(du, "check_correctness", check_correctness)

    _run(tmp_path, "target", n_workloads=2,
         load_impl=_impls_with_oom_source(set(), target=lambda workload_name: workload_name))
    oom_row, normal_row = captured["results"]

    assert captured["all_correct"] is True
    assert oom_row["source_outcome"] == "oom" and oom_row["correct"] is None
    # The comparison is attributed to the reference — it upcasts both sides and is dominated by the
    # reference's footprint — while the target, which had already produced output, stays `ran`.
    assert oom_row["target_outcome"] == "ran"
    assert oom_row["target_ms"] is None          # the comparison never completed
    assert normal_row["correct"] is True


def test_oom_in_generate_inputs_blames_no_implementation(tmp_path, captured):
    """8 of the 54 deaths were on generate_inputs. A shape whose INPUTS do not fit implicates
    nobody: nothing ran, so neither impl is at fault and neither is even attempted.

    Blaming the impls here is what used to zero a whole entry — every impl inherited the input
    OOM's message, so every row read as a failure and the run's aggregate came back empty.
    """
    def generate_inputs(workload, device):
        if workload.name == "w0":
            raise _oom(workload.name)
        return (workload.name,)

    _run(tmp_path, "target", n_workloads=2, generate_inputs=generate_inputs)
    oom_row, normal_row = captured["results"]

    # The other workload verified, so the run stands — the whole point of the change.
    assert captured["all_correct"] is True
    assert oom_row["inputs_oom"] is True
    assert "OutOfMemoryError" in oom_row["inputs_error"]
    assert oom_row["correct"] is None            # unverifiable, not failed
    assert oom_row["source_outcome"] == "not_attempted"
    assert oom_row["target_outcome"] == "not_attempted"
    assert oom_row["target_error"] is None       # the input OOM is not the target's message
    assert oom_row["target_ms"] is None          # the timing loop needs those same inputs
    assert normal_row["correct"] is True and normal_row["target_ms"] == 2.0
    assert normal_row["inputs_oom"] is False


def test_correctness_only_reports_no_compile_verdict_when_the_inputs_do_not_fit(tmp_path, captured):
    """Compile is a bit about the code, and nothing is assertable about code that never ran. With
    no inputs the target was never attempted, so `compiles` is None — neither True (which would
    verify an extraction on no evidence) nor False (which would fail it for the shape's size)."""
    def generate_inputs(workload, device):
        raise _oom(workload.name)

    _run(tmp_path, "target", correctness_only=True, n_workloads=1, generate_inputs=generate_inputs)
    row = captured["results"][0]

    assert set(row) == CORRECTNESS_ONLY_ROW_KEYS
    assert row["inputs_oom"] is True
    assert row["compiles"] is None
    assert row["correct"] is None
    assert captured["all_correct"] is False      # nothing was verified, so the run is not clean


def test_source_oom_during_timing_only_leaves_the_workload_verified(tmp_path, captured,
                                                                    monkeypatch):
    """A source that fits three untimed correctness trials but not the timing loop, which holds a
    256 MB L2-flush buffer alongside the workload.

    That workload WAS verified, so it counts as a pass and the source's outcome stays `ran` — the
    outcome records the correctness sweep, where it did produce output. It simply has no baseline,
    hence no speedup.
    """
    source_impl = _impls_with_oom_source(set())("source")
    monkeypatch.setattr(du, "_time_source_baselines", _REAL_TIME_SOURCE_BASELINES)

    def benchmark_solo(fn, make_inputs, **kwargs):
        if fn is source_impl:
            raise _oom("w0")
        return _fake_stats(2.0)
    monkeypatch.setattr(du, "benchmark_solo", benchmark_solo)

    _run(tmp_path, "target", n_workloads=1,
         load_impl=lambda name: source_impl if name == "source" else (lambda *a, **k: None))
    row = captured["results"][0]

    assert captured["all_correct"] is True
    assert row["correct"] is True
    assert row["source_outcome"] == "ran"
    assert row["source_baseline_ms"]["direct"] is None
    assert "OutOfMemoryError" in row["source_baseline_stats"]["direct"]["error"]
    assert row["target_ms"] == 2.0
    assert row["speedup"] is None


def test_an_impl_that_ooms_partway_through_the_sweep_is_not_a_pass(tmp_path, captured):
    """A clean trial is not a clean sweep. An impl refused memory on trial 2 leaves the rest of the
    sweep unjudged, so the trials it did finish certify nothing — reading them as a pass would put a
    speedup for an unverified workload in front of the gate.
    """
    target_trials = {"n": 0}

    def target_impl(workload_name):
        if workload_name != "w0":
            return None
        target_trials["n"] += 1
        if target_trials["n"] > 1:
            raise _oom(workload_name)
        return None

    _run(tmp_path, "target", n_workloads=2, n_correctness=3,
         load_impl=_impls_with_oom_source(set(), target=target_impl))
    oom_row, normal_row = captured["results"]

    assert set(oom_row) == SOLO_UNVERIFIED_ROW_KEYS
    assert oom_row["correct"] is None            # not True from the one trial that agreed
    assert oom_row["target_outcome"] == "oom"
    assert oom_row["n_correctness_trials"] == 1  # what the verdict would have rested on
    assert oom_row["target_ms"] is None and oom_row["speedup"] is None
    # The reference ran here: this workload is unverifiable because the target stopped, and the row
    # has to say which side that was.
    assert oom_row["source_outcome"] == "ran"
    assert normal_row["correct"] is True and captured["all_correct"] is True


def test_a_timing_phase_oom_keeps_the_run_and_names_the_impl_that_refused(tmp_path, captured,
                                                                         monkeypatch):
    """Measurement can be refused where the untimed correctness trials were not — it repeats the
    allocation and additionally holds the 256 MB L2-flush buffer. The workload keeps the verdict it
    earned and loses only its number, and the refusal is recorded against the impl that made it:
    an unattributed blank cell is indistinguishable from an impl that was never asked to run.
    """
    def target_impl(workload_name):
        return None

    def benchmark_solo(fn, make_inputs, **kwargs):
        make_inputs(0)
        if fn is target_impl:
            raise _oom("w0")
        return _fake_stats(2.0)
    monkeypatch.setattr(du, "benchmark_solo", benchmark_solo)

    _run(tmp_path, "target", n_workloads=1,
         load_impl=_impls_with_oom_source(set(), target=target_impl))
    row = captured["results"][0]

    assert captured["all_correct"] is True       # it verified; only its measurement is missing
    assert row["correct"] is True
    assert row["target_ms"] is None and row["speedup"] is None
    assert row["target_outcome"] == "oom"
    assert "OutOfMemoryError" in row["target_error"]
    assert row["source_baseline_ms"] == {"direct": 4.0}   # the reference was measured


def test_successful_paired_timing_records_its_method(tmp_path, captured):
    _run(tmp_path, "solution", n_workloads=1)
    row = captured["results"][0]
    assert row["timing_method"] == "paired"
    assert row["paired_timing_error"] is None
    assert (row["target_ms"], row["solution_ms"]) == (2.0, 1.0)


@pytest.mark.parametrize("refusing", [set(), {"target"}, {"solution"}, {"target", "solution"}])
@pytest.mark.parametrize("source_oom_workloads", [set(), {"w1"}])
def test_paired_oom_is_recorded_even_when_separate_recovery_also_ooms(
    tmp_path, captured, monkeypatch, refusing, source_oom_workloads,
):
    def target_impl(workload_name):
        return None

    def solution_impl(workload_name):
        return None

    paired_exception = _oom("paired allocation")

    def paired_refusal(*args, **kwargs):
        raise paired_exception

    def solo_measurement(implementation, make_inputs, **kwargs):
        label = "target" if implementation is target_impl else "solution"
        if label in refusing:
            raise _oom(label)
        return _fake_stats(2.0 if label == "target" else 1.0)

    monkeypatch.setattr(du, "benchmark_paired", paired_refusal)
    monkeypatch.setattr(du, "benchmark_solo", solo_measurement)
    _run(tmp_path, "solution", n_workloads=2,
         load_impl=_impls_with_oom_source(source_oom_workloads,
                                         target=target_impl, solution=solution_impl))
    row = captured["results"][1]
    assert row["timing_method"] == "solo"
    assert row["paired_timing_error"] == f"{type(paired_exception).__name__}: {paired_exception}"
    assert row["target_ms"] == (None if "target" in refusing else 2.0)
    assert row["solution_ms"] == (None if "solution" in refusing else 1.0)
    assert row["target_passed"] is True and row["solution_passed"] is True
    assert captured["all_correct"] is ("solution" not in refusing)
    for participant in refusing:
        assert row[f"{participant}_outcome"] == "oom"
        assert participant in row[f"{participant}_error"]


def test_normal_solo_solution_timing_does_not_claim_paired_recovery(tmp_path, captured):
    def solution_impl(workload_name):
        raise _oom(workload_name)

    _run(tmp_path, "solution", n_workloads=1,
         load_impl=_impls_with_oom_source(set(), solution=solution_impl))
    row = captured["results"][0]
    assert row["timing_method"] == "solo"
    assert row["paired_timing_error"] is None
    assert row["target_ms"] == 2.0 and row["solution_ms"] is None


def test_no_measurable_participant_does_not_claim_a_timing_method(tmp_path, captured):
    def refuse_inputs(workload, device):
        raise _oom(workload.name)

    _run(tmp_path, "solution", n_workloads=1, generate_inputs=refuse_inputs)
    row = captured["results"][0]
    assert row["timing_method"] is None
    assert row["paired_timing_error"] is None


@pytest.mark.parametrize("source_oom", [False, True])
def test_solution_execution_oom_on_accepted_gold_blocks_the_run(tmp_path, captured, source_oom):
    def solution_impl(workload_name):
        if workload_name == "w1":
            raise _oom(workload_name)
        return None

    _run(tmp_path, "solution", n_workloads=2,
         load_impl=_impls_with_oom_source({"w1"} if source_oom else set(),
                                        solution=solution_impl))
    passing_row, oom_row = captured["results"]
    assert passing_row["correct"] is True
    assert oom_row["target_passed"] is True
    assert oom_row["solution_passed"] is None
    assert oom_row["solution_outcome"] == "oom"
    assert oom_row["correct"] is False
    assert captured["all_correct"] is False
    if source_oom:
        assert oom_row["target_correctness_basis"] == "source_comparable_workloads"


def test_unaccepted_gold_workload_does_not_fail_the_solution(tmp_path, captured, monkeypatch):
    monkeypatch.setattr(du, "check_correctness", lambda reference_out, impl_out, **kwargs: {
        "passed": reference_out == impl_out,
        "max_abs_error": abs(reference_out - impl_out),
        "mean_abs_error": abs(reference_out - impl_out), "atol": 0.0, "rtol": 0.0,
    })
    _run(tmp_path, "solution", n_workloads=2,
         load_impl=_impls_with_oom_source(
             set(), source_out=0.0, target=lambda workload_name: 1.0 if workload_name == "w0" else 0.0,
             solution=lambda workload_name: 0.0,
         ))
    unaccepted_gold_row, passing_row = captured["results"]
    assert unaccepted_gold_row["target_passed"] is False
    assert unaccepted_gold_row["solution_passed"] is None
    assert unaccepted_gold_row["correct"] is None
    assert passing_row["correct"] is True
    assert captured["all_correct"] is True


def test_solution_timing_oom_blocks_acceptance_but_preserves_numerical_verdict(
    tmp_path, captured, monkeypatch,
):
    def solution_impl(workload_name):
        return None

    def refuse_paired(*args, **kwargs):
        raise _oom("paired")

    def time_solo(implementation, make_inputs, **kwargs):
        if implementation is solution_impl and make_inputs(0) == ("w1",):
            raise _oom("w1")
        return _fake_stats(2.0)

    monkeypatch.setattr(du, "benchmark_paired", refuse_paired)
    monkeypatch.setattr(du, "benchmark_solo", time_solo)
    _run(tmp_path, "solution", n_workloads=2,
         load_impl=_impls_with_oom_source(set(), solution=solution_impl))
    passing_row, oom_row = captured["results"]
    assert passing_row["correct"] is True
    assert oom_row["target_passed"] is True
    assert oom_row["solution_passed"] is True
    assert oom_row["solution_outcome"] == "oom"
    assert oom_row["solution_ms"] is None
    assert oom_row["correct"] is False
    assert captured["all_correct"] is False


def test_a_non_oom_source_exception_still_propagates(tmp_path, captured):
    """The guard catches OutOfMemoryError only. A plain bug in source.py is a real entry defect
    and must stay loud (the corpus has AttributeError x6 and NotImplementedError x5), and a
    sticky CUDA fault poisons the context, so continuing would fail every later workload
    bogusly (illegal memory access / misaligned address x4).
    """
    def source_impl(workload_name):
        raise RuntimeError("CUDA error: an illegal memory access was encountered")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        _run(tmp_path, "target", n_workloads=2,
             load_impl=lambda name: source_impl if name == "source" else (lambda *a, **k: None))
    assert captured == {}                        # no envelope written: the process died


def test_gold_validation_runs_source_once_per_trial(tmp_path, captured):
    """Source runs only for gold validation; gold then supplies the solution's reference."""
    source_calls = []

    def source_impl(workload_name):
        source_calls.append(workload_name)

    _run(tmp_path, "solution", n_workloads=1, n_correctness=3,
         load_impl=lambda name: source_impl if name == "source" else (lambda *a, **k: None))
    assert source_calls == ["w0", "w0", "w0"]


# --- Each participant runs on its own inputs -----------------------------------------
# An out-buffer task: generate_inputs allocates `out`, and every implementation fills it and returns
# it. numpy buffers stand in for tensors — real memory, so sharing one is observable — and the
# comparison is exact equality behind check_correctness's own shared-memory guard, the tolerance
# comparison being the one part that needs torch.

def _out_buffer_inputs(workload, device):
    return {"name": workload.name, "out": numpy.zeros(4), "x": numpy.arange(4.0) + 1.0}


def _double_into_out(name, out, x):
    out[:] = x * 2
    return out


def _triple_into_out(name, out, x):
    out[:] = x * 3
    return out


def _return_out_untouched(name, out, x):
    return out


def _exact_check(reference_out, impl_out, **kwargs):
    if bench_utils._shares_memory(reference_out, impl_out):
        return bench_utils.check_correctness(reference_out, impl_out, **kwargs)
    error = 0.0 if numpy.array_equal(reference_out, impl_out) else float("inf")
    return {"passed": error == 0.0, "max_abs_error": error, "mean_abs_error": error,
            "atol": 0.0, "rtol": 0.0}


def _out_buffer_impls(**impls):
    return lambda name: impls.get(name, _double_into_out)


@pytest.fixture
def judged(captured, monkeypatch):
    """`captured`, with outputs actually compared rather than stubbed as passing."""
    monkeypatch.setattr(du, "check_correctness", _exact_check)
    return captured


@pytest.mark.parametrize("target,correct", [
    (_double_into_out, True), (_return_out_untouched, False), (_triple_into_out, False)])
def test_an_out_buffer_target_is_judged_against_an_answer_it_cannot_share(
        tmp_path, judged, target, correct):
    """On shared inputs all three pass: each returns the reference's own `out`, compared with
    itself. On its own copy, an impl that leaves `out` alone returns zeros."""
    _run(tmp_path, correctness_only=True, n_workloads=1, n_correctness=2,
         generate_inputs=_out_buffer_inputs, load_impl=_out_buffer_impls(target=target))
    assert judged["results"][0]["correct"] is correct


def test_a_paired_no_op_solution_fails_beside_a_passing_target(tmp_path, judged):
    _run(tmp_path, "solution", n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls(solution=_return_out_untouched))
    row = judged["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is False


@pytest.fixture
def tensor_judged(captured, monkeypatch):
    """Run the driver with real CPU tensor comparisons and stubbed GPU measurements."""
    real_torch = pytest.importorskip("torch")
    monkeypatch.setattr(du, "torch", real_torch)
    monkeypatch.setattr(bench_utils, "torch", real_torch)
    monkeypatch.setattr(du, "check_correctness", bench_utils.check_correctness)
    monkeypatch.setattr(real_torch.cuda, "synchronize", lambda: None)
    return captured, real_torch


def _constant_tensor_impls(**outputs):
    return lambda name: (lambda *args, **kwargs: outputs[name].clone())


def test_a_solution_matching_gold_can_pass_without_matching_source(tmp_path, tensor_judged):
    captured, real_torch = tensor_judged
    source_output = real_torch.ones(64, dtype=real_torch.float32)
    gold_output = source_output + 1.5e-4
    solution_output = gold_output + 1.5e-4
    assert bench_utils.check_correctness(source_output, gold_output,
                                         tolerance_from_reference_only=False)["passed"] is True
    assert bench_utils.check_correctness(source_output, solution_output,
                                         tolerance_from_reference_only=False)["passed"] is False

    _run(tmp_path, "solution", n_workloads=1, n_correctness=2,
         load_impl=_constant_tensor_impls(source=source_output, target=gold_output,
                                          solution=solution_output))
    row = captured["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is True
    assert row["solution_oracle"] == "target"
    assert (row["solution_atol"], row["solution_rtol"]) == (1e-4, 1e-4)
    assert row["solution_max_abs_error"] == pytest.approx(1.5e-4, abs=1e-7)
    assert row["target_ms"] is not None and row["solution_ms"] is not None


def test_a_solution_matching_source_can_fail_against_gold(tmp_path, tensor_judged):
    captured, real_torch = tensor_judged
    source_output = real_torch.ones(64, dtype=real_torch.float32)
    gold_output = source_output + 1.5e-4
    solution_output = source_output - 1.5e-4
    assert bench_utils.check_correctness(source_output, gold_output,
                                         tolerance_from_reference_only=False)["passed"] is True
    assert bench_utils.check_correctness(source_output, solution_output,
                                         tolerance_from_reference_only=False)["passed"] is True

    _run(tmp_path, "solution", n_workloads=1, n_correctness=2,
         load_impl=_constant_tensor_impls(source=source_output, target=gold_output,
                                          solution=solution_output))
    row = captured["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is False
    assert row["solution_oracle"] == "target"
    assert row["target_ms"] is not None and row["solution_ms"] is None
    assert captured["all_correct"] is False


def test_a_lower_precision_solution_cannot_relax_gold_accuracy(tmp_path, tensor_judged):
    captured, real_torch = tensor_judged
    gold_output = real_torch.ones(64, dtype=real_torch.float32)
    solution_output = (gold_output + 2e-3).to(real_torch.float16)
    assert bench_utils.check_correctness(gold_output, solution_output,
                                         tolerance_from_reference_only=False)["passed"] is True

    _run(tmp_path, "solution", n_workloads=1, n_correctness=2,
         load_impl=_constant_tensor_impls(source=gold_output, target=gold_output,
                                          solution=solution_output))
    row = captured["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is False
    assert (row["solution_atol"], row["solution_rtol"]) == (1e-4, 1e-4)
    assert row["target_ms"] is not None and row["solution_ms"] is None


def test_fp8_gold_sets_the_solution_precision_contract(tmp_path, tensor_judged):
    captured, real_torch = tensor_judged
    source_output = real_torch.ones(64, dtype=real_torch.float32)
    gold_output = source_output.to(real_torch.float8_e4m3fn)
    solution_output = real_torch.full((64,), 1.1, dtype=real_torch.float32)

    _run(tmp_path, "solution", n_workloads=1, n_correctness=2,
         load_impl=_constant_tensor_impls(source=source_output, target=gold_output,
                                          solution=solution_output))
    row = captured["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is True
    assert (row["target_atol"], row["target_rtol"]) == (1e-2, 0.125)
    assert (row["solution_atol"], row["solution_rtol"]) == (1e-2, 0.125)
    assert row["solution_ms"] is not None


@pytest.mark.parametrize("gold_state", ["mismatch", "oom", "comparison_oom"])
def test_unaccepted_gold_cannot_execute_judge_or_time_a_solution(
        tmp_path, tensor_judged, monkeypatch, gold_state):
    captured, real_torch = tensor_judged
    solution_calls = []

    def source_impl(*args):
        return real_torch.ones(64, dtype=real_torch.float32)

    def target_impl(*args):
        if gold_state == "oom":
            raise real_torch.cuda.OutOfMemoryError("gold allocation refused")
        return real_torch.full((64,), 2.0, dtype=real_torch.float32)

    def solution_impl(*args):
        solution_calls.append(args)
        return source_impl()

    if gold_state == "comparison_oom":
        def comparison_oom(*args, **kwargs):
            raise real_torch.cuda.OutOfMemoryError("comparison allocation refused")
        monkeypatch.setattr(du, "check_correctness", comparison_oom)

    implementations = {"source": source_impl, "target": target_impl,
                       "solution": solution_impl}
    _run(tmp_path, "solution", n_workloads=1, n_correctness=2,
         load_impl=implementations.__getitem__)
    row = captured["results"][0]
    assert solution_calls == []
    assert row["target_passed"] is (False if gold_state == "mismatch" else None)
    assert row["solution_passed"] is None
    assert row["solution_outcome"] == "not_attempted"
    assert row["solution_oracle"] == "target"
    assert row["target_ms"] is None and row["solution_ms"] is None


def test_inferred_gold_remains_the_solution_oracle_after_source_oom(tmp_path, tensor_judged):
    captured, real_torch = tensor_judged

    def source_impl(workload_name):
        if workload_name == "w0":
            raise real_torch.cuda.OutOfMemoryError("source allocation refused")
        return real_torch.ones(64, dtype=real_torch.float32)

    def gold_impl(*args):
        return real_torch.ones(64, dtype=real_torch.float32)

    implementations = {"source": source_impl, "target": gold_impl, "solution": gold_impl}
    _run(tmp_path, "solution", n_workloads=2, n_correctness=2,
         load_impl=implementations.__getitem__)
    inferred, comparable = captured["results"]
    assert inferred["source_outcome"] == "oom"
    assert inferred["target_correctness_basis"] == "source_comparable_workloads"
    assert inferred["target_passed"] is True and inferred["solution_passed"] is True
    assert inferred["solution_oracle"] == comparable["solution_oracle"] == "target"
    assert inferred["target_ms"] is not None and inferred["solution_ms"] is not None
    assert captured["all_correct"] is True


def test_an_impl_mutating_its_inputs_cannot_reach_the_next_impl(tmp_path, judged):
    def double_then_clobber_x(name, out, x):
        out[:] = x * 2
        x[:] = 0.0
        return out

    _run(tmp_path, "solution", n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls(target=double_then_clobber_x))
    row = judged["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is True


def test_the_reference_answer_is_copied_before_any_impl_runs(tmp_path, judged):
    """A buffer outside the inputs — a library workspace, a cache — is beyond any input copy, so
    the reference's answer must be taken out of it before an impl can write there."""
    workspace = numpy.zeros(4)

    def source_via_workspace(name, out, x):
        workspace[:] = x * 2
        return workspace

    def target_via_workspace_wrong(name, out, x):
        workspace[:] = x * 3
        return workspace.copy()

    _run(tmp_path, correctness_only=True, n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls(source=source_via_workspace,
                                     target=target_via_workspace_wrong))
    assert judged["results"][0]["correct"] is False


def test_every_participant_starts_after_its_copy_has_finished(tmp_path, judged, monkeypatch):
    """A participant launching on a side stream does not wait for the copy's kernels on the
    current one, so the device must be synchronized between the copy and the call."""
    events = []
    real_clone_args = du.clone_args

    def recording_clone_args(args):
        events.append("copy")
        return real_clone_args(args)

    def recording(impl):
        def call(name, out, x):
            events.append("call")
            return impl(name, out, x)
        return call

    monkeypatch.setattr(du, "clone_args", recording_clone_args)
    monkeypatch.setattr(du.torch.cuda, "synchronize", lambda: events.append("sync"))
    _run(tmp_path, correctness_only=True, n_workloads=1, n_correctness=2,
         generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls(source=recording(_double_into_out),
                                     target=recording(_double_into_out)))

    last_copy = None
    for index, event in enumerate(events):
        if event == "copy":
            last_copy = index
        elif event == "call":
            assert last_copy is not None and "sync" in events[last_copy + 1:index]


def test_an_impls_output_is_freed_before_the_next_trial(tmp_path, judged):
    """An out-buffer impl's output is its whole copy of the buffer; held past its comparison, it
    would sit on the device through the next trial's inputs, reference and copies."""
    import weakref

    outputs = []
    alive_when_the_next_trial_starts = []

    def double_and_track(name, out, x):
        outputs.append(weakref.ref(out))
        return _double_into_out(name, out, x)

    def generate_inputs(workload, device):
        alive_when_the_next_trial_starts.append(any(output() is not None for output in outputs))
        return _out_buffer_inputs(workload, device)

    _run(tmp_path, correctness_only=True, n_workloads=1, n_correctness=3,
         generate_inputs=generate_inputs, load_impl=_out_buffer_impls(target=double_and_track))
    assert alive_when_the_next_trial_starts == [False, False, False]


def test_impls_returning_one_shared_workspace_are_each_judged_on_their_own_answer(tmp_path,
                                                                                    judged):
    """Judged together after both ran, the solution's write would replace the target's answer."""
    workspace = numpy.zeros(4)

    def into_workspace(factor):
        def impl(name, out, x):
            workspace[:] = x * factor
            return workspace
        return impl

    _run(tmp_path, "solution", n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls(target=into_workspace(2), solution=into_workspace(3)))
    row = judged["results"][0]
    assert row["target_passed"] is True and row["solution_passed"] is False


def test_an_output_sharing_the_reference_memory_fails_with_that_reason(tmp_path, judged,
                                                                       monkeypatch):
    """The guard behind the copy: with the copy bypassed, the comparison still cannot pass a
    tensor against itself, and the row says why."""
    monkeypatch.setattr(du, "clone_args", lambda args: args)
    _run(tmp_path, correctness_only=True, n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls(target=_return_out_untouched))
    row = judged["results"][0]
    assert row["correct"] is False
    assert row["target_outcome"] == "ran"
    assert "shares memory with the reference output" in row["target_error"]


def _refuse_the_nth_input_copy(monkeypatch, workload_name: str, refused_copy: int):
    """Make `clone_args` refuse memory on the `refused_copy`-th copy of a workload's inputs (the
    reference's is the first). Copies of an output are never refused."""
    real_clone_args = du.clone_args
    copies = {"n": 0}

    def clone_args(args):
        if isinstance(args, dict) and args["name"] == workload_name:
            copies["n"] += 1
            if copies["n"] == refused_copy:
                raise _oom(workload_name)
        return real_clone_args(args)
    monkeypatch.setattr(du, "clone_args", clone_args)


def test_a_refused_reference_copy_is_an_inputs_oom_that_implicates_nobody(tmp_path, judged,
                                                                          monkeypatch):
    """The inputs fit once but not twice: nothing is comparable, yet the source and the target are
    still probed on inputs of their own, which need no copy, so the row keeps whether each runs on
    this shape."""
    _refuse_the_nth_input_copy(monkeypatch, "w0", refused_copy=1)
    _run(tmp_path, correctness_only=True, n_workloads=2, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls())
    oom_row, normal_row = judged["results"]

    assert oom_row["inputs_oom"] is True
    assert oom_row["inputs_error"].startswith("copying the inputs: ")
    assert oom_row["source_outcome"] == "ran"
    assert oom_row["target_outcome"] == "ran" and oom_row["compiles"] is True
    assert oom_row["correct"] is None
    assert normal_row["correct"] is True and judged["all_correct"] is True


def test_a_refused_copy_of_the_reference_output_says_so(tmp_path, judged, monkeypatch):
    """The reference ran; holding a second copy of its answer is what did not fit. A bare OOM
    message would read as the source itself not fitting the shape."""
    real_clone_args = du.clone_args

    def refuse_output_copies(args):
        if not isinstance(args, dict):
            raise _oom("w0")
        return real_clone_args(args)
    monkeypatch.setattr(du, "clone_args", refuse_output_copies)

    _run(tmp_path, correctness_only=True, n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls())
    row = judged["results"][0]
    assert row["source_outcome"] == "oom"
    assert row["source_error"].startswith("copying the reference output: ")
    assert row["inputs_oom"] is False and row["correct"] is None


@pytest.mark.parametrize("oom_stage", ["output_copy", "comparison", "input_copy"])
def test_solution_check_oom_keeps_gold_accepted_and_records_the_failed_stage(
        tmp_path, judged, monkeypatch, oom_stage):
    """The solution check has its own memory peak after source-vs-gold validation succeeds."""
    if oom_stage == "input_copy":
        # Source and gold input copies complete; the next copy belongs to the solution phase.
        _refuse_the_nth_input_copy(monkeypatch, "w0", refused_copy=3)
        expected_error = "solution correctness inputs: copying the inputs: "
    elif oom_stage == "output_copy":
        original_clone_args = du.clone_args
        output_copies = {"count": 0}

        def refuse_gold_output_copy(args):
            if isinstance(args, numpy.ndarray):
                output_copies["count"] += 1
                if output_copies["count"] == 2:
                    raise _oom("w0")
            return original_clone_args(args)

        monkeypatch.setattr(du, "clone_args", refuse_gold_output_copy)
        expected_error = "gold reference unavailable: copying the reference output: "
    else:
        def refuse_solution_comparison(reference_out, impl_out, **kwargs):
            if kwargs["tolerance_from_reference_only"]:
                raise _oom("w0")
            return _exact_check(reference_out, impl_out, **kwargs)

        monkeypatch.setattr(du, "check_correctness", refuse_solution_comparison)
        expected_error = "gold reference unavailable: comparing the reference output: "

    _run(tmp_path, "solution", n_workloads=1, n_correctness=1,
         generate_inputs=_out_buffer_inputs, load_impl=_out_buffer_impls())
    row = judged["results"][0]
    assert row["source_outcome"] == "ran"
    assert row["target_passed"] is True and row["target_error"] is None
    assert row["solution_passed"] is None
    assert row["solution_error"].startswith(expected_error)
    assert row["solution_oracle"] == "target"
    assert row["target_ms"] is not None and row["solution_ms"] is None
    assert row["correct"] is None
    assert judged["all_correct"] is False


def test_each_probed_impl_runs_on_inputs_of_its_own(captured):
    def double_then_clobber_x(name, out, x):
        x[:] = 0.0
        return out

    def needs_untouched_x(name, out, x):
        if not x.any():
            raise RuntimeError("ran on the previous impl's writes")
        return out

    outcomes, inputs_fit = du._probe_impls(
        {"TARGET": double_then_clobber_x, "SOLUTION": needs_untouched_x},
        types.SimpleNamespace(name="w0"), _out_buffer_inputs,
        types.SimpleNamespace(seed=0, device="cpu"))
    assert inputs_fit is True
    assert outcomes == {"TARGET": ("ran", None), "SOLUTION": ("ran", None)}


def test_a_refused_impl_copy_leaves_that_impl_probed_not_failed(tmp_path, judged, monkeypatch):
    _refuse_the_nth_input_copy(monkeypatch, "w0", refused_copy=2)
    _run(tmp_path, correctness_only=True, n_workloads=1, generate_inputs=_out_buffer_inputs,
         load_impl=_out_buffer_impls())
    row = judged["results"][0]

    assert row["inputs_oom"] is True
    assert row["source_outcome"] == "ran"
    assert row["target_outcome"] == "ran" and row["target_error"] is None
    assert row["correct"] is None


# --- End-to-end through the real writer ----------------------------------------------

def test_rows_survive_the_real_writer_to_json(tmp_path, real_writer):
    """The driver's `correct` key is seen arriving as `passed` in the file the cluster uploads."""
    _run(tmp_path, "target", n_workloads=1)

    data = json.loads((tmp_path / "results.json").read_text())
    assert data["status"] == "success"
    assert data["device"] == "STUB-GPU"
    assert data["entry_name"] == "owner_repo/123_0"
    row = data["benchmarks"][0]
    assert row["passed"] is True and "correct" not in row
    assert row["target_ms"] == 2.0 and row["speedup"] == 2.0


# --- correctness-only stamps the seed-variance verdict, same as the timing path --------------

def test_correctness_only_varying_inputs_leave_no_variance_field(tmp_path, captured):
    """The probe answering "inputs vary" is the cache-proof state, recorded by the absence of both
    fields — so a clean correctness-only row carries neither, exactly as a clean timing row does."""
    _run(tmp_path, "target", correctness_only=True)          # stub: inputs_vary_across_seeds -> True
    row = captured["results"][0]
    assert "inputs_deterministic" not in row
    assert "inputs_uncomparable" not in row
    assert set(row) == CORRECTNESS_ONLY_ROW_KEYS


def test_correctness_only_deterministic_inputs_are_flagged_at_extraction_time(tmp_path, captured,
                                                                        monkeypatch):
    """The gap this closes: the extractor's self-verify now sees seed-independent inputs on the row
    it writes, instead of the gate discovering it after a benchmark."""
    monkeypatch.setattr(du, "inputs_vary_across_seeds", lambda *a, **k: False)
    _run(tmp_path, "target", correctness_only=True)
    row = captured["results"][0]
    assert row["inputs_deterministic"] is True
    assert "inputs_uncomparable" not in row


def test_correctness_only_uncomparable_inputs_are_flagged_at_extraction_time(tmp_path, captured,
                                                                       monkeypatch):
    monkeypatch.setattr(du, "inputs_vary_across_seeds", lambda *a, **k: None)
    _run(tmp_path, "target", correctness_only=True)
    row = captured["results"][0]
    assert row["inputs_uncomparable"] is True
    assert "inputs_deterministic" not in row


# --- the persisted speedup is SOURCE_BASELINE-relative, never the direct baseline -------

def _stub_with_compile_default(monkeypatch, compile_default_ms):
    """Give the source a distinct compile_default timing on top of the shared stubs, so a scalar
    resolved against compile_default (the run's SOURCE_BASELINE) is a different number than one
    resolved against the direct timing — the whole point being to tell them apart."""
    def time_source_baselines(fn, make_inputs, *, config, compile_modes=None, track_memory=False):
        make_inputs(0)
        return _fake_stats(4.0), {"compile_default": _fake_stats(compile_default_ms)}, {"direct": 0.01}
    monkeypatch.setattr(du, "_time_source_baselines", time_source_baselines)


def test_solo_speedup_is_resolved_against_source_baseline_not_direct(tmp_path, captured,
                                                                     monkeypatch):
    """The persisted `speedup` is measured against config.SOURCE_BASELINE (compile_default here),
    not against the direct timing. With direct 4ms, compile_default 2ms and target 2ms, a
    direct-relative scalar would read 2.0x while the compile_default-relative one is 1.0x — and 1.0x
    is the number the gate reads, so it is the number that must be on disk."""
    _stub_with_compile_default(monkeypatch, 2.0)
    _run(tmp_path, "target")                              # config.source_baseline == compile_default
    row = captured["results"][0]

    assert row["source_baseline_ms"] == {"direct": 4.0, "compile_default": 2.0}
    assert row["target_ms"] == 2.0
    assert row["speedup"] == 1.0                          # compile_default 2 / target 2, NOT direct 4 / 2


def test_paired_speedups_are_resolved_against_source_baseline_not_direct(tmp_path, captured,
                                                                         monkeypatch):
    """Same invariant on the paired row's target_speedup/solution_speedup: both are resolved against
    compile_default (2ms), so target (2ms) reads 1.0x and solution (1ms) reads 2.0x — neither the
    direct-relative 2.0x/4.0x."""
    _stub_with_compile_default(monkeypatch, 2.0)
    _run(tmp_path, "solution")
    row = captured["results"][0]

    assert row["source_baseline_ms"] == {"direct": 4.0, "compile_default": 2.0}
    assert row["target_speedup"] == 1.0                   # compile_default 2 / target 2
    assert row["solution_speedup"] == 2.0                 # compile_default 2 / solution 1


# --- per-entry source compile-mode selection (metadata.source_compile_modes) ---------

def test_resolve_compile_modes_defaults_to_all_when_none():
    # An entry that never sets source_compile_modes times every canonical mode.
    assert du._resolve_compile_modes(None) == du._COMPILE_MODES


def test_resolve_compile_modes_narrows_to_the_requested_subset_in_canonical_order():
    # Requested list drops max-autotune; the result keeps _COMPILE_MODES order.
    assert du._resolve_compile_modes(["compile_default"]) == (("compile_default", None),)


def test_resolve_compile_modes_rejects_an_unknown_label():
    # A typo in metadata.yaml is a mistake to surface, not a mode to silently skip.
    with pytest.raises(ValueError, match="unknown mode"):
        du._resolve_compile_modes(["compile_deafult"])


def test_compile_modes_narrowed_reach_time_source_baselines(tmp_path, monkeypatch):
    # The whole point: what run_benchmark is handed is what _time_source_baselines iterates.
    seen = {}

    def spy(fn, make_inputs, *, config, compile_modes=None, track_memory=False):
        make_inputs(0)
        seen["compile_modes"] = compile_modes
        return _fake_stats(4.0), {}, {"eager": 0.01}

    _stub_torch_and_primitives(monkeypatch)
    monkeypatch.setattr(du, "_time_source_baselines", spy)
    monkeypatch.setattr(du, "write_results", lambda *a, **k: None)

    workloads = [types.SimpleNamespace(name="w0")]
    config = BenchmarkConfig(entry_name="e/1_0", impl="target", quick=True,
                             results_dir=str(tmp_path), source_baseline="compile_default")
    du.run_benchmark(config=config, entry_dir=tmp_path,
                     load_impl=lambda name: (lambda *a, **k: None),
                     workloads=workloads, quick_workloads=workloads,
                     generate_inputs=lambda wl, device: (wl.name,),
                     compile_modes=(("compile_default", None),))
    assert seen["compile_modes"] == (("compile_default", None),)


# --- CLI enforces --source-type for any timing run -------------------------------------------
# The cluster has no config.py/metadata.yaml, so source_type crosses as a CLI arg; a timing run
# without it would silently score a non-pytorch source as pytorch. _parse_args makes it mandatory
# except for --correctness-only, which times nothing.

def _parse_argv(monkeypatch, argv):
    from swe_kernel_bench_harness import node_driver_wrapper
    monkeypatch.setattr(node_driver_wrapper.sys, "argv", ["driver", *argv])
    return node_driver_wrapper._parse_args()


_MINIMAL_TIMING_ARGV = ["--entry", "owner_repo/123_0", "--impl", "target",
                        "--results-dir", "/tmp/x", "--source-baseline", "compile_default"]


def test_parse_args_requires_source_type_for_a_timing_run(monkeypatch):
    with pytest.raises(SystemExit):
        _parse_argv(monkeypatch, _MINIMAL_TIMING_ARGV)


def test_parse_args_accepts_source_type_on_a_timing_run(monkeypatch):
    config = _parse_argv(monkeypatch, [*_MINIMAL_TIMING_ARGV, "--source-type", "triton"])
    assert config.source_type == "triton"


def test_parse_args_correctness_only_may_omit_source_type(monkeypatch):
    config = _parse_argv(monkeypatch, [*_MINIMAL_TIMING_ARGV, "--correctness-only"])
    assert config.source_type is None
    assert config.correctness_only is True


def test_correctness_only_flag_runs_checks_without_timing(tmp_path, captured, monkeypatch):
    config = _parse_argv(monkeypatch, [
        *_MINIMAL_TIMING_ARGV, "--correctness-only", "--n-correctness", "2",
    ])
    config.results_dir = str(tmp_path)

    def unexpected_timing(*args, **kwargs):
        pytest.fail("A correctness-only run must never enter a timing primitive")

    monkeypatch.setattr(du, "benchmark_solo", unexpected_timing)
    monkeypatch.setattr(du, "benchmark_paired", unexpected_timing)
    monkeypatch.setattr(du, "_time_source_baselines", unexpected_timing)
    workloads = [types.SimpleNamespace(name="w0")]
    du.run_benchmark(
        config=config, entry_dir=tmp_path,
        load_impl=lambda name: (lambda *args, **kwargs: None),
        workloads=workloads, quick_workloads=workloads,
        generate_inputs=lambda workload, device: (workload.name,),
    )

    row = captured["results"][0]
    assert row["correct"] is True
    assert row["n_correctness_trials"] == 2
    assert set(row) == CORRECTNESS_ONLY_ROW_KEYS


def test_removed_check_only_flag_reports_the_replacement(monkeypatch, capsys):
    # Supplying source_type makes this a valid timing command if the removed flag is ignored.
    with pytest.raises(SystemExit) as failure:
        _parse_argv(monkeypatch, [
            *_MINIMAL_TIMING_ARGV, "--source-type", "triton", "--check-only",
        ])

    assert failure.value.code != 0
    diagnostic = capsys.readouterr().err
    assert "--check-only" in diagnostic
    assert "--correctness-only" in diagnostic


def test_failed_comparable_workload_blocks_gold_inference(tmp_path, captured, monkeypatch):
    monkeypatch.setattr(du, "check_correctness", lambda *args, **kwargs: {
        "passed": False, "max_abs_error": 1.0, "mean_abs_error": 1.0,
        "atol": 1e-4, "rtol": 1e-4})
    _run(tmp_path, "target", n_workloads=2,
         load_impl=_impls_with_oom_source({"w0"}))
    unverified, failed = captured["results"]
    assert unverified["correct"] is None
    assert unverified["target_ms"] is None
    assert "target_correctness_basis" not in unverified
    assert failed["correct"] is False


def test_timing_oom_preserves_inferred_gold_correctness_basis():
    summary = {"outcome": du.OUTCOME_RAN, "error": None, "passed": True,
               "correctness_basis": "source_comparable_workloads"}
    fields = du._timed_participant_fields("target_", summary, "timing allocation refused")
    assert fields == {
        "target_outcome": du.OUTCOME_OOM,
        "target_error": "timing allocation refused",
        "target_correctness_basis": "source_comparable_workloads",
    }
    assert summary["passed"] is True
    assert summary["outcome"] == du.OUTCOME_RAN
