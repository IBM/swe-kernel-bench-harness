"""Contract tests for the tri-state correctness on the READ side of the results wire format.

``bench_utils.write_results`` (see tests/test_write_results.py) writes rows in which ``passed``
is ``True``, ``False``, or ``None`` — the last meaning the workload was never verified because
the reference ran out of memory on its shapes. ``benchmark_result``'s models are what the UI and
``scripts/leaderboard_report.py`` read those rows through. Typed histories preserve extra fields
so saving a result cannot discard diagnostics the scorer does not interpret.

The trap throughout is that ``None`` is falsy and ``all([])`` is ``True``: a reduction written
the obvious way reports "nothing was verifiable" as a clean pass, and a ``bool()`` collapses an
unverifiable workload into a failure.
"""

from __future__ import annotations

import json

import pytest

from swe_kernel_bench import task_evaluation
from swe_kernel_bench.task_evaluation import MemoryStats
from swe_kernel_bench_harness import benchmark_result
from swe_kernel_bench_harness.bench_utils import all_verified, rollup_all_correct
from swe_kernel_bench_harness.benchmark_result import (
    PairedEvaluation,
    PairedRun,
    PairedWorkload,
    SoloEvaluation,
    SoloWorkload,
    TimingStats,
    paired_correctness,
    solution_vs_gold_speedup_variant,
    mean_target_speedup,
    target_speedup,
)


@pytest.mark.parametrize("implementation", ["target", "solution"])
def test_solo_reader_can_measure_a_target_or_solution(tmp_path, implementation):
    run = {
        "metadata": {"entry": "example", "impl": implementation, "gpu": "NVIDIA H100"},
        "workloads": [{"passed": True, "target_ms": 2.0, "source_baseline_ms": {"direct": 8.0}}],
    }
    record = {"entry": "example", "impl": implementation, "runs": [run]}
    result_path = tmp_path / "result.json"
    original_content = json.dumps(record).encode()
    result_path.write_bytes(original_content)

    evaluation = SoloEvaluation.load(result_path)

    assert issubclass(benchmark_result.SoloRun, task_evaluation.SoloRun)
    assert issubclass(benchmark_result.SoloWorkload, task_evaluation.SoloWorkload)
    assert isinstance(evaluation.latest(), task_evaluation.SoloRun)
    assert isinstance(evaluation.latest().workloads[0], task_evaluation.SoloWorkload)
    if implementation == "target":
        task_reference = task_evaluation.TaskEvaluation.load(result_path)
        assert isinstance(evaluation.latest(), type(task_reference.latest()))
        assert isinstance(evaluation.latest().workloads[0], type(task_reference.latest().workloads[0]))
        assert task_reference.model_dump_json(exclude_unset=True) == evaluation.model_dump_json(exclude_unset=True)

    assert evaluation.impl == implementation
    assert mean_target_speedup(evaluation.latest("h100"), "direct") == 4.0
    assert result_path.read_bytes() == original_content
    if implementation == "solution":
        with pytest.raises(ValueError, match="requires a target evaluation"):
            evaluation.to_public("h100", "direct")


def test_paired_file_loader_preserves_recorded_verdicts_and_metadata(tmp_path):
    run = {
        "status": "success", "timestamp": "recorded", "metadata": {"entry": "example", "impl": "solution"},
        "workloads": [{"workload": "small", "target_passed": True, "solution_passed": None,
                       "target_ms": 2.0, "solution_ms": 1.0}],
    }
    data = {"entry": "example", "impl": "solution", "runs": [run]}
    result_path = tmp_path / "result.json"
    result_path.write_text(json.dumps(data))
    original_bytes = result_path.read_bytes()

    result = PairedEvaluation.load(result_path)

    assert result.entry == "example"
    assert result.latest().timestamp == "recorded"
    assert result.latest().metadata == run["metadata"]
    assert paired_correctness(result.latest().workloads) == (True, None)
    assert result_path.read_bytes() == original_bytes


def test_paired_file_loader_rejects_a_solo_result(tmp_path):
    result_path = tmp_path / "target.json"
    result_path.write_text(json.dumps({"entry": "example", "impl": "target", "runs": []}))

    with pytest.raises(ValueError, match="Expected a paired solution result"):
        PairedEvaluation.load(result_path)


@pytest.mark.parametrize("method,paired_error", [
    ("paired", None), ("solo", None), ("solo", "OutOfMemoryError: paired allocation"),
])
def test_timing_provenance_survives_driver_serialization_and_typed_reads(method, paired_error):
    result = PairedEvaluation(entry="example", impl="solution")
    result.add_driver_run({
        "status": "success", "benchmarks": [{
            "workload": "large", "target_ms": None, "solution_ms": None,
            "target_passed": True, "solution_passed": True, "passed": True,
            "timing_method": method, "paired_timing_error": paired_error,
        }],
    }, {"gpu": "NVIDIA H100"})
    loaded = PairedEvaluation.model_validate(json.loads(result.to_json_bytes()))
    workload = loaded.runs[0].workloads[0]
    assert workload.timing_method == method
    assert workload.paired_timing_error == paired_error
    assert workload.model_dump()["paired_timing_error"] == paired_error


def test_historical_timing_method_remains_unknown():
    workload = PairedWorkload.model_validate({"target_ms": 2.0, "solution_ms": 1.0})
    assert workload.timing_method is None
    assert workload.paired_timing_error is None
    assert "timing_method" not in workload.model_dump(exclude_unset=True)


def test_timing_stats_preserve_partial_measurements_and_compile_errors():
    workload = SoloWorkload.model_validate({
        "source_baseline_ms": {"direct": 1.0},
        "source_baseline_stats": {
            "direct": {"median": 1.0, "memory": {"max_peak_mb": 12.0}},
            "compile_default": {"error": "compile failed"},
        },
        "target_stats": {"median": 0.5},
    })

    assert isinstance(workload.target_stats, TimingStats)
    assert workload.target_stats.model_dump(exclude_unset=True) == {"median": 0.5}
    direct_statistics = workload.source_baseline_stats["direct"]
    assert isinstance(direct_statistics.memory, MemoryStats)
    assert direct_statistics.memory.max_peak_mb == 12.0
    assert workload.source_baseline_stats["compile_default"].error == "compile failed"


@pytest.mark.parametrize("statistics", [
    {"median": float("nan")},
    {"times": [True]},
    {"num_iters": 1.5},
    {"memory": {"max_peak_mb": "12.0"}},
])
def test_timing_stats_reject_invalid_numeric_fields(statistics):
    with pytest.raises(ValueError):
        TimingStats.model_validate(statistics)


def test_solo_source_oom_row_reads_back_as_unverifiable():
    workload = SoloWorkload.model_validate({
        "workload": "decode_b768", "target_ms": 1.5, "passed": None,
        "source_outcome": "oom", "source_error": "OutOfMemoryError: Tried to allocate 32.00 GiB",
        "target_outcome": "ran",
    })

    assert workload.source_outcome == "oom"             # declared, or extra="ignore" drops it
    assert workload.source_error.startswith("OutOfMemoryError")
    assert workload.inputs_oom is False                 # the inputs fit; the reference did not
    assert workload.target_outcome == "ran"
    assert workload.correct is None                     # neither pass nor fail
    assert workload.target_ms == 1.5                    # the measurement still stands
    assert target_speedup(workload) is None            # no baseline to divide by
    recorded = workload.model_dump(exclude_unset=True)
    assert recorded["source_baseline_ms"] == {}
    assert recorded["source_baseline_stats"] == {}


def test_an_inputs_oom_row_blames_no_implementation():
    """The inputs alone didn't fit, so nothing ran: the workload carries the memory outcome and
    both implementations stay unattempted, which is not evidence against either of them."""
    workload = SoloWorkload.model_validate({
        "workload": "decode_b768", "passed": None, "target_ms": None,
        "inputs_oom": True, "inputs_error": "OutOfMemoryError: Tried to allocate 614.00 GiB",
        "source_outcome": "not_attempted", "target_outcome": "not_attempted",
    })

    assert workload.inputs_oom is True
    assert workload.source_outcome == "not_attempted"
    assert workload.correct is None


def test_paired_source_oom_row_keeps_the_solution_verdict():
    """On a source-OOM workload the target had no reference, but the solution was still checked —
    against the gold target standing in as the oracle — so its verdict is real."""
    workload = PairedWorkload.model_validate({
        "workload": "decode_b768", "target_ms": 2.0, "solution_ms": 1.0,
        "target_passed": None, "solution_passed": True, "passed": True,
        "source_outcome": "oom", "target_outcome": "ran", "solution_outcome": "ran",
    })

    assert workload.target_correct is None
    assert workload.solution_correct is True
    assert (workload.target_outcome, workload.solution_outcome) == ("ran", "ran")
    assert target_speedup(workload) is None and workload.solution_speedup() is None


def test_a_recorded_failure_survives_the_source_oom_outcome():
    """An outcome and the verdict are independent. A workload whose reference OOMed and whose
    target then faulted is a genuine failure, recorded as passed=False with both outcomes set
    (driver_utils._run_benchmark_target). Deriving the verdict from an outcome would promote that
    failure to "unverifiable" — and disagree with rollup_all_correct on the very same row."""
    row = {"workload": "decode_b768", "passed": False, "source_outcome": "oom",
           "source_error": "OutOfMemoryError: Tried to allocate 32.00 GiB",
           "target_outcome": "faulted",
           "target_error": "RuntimeError: CUDA error: invalid configuration argument"}

    assert SoloWorkload.model_validate(row).correct is False
    assert PairedWorkload.model_validate(
        {**row, "target_passed": False, "solution_passed": False}).target_correct is False
    # The dict-based rollup reads the same row and must reach the same verdict.
    assert rollup_all_correct([row]) is False


def test_per_impl_tolerances_survive_the_read_of_a_paired_row():
    """A paired row carries a `target_`/`solution_`-prefixed copy of every diagnostic instead of
    the bare field, so each prefix has to be declared separately or `extra="ignore"` drops the
    whole set."""
    workload = PairedWorkload.model_validate({
        "workload": "M128_N2048", "target_passed": True, "solution_passed": False,
        "target_max_abs_error": 0.001, "target_mean_abs_error": 1e-5,
        "target_atol": 1e-2, "target_rtol": 0.125,
        "solution_max_abs_error": 85.3, "solution_mean_abs_error": 12.0,
        "solution_atol": 1e-2, "solution_rtol": 0.125,
    })

    assert (workload.target_atol, workload.target_rtol) == (1e-2, 0.125)
    assert (workload.solution_atol, workload.solution_rtol) == (1e-2, 0.125)
    assert workload.target_max_abs_error == 0.001
    assert workload.solution_max_abs_error == 85.3
    assert workload.target_mean_abs_error == 1e-5
    assert workload.solution_mean_abs_error == 12.0


def test_the_tolerance_a_verdict_was_reached_under_survives_the_read():
    """`extra="ignore"` silently drops any field the model does not declare, which is how atol
    and rtol went missing from every row a reader could see."""
    workload = SoloWorkload.model_validate({
        "workload": "M128_N2048", "passed": False,
        "max_abs_error": 32.0, "mean_abs_error": 0.0039, "atol": 1e-2, "rtol": 0.125,
    })

    assert (workload.atol, workload.rtol) == (1e-2, 0.125)
    assert workload.mean_abs_error == 0.0039


def test_all_verified_excludes_unverifiable_workloads():
    assert all_verified([True, None]) is True
    assert all_verified([False, None]) is False
    assert all_verified([None, None]) is None           # not a pass: nothing was verified
    assert all_verified([]) is None


def test_paired_correctness_requires_accepted_gold():
    oom_workload = PairedWorkload.model_validate({
        "workload": "big", "target_passed": None, "solution_passed": True,
        "source_outcome": "oom"})
    normal_workload = PairedWorkload.model_validate({
        "workload": "small", "target_passed": True, "solution_passed": True})

    # The gold target was verified on `small`, so its verdict rests on that workload alone.
    assert paired_correctness([oom_workload, normal_workload]) == (True, True)
    assert paired_correctness([oom_workload]) == (None, None)
    assert paired_correctness([]) == (None, None)


@pytest.mark.parametrize("solution_passed,solution_outcome,expected", [
    (None, "oom", False),
    (True, "oom", False),
    (False, "ran", False),
    (None, "not_attempted", None),
    (None, "ran", None),
    (True, "ran", True),
])
def test_solution_requires_every_gold_accepted_workload(
    solution_passed, solution_outcome, expected,
):
    rows = [
        {"workload": "small", "target_passed": True, "solution_passed": True,
         "passed": True, "target_ms": 2.0, "solution_ms": 1.0},
        {"workload": "large", "target_passed": True, "solution_passed": solution_passed,
         "solution_outcome": solution_outcome, "passed": True},
    ]
    workloads = [PairedWorkload.model_validate(row) for row in rows]

    assert paired_correctness(workloads) == (True, expected)
    assert rollup_all_correct(rows) is (expected is True)
    # Numerical evidence is retained even when a later timing invocation OOMs.
    assert workloads[1].solution_correct is solution_passed


@pytest.mark.parametrize("gold_passed", [None, False])
def test_solution_oom_on_workload_without_accepted_gold_is_excluded(gold_passed):
    rows = [
        {"workload": "small", "target_passed": True, "solution_passed": True},
        {"workload": "large", "target_passed": gold_passed,
         "solution_passed": None, "solution_outcome": "oom"},
    ]
    workloads = [PairedWorkload.model_validate(row) for row in rows]
    assert paired_correctness(workloads)[1] is True
    assert rollup_all_correct(rows) is True


def test_source_oom_does_not_exclude_inferred_correct_gold_workloads():
    rows = [
        {"workload": "small", "target_passed": True, "solution_passed": True},
        {"workload": "large", "source_outcome": "oom", "target_passed": True,
         "target_correctness_basis": "source_comparable_workloads",
         "solution_passed": None, "solution_outcome": "oom"},
    ]
    workloads = [PairedWorkload.model_validate(row) for row in rows]
    assert paired_correctness(workloads) == (True, False)
    assert rollup_all_correct(rows) is False


@pytest.mark.parametrize("unverified_verdict", [None, False])
def test_stored_paired_speedups_use_each_participants_verified_verdict(unverified_verdict):
    run = PairedRun.model_validate({"workloads": [
        {"workload": "verified", "source_baseline_ms": {"direct": 8.0},
         "target_ms": 4.0, "solution_ms": 2.0,
         "target_passed": True, "solution_passed": True},
        {"workload": "only_solution_verified", "source_baseline_ms": {"direct": 16.0},
         "target_ms": 0.01, "solution_ms": 2.0,
         "target_passed": unverified_verdict, "solution_passed": True},
        {"workload": "only_target_verified", "source_baseline_ms": {"direct": 16.0},
         "target_ms": 2.0, "solution_ms": 0.01,
         "target_passed": True, "solution_passed": unverified_verdict},
    ]})
    assert mean_target_speedup(run, "direct") == pytest.approx(4.0)
    assert run.mean_solution_speedup("direct") == pytest.approx(32.0 ** 0.5)


def test_stored_paired_speedups_without_verified_participants_are_none():
    run = PairedRun.model_validate({"workloads": [
        {"workload": "unverified", "source_baseline_ms": {"direct": 8.0},
         "target_ms": 1.0, "solution_ms": 1.0,
         "target_passed": None, "solution_passed": None},
    ]})
    assert mean_target_speedup(run, "direct") is None
    assert run.mean_solution_speedup("direct") is None


@pytest.mark.parametrize("gold_verdict", [None, False])
def test_solution_to_gold_speedup_excludes_unverified_or_incorrect_gold(gold_verdict):
    run = PairedRun.model_validate({"workloads": [
        {"workload": "verified", "target_ms": 1.0, "solution_ms": 2.0,
         "target_passed": True, "solution_passed": True},
        {"workload": "unverified_gold", "target_ms": 100.0, "solution_ms": 1.0,
         "target_passed": gold_verdict, "solution_passed": True},
    ]})
    assert solution_vs_gold_speedup_variant(run.workloads) == pytest.approx(0.5)
    assert solution_vs_gold_speedup_variant(run.workloads[1:]) is None
