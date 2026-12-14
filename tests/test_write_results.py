"""Contract tests for ``bench_utils.write_results`` — the results.json writer.

This is the local↔cluster **wire format**: it runs ON the GPU cluster, where pydantic is
deliberately absent (``cluster_setup.BENCHMARK_ENV_DEPS``), so it hand-builds plain dicts
with no schema to validate them. The typed models on the reading side
(``benchmark_result.SoloEvaluation`` / ``PairedEvaluation``) are ``extra="ignore"``, so a key this
writer renames or drops is silently swallowed rather than raising. That makes these
assertions the only thing pinning the format down.

``bench_utils`` imports torch optionally and ``write_results`` touches none of it, so this
module runs off-cluster in CI.
"""

from __future__ import annotations

import json

from swe_kernel_bench_harness.bench_utils import rollup_all_correct, write_results

# The envelope keys every consumer reads: benchmark_cluster._write_benchmark_record
# (status/error_msg/benchmarks/device/infra_fingerprint/environment) and
# verify_extraction.verify_workdir (benchmarks/status/error_msg).
EXPECTED_ENVELOPE_KEYS = {
    "status", "entry_name", "timestamp", "device", "all_correct",
    "infra_fingerprint", "benchmarks",
}


def _write(tmp_path, results, all_correct, **kwargs):
    path = tmp_path / "results.json"
    write_results(path, "owner_repo/123_0", "NVIDIA A100", results, all_correct, **kwargs)
    return json.loads(path.read_text())


def test_envelope_shape_on_success(tmp_path):
    data = _write(tmp_path, [{"workload": "w0", "correct": True}], True)

    assert EXPECTED_ENVELOPE_KEYS <= set(data)
    assert data["status"] == "success"
    assert data["all_correct"] is True
    assert data["entry_name"] == "owner_repo/123_0"
    assert data["device"] == "NVIDIA A100"
    # error_msg is omitted (not None) when everything passed — benchmark_cluster keys off
    # `.get("status") == "failed"`, and an absent error_msg keeps the success record clean.
    assert "error_msg" not in data
    # environment is only present when the caller passes it (the correctness-only path does not).
    assert "environment" not in data


def test_infra_fingerprint_is_embedded(tmp_path):
    """The fingerprint must be written, or bench-audit cannot detect stale results."""
    from swe_kernel_bench_harness.infra_fingerprint import compute_infra_fingerprint

    data = _write(tmp_path, [{"workload": "w0", "correct": True}], True)
    assert data["infra_fingerprint"] == compute_infra_fingerprint()


def test_environment_included_when_passed(tmp_path):
    env = {"python": "3.11.9", "torch": "2.12.0", "cuda": "13.0"}
    data = _write(tmp_path, [{"workload": "w0", "correct": True}], True, environment=env)
    assert data["environment"] == env


def test_correct_is_renamed_to_passed(tmp_path):
    """`correct` -> `passed` is the writer's one field rename.

    The drivers emit `correct`; every reader (benchmark_cluster aggregate, SoloWorkload.passed,
    PairedWorkload.passed) expects `passed`. Drop the rename and correctness reads as False
    rather than erroring — verify_extraction's `.get("passed", .get("correct"))` fallback
    exists for exactly this seam.
    """
    data = _write(tmp_path, [{"workload": "w0", "correct": True, "target_ms": 1.0}], True)
    row = data["benchmarks"][0]

    assert row["passed"] is True
    assert "correct" not in row  # popped, not duplicated
    assert row["target_ms"] == 1.0


def test_rows_without_correct_key_are_passed_through(tmp_path):
    """A row lacking `correct` keeps its own recorded `passed` verdict."""
    data = _write(tmp_path, [{"workload": "w0", "compiles": True, "passed": False}], False)
    assert data["benchmarks"][0]["passed"] is False


def test_input_rows_are_not_mutated(tmp_path):
    """The writer copies each row, so the driver can keep using its own list after writing."""
    rows = [{"workload": "w0", "correct": True}]
    _write(tmp_path, rows, True)
    assert rows == [{"workload": "w0", "correct": True}]


def test_incomplete_solution_check_on_accepted_gold_is_reported_as_unverified(tmp_path):
    rows = [
        {"workload": "small", "target_passed": True, "solution_passed": True, "correct": True},
        {"workload": "large", "target_passed": True, "solution_passed": None, "correct": None,
         "solution_error": "gold reference unavailable: copying the reference output: OOM"},
    ]
    data = _write(tmp_path, rows, rollup_all_correct(rows))
    assert data["all_correct"] is False
    assert data["error_msg"] == "solution verification incomplete on gold-accepted workloads: large"
    assert data["benchmarks"][1]["solution_passed"] is None


def test_failure_status_and_error_from_explicit_error(tmp_path):
    data = _write(tmp_path, [
        {"workload": "w0", "correct": True},
        {"workload": "w1", "correct": False, "target_error": "CUDA OOM"},
    ], False)

    assert data["status"] == "failed"
    assert data["all_correct"] is False
    assert data["error_msg"] == "w1: CUDA OOM"  # explicit message preferred over a generic one


def test_paired_error_precedence_solution_over_target(tmp_path):
    """solution_error wins over target_error — the paired driver can set both at once, so only the
    ordering in write_results decides what surfaces.
    """
    data = _write(tmp_path, [{
        "workload": "w0", "correct": False,
        "solution_error": "solution raised", "target_error": "target raised",
    }], False)
    assert data["error_msg"] == "w0: solution raised"

    data = _write(tmp_path, [{
        "workload": "w0", "correct": False, "target_error": "target raised",
    }], False)
    assert data["error_msg"] == "w0: target raised"


def test_an_unprefixed_error_key_does_not_surface(tmp_path):
    """No row carries a bare `error`: every message travels under the prefix of whoever raised it
    (`_participant_fields`). A row with one anyway is a caller that skipped the prefix, and it must
    read as a message that was never recorded rather than being attributed to nobody in particular.
    """
    data = _write(tmp_path, [
        {"workload": "w0", "correct": False, "error": "unattributed", "max_abs_error": 0.5},
    ], False)

    assert data["error_msg"] == "w0: correctness check failed (max_abs_error=0.5)"


def test_failure_without_exception_reports_max_abs_error(tmp_path):
    """A numeric mismatch (no exception) reports the real deviation, not a masked 0."""
    data = _write(tmp_path, [
        {"workload": "w0", "correct": False, "max_abs_error": 0.25},
    ], False)
    assert data["error_msg"] == "w0: correctness check failed (max_abs_error=0.25)"


def test_multiple_failures_are_joined(tmp_path):
    data = _write(tmp_path, [
        {"workload": "w0", "correct": False, "target_error": "boom"},
        {"workload": "w1", "correct": True},
        {"workload": "w2", "correct": False, "max_abs_error": 1.5},
    ], False)

    assert data["error_msg"] == (
        "w0: boom; w2: correctness check failed (max_abs_error=1.5)")


def test_all_correct_false_with_no_failing_row_still_reports(tmp_path):
    """all_correct=False but every row passed (e.g. a workload never ran) must not be
    silently reported as a success with no message."""
    data = _write(tmp_path, [{"workload": "w0", "correct": True}], False)
    assert data["status"] == "failed"
    assert data["error_msg"] == "correctness check failed"


def test_an_unverified_row_is_not_listed_as_a_failure(tmp_path):
    """passed=None means the workload was never verified — the reference ran out of memory on its
    shapes. `not None` is True, so a falsy predicate would name it in error_msg as if the target
    had produced a wrong answer there."""
    data = _write(tmp_path, [{"workload": "w0", "correct": None},
                             {"workload": "w1", "correct": False, "max_abs_error": 1.5}], False)
    assert data["error_msg"] == "w1: correctness check failed (max_abs_error=1.5)"


def test_a_run_with_nothing_verified_says_so(tmp_path):
    """No row failed, yet the run is not correct: there was never any ground truth. The message
    has to distinguish this from a plain correctness failure, since neither one has a failing row.
    """
    data = _write(tmp_path, [{"workload": "w0", "correct": None},
                             {"workload": "w1", "correct": None}], False)
    assert data["status"] == "failed"
    assert data["error_msg"] == ("no workload was verified: nothing was comparable on any of "
                                 "the 2 workloads")


def test_rollup_all_correct(tmp_path):
    """The single definition of a run's verdict for the dict-based readers: every workload that
    had a reference passed, AND at least one did (`all([])` is True)."""
    unverified = {"workload": "w0", "passed": None}
    assert rollup_all_correct([{"passed": True}, unverified]) is True
    assert rollup_all_correct([{"passed": False}, unverified]) is False
    assert rollup_all_correct([unverified]) is False        # nothing verified is not a pass
    assert rollup_all_correct([]) is False
    # correctness-only rows use `correct`; the driver's solo/paired rows are renamed to `passed` by
    # write_results, so both spellings reach this function.
    assert rollup_all_correct([{"correct": True}, {"correct": None}]) is True


def test_empty_results_is_a_failure_with_a_message(tmp_path):
    """A crash before any workload ran yields no rows; the record must still say so."""
    data = _write(tmp_path, [], False)
    assert data["status"] == "failed"
    assert data["benchmarks"] == []
    assert data["error_msg"] == "correctness check failed"


def test_non_serializable_values_do_not_break_the_write(tmp_path):
    """The writer uses `default=str` because driver rows carry float('inf') for a failed impl's
    max_abs_error and workload objects can leak in; losing the whole results.json to a TypeError
    would be indistinguishable from a crashed job.
    """
    class Opaque:
        def __repr__(self): return "<opaque>"

    data = _write(tmp_path, [
        {"workload": "w0", "correct": False, "max_abs_error": float("inf"), "obj": Opaque()},
    ], False)
    assert data["benchmarks"][0]["obj"] == "<opaque>"
    # json writes inf as the non-standard `Infinity` token, which its own loader reads back.
    assert data["benchmarks"][0]["max_abs_error"] == float("inf")
