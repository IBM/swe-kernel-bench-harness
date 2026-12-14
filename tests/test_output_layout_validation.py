"""Correctness and timing honor the declared output layouts."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from swe_kernel_bench_harness import bench_utils, driver_utils
from swe_kernel_bench_harness.node_driver_wrapper import BenchmarkConfig
from swe_kernel_bench.output_layout import OutputLayout


def test_contiguous_outputs_can_be_disjoint_slices_of_one_packed_allocation():
    packed = torch.randn(3, 2, 4, 5, 8)
    output = tuple(packed[output_index] for output_index in range(3))
    reference = tuple(tensor.clone() for tensor in output)
    assert output[1].storage_offset() > 0
    assert bench_utils.check_correctness(
        reference, output, tolerance_from_reference_only=True,
        output_layouts=[OutputLayout(output_index, "contiguous") for output_index in range(3)],
    )["passed"]


def test_alternate_strides_allowed_when_no_contract_is_declared():
    output = torch.arange(12.0).reshape(3, 4).T
    assert bench_utils.check_correctness(output.clone(), output, tolerance_from_reference_only=True)["passed"]


@pytest.mark.parametrize("layout", ["contiguous", "column_major"])
def test_scored_checker_rejects_layout_and_skips_timing(layout, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    config = BenchmarkConfig("layout_test", "solution", True, "unused", "direct",
                             n_correctness=1, device="cpu", output_layouts=[OutputLayout(0, layout)])
    output = torch.arange(12.0).reshape(3, 4)
    bad = output.T if layout == "contiguous" else output
    good = bad.contiguous() if layout == "contiguous" else bad.T.contiguous().T
    reference_state, summaries = driver_utils._check_impls_against_reference(
        lambda: good, {"SOLUTION": lambda: bad}, SimpleNamespace(name="cpu"),
        lambda workload, device: (), config, tolerance_from_reference_only=True)
    summary = summaries["SOLUTION"]
    assert reference_state["reference_outcome"] == driver_utils.OUTCOME_RAN
    assert summary["passed"] is False and "requires" in summary["error"]
    def must_not_time(*args, **kwargs):
        pytest.fail("layout-invalid output was timed")
    monkeypatch.setattr(driver_utils, "benchmark_solo", must_not_time)
    assert driver_utils._measure_impls(SimpleNamespace(name="cpu"), lambda index: (),
                                      {"SOLUTION": (must_not_time, summary)}, config).participants["SOLUTION"] == (None, None)


def test_scored_reference_layout_checked_before_snapshot(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    reference = torch.arange(12.0).reshape(3, 4).T
    original_clone = driver_utils.clone_args
    def clone(arguments):
        if arguments is reference:
            pytest.fail("reference snapshotted before layout validation")
        return original_clone(arguments)
    monkeypatch.setattr(driver_utils, "clone_args", clone)
    config = BenchmarkConfig("layout_test", "target", True, "unused", "direct",
                             n_correctness=1, device="cpu", output_layouts=[OutputLayout(0, "contiguous")])
    with pytest.raises(ValueError, match="reference on cpu: output 0 requires contiguous"):
        driver_utils._check_impls_against_reference(
            lambda: reference, {"TARGET": lambda: reference.contiguous()}, SimpleNamespace(name="cpu"),
            lambda workload, device: (), config, tolerance_from_reference_only=False)
