"""Discrete correctness must not lose integer precision or borrow floating tolerances."""

import pytest

torch = pytest.importorskip("torch")

from swe_kernel_bench_harness.bench_utils import check_correctness


@pytest.mark.parametrize("reference_only", [False, True])
@pytest.mark.parametrize("dtype,expected,actual", [
    (torch.int32, 1000, 1001),
    (torch.int64, 2**24 + 1, 2**24),
    (torch.int64, 2**53 + 1, 2**53),
    (torch.int64, -(2**63), 2**63 - 1),
    (torch.uint64, 2**64 - 1, 2**64 - 2),
    (torch.bool, True, False),
])
def test_discrete_mismatches_fail_without_floating_conversion(
    reference_only, dtype, expected, actual,
):
    reference = torch.tensor([expected], dtype=dtype)
    implementation = torch.tensor([actual], dtype=dtype)
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=reference_only,
    )
    assert comparison["passed"] is False
    assert (comparison["atol"], comparison["rtol"]) == (0.0, 0.0)
    assert "Exact" in comparison["error"]
    assert "output 0" in comparison["error"]


@pytest.mark.parametrize("reference_only", [False, True])
@pytest.mark.parametrize("reference_dtype,implementation_dtype,values", [
    (torch.int64, torch.int32, [-1000, 0, 1000]),
    (torch.uint8, torch.int64, [0, 255]),
    (torch.uint32, torch.int64, [0, 2**32 - 1]),
    (torch.uint64, torch.int64, [0, 2**63 - 1]),
    (torch.uint64, torch.uint32, [0, 2**32 - 1]),
    (torch.uint64, torch.uint64, [0, 2**64 - 1]),
    (torch.bool, torch.bool, [False, True]),
])
def test_discrete_exact_values_pass_across_integer_widths(
    reference_only, reference_dtype, implementation_dtype, values,
):
    reference = torch.tensor(values, dtype=reference_dtype)
    implementation = torch.tensor(values, dtype=implementation_dtype)
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=reference_only,
    )
    assert comparison == {
        "passed": True, "max_abs_error": 0.0, "mean_abs_error": 0.0,
        "atol": 0.0, "rtol": 0.0,
    }


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32])
@pytest.mark.parametrize("mismatch", [False, True])
def test_matching_integer_dtypes_do_not_allocate_widened_copies(monkeypatch, dtype, mismatch):
    reference = torch.tensor([100, 101], dtype=dtype)
    implementation = reference.clone()
    if mismatch:
        implementation[0] += 1

    def refuse_conversion(*arguments, **keyword_arguments):
        raise AssertionError("matching integer outputs must compare without dtype conversion")

    monkeypatch.setattr(torch.Tensor, "to", refuse_conversion)
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is not mismatch


@pytest.mark.parametrize("reverse_outputs", [False, True])
def test_uint64_wraparound_cannot_equal_a_negative_signed_integer(reverse_outputs):
    reference = torch.tensor([2**64 - 1], dtype=torch.uint64)
    implementation = torch.tensor([-1], dtype=torch.int64)
    if reverse_outputs:
        reference, implementation = implementation, reference
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is False
    assert "negative signed values cannot equal unsigned values" in comparison["error"]


@pytest.mark.parametrize("reference_only", [False, True])
@pytest.mark.parametrize("reverse_outputs", [False, True])
@pytest.mark.parametrize("discrete_dtype,value,other_dtype", [
    (torch.int64, 2**53 + 1, torch.float64),
    (torch.int32, 1000, torch.float32),
    (torch.int32, 1, torch.complex64),
    (torch.bool, True, torch.int32),
    (torch.bool, True, torch.float32),
])
def test_discrete_output_kinds_cannot_be_changed_or_promoted(
    reference_only, reverse_outputs, discrete_dtype, value, other_dtype,
):
    reference = torch.tensor([value], dtype=discrete_dtype)
    implementation = torch.tensor([value], dtype=other_dtype)
    if reverse_outputs:
        reference, implementation = implementation, reference
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=reference_only,
    )
    assert comparison["passed"] is False
    assert "Output kind mismatch at output 0" in comparison["error"]


@pytest.mark.parametrize("mismatch_index", [None, 1, 2])
def test_mixed_outputs_keep_floating_tolerance_and_exact_discrete_checks(mismatch_index):
    reference = (
        torch.ones(4, dtype=torch.float16),
        torch.full((4,), 1000, dtype=torch.int32),
        torch.ones(4, dtype=torch.bool),
    )
    implementation = [
        reference[0] + 2e-3, reference[1].clone(), reference[2].clone(),
    ]
    if mismatch_index == 1:
        implementation[1][0] += 1
    elif mismatch_index == 2:
        implementation[2][0] = False
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is (mismatch_index is None)
    if mismatch_index is None:
        assert (comparison["atol"], comparison["rtol"]) == (1e-2, 1e-2)
    else:
        assert f"output {mismatch_index}" in comparison["error"]


@pytest.mark.parametrize("expected,actual,passed", [
    (2**53 + 1, 2**53 + 1, True),
    (2**53 + 1, 2**53, False),
    (True, True, True),
    (True, False, False),
    (True, 1, False),
])
def test_python_discrete_scalars(expected, actual, passed):
    comparison = check_correctness(
        expected, actual, tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is passed


@pytest.mark.parametrize("shape", [(), (4,), (2, 3), (0, 3)])
@pytest.mark.parametrize("dtype", ["int64", "uint64", "bool"])
def test_numpy_outputs_are_compared_as_complete_arrays(shape, dtype):
    numpy = pytest.importorskip("numpy")
    reference = numpy.full(shape, True if dtype == "bool" else 2**53 + 1, dtype=dtype)
    implementation = reference.copy()
    comparison = check_correctness(
        reference, implementation, tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is True
    assert (comparison["atol"], comparison["rtol"]) == (0.0, 0.0)
    if reference.size:
        implementation.flat[-1] = False if dtype == "bool" else 2**53
        comparison = check_correctness(
            reference, implementation, tolerance_from_reference_only=True,
        )
        assert comparison["passed"] is False


@pytest.mark.parametrize("dtype", [torch.int32, torch.bool, torch.float32])
def test_empty_outputs_pass_without_reduction_errors(dtype):
    reference = torch.empty((0, 3), dtype=dtype)
    comparison = check_correctness(
        reference, reference.clone(), tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is True
    assert comparison["max_abs_error"] == 0.0


def test_numpy_shape_mismatch_is_not_hidden_by_empty_iteration():
    numpy = pytest.importorskip("numpy")
    comparison = check_correctness(
        numpy.empty((0, 3), dtype="int64"), numpy.empty((0, 4), dtype="int64"),
        tolerance_from_reference_only=True,
    )
    assert comparison["passed"] is False
    assert "Shape mismatch at output 0" in comparison["error"]
