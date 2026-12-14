"""Tolerance behavior of check_correctness (CPU tensors; torch-gated).

Extracted source/gold comparisons take the max over their output dtypes. Solution checks
use the reference output dtype alone; callers cannot supply numeric tolerances.
"""

import pytest

torch = pytest.importorskip("torch")

from swe_kernel_bench_harness.bench_utils import (
    DEFAULT_TOLERANCE, check_correctness, get_atol, get_rtol,
)


def test_fp32_nearmiss_rejected():
    # ~2e-3 error on fp32 tensors: exceeds fp32 tol (1e-4) → not correct.
    a = torch.ones(1024, dtype=torch.float32)
    b = a + 2e-3
    assert check_correctness(a, b, tolerance_from_reference_only=False)["passed"] is False


def test_fp16_nearmiss_accepted():
    # Same ~2e-3 error but fp16 tensors → 1e-2 tol → correct.
    a = torch.ones(1024, dtype=torch.float16)
    b = a + torch.full_like(a, 2e-3)
    assert check_correctness(a, b, tolerance_from_reference_only=False)["passed"] is True


def test_mixed_dtype_uses_coarser_tolerance():
    # fp32 reference vs fp16 output: per-output max → fp16 tolerance (1e-2), so a
    # ~2e-3 difference (an fp16-precision result) is not unfairly failed.
    ref = torch.ones(1024, dtype=torch.float32)
    out = (ref + 2e-3).to(torch.float16)
    assert check_correctness(ref, out, tolerance_from_reference_only=False)["passed"] is True


def test_comparison_requires_an_explicit_dtype_policy():
    reference = torch.ones(64, dtype=torch.float32)
    implementation = reference.clone()
    with pytest.raises(TypeError, match="tolerance_from_reference_only"):
        check_correctness(reference, implementation)


def test_lower_precision_solution_cannot_loosen_reference_tolerance():
    reference = torch.ones(1024, dtype=torch.float32)
    solution = (reference + 2e-3).to(torch.float16)
    comparison = check_correctness(reference, solution, tolerance_from_reference_only=True)
    assert comparison["passed"] is False
    assert (comparison["atol"], comparison["rtol"]) == (1e-4, 1e-4)


@pytest.mark.parametrize("dtype,rtol", [
    (torch.float8_e4m3fn, 0.125), (torch.float8_e5m2, 0.25),
])
def test_fp8_reference_keeps_its_precision_contract(dtype, rtol):
    reference = torch.ones(256, dtype=torch.float32).to(dtype)
    solution = torch.full((256,), 1.1, dtype=torch.float32)
    comparison = check_correctness(reference, solution, tolerance_from_reference_only=True)
    assert comparison["passed"] is True
    assert (comparison["atol"], comparison["rtol"]) == (1e-2, rtol)


def test_reference_dtype_is_applied_per_output():
    reference = (torch.ones(64, dtype=torch.float32), torch.ones(64, dtype=torch.float16))
    solution = ((reference[0] + 2e-3).to(torch.float16), reference[1].clone())
    # The second output's loose tolerance must not be used for the first output.
    comparison = check_correctness(reference, solution, tolerance_from_reference_only=True)
    assert comparison["passed"] is False
    assert comparison["rtol"] == 1e-2


def test_exact_match_passes():
    a = torch.randn(256, dtype=torch.float32)
    assert check_correctness(a, a.clone(), tolerance_from_reference_only=False)["passed"] is True
    assert check_correctness(a, a.clone(), tolerance_from_reference_only=False)["atol"] == 1e-4


def test_fp64_held_tighter_than_fp32():
    # fp64 tolerance is 1e-6: a ~1e-4 error (fine for fp32) is rejected for fp64.
    a = torch.ones(1024, dtype=torch.float64)
    b = a + 1e-4
    assert check_correctness(a, b, tolerance_from_reference_only=False)["passed"] is False
    assert check_correctness(a, a.clone(), tolerance_from_reference_only=False)["atol"] == 1e-6


def test_integer_exact_match_passes():
    a = torch.randint(0, 1000, (512,), dtype=torch.int64)
    comparison = check_correctness(a, a.clone(), tolerance_from_reference_only=False)
    assert comparison["passed"] is True
    assert (comparison["atol"], comparison["rtol"]) == (0.0, 0.0)


# --- The tolerance tables themselves --------------------------------------------------

@pytest.mark.parametrize("dtype,atol,rtol", [
    (torch.float64, 1e-6, 1e-6),
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 1e-2, 1e-2),
    (torch.bfloat16, 1e-2, 1e-2),
    (torch.float8_e4m3fn, 1e-2, 0.125),
    (torch.float8_e5m2, 1e-2, 0.25),
])
def test_tolerance_values(dtype, atol, rtol):
    """Pin every table entry. These decide whether a wrong kernel is accepted, so they
    should only ever change deliberately."""
    assert get_atol(dtype) == atol
    assert get_rtol(dtype) == rtol


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.bool, torch.uint8])
def test_discrete_dtypes_have_zero_tolerance(dtype):
    assert get_atol(dtype) == 0.0
    assert get_rtol(dtype) == 0.0


def test_unspecified_dtype_gets_the_default():
    assert get_atol(None) == DEFAULT_TOLERANCE
    assert get_rtol(None) == DEFAULT_TOLERANCE


def test_tables_are_keyed_by_dtype_not_by_name():
    """Keying by torch.dtype makes a mistyped key (torch.floast32) an AttributeError when the
    tables are built. String keys would instead miss silently and fall back to DEFAULT_TOLERANCE
    — 1e-2 vs fp32's 1e-4, i.e. 100x looser, letting a wrong kernel pass. So an object that
    merely *stringifies* like a dtype must NOT resolve.
    """
    class LooksLikeADtype:
        def __repr__(self): return "torch.float32"
        __str__ = __repr__

    assert get_atol(LooksLikeADtype()) == DEFAULT_TOLERANCE  # not 1e-4
    assert get_atol(torch.float32) == 1e-4                   # the real dtype still resolves
