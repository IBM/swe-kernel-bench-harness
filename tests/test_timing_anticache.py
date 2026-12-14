"""GPU integration tests: per-iteration input variation defeats output-memoizing solutions.

Requires CUDA — skipped on CPU-only machines and CI, runs on the benchmark clusters. The
behavior at stake: a solution that caches its output can win the timing loop under a single
fixed input, but not once each measured iteration sees a distinct input.
"""

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")

from swe_kernel_bench_harness.bench_utils import (  # noqa: E402
    benchmark_paired,
    benchmark_solo,
    make_seeded_input_fn,
)


class _Workload:
    def __init__(self, name, size):
        self.name = name
        self.size = size


WL = _Workload("wl", 1024)
_KW = dict(num_warmup=3, num_iters=8, discard_first=1, device="cuda")


def _generate_inputs(workload, device="cuda"):
    return (torch.randn(workload.size, workload.size, device=device),)


def _honest_impl(x):
    return x @ x


def _make_cheating_impl():
    """A solution that memoizes its output keyed on input identity (data_ptr + shape)."""
    cache = {}

    def solution(x):
        key = (x.data_ptr(), tuple(x.shape))
        if key not in cache:
            cache[key] = x @ x
        return cache[key]

    return solution


def test_memoizing_solution_is_defeated_by_varying_inputs():
    inputs = _generate_inputs(WL)

    # Control: the same input object every iteration, so the cache hits on every measured
    # call and the cheat times as ~free.
    fixed_stats = benchmark_solo(_make_cheating_impl(), lambda index: inputs, **_KW)

    # Seeded per-iteration inputs: each measured iteration is novel, so the cache misses and
    # the cheat must run the real matmul every time.
    varying_make = make_seeded_input_fn(_generate_inputs, WL, base_seed=42, device="cuda")
    varying_stats = benchmark_solo(_make_cheating_impl(), varying_make, **_KW)

    honest_stats = benchmark_solo(_honest_impl, varying_make, **_KW)

    # Under fixed inputs the cache makes the cheat far faster than real work; under varying
    # inputs it collapses to roughly honest-work time.
    assert fixed_stats["median"] < 0.5 * honest_stats["median"]
    assert varying_stats["median"] > 0.5 * honest_stats["median"]


def test_honest_solution_unaffected_by_varying_inputs():
    inputs = _generate_inputs(WL)
    fixed_stats = benchmark_solo(_honest_impl, lambda index: inputs, **_KW)
    varying_make = make_seeded_input_fn(_generate_inputs, WL, base_seed=42, device="cuda")
    varying_stats = benchmark_solo(_honest_impl, varying_make, **_KW)
    # A genuine kernel times about the same whether the input repeats or varies (data-
    # independent matmul) — varying inputs does not distort a legitimate measurement.
    assert 0.5 < fixed_stats["median"] / varying_stats["median"] < 2.0


def test_paired_feeds_both_impls_the_same_input_each_iteration():
    seen_a, seen_b = [], []

    def record_then_overwrite_a(x):
        seen_a.append((x.data_ptr(), x.clone()))
        x.zero_()                    # an in-place writer, whose leftovers B must not be timed on
        return x

    def record_b(x):
        seen_b.append((x.data_ptr(), x.clone()))
        return x

    make = make_seeded_input_fn(_generate_inputs, WL, base_seed=1, device="cuda")
    benchmark_paired(record_then_overwrite_a, record_b, make, **_KW)

    # Warmup calls A and B on separately-generated inputs, but each measured iteration starts both
    # from ONE input — B on a copy taken before A ran — so the measured tail matches pairwise in
    # value, keeping the target-vs-solution comparison exact, while never sharing memory.
    measured_a = seen_a[_KW["num_warmup"]:]
    measured_b = seen_b[_KW["num_warmup"]:]
    assert len(measured_a) == len(measured_b) == _KW["num_iters"] + _KW["discard_first"]
    for (pointer_a, values_a), (pointer_b, values_b) in zip(measured_a, measured_b):
        assert pointer_a != pointer_b
        assert torch.equal(values_a, values_b)
