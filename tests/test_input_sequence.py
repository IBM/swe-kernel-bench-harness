"""CPU unit tests for the per-iteration input sequencing that makes timing cache-proof.

The sequence must be deterministic in the index (so all implementations see the same input at a
given index) and distinct across indices (so an output-memoizing solution can never hit its
cache on a measured iteration). The GPU timing loops that consume make_inputs are exercised in
test_timing_anticache.py, and the comparison the sequence is checked with — including the types
that cannot be compared at all — in test_input_comparison.py, which needs no torch.

torch is not a core dependency (it lives only on the GPU clusters), so the whole module is
skipped where torch is absent. CPU torch suffices — nothing here touches a GPU.
"""

import pytest

torch = pytest.importorskip("torch")

from swe_kernel_bench_harness.bench_utils import (  # noqa: E402
    _args_equal,
    inputs_vary_across_seeds,
    make_seeded_input_fn,
)


class _Workload:
    def __init__(self, name, size):
        self.name = name
        self.size = size


WL = _Workload("wl", 8)


def _random_generate_inputs(workload, device="cpu"):
    """RNG-driven — output depends on the seed make_seeded_input_fn sets."""
    return (torch.randn(workload.size, device=device),)


def _dict_generate_inputs(workload, device="cpu"):
    return {"x": torch.randn(workload.size, device=device), "n": workload.size}


def _constant_generate_inputs(workload, device="cpu"):
    """Ignores the RNG entirely — a deterministic generator."""
    return (torch.arange(workload.size, dtype=torch.float32, device=device),)


def test_sequence_is_deterministic_for_index():
    make = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=42, device="cpu")
    assert _args_equal(make(5), make(5))
    assert _args_equal(make(0), make(0))


def test_distinct_across_indices():
    make = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=42, device="cpu")
    assert not _args_equal(make(0), make(1))
    assert not _args_equal(make(3), make(4))


def test_shared_sequence_across_impls():
    # Source-solo and target/solution loops build make_inputs independently but with the
    # same base_seed; they must agree at every index so speedup ratios stay apples-to-apples.
    make_a = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=7, device="cpu")
    make_b = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=7, device="cpu")
    assert all(_args_equal(make_a(i), make_b(i)) for i in range(5))


def test_different_base_seeds_diverge():
    make_a = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=1, device="cpu")
    make_b = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=2, device="cpu")
    assert not _args_equal(make_a(0), make_b(0))


def test_dict_inputs_supported():
    make = make_seeded_input_fn(_dict_generate_inputs, WL, base_seed=1, device="cpu")
    assert set(make(2).keys()) == {"x", "n"}
    assert _args_equal(make(2), make(2))
    assert not _args_equal(make(2), make(3))


def test_randomized_generator_reports_varying():
    make = make_seeded_input_fn(_random_generate_inputs, WL, base_seed=0, device="cpu")
    assert inputs_vary_across_seeds(make) is True


def test_deterministic_generator_is_flagged():
    # An entry whose generate_inputs ignores the seed cannot be protected from output
    # memoization at all, so the driver needs a False here to warn about it.
    make = make_seeded_input_fn(_constant_generate_inputs, WL, base_seed=0, device="cpu")
    assert inputs_vary_across_seeds(make) is False
