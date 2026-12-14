"""How the real timing primitives report a device-memory refusal.

The driver records an out-of-memory workload instead of losing the run, and it decides that by the
exception's class. These tests run ``benchmark_solo``/``benchmark_paired``/``inputs_vary_across_seeds``
themselves against a fake torch, so the class that actually arrives is under test rather than assumed
— ``tests/test_driver_dispatch.py`` stubs these primitives, and ``tests/test_timing_anticache.py``
covers them on a GPU only.
"""

from __future__ import annotations

import weakref

import pytest
from fake_torch import FakeOutOfMemoryError, make_fake_torch, refuse_memory

from swe_kernel_bench_harness import bench_utils

# Small counts: these tests assert what raises and what gets recorded, never a duration.
TIMING = dict(num_warmup=2, num_iters=2, discard_first=1)


@pytest.fixture
def fake_torch(monkeypatch):
    fake = make_fake_torch()
    monkeypatch.setattr(bench_utils, "torch", fake)
    return fake


def _make_inputs(index):
    return (index,)


def _runs(_index):
    return None


def test_a_solo_warmup_refusal_keeps_its_class(fake_torch):
    """Warmup is where a memory-limited impl is refused first, being its first allocation. Every
    guard in the driver dispatches on OutOfMemoryError, so a refusal re-raised as a plain
    RuntimeError kills the whole job instead of costing one workload its number.
    """
    with pytest.raises(FakeOutOfMemoryError):
        bench_utils.benchmark_solo(refuse_memory, _make_inputs, **TIMING)


def test_a_solo_warmup_fault_is_still_named_as_one(fake_torch):
    """The label is what a broken kernel gets, and it must not be applied to a refusal."""
    def faults(_index):
        raise RuntimeError("CUDA error: misaligned address")

    with pytest.raises(RuntimeError, match="Kernel failed during warmup") as raised:
        bench_utils.benchmark_solo(faults, _make_inputs, **TIMING)
    assert not isinstance(raised.value, FakeOutOfMemoryError)


@pytest.mark.parametrize("refusing,label", [("a", "Kernel A"), ("b", "Kernel B")])
def test_either_paired_kernel_can_be_refused_or_fault(fake_torch, refusing, label):
    """Both paired warmups are wrapped, and the paired driver attributes the result to one impl, so
    each has to answer for itself under either kind of failure.
    """
    def faults(_index):
        raise RuntimeError("CUDA error: misaligned address")

    for failing, expected in ((refuse_memory, FakeOutOfMemoryError), (faults, RuntimeError)):
        fn_a, fn_b = (failing, _runs) if refusing == "a" else (_runs, failing)
        with pytest.raises(expected) as raised:
            bench_utils.benchmark_paired(fn_a, fn_b, _make_inputs, **TIMING)
        if expected is RuntimeError:
            assert f"{label} failed during warmup" in str(raised.value)


def test_a_refusal_in_the_measured_loop_also_keeps_its_class(fake_torch):
    """The measured iterations are unwrapped and must stay so: a `except RuntimeError` wrapper here
    would catch a refusal and re-raise it as the wrong class, exactly as warmup must not.
    """
    calls = {"n": 0}

    def refuses_after_warmup(_index):
        calls["n"] += 1
        if calls["n"] > TIMING["num_warmup"]:
            raise FakeOutOfMemoryError("CUDA out of memory")

    with pytest.raises(FakeOutOfMemoryError):
        bench_utils.benchmark_solo(refuses_after_warmup, _make_inputs, **TIMING)


def test_the_probe_refuses_where_two_input_sets_do_not_fit(fake_torch):
    """The variance probe holds two input sets live to compare them, so it can be refused where the
    single set a timing iteration builds still fits. The driver has to survive that.
    """
    generated = {"n": 0}

    def generate_inputs(_workload, device):
        generated["n"] += 1
        if generated["n"] == 2:
            raise FakeOutOfMemoryError("CUDA out of memory")
        return (generated["n"],)

    make_inputs = bench_utils.make_seeded_input_fn(
        generate_inputs, object(), base_seed=0, device="cuda")
    with pytest.raises(FakeOutOfMemoryError):
        bench_utils.inputs_vary_across_seeds(make_inputs)


def test_both_loops_still_measure_when_nothing_is_refused(fake_torch):
    """The happy path through the same fakes, so a primitive broken outright cannot pass the tests
    above by raising the expected exception for the wrong reason.
    """
    solo = bench_utils.benchmark_solo(_runs, _make_inputs, track_memory=True, **TIMING)
    assert solo["num_iters"] == TIMING["num_iters"]
    assert solo["memory"]["median_peak_mb"] == 8.0

    stats_a, stats_b = bench_utils.benchmark_paired(_runs, _runs, _make_inputs, **TIMING)
    assert stats_a["num_iters"] == stats_b["num_iters"] == TIMING["num_iters"]

    counter = iter(range(10))
    varying = bench_utils.make_seeded_input_fn(
        lambda workload, device: (next(counter),), object(), base_seed=0, device="cuda")
    assert bench_utils.inputs_vary_across_seeds(varying) is True


def test_solo_releases_each_input_set_before_allocating_the_next(fake_torch):
    """An input set stays live through synchronization and peak collection, then is released."""
    class TrackedInput:
        def __init__(self, index):
            self.index = index

    input_refs = []
    generated_indices = []
    peak_collection_indices = []

    def make_inputs(index):
        assert all(input_ref() is None for input_ref in input_refs)
        generated_indices.append(index)
        tracked_input = TrackedInput(index)
        input_refs.append(weakref.ref(tracked_input))
        return (tracked_input,)

    def collect_peak(_device=None):
        live_inputs = [input_ref() for input_ref in input_refs if input_ref() is not None]
        assert len(live_inputs) == 1
        peak_collection_indices.append(live_inputs[0].index)
        return 16 * 1024 ** 2

    fake_torch.cuda.max_memory_allocated = collect_peak
    stats = bench_utils.benchmark_solo(
        _runs, make_inputs, track_memory=True, **TIMING)

    assert generated_indices == list(range(TIMING["num_warmup"] + TIMING["num_iters"] + 1))
    assert peak_collection_indices == [TIMING["num_warmup"] + 1,
                                       TIMING["num_warmup"] + 2]
    assert stats["num_iters"] == TIMING["num_iters"]
    assert stats["times"] == [1.0, 1.0]
    assert stats["memory"] == {
        "median_peak_mb": 16.0,
        "max_peak_mb": 16.0,
        "min_peak_mb": 16.0,
    }
