"""A torch stand-in complete enough to run the REAL timing primitives off-cluster.

``bench_utils`` and ``driver_utils`` both import torch optionally, so monkeypatching this onto them
runs ``benchmark_solo``/``benchmark_paired``/``inputs_vary_across_seeds`` themselves rather than
stubs of them — which is the only way a memory refusal raised inside one of those loops is
observable off a GPU.

Timings come from a logical clock, so they are deterministic and meaningless: these fakes are for
control flow (what raises, what gets recorded), never for measurement.
"""

from __future__ import annotations

import types


class FakeOutOfMemoryError(RuntimeError):
    """Stands in for torch.cuda.OutOfMemoryError.

    A RuntimeError subclass, as the real one is: an ``except RuntimeError`` wrapper catches it, so a
    test asserting that a refusal keeps its class is testing something the base type cannot.
    """


class FakeEvent:
    """A CUDA event pair reading a shared tick counter, so each timed iteration measures 1 ms."""

    _ticks = 0

    def __init__(self, enable_timing: bool = False):
        self._recorded: float | None = None

    def record(self) -> None:
        FakeEvent._ticks += 1
        self._recorded = float(FakeEvent._ticks)

    def elapsed_time(self, end: "FakeEvent") -> float:
        return end._recorded - self._recorded


class FakeTensor:
    """Only needs to exist: ``_args_equal`` isinstance-checks torch.Tensor before reaching the
    scalar comparison the fake inputs actually use."""


class FakeTorch(types.SimpleNamespace):
    Tensor = FakeTensor
    int64 = "int64"

    class _NoGrad:
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    def no_grad(self): return self._NoGrad()
    def manual_seed(self, _seed): return None
    def randint(self, _lo, _hi, _shape): return types.SimpleNamespace(item=lambda: 12345)

    def empty(self, _shape, dtype=None, device=None):
        """``_clear_l2_cache``'s 256 MB buffer — the one allocation the timing loop makes itself."""
        return types.SimpleNamespace(fill_=lambda _value: None)


def make_fake_torch() -> FakeTorch:
    fake = FakeTorch()
    fake.cuda = types.SimpleNamespace(
        synchronize=lambda: None,
        _sleep=lambda _cycles: None,
        # True, so `_free_cuda_cache` reaches `empty_cache` under test: the allocator reclaim
        # between a refused paired loop and its per-impl solo retries is what lets the retries fit,
        # and gated on a False here it would never run for a test to pin.
        is_available=lambda: True,
        empty_cache=lambda: None,
        reset_peak_memory_stats=lambda _device=None: None,
        memory_allocated=lambda _device=None: 0,
        max_memory_allocated=lambda _device=None: 8 * 1024 ** 2,
        Event=FakeEvent,
        OutOfMemoryError=FakeOutOfMemoryError,
    )
    return fake


def refuse_memory(*_args, **_kwargs):
    """A callable that is refused device memory, whatever it is called with."""
    raise FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")


PASSING_CHECK = {"passed": True, "max_abs_error": 0.0, "mean_abs_error": 0.0,
                 "atol": 1e-4, "rtol": 1e-4}


def stub_driver_torch(monkeypatch):
    """Point both driver modules at the fake torch and stub the three calls it cannot serve.

    ``check_correctness`` compares real tensors, and the GPU name and environment probe read a real
    device; everything else in ``driver_utils``/``bench_utils`` runs against the fake as written.
    """
    from swe_kernel_bench_harness import bench_utils, driver_utils

    fake = make_fake_torch()
    monkeypatch.setattr(driver_utils, "torch", fake)
    monkeypatch.setattr(bench_utils, "torch", fake)
    monkeypatch.setattr(driver_utils, "ensure_cuda", lambda: "STUB-GPU")
    monkeypatch.setattr(driver_utils, "collect_environment", lambda: {"python": "3.11.9"})
    monkeypatch.setattr(driver_utils, "check_correctness",
                        lambda reference_out, impl_out, **kwargs: dict(PASSING_CHECK))
    return fake
