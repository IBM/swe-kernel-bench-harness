"""Exercise timing boundaries with independently advancing host and GPU clocks."""

from __future__ import annotations

import pytest
from fake_torch import FakeEvent, make_fake_torch

from swe_kernel_bench_harness import bench_utils


class QueuedEvent(FakeEvent):
    def __init__(self, timeline: GpuTimeline, label: str):
        super().__init__(enable_timing=True)
        self.timeline: GpuTimeline = timeline
        self.label: str = label

    def record(self) -> None:
        self.timeline.operations.append(self.label)
        self.timeline.enqueue(0.0)
        self._recorded = self.timeline.gpu_time_ms
        self.timeline.host_time_ms += 0.001


class L2Buffer:
    def __init__(self, timeline: GpuTimeline):
        self.timeline: GpuTimeline = timeline
        self.timeline.allocated_bytes += 256 * 1024 ** 2
        self.timeline.peak_bytes = max(self.timeline.peak_bytes, self.timeline.allocated_bytes)

    def fill_(self, value: int) -> None:
        self.timeline.operations.append("l2")
        self.timeline.enqueue(0.020)

    def __del__(self):
        self.timeline.allocated_bytes -= 256 * 1024 ** 2


class GpuTimeline:
    """Event markers execute when queued work reaches them, rather than when the host records them."""

    def __init__(self):
        self.host_time_ms: float = 0.0
        self.gpu_time_ms: float = 0.0
        self.allocated_bytes: int = 0
        self.peak_bytes: int = 0
        self.event_count: int = 0
        self.operations: list[str] = []
        self.delay_cycles: list[int] = []

    def enqueue(self, duration_ms: float) -> None:
        self.gpu_time_ms = max(self.gpu_time_ms, self.host_time_ms) + duration_ms

    def synchronize(self) -> None:
        self.operations.append("sync")
        self.host_time_ms = max(self.host_time_ms, self.gpu_time_ms)

    def delay(self, cycles: int) -> None:
        self.operations.append("delay")
        self.delay_cycles.append(cycles)
        self.enqueue(cycles / 2_000_000)

    def event(self, enable_timing: bool) -> QueuedEvent:
        label = "start" if self.event_count % 2 == 0 else "end"
        self.event_count += 1
        return QueuedEvent(self, label)

    def empty(self, shape, *, dtype, device) -> L2Buffer:
        return L2Buffer(self)

    def reset_peak_memory_stats(self, device: str) -> None:
        self.operations.append("reset")
        self.peak_bytes = self.allocated_bytes

    def make_inputs(self, index: int) -> tuple[int]:
        self.operations.append("input")
        self.enqueue(0.040)
        self.host_time_ms += 0.010
        return (index,)

    def kernel(self, name: str, *, duration_ms: float, host_dispatch_ms: float, peak_mb: int):
        def run(index: int) -> None:
            self.operations.append(f"kernel:{name}")
            self.host_time_ms += host_dispatch_ms
            self.enqueue(duration_ms)
            self.peak_bytes = max(self.peak_bytes, self.allocated_bytes + peak_mb * 1024 ** 2)

        return run


@pytest.fixture
def timeline(monkeypatch) -> GpuTimeline:
    timeline = GpuTimeline()
    fake = make_fake_torch()
    fake.empty = timeline.empty
    fake.cuda.Event = timeline.event
    fake.cuda._sleep = timeline.delay
    fake.cuda.synchronize = timeline.synchronize
    fake.cuda.empty_cache = lambda: timeline.operations.append("empty_cache")
    fake.cuda.reset_peak_memory_stats = timeline.reset_peak_memory_stats
    fake.cuda.memory_allocated = lambda device: timeline.allocated_bytes
    fake.cuda.max_memory_allocated = lambda device: timeline.peak_bytes
    monkeypatch.setattr(bench_utils, "torch", fake)
    return timeline


def assert_timing_order(timeline: GpuTimeline, *, measured_calls: int, warmup_calls: int) -> None:
    warmup_operations = timeline.operations[:timeline.operations.index("empty_cache")]
    assert "delay" not in warmup_operations
    assert sum(operation.startswith("kernel:") for operation in warmup_operations) == warmup_calls
    assert len(timeline.delay_cycles) == measured_calls
    assert all(cycles > 0 for cycles in timeline.delay_cycles)
    for operation_index, operation in enumerate(timeline.operations):
        if operation == "start":
            assert timeline.operations[operation_index - 4:operation_index] == [
                "sync", "delay", "l2", "reset",
            ]
            assert timeline.operations[operation_index + 1].startswith("kernel:")
            assert timeline.operations[operation_index + 2:operation_index + 4] == ["end", "sync"]


@pytest.mark.parametrize("host_dispatch_ms", [0.0, 0.080])
def test_solo_excludes_preparation_and_host_dispatch_waiting(timeline, host_dispatch_ms):
    kernel = timeline.kernel("solo", duration_ms=0.005, host_dispatch_ms=host_dispatch_ms, peak_mb=8)
    stats = bench_utils.benchmark_solo(
        kernel, timeline.make_inputs, num_warmup=2, num_iters=2, discard_first=1,
        track_memory=True,
    )

    assert stats["times"] == pytest.approx([0.005, 0.005])
    assert stats["memory"] == {"median_peak_mb": 8.0, "max_peak_mb": 8.0, "min_peak_mb": 8.0}
    assert_timing_order(timeline, measured_calls=3, warmup_calls=2)


def test_each_paired_participant_gets_independent_launch_headroom(timeline):
    gold = timeline.kernel("gold", duration_ms=0.005, host_dispatch_ms=0.080, peak_mb=8)
    solution = timeline.kernel("solution", duration_ms=0.009, host_dispatch_ms=0.080, peak_mb=16)
    gold_stats, solution_stats = bench_utils.benchmark_paired(
        gold, solution, timeline.make_inputs, num_warmup=2, num_iters=2, discard_first=1,
    )

    assert gold_stats["times"] == pytest.approx([0.005, 0.005])
    assert solution_stats["times"] == pytest.approx([0.009, 0.009])
    assert gold_stats["memory"]["max_peak_mb"] == 8.0
    assert solution_stats["memory"]["max_peak_mb"] == 16.0
    assert_timing_order(timeline, measured_calls=6, warmup_calls=4)


def test_without_headroom_the_model_exposes_host_dispatch_waiting(timeline, monkeypatch):
    monkeypatch.setattr(bench_utils, "_prepare_timing", bench_utils._clear_l2_cache)
    kernel = timeline.kernel("solo", duration_ms=0.005, host_dispatch_ms=0.080, peak_mb=8)
    stats = bench_utils.benchmark_solo(
        kernel, timeline.make_inputs, num_warmup=0, num_iters=2, discard_first=0,
    )

    assert stats["median"] > 0.040


def test_gpu_dependent_host_work_remains_inside_the_timed_interval(timeline):
    first_kernel = timeline.kernel("first", duration_ms=0.005, host_dispatch_ms=0.0, peak_mb=8)
    final_kernel = timeline.kernel("final", duration_ms=0.007, host_dispatch_ms=0.040, peak_mb=8)

    def synchronized_call(index: int) -> None:
        first_kernel(index)
        timeline.synchronize()
        final_kernel(index)

    stats = bench_utils.benchmark_solo(
        synchronized_call, timeline.make_inputs, num_warmup=1, num_iters=2, discard_first=0,
    )

    assert stats["times"] == pytest.approx([0.052, 0.052])
