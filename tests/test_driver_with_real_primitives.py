"""Driver runs whose timing primitives are the real ones.

``tests/test_driver_dispatch.py`` stubs ``benchmark_solo``/``benchmark_paired``/
``_time_source_baselines``/``inputs_vary_across_seeds`` to isolate dispatch, which also means a
memory refusal raised *inside* one of them is never seen there. These runs keep all four real
against a fake torch (``tests/fake_torch.py``), so a refusal travels the path it travels on the
cluster: raised by an impl, caught by whichever guard is meant to hold it, recorded on the row.

Counts are minimal because the assertions are about what is recorded, and each impl here counts its
own calls to distinguish a correctness trial from a timing iteration.
"""

from __future__ import annotations

import types
import weakref

import pytest
from fake_torch import FakeOutOfMemoryError, refuse_memory, stub_driver_torch

from swe_kernel_bench_harness import driver_utils as du
from swe_kernel_bench_harness.node_driver_wrapper import BenchmarkConfig

# One correctness trial, then a warmup and two measured iterations: enough that "refuses after the
# correctness trial" and "refuses on the second input set" are expressible as call counts.
COUNTS = dict(n_correctness=1, num_warmup=1, num_iters=2, discard_first=1)


@pytest.fixture
def captured(monkeypatch):
    """Fake torch, real primitives, and the write_results call captured instead of written."""
    stub_driver_torch(monkeypatch)
    calls = {}

    def fake_write(path, entry_name, device_name, results, all_correct, environment=None):
        calls.update(results=results, all_correct=all_correct)
    monkeypatch.setattr(du, "write_results", fake_write)
    return calls


def _run(tmp_path, impl="target", *, load_impl, generate_inputs=None, n_workloads=1,
         n_correctness=None):
    workloads = [types.SimpleNamespace(name=f"w{i}") for i in range(n_workloads)]
    counts = dict(COUNTS)
    if n_correctness is not None:
        counts["n_correctness"] = n_correctness
    config = BenchmarkConfig(entry_name="owner_repo/123_0", impl=impl, quick=True,
                             results_dir=str(tmp_path), source_baseline="compile_default", **counts)
    du.run_benchmark(
        config=config, entry_dir=tmp_path,
        load_impl=load_impl, workloads=workloads, quick_workloads=workloads,
        generate_inputs=generate_inputs or (lambda workload, device: (workload.name,)),
    )


def _runs_then_refuses(after_calls: int):
    """An impl that succeeds for its first ``after_calls`` calls and is then refused memory.

    With ``after_calls`` set to the correctness trial count, the impl verifies and is refused in the
    timing loop — the case where its first allocation as a *timed* function is its largest.
    """
    calls = {"n": 0}

    def impl(*_args, **_kwargs):
        calls["n"] += 1
        if calls["n"] > after_calls:
            raise FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return None
    return impl


def _load(**impls):
    """A load_impl over the named impls, defaulting any that is not given to a no-op."""
    return lambda name: impls.get(name, lambda *a, **k: None)


def test_a_target_refused_in_its_timing_warmup_keeps_the_verified_row(tmp_path, captured):
    """The refusal is raised by the real warmup loop, which is the impl's first timed allocation.

    It has to arrive at the driver as an OutOfMemoryError to be recorded, and the run has to survive:
    the workload verified, so its correctness verdict stands even though no measurement does.
    """
    _run(tmp_path, load_impl=_load(target=_runs_then_refuses(COUNTS["n_correctness"])))

    row, = captured["results"]
    assert row["correct"] is True
    assert row["target_outcome"] == du.OUTCOME_OOM
    assert "out of memory" in row["target_error"]
    assert row["target_ms"] is None
    assert captured["all_correct"] is True


def test_a_target_that_faults_in_its_timing_warmup_still_fails_the_run(tmp_path, captured):
    """The counterpart: warmup wraps a fault in a named RuntimeError, and no guard catches that, so
    it stays fatal. Pinned because the refusal above is recorded by *not* being wrapped that way."""
    def faults_when_timed(*_args, **_kwargs):
        if faults_when_timed.calls:
            raise RuntimeError("CUDA error: misaligned address")
        faults_when_timed.calls = 1
    faults_when_timed.calls = 0

    with pytest.raises(RuntimeError, match="Kernel failed during warmup"):
        _run(tmp_path, load_impl=_load(target=faults_when_timed))


def test_a_refused_variance_probe_costs_the_workload_nothing(tmp_path, captured, capsys):
    """The probe holds two input sets live to compare them, so it is the largest allocation on a
    verified workload — larger than the single set any timing iteration builds. Being refused there
    leaves variation unknown and must preserve both the diagnostic and usable measurements."""
    generated = {"n": 0}
    probe_second_set = COUNTS["n_correctness"] + 2

    def generate_inputs(workload, device):
        generated["n"] += 1
        if generated["n"] == probe_second_set:
            raise FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return (workload.name,)

    _run(tmp_path, load_impl=_load(), generate_inputs=generate_inputs)

    row, = captured["results"]
    assert row["correct"] is True
    assert row["target_ms"] is not None
    assert row["inputs_uncomparable"] is True
    assert "out of memory" in row["inputs_variance_check_error"]
    assert "inputs_deterministic" not in row
    assert generated["n"] > probe_second_set     # generation resumed after the refusal
    output = capsys.readouterr().out
    assert "input variance unprobed" in output
    assert "generate_inputs is deterministic" not in output


@pytest.mark.parametrize("solution_fits_alone", [True, False])
def test_a_refused_paired_loop_is_retimed_per_impl(tmp_path, captured, monkeypatch,
                                                   solution_fits_alone):
    """A paired refusal names no impl, so each is retimed alone — and the retry usually succeeds,
    the paired peak being about the larger of the two plus the inputs rather than their sum.

    Only ``benchmark_paired`` is stubbed here: the retry path under test is ``benchmark_solo``, and
    what it does with a refusal is exactly what must not be stubbed away.
    """
    monkeypatch.setattr(du, "benchmark_paired", lambda *a, **k: (_ for _ in ()).throw(
        FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 40.00 GiB")))

    solution = (lambda *a, **k: None) if solution_fits_alone \
        else _runs_then_refuses(COUNTS["n_correctness"])
    _run(tmp_path, "solution", load_impl=_load(solution=solution))

    row, = captured["results"]
    assert row["target_outcome"] == du.OUTCOME_RAN
    assert row["target_ms"] is not None
    if solution_fits_alone:
        assert row["solution_outcome"] == du.OUTCOME_RAN
        assert row["solution_ms"] is not None
    else:
        # The point of retiming: the refusal is attributed to the one impl that made it.
        assert row["solution_outcome"] == du.OUTCOME_OOM
        assert "out of memory" in row["solution_error"]
        assert row["solution_ms"] is None


def test_a_truncated_sweep_does_not_certify_a_pass(tmp_path, captured):
    """The reference runs out of memory partway through the sweep, after the impl has agreed on the
    trials that did run. A clean run of trials is not a clean sweep: the unjudged trials are not
    evidence, so the verdict is `None`, not a pass. This is the path that would otherwise hand the
    gate a speedup for a workload nothing fully verified.
    """
    # Two correctness trials; the source (the reference) verifies trial 1 and is refused on trial 2.
    _run(tmp_path, n_correctness=2,
         load_impl=_load(source=_runs_then_refuses(1), target=lambda *a, **k: None))

    row, = captured["results"]
    assert row["correct"] is None                 # not True — the sweep never finished
    assert row["n_correctness_trials"] == 1        # only the trial that ran before the refusal
    assert row["source_outcome"] == du.OUTCOME_OOM
    assert row["target_ms"] is None                # incomplete verification earns no timing


@pytest.mark.parametrize("refusing", ["target", "solution"])
def test_timing_oom_of_inferred_gold_or_solution_retains_the_correctness_verdict(
        tmp_path, captured, monkeypatch, refusing):
    """Participant verdicts survive timing OOM; a solution OOM fails the workload."""
    monkeypatch.setattr(du, "benchmark_paired", lambda *args, **kwargs: (_ for _ in ()).throw(
        FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 40.00 GiB")))
    workload_calls = {}

    def refused_impl(workload_name):
        workload_calls[workload_name] = workload_calls.get(workload_name, 0) + 1
        # Gold runs once as a probe and once as the solution's oracle; the solution runs once.
        correctness_calls = 2 if refusing == "target" else 1
        if workload_name == "w0" and workload_calls[workload_name] > correctness_calls:
            refuse_memory()

    def source_impl(workload_name):
        if workload_name == "w0":
            refuse_memory()

    _run(tmp_path, "solution", n_workloads=2,
         load_impl=_load(source=source_impl, **{refusing: refused_impl}))

    row = captured["results"][0]
    assert row["source_outcome"] == du.OUTCOME_OOM
    assert row["solution_oracle"] == "target"
    assert row["target_passed"] is True and row["solution_passed"] is True
    assert row["target_correctness_basis"] == "source_comparable_workloads"
    assert row["correct"] is (refusing != "solution")
    if refusing == "solution":
        assert row["target_outcome"] == du.OUTCOME_RAN
        assert row["target_ms"] is not None
        assert row["solution_outcome"] == du.OUTCOME_OOM
        assert "out of memory" in row["solution_error"]
        assert row["solution_ms"] is None
    else:
        assert row["target_outcome"] == du.OUTCOME_OOM
        assert row["target_ms"] is None
        assert row["solution_outcome"] == du.OUTCOME_RAN
        assert row["solution_ms"] is not None


def test_a_gold_mismatch_before_source_oom_does_not_judge_the_solution(
        tmp_path, captured, monkeypatch):
    """A source-comparable gold failure cannot be excused by a subsequent source OOM."""
    def source(*_args, **_kwargs):
        source.calls += 1
        if source.calls > 1:
            raise FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return "SRC"
    source.calls = 0

    def check_correctness(reference_out, impl_out, **kwargs):
        passed = reference_out == impl_out
        return {"passed": passed, "max_abs_error": 0.0 if passed else 1.0,
                "mean_abs_error": 0.0 if passed else 1.0, "atol": 1e-4, "rtol": 1e-4}
    monkeypatch.setattr(du, "check_correctness", check_correctness)

    solution_calls = []

    def solution(*args):
        solution_calls.append(args)
        return "TGT"

    _run(tmp_path, "solution", n_correctness=2,
         load_impl=_load(source=source, target=lambda *a, **k: "TGT",
                         solution=solution))

    row, = captured["results"]
    assert row["source_outcome"] == du.OUTCOME_OOM
    assert row["target_passed"] is False
    assert row["solution_passed"] is None
    assert row["solution_oracle"] == "target"
    assert row["solution_outcome"] == du.OUTCOME_NOT_ATTEMPTED
    assert solution_calls == []
    assert captured["all_correct"] is False


def test_a_non_oom_exception_in_the_variance_probe_still_propagates(tmp_path, captured):
    """The probe's guard catches an allocator refusal and moves on, but only that. A real bug in an
    entry's generate_inputs — a TypeError, not an OOM — must not be swallowed as "variance
    unprobed" and the workload then benchmarked on a broken generator; it stays fatal.
    """
    generated = {"n": 0}

    def generate_inputs(workload, device):
        generated["n"] += 1
        if generated["n"] == COUNTS["n_correctness"] + 1:   # the probe's first call, after the trial
            raise TypeError("generate_inputs bug: not an allocator refusal")
        return (workload.name,)

    with pytest.raises(TypeError, match="generate_inputs bug"):
        _run(tmp_path, load_impl=_load(), generate_inputs=generate_inputs)


def test_the_measurement_guard_frees_the_allocator_whether_or_not_it_refused(monkeypatch):
    """`_time_catching_oom` frees the caching allocator in a `finally`, so a refused paired attempt
    leaves no reserved fragments to make the per-impl solo retries refuse too. The fake models no
    memory, so this pins the reclaim by asserting `empty_cache` fires — which it can only do with
    the fake's `is_available` returning True.
    """
    fake = stub_driver_torch(monkeypatch)
    freed = {"n": 0}
    monkeypatch.setattr(fake.cuda, "empty_cache", lambda: freed.__setitem__("n", freed["n"] + 1))
    workload = types.SimpleNamespace(name="w0")

    result, message = du._time_catching_oom(workload, lambda: "measured")
    assert (result, message) == ("measured", None)
    assert freed["n"] == 1                          # freed after a successful measurement

    result, message = du._time_catching_oom(workload, refuse_memory)
    assert result is None and "out of memory" in message
    assert freed["n"] == 2                          # and after a refusal, before any retry


def test_the_variance_probe_frees_the_allocator_whether_or_not_it_refused(monkeypatch):
    """`_build_make_inputs` reclaims the probe's input sets in a `finally`, so the free runs after
    a refusal's exception object — whose traceback would otherwise pin those sets alive — has gone
    out of scope, and on the success path too, before the timing loop begins. The traceback-pinning
    hazard itself is GPU-only, but the `finally` that avoids it is pinned here: moving the free back
    inside the `except` drops the success-path call this asserts.
    """
    fake = stub_driver_torch(monkeypatch)
    freed = {"n": 0}
    monkeypatch.setattr(fake.cuda, "empty_cache", lambda: freed.__setitem__("n", freed["n"] + 1))
    workload = types.SimpleNamespace(name="w0")
    config = types.SimpleNamespace(seed=0, device="cuda")

    du._build_make_inputs(workload, lambda workload, device: (workload.name,), config)
    assert freed["n"] == 1                          # freed after a probe that ran

    du._build_make_inputs(workload, refuse_memory, config)   # refused, not propagated
    assert freed["n"] == 2                          # and after one that was refused


@pytest.mark.parametrize("oom_stage", ["generation", "comparison"])
def test_variance_probe_inputs_are_released_before_allocator_reclaim(monkeypatch, oom_stage):
    """The real probe's inputs must be released before empty_cache, including on either OOM path."""
    fake_torch = stub_driver_torch(monkeypatch)
    input_references = []
    generated_input_count = 0
    allocator_reclaimed = False

    class ProbeAllocation:
        def __eq__(self, other):
            raise FakeOutOfMemoryError("CUDA out of memory while comparing probe inputs")

    def generate_inputs(_workload, device):
        nonlocal generated_input_count
        generated_input_count += 1
        if oom_stage == "generation" and generated_input_count == 2:
            raise FakeOutOfMemoryError("CUDA out of memory while generating second probe input")
        allocation = ProbeAllocation()
        input_references.append(weakref.ref(allocation))
        return (allocation,)

    def reclaim_allocator():
        nonlocal allocator_reclaimed
        assert input_references
        assert all(input_reference() is None for input_reference in input_references)
        allocator_reclaimed = True

    monkeypatch.setattr(fake_torch.cuda, "empty_cache", reclaim_allocator)
    workload = types.SimpleNamespace(name="w0")
    config = types.SimpleNamespace(seed=0, device="cuda")

    make_inputs, varies, inputs_variance_check_error = du._build_make_inputs(
        workload, generate_inputs, config)

    assert callable(make_inputs)
    assert varies is None
    assert "out of memory" in inputs_variance_check_error
    assert allocator_reclaimed is True
