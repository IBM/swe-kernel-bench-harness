"""CPU layout checking preserves saved results and loads only the selected task."""

import json
import sys

from swe_kernel_bench_harness.cli import HarnessCli
from swe_kernel_bench_harness.gpu_runner import BenchmarkJob, LocalCpuRunner
from swe_kernel_bench_harness.benchmark_result import load_result
from cpu_task_fixtures import cpu_task as cpu_task


def test_cpu_runner_checks_original_outputs_without_importing_gpu_references(cpu_task, tmp_path):
    solution_file = cpu_task.id.impl_file("solution", "oneshot__model__h100")
    result_path = LocalCpuRunner().run(BenchmarkJob(
        cpu_task, "solution", tmp_path / "results", "direct",
        solution_file=solution_file, workload_names=["small"],
    ))
    result = json.loads(result_path.read_text())
    assert result["device"] == "cpu"
    row, = result["benchmarks"]
    assert row["compiles"] is True
    assert row["solution_passed"] is False
    assert row["target_passed"] is None
    assert row["source_outcome"] == row["target_outcome"] == "not_attempted"
    assert "requires contiguous" in row["solution_error"]
    assert row["n_correctness_trials"] == 1
    assert "target_ms" not in row and "solution_ms" not in row
    assert result["environment"]["validation"] == "output_layouts_only"


def test_cpu_unknown_workload_does_not_change_saved_result(cpu_task, tmp_path, monkeypatch):
    result_file = cpu_task.id.result_file("solution", "oneshot__model__h100")
    original = result_file.read_bytes()
    monkeypatch.setattr(sys, "argv", [
        "skb", "check-layouts", "--tasks", str(tmp_path / "tasks"),
        "--task", str(cpu_task.id), "--variant", "oneshot__model__h100",
        "--results-dir", str(tmp_path / "results"), "--workload", "misspelled", "--record-failures",
    ])
    assert HarnessCli.main() == 1
    assert result_file.read_bytes() == original


def test_cpu_recheck_ignores_incomplete_sibling_tasks(cpu_task, tmp_path, monkeypatch):
    sibling = tmp_path / "tasks/owner_repo/43/e0"
    sibling.mkdir(parents=True)
    (sibling / "__init__.py").touch()
    monkeypatch.setattr(sys, "argv", [
        "skb", "check-layouts", "--tasks", str(tmp_path / "tasks"),
        "--task", str(cpu_task.id), "--variant", "oneshot__model__h100",
        "--results-dir", str(tmp_path / "results"), "--workload", "small",
    ])
    assert HarnessCli.main() == 1
    assert load_result(tmp_path / "results/results.json").latest().workloads[0].solution_passed is False
