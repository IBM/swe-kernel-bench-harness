"""Public commands time explicit task files and report their saved measurements."""

import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest
import yaml

from swe_kernel_bench import Task
from swe_kernel_bench_harness.benchmark_result import EvaluationRecorder
from swe_kernel_bench_harness.cli import HarnessCli
from swe_kernel_bench_harness.gpu_runner import BenchmarkJob, GpuJobRunner, LocalGpuRunner
from swe_kernel_bench_harness import gpu_runner as gpu_runner
from swe_kernel_bench_harness.harness_config import SOURCE_BASELINE

from test_gpu_runner import cpu_driver as cpu_driver, task as task


@pytest.fixture(autouse=True)
def no_cluster_configuration(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(gpu_runner, "entry_points", lambda **kwargs: ())


@pytest.fixture
def saved_result() -> EvaluationRecorder:
    return EvaluationRecorder("owner_repo/42/e0", "solution", [{
        "status": "success",
        "metadata": {
            "gpu": "NVIDIA H100", "source_type": "pytorch",
            "source_baseline": "compile_default",
        },
        "workloads": [{
            "workload": "small", "source_baseline_ms": {"direct": 8, "compile_default": 4},
            "target_ms": 2, "solution_ms": 2,
            "target_passed": True, "solution_passed": True, "passed": True,
        }],
    }])


@pytest.mark.parametrize("command,implementation,quick", [
    ("time-solution", "solution", True), ("time-gold", "target", False),
])
def test_time_commands_save_results_from_explicit_task(
    task: Task, saved_result: EvaluationRecorder, tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
    command: str, implementation: str, quick: bool,
):
    solution_file = tmp_path / "submitted_kernel.py"
    solution_file.write_text("def solution_impl(value):\n    return value + 10\n")
    # Internal repositories also hold entries whose extraction has not finished.
    pending_entry = tmp_path / "released_tasks" / "owner_repo/43/e0"
    pending_entry.mkdir(parents=True)
    (pending_entry / "__init__.py").write_text("")
    jobs: list[BenchmarkJob] = []

    def write_driver_results(runner: LocalGpuRunner, job: BenchmarkJob) -> Path:
        jobs.append(job)
        job.results_dir.mkdir(parents=True)
        results_file = job.results_dir / "results.json"
        results_file.write_text(json.dumps({
            "entry_name": str(job.task.id), "status": "success",
            "device": "NVIDIA H100", "infra_fingerprint": "driver-fingerprint",
            "benchmarks": saved_result.runs[0]["workloads"],
        }))
        return results_file

    monkeypatch.setattr(LocalGpuRunner, "run", write_driver_results)
    arguments = [
        "skb", command, "--tasks", str(tmp_path / "released_tasks"), "--task", str(task.id),
        "--results-dir", str(tmp_path / "results"),
    ]
    if implementation == "solution":
        arguments.extend(["--solution", str(solution_file)])
    if quick:
        arguments.append("--quick")
    monkeypatch.setattr(sys, "argv", arguments)

    assert HarnessCli.main() == 0

    job, = jobs
    assert job.task.source_file == task.source_file
    assert job.impl == implementation
    assert job.quick is quick
    assert job.source_baseline == SOURCE_BASELINE
    assert job.solution_file == (solution_file if implementation == "solution" else None)
    result_file = tmp_path / "results" / "results.json"
    result = EvaluationRecorder.load(result_file)
    assert result.entry == str(task.id)
    assert result.impl == implementation
    run, = result.runs
    assert run["status"] == "success"
    assert run["infra_fingerprint"] == "driver-fingerprint"
    assert run["metadata"]["gpu"] == "NVIDIA H100"
    assert run["metadata"]["source_type"] == "pytorch"
    assert run["metadata"]["source_baseline"] == SOURCE_BASELINE
    assert f"Results: {result_file}" in capsys.readouterr().out


def test_time_then_report_uses_real_staged_subprocess(
    task: Task, cpu_driver: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    solution_file = tmp_path / "submitted_kernel.py"
    solution_file.write_text(
        "from helper import add_ten\ndef solution_impl(value):\n    return add_ten(value)\n",
    )
    result_file = tmp_path / "results" / "results.json"
    monkeypatch.setattr(sys, "argv", [
        "skb", "time-solution", "--tasks", str(tmp_path / "released_tasks"),
        "--task", str(task.id), "--solution", str(solution_file),
        "--results-dir", str(result_file.parent), "--quick",
    ])

    assert HarnessCli.main() == 0
    result = EvaluationRecorder.load(result_file)
    assert result.runs[0]["workloads"][0]["solution_value"] == 14
    assert len(result.runs[0]["workloads"]) == 1
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0
    output = capsys.readouterr().out
    assert f"Task: {task.id}" in output
    assert "Implementation: solution" in output
    assert "Workloads: 1" in output


def test_time_uses_the_selected_runner(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    jobs: list[BenchmarkJob] = []

    class SelectedRunner(GpuJobRunner):
        def run(self, job: BenchmarkJob) -> Path:
            jobs.append(job)
            job.results_dir.mkdir()
            result_file = job.results_dir / "results.json"
            result_file.write_text(json.dumps({
                "entry_name": str(job.task.id), "status": "success", "benchmarks": [],
            }))
            return result_file

    monkeypatch.setattr(GpuJobRunner, "create", staticmethod(SelectedRunner))
    monkeypatch.setattr(
        LocalGpuRunner, "run", lambda *arguments: pytest.fail("CLI bypassed the selected runner"),
    )
    monkeypatch.setattr(sys, "argv", [
        "skb", "time-gold", "--tasks", str(tmp_path / "released_tasks"),
        "--task", str(task.id), "--results-dir", str(tmp_path / "results"),
    ])

    assert HarnessCli.main() == 0
    job, = jobs
    assert job.task.id == task.id
    assert job.task.source_file == task.source_file


def test_time_does_not_fall_back_when_the_selected_runner_fails(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
):
    class UnavailableRunner(GpuJobRunner):
        def run(self, job: BenchmarkJob) -> Path:
            raise RuntimeError("Configured cluster is unavailable")

    monkeypatch.setattr(GpuJobRunner, "create", staticmethod(UnavailableRunner))
    monkeypatch.setattr(
        LocalGpuRunner, "run", lambda *arguments: pytest.fail("Configured runner failure used local GPU"),
    )
    monkeypatch.setattr(sys, "argv", [
        "skb", "time-gold", "--tasks", str(tmp_path / "released_tasks"),
        "--task", str(task.id), "--results-dir", str(tmp_path / "results"),
    ])

    with pytest.raises(SystemExit) as error_info:
        HarnessCli.main()

    assert error_info.value.code == 1
    assert "Configured cluster is unavailable" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("solution_correct,correct_label,reproduced_label", [
    (True, "yes", "yes"), (False, "no", "no"), (None, "unverified", "no"),
])
def test_report_preserves_correctness_and_reproduction_policy(
    saved_result: EvaluationRecorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture, solution_correct: bool | None,
    correct_label: str, reproduced_label: str,
):
    saved_result.runs[0]["workloads"][0]["solution_passed"] = solution_correct
    result_file = tmp_path / "results.json"
    saved_result.save(result_file)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0

    output = capsys.readouterr().out
    assert "Task: owner_repo/42/e0" in output
    assert "Implementation: solution" in output
    assert "Status: success" in output
    assert "GPU: NVIDIA H100" in output
    assert "Workloads: 1" in output
    assert f"Correct: {correct_label}" in output
    assert f"Gold reproduced: {reproduced_label}" in output
    if solution_correct is True:
        assert re.search(r"Speedup vs source: 2(?:\.0+)?x", output)
        assert re.search(r"Speedup vs gold: 1(?:\.0+)?x", output)
    else:
        assert "Speedup vs source: unavailable" in output
        assert "Speedup vs gold: unavailable" in output


def save_excluded_result(saved_result: EvaluationRecorder, results_directory: Path) -> Path:
    results_directory.mkdir(parents=True, exist_ok=True)
    solution_file = results_directory / "solution.py"
    solution_file.write_text("def solution_impl(value):\n    return value\n")
    (results_directory / "meta.yaml").write_text(yaml.safe_dump({"timing_exclusion": {
        "reason": "private_stream",
        "solution_sha256": hashlib.sha256(solution_file.read_bytes()).hexdigest(),
    }}))
    result_file = results_directory / "result.json"
    saved_result.save(result_file)
    return result_file


@pytest.mark.parametrize("result_directory", ["solutions/example", "exported-example"])
def test_report_preserves_adjacent_timing_exclusion_in_any_directory(
    saved_result: EvaluationRecorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture, result_directory: str,
):
    result_file = save_excluded_result(saved_result, tmp_path / result_directory)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0

    output = capsys.readouterr().out
    assert "Correct: yes" in output
    assert "Speedup vs source: unavailable" in output
    assert "Speedup vs gold: unavailable" in output
    assert "Gold reproduced: unavailable" in output
    assert "Timing excluded: private_stream" in output


@pytest.mark.parametrize("solution_contents", [None, "def solution_impl(value):\n    return value + 1\n"])
def test_report_rejects_exclusion_without_the_matching_solution(
    saved_result: EvaluationRecorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture, solution_contents: str | None,
):
    result_file = save_excluded_result(saved_result, tmp_path)
    solution_file = tmp_path / "solution.py"
    if solution_contents is None:
        solution_file.unlink()
    else:
        solution_file.write_text(solution_contents)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    with pytest.raises(SystemExit) as exit_info:
        HarnessCli.main()

    assert exit_info.value.code == 1
    assert "Timing exclusion solution hash changed" in capsys.readouterr().err


@pytest.mark.parametrize("source_type,source_baseline,expected_speedup", [
    ("pytorch", "compile_default", 2), ("pytorch", "direct", 4),
    ("cuda", "compile_default", 4),
])
def test_report_applies_saved_baseline_and_source_type(
    saved_result: EvaluationRecorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture, source_type: str, source_baseline: str,
    expected_speedup: int,
):
    saved_result.runs[0]["metadata"].update({
        "source_type": source_type, "source_baseline": source_baseline,
    })
    result_file = tmp_path / "results.json"
    saved_result.save(result_file)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0

    assert re.search(
        rf"Speedup vs source: {expected_speedup}(?:\.0+)?x", capsys.readouterr().out,
    )


def test_report_gold_uses_solo_measurements(
    saved_result: EvaluationRecorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    saved_result.impl = "target"
    result_file = tmp_path / "results.json"
    saved_result.save(result_file)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0

    output = capsys.readouterr().out
    assert "Implementation: gold" in output
    assert "Correct: yes" in output
    assert re.search(r"Speedup vs source: 2(?:\.0+)?x", output)
    assert "Speedup vs gold:" not in output
    assert "Gold reproduced:" not in output


def test_report_does_not_call_a_slower_correct_solution_reproduced(
    saved_result: EvaluationRecorder, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    saved_result.runs[0]["workloads"][0]["solution_ms"] = 4
    result_file = tmp_path / "results.json"
    saved_result.save(result_file)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0

    output = capsys.readouterr().out
    assert "Correct: yes" in output
    assert re.search(r"Speedup vs gold: 0\.50*x", output)
    assert "Gold reproduced: no" in output


def test_failed_benchmark_is_saved_and_reportable(
    task: Task, cpu_driver: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    task.target_file.write_text("raise RuntimeError('target could not be imported')\n")
    result_file = tmp_path / "results" / "results.json"
    monkeypatch.setattr(sys, "argv", [
        "skb", "time-gold", "--tasks", str(tmp_path / "released_tasks"),
        "--task", str(task.id), "--results-dir", str(result_file.parent),
    ])

    assert HarnessCli.main() == 1
    result = EvaluationRecorder.load(result_file)
    assert result.runs[0]["status"] == "error"
    assert "target could not be imported" in result.runs[0]["error"]
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    assert HarnessCli.main() == 0
    output = capsys.readouterr().out
    assert "Status: error" in output
    assert "target could not be imported" in output


@pytest.mark.parametrize("result_contents", ["invalid json", '{"entry":"task","impl":"target","runs":[]}',
    '{"entry":"task","impl":"source","runs":[{}]}'])
def test_report_rejects_invalid_or_unmeasured_results(
    result_contents: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture,
):
    result_file = tmp_path / "results.json"
    result_file.write_text(result_contents)
    monkeypatch.setattr(sys, "argv", ["skb", "report", str(result_file)])

    with pytest.raises(SystemExit) as exit_info:
        HarnessCli.main()
    assert exit_info.value.code == 1
    assert capsys.readouterr().err


def test_time_rejects_missing_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture,
):
    monkeypatch.setattr(sys, "argv", [
        "skb", "time-gold", "--tasks", str(tmp_path), "--task", "owner_repo/42/e0",
        "--results-dir", str(tmp_path / "results"),
    ])

    with pytest.raises(SystemExit) as exit_info:
        HarnessCli.main()
    assert exit_info.value.code == 1
    assert capsys.readouterr().err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("job_error", [
    OSError("Python could not be launched"),
    subprocess.TimeoutExpired("local_driver", 1),
])
def test_time_reports_job_errors_with_failure_exit(
    task: Task, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture, job_error: Exception,
):
    def fail_job(runner: LocalGpuRunner, job: BenchmarkJob) -> Path:
        raise job_error

    monkeypatch.setattr(LocalGpuRunner, "run", fail_job)
    monkeypatch.setattr(sys, "argv", [
        "skb", "time-gold", "--tasks", str(tmp_path / "released_tasks"),
        "--task", str(task.id), "--results-dir", str(tmp_path / "results"),
    ])

    with pytest.raises(SystemExit) as exit_info:
        HarnessCli.main()

    assert exit_info.value.code == 1
    assert str(job_error) in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


@pytest.mark.parametrize("arguments", [
    [], ["time-solution"], ["time-gold"], ["report"], ["run"], ["gold"], ["score"],
])
def test_invalid_command_arguments_are_argparse_errors(
    arguments: list[str], monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(sys, "argv", ["skb", *arguments])

    with pytest.raises(SystemExit) as exit_info:
        HarnessCli.main()

    assert exit_info.value.code == 2


@pytest.mark.parametrize("arguments", [["--help"], ["report", "RESULTS_FILE"]])
def test_help_and_report_work_without_private_or_gpu_packages(
    arguments: list[str], saved_result: EvaluationRecorder, tmp_path: Path,
):
    result_file = tmp_path / "results.json"
    saved_result.save(result_file)
    source_root = Path(__file__).parents[1] / "src"
    arguments = [str(result_file) if argument == "RESULTS_FILE" else argument for argument in arguments]
    check_script = """
import importlib.abc
import json
import sys

class BlockUnavailablePackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        module_root = fullname.partition(".")[0]
        if (fullname == "kernel_discovery_bench.config"
                or module_root.endswith("_job_orchestration")
                or fullname.startswith(("paramiko", "torch", "triton"))):
            raise ModuleNotFoundError(fullname)

sys.meta_path.insert(0, BlockUnavailablePackages())
sys.path.insert(0, sys.argv[1])
sys.argv = ["skb", *json.loads(sys.argv[2])]
from swe_kernel_bench_harness.cli import HarnessCli
raise SystemExit(HarnessCli.main())
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-c", check_script, str(source_root), json.dumps(arguments)],
        text=True, capture_output=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    expected_output = "time-solution" if arguments == ["--help"] else "Correct: yes"
    assert expected_output in completed.stdout
