"""Local jobs stage explicit task files and preserve the shared driver's result contract."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest
import yaml
from swe_kernel_bench import output_layout

from swe_kernel_bench import Task, TaskRepo
from swe_kernel_bench_harness.benchmark_config import BenchmarkConfig
from swe_kernel_bench_harness.gpu_runner import BenchmarkJob, GpuJobRunner, LocalGpuRunner
import swe_kernel_bench_harness.gpu_runner as gpu_runner


@pytest.fixture
def task(tmp_path: Path) -> Task:
    task_id = "owner_repo/42/e0"
    task_root = tmp_path / "released_tasks"
    task_directory = task_root / task_id
    task_directory.mkdir(parents=True)
    (task_directory / "__init__.py").write_text("raise AssertionError('package marker imported')\n")
    (task_directory / "metadata.yaml").write_text(yaml.safe_dump({
        "name": "add_ten",
        "pr_url": "https://github.com/owner/repo/pull/42",
        "repo": "owner/repo",
        "pr_title": "Add ten",
        "description": "Add ten to each input.",
        "source_type": "pytorch",
        "target_type": "triton",
        "architecture": "sm80+",
        "source_compile_modes": ["compile_default"],
    }))
    (task_directory / "helper.py").write_text("def add_ten(value):\n    return value + 10\n")
    (task_directory / "source.py").write_text(
        "from helper import add_ten\ndef source_impl(value):\n    return add_ten(value)\n",
    )
    (task_directory / "target.py").write_text(
        "from helper import add_ten\ndef optimized_impl(value):\n    return add_ten(value)\n",
    )
    (task_directory / "solution.py").write_text("raise AssertionError('old solution imported')\n")
    (task_directory / "infra.py").write_text(textwrap.dedent("""\
        FULL_WORKLOADS = [3, 5]
        QUICK_WORKLOADS = [3]

        def generate_inputs(workload, device):
            return (workload + 1,)
        """))
    return TaskRepo(task_root).get_task(task_id)


@pytest.fixture
def cpu_driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Replace GPU timing only; load staged implementations with the real driver helpers."""
    driver_file = tmp_path / "cpu_driver" / "driver_utils.py"
    driver_file.parent.mkdir()
    driver_file.write_text(textwrap.dedent("""\
        from dataclasses import asdict
        import os
        from pathlib import Path
        import sys

        from swe_kernel_bench_harness.driver_utils import (
            make_load_impl, _resolve_compile_modes,
        )
        from swe_kernel_bench_harness.bench_utils import write_results

        def run_benchmark(config, entry_dir, load_impl, workloads, quick_workloads,
                          generate_inputs, compile_modes):
            source = load_impl("source")
            target = load_impl("target")
            solution = load_impl("solution") if config.impl == "solution" else None
            results = []
            for workload in quick_workloads if config.quick else workloads:
                inputs = generate_inputs(workload, config.device)
                source_value = source(*inputs)
                target_value = target(*inputs)
                result = {
                    "workload": str(workload),
                    "source_value": source_value,
                    "target_value": target_value,
                    "correct": source_value == target_value,
                }
                if solution is not None:
                    result["solution_value"] = solution(*inputs)
                    result["correct"] &= result["solution_value"] == source_value
                results.append(result)
            results_directory = Path(config.results_dir)
            results_directory.mkdir(parents=True, exist_ok=True)
            write_results(
                results_directory / "results.json", config.entry_name, "CPU test driver",
                results, all(result["correct"] for result in results),
                environment={
                    "config": asdict(config), "pid": os.getpid(), "python": sys.executable,
                    "staged_dir": str(entry_dir),
                    "compile_modes": compile_modes,
                },
            )
        """))
    monkeypatch.setattr(BenchmarkJob, "shared_files", [
        str(driver_file), str(Path(gpu_runner.__file__).with_name("benchmark_config.py")),
        str(Path(gpu_runner.__file__).with_name("benchmark_worker.py")),
        str(Path(output_layout.__file__)),
    ])
    return driver_file


@pytest.mark.parametrize("implementation,quick", [("target", False), ("solution", True)])
def test_local_runner_executes_staged_task_in_fresh_process(
    task: Task, cpu_driver: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    implementation: str, quick: bool,
):
    originals = {filepath: filepath.read_bytes() for filepath in task.id.dir.iterdir()}
    parent_modules = {name: sys.modules.get(name) for name in ("source", "target", "solution", "infra")}
    submissions = tmp_path / "submissions"
    submissions.mkdir()
    submitted_solution = submissions / "my_custom_kernel.py"
    submitted_solution.write_text(
        "from helper import add_ten\ndef solution_impl(value):\n    return add_ten(value)\n",
    )
    monkeypatch.chdir(tmp_path)
    job = BenchmarkJob(
        task=task, impl=implementation, results_dir=Path("job_output"),
        source_baseline="compile_default", quick=quick,
        solution_file=Path("submissions/my_custom_kernel.py") if implementation == "solution" else None,
    )

    result_file = LocalGpuRunner().run(job)
    result = json.loads(result_file.read_text())

    assert result_file == tmp_path / "job_output" / "results.json"
    assert result["status"] == "success"
    assert result["entry_name"] == str(task.id)
    assert [record["source_value"] for record in result["benchmarks"]] == ([14] if quick else [14, 16])
    assert all(record["target_value"] == record["source_value"] for record in result["benchmarks"])
    if implementation == "solution":
        assert result["benchmarks"][0]["solution_value"] == 14
    environment = result["environment"]
    assert environment["pid"] != os.getpid()
    assert environment["python"] == sys.executable
    assert not Path(environment["staged_dir"]).exists()
    config_results_directory = Path(environment["config"]["results_dir"])
    assert config_results_directory.resolve() == (Path(environment["staged_dir"]) / "results").resolve()
    expected_config = BenchmarkConfig(
        entry_name=str(task.id), impl=implementation, quick=quick,
        results_dir=str(config_results_directory),
        source_baseline="compile_default", source_type="pytorch",
        source_compile_modes=["compile_default"],
    )
    assert environment["config"] == asdict(expected_config)
    assert environment["compile_modes"] == [["compile_default", None]]
    assert {filepath: filepath.read_bytes() for filepath in originals} == originals
    assert submitted_solution.read_text().startswith("from helper import add_ten")
    assert {name: sys.modules.get(name) for name in parent_modules} == parent_modules


def test_local_runner_returns_driver_failure_results(task: Task, cpu_driver: Path, tmp_path: Path):
    task.target_file.write_text("raise RuntimeError('target cannot be imported')\n")
    job = BenchmarkJob(task, "target", tmp_path / "output", "direct")

    result = json.loads(LocalGpuRunner().run(job).read_text())

    assert result["status"] == "failed"
    assert "RuntimeError: target cannot be imported" in result["error_msg"]


def test_local_runner_returns_failed_correctness_results(task: Task, cpu_driver: Path, tmp_path: Path):
    task.target_file.write_text("def optimized_impl(value):\n    return -1\n")
    job = BenchmarkJob(task, "target", tmp_path / "output", "direct")

    result = json.loads(LocalGpuRunner().run(job).read_text())

    assert result["status"] == "failed"
    assert result["all_correct"] is False
    assert all(record["passed"] is False for record in result["benchmarks"])


@pytest.mark.parametrize("behavior", ["crash", "missing_results", "timeout"])
def test_local_runner_rejects_jobs_without_results(
    task: Task, cpu_driver: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, behavior: str,
):
    actions = {
        "crash": "import os; os._exit(17)",
        "missing_results": "return",
        "timeout": "import time; time.sleep(10)",
    }
    cpu_driver.write_text(
        "from swe_kernel_bench_harness.driver_utils import make_load_impl, _resolve_compile_modes\n"
        f"def run_benchmark(**kwargs):\n    {actions[behavior]}\n",
    )
    output_directory = tmp_path / "output"
    output_directory.mkdir()
    old_results = output_directory / "results.json"
    old_results.write_text('{"status": "old"}')
    job = BenchmarkJob(task, "target", output_directory, "direct")
    if behavior == "timeout":
        monkeypatch.setattr(gpu_runner, "BENCHMARK_JOB_TIMEOUT_SECONDS", 0.05)
    expected_error = {
        "crash": subprocess.CalledProcessError,
        "missing_results": RuntimeError,
        "timeout": subprocess.TimeoutExpired,
    }[behavior]

    with pytest.raises(expected_error):
        LocalGpuRunner().run(job)

    assert old_results.read_text() == '{"status": "old"}'


def test_local_runner_propagates_launch_errors(
    task: Task, cpu_driver: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
):
    def fail_to_launch(*args, **kwargs):
        raise OSError("Python process could not be launched")

    monkeypatch.setattr(gpu_runner.subprocess, "run", fail_to_launch)
    job = BenchmarkJob(task, "target", tmp_path / "output", "direct")

    with pytest.raises(OSError, match="could not be launched"):
        LocalGpuRunner().run(job)
    assert not job.results_dir.exists()


@pytest.mark.parametrize("implementation,solution_file,error,match", [
    ("unknown", None, ValueError, "Unknown benchmark implementation"),
    ("solution", None, ValueError, "requires solution_file"),
    ("solution", Path("missing.py"), FileNotFoundError, "missing.py"),
    ("target", Path("unused.py"), ValueError, "only used by a solution benchmark"),
])
def test_job_rejects_invalid_implementation_inputs(
    task: Task, tmp_path: Path, implementation: str, solution_file: Path | None,
    error: type[Exception], match: str,
):
    job = BenchmarkJob(task, implementation, tmp_path / "output", "direct", solution_file)

    with pytest.raises(error, match=match):
        LocalGpuRunner().run(job)
    assert not job.results_dir.exists()


def test_gpu_runner_requires_an_implementation():
    with pytest.raises(TypeError, match="abstract"):
        GpuJobRunner()


def test_local_runner_passes_source_baseline_skip_to_the_shared_driver(
    task: Task, cpu_driver: Path, tmp_path: Path,
):
    solution_file = tmp_path / "submitted_solution.py"
    solution_file.write_text("def solution_impl(value):\n    return value + 10\n")
    job = BenchmarkJob(
        task, "solution", tmp_path / "output", "direct", solution_file,
        skip_source_baseline=True,
    )

    result = json.loads(LocalGpuRunner().run(job).read_text())

    assert result["environment"]["config"]["skip_source_baseline"] is True


def test_runner_factory_defaults_to_local_without_an_installed_provider(monkeypatch):
    monkeypatch.setattr(gpu_runner, "entry_points", lambda **kwargs: ())
    assert isinstance(GpuJobRunner.create(), LocalGpuRunner)


@pytest.mark.parametrize("transport", ["lsf", "rental"])
def test_submitted_worker_uses_staged_code_and_transport_directories(
    task: Task, cpu_driver: Path, tmp_path: Path, transport: str,
):
    job = BenchmarkJob(task, "target", tmp_path / "local_results", "direct", quick=True)
    local_result = json.loads(LocalGpuRunner().run(job).read_text())
    remote_directory = tmp_path / transport
    code_directory = remote_directory / "code" if transport == "lsf" else remote_directory
    data_directory = remote_directory / "data" if transport == "lsf" else remote_directory
    code_directory.mkdir(parents=True)
    data_directory.mkdir(parents=True, exist_ok=True)
    job.stage_code(code_directory)
    config = job.driver_config(Path("unused_results"))
    config.save(data_directory / "config.json")
    results_directory = remote_directory / "transport_results"
    subprocess.run([
        sys.executable, str(code_directory / "benchmark_worker.py"),
        "--data-dir", str(data_directory), "--results-dir", str(results_directory), "config.json",
    ], cwd=code_directory, check=True)
    submitted_result = json.loads((results_directory / "results.json").read_text())
    for key in ("status", "entry_name", "device", "all_correct", "benchmarks", "infra_fingerprint"):
        assert submitted_result[key] == local_result[key]
    assert submitted_result["environment"]["config"]["results_dir"] == str(results_directory)
    assert submitted_result["environment"]["staged_dir"] == str(code_directory)
    assert not (code_directory / "unused_results").exists()
