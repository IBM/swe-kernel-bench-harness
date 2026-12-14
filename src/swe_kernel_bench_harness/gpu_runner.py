"""Benchmark job preparation and a shared GPU execution interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, replace
import json
from importlib.metadata import entry_points
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import ClassVar, Literal

from swe_kernel_bench_harness.node_driver_wrapper import BenchmarkConfig
from swe_kernel_bench_harness.harness_config import BENCHMARK_JOB_TIMEOUT_SECONDS
from swe_kernel_bench.entries import TaskID
from swe_kernel_bench.task_loader import Task
from swe_kernel_bench import output_layout


@dataclass
class BenchmarkJob:
    """A task, implementation and output location for one GPU benchmark run."""

    task: Task
    impl: Literal["target", "solution"]
    results_dir: Path
    source_baseline: str
    solution_file: Path | None = None
    quick: bool = False
    skip_source_baseline: bool = False
    workload_names: list[str] | None = None

    shared_files: ClassVar[list[str]] = [
        str(Path(output_layout.__file__) if filename == "output_layout.py" else Path(__file__).parent / filename)
        for filename in (
            "bench_utils.py", "infra_fingerprint.py", "driver_utils.py",
            "node_driver_wrapper.py", "nvrtc_patch.py", "output_layout.py",
        )
    ]

    @staticmethod
    def get_entry_files(entry: TaskID, solution_variant: str | None = None) -> tuple[list[str], str]:
        """Collect task helpers and shared driver files for flat job staging."""
        code_files = [
            str(filepath)
            for filepath in entry.dir.glob("*.py")
            if filepath.name != "__init__.py"
        ]
        if solution_variant is not None:
            code_files.append(str(entry.impl_file("solution", solution_variant)))
        code_files.extend(filepath for filepath in BenchmarkJob.shared_files if Path(filepath).exists())
        return code_files, str(Path(__file__).parent / "node_driver_wrapper.py")

    def code_files(self) -> list[Path]:
        if self.impl not in ("target", "solution"):
            raise ValueError(f"Unknown benchmark implementation: {self.impl!r}")
        if self.impl == "solution":
            if self.solution_file is None:
                raise ValueError("A solution benchmark requires solution_file")
            if not self.solution_file.is_file():
                raise FileNotFoundError(self.solution_file)
        elif self.solution_file is not None:
            raise ValueError("solution_file is only used by a solution benchmark")

        code_files, _driver = self.get_entry_files(self.task.id)
        return [Path(filepath) for filepath in code_files if Path(filepath).name != "solution.py"]

    def driver_config(self, results_dir: Path) -> BenchmarkConfig:
        metadata = self.task.metadata
        return BenchmarkConfig(
            entry_name=str(self.task.id), impl=self.impl, quick=self.quick,
            results_dir=str(results_dir), source_baseline=self.source_baseline,
            source_type=metadata.source_type, source_compile_modes=metadata.source_compile_modes,
            output_layouts=metadata.output_layouts,
            skip_source_baseline=self.skip_source_baseline,
            workload_names=self.workload_names,
        )

    def stage_code(self, directory: Path) -> list[Path]:
        """Stage the task helpers and selected solution under the driver's fixed filenames."""
        staged_files = []
        for filepath in self.code_files():
            staged_file = directory / filepath.name
            shutil.copy2(filepath, staged_file)
            staged_files.append(staged_file)
        if self.solution_file is not None:
            solution_file = directory / "solution.py"
            shutil.copy2(self.solution_file, solution_file)
            staged_files.append(solution_file)
        return staged_files


class GpuJobRunner(ABC):
    """Execute a benchmark job and return its raw results.json, including failed runs."""

    @staticmethod
    def create() -> GpuJobRunner:
        """Use the installed runner provider, defaulting to the local GPU."""
        provider = next(iter(entry_points(group="swe_kernel_bench_harness.runners")), None)
        return provider.load()() if provider is not None else LocalGpuRunner()

    @abstractmethod
    def run(self, job: BenchmarkJob) -> Path:
        """Raise on launch/crash/timeout errors that prevent a result from being produced."""


class LocalGpuRunner(GpuJobRunner):
    """Run each job in the current Python environment with freshly staged task files."""

    def run(self, job: BenchmarkJob) -> Path:
        return _run_local_job(job, job.driver_config(job.results_dir))


class LocalCpuRunner(GpuJobRunner):
    """Check declared solution layouts on CPU, without numerical validation or timing."""

    def run(self, job: BenchmarkJob) -> Path:
        config = job.driver_config(job.results_dir)
        if job.impl != "solution" or not config.output_layouts:
            raise ValueError("CPU layout checking requires a solution and declared output_layouts")
        config = replace(config, device="cpu", output_layouts_only=True)
        return _run_local_job(job, config)


def _run_local_job(job: BenchmarkJob, config: BenchmarkConfig) -> Path:
    """Stage and execute the shared driver in a fresh local process."""
    output_directory = job.results_dir.resolve()
    with TemporaryDirectory(prefix="skb-benchmark-") as temporary_directory:
        job_directory = Path(temporary_directory)
        job.stage_code(job_directory)
        driver = job_directory / "local_driver.py"
        shutil.copy2(Path(__file__).with_name("local_driver.py"), driver)
        config_file = job_directory / "config.json"
        config_file.write_text(json.dumps(asdict(replace(config, results_dir=str(job_directory / "results")))))
        subprocess.run(
            [sys.executable, str(driver), str(config_file)], cwd=job_directory,
            check=True, timeout=BENCHMARK_JOB_TIMEOUT_SECONDS,
        )
        results_file = job_directory / "results" / "results.json"
        if not results_file.is_file():
            raise RuntimeError("Local job produced no results.json")
        output_directory.mkdir(parents=True, exist_ok=True)
        output_file = output_directory / "results.json"
        shutil.copy2(results_file, output_file)
        return output_file
