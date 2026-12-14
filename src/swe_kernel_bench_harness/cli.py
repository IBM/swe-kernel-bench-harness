"""GPU timing and reports from saved benchmark results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import yaml
from swe_kernel_bench_harness.benchmark_result import (
    EvaluationRecorder,
    PairedEvaluation,
    SolutionEvaluation,
    TimingExclusion,
    load_result,
    paired_correctness,
    mean_target_speedup,
)
from swe_kernel_bench_harness.bench_utils import all_verified, effective_baseline_mode
from swe_kernel_bench_harness.gpu_runner import BenchmarkJob, GpuJobRunner, LocalCpuRunner
from swe_kernel_bench_harness.harness_config import SOURCE_BASELINE
from swe_kernel_bench.entries import TaskID, SOLUTIONS_DIRNAME
from swe_kernel_bench.task_loader import Task


class HarnessCli:
    """Time one task or report its saved measurements."""

    def __init__(self):
        self.parser = argparse.ArgumentParser(
            prog="skb", description="Time kernels and report saved benchmark results.",
        )
        commands = self.parser.add_subparsers(dest="command", required=True)
        for command_name, description in (
            ("time-solution", "Time a supplied solution against gold."),
            ("time-gold", "Time a task's gold against its source."),
            ("check-layouts", "Check a saved solution's declared output layouts on CPU."),
        ):
            command_parser = commands.add_parser(
                command_name, help=description, description=description,
            )
            command_parser.add_argument(
                "--tasks", type=Path, required=True, help="Directory containing the task repository.",
            )
            command_parser.add_argument("--task", required=True, help="Task ID within that repository.")
            command_parser.add_argument(
                "--results-dir", type=Path, required=True, help="Directory for results.json.",
            )
            command_parser.add_argument("--quick", action="store_true", help="Use the task's quick workloads.")
            if command_name == "time-solution":
                command_parser.add_argument(
                    "--solution", type=Path, required=True, help="Python file defining solution_impl.",
                )
            elif command_name == "check-layouts":
                command_parser.add_argument("--variant", required=True, help="Saved solution variant slug.")
                command_parser.add_argument(
                    "--workload", action="append", dest="workload_names",
                    help="Check a named workload from the selected full/quick set (repeatable).",
                )
                command_parser.add_argument(
                    "--record-failures", action="store_true",
                    help="Append confirmed layout failures to the variant's saved benchmark results. "
                         "Use only when its CPU and GPU layout behavior is the same.",
                )
        report_parser = commands.add_parser(
            "report", help="Report correctness and speedups from saved results.",
        )
        report_parser.add_argument("results_file", type=Path, help="Saved benchmark result file.")

    @staticmethod
    def main() -> int:
        return HarnessCli().run()

    def run(self) -> int:
        arguments = self.parser.parse_args()
        try:
            if arguments.command == "report":
                return self.report_results(arguments.results_file)
            if arguments.command == "check-layouts":
                return self.check_layouts(arguments)
            return self.time_task(arguments)
        except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exception:
            self.parser.exit(1, f"skb: {exception}\n")

    def check_layouts(self, arguments: argparse.Namespace) -> int:
        task = Task.load(TaskID(arguments.task, arguments.tasks))
        solution_file = task.id.impl_file("solution", arguments.variant)
        result_file = task.id.result_file("solution", arguments.variant)
        if not solution_file.is_file():
            raise ValueError(f"Saved solution not found: {arguments.variant}")
        saved_result = None
        if arguments.record_failures:
            saved_result = EvaluationRecorder.load(result_file)
            if saved_result.entry != str(task.id) or saved_result.impl != "solution":
                raise ValueError("Saved result does not belong to this task's solution")
        task_hash = task.content_hash()
        solution_hash = hashlib.sha256(solution_file.read_bytes()).hexdigest()
        job = BenchmarkJob(
            task=task, impl="solution", results_dir=arguments.results_dir,
            source_baseline=SOURCE_BASELINE, quick=arguments.quick,
            solution_file=solution_file, workload_names=arguments.workload_names,
        )
        results_file = LocalCpuRunner().run(job)
        raw_result = json.loads(results_file.read_text())
        if (Task.load(task.id).content_hash() != task_hash
                or hashlib.sha256(solution_file.read_bytes()).hexdigest() != solution_hash):
            raise RuntimeError("Task or solution changed during CPU validation")
        metadata = self.driver_metadata(job, raw_result)
        metadata.update({
            "mode": "output_layouts_only", "cluster": "local_cpu",
            "task_sha256": task_hash, "solution_sha256": solution_hash,
            "solution_variant": arguments.variant,
            "workload_set": "quick" if job.quick else "full",
            "workload_selection": arguments.workload_names,
        })
        result = EvaluationRecorder(str(task.id), "solution")
        result.add_driver_run(raw_result, metadata)
        result.save(results_file)
        workloads = raw_result.get("benchmarks", [])
        failures = [row for row in workloads if row.get("solution_passed") is False]
        if failures and saved_result is not None:
            saved_result.add_driver_run(raw_result, metadata)
            saved_result.save(result_file)
            print(f"Recorded {len(failures)} workload layout failures: {result_file}")
        print(f"Results: {results_file}")
        if failures:
            print(f"Output layout failures: {len(failures)}")
            return 1
        if not workloads or any(row.get("solution_outcome") != "ran" or row.get("inputs_error")
                                for row in workloads):
            print(f"CPU layout validation incomplete: {raw_result.get('error_msg', 'execution error')}")
            return 1
        print("Declared layouts passed; numerical correctness remains unverified.")
        return 0

    @staticmethod
    def driver_metadata(job: BenchmarkJob, raw_result: dict) -> dict:
        return {
            "entry": str(job.task.id), "impl": job.impl,
            "mode": "quick" if job.quick else "full",
            "gpu": raw_result.get("device") or "N/A",
            "environment": raw_result.get("environment", {}),
            "source_type": job.task.metadata.source_type, "source_baseline": job.source_baseline,
        }

    def time_task(self, arguments: argparse.Namespace) -> int:
        task = Task.load(TaskID(arguments.task, arguments.tasks))
        implementation = "solution" if arguments.command == "time-solution" else "target"
        job = BenchmarkJob(
            task=task, impl=implementation, results_dir=arguments.results_dir,
            source_baseline=SOURCE_BASELINE, quick=arguments.quick,
            solution_file=arguments.solution if implementation == "solution" else None,
        )
        results_file = GpuJobRunner.create().run(job)
        raw_result = json.loads(results_file.read_text())
        result = EvaluationRecorder(str(task.id), implementation)
        result.add_driver_run(raw_result, self.driver_metadata(job, raw_result))
        result.save(results_file)
        print(f"Results: {results_file}")
        return 1 if raw_result.get("status") == "failed" else 0

    def report_results(self, results_file: Path) -> int:
        result = load_result(results_file)
        if result.impl not in ("target", "solution"):
            raise ValueError(f"Unsupported result implementation: {result.impl!r}")
        run = result.latest()
        if run is None:
            raise ValueError("Result file contains no runs")
        print(f"Task: {result.entry}")
        print(f"Implementation: {'solution' if result.impl == 'solution' else 'gold'}")
        print(f"Status: {run.status}")
        device_label = "Device" if run.gpu == "cpu" else "GPU"
        print(f"{device_label}: {run.gpu or 'unavailable'}")
        print(f"Workloads: {len(run.workloads)}")
        if not run.succeeded:
            print(f"Error: {run.error or 'unavailable'}")
            return 0

        baseline_mode = effective_baseline_mode(
            run.metadata.get("source_baseline", SOURCE_BASELINE), run.metadata.get("source_type"),
        )
        print(f"Source baseline: {baseline_mode}")
        if isinstance(result, PairedEvaluation):
            solution_file = results_file.parent / "solution.py"
            metadata_file = results_file.parent / "meta.yaml"
            metadata = {}
            if (results_file.parent.parent.name == SOLUTIONS_DIRNAME
                    and solution_file.exists() and metadata_file.exists()):
                metadata = yaml.safe_load(metadata_file.read_text()) or {}
            exclusion_data = metadata.get("timing_exclusion")
            timing_exclusion = TimingExclusion.model_validate(exclusion_data) if exclusion_data is not None else None
            outcome = SolutionEvaluation.from_result(result, solution_file, timing_exclusion)
            _gold_correct, correct = paired_correctness(run.workloads)
            source_speedup = outcome.mean_solution_speedup(baseline_mode)
        else:
            correct = all_verified(workload.correct for workload in run.workloads)
            source_speedup = mean_target_speedup(run, baseline_mode)
        print(f"Correct: {self.format_correctness(correct)}")
        print(f"Speedup vs source: {self.format_speedup(source_speedup)}")
        if isinstance(result, PairedEvaluation):
            gold_speedup = outcome.solution_vs_gold_speedup_variant
            print(f"Speedup vs gold: {self.format_speedup(gold_speedup)}")
            reproduction = ("unavailable" if outcome.timing_exclusion_reason is not None
                            else self.format_correctness(outcome.reproduced))
            print(f"Gold reproduced: {reproduction}")
            if outcome.timing_exclusion_reason is not None:
                print(f"Timing excluded: {outcome.timing_exclusion_reason.value}")
        return 0

    @staticmethod
    def format_correctness(correct: bool | None) -> str:
        if correct is None:
            return "unverified"
        return "yes" if correct else "no"

    @staticmethod
    def format_speedup(speedup: float | None) -> str:
        return f"{speedup:.5g}x" if speedup is not None else "unavailable"
