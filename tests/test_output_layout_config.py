"""Task layout requirements survive benchmark configuration and CLI parsing."""

from dataclasses import asdict
import json
from pathlib import Path
import sys

import pytest

from swe_kernel_bench import Task
from swe_kernel_bench.task_metadata import TaskMetadata
from swe_kernel_bench.output_layout import OutputLayout, parse_output_layouts
from swe_kernel_bench_harness.gpu_runner import BenchmarkJob
from swe_kernel_bench_harness.node_driver_wrapper import BenchmarkConfig, _parse_args
from test_gpu_runner import task as task

REQUIREMENTS = [OutputLayout(1, "column_major")]
SERIALIZED = [asdict(requirement) for requirement in REQUIREMENTS]


def test_metadata_and_benchmark_config_json_round_trip(task):
    metadata = {**task.metadata.model_dump(exclude_unset=True), "output_layouts": SERIALIZED}
    annotated_task = Task(task.id, TaskMetadata.model_validate(metadata))
    assert annotated_task.metadata.output_layouts == REQUIREMENTS
    job = BenchmarkJob(annotated_task, "target", Path("results"), "direct")
    configuration = job.driver_config(Path("results"))
    assert configuration.output_layouts == REQUIREMENTS
    assert BenchmarkConfig(**json.loads(json.dumps(asdict(configuration)))).output_layouts == REQUIREMENTS
    assert annotated_task.content_hash() != task.content_hash()
    unannotated_metadata = TaskMetadata.model_validate({
        **task.metadata.model_dump(exclude_unset=True), "output_layouts": [],
    })
    assert Task(task.id, unannotated_metadata).content_hash() == task.content_hash()


@pytest.mark.parametrize("requirement", [
    {"output_index": -1, "layout": "contiguous"},
    {"output_index": 0, "layout": "unknown"},
])
def test_invalid_metadata_and_cli_requirements_rejected(task, requirement):
    with pytest.raises(ValueError):
        TaskMetadata.model_validate({**task.metadata.model_dump(exclude_unset=True), "output_layouts": [requirement]})
    with pytest.raises(ValueError):
        parse_output_layouts([requirement])


def test_scored_cli_hydrates_output_contract(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["driver", "--entry", "layout_test", "--impl", "target",
                                      "--results-dir", "results", "--source-baseline", "direct",
                                      "--source-type", "pytorch", "--output-layouts", json.dumps(SERIALIZED)])
    assert _parse_args().output_layouts == REQUIREMENTS
