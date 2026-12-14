"""Synthetic task and saved measurements for CPU layout checking."""

import json
from pathlib import Path
import textwrap

import pytest
import yaml

pytest.importorskip("torch")

from swe_kernel_bench.entries import TaskID
from swe_kernel_bench.task_loader import Task
from swe_kernel_bench_harness.benchmark_result import EvaluationRecorder


@pytest.fixture
def cpu_task(tmp_path: Path) -> Task:
    entry = TaskID("owner_repo/42/e0", tmp_path / "tasks")
    entry.dir.mkdir(parents=True)
    (entry.dir / "__init__.py").write_text("raise AssertionError('registry imported')\n")
    (entry.dir / "metadata.yaml").write_text(yaml.safe_dump({
        "pr_url": "https://github.com/owner/repo/pull/42", "repo": "owner/repo",
        "name": "transpose", "pr_title": "Transpose", "description": "Return a contiguous transpose.",
        "source_type": "cuda", "target_type": "triton", "architecture": "sm90+",
        "output_layouts": [{"output_index": 0, "layout": "contiguous"}],
    }))
    for filename in ("source.py", "target.py"):
        (entry.dir / filename).write_text("raise AssertionError('GPU reference imported')\n")
    (entry.dir / "infra.py").write_text(textwrap.dedent("""\
        from dataclasses import dataclass
        import torch
        @dataclass
        class Workload:
            name: str
        FULL_WORKLOADS = [Workload('small'), Workload('other')]
        QUICK_WORKLOADS = FULL_WORKLOADS[:1]
        def generate_inputs(workload, device):
            assert device == 'cpu'
            return (torch.arange(12, device=device).reshape(3, 4),)
    """))
    variant_directory = entry.dir / "solutions/oneshot__model__h100"
    variant_directory.mkdir(parents=True)
    (variant_directory / "solution.py").write_text("def solution_impl(value):\n    return value.T\n")
    (variant_directory / "meta.yaml").write_text(yaml.safe_dump({"config": {
        "model": "model", "level": "oneshot", "gpu": "h100", "sample": 0,
    }}))
    EvaluationRecorder(str(entry), "solution", [{
        "status": "success", "timestamp": "2026-11-15T00:00:00+00:00",
        "metadata": {"gpu": "NVIDIA H100"}, "infra_fingerprint": "gpu-fingerprint",
        "workloads": [{"workload": "small", "passed": True, "solution_passed": True,
                       "target_passed": True, "target_ms": 1, "solution_ms": 0.1}],
    }]).save(variant_directory / "result.json")
    return Task.load(entry)
