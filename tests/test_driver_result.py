"""Driver results can be recorded through the public model without cluster dependencies."""

from pathlib import Path
import subprocess
import sys


def test_driver_result_conversion_without_cluster_dependencies(tmp_path):
    source_root = Path(__file__).parents[1] / "src"
    check_script = """
import importlib.abc
from pathlib import Path
import sys

class BlockPrivateDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        module_root = fullname.partition(".")[0]
        if module_root.endswith("_job_orchestration") or module_root == "paramiko":
            raise AssertionError("Public result conversion imported " + fullname)
        if fullname in {"kernel_discovery_bench.config", "kernel_discovery_bench.benchmark_cluster"}:
            raise AssertionError("Public result conversion imported " + fullname)

sys.meta_path.insert(0, BlockPrivateDependencies())
sys.path.insert(0, sys.argv[1])
from swe_kernel_bench_harness.benchmark_result import EvaluationRecorder, load_result, mean_target_speedup

metadata = {
    "entry": "owner_repo/123/e0", "impl": "target", "mode": "full",
    "gpu": "NVIDIA H100", "environment": {"python": "3.11"},
    "timestamp": "2026-01-01T00:00:00+00:00",
}
raw_result = {
    "status": "success", "infra_fingerprint": "shared-infra",
    "benchmarks": [{
        "workload": "example", "target_ms": 1.1234567,
        "source_baseline_ms": {"direct": 2.2469134},
        "speedup": 2.0, "passed": True,
    }],
}
result = EvaluationRecorder(metadata["entry"], "target")
result.add_driver_run(raw_result, metadata)
assert result.runs[0]["metadata"] == metadata
assert result.runs[0]["timestamp"] == metadata["timestamp"]
assert result.runs[0]["infra_fingerprint"] == "shared-infra"
assert result.runs[0]["aggregate"]["geomean_speedup"] == 2.0
result_path = Path(sys.argv[2]) / "target.json"
result.save(result_path)
loaded_run = load_result(result_path).latest()
assert loaded_run.succeeded
assert loaded_run.workloads[0].target_ms == 1.1235
assert abs(mean_target_speedup(loaded_run, "direct") - 2.0) < 0.0001

failed_result = {"status": "failed", "error_msg": "driver failed", "results": []}
result.add_driver_run(failed_result, metadata)
assert result.runs[-1]["status"] == "error"
assert result.runs[-1]["error"] == "driver failed"
assert result.runs[-1]["workloads"] == []
assert result.runs[-1]["aggregate"]["all_passed"] is False
"""

    completed = subprocess.run(
        [sys.executable, "-I", "-c", check_script, str(source_root), str(tmp_path)],
        text=True, capture_output=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
