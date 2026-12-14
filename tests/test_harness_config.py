"""Harness imports and settings are independent of internal orchestration."""

import os
from pathlib import Path
import subprocess
import sys

def test_public_consumers_import_without_internal_config():
    source_root = Path(__file__).parents[1] / "src"
    check_script = """
import importlib
import importlib.abc
import sys

class BlockInternalConfig(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "kernel_discovery_bench" or fullname.startswith("kernel_discovery_bench."):
            raise AssertionError("Public harness imported internal configuration")

sys.meta_path.insert(0, BlockInternalConfig())
sys.path.insert(0, sys.argv[1])
for module_name in (
    "harness_config", "gpu_runner", "benchmark_result", "cli",
):
    importlib.import_module("swe_kernel_bench_harness." + module_name)
assert "kernel_discovery_bench.config" not in sys.modules
"""

    completed = subprocess.run(
        [sys.executable, "-I", "-c", check_script, str(source_root)],
        text=True, capture_output=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_timeout_environment_override_reaches_local_runner():
    source_root = Path(__file__).parents[1] / "src"
    check_script = """
import sys
sys.path.insert(0, sys.argv[1])
from swe_kernel_bench_harness import harness_config, gpu_runner
assert harness_config.BENCHMARK_JOB_TIMEOUT_SECONDS == 37
assert gpu_runner.BENCHMARK_JOB_TIMEOUT_SECONDS == 37
"""

    completed = subprocess.run(
        [sys.executable, "-I", "-c", check_script, str(source_root)],
        env={**os.environ, "BENCHMARK_JOB_TIMEOUT_SECONDS": "37"},
        text=True, capture_output=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
