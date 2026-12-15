"""Diagnostic stream failures must not discard a completed driver's error record."""

import json
import sys
from types import SimpleNamespace

import pytest

from swe_kernel_bench_harness.benchmark_worker import BenchmarkWorker


@pytest.mark.parametrize(
    "driver_error",
    [RuntimeError("kernel compilation failed"), OSError(122, "Disk quota exceeded")],
)
def test_driver_failure_persisted_before_stderr_write(tmp_path, monkeypatch, driver_error):
    def run_benchmark(**arguments):
        raise driver_error

    class FailingStderr:
        def write(self, message):
            raise OSError(5, "diagnostic stream unavailable")

    results_dir = tmp_path / "results"
    monkeypatch.setitem(sys.modules, "driver_utils", SimpleNamespace(
        run_benchmark=run_benchmark, make_load_impl=lambda: None, _resolve_compile_modes=lambda value: (),
    ))
    monkeypatch.setitem(sys.modules, "infra", SimpleNamespace(
        FULL_WORKLOADS=[], generate_inputs=lambda *arguments: (),
    ))
    config = SimpleNamespace(results_dir=str(results_dir), source_compile_modes=None)
    monkeypatch.setitem(sys.modules, "nvrtc_patch", SimpleNamespace(apply=lambda: None))
    with monkeypatch.context() as stderr_patch:
        stderr_patch.setattr(sys, "stderr", FailingStderr())
        with pytest.raises(OSError, match="diagnostic stream unavailable"):
            BenchmarkWorker.run(config)

    result = json.loads((results_dir / "results.json").read_text())
    assert result["status"] == "failed"
    assert f"{type(driver_error).__name__}: {driver_error}" in result["error_msg"]
    assert "run_benchmark" in result["error_msg"]
    assert "diagnostic stream unavailable" not in result["error_msg"]
