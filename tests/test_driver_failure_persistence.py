"""Diagnostic stream failures must not discard a completed driver's error record."""

import json
import sys
from types import SimpleNamespace

import pytest

from swe_kernel_bench_harness import node_driver_wrapper


@pytest.mark.parametrize(
    "driver_error",
    [RuntimeError("kernel compilation failed"), OSError(122, "Disk quota exceeded")],
)
def test_driver_failure_persisted_before_stderr_write(tmp_path, monkeypatch, driver_error):
    def run_entry(config):
        raise driver_error

    class FailingStderr:
        def write(self, message):
            raise OSError(5, "diagnostic stream unavailable")

    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        node_driver_wrapper, "_parse_args",
        lambda: SimpleNamespace(results_dir=str(results_dir)),
    )
    monkeypatch.setitem(sys.modules, "driver_utils", SimpleNamespace(run_entry=run_entry))
    monkeypatch.setitem(sys.modules, "nvrtc_patch", SimpleNamespace(apply=lambda: None))
    with monkeypatch.context() as stderr_patch:
        stderr_patch.setattr(sys, "stderr", FailingStderr())
        with pytest.raises(OSError, match="diagnostic stream unavailable"):
            node_driver_wrapper.main()

    result = json.loads((results_dir / "results.json").read_text())
    assert result["status"] == "failed"
    assert f"{type(driver_error).__name__}: {driver_error}" in result["error_msg"]
    assert "run_entry" in result["error_msg"]
    assert "diagnostic stream unavailable" not in result["error_msg"]
