"""Serialized worker configuration preserves source compilation selection."""

import pytest
from swe_kernel_bench_harness.benchmark_config import BenchmarkConfig


@pytest.mark.parametrize("compile_modes", [None, [], ["compile_default"]])
def test_source_compile_modes_round_trip(tmp_path, compile_modes):
    config = BenchmarkConfig(
        entry_name="owner_repo/42/e0", impl="target", quick=True,
        results_dir="results", source_baseline="compile_default", source_type="pytorch",
        source_compile_modes=compile_modes,
    )
    config_file = tmp_path / "config.json"
    config.save(config_file)
    assert BenchmarkConfig.load(config_file).source_compile_modes == compile_modes
