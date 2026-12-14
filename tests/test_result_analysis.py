"""Shared analysis consumes recorded workloads without adding fields to result records."""

from dataclasses import asdict

import pytest

from swe_kernel_bench_harness.benchmark_result import (
    PairedRun,
    PairedWorkload,
    SoloRun,
    SoloWorkload,
    has_compile_baselines,
    source_option_spread,
    source_option_spread_summary,
)


@pytest.mark.parametrize("workload_class", [SoloWorkload, PairedWorkload])
def test_source_spread_ignores_unusable_measurements(workload_class):
    workload = workload_class(source_baseline_ms={
        "direct": 8.0, "compile_default": 2.0, "missing": None,
        "zero": 0.0, "negative": -1.0,
    })

    assert asdict(source_option_spread(workload)) == {
        "fastest_option": "compile_default", "fastest_ms": 2.0,
        "slowest_option": "direct", "slowest_ms": 8.0,
        "gap_ms": 6.0, "spread_ratio": 4.0,
    }


@pytest.mark.parametrize("run_class,workload_class", [(SoloRun, SoloWorkload), (PairedRun, PairedWorkload)])
@pytest.mark.parametrize("ratios,expected_median", [([2.0, 4.0], 3.0), ([2.0, 3.0, 4.0], 3.0)])
def test_spread_summary_has_identical_solo_and_paired_aggregation(run_class, workload_class, ratios, expected_median):
    run = run_class(workloads=[
        workload_class(source_baseline_ms={"direct": ratio, "compile_default": 1.0})
        for ratio in ratios
    ] + [workload_class(source_baseline_ms={"direct": 1.0})])
    original_json = run.model_dump_json()

    summary = source_option_spread_summary(run.workloads)

    assert asdict(summary) == {
        "mean_spread_ratio": sum(ratios) / len(ratios),
        "median_spread_ratio": expected_median,
        "max_spread_ratio": 4.0,
        "n_workloads": len(ratios),
    }
    assert run.model_dump_json() == original_json


def test_single_source_option_has_no_spread_summary():
    workload = SoloWorkload(source_baseline_ms={"eager": 4.0})
    assert has_compile_baselines(workload) is False
    assert source_option_spread(workload) is None
    assert source_option_spread_summary([workload]) is None
    assert source_option_spread_summary([]) is None
