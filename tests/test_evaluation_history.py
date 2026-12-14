"""Appending typed histories preserves recorded evidence at every nesting level."""

import json

import pytest

from swe_kernel_bench_harness.benchmark_result import PairedEvaluation, SoloEvaluation


@pytest.mark.parametrize("evaluation_type,implementation", [
    (SoloEvaluation, "target"), (PairedEvaluation, "solution"),
])
def test_load_append_save_preserves_unknown_fields(evaluation_type, implementation, tmp_path):
    recorded = {
        "entry": "example", "impl": implementation,
        "archive_provenance": {"revision": "recorded", "details": [None, True]},
        "runs": [{
            "status": "error", "timestamp": "original", "error": "recorded failure",
            "run_diagnostics": {"device_events": [1, 2]},
            "metadata": {"device": {"driver": "recorded"}},
            "workloads": [{
                "workload": "small", "source_baseline_ms": {"eager": 2.0},
                "source_baseline_stats": {"eager": {
                    "median": 2.0, "timing_diagnostics": {"stream": "recorded"},
                    "memory": {"max_peak_mb": 12.0, "allocator_diagnostics": [1, None]},
                }},
                "workload_diagnostics": {"launch": "recorded"},
                "target_ms": 1.0, "passed": None,
            }],
        }],
    }
    result_file = tmp_path / "results.json"
    result_file.write_text(json.dumps(recorded))
    original_bytes = result_file.read_bytes()

    evaluation = evaluation_type.load(result_file)

    assert result_file.read_bytes() == original_bytes
    assert json.loads(evaluation.to_json_bytes()) == recorded
    evaluation.add_driver_run({
        "status": "success", "benchmarks": [{
            "workload": "new", "passed": True,
            "source_baseline_ms": {}, "source_baseline_stats": {},
            "workload_diagnostics": {"launch": "new"},
        }],
    }, {"timestamp": "new"})
    output_file = tmp_path / "nested" / "results.json"
    evaluation.save(output_file)

    saved = json.loads(output_file.read_bytes())
    assert saved["archive_provenance"] == recorded["archive_provenance"]
    assert saved["runs"][0] == recorded["runs"][0]
    assert len(saved["runs"]) == 2
    assert saved["runs"][1]["timestamp"] == "new"
    assert saved["runs"][1]["workloads"][0]["workload_diagnostics"] == {"launch": "new"}


@pytest.mark.parametrize("evaluation_type,implementation", [
    (SoloEvaluation, "target"), (PairedEvaluation, "solution"),
])
def test_recorded_timings_round_without_mutating_history(evaluation_type, implementation):
    evaluation = evaluation_type(entry="example", impl=implementation)
    evaluation.add_driver_run({
        "status": "success", "benchmarks": [{
            "workload": "small", "target_ms": 1.23456789,
            "source_baseline_ms": {"eager": 2.46913578}, "passed": True,
        }],
    }, {"timestamp": "recorded"})

    serialized = json.loads(evaluation.to_json_bytes())

    assert serialized["runs"][0]["workloads"][0]["target_ms"] == 1.2346
    assert serialized["runs"][0]["workloads"][0]["source_baseline_ms"]["eager"] == 2.4691
    assert evaluation.runs[0].workloads[0].target_ms == 1.23456789


@pytest.mark.parametrize("evaluation_type,implementation", [
    (SoloEvaluation, "target"), (PairedEvaluation, "solution"),
])
def test_empty_history_stays_serializable(evaluation_type, implementation):
    evaluation = evaluation_type(entry="example", impl=implementation)

    assert json.loads(evaluation.to_json_bytes()) == {"entry": "example", "impl": implementation, "runs": []}
