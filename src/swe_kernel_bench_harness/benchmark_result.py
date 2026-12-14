"""Typed evaluations own reading, appending and writing benchmark histories.

The on-disk shape is {entry, impl, runs[]}.
"""

from __future__ import annotations

import json
import hashlib
from enum import Enum
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import ClassVar, Generic, Literal, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, field_serializer

from swe_kernel_bench.task_evaluation import (
    MemoryStats as TaskMemoryStats, TimingStats as TaskTimingStats,
    WorkloadBase, SoloWorkload as TaskSoloWorkload, RunBase, SoloRun as TaskSoloRun, TaskEvaluation,
)

from swe_kernel_bench_harness.bench_utils import (
    DIRECT_BASELINE_KEYS,
    OUTCOME_FAULTED,
    OUTCOME_NOT_ATTEMPTED,
    OUTCOME_OOM,
    OUTCOME_RAN,
    all_verified,
    resolve_baseline_ms,
    rollup_all_correct,
    solution_correctness_on_gold_workloads,
)
from swe_kernel_bench_harness.harness_config import REPRODUCTION_THRESHOLD, SOURCE_BASELINE, gpu_token_from_device


TIMING_SIG_FIGS = 5


class MemoryStats(TaskMemoryStats):
    """Recorded peak-memory measurements, including undeclared diagnostics."""

    model_config = ConfigDict(extra="allow")


class TimingStats(TaskTimingStats):
    """Recorded timing measurements, including undeclared diagnostics."""

    model_config = ConfigDict(extra="allow")
    memory: MemoryStats | None = None


class SoloWorkload(TaskSoloWorkload):
    """A solo workload whose complete stored record survives saving."""

    model_config = ConfigDict(extra="allow")
    source_baseline_stats: dict[str, TimingStats] = Field(default_factory=dict)
    target_stats: TimingStats | None = None


class SoloRun(TaskSoloRun):
    """A solo run whose complete stored record survives saving."""

    model_config = ConfigDict(extra="allow")
    workloads: list[SoloWorkload] = Field(default_factory=list)


def _round_sig(value: float, sig: int = TIMING_SIG_FIGS) -> float:
    """Round a float to `sig` significant figures. GPU timings resolve to ~0.5 µs with
    ~1% run-to-run noise, so 5 sig figs keeps every meaningful digit and drops float64
    noise. Non-finite / zero values pass through unchanged."""
    if not math.isfinite(value) or value == 0:
        return value
    return round(value, sig - 1 - math.floor(math.log10(abs(value))))


def _round_floats(obj, sig: int = TIMING_SIG_FIGS):
    """Recursively round every float in a JSON-like structure to `sig` sig figs, leaving
    container shape and non-float scalars untouched (bool is checked first so True/False
    survive as bools)."""
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return _round_sig(obj, sig)
    if isinstance(obj, dict):
        return {key: _round_floats(value, sig) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(value, sig) for value in obj]
    return obj


def geomean(values: list[float]) -> float | None:
    """Geometric mean of the positive values, ignoring None and non-positive entries.

    The single geomean for the whole package: speedups and %-of-gold ratios are
    multiplicative, so every aggregate over them must use this rather than an arithmetic
    mean. Callers outside this module import it from here.
    """
    positive = [v for v in values if v is not None and v > 0]
    if not positive:
        return None
    return math.exp(sum(math.log(v) for v in positive) / len(positive))


def spread(values: list[float]) -> dict | None:
    """Min, max, and max/min ratio of the positive values — the dispersion the geometric mean
    collapses. None when fewer than two positive values, since a single point has no spread.

    A wide spread means one headline number hides regimes that differ by orders of magnitude
    (a small-input speedup and a large-input one), so it is reported alongside the geomean.
    """
    positive = [v for v in values if v is not None and v > 0]
    if len(positive) < 2:
        return None
    low, high = min(positive), max(positive)
    return {"min": low, "max": high, "ratio": high / low}


@dataclass(frozen=True)
class SourceOptionSpread:
    """The fastest and slowest recorded source options for one workload."""

    fastest_option: str
    fastest_ms: float
    slowest_option: str
    slowest_ms: float
    gap_ms: float
    spread_ratio: float


@dataclass(frozen=True)
class SourceOptionSpreadSummary:
    """Source-option spread ratios aggregated across comparable workloads."""

    mean_spread_ratio: float
    median_spread_ratio: float
    max_spread_ratio: float
    n_workloads: int


def has_compile_baselines(workload: WorkloadBase) -> bool:
    """Whether the workload records a source option beyond direct invocation."""
    return any(option not in DIRECT_BASELINE_KEYS for option in workload.source_baseline_ms)


def workload_speedup(workload: WorkloadBase, optimized_ms: float | None,
                     mode: str) -> float | None:
    """Compare an implementation timing with the selected recorded source baseline."""
    baseline_ms, _ = resolve_baseline_ms(workload.source_baseline_ms, mode)
    if baseline_ms and optimized_ms and optimized_ms > 0:
        return baseline_ms / optimized_ms
    return None


def source_option_spread(workload: WorkloadBase) -> SourceOptionSpread | None:
    """Compare positive source timings; fewer than two options are not comparable."""
    timed_options = [(option, timing_ms) for option, timing_ms in (workload.source_baseline_ms or {}).items()
                     if timing_ms is not None and timing_ms > 0]
    if len(timed_options) < 2:
        return None
    fastest_option, fastest_ms = min(timed_options, key=lambda option_ms: option_ms[1])
    slowest_option, slowest_ms = max(timed_options, key=lambda option_ms: option_ms[1])
    return SourceOptionSpread(
        fastest_option=fastest_option, fastest_ms=fastest_ms,
        slowest_option=slowest_option, slowest_ms=slowest_ms,
        gap_ms=slowest_ms - fastest_ms, spread_ratio=slowest_ms / fastest_ms,
    )


def source_option_spread_summary(workloads: Sequence[WorkloadBase]) -> SourceOptionSpreadSummary | None:
    """Mean, median and maximum spread ratios over workloads with comparable source options."""
    spread_ratios = [workload_spread.spread_ratio
                     for workload_spread in (source_option_spread(workload) for workload in workloads)
                     if workload_spread is not None]
    if not spread_ratios:
        return None
    ordered_ratios = sorted(spread_ratios)
    middle_index = len(ordered_ratios) // 2
    median_ratio = (ordered_ratios[middle_index] if len(ordered_ratios) % 2
                    else (ordered_ratios[middle_index - 1] + ordered_ratios[middle_index]) / 2)
    return SourceOptionSpreadSummary(
        mean_spread_ratio=sum(spread_ratios) / len(spread_ratios),
        median_spread_ratio=median_ratio,
        max_spread_ratio=max(spread_ratios),
        n_workloads=len(spread_ratios),
    )


class PairedWorkload(WorkloadBase):
    """Gold and solution workload row, from solution.json."""

    model_config = ConfigDict(extra="allow")
    source_baseline_stats: dict[str, TimingStats] = Field(default_factory=dict)

    target_ms: float | None = None
    solution_ms: float | None = None
    # Absent on historical measurements; a successful solo retry can otherwise hide a paired OOM.
    timing_method: Literal["paired", "solo"] | None = None
    paired_timing_error: str | None = None
    target_passed: bool | None = False
    solution_passed: bool | None = False
    # Solution acceptance, distinct from each participant's numerical verdict.
    passed: bool | None = False
    # Per impl, because the two are judged at their own tolerances: atol/rtol come from the output
    # dtypes, and a solution may return a different dtype than the target. The inherited bare
    # atol/rtol stay None on a paired row, while bare max_abs_error carries the worse of the two —
    # declared here or they vanish on read, `extra="ignore"` being silent about it.
    target_max_abs_error: float | None = None
    target_mean_abs_error: float | None = None
    target_atol: float | None = None
    target_rtol: float | None = None
    solution_max_abs_error: float | None = None
    solution_mean_abs_error: float | None = None
    solution_atol: float | None = None
    solution_rtol: float | None = None
    target_outcome: str | None = None
    target_error: str | None = None
    solution_outcome: str | None = None
    solution_error: str | None = None
    # Which impl supplies the expected output: "target" for gold-based checks; stored runs can
    # carry "source". Keep the recorded oracle so policy changes are visible when comparing runs.
    solution_oracle: str | None = None

    @property
    def target_correct(self) -> bool | None:
        """The gold target's recorded verdict, tri-state. Reads `target_passed` alone — see
        SoloWorkload.correct for why an outcome must not be consulted here."""
        return self.target_passed

    @property
    def solution_correct(self) -> bool | None:
        """The recorded solution verdict, including checks against inferred-correct gold."""
        return self.solution_passed

    def solution_speedup(self, mode: str = SOURCE_BASELINE) -> float | None:
        return workload_speedup(self, self.solution_ms, mode)


class PairedRun(RunBase):
    model_config = ConfigDict(extra="allow")
    workloads: list[PairedWorkload] = Field(default_factory=list)

    def mean_solution_speedup(self, mode: str = SOURCE_BASELINE) -> float | None:
        return geomean([workload.solution_speedup(mode) for workload in self.workloads
                        if workload.solution_correct is True])


def target_speedup(workload: SoloWorkload | PairedWorkload,
                   mode: str = SOURCE_BASELINE) -> float | None:
    """Compare the optimized implementation timing with the selected source baseline."""
    return workload_speedup(workload, workload.target_ms, mode)


def _verified_target_speedup(workload: SoloWorkload | PairedWorkload, mode: str) -> float | None:
    correct = workload.correct if isinstance(workload, TaskSoloWorkload) else workload.target_correct
    speedup = target_speedup(workload, mode)
    return speedup if correct is True and speedup and speedup > 0 else None


def _target_speedups(run: SoloRun | PairedRun, mode: str) -> list[float]:
    """Retain verified measurements, including successful rows of a failed run."""
    return [speedup for workload in run.workloads
            if (speedup := _verified_target_speedup(workload, mode)) is not None]


def measured_workloads(run: SoloRun, mode: str = SOURCE_BASELINE) -> list[SoloWorkload]:
    """The solo workloads behind the mean: both timed and verified."""
    return [workload for workload in run.workloads
            if _verified_target_speedup(workload, mode) is not None]


def mean_target_speedup(run: SoloRun | PairedRun, mode: str = SOURCE_BASELINE) -> float | None:
    """Geometric mean of verified per-workload speedups against the selected baseline."""
    return geomean(_target_speedups(run, mode))


def target_speedup_spread(run: SoloRun, mode: str = SOURCE_BASELINE) -> dict | None:
    """Dispersion of the same verified speedups used in the solo run's mean."""
    return spread(_target_speedups(run, mode))


RunType = TypeVar("RunType", bound=RunBase)
EvaluationType = TypeVar("EvaluationType", bound="EvaluationHistory")


class EvaluationHistory(BaseModel, Generic[RunType]):
    """Stored run history shared by solo and paired evaluations.

    Undeclared fields must survive loading and appending: diagnostics and provenance
    are part of the saved evidence even when scoring does not interpret them.
    """

    model_config = ConfigDict(extra="allow")
    entry: str
    impl: str
    runs: list[RunType] = Field(default_factory=list)
    _run_type: ClassVar[type[RunBase]]

    @classmethod
    def from_json_bytes(cls: type[EvaluationType], json_bytes: bytes) -> EvaluationType:
        return cls.model_validate(json.loads(json_bytes))

    @classmethod
    def load(cls: type[EvaluationType], path: str | Path) -> EvaluationType:
        return cls.from_json_bytes(Path(path).read_bytes())

    def latest(self) -> RunType | None:
        return self.runs[-1] if self.runs else None

    def add_run(self, run: RunType | dict) -> None:
        record = run.model_dump(exclude_unset=True) if isinstance(run, RunBase) else run
        self.runs.append(cast(RunType, self._run_type.model_validate(_ensure_timestamp(record))))

    def add_driver_run(self, raw_result: dict, metadata: dict) -> None:
        """Append a driver's results.json with the caller's run metadata."""
        failed = raw_result.get("status") == "failed"
        workloads = raw_result.get("benchmarks", raw_result.get("results", []))
        self.add_run({
            "metadata": metadata,
            "status": "error" if failed else "success",
            "infra_fingerprint": raw_result.get("infra_fingerprint"),
            **({"error": self._error_tail(raw_result)} if failed else {}),
            "aggregate": self._aggregate_from_workloads(workloads),
            "workloads": workloads,
        })

    @staticmethod
    def _error_tail(raw_result: dict) -> str:
        """The driver's error message, tail-trimmed for the record."""
        max_lines = 50
        error_msg = raw_result.get("error_msg", "unknown error")
        error_lines = error_msg.strip().splitlines()
        return "\n".join(error_lines[-max_lines:]) if len(error_lines) > max_lines else error_msg

    @staticmethod
    def _aggregate_from_workloads(workloads: list[dict]) -> dict:
        """The run-level rollup over its workload rows — for a run the driver failed as much as one it
        passed, because the two differ in their verdict and not in what they measured.

        The speedups are config.SOURCE_BASELINE-relative — the driver resolved each row's `speedup`
        against it at benchmark time (driver_utils._reported_baseline), the one baseline any speedup on
        disk is measured against. It is a snapshot at that config: a reader recomputes live off
        `source_baseline_ms` (BenchmarkEntry.target_mean_speedup), so the two agree unless SOURCE_BASELINE
        was changed between benchmarking and reading.

        A speedup counts when its row both timed and verified: the speed of a wrong answer is not a
        speedup, and a row that never timed has none to contribute. So a run that fails one workload out
        of twenty keeps the nineteen it established instead of reporting nulls — nulls say "measured
        nothing", which is a different and far more serious state, and the one thing that must stay
        distinguishable here (BenchmarkEntry.evidence_block). geomean/min/max_speedup are None only
        when no row qualified: every paired run (whose rows carry target_speedup/solution_speedup rather
        than a bare `speedup`) and any solo run whose every reference OOMed under the timing loop.
        spread_ratio needs two qualifying rows, so it is None for those and for a single-workload run.
        """
        speedups = [workload["speedup"] for workload in workloads
                    if workload.get("speedup") is not None and workload.get("passed") is True]
        dispersion = spread(speedups)
        aggregate = {
            # Geometric, not arithmetic: speedups are ratios (benchmark_result.geomean). spread_ratio
            # is max/min — the dispersion the single number hides — and is None below two workloads.
            "geomean_speedup": geomean(speedups),
            "min_speedup": min(speedups) if speedups else None,
            "max_speedup": max(speedups) if speedups else None,
            "spread_ratio": dispersion["ratio"] if dispersion else None,
            # Use the shared policy so saved paired results require every gold-accepted workload.
            "all_passed": rollup_all_correct(workloads),
        }

        # Per-entry wall-clock totals per phase (sum over workloads), + overall total.
        phase_totals: dict[str, float] = {}
        for workload in workloads:
            for phase, seconds in (workload.get("phase_seconds") or {}).items():
                if seconds is not None:
                    phase_totals[phase] = phase_totals.get(phase, 0.0) + seconds
        if phase_totals:
            phase_totals["total"] = sum(phase_totals.values())
            aggregate["phase_seconds_total"] = phase_totals
        return aggregate

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_json_bytes())

    def to_json_bytes(self) -> bytes:
        return evaluation_json_bytes(self)


class SoloEvaluation(EvaluationHistory[SoloRun]):
    """One optimized implementation benchmarked against source baselines."""

    PUBLIC_SOURCE_OPTIONS: ClassVar[set[str]] = {
        "direct", "eager", "compile_default", "compile_max_autotune",
        "compile_max_autotune_no_cudagraphs",
    }
    PUBLIC_WORKLOAD_FIELDS: ClassVar[set[str]] = {
        "workload", "source_baseline_ms", "target_ms", "passed", "n_correctness_trials",
        "max_abs_error", "mean_abs_error", "atol", "rtol", "source_outcome", "target_outcome",
        "target_correctness_basis", "inputs_oom", "inputs_uncomparable", "inputs_deterministic",
    }

    PUBLIC_ENVIRONMENT_FIELDS: ClassVar[set[str]] = {"python", "torch", "triton", "cuda"}

    _run_type = SoloRun

    @staticmethod
    def _numeric_fields(values: dict, fields: set[str]) -> dict:
        public_numbers = {}
        for field, value in values.items():
            if field not in fields:
                continue
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ValueError(f"Reference result {field} must be a finite number or null")
            public_numbers[field] = value
        return public_numbers

    @staticmethod
    def _public_timing_stats(statistics: TimingStats) -> TimingStats:
        public_statistics = statistics.model_dump(
            include=set(TaskTimingStats.model_fields) - {"error"}, exclude_unset=True,
        )
        if statistics.memory is not None:
            public_statistics["memory"] = statistics.memory.model_dump(
                include=set(TaskMemoryStats.model_fields), exclude_unset=True,
            )
        return TimingStats.model_validate(public_statistics)

    @classmethod
    def public_workload(cls, workload: SoloWorkload, baseline_mode: str) -> SoloWorkload:
        """Copy the scoring baseline and gold measurements without operational diagnostics."""
        public_workload = workload.model_dump(include=cls.PUBLIC_WORKLOAD_FIELDS, exclude_unset=True)
        if workload.inputs_variance_check_error is not None:
            public_workload["inputs_variance_check_error"] = (
                "OutOfMemoryError: input variance check ran out of memory")
        cls._numeric_fields(
            public_workload, {"target_ms", "max_abs_error", "mean_abs_error", "atol", "rtol",
                              "n_correctness_trials"},
        )
        for field in ("source_outcome", "target_outcome"):
            if public_workload.get(field) not in (
                None, OUTCOME_RAN, OUTCOME_OOM, OUTCOME_FAULTED, OUTCOME_NOT_ATTEMPTED,
            ):
                raise ValueError(f"Reference result {field} has an unknown outcome")
        if public_workload.get("target_correctness_basis") not in (None, "source_comparable_workloads"):
            raise ValueError("Reference result has an unknown correctness basis")
        if workload.source_baseline_ms.keys() - cls.PUBLIC_SOURCE_OPTIONS:
            raise ValueError("Reference result has unknown source baseline options")
        source_baseline_ms = cls._numeric_fields(
            workload.source_baseline_ms, cls.PUBLIC_SOURCE_OPTIONS,
        )
        _, selected_option = resolve_baseline_ms(source_baseline_ms, baseline_mode)
        public_workload["source_baseline_ms"] = {
            option: milliseconds for option, milliseconds in source_baseline_ms.items()
            if option == selected_option
        }
        if workload.source_baseline_stats:
            public_workload["source_baseline_stats"] = {
                option: cls._public_timing_stats(statistics)
                for option, statistics in workload.source_baseline_stats.items()
                if option in public_workload["source_baseline_ms"]
            }
        if workload.target_stats is not None:
            target_statistics = cls._public_timing_stats(workload.target_stats)
            if target_statistics.model_fields_set:
                public_workload["target_stats"] = target_statistics
        return SoloWorkload.model_validate(public_workload)

    def latest(self, gpu_token: str | None = None) -> SoloRun | None:
        """Most recent run, or the most recent whose device maps to `gpu_token`.

        target.json accumulates gold runs across every GPU an entry was benchmarked on, so a
        per-GPU reader must filter by token rather than take the tail — the tail may be another
        GPU's run."""
        runs = self.runs if gpu_token is None else [run for run in self.runs
                                                  if gpu_token_from_device(run.gpu) == gpu_token]
        return runs[-1] if runs else None

    def to_public(self, gpu: str, baseline_mode: str) -> TaskEvaluation:
        """Prepare a verified target reference using the caller's source-baseline policy."""
        if self.impl != "target":
            raise ValueError(f"Task {self.entry}: publication requires a target evaluation")
        reference_run = self.latest(gpu)
        if reference_run is None:
            raise ValueError(f"Task {self.entry}: no reference run on {gpu}")
        run_metadata = reference_run.metadata
        if ("status" not in reference_run.model_fields_set or not reference_run.succeeded
                or run_metadata.get("mode") != "full"):
            raise ValueError(f"Task {self.entry}: latest {gpu} reference run must be full and successful")
        if not measured_workloads(reference_run, baseline_mode):
            raise ValueError(f"Task {self.entry}: reference run has no verified source-versus-gold timings")
        for label, expected in (("entry", self.entry), ("impl", "target")):
            if label in run_metadata and run_metadata[label] != expected:
                raise ValueError(f"Task {self.entry}: reference run {label} does not match the task")
        if (not reference_run.infra_fingerprint or
                not re.fullmatch(r"[0-9a-f]{16}", reference_run.infra_fingerprint)):
            raise ValueError(f"Task {self.entry}: reference run requires a harness fingerprint")
        if not reference_run.timestamp or datetime.fromisoformat(reference_run.timestamp).tzinfo is None:
            raise ValueError(f"Task {self.entry}: reference run requires a timestamp with timezone")
        environment = run_metadata.get("environment")
        if not isinstance(environment, dict) or any(
            not isinstance(environment.get(package), str) or not environment[package]
            for package in ("python", "torch", "cuda")
        ):
            raise ValueError(f"Task {self.entry}: reference run requires Python, PyTorch and CUDA versions")
        public_metadata = {
            "entry": self.entry, "impl": "target", "mode": "full", "gpu": reference_run.gpu,
            "environment": {package: version for package, version in environment.items()
                            if package in self.PUBLIC_ENVIRONMENT_FIELDS and isinstance(version, str)},
        }
        public_run = SoloRun(
            status="success", timestamp=reference_run.timestamp,
            infra_fingerprint=reference_run.infra_fingerprint, metadata=public_metadata,
            workloads=[self.public_workload(workload, baseline_mode) for workload in reference_run.workloads],
        )
        return TaskEvaluation(entry=self.entry, impl="target", runs=[public_run])


class PairedEvaluation(EvaluationHistory[PairedRun]):
    """A solution.json file: paired target/solution runs."""

    _run_type = PairedRun

    @classmethod
    def load(cls, path: str | Path) -> PairedEvaluation:
        """Load and validate a paired solution history."""
        data = _read_result_data(path)
        if data.get("impl") != "solution":
            raise ValueError(f"Expected a paired solution result: {path}")
        return cls.model_validate(data)


def evaluation_json_bytes(evaluation: EvaluationHistory | TaskEvaluation | dict) -> bytes:
    """Serialize a history at recording precision.

    Raw records are accepted for hashing selected historical artifacts, whose field
    order is part of their recorded identity. Typed histories retain all extra fields.
    """
    if isinstance(evaluation, dict):
        data = dict(evaluation)
    else:
        data = evaluation.model_dump(exclude_unset=True)
        data["runs"] = [run.model_dump(exclude_unset=True) for run in evaluation.runs]
    data["runs"] = _round_floats(data["runs"])
    return json.dumps(data, indent=2).encode()


def _read_result_data(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def load_result(path: str | Path) -> SoloEvaluation | PairedEvaluation:
    """Load + validate a results file into the typed model for its mode: impl=='solution'
    -> PairedEvaluation, else SoloEvaluation."""
    data = _read_result_data(path)
    model = PairedEvaluation if data.get("impl") == "solution" else SoloEvaluation
    return model.model_validate(data)


def paired_correctness(workloads) -> tuple[bool | None, bool | None]:
    """Gold's verified verdict and the solution's verdict on all gold-accepted workloads."""
    if not workloads:
        return None, None
    gold_correct = all_verified(workload.target_correct for workload in workloads)
    solution_correct = solution_correctness_on_gold_workloads(
        (workload.target_correct, workload.solution_correct, workload.solution_outcome)
        for workload in workloads
    )
    return gold_correct, solution_correct


def solution_vs_gold_speedup_variant(workloads) -> float | None:
    """Geomean over a variant's workloads of the per-workload solution_vs_gold_speedup
    (gold_ms / solution_ms; gold_ms is the workload's `target_ms` on disk). 1.0 = matches gold
    speed, <1 = slower than gold. Geomean, not arithmetic mean, matches the gate's per-workload
    aggregation (mean_target_speedup) and is the baseline-invariant summary for ratios. None if no
    workload has both verified-correct participants and both times."""
    return geomean([w.target_ms / w.solution_ms  # solution_vs_gold_speedup, per workload
                    for w in workloads
                    if w.target_correct is True and w.solution_correct is True
                    and w.target_ms and w.solution_ms])



def _ensure_timestamp(run: dict) -> dict:
    """Lift metadata.timestamp (or now) to a top-level 'timestamp': every run in runs[] carries
    one, so ordering and staleness checks never have to reach into metadata."""
    if "timestamp" in run:
        return run
    timestamp = run.get("metadata", {}).get("timestamp")
    if not timestamp:
        timestamp = datetime.now(timezone.utc).isoformat()
    run = {**run, "timestamp": timestamp}
    return run


def reproduced_gold(
    correct: bool,
    solution_vs_gold_speedup_variant: float | None,
    *,
    threshold: float = REPRODUCTION_THRESHOLD,
    timing_exclusion_reason: TimingExclusionReason | None = None,
) -> bool | None:
    """Whether a correct solution reaches the supplied fraction of gold speed.

    The configured default is the single production bar used by challenge classification and the
    leaderboard. An explicit threshold lets sensitivity analyses reuse the same predicate.
    """
    if timing_exclusion_reason is not None:
        return None
    return (correct and solution_vs_gold_speedup_variant is not None
            and solution_vs_gold_speedup_variant >= threshold)


def file_digest(path: Path) -> str | None:
    """Include absence in an immutable input snapshot."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


class TimingExclusionReason(str, Enum):
    PRIVATE_STREAM = "private_stream"


class TimingExclusion(BaseModel):
    """An audited timing limitation bound to the unchanged solution implementation."""

    model_config = ConfigDict(extra="allow")

    reason: TimingExclusionReason
    solution_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_serializer("reason")
    def serialize_reason(self, reason: TimingExclusionReason) -> str:
        return reason.value


class SolutionEvaluation(BaseModel):
    """Correctness and eligible timings from one recorded paired result."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    result: PairedEvaluation
    correct: bool
    # Eligible solution_vs_gold_speedup for this variant (geomean of gold_ms/solution_ms;
    # 1.0 = matches gold). None for errors, absent paired timings or excluded timings.
    solution_vs_gold_speedup_variant: float | None
    timing_exclusion_reason: TimingExclusionReason | None = None

    @property
    def run(self):
        return self.result.latest()

    @property
    def errored(self) -> bool:
        """The benchmark ran but did not produce measurements — nothing about the solution's
        quality can be read from it."""
        run = self.run
        return run is None or not run.succeeded

    @property
    def reproduced(self) -> bool | None:
        return reproduced_gold(
            self.correct, self.solution_vs_gold_speedup_variant,
            timing_exclusion_reason=self.timing_exclusion_reason,
        )

    def mean_solution_speedup(self, source_baseline_mode: str = SOURCE_BASELINE) -> float | None:
        if self.timing_exclusion_reason is not None:
            return None
        run = self.run
        return run.mean_solution_speedup(source_baseline_mode) if run and run.succeeded else None


    @classmethod
    def from_result(
        cls, result: PairedEvaluation, solution_file: Path, timing_exclusion: TimingExclusion | None,
    ) -> SolutionEvaluation:
        """Derive correctness and eligible timings from a recorded paired measurement."""
        run = result.latest()
        correct, speedup = False, None
        timing_exclusion_reason = None
        if run is not None and run.succeeded:
            _gold_correct, solution_correct = paired_correctness(run.workloads)
            correct = solution_correct is True
            speedup = solution_vs_gold_speedup_variant(run.workloads)
            if (correct and timing_exclusion is not None
                    and any(workload.solution_ms is not None for workload in run.workloads)):
                if file_digest(solution_file) != timing_exclusion.solution_sha256:
                    raise ValueError(f"Timing exclusion solution hash changed: {solution_file}")
                timing_exclusion_reason = timing_exclusion.reason
                speedup = None
        return cls(result=result, correct=correct, solution_vs_gold_speedup_variant=speedup,
                   timing_exclusion_reason=timing_exclusion_reason)
