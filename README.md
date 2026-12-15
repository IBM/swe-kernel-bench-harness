# swe-kernel-bench-harness

The SWE-KERNEL-BENCH harness measures GPU kernel implementations, checks their
outputs and reports saved benchmark results. It provides the local runner and
`skb` CLI. The package version is `0.1.0`.

Tasks and saved reference measurements are maintained in
[IBM/swe-kernel-bench](https://github.com/IBM/swe-kernel-bench).
Installation includes task package `0.1.1` from its pinned public Git revision.

## Installation and commands

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
from this repository:

```bash
uv venv --python 3.11
uv pip install .
uv run --no-project skb --help
```

Reporting needs no GPU. Timing commands require a supported NVIDIA GPU and the
runtime libraries used by the selected task. Locate the installed task directory:

```bash
uv run --no-project python -c 'from swe_kernel_bench.entries import ENTRIES_DIR; print(ENTRIES_DIR)'
```

Use that directory and an existing task ID in place of `TASK_ID` below:

```bash
skb time-gold --tasks /path/to/tasks --task TASK_ID --results-dir /path/to/gold-results
skb time-solution --tasks /path/to/tasks --task TASK_ID --solution /path/to/solution.py --results-dir /path/to/solution-results
skb report /path/to/solution-results/results.json
```

A supplied solution defines `solution_impl` with the same signature as the task's
source and target functions. Each job stages task helpers and worker modules and
records `results.json`. Gold is timed against the source; solution evaluation
compares the solution with gold in a paired run. Reporting uses the shared
correctness and scoring rules.

Local and submitted jobs execute the same `benchmark_worker.py` with serialized
`BenchmarkConfig`. The worker loads the staged task files directly; runner backends
own staging, process launch and result retrieval.

Programmatic callers use `SoloEvaluation` or `PairedEvaluation` to load, append
and save benchmark histories. `add_driver_run(raw_result, metadata)` records a
worker result, and `save(path)` writes it at the existing timing precision.
Undeclared diagnostic fields survive loading and saving alongside typed measurements.

`skb check-layouts --help` describes the optional CPU check for tasks with declared
output layouts. This checks output structure, without establishing numerical
correctness or GPU performance.

## Local GPU container environment

Build the existing runtime image on an x86-64 Linux GPU host with Docker and
the NVIDIA Container Toolkit:

```bash
docker build --platform linux/amd64 -t swe-kernel-bench-harness-env .
docker run --rm -it --gpus all --mount type=bind,source=/path/to/swe-kernel-bench-harness,target=/harness,readonly --mount type=bind,source=/path/to/tasks,target=/tasks,readonly --mount type=bind,source=/path/to/results,target=/results swe-kernel-bench-harness-env
```

Inside the container:

```bash
uv pip install --python /opt/venv/bin/python /harness
skb time-gold --tasks /tasks --task TASK_ID --results-dir /results
```

The image provides Python 3.11 and the existing CUDA-13 dependency ranges from
`runtime_environment.py`. These ranges are not a frozen runtime lock. Reproducing
saved measurements requires matching their recorded evaluator, GPU and runtime
versions. This repository transfer supplies no new GPU qualification.

CUTLASS DSL and its CUDA-13 libraries are obtained during the user's local build
under [NVIDIA's license terms](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/quick_start.html).
Redistribution of a prebuilt image containing those wheels requires separate
clearance. The harness's Apache license does not relicense runtime dependencies.

## Execution and timing limits

The local runner executes staged code in a fresh process with a job timeout.
Neither the runner nor this Docker setup provides a hardened sandbox for
untrusted code. Use an environment suitable for the code you execute.

The current CUDA-event protocol does not validate work launched on arbitrary
private streams. Saved results marked as having unvalidated private-stream
timings retain correctness and raw histories, while their performance is
unavailable through shared scoring. The runner does not automatically establish
that every implementation follows this timing protocol.

## Tests

From this repository, after installation:

```bash
uv pip install pytest numpy torch
uv run --no-project python -m pytest --tb=short
```

The existing suite uses synthetic tasks and CPU tensors. It checks staging,
result formats, correctness policies and CLI behavior without GPU measurements.
Public CPU CI runs it on Python 3.11.

## Licensing and contributing

Harness software is licensed under [Apache-2.0](LICENSE); see [NOTICE](NOTICE).
Tasks, upstream code and runtime dependencies retain their own licenses.

Use the [issue tracker](https://github.com/IBM/swe-kernel-bench-harness/issues)
for bugs and proposals. See [CONTRIBUTING.md](CONTRIBUTING.md),
[MAINTAINERS.md](MAINTAINERS.md), [SECURITY.md](SECURITY.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for project policies.
