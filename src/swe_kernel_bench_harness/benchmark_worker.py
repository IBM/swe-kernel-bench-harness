# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Execute staged benchmark files in a fresh local or remote process."""

import argparse
import importlib
import json
from pathlib import Path
import sys
import traceback

if __package__:
    from .benchmark_config import BenchmarkConfig
else:
    from benchmark_config import BenchmarkConfig


class BenchmarkWorker:
    @staticmethod
    def run(config: BenchmarkConfig) -> None:
        try:
            from nvrtc_patch import apply as apply_nvrtc_patch
            apply_nvrtc_patch()
        except Exception:
            pass

        try:
            from driver_utils import make_load_impl, run_benchmark, _resolve_compile_modes
            infra = importlib.import_module("infra")
            # The installed registry may contain the same ID with different files. This job
            # measures its staged directory, so it must never resolve the ID through that registry.
            run_benchmark(
                config=config, entry_dir=Path.cwd(), load_impl=make_load_impl(),
                workloads=infra.FULL_WORKLOADS,
                quick_workloads=getattr(infra, "QUICK_WORKLOADS", infra.FULL_WORKLOADS),
                generate_inputs=infra.generate_inputs,
                compile_modes=_resolve_compile_modes(config.source_compile_modes),
            )
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}\n{traceback.format_exc()}"
            results_directory = Path(config.results_dir)
            results_directory.mkdir(parents=True, exist_ok=True)
            # Persist the error before writing diagnostics, which can fail on a broken stream.
            (results_directory / "results.json").write_text(json.dumps({
                "status": "failed", "error_msg": error,
            }))
            print(error, file=sys.stderr)

    @staticmethod
    def main() -> None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("config_file", type=Path)
        parser.add_argument("--data-dir", type=Path, default=Path("."))
        parser.add_argument("--results-dir", type=Path)
        arguments = parser.parse_args()
        try:
            config = BenchmarkConfig.load(arguments.data_dir / arguments.config_file)
        except (OSError, ValueError, TypeError) as exception:
            parser.error(str(exception))
        if arguments.results_dir is not None:
            config.results_dir = str(arguments.results_dir)
        BenchmarkWorker.run(config)


if __name__ == "__main__":
    BenchmarkWorker.main()
