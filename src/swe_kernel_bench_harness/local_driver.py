"""Execute a staged benchmark job using its explicit task directory."""

import importlib
import json
from pathlib import Path
import sys
import traceback

from node_driver_wrapper import BenchmarkConfig, _write_failure


class LocalBenchmarkDriver:
    @staticmethod
    def run(config_file: Path) -> None:
        config = BenchmarkConfig(**json.loads(config_file.read_text()))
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
            print(error, file=sys.stderr)
            _write_failure(config.results_dir, error)


if __name__ == "__main__":
    LocalBenchmarkDriver.run(Path(sys.argv[1]))
