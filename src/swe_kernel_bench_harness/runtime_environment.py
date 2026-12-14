"""Dependency specification shared by benchmark environment installers."""

BENCHMARK_ENV_PYTHON = "3.11"
BENCHMARK_ENV_DEPS = [
    "torch>=2.12,<2.13",
    "triton>=3.7,<3.8",
    "ninja",
    "packaging",
    "numpy",
    "cupy-cuda13x",
    "scipy",
    "numba",
    "einops",
    "nvidia-cutlass",
    "nvidia-cutlass-dsl",
]


if __name__ == "__main__":
    print(*BENCHMARK_ENV_DEPS, sep="\n")
