FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

COPY --from=ghcr.io/astral-sh/uv:0.9.10 /uv /usr/local/bin/uv

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

ENV UV_PYTHON_INSTALL_DIR=/opt/python
ENV PATH=/opt/venv/bin:$PATH

COPY src/swe_kernel_bench_harness/runtime_environment.py /tmp/runtime_environment.py
RUN uv venv --python 3.11 /opt/venv \
    && python /tmp/runtime_environment.py > /tmp/runtime-requirements.txt \
    && uv pip install --python /opt/venv/bin/python \
        -r /tmp/runtime-requirements.txt 'nvidia-cutlass-dsl[cu13]' \
    && rm /tmp/runtime_environment.py /tmp/runtime-requirements.txt

WORKDIR /work
CMD ["/bin/bash"]
