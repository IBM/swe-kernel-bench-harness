"""Monkey-patch CuPy's NVRTC compilation to fix include paths and C++ standard.

Entries extracted from CuPy PRs use `cupy.RawModule`/`cupy.RawKernel` with CUDA kernel
strings that hit two NVRTC limitations:

1. System C headers (`#include <math.h>`, `<float.h>`, `<stdint.h>`) are unresolvable:
   NVRTC searches only the CUDA toolkit include directory, not `/usr/include/`. Adding
   `-I/usr/include` does not work either — glibc headers pull in 32-bit stubs
   (`gnu/stubs-32.h`) that aren't installed. Hence the minimal CUDA-compatible shims
   below, written to a temp directory.

2. CuPy internal headers (`#include <cupy/complex.cuh>`) chain into Thrust/CCCL
   (`cupy/complex.cuh` → `thrust/detail/config/namespace.h`), which requires C++17.
   Entries reproduce their PR's `-std=c++11`, valid at merge time, but the current CuPy
   runtime (v14.x) ships a CCCL that hard-requires C++17 (upstream raised its own
   options in cupy/cupy@86663fc1).

The `-I` paths for CuPy's bundled CCCL and include dir are injected by
`assemble_cupy_compiler_options`, which only runs on the `compile_with_cache` path. The
raw NVRTC path (`_compile_using_nvrtc_no_warning`) that RawModule reaches here receives
nothing but the options passed to `RawModule(options=(...))`, so this module patches
`_NVRTCProgram.compile` to add the shim/include paths and upgrade the C++ standard.

Call `apply()` before any entry code is imported.
"""

from __future__ import annotations

import logging
import os
import tempfile

logger = logging.getLogger(__name__)

_applied = False
_shim_dir: str | None = None

# Minimal shims for the system C headers NVRTC cannot resolve. Constant macros only:
# CUDA device code already provides the math functions (fabs, pow, sqrt, ...).

_SHIM_MATH_H = """\
#pragma once
#ifndef __NVRTC_SHIM_MATH_H
#define __NVRTC_SHIM_MATH_H
#ifndef INFINITY
#define INFINITY __int_as_float(0x7f800000)
#endif
#ifndef HUGE_VAL
#define HUGE_VAL ((double)INFINITY)
#endif
#ifndef HUGE_VALF
#define HUGE_VALF INFINITY
#endif
#ifndef NAN
#define NAN __int_as_float(0x7fffffff)
#endif
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif
#endif
"""

_SHIM_FLOAT_H = """\
#pragma once
#ifndef __NVRTC_SHIM_FLOAT_H
#define __NVRTC_SHIM_FLOAT_H
#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif
#ifndef FLT_MIN
#define FLT_MIN 1.175494351e-38F
#endif
#ifndef FLT_EPSILON
#define FLT_EPSILON 1.192092896e-07F
#endif
#ifndef DBL_MAX
#define DBL_MAX 1.7976931348623158e+308
#endif
#ifndef DBL_MIN
#define DBL_MIN 2.2250738585072014e-308
#endif
#ifndef DBL_EPSILON
#define DBL_EPSILON 2.2204460492503131e-16
#endif
#endif
"""

_SHIM_STDINT_H = """\
#pragma once
#ifndef __NVRTC_SHIM_STDINT_H
#define __NVRTC_SHIM_STDINT_H
typedef signed char int8_t;
typedef short int16_t;
typedef int int32_t;
typedef long long int64_t;
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
#ifndef INT32_MAX
#define INT32_MAX 2147483647
#endif
#ifndef INT64_MAX
#define INT64_MAX 9223372036854775807LL
#endif
#ifndef UINT32_MAX
#define UINT32_MAX 4294967295U
#endif
#ifndef UINT64_MAX
#define UINT64_MAX 18446744073709551615ULL
#endif
#endif
"""

_SHIM_LIMITS_H = """\
#pragma once
#ifndef __NVRTC_SHIM_LIMITS_H
#define __NVRTC_SHIM_LIMITS_H
#ifndef CHAR_BIT
#define CHAR_BIT 8
#endif
#ifndef SCHAR_MAX
#define SCHAR_MAX 127
#endif
#ifndef UCHAR_MAX
#define UCHAR_MAX 255
#endif
#ifndef SHRT_MAX
#define SHRT_MAX 32767
#endif
#ifndef USHRT_MAX
#define USHRT_MAX 65535
#endif
#ifndef INT_MAX
#define INT_MAX 2147483647
#endif
#ifndef INT_MIN
#define INT_MIN (-INT_MAX - 1)
#endif
#ifndef UINT_MAX
#define UINT_MAX 4294967295U
#endif
#ifndef LONG_MAX
#define LONG_MAX 9223372036854775807L
#endif
#ifndef LONG_MIN
#define LONG_MIN (-LONG_MAX - 1L)
#endif
#ifndef ULONG_MAX
#define ULONG_MAX 18446744073709551615UL
#endif
#ifndef LLONG_MAX
#define LLONG_MAX 9223372036854775807LL
#endif
#ifndef LLONG_MIN
#define LLONG_MIN (-LLONG_MAX - 1LL)
#endif
#ifndef ULLONG_MAX
#define ULLONG_MAX 18446744073709551615ULL
#endif
#endif
"""


def _create_shim_dir() -> str:
    """Create a temporary directory with shim headers."""
    shim_dir = tempfile.mkdtemp(prefix="nvrtc_shims_")
    for filename, content in [
        ("math.h", _SHIM_MATH_H),
        ("float.h", _SHIM_FLOAT_H),
        ("stdint.h", _SHIM_STDINT_H),
        ("limits.h", _SHIM_LIMITS_H),
    ]:
        with open(os.path.join(shim_dir, filename), "w") as f:
            f.write(content)
    return shim_dir


def apply() -> None:
    """Apply the NVRTC monkey-patch. Safe to call multiple times (idempotent)."""
    global _applied, _shim_dir
    if _applied:
        return

    try:
        import cupy.cuda.compiler as compiler
    except ImportError:
        return

    import cupy

    _shim_dir = _create_shim_dir()

    cupy_include = cupy.__path__[0] + "/_core/include"
    cccl_base = cupy_include + "/cupy/_cccl"
    cuda_include = cupy._environment.get_cuda_path() + "/include"

    extra_include_options = (
        "-I" + _shim_dir,
        "-I" + cupy_include,
        "-I" + cccl_base + "/thrust",
        "-I" + cccl_base + "/cub",
        "-I" + cccl_base + "/libcudacxx",
        "-I" + cuda_include,
    )

    original_compile = compiler._NVRTCProgram.compile

    def _patched_compile(self, options=(), log_stream=None):
        patched_options = _patch_options(options, extra_include_options)
        return original_compile(self, patched_options, log_stream)

    compiler._NVRTCProgram.compile = _patched_compile
    _applied = True
    logger.info("NVRTC patch applied: shim dir=%s, C++17 upgrade enabled", _shim_dir)


def _patch_options(options: tuple, extra_includes: tuple) -> tuple:
    """Inject include paths and upgrade C++ standard in NVRTC options."""
    patched = list(options)

    upgraded = False
    for option_i, option in enumerate(patched):
        if option in ("-std=c++11", "-std=c++14", "--std=c++11", "--std=c++14"):
            patched[option_i] = option.replace("c++11", "c++17").replace("c++14", "c++17")
            upgraded = True

    if not upgraded and not any("std=c++" in opt for opt in patched):
        patched.append("-std=c++17")

    # NVRTC searches -I paths in order, so the shim dir must come before any existing -I
    # for the shims to win over real system headers.
    existing_includes = {opt for opt in patched if opt.startswith("-I")}
    prepend = [opt for opt in extra_includes if opt not in existing_includes]
    patched = prepend + patched

    return tuple(patched)
