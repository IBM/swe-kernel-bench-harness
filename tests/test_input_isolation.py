"""Unit tests for the per-participant input copy and the shared-memory guard behind correctness.

A correctness trial hands the reference and each implementation the same generated inputs. A task
that fills a caller-supplied buffer and returns it makes every participant return that one buffer,
so the comparison reads a tensor against itself and passes anything — a bare ``return out``
included. ``clone_args`` gives each participant its own copy; ``check_correctness`` refuses a pair
of outputs that share memory, in case anything ever bypasses the copy.

numpy stands in for the array leaves: it is real memory with real views, and it takes the same
duck-typed paths as cupy. The torch branch defers to torch's own deepcopy, whose aliasing behaviour
is pinned by the tests at the bottom wherever torch is installed.
"""

from __future__ import annotations

import numpy
import pytest
from fake_torch import FakeOutOfMemoryError, make_fake_torch, refuse_memory

from swe_kernel_bench_harness import bench_utils
from swe_kernel_bench_harness.bench_utils import _shares_memory, check_correctness, clone_args


class _FakeSparse:
    """A sparse matrix as both helpers see one: a ``format`` naming its component arrays, and a
    ``copy()`` that copies all of them, as scipy.sparse and cupyx.scipy.sparse do."""

    def __init__(self, data, indices, indptr, shape=(3, 3)):
        self.format = "csr"
        self.data, self.indices, self.indptr = data, indices, indptr
        self.shape = shape
        self.dtype = data.dtype

    def copy(self):
        return _FakeSparse(self.data.copy(), self.indices.copy(), self.indptr.copy(), self.shape)


def _sparse():
    return _FakeSparse(numpy.array([1.0, 2.0]), numpy.array([0, 2]), numpy.array([0, 1, 2, 2]))


# --- clone_args ----------------------------------------------------------------------

def test_every_array_leaf_is_copied_and_containers_rebuilt():
    inputs = {"out": numpy.zeros(4), "pair": (numpy.ones(2), [numpy.arange(3.0)])}
    copied = clone_args(inputs)

    assert not _shares_memory(inputs, copied)
    assert isinstance(copied["pair"], tuple) and isinstance(copied["pair"][1], list)
    copied["out"][:] = 7.0
    assert inputs["out"].sum() == 0.0               # a write to the copy never reaches the original


def test_values_without_memory_are_passed_through():
    """Nothing to isolate in an immutable value, so the copy is the value itself."""
    marker = object()
    inputs = {"n": 3, "scale": 0.5, "name": "uint32", "flag": True, "none": None, "opaque": marker}
    copied = clone_args(inputs)

    assert copied == inputs and copied["opaque"] is marker
    assert copied is not inputs                       # the container itself is still rebuilt


def test_an_array_keeps_its_memory_layout():
    """A kernel reading a Fortran-ordered array through its raw pointer needs a Fortran copy."""
    fortran = numpy.asfortranarray(numpy.arange(6.0).reshape(2, 3))
    (copied,) = clone_args((fortran,))
    assert copied.flags.f_contiguous and numpy.array_equal(copied, fortran)


def test_a_sparse_matrix_is_copied_component_by_component():
    sparse = _sparse()
    (copied,) = clone_args((sparse,))

    assert copied is not sparse
    assert not _shares_memory(sparse, copied)
    assert numpy.array_equal(copied.indices, sparse.indices)


# --- the shared-memory guard ---------------------------------------------------------

def test_views_of_one_buffer_share_memory_even_where_they_do_not_overlap():
    """The question is whether one participant's output can be the other's, so any shared buffer
    counts — not only the bytes two views happen to cover."""
    buffer = numpy.arange(8.0)
    assert _shares_memory(buffer[:4], buffer[4:])
    assert _shares_memory({"out": buffer}, (numpy.zeros(1), buffer[2:]))


def test_separate_buffers_do_not_share_memory():
    assert not _shares_memory(numpy.zeros(4), numpy.zeros(4))
    assert not _shares_memory(_sparse(), _sparse())


def test_sparse_matrices_are_checked_through_their_components():
    sparse = _sparse()
    assert _shares_memory(sparse, sparse)
    assert _shares_memory(sparse.data, sparse)


def test_an_empty_or_unreadable_leaf_shares_nothing():
    """An empty array occupies no bytes, and a leaf with no readable buffer cannot be shown to share
    one: neither may fail a comparison it has no part in."""
    assert not _shares_memory(numpy.zeros(0), numpy.zeros(4))
    assert not _shares_memory(1.0, 1.0)
    assert not _shares_memory(object(), None)


def test_numpy_scalars_never_share_memory():
    """A numpy scalar exposes a temporary buffer whose address is reused, so two distinct scalars
    would otherwise read as one buffer and fail a correct output."""
    assert not _shares_memory((numpy.float64(3.0), numpy.True_), (numpy.float64(3.0), numpy.True_))


def test_check_correctness_fails_outputs_that_share_memory_and_says_why():
    """Torch is not needed to reach this verdict: the guard runs before any conversion."""
    out = numpy.arange(4.0)
    result = check_correctness(out, out, tolerance_from_reference_only=False)

    assert result["passed"] is False
    assert result["max_abs_error"] == float("inf")
    assert "shares memory with the reference output" in result["error"]


# --- paired timing -------------------------------------------------------------------

@pytest.fixture
def fake_torch(monkeypatch):
    fake = make_fake_torch()
    monkeypatch.setattr(bench_utils, "torch", fake)
    return fake


PAIRED_COUNTS = dict(num_warmup=1, num_iters=2, discard_first=1)


def test_the_second_paired_kernel_never_runs_on_the_first_ones_writes(fake_torch):
    seen_by_b = []

    def overwrite(buffer):
        buffer[:] = -1.0

    def record(buffer):
        seen_by_b.append(buffer.copy())

    bench_utils.benchmark_paired(overwrite, record, lambda index: (numpy.full(4, float(index)),),
                                 **PAIRED_COUNTS)
    # The warmup call aside, each measured call (discarded first included) sees its iteration's
    # input as generated, not A's -1.0.
    assert [values[0] for values in seen_by_b[1:]] == [1.0, 2.0, 3.0]


def test_the_first_paired_kernels_inputs_outlive_the_second_call(fake_torch):
    """B's copy of an address table still points into A's buffers, so they must not be freed
    before B runs."""
    import weakref

    a_inputs, alive_during_b = [], []

    def make_inputs(index):
        buffer = numpy.zeros(4)
        a_inputs.append(weakref.ref(buffer))
        return (buffer,)

    bench_utils.benchmark_paired(lambda buffer: None,
                                 lambda buffer: alive_during_b.append(a_inputs[-1]() is not None),
                                 make_inputs, **PAIRED_COUNTS)
    assert alive_during_b[1:] == [True, True, True]


def test_each_paired_peak_excludes_the_other_kernels_input_set(fake_torch):
    """Both input sets are live through both calls, and a recorded peak means one input set plus
    that kernel's own allocations: the copy's bytes come off both."""
    mib = 1024 ** 2
    allocated_around_the_copy = iter([100 * mib, 150 * mib] * 8)
    fake_torch.cuda.memory_allocated = lambda _device=None: next(allocated_around_the_copy)
    fake_torch.cuda.max_memory_allocated = lambda _device=None: 200 * mib

    stats_a, stats_b = bench_utils.benchmark_paired(
        lambda buffer: None, lambda buffer: None, lambda index: (numpy.zeros(4),), **PAIRED_COUNTS)
    assert stats_a["memory"]["max_peak_mb"] == stats_b["memory"]["max_peak_mb"] == 150.0


def test_a_refused_paired_copy_keeps_its_class(fake_torch, monkeypatch):
    """The driver retimes each impl on its own when the paired loop is refused memory, which it
    decides by the exception's class — so a copy that does not fit must arrive as one."""
    monkeypatch.setattr(bench_utils, "clone_args", refuse_memory)
    with pytest.raises(FakeOutOfMemoryError):
        bench_utils.benchmark_paired(lambda buffer: None, lambda buffer: None,
                                     lambda index: (numpy.zeros(4),), **PAIRED_COUNTS)


# --- torch, where installed ----------------------------------------------------------

@pytest.fixture
def torch():
    torch = pytest.importorskip("torch")
    if bench_utils.torch is None:
        pytest.skip("bench_utils was imported without torch")
    return torch


def test_tensor_views_of_one_buffer_stay_views_of_one_new_buffer(torch):
    """A KV cache split into key and value views must still be one cache in the copy: a kernel that
    writes through one view and reads through the other depends on it."""
    kv_cache = torch.randn(2, 4, 8)
    inputs = {"key_cache": kv_cache[0], "value_cache": kv_cache[1], "strided": kv_cache[:, :, ::2]}
    copied = clone_args(inputs)

    assert _shares_memory(copied["key_cache"], copied["value_cache"])
    assert not _shares_memory(inputs, copied)
    assert copied["value_cache"].storage_offset() == inputs["value_cache"].storage_offset()
    assert copied["strided"].stride() == inputs["strided"].stride()
    assert torch.equal(copied["strided"], inputs["strided"])


def test_a_grad_leaf_stays_a_grad_leaf_when_copied_under_no_grad(torch):
    """The trials copy under torch.no_grad, where a plain clone() drops requires_grad."""
    leaf = torch.randn(3, requires_grad=True)
    with torch.no_grad():
        (copied,) = clone_args([leaf])
    assert copied.is_leaf and copied.requires_grad


def test_a_copy_and_its_original_are_freed_without_the_garbage_collector(torch):
    """Device memory is reclaimed by refcount between trials. A reference cycle in the copy helper
    would hold every original and copy until a collection, which a GPU loop allocating few Python
    objects rarely triggers — the inputs of trial after trial accumulate until a workload OOMs."""
    import gc
    import weakref

    gc.disable()
    try:
        original = torch.zeros(8)
        copied = clone_args({"out": original})["out"]
        original_ref, copied_ref = weakref.ref(original), weakref.ref(copied)
        del original, copied
        assert original_ref() is None and copied_ref() is None
    finally:
        gc.enable()


def test_an_output_with_autograd_history_is_copied(torch):
    """A forward+backward reference returns outputs computed under enable_grad, which torch's own
    deepcopy refuses — fatal on the reference path if not handled."""
    x = torch.randn(4)
    with torch.enable_grad():
        leaf = x.detach().requires_grad_(True)
        output = leaf * 2
    with torch.no_grad():
        (copied,) = clone_args((output,))
    assert torch.equal(copied, output.detach())
    assert not _shares_memory(copied, output)


def test_an_out_buffer_task_no_longer_passes_a_no_op(torch):
    def fill(out, x):
        out.copy_(x * 2)
        return out

    def no_op(out, x):
        return out

    inputs = {"out": torch.zeros(16), "x": torch.randn(16)}
    reference_out = clone_args(bench_utils.invoke(fill, clone_args(inputs)))

    assert check_correctness(reference_out, bench_utils.invoke(fill, clone_args(inputs)),
                             tolerance_from_reference_only=False)["passed"]
    assert not check_correctness(reference_out, bench_utils.invoke(no_op, clone_args(inputs)),
                                 tolerance_from_reference_only=False)["passed"]
