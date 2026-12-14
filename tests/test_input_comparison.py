"""Unit tests for the structural comparison behind the seed-variance probe.

``inputs_vary_across_seeds`` decides whether an entry's ``generate_inputs`` actually varies its
inputs with the seed — the one guard that an output-memoizing implementation cannot be timed
against a cache hit. Deciding it means comparing two arbitrary input structures, and the array
library is the entry's choice: numpy, cupy, torch, a sparse matrix, a plain scalar, or a type this
module has never seen. So the comparison is *total* — every leaf either decides or reports itself
undecidable — and the undecidable verdict propagates as ``None`` all the way out to the driver,
which records it on the workload (``inputs_uncomparable``) rather than abandoning the measurement.

torch is not a core dependency, so nothing here may require it; the one test that needs a memory
refusal to have a class uses the stand-in from ``fake_torch``.
"""

from __future__ import annotations

import numpy
import pytest

from swe_kernel_bench_harness import bench_utils
from swe_kernel_bench_harness.bench_utils import _args_equal, inputs_vary_across_seeds

from fake_torch import FakeOutOfMemoryError, make_fake_torch


class _Opaque:
    """A type whose ``==`` refuses to answer — the shape of every input the comparison cannot
    decide, whatever the actual library."""

    def __eq__(self, other):
        raise NotImplementedError("comparison is not implemented for this type")

    __hash__ = None


class _FakeSparse:
    """A sparse matrix as the comparison must handle one: identified by ``format``, valued by its
    component arrays, and with ``==`` unusable.

    scipy is not a dependency of this package, so a real ``coo_matrix`` is unavailable here; what
    the comparison relies on is exactly the interface below.
    """

    def __init__(self, data, row, col, shape=(4, 4)):
        self.format = "coo"
        self.data = numpy.asarray(data)
        self.row = numpy.asarray(row)
        self.col = numpy.asarray(col)
        self.shape = shape
        self.dtype = self.data.dtype

    @property
    def nnz(self):
        return len(self.data)

    def __eq__(self, other):
        raise NotImplementedError("sparse == sparse is not elementwise")

    __hash__ = None


def _sparse(data=(1.0, 2.0), row=(0, 1), col=(1, 2), shape=(4, 4)):
    return _FakeSparse(data, row, col, shape)


# --- arrays ---------------------------------------------------------------------------

def test_arrays_are_compared_elementwise():
    """``a == b`` on an array is elementwise, so a bare ``bool()`` of it raises rather than
    answering; shape and dtype decide before any comparison is attempted."""
    assert _args_equal(numpy.arange(4.0), numpy.arange(4.0)) is True
    assert _args_equal(numpy.arange(4.0), numpy.arange(4.0) + 1) is False
    assert _args_equal(numpy.zeros(4), numpy.zeros(5)) is False
    assert _args_equal(numpy.zeros(4, dtype=numpy.float32),
                       numpy.zeros(4, dtype=numpy.float64)) is False


# --- the undecidable verdict ---------------------------------------------------------

def test_an_uncomparable_leaf_is_undecided_not_equal():
    assert _args_equal(_Opaque(), _Opaque()) is None


def test_a_definite_mismatch_outranks_an_undecidable_sibling():
    """Three-valued AND: a part that definitely differs settles the whole structure, so an
    undecidable part alongside it cannot soften the answer to None."""
    assert _args_equal({"x": numpy.zeros(4), "opaque": _Opaque()},
                       {"x": numpy.ones(4), "opaque": _Opaque()}) is False


def test_one_undecidable_part_leaves_the_whole_undecided():
    """The converse, and the reason ``all_verified`` cannot serve here: it drops unknowns, which
    would report this structure as equal on the strength of the parts that did compare."""
    assert _args_equal({"x": numpy.zeros(4), "opaque": _Opaque()},
                       {"x": numpy.zeros(4), "opaque": _Opaque()}) is None


def test_structural_differences_decide_before_any_leaf_is_touched():
    """Differing keys or lengths are a difference in themselves — decided without comparing the
    members, so an uncomparable member cannot make them undecidable."""
    assert _args_equal({"x": _Opaque()}, {"y": _Opaque()}) is False
    assert _args_equal((_Opaque(),), (_Opaque(), _Opaque())) is False


# --- sparse matrices -----------------------------------------------------------------

def test_sparse_matrices_compare_by_their_component_arrays():
    assert _args_equal(_sparse(), _sparse()) is True
    assert _args_equal(_sparse(data=(1.0, 2.0)), _sparse(data=(1.0, 3.0))) is False
    assert _args_equal(_sparse(col=(1, 2)), _sparse(col=(1, 3))) is False


def test_sparse_shape_and_occupancy_decide_first():
    assert _args_equal(_sparse(shape=(4, 4)), _sparse(shape=(8, 8))) is False
    assert _args_equal(_sparse(data=(1.0, 2.0), row=(0, 1), col=(1, 2)),
                       _sparse(data=(1.0,), row=(0,), col=(1,))) is False


def test_a_sparse_matrix_and_a_dense_array_are_not_equal():
    """Only one side decomposes, which is a difference — not a reason to compare the sparse
    matrix's ``==``, which is not elementwise."""
    assert _args_equal(_sparse(), numpy.zeros((4, 4))) is False


def test_a_sparse_matrix_never_reaches_the_dense_array_branch():
    """It carries ``.shape`` and ``.dtype``, so the duck-typed array branch would accept it and
    then evaluate ``(a == b).all()``, which sparse does not define. Reaching it would surface as
    None (undecidable) rather than the True the components establish."""
    assert _args_equal(_sparse(), _sparse()) is True


# --- what the driver reads -----------------------------------------------------------

def test_a_varying_generator_is_reported_varying():
    counter = iter(range(10))
    assert inputs_vary_across_seeds(lambda _index: (next(counter),)) is True


def test_a_seed_independent_generator_of_arrays_is_flagged_not_crashed():
    """A generator with its own fixed RandomState never varies by index. The answer is False — the
    entry is reported un-protectable — not an exception that would fail the whole benchmark job and
    lose its timings."""
    def make_inputs(_index: int):
        return {"x": numpy.random.RandomState(0).rand(8), "flag": True}

    assert inputs_vary_across_seeds(make_inputs) is False


def test_an_uncomparable_input_type_leaves_the_question_open():
    """Neither True nor False: nothing was learned about the inputs, so the driver must warn that
    the workload's numbers are not established as cache-proof instead of asserting either."""
    assert inputs_vary_across_seeds(lambda _index: {"x": _Opaque()}) is None


def test_one_undecidable_sample_among_varying_ones_still_reports_varying():
    """Variance needs one witness, and an undecidable sample cannot retract it."""
    def make_inputs(index: int):
        return {"x": numpy.full(4, float(index)), "opaque": _Opaque()}

    assert inputs_vary_across_seeds(make_inputs) is True


# --- the one exception to totality ---------------------------------------------------

def test_a_memory_refusal_inside_a_comparison_propagates(monkeypatch):
    """A refusal is a fact about these shapes, which the caller attributes to the workload — not an
    undecidable comparison. Swallowing it as None would report an OOM as an uncomparable type."""
    monkeypatch.setattr(bench_utils, "torch", make_fake_torch())

    class _Refuses:
        def __eq__(self, other):
            raise FakeOutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        __hash__ = None

    with pytest.raises(FakeOutOfMemoryError):
        _args_equal({"x": _Refuses()}, {"x": _Refuses()})
