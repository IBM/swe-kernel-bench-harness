"""The worker CLI parses explicit source compilation modes."""

from swe_kernel_bench_harness import node_driver_wrapper


def _parse(monkeypatch, argv_tail):
    monkeypatch.setattr(node_driver_wrapper.sys, "argv", ["driver", *argv_tail])
    return node_driver_wrapper._parse_args()


def test_parse_narrows_source_compile_modes_from_a_comma_list(monkeypatch):
    config = _parse(monkeypatch, ["--entry", "e/1_0", "--impl", "target",
                                  "--results-dir", "/tmp/r", "--source-baseline", "compile_default",
                                  "--source-type", "pytorch",
                                  "--source-compile-modes", "compile_default"])
    assert config.source_compile_modes == ["compile_default"]


def test_parse_leaves_source_compile_modes_none_when_the_flag_is_absent(monkeypatch):
    config = _parse(monkeypatch, ["--entry", "e/1_0", "--impl", "target",
                                  "--results-dir", "/tmp/r", "--source-baseline", "compile_default",
                                  "--source-type", "pytorch"])
    assert config.source_compile_modes is None
