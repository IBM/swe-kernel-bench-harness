# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Installed harness distributions retain their declared license and notice."""

from importlib.metadata import distribution
from pathlib import Path


def test_installed_distribution_preserves_legal_documents():
    installed_distribution = distribution("swe-kernel-bench-harness")
    assert installed_distribution.metadata["License-Expression"] == "Apache-2.0"
    declared_files = set(installed_distribution.metadata.get_all("License-File", []))
    assert {"LICENSE", "NOTICE"} <= declared_files
    packaged_files = {
        filepath.as_posix().split(".dist-info/licenses/", 1)[1]: installed_distribution.locate_file(filepath)
        for filepath in installed_distribution.files or []
        if ".dist-info/licenses/" in filepath.as_posix()
    }
    assert declared_files <= packaged_files.keys()
    repository_root = Path(__file__).parents[1]
    for filename in declared_files:
        assert packaged_files[filename].read_bytes() == (repository_root / filename).read_bytes()
