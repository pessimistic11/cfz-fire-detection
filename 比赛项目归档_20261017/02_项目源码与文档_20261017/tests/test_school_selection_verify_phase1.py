from pathlib import Path

import pytest

from scripts.school_selection.verify_phase1 import verify


def test_verify_phase1_rejects_missing_root():
    with pytest.raises(FileNotFoundError):
        verify(Path("__definitely_missing_school_selection_phase1_root__"))
