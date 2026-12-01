"""Saving a page's tables into the dataset root: the one writer of ``extracts/``."""

from __future__ import annotations

import pytest

from riseup.viz import extracts


def test_an_extract_lands_in_its_tabs_folder(tmp_path):
    written = extracts.save_extract(b"zip", tmp_path, tab=extracts.TAB_COHORT, name="kohorte_2026")
    assert written == tmp_path / "extracts" / "cohort" / "kohorte_2026.zip"
    assert written.read_bytes() == b"zip"


def test_nothing_is_replaced_unless_asked(tmp_path):
    extracts.save_extract(b"first", tmp_path, tab=extracts.TAB_COHORT, name="kohorte")
    with pytest.raises(extracts.ExtractExistsError, match="already saved"):
        extracts.save_extract(b"second", tmp_path, tab=extracts.TAB_COHORT, name="kohorte")
    written = extracts.save_extract(b"second", tmp_path, tab=extracts.TAB_COHORT, name="kohorte", overwrite=True)
    assert written.read_bytes() == b"second"


@pytest.mark.parametrize("name", ["", "two words", "../outside", "kohorte.zip"])
def test_a_name_that_is_no_file_name_is_refused(tmp_path, name):
    with pytest.raises(ValueError):
        extracts.save_extract(b"zip", tmp_path, tab=extracts.TAB_COHORT, name=name)
    assert not (tmp_path / "extracts").exists()


def test_a_tab_that_saves_no_tables_is_refused(tmp_path):
    with pytest.raises(ValueError, match="tab must be one of"):
        extracts.save_extract(b"zip", tmp_path, tab="recording", name="kohorte")
