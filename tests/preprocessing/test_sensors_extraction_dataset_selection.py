"""Tests for extract_epochs' dataset selection.

The registry logic runs without touching a device file; the tests that need
real ICL signal are skip-guarded by the ``icl_data_root`` fixture.
"""

import warnings

import pytest

from riseup.preprocessing import datasets, sensors_extraction
from riseup.preprocessing.datasets.axivity import adapt, synthetic


# --- the dataset registry ---------------------------------------------------


def test_registry_resolves_icl_lazily():
    adapter = datasets.get_adapter("axivity")
    assert adapter.name == "axivity"
    assert hasattr(adapter.fetch, "fetch_subject")
    assert hasattr(adapter.adapt, "adapt_subject")


def test_registry_rejects_a_dataset_without_an_adapter():
    # A declared placeholder: its package exists, but it has no fetch/adapt pair yet.
    with pytest.raises(ValueError, match="no fetch/adapt adapter registered"):
        datasets.get_adapter("fitbit_export")


def test_importing_datasets_pulls_in_no_cohort_dependencies():
    # The point of lazy resolution: importing the
    # package must not load a cohort's heavyweight deps. Checked against the
    # module's real import list rather than its prose.
    import ast
    import pathlib

    tree = ast.parse(pathlib.Path(datasets.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= {"importlib", "types"}, (
        f"datasets/__init__.py must stay dependency-free; it imports {sorted(imported)}"
    )


# --- dataset selection ------------------------------------------------------


def test_unknown_dataset_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="no fetch/adapt adapter registered"):
        sensors_extraction.extract_epochs(
            tmp_path, "sub-001", participant_id=1, source="icl_raw", dataset="nope",
        )


def test_dataset_is_required():
    # Deliberately not defaulted: silently running the Axivity adapter against
    # another cohort's root is exactly what a default would invite.
    import inspect

    param = inspect.signature(sensors_extraction.extract_epochs).parameters["dataset"]
    assert param.default is inspect.Parameter.empty


# --- against real data ------------------------------------------------------


def test_provenance_records_how_the_derivative_was_made(icl_data_root):
    result = sensors_extraction.extract_epochs(
        icl_data_root, "sub-001", participant_id=1, source="icl_raw",
        dataset="axivity", resample_hz=None,
    )
    assert result["provenance"]["dataset"] == "axivity"


def test_pipeline_output_passes_the_conformance_gate(icl_data_root):
    # extract_epochs runs the gate itself before returning; this asserts the
    # real pipeline's live output actually satisfies it, rather than trusting
    # that the call is present.
    from riseup.preprocessing import schema

    result = sensors_extraction.extract_epochs(
        icl_data_root, "sub-001", participant_id=1, source="icl_raw",
        dataset="axivity", resample_hz=None,
    )
    schema.assert_canonical_epochs(result["epochs"])


def test_the_happy_path_emits_no_deprecation_warning(icl_data_root):
    # A guard against a deprecated dependency call creeping back into the one
    # path every run takes. Inherited from the deleted legacy suite, where it
    # asserted the default route was notice-free; the notices are gone, the
    # guard is still worth keeping.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        sensors_extraction.extract_epochs(
            icl_data_root,
            "sub-001",
            participant_id=1,
            source="icl_raw",
            dataset="axivity",
            metrics="enmo",
        )

    assert [w for w in record if issubclass(w.category, DeprecationWarning)] == []


# --- source: derived from the dataset, overridable by the caller ------------


#: Two days at the ICL nominal rate -- enough for HDCZA's noon-to-noon day
#: windowing to have a window at all, which a short fixture does not.
_N_SAMPLES = int(synthetic.DEFAULT_SAMPLE_RATE_HZ * 3600 * 24 * 2)


def _synthetic_subject(monkeypatch, **make_kwargs):
    """Point extract_epochs at a synthetic subject, with no file on disk."""
    sessions = synthetic.make_subject(n_samples=_N_SAMPLES, **make_kwargs)
    monkeypatch.setattr(
        sensors_extraction, "_read_subject", lambda *a, **k: adapt.adapt_subject(sessions)
    )


def test_source_defaults_to_what_the_adapter_derived(monkeypatch):
    # The dataset knows its own acronym and device; a caller restating them is
    # a caller who can get them wrong.
    _synthetic_subject(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sensors_extraction.extract_epochs(
            "/nonexistent", "sub-001", participant_id=1, dataset="axivity", metrics="enmo"
        )
    assert (result["epochs"]["source"] == "icl_AX6").all()


def test_an_explicit_source_still_wins(monkeypatch):
    _synthetic_subject(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = sensors_extraction.extract_epochs(
            "/nonexistent", "sub-001", participant_id=1, dataset="axivity",
            source="something_else", metrics="enmo",
        )
    assert (result["epochs"]["source"] == "something_else").all()


def test_an_underivable_source_raises_rather_than_defaulting(monkeypatch):
    # source is non-nullable on every canonical table, so an unknown provenance
    # has to surface here -- where the subject can be named -- rather than as a
    # placeholder nobody can trace, or as a schema error several stages later.
    _synthetic_subject(monkeypatch, dataset_acronym=None)
    with pytest.raises(ValueError, match="no source could be determined"):
        sensors_extraction.extract_epochs(
            "/nonexistent", "sub-001", participant_id=1, dataset="axivity", metrics="enmo"
        )
