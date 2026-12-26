"""Unit tests for ``riseup.viz.views.dataset`` -- tab 0's capability report.

The tests are written against the **stranger root** (``_fixtures.py``) rather
than the four roots on a developer's disk, which is the point: a report that
only works on the cohorts we happen to hold is the failure this module exists
to prevent. The real roots appear at the end, as a regression suite that skips
when they are absent.
"""

from __future__ import annotations

import json

import inspect
import os
import pathlib

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.io import results
from riseup.experiments import specs
from riseup.models.data import normalise
from riseup.models.io import artifacts
from riseup.models.io import runs
from riseup.preprocessing import schema
from riseup.preprocessing.datasets import layout
from riseup.preprocessing.io import canonical
from riseup.preprocessing.outcomes import labels as labels_io
from riseup.preprocessing.outcomes import split_files
from riseup.viz import extracts
from riseup.viz import figures
from riseup.viz.views import cohort
from riseup.viz.views import dataset as view
from riseup.viz.views import preprocess as pp

from . import _fixtures as fx

#: Every folder the on-disk specification puts at a root beside the canonical store, each
#: name taken from the module that writes it.
SPECIFIED_ROOT_FOLDERS: tuple[str, ...] = (
    layout.SOURCEDATA_DIR,
    canonical.FEATURES_DIRNAME,
    labels_io.LABELS_DIRNAME,
    split_files.SPLITS_DIRNAME,
    runs.RUNS_DIRNAME,
    artifacts.MODELS_DIRNAME,
    normalise.NORMALISATION_DIRNAME,
    results.ANALYSIS_DIR,
    specs.SPECS_DIRNAME,
    figures.FIGURES_DIRNAME,
    extracts.EXTRACTS_DIRNAME,
)


def _caps(report) -> dict[str, view.Capability]:
    return {c.name: c for c in view.capabilities(report)}


# --- the stranger root, described whole ------------------------------------


def test_a_stranger_root_is_described_without_naming_the_cohort(tmp_path):
    """Every field answered, on a cohort this package has never seen."""
    root = fx.write_root(tmp_path / "nk")
    report = view.describe_root(root)

    assert report.acronym == fx.ACRONYM
    assert report.tabular_format == "parquet"
    assert report.n_participants_supplied == 6
    assert report.n_participants_in_store == 6
    assert report.participants_filename == "participants.parquet"
    assert {e.state for e in report.table_states} == {canonical.STATE_COMPLETE}
    assert report.store_bytes and report.store_bytes > 0

    caps = _caps(report)
    for available in (
        view.CAN_VIEW,
        view.CAN_VIEW,
        view.CAN_FEATURES,
        view.CAN_COHORT,
    ):
        assert caps[available].available is True, available
    # This cohort supplied no labels -- an ordinary state, which must come with
    # a reason rather than a blank. It ships no raw signal beside finished
    # tables, so building them is not listed at all (the test below).
    assert caps[view.CAN_LABELS].available is False
    assert caps[view.CAN_LABELS].reason
    assert view.CAN_BUILD not in caps


def test_the_report_is_pure_data_with_nothing_formatted(tmp_path):
    """Counts come back as integers, so the disclosure floor stays the renderer's.

    If this module returned ``"≤20"`` the caller could not aggregate, and the
    floor would be applied twice or not at all.
    """
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    assert isinstance(report.n_participants_supplied, int)
    assert isinstance(report.n_participants_in_store, int)
    assert report.n_participants_supplied < schema.DISCLOSURE_FLOOR  # 6 people
    assert "<" not in str(report.n_participants_supplied)


# --- absence must not look like data ---------------------------------------


def test_an_all_null_channel_is_reported_empty_rather_than_available(tmp_path):
    """The declared channel set means presence tells a reader nothing.

    This cohort's device has no accelerometer. ``enmo`` is a column on every
    row regardless, so reporting the column list would present it as an
    available signal. Only a value makes a channel available.
    """
    report = view.describe_root(fx.write_root(tmp_path / "nk"))

    for channel in fx.POPULATED_CHANNELS:
        assert channel in report.populated_epoch_columns
    for channel in fx.UNPOPULATED_CHANNELS:
        assert channel in report.empty_epoch_columns
        assert channel not in report.populated_epoch_columns


@pytest.mark.parametrize("tabular_format", ["parquet", "tsv"])
def test_a_channel_the_first_participant_lacks_is_still_reported_populated(tmp_path, tabular_format):
    """Whether a channel carries values is asked of the whole table, not of one person.

    A channel can depend on the device: a tracker with no heart-rate sensor
    leaves `hr_avg` null for its wearer throughout, so the first participant
    the store lists says nothing about whether the cohort holds the channel.
    """
    root = fx.write_root(tmp_path / "root", with_store=False, tabular_format=tabular_format)
    ids = fx.participant_ids(6)
    tables = fx.make_tables(ids)
    canonical.write_canonical_tables(tables, root)
    first = str(canonical.cohort_participants(root, "epochs", epoch_length_s=60)["participant_id"].iloc[0])
    epochs = tables["epochs"]
    epochs.loc[epochs["participant_id"] == first, "hr_avg"] = np.nan
    assert epochs.loc[epochs["participant_id"] != first, "hr_avg"].notna().any()
    canonical.write_canonical_tables(tables, root, overwrite=True)

    report = view.describe_root(root)

    assert "hr_avg" in report.populated_epoch_columns, report.empty_epoch_columns
    assert "hr_avg" not in report.empty_epoch_columns
    for channel in fx.UNPOPULATED_CHANNELS:
        assert channel in report.empty_epoch_columns
    assert "hr_avg" in pp.sweepable_signals(root, epoch_length_s=60)


def test_a_root_that_is_not_a_dataset_at_all_is_described_not_refused(tmp_path):
    """The first thing a stranger points the app at is often not a root yet."""
    plain = tmp_path / "just_a_folder"
    plain.mkdir()
    (plain / "notes.txt").write_text("hello", encoding="utf-8", newline="\n")

    report = view.describe_root(plain)

    assert report.description_present is False
    assert report.table_states == ()
    assert report.participants_problems  # said, not raised
    assert "notes.txt" in report.unrecognised_entries
    unavailable = [c for c in view.capabilities(report) if not c.available]
    assert unavailable and all(c.reason for c in unavailable)


def test_root_level_entries_outside_the_specification_are_reported(tmp_path):
    """A real root carries working files nobody wrote down."""
    root = fx.write_root(
        tmp_path / "nk", extra_entries=("vendor_dump.zip", "__pycache__/")
    )
    report = view.describe_root(root)

    assert "vendor_dump.zip" in report.unrecognised_entries
    assert "__pycache__" in report.unrecognised_entries
    # ...and the entries the spec does account for are not reported as strange.
    assert "dataset_description.json" not in report.unrecognised_entries
    assert "wearables" not in report.unrecognised_entries
    assert "participants.parquet" not in report.unrecognised_entries


def test_a_supplied_covariates_table_and_its_dictionary_are_not_reported(tmp_path):
    """``covariates.*`` is a supplied table of the dataset-root specification."""
    root = fx.write_root(
        tmp_path / "nk", extra_entries=("covariates.parquet", "covariates.json", "covariates.xlsx")
    )
    report = view.describe_root(root)

    assert "covariates.parquet" not in report.unrecognised_entries
    assert "covariates.json" not in report.unrecognised_entries
    assert "covariates.xlsx" in report.unrecognised_entries


@pytest.mark.parametrize("folder", SPECIFIED_ROOT_FOLDERS)
def test_a_folder_the_specification_puts_at_the_root_is_not_reported(tmp_path, folder):
    """The outcome contract's folders and the model side's are part of a root.

    Each name comes from the module that writes the folder, so a rename there
    that the Dataset tab does not follow fails here, rather than the reader
    being told their own label files are a stray folder.
    """
    root = fx.write_root(tmp_path / "nk", extra_entries=(f"{folder}/",))
    assert folder not in view.describe_root(root).unrecognised_entries


def test_label_files_and_a_frozen_split_written_by_their_writers_are_not_reported(tmp_path):
    root = fx.write_outcome_root(tmp_path / "root", n_participants=6)
    ids = fx.participant_ids(6)
    split_files.freeze_split(
        root, "nk_v1",
        pd.DataFrame({"participant_id": pd.array(ids, dtype="string"),
                      "pretrain_set": pd.array(["pretrain_fit"] * 3 + ["pretrain_held_out"] * 3, dtype="string")}),
        provenance={},
    )
    assert (root / labels_io.LABELS_DIRNAME).is_dir() and (root / split_files.SPLITS_DIRNAME).is_dir()

    entries = set(view.describe_root(root).unrecognised_entries)

    assert not entries & {labels_io.LABELS_DIRNAME, split_files.SPLITS_DIRNAME}, sorted(entries)


# --- the four store states -------------------------------------------------


def test_a_stale_store_makes_each_table_capability_unavailable_with_a_reason(tmp_path):
    """The state that reads as success must not read as success here.

    A stale table is present and returns rows; the rows are the previous
    build. Offering to explore it would offer superseded data, so the
    capability is refused and the reason names the remedy.
    """
    root = fx.write_root(tmp_path / "nk", stale=True)
    report = view.describe_root(root)

    assert {e.state for e in report.table_states} == {canonical.STATE_STALE}

    caps = _caps(report)
    for name in (
        view.CAN_VIEW,
        view.CAN_VIEW,
        view.CAN_FEATURES,
    ):
        assert caps[name].available is False, name
        assert "previous version" in caps[name].reason


def test_a_root_with_no_store_says_so_rather_than_reporting_a_broken_one(tmp_path):
    root = fx.write_root(tmp_path / "nk", with_store=False)
    caps = _caps(view.describe_root(root))

    assert caps[view.CAN_VIEW].available is False
    assert "no canonical tables yet" in caps[view.CAN_VIEW].reason
    assert caps[view.CAN_VIEW].available is False


def test_a_stale_epochs_resolution_does_not_condemn_a_finished_one(tmp_path):
    """Two resolutions are two tables, so the states are independent."""
    root = fx.write_root(tmp_path / "nk", stale=True)
    # A second resolution, written whole and finished.
    hourly = fx.make_epochs(fx.participant_ids(6), n_days=3, epoch_length_s=3600)
    canonical.write_canonical_tables({"epochs": hourly}, root)

    report = view.describe_root(root)
    assert report.state_of("epochs", 60) == canonical.STATE_STALE
    assert report.state_of("epochs", 3600) == canonical.STATE_COMPLETE


# --- the participants file is not allowed to gate the tab ------------------


def test_a_root_with_no_participants_file_is_still_explorable(tmp_path):
    """``participant_id`` lives in the canonical tables, so exploring works.

    What is lost is cohort grouping and labels -- and nothing else. Refusing
    to write the file is right; refusing to open the tab is not.
    """
    root = fx.write_root(tmp_path / "nk", with_participants=False)
    report = view.describe_root(root)
    caps = _caps(report)

    assert report.participants_filename is None
    assert report.participants_problems
    assert caps[view.CAN_VIEW].available is True
    assert caps[view.CAN_VIEW].available is True
    assert caps[view.CAN_COHORT].available is False


def test_a_long_participants_file_is_conformant_and_groupable(tmp_path):
    """Several rows per participant, keyed by ``session_id``."""
    root = fx.write_root(tmp_path / "nk", n_visits=3)
    report = view.describe_root(root)

    assert report.participants_problems == ()
    assert report.n_participants_rows == 18
    assert report.n_participants_supplied == 6
    assert _caps(report)[view.CAN_COHORT].available is True


def test_identifiers_outside_the_charset_are_counted_and_recoverable(tmp_path):
    """The count is the headline; the values are available for the fix.

    ``schema`` deliberately does not echo offending ids in its error, because
    that text travels. A person repairing their own dataset needs to see them,
    so the report carries both and leaves the reveal to the renderer.
    """
    root = fx.write_root(tmp_path / "nk", illegal_ids=True)
    report = view.describe_root(root)

    assert report.invalid_identifier_count == 3
    assert set(report.invalid_identifiers) == {"NK 01", "NK/02", "NKÖ3"}
    for bad in report.invalid_identifiers:
        assert not schema.ID_PATTERN.fullmatch(bad)


# --- grouping is decided by measurement, never by name ---------------------


def test_a_constant_column_cannot_group_a_cohort(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    # 'rauchstatus' and 'tragestelle' hold one value for everybody.
    assert "rauchstatus" not in report.grouping_candidates
    assert "tragestelle" not in report.grouping_candidates
    # ...while a real two-arm split does group.
    assert "studienarm" in report.grouping_candidates


def test_an_all_null_column_cannot_group_a_cohort(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    assert "serum_marker" not in report.grouping_candidates


def test_a_column_with_one_value_per_participant_cannot_group_a_cohort(tmp_path):
    """A per-person date partitions the cohort into one group each.

    A participants file holding a coverage start and end per person is the
    case: one distinct value per person. The test that catches it has to be cardinality,
    because the *names* are cohort-specific and a stranger's are different
    again.
    """
    root = fx.write_root(tmp_path / "nk", with_participants=False)
    ids = fx.participant_ids(6)
    supplied = pd.DataFrame(
        {
            "participant_id": pd.array(ids, dtype=schema.ID_DTYPE),
            # One distinct value per participant, under a name we invented.
            "erstkontakt": pd.date_range("2026-01-01", periods=6, freq="D"),
        }
    )
    supplied.to_parquet(pathlib.Path(root) / "participants.parquet", index=False)

    report = view.describe_root(root)
    assert report.participants_problems == ()
    assert report.grouping_candidates == ()
    assert _caps(report)[view.CAN_COHORT].available is False


def test_free_text_detection_is_not_a_name_denylist(tmp_path):
    """🛑 The anti-overfit guard, checked on the source rather than the output.

    A denylist drawn from the roots a developer holds protects those roots and
    silently protects nothing on a stranger's. The stranger root's free-text
    columns are what the tests here detect, so naming them in the module is the
    one way to make these tests pass without measuring: this refuses it. The
    same mechanism as the adapters' "must not import a sibling cohort" test;
    the one name set the module may consult is the package's own contract.
    """
    source = inspect.getsource(view) + inspect.getsource(cohort)
    for observed in (fx.FREE_TEXT_COLUMN, fx.MOSTLY_SHORT_FREE_TEXT_COLUMN):
        assert observed not in source, (
            f"{observed!r} is a column of one study's participants file. "
            "Free-text and grouping decisions are made by measurement, never by "
            "name; this list is not a place to add names to make a root behave."
        )
    # The one name set it may consult is this package's own declared contract.
    assert set(cohort.STRUCTURAL_COLUMNS) <= set(schema.PARTICIPANT_DTYPES)


def test_the_module_names_no_cohort_acronym(tmp_path):
    """Nothing branches on which dataset a root is."""
    source = inspect.getsource(view)
    for acronym in (fx.ACRONYM, '"aou"', "'aou'", '"icl"'):
        assert acronym not in source, acronym


# --- reading the description -----------------------------------------------


def test_an_unrecognised_deployment_regime_is_reported_not_raised(tmp_path):
    """One unreadable key must not cost the reader the other findings.

    ``dataset_deployment_regime`` raises on a value nobody recognises -- by
    design, so a typo cannot come back as "no opinion". Tab 0 has to survive
    that and keep describing the root.
    """
    root = fx.write_root(tmp_path / "nk")
    description = pathlib.Path(root) / "dataset_description.json"
    description.write_text(
        description.read_text(encoding="utf-8").replace(
            '"TabularFileFormat": "parquet"',
            '"TabularFileFormat": "parquet",\n  "DeploymentRegime": "episodal"',
        ), encoding="utf-8", newline="\n"
    )

    report = view.describe_root(root)

    assert report.deployment_regime is None
    assert any("episodal" in p for p in report.description_problems)
    # ...and everything else still came back.
    assert report.n_participants_supplied == 6
    assert {e.state for e in report.table_states} == {canonical.STATE_COMPLETE}


def test_an_undeclared_deployment_regime_is_a_legitimate_state(tmp_path):
    """Absent is not a problem: a regime has to be earned by observation."""
    report = view.describe_root(fx.write_root(tmp_path / "nk", declare_regime=False))
    assert report.deployment_regime is None
    assert report.description_problems == ()
    assert "DeploymentRegime" in report.missing_description_keys


def test_a_declared_regime_is_read_back(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk", declare_regime=True))
    assert report.deployment_regime == "episodic"
    assert "DeploymentRegime" not in report.missing_description_keys
    # Named as a kind of deployment, not as a bare adjective.
    assert "(episodic deployment)" in " ".join(view.description_words(report))


def test_a_missing_riseup_version_is_not_said(tmp_path):
    """Nothing needs it and a reader can do nothing about it, so "Not given" leaves it out."""
    root = fx.write_root(tmp_path / "nk")
    path = root / "dataset_description.json"
    description = json.loads(path.read_text(encoding="utf-8"))
    del description["RISEUPVersion"], description["License"]
    path.write_text(json.dumps(description), encoding="utf-8", newline="\n")
    report = view.describe_root(root)
    assert "RISEUPVersion" in report.missing_description_keys
    needed, optional = view.missing_description_words(report)
    assert "RISE UP version" not in needed + optional
    assert "licence" in optional


def test_a_missing_short_name_is_needed_on_every_folder(tmp_path):
    """Device commands' folder checks require it, and no experiment runs without it, recordings or none."""
    root = fx.write_root(tmp_path / "nk")
    path = root / "dataset_description.json"
    description = json.loads(path.read_text(encoding="utf-8"))
    del description["Acronym"], description["TabularFileFormat"]
    path.write_text(json.dumps(description), encoding="utf-8", newline="\n")
    for _ in range(2):
        needed, optional = view.missing_description_words(view.describe_root(root))
        assert needed == ("short name", "table format") and "short name" not in optional
        recording = root / "sourcedata" / "sub-001" / "wearable" / "rec.cwa"
        recording.parent.mkdir(parents=True, exist_ok=True)
        recording.write_bytes(b"")


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_short_name_is_missing_as_the_folder_check_reads_it(tmp_path, blank):
    """A blank ``Acronym`` names no study on a row (``provenance.compose_source``) and the folder check refuses it,
    so the tab lists it as missing and does not show it as the short name."""
    from riseup.preprocessing.datasets import compliance

    root = fx.write_root(tmp_path / "nk")
    path = root / "dataset_description.json"
    description = json.loads(path.read_text(encoding="utf-8"))
    description["Acronym"] = blank
    path.write_text(json.dumps(description), encoding="utf-8", newline="\n")
    report = view.describe_root(root)
    assert report.acronym is None and "Acronym" in report.missing_description_keys
    needed, _ = view.missing_description_words(report)
    assert "short name" in needed
    assert not any("short name" in w for w in view.description_words(report))
    [check] = [c for c in compliance.check_dataset_description(root) if c.name == "dataset_description.json"]
    assert check.status == compliance.FAIL  # the folder check reads it the same way


def test_building_reads_as_a_rebuild_once_the_tables_are_finished(tmp_path):
    """The capability keeps its name; only its line under "You can:" says rebuild, where the tables are finished."""
    finished = view.describe_root(fx.write_root(tmp_path / "nk"))
    empty = view.describe_root(fx.write_root(tmp_path / "none", with_store=False))
    build = view.Capability(view.CAN_BUILD, True)
    assert view.all_tables_finished(finished) and not view.all_tables_finished(empty)
    assert view.available_words(build, finished).startswith(view.CAN_REBUILD_WORDS)
    assert view.available_words(build, empty).startswith(view.CAN_BUILD)


def test_a_caveated_capability_is_marked_and_its_note_led_by_the_mark(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    features = view.Capability(view.CAN_FEATURES, True)
    assert view.available_words(features, report).startswith(view.CAN_FEATURES + view.CAVEAT_MARK + " · ")
    assert view.caveat_words(features) == view.CAVEAT_MARK + " " + view.CAVEATS[view.CAN_FEATURES]
    assert view.caveat_words(view.Capability(view.CAN_VIEW, True)) is None
    assert view.CAVEAT_MARK not in view.available_words(view.Capability(view.CAN_VIEW, True), report)


# --- addressing the root ---------------------------------------------------


def test_a_bucket_uri_without_a_filesystem_raises_naming_the_fix():
    """The bucket-URI defect, re-tested at a new call site.

    A ``gs://`` root fed to ``pathlib`` collapses to a relative local path and
    comes back as a *missing file*, which sends a reader hunting for something
    sitting exactly where they put it. The refusal has to name the fix.
    """
    with pytest.raises(ValueError, match="filesystem="):
        view.describe_root("gs://example-bucket")


# --- the real roots, as a regression suite ---------------------------------

REAL_ROOTS = ("data/ICL", "data/AoU", "data/E4", "data/EP")


@pytest.mark.parametrize("root", REAL_ROOTS)
def test_every_real_root_is_described_self_consistently(root):
    """Not the specification -- the regression suite. Skips when absent."""
    path = pathlib.Path(root)
    if not path.is_dir():
        pytest.skip(f"needs the local study root {root}, which the public tree leaves out")

    report = view.describe_root(path)
    caps = view.capabilities(report)

    assert report.root
    assert {c.name for c in caps}, "a report must always yield capabilities"
    for capability in caps:
        # The rule the whole report exists for: never a dead end.
        assert capability.available or capability.reason, capability.name
    for entry in report.table_states:
        assert entry.state in canonical.CANONICAL_TABLE_STATES
    if report.n_participants_in_store is not None:
        assert report.n_participants_in_store >= 0


# --- a root that is not a folder -------------------------------------------


def test_a_path_with_no_folder_behind_it_is_reported_as_exactly_that(tmp_path):
    """🛑 The report must not describe a folder that is not there.

    Before this, a path that did not exist was measured like any other: the
    reader got eight things this dataset could not do, one of them carrying
    `[Errno 2] No such file or directory` from a reader that had gone looking
    for a participants file. None of it was actionable and the one fact that
    mattered was not among it.
    """
    report = view.describe_root(tmp_path / "not-here")

    assert report.root_kind == view.ROOT_MISSING
    assert report.table_states == ()
    assert report.participants_problems == ()

    caps = view.capabilities(report)
    assert len(caps) == 1
    assert caps[0].available is False
    assert caps[0].cause == view.CAUSE_ROOT
    assert "no folder" in caps[0].reason
    assert "Errno" not in caps[0].reason


def test_a_path_naming_a_file_does_not_raise(tmp_path):
    """It used to: one of the readers below raises `NotADirectoryError`.

    On a page that is a traceback in front of a researcher, so the kind of the
    root is settled before anything tries to read inside it.
    """
    a_file = tmp_path / "participants.csv"
    a_file.write_text("participant_id\nsub-001\n", encoding="utf-8", newline="\n")

    report = view.describe_root(a_file)

    assert report.root_kind == view.ROOT_NOT_A_DIRECTORY
    assert view.capabilities(report)[0].cause == view.CAUSE_ROOT


# --- one job, not five refusals --------------------------------------------


def test_capabilities_blocked_by_one_thing_are_grouped_under_it(tmp_path):
    """A folder with no tables blocks several things for a single reason."""
    report = view.describe_root(fx.write_root(tmp_path / "nk", with_store=False))
    groups = view.unlocks(view.capabilities(report))

    canonical_group = [g for g in groups if g.cause == view.CAUSE_CANONICAL]
    assert len(canonical_group) == 1
    assert canonical_group[0].names == (view.CAN_VIEW, view.CAN_FEATURES)
    assert canonical_group[0].remedy == view.REMEDIES[view.CAUSE_CANONICAL]


def test_a_capability_nothing_would_unlock_is_in_no_group(tmp_path):
    """Grouping offers a job; where there is no job it must not invent one.

    A participants file with no column that divides the cohort is a fact about
    the spreadsheet with nothing to add to the folder, so it is reported as a
    fact and not as a task.
    """
    root = fx.write_root(tmp_path / "nk", with_participants=False)
    supplied = pd.DataFrame({
        "participant_id": pd.array(fx.participant_ids(6), dtype=schema.ID_DTYPE),
        "erstkontakt": pd.date_range("2026-01-01", periods=6, freq="D"),
    })
    supplied.to_parquet(pathlib.Path(root) / "participants.parquet", index=False)
    caps = view.capabilities(view.describe_root(root))
    [cohort_cap] = [c for c in caps if c.name == view.CAN_COHORT]

    assert cohort_cap.available is False
    assert cohort_cap.cause is None
    assert all(view.CAN_COHORT not in group.names for group in view.unlocks(caps))


def test_a_participants_file_with_no_labels_is_offered_a_label_file_to_make(tmp_path):
    """Labels are made from a participants column (Study design's step ② Labels), so that is the job, named as Study
    design names it: its step bar's word and its heading, so a section renamed there renames the job too."""
    from riseup.viz.views import study_design
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    caps = view.capabilities(report)
    [labels] = [c for c in caps if c.name == view.CAN_LABELS]

    assert labels.available is False
    assert labels.cause == view.CAUSE_LABELS
    [group] = [g for g in view.unlocks(caps) if g.cause == view.CAUSE_LABELS]
    assert "**Study design**" in group.remedy
    assert f"② **{study_design.STEP_TITLES[1]}**" in group.remedy
    assert study_design.PANE_TITLES[2] in group.remedy and "The outcome" not in group.remedy
    assert view.WHERE[view.CAN_LABELS] == "Study design"


def test_with_no_participants_file_labels_wait_on_it_beside_the_cohort(tmp_path):
    """A label file is made from the participants file, so both wait on that one job."""
    report = view.describe_root(fx.write_root(tmp_path / "nk", with_participants=False))
    assert report.participants_present is False
    groups = view.unlocks(view.capabilities(report))
    [group] = [g for g in groups if g.cause == view.CAUSE_PARTICIPANTS]

    assert group.names == (view.CAN_COHORT, view.CAN_LABELS)
    assert group.summary == f"{view.CAN_COHORT}, and {view.CAN_LABELS}"


# --- files are not the same thing as readable files ------------------------


def test_recordings_no_reader_can_read_are_not_offered_as_processable(tmp_path):
    """🛑 Presence is not readability.

    This was offered whenever `sourcedata/` held anything at all, so a folder
    of notes, or of vendor exports no pipeline covers, read as ready to
    process. The reason now names what was found instead of claiming a
    capability that would fail at the first click.
    """
    root = fx.write_root(tmp_path / "nk", with_store=False)
    source = root / "sourcedata"
    source.mkdir()
    (source / "readme.txt").write_bytes(b"")

    capability = _caps(view.describe_root(root))[view.CAN_BUILD]

    assert capability.available is False
    assert ".txt" in capability.reason
    assert capability.cause == view.CAUSE_RECORDINGS


def test_recordings_in_a_format_riseup_reads_are_offered(tmp_path):
    root = fx.write_root(tmp_path / "nk", with_store=False)
    source = root / "sourcedata"
    source.mkdir()
    (source / "sub-001.cwa").write_bytes(b"")

    assert _caps(view.describe_root(root))[view.CAN_BUILD].available


def test_tables_supplied_ready_made_are_not_waiting_to_be_built(tmp_path):
    """🛑 A root shipping finished canonical tables and no original recordings (a demo root, or a user's own tables)
    does not list building them: nothing is missing there and nothing would unlock it. Keyed on the measured
    evidence: the tables' states and what ``sourcedata/`` holds."""
    ready_made = view.describe_root(fx.write_root(tmp_path / "ready"))
    assert view.all_tables_finished(ready_made) and ready_made.sourcedata_extensions == ()
    assert view.CAN_BUILD not in _caps(ready_made)
    assert view.CAUSE_RECORDINGS not in {u.cause for u in view.unlocks(view.capabilities(ready_made))}

    # Without the tables, the recordings are still what would let RISE UP build them.
    bare = _caps(view.describe_root(fx.write_root(tmp_path / "bare", with_store=False)))[view.CAN_BUILD]
    assert not bare.available and bare.cause == view.CAUSE_RECORDINGS

    # With the recordings beside the finished tables, building them again is a rebuild.
    rebuilt = fx.write_root(tmp_path / "rebuilt")
    (rebuilt / "sourcedata").mkdir()
    (rebuilt / "sourcedata" / "sub-001.cwa").write_bytes(b"")
    report = view.describe_root(rebuilt)
    build = _caps(report)[view.CAN_BUILD]
    assert build.available and view.available_words(build, report).startswith(view.CAN_REBUILD_WORDS)


def test_every_readable_extension_names_what_reads_it():
    """The registry grows one entry per adapter, so it may not grow blanks."""
    assert view.READABLE_SOURCEDATA
    for extension, reader in view.READABLE_SOURCEDATA.items():
        assert extension == extension.lower().lstrip(".")
        assert reader


def test_a_dotfile_is_not_reported_as_a_recording_format(tmp_path):
    """`.DS_Store` is the operating system's clutter, not a data format.

    Stripped of its dot it reads as a file with no extension, and the census
    then tells a reader this folder holds one recording it cannot identify.
    """
    root = fx.write_root(tmp_path / "nk", with_store=False)
    source = root / "sourcedata"
    source.mkdir()
    (source / ".DS_Store").write_bytes(b"")
    (source / "sub-001.cwa").write_bytes(b"")

    extensions = dict(view.describe_root(root).sourcedata_extensions)

    assert extensions == {"cwa": 1}
    assert view.NO_EXTENSION not in extensions


def test_a_file_with_no_extension_is_named_rather_than_parenthesised(tmp_path):
    """Some devices write one, and it is a different fact from an unknown type."""
    root = fx.write_root(tmp_path / "nk", with_store=False)
    source = root / "sourcedata"
    source.mkdir()
    (source / "RECORDING").write_bytes(b"")

    assert view.describe_root(root).sourcedata_extensions == ((view.NO_EXTENSION, 1),)


def test_each_group_says_what_it_is_holding_up_in_one_phrase(tmp_path):
    """The summary is the waiting capabilities' own names, so it is always the true list."""
    report = view.describe_root(fx.write_root(tmp_path / "nk", with_store=False))
    for group in view.unlocks(view.capabilities(report)):
        assert group.summary == view.join_names(group.names)
        for name in group.names:
            assert name in group.summary


def test_names_are_joined_so_each_one_can_be_told_apart():
    """A name may hold an "and" of its own, so the last join carries a comma."""
    assert view.join_names(["a"]) == "a"
    assert view.join_names(["a", "b"]) == "a, and b"
    assert view.join_names(["a", "b", "c"]) == "a, b, and c"


def test_every_cause_has_a_remedy():
    """A group with no wording is a blank line on the page."""
    for cause in (
        view.CAUSE_ROOT,
        view.CAUSE_CANONICAL,
        view.CAUSE_REBUILD,
        view.CAUSE_PARTICIPANTS,
        view.CAUSE_LABELS,
        view.CAUSE_RECORDINGS,
    ):
        assert view.REMEDIES[cause]


def test_every_capability_says_where_it_is_done():
    """A reader told "you can" is told where, in the tab's own label."""
    names = (view.CAN_VIEW, view.CAN_FEATURES, view.CAN_COHORT, view.CAN_LABELS, view.CAN_BUILD)
    for name in names:
        assert view.WHERE[name]


def test_the_labels_line_names_the_columns_it_looked_for(tmp_path):
    """"No labels" is only actionable if it says what a label looks like."""
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    reason = _caps(report)[view.CAN_LABELS].reason

    assert "label_start" in reason
    assert "self-supervised" not in reason


def test_the_labels_line_names_the_session_form_too(tmp_path):
    """A state per recording session (`session_id` + `label_state`) is a label form too."""
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    reason = _caps(report)[view.CAN_LABELS].reason

    assert "session_id" in reason


def test_a_root_with_label_files_is_not_told_it_has_nothing_to_evaluate_against(tmp_path):
    """Labels kept in label files under `labels/` are labels a model is evaluated against.

    The participants file is one of the two places they may be, so a file with
    no label columns says nothing on its own about whether the dataset has any.
    """
    root = fx.write_outcome_root(tmp_path / "root")
    report = view.describe_root(root)
    assert report.participants_problems == () and report.label_mode == "none"

    labels = _caps(report)[view.CAN_LABELS]

    assert report.label_files == (fx.OUTCOME_LABELLING,)
    assert labels.available, labels.reason


def test_a_root_with_no_labels_anywhere_is_told_there_is_nothing_to_evaluate_against(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    reason = _caps(report)[view.CAN_LABELS].reason

    assert report.label_files == () and report.label_files_problems == ()
    assert "nothing to evaluate a model against" in reason, reason


def test_a_label_catalogue_that_cannot_be_read_is_a_finding_not_a_raise(tmp_path):
    root = fx.write_outcome_root(tmp_path / "root")
    (root / labels_io.LABELS_DIRNAME / labels_io.CATALOGUE_FILENAME).write_text("{not json", encoding="utf-8", newline="\n")

    report = view.describe_root(root)
    reason = _caps(report)[view.CAN_LABELS].reason

    assert report.label_files == () and report.label_files_problems
    assert "nothing to evaluate a model against" not in reason, reason


def test_an_e4_root_in_the_generic_layout_is_offered_processing(tmp_path):
    """The generic layout puts E4's CSVs under sub-*/ses-*/wearable/, names lowercase.

    The extension is the evidence, wherever the files sit, so the capability
    is offered and the Preprocess tab's checks decide which pathway reads it.
    """
    from ..preprocessing.datasets.e4 import _fixtures as e4fx

    root = e4fx.write_release_root(tmp_path / "release", hours=0.05)
    report = view.describe_root(root)
    assert dict(report.sourcedata_extensions)["csv"] > 0
    capability = _caps(report)[view.CAN_BUILD]
    assert capability.available, capability.reason


# --- the page's words, decided here ------------------------------------------


def test_a_folder_holding_nothing_riseup_looks_for_is_told_apart(tmp_path):
    """One statement for a folder with no part of a dataset, not a refusal per part."""
    empty = tmp_path / "nothing"
    empty.mkdir()
    (empty / "notes.txt").write_text("hello", encoding="utf-8", newline="\n")
    assert view.holds_no_dataset(view.describe_root(empty))
    assert not view.holds_no_dataset(view.describe_root(fx.write_root(tmp_path / "nk")))


def test_a_participants_file_present_but_unusable_is_not_reported_missing(tmp_path):
    """Two accepted names at once are refused as ambiguous: present, and unusable."""
    root = fx.write_root(tmp_path / "nk")
    found = view.describe_root(root).participants_filename
    other = "participants.csv" if not found.endswith(".csv") else "participants.tsv"
    (pathlib.Path(root) / other).write_text("participant_id\nx\n", encoding="utf-8", newline="\n")

    report = view.describe_root(root)
    assert report.participants_present is True
    assert report.participants_problems
    reason = _caps(report)[view.CAN_COHORT].reason
    assert "no participants file" not in reason


def test_signals_are_named_in_words_and_provenance_is_not_a_signal():
    signals, measures, also = view.signals_in_words(
        ["enmo", "hr_avg", "bvp_quality_mean", "wear_flag", "session_id", "source"]
    )
    assert signals == ("Movement (ENMO, g)", "Pulse rate (bpm)")
    assert measures == ("Pulse signal quality (relative)",)
    assert also == ("whether the device was worn",)


def test_a_signal_the_last_build_left_out_is_not_processed_yet_and_not_unmeasured(tmp_path):
    """🛑 After a movement-only build of E4 recordings, the Dataset tab never calls pulse rate and skin conductance
    "not measured in this dataset": the recordings hold them. The evidence is the build record's signals and the
    original recordings beside it, never the dataset's name."""
    import dataclasses

    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    empty = ("steps", "hr_avg", "eda_scl_mean", "eda_scr_count", "bvp_quality_mean")
    movement_only = canonical.LastBuild(canonical.BUILD_FINISHED,
                                        record={"settings": {"sensors": ["accelerometer"]}})
    built = dataclasses.replace(report, sourcedata_extensions=(("csv", 4),), empty_epoch_columns=empty,
                                last_build=movement_only)
    assert view.unprocessed_columns(built) == ("hr_avg", "eda_scl_mean", "eda_scr_count", "bvp_quality_mean")
    signals, _, _ = view.signals_in_words(view.unprocessed_columns(built))
    assert signals == ("Pulse rate (bpm)", "Skin conductance level (µS)", "Skin conductance responses (count)")

    with_pulse = dataclasses.replace(built, last_build=canonical.LastBuild(
        canonical.BUILD_FINISHED, record={"settings": {"sensors": ["accelerometer", "bvp"]}}))
    assert view.unprocessed_columns(with_pulse) == ("eda_scl_mean", "eda_scr_count")
    # No original recordings, a build that did not finish, or one that records no choice of signals: no evidence.
    assert view.unprocessed_columns(dataclasses.replace(built, sourcedata_extensions=())) == ()
    assert view.unprocessed_columns(dataclasses.replace(built, last_build=canonical.LastBuild(
        canonical.BUILD_STOPPED, record=movement_only.record))) == ()
    assert view.unprocessed_columns(dataclasses.replace(built, last_build=canonical.LastBuild(
        canonical.BUILD_FINISHED, record={"settings": {"kind": "longitudinal"}}))) == ()


def test_the_description_is_read_in_words(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    words = " ".join(view.description_words(report))
    if report.deployment_regime:
        assert report.deployment_regime in words
    needed, optional = view.missing_description_words(report)
    assert all(k not in needed for k in ("name", "authors", "licence"))


def test_a_rebuild_names_its_tables_in_its_group(tmp_path):
    """Which tables are mid-rebuild is the one specific the remedy cannot say."""
    report = view.describe_root(fx.write_root(tmp_path / "nk", stale=True))
    [group] = [g for g in view.unlocks(view.capabilities(report)) if g.cause == view.CAUSE_REBUILD]
    assert group.details and "epochs" in group.details[0]


def test_finished_tables_are_listed_once_each_with_what_they_hold(tmp_path):
    report = view.describe_root(fx.write_root(tmp_path / "nk"))
    assert view.all_tables_finished(report)
    lines = view.tables_in_words(report)
    assert sum(line.startswith("epochs") for line in lines) == 1
    assert all(": " in line for line in lines)


def test_a_root_that_leaves_too_little_room_under_the_path_limit_is_named_with_the_way_out():
    # The root in this machine's own form: the notice names the folder's last part, which only a
    # path in the machine's form gives (a Windows path is one word to macOS and Linux).
    windows_root = "C:\\Users\\someone\\OneDrive - A University\\Documents\\Research\\RISE UP\\studies\\cohort-a\\my-study"
    root = windows_root if os.name == "nt" else windows_root[2:].replace("\\", "/")
    limit = len(root) + view.ROOM_BELOW_ROOT - 1
    words = view.long_path_notice(root, limit)
    assert f"{len(root)} characters" in words and f"limits a file's path to {limit}" in words
    assert "C:\\data\\my-study" in words and "turn on long paths" in words
    # Room enough, no limit (macOS, Linux, long paths on), or a bucket: nothing is said.
    assert view.long_path_notice(root, limit + 1) is None
    assert view.long_path_notice(root, None) is None
    assert view.long_path_notice("gs://bucket/" + "x" * 200, 259) is None
    assert "counting the temporary file each is first written to" in words


def test_the_room_below_a_root_covers_a_run_files_temporary_name_at_its_widest():
    """A round's model-selection predictions are first written under a temporary name: the room below a dataset
    folder counts that name at its widest (``paths.longest_temporary_name``), 190 characters under a run's folders
    here. A temporary name holding 32 random characters would take the same file to 209."""
    from riseup.preprocessing.io import paths

    folders = ["runs", "task-symptom_ratings-0123456789abcdef", "learner-dummy_prior-fedcba9876543210",
               "setting-0011223344556677", "round-o0-select-8899aabbccddeeff"]
    then = "\\" + "\\".join([*folders, ".select_predictions.parquet.12345." + "0" * 32 + ".tmp"])
    assert len(then) == 209
    now = "\\" + "\\".join([*folders, paths.longest_temporary_name("select_predictions.parquet")])
    assert len(now) == 190 and view.ROOM_BELOW_ROOT >= len(now)


def test_the_room_below_a_root_is_the_run_trees_own_longest_path_for_a_typical_study(tmp_path):
    """``ROOM_BELOW_ROOT`` is measured by the function the experiment runner refuses on, for the study it assumes:
    ``viz`` may not import ``models``, so the number is written there and held to the function here. A model that
    reports a training curve (a boosting model with early stopping, a network) needs 18 characters more."""
    from riseup.models.io import runs

    name = "m" * view.TYPICAL_NAME_CHARS
    outers = range(view.TYPICAL_OUTER_ROUNDS)

    def below(curve):
        shapes = ([runs.RoundShape(name, role, k, "skops", curve) for k in outers for role in ("select", "refit")]
                  + [runs.RoundShape(name, "final", runs.FINAL, "skops", curve)])
        longest = runs.longest_round_path(tmp_path, labelling="l" * view.TYPICAL_NAME_CHARS, question="prediction",
                                          rounds=shapes)
        return len(longest) - len(str(tmp_path))

    assert below(False) == view.ROOM_BELOW_ROOT == 204
    assert below(True) == view.ROOM_BELOW_ROOT + 18


def test_an_experiment_whose_path_is_over_the_limit_is_told_what_to_shorten_folder_first():
    windows_root = "C:\\Research\\OneDrive - A University\\Documents\\my-study"
    root = windows_root if os.name == "nt" else windows_root[2:].replace("\\", "/")
    longest = root + "x" * 250
    words = view.run_path_notice(root, longest, 259, labelling="symptom_ratings", model_keys=["logreg", "dummy_prior"])
    assert f"up to {len(longest)} characters" in words and "limits a file's path to 259 characters" in words
    assert "nothing was written" in words
    assert f"{len(longest) - 259} characters shorter" in words
    assert words.index("C:\\data\\my-study") < words.index('label file "symptom_ratings" (15 characters)')
    assert 'the model "dummy_prior" (11 characters)' in words and "turn on long paths" in words
    # It fits, no limit applies (macOS, Linux, long paths on), or a bucket: nothing is said.
    assert view.run_path_notice(root, root + "x" * 10, 259, labelling="a", model_keys=["b"]) is None
    assert view.run_path_notice(root, longest, None, labelling="a", model_keys=["b"]) is None
    assert view.run_path_notice("gs://bucket/x", "gs://bucket/x" + "y" * 300, 259, labelling="a",
                                model_keys=["b"]) is None


# --- the last recorded build (canonical.last_build) ------------------------------------------------------------------


def _caps_of(root):
    report = view.describe_root(root)
    return report, {c.name: c for c in view.capabilities(report)}


def test_a_build_that_did_not_finish_is_not_all_finished_though_every_table_is(tmp_path):
    """A root with every table complete, from an earlier build, and a record that never finished."""
    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="python -m riseup.run.axivity --data-root x", overwrite=True)
    report, caps = _caps_of(root)
    assert all(e.state == canonical.STATE_COMPLETE for e in report.table_states)
    assert report.last_build.state == canonical.BUILD_STOPPED
    assert not view.all_tables_finished(report)
    assert not caps[view.CAN_VIEW].available and caps[view.CAN_VIEW].cause == view.CAUSE_BUILD_STOPPED
    [unlock] = [u for u in view.unlocks(view.capabilities(report)) if u.cause == view.CAUSE_BUILD_STOPPED]
    assert "Rebuild the canonical tables on the **Preprocess** tab" in unlock.remedy
    assert unlock.names == (view.CAN_VIEW,)
    # The sweep reads a whole epochs table (canonical.epochs_await_build), and says what it cannot record.
    assert caps[view.CAN_FEATURES].available
    assert view.caveat_words(caps[view.CAN_FEATURES]).endswith(view.UNFINISHED_BUILD_CAVEAT)
    when = report.last_build.started_utc[:16].replace("T", " ")
    assert unlock.details == (f"The last build was started {when} UTC.",)
    assert view.shown_state(canonical.STATE_COMPLETE, report.last_build) == view.STATE_FROM_UNFINISHED_BUILD
    words = view.unfinished_build_words(report.last_build)
    assert "did not finish" in words and "may be from an earlier build" in words


@pytest.mark.parametrize("left", ["nothing", "another table"])
def test_a_build_that_stopped_before_the_epochs_were_whole_is_one_job_to_finish(tmp_path, left):
    """Viewing and the features wait on the same thing, so the page names it once: finish the build."""
    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="x", overwrite=True)
    if left == "nothing":
        canonical.discard_for_rebuild(root, [60])
    else:
        canonical.canonical_path(root, "epochs", epoch_length_s=60).unlink()
    report, caps = _caps_of(root)
    assert bool(report.table_states) == (left == "another table")
    [unlock] = [u for u in view.unlocks(view.capabilities(report)) if view.CAN_FEATURES in u.names]
    assert unlock.names == (view.CAN_VIEW, view.CAN_FEATURES)
    assert "Finish the build of the canonical tables on the **Preprocess** tab" in unlock.remedy


def test_a_finished_build_and_a_store_with_no_record_read_as_before(tmp_path):
    unrecorded = fx.write_root(tmp_path / "old")
    finished = fx.write_root(tmp_path / "new")
    canonical.finish_build(finished, canonical.start_build(finished, command="x", overwrite=True))
    for root in (unrecorded, finished):
        report, caps = _caps_of(root)
        assert view.all_tables_finished(report)
        assert caps[view.CAN_VIEW].available and caps[view.CAN_FEATURES].available
        assert caps[view.CAN_FEATURES].caveat is None
        assert view.unfinished_build_words(report.last_build) is None
        assert view.shown_state(canonical.STATE_COMPLETE, report.last_build) == canonical.STATE_COMPLETE


def test_a_build_running_now_is_said_to_be_running(tmp_path):
    from riseup.preprocessing.io import run_marker

    root = fx.write_root(tmp_path / "nk")
    canonical.start_build(root, command="x", overwrite=True)
    with run_marker.hold(root, command="python -m riseup.run.axivity --data-root x"):
        report, caps = _caps_of(root)
    assert report.last_build.state == canonical.BUILD_RUNNING
    assert caps[view.CAN_VIEW].cause == caps[view.CAN_FEATURES].cause == view.CAUSE_BUILD_RUNNING
    words = view.unfinished_build_words(report.last_build)
    assert "a run is writing this dataset now" in words and "did not finish" not in words


def test_a_stopped_build_names_who_of_the_participants_file_the_tables_lack(tmp_path):
    root = fx.write_root(tmp_path / "nk", n_participants=3)
    fx.make_participants(fx.participant_ids(5)).to_parquet(root / "participants.parquet", index=False)
    canonical.start_build(root, command="x", overwrite=True)
    members = view.store_membership(root)
    assert (members.n_file, members.n_both, members.not_recorded) == (5, 3, ("NK-04", "NK-05"))
    words = view.unfinished_build_words(view.describe_root(root).last_build, members)
    assert "Of the 5 participants in the participants file, 2 are not in them: NK-04 and NK-05." in words
    one = view.unfinished_build_words(view.describe_root(root).last_build,
                                      dataclasses_replace(members, not_recorded=("NK-05",)))
    assert "1 is not in them: NK-05." in one


def test_store_membership_is_none_without_a_participants_file_or_finished_epochs(tmp_path):
    assert view.store_membership(fx.write_root(tmp_path / "a", with_participants=False)) is None
    assert view.store_membership(fx.write_root(tmp_path / "b", with_store=False)) is None


def dataclasses_replace(obj, **changes):
    import dataclasses

    return dataclasses.replace(obj, **changes)
