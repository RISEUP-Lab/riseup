"""Tests for the shared ``source`` string.

The interesting content is the three-way split between a *known* device model, a
*contested* one (records disagree, so no single model describes the recording),
and an *absent* one (no device record exists at all). The first two are existing
behaviour; the third exists because a vendor source can have participants with no device record.
"""

import pytest

from riseup.preprocessing import provenance
from riseup.preprocessing.datasets.axivity import adapt


# --- the three states ---

@pytest.mark.parametrize(
    "acronym,model,absent,expected",
    [
        # A known model: both halves.
        ("icl", "AX6", False, "icl_AX6"),
        ("aou", "Charge 4", False, "aou_Charge-4"),
        # Contested -- the sessions or records disagree, so no single model
        # describes the recording and the model half drops. Unchanged.
        ("icl", None, False, "icl"),
        ("other", None, False, "other"),
        # Absent -- there is no device record at all. A different fact, and
        # now a different string.
        ("aou", None, True, "aou_unknown"),
        ("icl", None, True, "icl_unknown"),
        # A known model is not an absent one, whatever the flag says.
        ("aou", "Charge 4", True, "aou_Charge-4"),
        # No acronym is unknowable and must stay visibly so.
        (None, "AX6", False, None),
        ("", "AX6", False, None),
        ("  ", None, False, None),
        (None, None, True, None),
    ],
)
def test_compose_source(acronym, model, absent, expected):
    assert provenance.compose_source(acronym, model, model_absent=absent) == expected


def test_absence_and_disagreement_produce_different_strings():
    """The distinction the third state exists for.

    Some AoU participants with heart-rate data have no row in the
    `device` table. Collapsing that into the disagreement case would assert a
    contested device model for every participant whose device is simply
    unrecorded -- the conflation the contract forbids when it says None
    means "the sessions disagree", never "zero".
    """
    contested = provenance.compose_source("aou", None)
    unrecorded = provenance.compose_source("aou", None, model_absent=True)
    assert contested != unrecorded
    assert contested == "aou" and unrecorded == "aou_unknown"


# --- properties the schema gate and downstream depend on ---

def test_the_placeholder_is_filename_safe():
    # `source` lands in filename-shaped positions downstream, which is also why
    # whitespace in a model name is collapsed. Angle brackets are illegal in
    # Windows filenames and need escaping in shells and URLs.
    source = provenance.compose_source("aou", None, model_absent=True)
    assert not set(source) & set(' <>:"/\\|?*')


def test_the_placeholder_satisfies_the_populated_source_gate():
    # schema._assert_populated rejects nulls AND empty strings.
    source = provenance.compose_source("aou", None, model_absent=True)
    assert source is not None and len(source) > 0


def test_whitespace_in_a_model_name_never_reaches_the_string():
    assert " " not in provenance.compose_source("icl", "Axivity AX6")


def test_a_blank_model_falls_back_to_the_acronym_alone():
    assert provenance.compose_source("icl", "   ") == "icl"


# --- the ICL re-export ---

def test_axivity_adapt_reexports_the_shared_function():
    """`datasets/axivity/adapt.compose_source` is named in several docstrings.

    Moving the definition must not move the name, or every reference to it goes
    stale at once.
    """
    assert adapt.compose_source is provenance.compose_source


def test_icl_behaviour_is_unchanged_by_the_move():
    # ICL passes device_model=None for both readings, because _single_or_none
    # collapses them; both still yield the acronym alone.
    assert adapt.compose_source("icl", "AX6") == "icl_AX6"
    assert adapt.compose_source("icl", None) == "icl"
    assert adapt.compose_source(None, "AX6") is None


# --- agreed_value, the shared sidecar reduction ------------------------------


def test_agreed_value_returns_the_one_value_or_none():
    assert provenance.agreed_value([{"fs": 100.0}, {"fs": 100.0}], "fs") == 100.0
    assert provenance.agreed_value([{"fs": 100.0}, {"fs": 12.5}], "fs") is None
    # A key one record lacks is a disagreement, not an absence to skip.
    assert provenance.agreed_value([{"fs": 100.0}, {}], "fs") is None
    assert provenance.agreed_value([], "fs") is None


def test_agreed_value_compares_unhashable_values_by_content():
    # The ICL copy raised TypeError here; E4's per-session sidecars carry dicts.
    records = [{"offsets": {"EDA": -10.7}}, {"offsets": {"EDA": -10.7}}]
    assert provenance.agreed_value(records, "offsets") == {"EDA": -10.7}
    assert provenance.agreed_value([{"a": [1]}, {"a": [2]}], "a") is None


# --- value_by_session, the per-session counterpart --------------------------


def test_value_by_session_keeps_each_sessions_own_value():
    records = [{"fs": 100.0}, {"fs": 12.5}]
    assert provenance.value_by_session(["ses-001", "ses-002"], records, "fs") == {
        "ses-001": 100.0,
        "ses-002": 12.5,
    }


def test_value_by_session_keys_a_session_less_dataset_by_none():
    # The pipeline normalises a <NA> session marker to None before looking up.
    assert provenance.value_by_session([None], [{"fs": 12.5}], "fs") == {None: 12.5}


def test_value_by_session_stringifies_ids_as_the_signal_table_stores_them():
    # The raw signal table's session_id column is a nullable string, so an id
    # an adapter held as an int must still be found by that column's value.
    assert provenance.value_by_session([1000001], [{"fs": 32.0}], "fs") == {"1000001": 32.0}


def test_records_sharing_an_id_reduce_to_their_agreed_value():
    # extract_epochs processes rows sharing an id as ONE session, so two records
    # under one id have one rate only if they agree -- else None, which the
    # pipeline then refuses for that session by name.
    assert provenance.value_by_session([None, None], [{"fs": 25.0}, {"fs": 25.0}], "fs") == {None: 25.0}
    assert provenance.value_by_session([None, None], [{"fs": 25.0}, {"fs": 12.5}], "fs") == {None: None}


def test_value_by_session_refuses_misaligned_lists():
    with pytest.raises(ValueError, match="must align"):
        provenance.value_by_session(["ses-001"], [{"fs": 1.0}, {"fs": 2.0}], "fs")


def test_a_refusal_is_a_value_error_so_existing_handlers_still_catch_it():
    # A batched runner tells a refusal (an answer, recorded) from a crash (the
    # store stays pending); any caller that already caught ValueError still does.
    assert issubclass(provenance.ParticipantRefused, ValueError)
