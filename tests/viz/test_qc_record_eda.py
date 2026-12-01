"""The QC view's words for the EDA keys: rule 3's reason per session, the despiking filter."""

from riseup.viz.views import qc_record

DESIGN = {
    "applied": True,
    "method": "FIR low-pass, window method (scipy.signal.firwin)",
    "numtaps": 257,
    "cutoff_hz": 0.35,
    "fs": 4.0,
    "window": "hamming",
    "span_s": 64.0,
    "phase": "linear, group delay removed",
    "edges": "odd reflection, per continuous stretch",
    "reference": "Kleckner et al. (2018) IEEE Trans Biomed Eng 65:1460-1467, section II-C",
}


def _record():
    return {
        "participant_id": "sub-001",
        "sessions": [
            {"session_id": "s1", "modalities": {"eda": {"rule_3_skipped_reason": None}}},
            {
                "session_id": "s2",
                "modalities": {
                    "eda": {
                        "rule_3_skipped_reason": "temperature channel holds no value in this session"
                    }
                },
            },
        ],
        "modalities": {"eda": {"n_samples": 10, "parameters": {"despike": DESIGN}}},
    }


def _section(report, title):
    return next(s for s in report.sections if s.title == title)


def test_each_session_says_whether_skin_temperature_checked_its_skin_conductance():
    """``None`` is the pipeline's answer "rule 3 ran", never "not recorded"."""
    report = qc_record.qc_report(_record(), None)
    table = _section(report, qc_record.SECTION_TITLES["sessions"]).table
    column = qc_record.SESSION_COLUMNS["modalities.eda.rule_3_skipped_reason"]
    assert table[column].tolist() == [
        "used",
        "not used: temperature channel holds no value in this session",
    ]


def test_the_despiking_filter_reads_as_one_line():
    report = qc_record.qc_report(_record(), None)
    settings = _section(report, qc_record.MODALITY_WORDS["eda"]).settings
    row = next(r for r in settings if r.label == qc_record.SETTING_WORDS["despike"])
    assert row.value == "257-tap FIR low-pass, 0.35 Hz, at 4 Hz"


def test_a_run_without_the_filter_says_so():
    assert qc_record.format_value("despike", {"applied": False}) == "not applied"
