"""``riseup.viz.render.mpl`` -- figures drawn from view models, headless."""

from __future__ import annotations

import ast
import pathlib

import numpy as np
import pandas as pd
import pytest
from matplotlib import dates as mdates
from matplotlib.figure import Figure

from riseup.preprocessing import schema
from riseup.viz import palette
from riseup.viz.render import mpl
from riseup.viz.views import cohort

from . import _fixtures as fx

RENDER_DIR = pathlib.Path(mpl.__file__).parent


def _ids(n: int) -> pd.Series:
    return pd.Series([f"p{i:02d}" for i in range(n)], dtype=schema.ID_DTYPE)


def _describe(column: str, values: list, *, extra_rows: pd.DataFrame | None = None):
    frame = pd.DataFrame({"participant_id": _ids(len(values)), column: values})
    if extra_rows is not None:
        frame = pd.concat([frame, extra_rows], ignore_index=True)
    return cohort.describe_column(frame, column)


def _texts(fig: Figure) -> list[str]:
    out = [t.get_text() for t in fig.texts]
    if fig._suptitle is not None:
        out.append(fig._suptitle.get_text())
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts]
        out += [t.get_text() for t in ax.get_yticklabels()]
    return out


# --- categorical ------------------------------------------------------------


def test_bars_match_the_view_model_counts_and_add_up_to_the_cohort():
    d = _describe("sex", ["F", "F", "F", "M", None])
    fig = mpl.column_distribution(d)
    bars = fig.axes[0].patches
    assert [b.get_width() for b in bars] == [3, 1, 1]  # F, M, Missing
    assert sum(b.get_width() for b in bars) == d.n_participants
    assert mpl.MISSING_LABEL in _texts(fig)


def test_missing_and_conflicting_are_grey_bars_and_data_is_blue():
    extra = pd.DataFrame({"participant_id": pd.Series(["p00"], dtype=schema.ID_DTYPE),
                          "arm": ["b"]})
    frame = pd.DataFrame({"participant_id": _ids(4), "arm": ["a", "a", "b", None]})
    frame = pd.concat([frame.assign(session_id=[f"s{i}" for i in range(4)]),
                       extra.assign(session_id=["s9"])], ignore_index=True)
    d = cohort.describe_column(frame, "arm")
    assert (d.n_disagree, d.n_missing) == (1, 1)
    fig = mpl.column_distribution(d)
    colours = [pd.Series(b.get_facecolor()[:3]).round(3).tolist() for b in fig.axes[0].patches]
    import matplotlib.colors as mc
    blue = [round(c, 3) for c in mc.to_rgb(palette.CATEGORICAL[0])]
    grey = [round(c, 3) for c in mc.to_rgb(palette.AXIS)]
    assert colours[:-2] == [blue] * (len(colours) - 2)
    assert colours[-2:] == [grey, grey]
    assert {mpl.CONFLICT_LABEL, mpl.MISSING_LABEL} <= set(_texts(fig))


def test_a_figure_counted_over_visits_says_visits():
    """The axis and the subtitle name what was counted, so a visit is never read as a person."""
    frame = pd.DataFrame({
        "participant_id": pd.Series(["p00", "p00", "p01"], dtype=schema.ID_DTYPE),
        "session_id": ["s1", "s2", "s1"],
        "arm": ["a", "b", "a"],
    })
    d = cohort.describe_column(frame, "arm", count=cohort.COUNT_VISITS)
    fig = mpl.column_distribution(d)
    assert fig.axes[0].get_xlabel() == "visits"
    assert mpl.count_line(d) == "3 of 3 visits"
    assert mpl.CONFLICT_LABEL not in _texts(fig)


def test_whole_number_codes_print_without_a_decimal():
    fig = mpl.column_distribution(_describe("code", [1.0, 0.0, 1.0, 2.0]))
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert labels == ["1", "0", "2"]


def test_the_subtitle_counts_people_out_of_the_cohort():
    fig = mpl.column_distribution(_describe("sex", ["F", "M", None, "F"]))
    assert any(t.startswith("3 of 4 people") and "1 missing" in t for t in _texts(fig))


# --- continuous and dates ------------------------------------------------------


def test_a_histogram_marks_the_median():
    d = _describe("score", [1.5, 2.5, 3.5, 4.5, 5.5])
    fig = mpl.column_distribution(d)
    ax = fig.axes[0]
    assert sum(p.get_height() for p in ax.patches) == 5
    assert any(t.startswith("median 3.5") for t in _texts(fig))


def test_dates_are_per_month_within_three_years_and_per_year_beyond():
    months = mpl.column_distribution(
        _describe("start", pd.to_datetime(["2024-01-05", "2024-03-01", "2024-03-20"]).tolist())
    )
    assert months.axes[0].get_ylabel() == "people per month"
    assert len(months.axes[0].patches) == 3  # Jan, Feb (zero), Mar
    assert [p.get_height() for p in months.axes[0].patches] == [1, 0, 2]

    years = mpl.column_distribution(
        _describe("born", ["1950-01-01", "1990-06-01", "1990-07-01"])
    )
    assert years.axes[0].get_ylabel() == "people per year"


# --- what is never drawn --------------------------------------------------------


@pytest.mark.parametrize("column", [fx.FREE_TEXT_COLUMN, fx.MOSTLY_SHORT_FREE_TEXT_COLUMN,
                                    "rauchstatus", "serum_marker"])
def test_withheld_empty_and_constant_columns_are_refused(column):
    frame = fx.make_participants(fx.participant_ids(12))
    d = cohort.describe_column(frame, column)
    assert not mpl.can_draw(d)
    with pytest.raises(ValueError, match="nothing to draw"):
        mpl.column_distribution(d)


def test_a_column_where_everyone_conflicts_is_refused():
    frame = pd.DataFrame({
        "participant_id": pd.Series(["a", "a"], dtype=schema.ID_DTYPE),
        "session_id": ["s1", "s2"],
        "score": [1.5, 2.5],
    })
    d = cohort.describe_column(frame, "score")
    assert not mpl.can_draw(d)


def test_every_drawable_stranger_column_draws():
    frame = fx.make_participants(fx.participant_ids(40))
    profile = cohort.profile_participants(frame)
    drawn = 0
    for column in profile.columns["column"]:
        d = cohort.describe_column(frame, column)
        if mpl.can_draw(d):
            assert isinstance(mpl.column_distribution(d), Figure)
            drawn += 1
    assert drawn >= 6


# --- the rules -------------------------------------------------------------------


def _imports_and_calls(path: pathlib.Path) -> tuple[set[str], set[str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules, names = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
            modules |= {f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Call):
            func = node.func
            names.add(func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", ""))
    return modules, names


@pytest.mark.parametrize("path", sorted(RENDER_DIR.glob("*.py")), ids=lambda p: p.name)
def test_render_never_uses_pyplot(path):
    modules, _ = _imports_and_calls(path)
    assert not any("pyplot" in m for m in modules)


@pytest.mark.parametrize("path", sorted(RENDER_DIR.glob("*.py")), ids=lambda p: p.name)
def test_render_never_opens_a_file(path):
    modules, calls = _imports_and_calls(path)
    assert not {"open", "savefig", "write_bytes", "write_text", "to_parquet"} & calls
    assert not any(m.startswith("riseup.preprocessing.io") for m in modules)


def test_drawing_leaves_no_global_figure_behind():
    import matplotlib._pylab_helpers as helpers

    before = len(helpers.Gcf.figs)
    mpl.column_distribution(_describe("sex", ["F", "M", "F"]))
    assert len(helpers.Gcf.figs) == before


# --- the Signal figure -------------------------------------------------------------

from riseup.viz.views import recording as recording_view  # noqa: E402
from riseup.viz.views import signals as signals_view  # noqa: E402


@pytest.fixture
def signal_window(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    rec = recording_view.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)
    return signals_view.signal_window(
        rec, ["hr_avg", "temp_avg"], start=pd.Timestamp("2026-03-02"), n_days=3
    )


def _lane_names(fig: Figure) -> list[str]:
    return [t.get_text() for t in fig.axes[-1].get_yticklabels()]


def test_one_panel_per_channel_and_one_strip(signal_window):
    fig = mpl.signal_figure(signal_window)
    assert len(fig.axes) == 3
    assert all(len(ax.get_lines()) == 1 for ax in fig.axes[:2])
    assert fig.axes[1].get_ylabel().endswith(" · vendor")  # temperature names its device


def test_a_missing_epoch_breaks_the_line(signal_window):
    fig = mpl.signal_figure(signal_window)
    y = fig.axes[0].get_lines()[0].get_ydata()
    assert np.isnan(np.asarray(y, dtype=float)).any()


def test_the_three_wear_states_have_three_looks_and_unknown_is_hatched(signal_window):
    fig = mpl.signal_figure(signal_window)
    labels = {h.get_label(): h for h in fig.legends[0].legend_handles}
    worn, not_worn, unknown = (labels[palette.WEAR[k].label] for k in (True, False, None))
    assert len({worn.get_facecolor(), not_worn.get_facecolor(), unknown.get_facecolor()}) == 3
    assert unknown.get_hatch() and not worn.get_hatch()


def test_lanes_follow_the_overlays_and_the_data(signal_window):
    everything = _lane_names(mpl.signal_figure(signal_window))
    # Two sessions in the recording, so the lane saying which one this is; no stager here.
    assert everything == ["Session", "Wear", "Sleep window", "Label", "Valid day"]
    bare = _lane_names(mpl.signal_figure(signal_window, sleep=False, labels=False, valid_days=False))
    assert bare == ["Session", "Wear"]


def test_a_window_crossing_a_session_boundary_draws_the_lane_and_the_line(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    rec = recording_view.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)
    window = signals_view.signal_window(rec, ["hr_avg"], start=pd.Timestamp("2026-03-03"), n_days=3)
    fig = mpl.signal_figure(window)
    assert _lane_names(fig)[0] == "Session"
    boundary = mdates.date2num(pd.Timestamp("2026-03-05"))
    for ax in fig.axes:
        assert any(line.get_linestyle() == "--"
                   and mdates.date2num(line.get_xdata()[0]) == boundary
                   for line in ax.get_lines())
    assert "Session boundary" in [h.get_label() for h in fig.legends[0].legend_handles]


# --- the actigram and coverage figures -------------------------------------------------

from riseup.viz.views import actigram as actigram_view  # noqa: E402
from riseup.viz.views import coverage as coverage_view  # noqa: E402
from riseup.viz.views import sleep as sleep_view  # noqa: E402


@pytest.fixture
def rec(tmp_path):
    root = fx.write_recording_root(tmp_path / "rec")
    return recording_view.load_recording(root, fx.RECORDING_ID, epoch_length_s=3600)


def _legend_labels(fig: Figure) -> set[str]:
    return {h.get_label() for h in fig.legends[0].legend_handles} if fig.legends else set()


def test_the_actigram_has_activity_and_wear_side_by_side(rec):
    fig = mpl.actigram_figure(actigram_view.actigram(rec, "hr_avg"))
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert any(t.startswith("Pulse rate") for t in titles) and "Wear" in titles
    labels = _legend_labels(fig)
    assert {palette.PADDING.label, palette.WEAR[None].label, palette.WEAR[False].label} <= labels
    assert "Label: stabil" in labels and "Label: episode" in labels


def test_the_divider_says_how_many_days_and_why(rec):
    fig = mpl.actigram_figure(actigram_view.actigram(rec, "hr_avg"))
    assert any("66 days: no device issued" == t for t in _texts(fig))


def test_the_scale_is_written_under_the_colour_bar(rec):
    fig = mpl.actigram_figure(actigram_view.actigram(rec, "hr_avg", log=True))
    bars = [ax.get_xlabel() for ax in fig.axes if "percentile" in ax.get_xlabel()]
    assert bars and "log" in bars[0]


def _session_names(fig: Figure):
    ax = fig.axes[0]
    return ax, [t for t in ax.texts if t.get_text().strip().startswith("ses-")]


@pytest.mark.parametrize("width", [11.0, 3.0])
def test_a_session_name_is_whole_inside_its_bar_or_beside_it(rec, width):
    cov = coverage_view.coverage(rec, max_gap_days=None)
    fig = mpl.coverage_figure(cov, width=width)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax, names = _session_names(fig)
    assert len(names) == 2
    for text, (_, s) in zip(names, cov.sessions.iterrows()):
        left, right = (ax.transData.transform((mdates.date2num(d), 0))[0]
                       for d in (s["first_date"], s["last_date"] + pd.Timedelta(days=1)))
        box = text.get_window_extent(renderer)
        inside = box.x0 >= left - 1 and box.x1 <= right + 1
        if text.get_color() == palette.GROUND:  # white ink: on the bar, never cut by its end
            assert inside
        else:  # dark ink: beside the bar, never over it
            assert text.get_color() == palette.INK
            assert box.x0 >= right - 1 or box.x1 <= left + 1
    # On a narrow figure no bar holds its name: both are set beside.
    if width == 3.0:
        assert all(t.get_color() == palette.INK for t in names)


def test_long_labels_title_their_panels(rec):
    sleep = sleep_view.sleep_view(rec, bounds=None)
    series = [sleep_view.measure_series(sleep, k) for k in sleep.measures]
    fig = mpl.sleep_measures_figure(sleep, series)
    assert [ax.get_title(loc="left") for ax in fig.axes] == [s.label for s in series]
    assert fig.axes[0].get_title(loc="right") == "Per night"
    assert not any(ax.get_ylabel() for ax in fig.axes)


def test_the_blocks_lane_appears_only_with_a_budget(rec):
    without = mpl.coverage_figure(coverage_view.coverage(rec, max_gap_days=None))
    assert _lane_names(without) == ["Sessions", "Recorded days"]
    with_budget = mpl.coverage_figure(coverage_view.coverage(rec, max_gap_days=7))
    assert _lane_names(with_budget)[-1] == "Stretches (gaps up to 7 days bridged)"
