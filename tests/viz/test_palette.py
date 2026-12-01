"""The colour semantics in ``riseup.viz.palette``, pinned.

The palette is where a figure says *worn*, *not known* or *no device issued*,
so the tests are about meanings staying distinct and every vocabulary value
having a colour -- not about which hex was picked.
"""

from __future__ import annotations

import ast
import pathlib
import re

import pandas as pd
import pytest

from riseup.preprocessing.io.canonical import DEPLOYMENT_REGIMES
from riseup.preprocessing.sensors.accelerometer.staging import SLEEP_STAGES
from riseup.preprocessing.windowing import classical
from riseup.viz import palette

HEX = re.compile(r"^#[0-9a-f]{6}$")


def _luminance(colour: str) -> float:
    """WCAG relative luminance of ``#rrggbb``."""
    channels = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _all_swatches() -> list[palette.Swatch]:
    out = [palette.OTHER, palette.SLEEP_EPISODE, palette.WINDOW_QC_PASS, palette.PADDING]
    for mapping in (
        palette.WEAR,
        palette.GAP,
        palette.SLEEP_STAGE,
        palette.DAY_VALIDITY,
        palette.NIGHT_QC,
        palette.WINDOW_QC_REASON,
    ):
        out.extend(mapping.values())
    return out


def test_every_colour_is_a_lowercase_hex():
    colours = [
        palette.GROUND,
        palette.INK,
        palette.INK_SECONDARY,
        palette.INK_MUTED,
        palette.GRID,
        palette.AXIS,
        *palette.CATEGORICAL,
        *palette.SEQUENTIAL,
        *palette.STATUS.values(),
        *(s.colour for s in _all_swatches()),
    ]
    assert all(HEX.match(c) for c in colours), [c for c in colours if not HEX.match(c)]


def test_every_swatch_has_a_label():
    assert all(s.label.strip() for s in _all_swatches())


# -- wear: three states, three looks ---------------------------------------


def test_wear_has_exactly_three_states():
    assert set(palette.WEAR) == {True, False, None}


def test_wear_not_known_looks_like_neither_worn_nor_not_worn():
    colours = {s.colour for s in palette.WEAR.values()}
    assert len(colours) == 3


def test_wear_not_known_is_textured_so_it_survives_greyscale():
    assert palette.WEAR[None].hatch
    assert palette.WEAR[True].hatch is None and palette.WEAR[False].hatch is None


def test_padding_looks_like_no_wear_state():
    wear_looks = {(s.colour, s.hatch) for s in palette.WEAR.values()}
    assert (palette.PADDING.colour, palette.PADDING.hatch) not in wear_looks
    assert palette.PADDING.hatch and palette.PADDING.hatch != palette.WEAR[None].hatch


def test_wear_not_known_cannot_be_mistaken_for_a_gap():
    gap_looks = {(s.colour, s.hatch) for s in palette.GAP.values()}
    assert (palette.WEAR[None].colour, palette.WEAR[None].hatch) not in gap_looks


@pytest.mark.parametrize(
    "value, expected",
    [
        (True, True),
        (False, False),
        (pd.NA, None),
        (None, None),
        (float("nan"), None),
        (pd.array([True], dtype="boolean")[0], True),
    ],
)
def test_wear_swatch_reads_every_representation_of_the_three_states(value, expected):
    assert palette.wear_swatch(value) is palette.WEAR[expected]


# -- vocabularies owned by preprocessing ------------------------------------


def test_every_deployment_regime_has_a_gap_look():
    assert set(palette.GAP) == set(DEPLOYMENT_REGIMES) | {None}


def test_a_gap_on_an_episodic_root_draws_nothing():
    """The weeks between deployments are the study calendar, not the person."""
    assert palette.GAP["episodic"].colour == palette.GROUND
    assert palette.GAP["continuous"].colour != palette.GROUND


def test_every_sleep_stage_has_a_colour():
    assert set(palette.SLEEP_STAGE) == set(SLEEP_STAGES) | {None}


def test_every_window_qc_reason_has_a_swatch():
    reasons = {getattr(classical, a) for a in dir(classical) if a.startswith("QC_REASON_")}
    assert set(palette.WINDOW_QC_REASON) == reasons


def test_not_applicable_is_not_drawn_as_failed():
    """A non-question must not look like a failed answer: not applicable is drawn apart from failed."""
    not_applicable = palette.WINDOW_QC_REASON[classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE]
    failed = palette.WINDOW_QC_REASON[classical.QC_REASON_INSUFFICIENT_VALID_DAYS]
    assert not_applicable.colour != failed.colour
    assert not_applicable.colour not in palette.STATUS.values()


def test_an_invalid_day_is_not_drawn_as_a_failure():
    """``is_valid_day=False`` is 'not established', a lower bound, not a verdict."""
    assert palette.DAY_VALIDITY[False].colour not in palette.STATUS.values()


def test_status_colours_are_never_categorical():
    assert not set(palette.STATUS.values()) & set(palette.CATEGORICAL)


# -- contrast on the figure ground -------------------------------------------


def test_marks_that_carry_a_claim_clear_three_to_one_on_the_ground():
    """Worn / not worn / not known and both sleep-stage fills must be visible.

    Receding looks are exempt by design: the gap and 'awake' greys, the
    unstaged and episodic-gap ground, and the status colours (which always
    travel with a label).
    """
    for swatch in (*palette.WEAR.values(), palette.SLEEP_STAGE["asleep"], palette.SLEEP_STAGE["awake_in_spt"]):
        assert _contrast(swatch.colour, palette.GROUND) >= 3.0, swatch


def _oklab(colour: str) -> tuple[float, float, float]:
    """``#rrggbb`` in OKLab (Ottosson 2020), the space the validator measures in."""
    rgb = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb)
    lms = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
           0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
           0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    l_, m_, s_ = (v ** (1 / 3) for v in lms)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


def _delta_e(a: str, b: str) -> float:
    """OKLab distance ×100: 15 is the normal-vision floor between neighbouring marks."""
    return 100 * sum((x - y) ** 2 for x, y in zip(_oklab(a), _oklab(b))) ** 0.5


def test_asleep_is_told_from_the_sleep_window_and_from_awake_in_it():
    """The stage lane sits directly under the sleep-window lane: one colour for both said nothing."""
    asleep = palette.SLEEP_STAGE["asleep"].colour
    assert asleep != palette.SLEEP_EPISODE.colour
    assert _delta_e(asleep, palette.SLEEP_EPISODE.colour) >= 15
    assert _delta_e(asleep, palette.SLEEP_STAGE["awake_in_spt"].colour) >= 15
    # A ramp, darker for deeper sleep.
    assert _luminance(asleep) < _luminance(palette.SLEEP_STAGE["awake_in_spt"].colour)


def test_text_inks_are_readable_on_the_ground():
    assert _contrast(palette.INK, palette.GROUND) >= 4.5
    assert _contrast(palette.INK_SECONDARY, palette.GROUND) >= 4.5
    assert _contrast(palette.INK_MUTED, palette.GROUND) >= 3.0


def test_sequential_runs_light_to_dark():
    lum = [_luminance(c) for c in palette.SEQUENTIAL]
    assert lum == sorted(lum, reverse=True)


# -- categorical assignment ----------------------------------------------------


def test_categorical_assigns_in_the_fixed_order():
    assert list(palette.categorical(["b", "a", "c"]).values()) == list(palette.CATEGORICAL[:3])


def test_categorical_colour_follows_the_level_not_its_rank():
    full = palette.categorical(["low", "middle", "high"])
    # A filter that hides "middle" must not repaint "high": the caller
    # keeps passing the full level list and looks up the survivors.
    assert full["high"] == palette.CATEGORICAL[2]


def test_a_ninth_level_folds_into_other_and_is_never_a_generated_hue():
    colours = palette.categorical([f"l{i}" for i in range(10)])
    assert colours["l8"] == colours["l9"] == palette.OTHER.colour
    assert set(colours.values()) <= set(palette.CATEGORICAL) | {palette.OTHER.colour}


def test_all_pairs_charts_can_cap_at_three():
    colours = palette.categorical(list("abcd"), max_levels=palette.CATEGORICAL_ALL_PAIRS_MAX)
    assert colours["d"] == palette.OTHER.colour


@pytest.mark.parametrize("levels", [["a", "a"], ["a", None], ["a", pd.NA]])
def test_categorical_refuses_repeats_and_nulls(levels):
    with pytest.raises(ValueError):
        palette.categorical(levels)


@pytest.mark.parametrize("max_levels", [0, 9])
def test_categorical_refuses_an_impossible_cap(max_levels):
    with pytest.raises(ValueError):
        palette.categorical(["a"], max_levels=max_levels)


# -- purity ----------------------------------------------------------------------


def test_the_palette_imports_no_drawing_library():
    """Plain data: the same meanings reach matplotlib and plotly unchanged."""
    tree = ast.parse(pathlib.Path(palette.__file__).read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not imported & {"matplotlib", "plotly", "datashader", "streamlit", "seaborn"}


def test_label_hues_never_borrow_a_wear_or_sleep_colour():
    taken = {s.colour for s in palette.WEAR.values()} | {palette.SLEEP_EPISODE.colour}
    taken |= {s.colour for s in palette.SLEEP_STAGE.values()}
    assert not set(palette.LABEL_HUES) & taken


def test_label_colours_follow_the_vocabulary_and_fold_past_five():
    states = ["a", "b", "c", "d", "e", "f"]
    colours = palette.label_colours(states)
    assert [colours[s] for s in states[:5]] == list(palette.LABEL_HUES)
    assert colours["f"] == palette.OTHER.colour
