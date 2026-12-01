"""One definition of what every colour in a RISE UP figure *means*.

A colour here encodes a claim about the data -- *worn*, *the source could not
tell*, *no device was issued*, *this window failed QC* -- so two renderers
choosing their own colours for the same claim is two definitions of one rule.
Every renderer in :mod:`riseup.viz.render` takes its colours from this module
and from nowhere else.

**Plain data, no drawing.** Everything is a hex string or a :class:`Swatch`;
nothing imports matplotlib, plotly or streamlit, so the same meanings reach a
paper figure and a dashboard pane unchanged.

**The four jobs a colour can do**, and the structure each one takes:

- **identity** -- which label state, which ``source``, which group:
  :data:`CATEGORICAL`, eight hues assigned in fixed order by
  :func:`categorical`, never cycled; a ninth level folds into :data:`OTHER`.
- **magnitude** -- activity in an actigram: :data:`SEQUENTIAL`, one hue,
  light to dark.
- **polarity** -- which way a signed number points, such as an attribution
  pushing a prediction down or up: :data:`DIVERGING`, two hues of matched
  lightness either side of a grey midpoint, always centred on zero.
- **state** -- a claim about a row: :data:`WEAR`, :data:`SLEEP_STAGE`,
  :data:`DAY_VALIDITY`, :data:`NIGHT_QC`, :data:`WINDOW_QC_REASON`.
- **absence** -- no data at all: :data:`GAP`, whose meaning depends on the
  root's ``DeploymentRegime``.

**Figures are drawn on a white ground in both app themes** (:data:`GROUND`),
the same choice the dashboard makes for a figure it draws on a card: one validated
set of inks, and a figure saved from a dark page still prints. The hues are the
validated reference palette of the project's data-visualisation method, checked
on this ground: the categorical order clears the colour-vision-deficiency
separation targets for adjacent pairs, and every state pair used together
clears them for all pairs. Three categorical slots (aqua, yellow, magenta) sit
below 3:1 on white; a renderer using them must label the marks directly or
offer a table view. ``tests/viz/test_palette.py`` holds the contrast facts.

**Colour is never the only channel.** Every state carries a plain-words
``label`` for the legend, and the one state easiest to misread -- wear the
source could not determine -- also carries a ``hatch``, so it survives
greyscale printing and colour-blind readers.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.preprocessing.io.canonical import DEPLOYMENT_REGIMES
from riseup.preprocessing.outcomes.splits import TASK_EVALUATE, TASK_FIT, TASK_SELECT, TASK_SETS
from riseup.preprocessing.sensors.accelerometer.staging import SLEEP_STAGES
from riseup.preprocessing.windowing import classical


@dataclasses.dataclass(frozen=True)
class Swatch:
    """A colour together with what it claims, in words a reader can use.

    Attributes
    ----------
    colour : str
        ``#rrggbb``.
    label : str
        The legend entry: plain words for a clinical researcher, never an
        internal term.
    hatch : str or None
        A texture drawn over the fill, as matplotlib hatch characters (``"//"``,
        ``".."``); plotly's pattern shapes use the same characters. ``None``
        for a plain fill.
    """

    colour: str
    label: str
    hatch: str | None = None


# --------------------------------------------------------------------------
# Figure chrome
# --------------------------------------------------------------------------

#: The ground every figure is drawn on, in both app themes.
GROUND: str = "#ffffff"
#: Titles, axis labels, values. Text wears these, never a series colour.
INK: str = "#0b0b0b"
INK_SECONDARY: str = "#52514e"
INK_MUTED: str = "#898781"
#: Gridlines recede; the axis line and baseline sit one step above them.
GRID: str = "#e1e0d9"
AXIS: str = "#c3c2b7"


# --------------------------------------------------------------------------
# Identity: categorical
# --------------------------------------------------------------------------

#: Eight hues in a fixed order. **The order is the colour-blind-safety
#: mechanism**, not decoration: neighbours in it stay distinguishable under
#: protanopia and deuteranopia. Blue, orange, aqua, yellow, magenta, green,
#: violet, red.
CATEGORICAL: tuple[str, ...] = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
)

#: Where levels past the eighth go. Grey, because it claims no identity.
OTHER: Swatch = Swatch(colour="#898781", label="Other")

#: Only the first three slots stay distinguishable in **every** pair, which is
#: what a scatter plot or small multiples need (any two marks can be
#: neighbours). A renderer of that kind folds levels past this into
#: :data:`OTHER` or draws one panel per level instead.
CATEGORICAL_ALL_PAIRS_MAX: int = 3


#: Hues for **label states**, which are drawn beside wear and sleep and must
#: not borrow their colours: the categorical order's first two slots are
#: "worn" and "not worn", and its violet is the sleep window. What remains, ordered for
#: the best colour-blind separation of neighbours (worst adjacent pair 15.2
#: under protanopia/deuteranopia, 15.6 under normal vision): aqua, green,
#: magenta, yellow, red. A sixth state folds into :data:`OTHER`.
LABEL_HUES: tuple[str, ...] = ("#1baf7a", "#008300", "#e87ba4", "#eda100", "#e34948")


def categorical(
    levels: t.Sequence[t.Hashable],
    *,
    max_levels: int | None = None,
    hues: t.Sequence[str] = CATEGORICAL,
) -> dict[t.Hashable, str]:
    """Assign categorical colours to levels, in the order given.

    **Colour follows the entity, never its rank.** Pass the column's *full*
    set of levels, in a fixed order (by frequency, or sorted), not the levels
    that survive a filter: a filter that drops one level must not repaint the
    others. Choosing that order is the caller's decision -- a view model knows
    which levels matter, this module does not.

    Parameters
    ----------
    levels : sequence
        Distinct levels, in the order they take colours. Null is not a level:
        a null ``label_state`` marks a row that carries no label, and is drawn
        as nothing rather than as a category.
    max_levels : int, optional
        How many levels get their own hue before the rest fold into
        :data:`OTHER`; every hue in ``hues`` by default. Pass
        :data:`CATEGORICAL_ALL_PAIRS_MAX` for a chart where any two marks may
        sit side by side. A default is permitted: it decides how a figure
        looks, not what a stored value means.
    hues : sequence of str, default :data:`CATEGORICAL`
        The ordered hues to assign from -- :data:`LABEL_HUES` for label states.

    Returns
    -------
    dict
        Level -> ``#rrggbb``. Levels past ``max_levels`` map to
        ``OTHER.colour``, and the renderer labels them "Other".

    Raises
    ------
    ValueError
        On a repeated level, a null level, or ``max_levels`` outside
        ``1..8``.
    """
    if max_levels is None:
        max_levels = len(hues)
    if not 1 <= max_levels <= len(hues):
        raise ValueError(
            f"max_levels must be between 1 and {len(hues)}, got {max_levels}. "
            "A ninth hue is never generated: fold the extra levels into 'Other' or "
            "draw one panel per level."
        )
    levels = list(levels)
    if any(pd.isna(level) for level in levels):
        raise ValueError(
            "A null is not a category: drop it before assigning colours, and draw "
            "the rows it marks as carrying no value."
        )
    if len(set(levels)) != len(levels):
        raise ValueError("Each level must appear once; got a repeated level.")
    return {
        level: hues[i] if i < max_levels else OTHER.colour
        for i, level in enumerate(levels)
    }


# --------------------------------------------------------------------------
# Magnitude: sequential
# --------------------------------------------------------------------------

#: One hue, lightest (near zero) to darkest. For activity in an actigram and
#: any other continuous magnitude. The lightest step is allowed to recede
#: toward the ground; a gap is never drawn with it (see :data:`GAP`).
SEQUENTIAL: tuple[str, ...] = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)


# --------------------------------------------------------------------------
# Polarity: diverging
# --------------------------------------------------------------------------

#: Two arms of five steps, blue (negative: an input pushing a prediction down)
#: to red (positive: pushing it up), darkest at the ends, around a neutral grey
#: midpoint (:data:`DIVERGING_MIDPOINT`), for a signed number centred on zero.
#: The blue arm is steps of :data:`SEQUENTIAL`; each red step has its blue
#: step's OKLab lightness and chroma at the hue of the categorical red, so the
#: two directions read as equally strong and the midpoint as nothing. A
#: renderer centres the scale on zero (``matplotlib.colors.TwoSlopeNorm``), never
#: on the data's middle.
DIVERGING: tuple[str, ...] = (
    "#104281",
    "#256abf",
    "#5598e7",
    "#9ec5f4",
    "#cde2fb",
    "#f0efec",
    "#fad6d2",
    "#f1aea8",
    "#dd716a",
    "#b13f3c",
    "#762221",
)

#: The midpoint of :data:`DIVERGING`: zero, no push either way.
DIVERGING_MIDPOINT: str = DIVERGING[len(DIVERGING) // 2]


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------

#: ``epochs.wear_flag``. **Three states, three looks**:
#: ``<NA>`` means *the source could not tell you*, not *off the wrist*. On the
#: synthetic AoU root it is 28 times more common than ``False``, so drawing it
#: as non-wear puts a quarter of the data in the wrong bucket. It is grey --
#: no claim -- and hatched, so it cannot be mistaken for a gap either.
#: Consume ``wear_flag`` through :func:`wear_swatch`, which reads ``pd.NA``.
WEAR: dict[bool | None, Swatch] = {
    True: Swatch(colour="#2a78d6", label="Worn"),
    False: Swatch(colour="#eb6834", label="Not worn"),
    None: Swatch(colour="#898781", label="Wear not known", hatch="//"),
}


def label_colours(states: t.Sequence[str]) -> dict[str, str]:
    """Colours for a cohort's label states, from :data:`LABEL_HUES`.

    Pass the cohort's whole vocabulary in a fixed order, so a state keeps its
    colour whichever states one person happens to have.
    """
    return categorical(states, hues=LABEL_HUES)


def wear_swatch(value: t.Any) -> Swatch:
    """The :data:`WEAR` swatch for one ``wear_flag`` value, ``<NA>`` included.

    ``pd.NA`` cannot be a dictionary key (it is not equal to itself), and
    ``bool(pd.NA)`` raises, so every renderer would otherwise write its own
    null check -- and one of them would write ``if value:`` and draw *not
    known* as *not worn*.
    """
    if pd.isna(value):
        return WEAR[None]
    return WEAR[bool(value)]


#: Days with no row at all. **What a gap means depends on the root's declared
#: ``DeploymentRegime``**: on an episodic root the
#: device was not issued, which is the study calendar and says nothing about
#: the person, so nothing is drawn; on a continuous root the person had a
#: device and recorded nothing, which may be the signal, so it is shaded. An
#: undeclared root is shaded too, and says only what is known. Keyed by
#: ``canonical.DEPLOYMENT_REGIMES`` plus ``None``.
GAP: dict[str | None, Swatch] = {
    "episodic": Swatch(colour=GROUND, label="No device issued"),
    "continuous": Swatch(colour=GRID, label="No data recorded"),
    None: Swatch(colour=GRID, label="No data"),
}

#: Sessions in the Signal figure's session lane, alternating so neighbours
#: differ. Greys, because the lane sits beside wear (blue/orange) and sleep
#: (violet) and a session is an identity, not a state; the session id is
#: written on the lane in :data:`INK`, which clears 5:1 on both.
SESSION_SHADES: tuple[str, str] = (AXIS, INK_MUTED)

#: A slot inside a recorded day with no epoch: the padding of a partial first
#: or last day, or an hour the source never reported. Dotted, so it is told
#: apart from "wear not known" (hatched) -- that is a row the source wrote and
#: could not judge, this is no row at all.
PADDING: Swatch = Swatch(colour=GRID, label="No epoch", hatch="..")

#: ``epochs.sleep_stage``, from the accelerometer pipeline. Keyed by
#: ``staging.SLEEP_STAGES`` plus ``None``. Null (a vendor path, or an epoch
#: the stager did not reach) is drawn as nothing and **said** to be "Not
#: staged", so an unstaged day cannot read as a day awake.
#:
#: The stages are one violet ramp, darker for deeper: awake inside the sleep
#: window light, asleep darkest, awake grey. **Asleep is not the sleep
#: window's violet** (:data:`SLEEP_EPISODE`), whose lane sits directly above
#: the stages': the two are separate sources that can disagree. Measured with
#: the data-visualisation method's validator on this ground: asleep against the
#: sleep window OKLab ΔE 16.5 (normal vision) and 16.1 (deuteranopia); the
#: light-to-dark ramp passes its ordinal checks. A dark ramp step sits below the
#: categorical lightness band by design: it is a state, not a series.
SLEEP_STAGE: dict[str | None, Swatch] = {
    "asleep": Swatch(colour="#251a5c", label="Asleep"),
    "awake_in_spt": Swatch(colour="#9085e9", label="Awake during the sleep window"),
    "wake": Swatch(colour=AXIS, label="Awake"),
    None: Swatch(colour=GROUND, label="Not staged"),
}

#: The sleep **window** (a row of ``intervals``, which the tables call a sleep
#: episode: ``sleep_onset`` to ``wake_time``), drawn as a translucent band. The
#: dashboard says "sleep window" everywhere. The stager above is a second,
#: independent source and can disagree with it; the two are shown together,
#: never merged.
SLEEP_EPISODE: Swatch = Swatch(colour="#4a3aa7", label="Sleep window")
#: Opacity for :data:`SLEEP_EPISODE` and the label shading, so the signal
#: underneath stays readable.
BAND_ALPHA: float = 0.18

#: Coverage's shading of the dates the other Recording views show, when a long
#: recording is shown a stretch at a time. Yellow: no lane of Coverage uses it.
DATES_SHOWN: Swatch = Swatch(colour=CATEGORICAL[3], label="Dates shown in the other views")

#: Study design ⑤'s sketch of how a split is used (``viz.views.split_example``), by role: whom models learn from, on
#: whom the best is chosen and who evaluates it (the split's three task sets, ``splits.TASK_SETS``), and everyone put
#: in clusters at once (Describe, drawn in a panel of its own). Blue and orange are the categorical order's first,
#: told apart in every pair; violet, darkest, marks the evaluation set and sits beside blue in Coverage's sessions
#: too; all three clear 3:1 on the ground and differ in lightness, so the sets survive greyscale. Green is the fourth.
SPLIT_USE: dict[str, str] = {
    TASK_FIT: CATEGORICAL[0],
    TASK_SELECT: CATEGORICAL[1],
    TASK_EVALUATE: CATEGORICAL[6],
    "clustered": CATEGORICAL[5],
}

#: Four status colours with reserved meaning. They are never used for
#: identity, and always travel with a label (two sit below 3:1 on white by
#: design; the label is the mitigation).
STATUS: dict[str, str] = {
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

#: ``daily.is_valid_day``. ``False`` means *not established as valid* -- the
#: wear-derived day columns are lower bounds -- so it is neutral grey, not a
#: failure colour.
DAY_VALIDITY: dict[bool, Swatch] = {
    True: Swatch(colour=STATUS["good"], label="Valid day"),
    False: Swatch(colour=AXIS, label="Not established as valid"),
}

#: ``intervals.night_qc_pass``.
NIGHT_QC: dict[bool, Swatch] = {
    True: Swatch(colour=STATUS["good"], label="Night passed QC"),
    False: Swatch(colour=STATUS["critical"], label="Night failed QC"),
}

#: ``window_qc.qc_pass`` for a window with no reason recorded.
WINDOW_QC_PASS: Swatch = Swatch(colour=STATUS["good"], label="Window passed QC")

#: One swatch per ``window_qc.qc_fail_reasons`` value, keyed by the constants
#: in ``windowing.classical``. **Not applicable is not failed**: a window too
#: short for the circadian question is grey, not red.
#: A DST window is computed but its local clock is non-standard -- a warning.
#: Which swatch a window with several reasons takes is the feature view's
#: decision, not this module's.
WINDOW_QC_REASON: dict[str, Swatch] = {
    classical.QC_REASON_INSUFFICIENT_VALID_DAYS: Swatch(
        colour=STATUS["critical"], label="Too few valid days"
    ),
    classical.QC_REASON_INSUFFICIENT_PROFILE_BINS: Swatch(
        colour=STATUS["critical"], label="Too few hours of the day covered"
    ),
    classical.QC_REASON_DST_TRANSITION: Swatch(
        colour=STATUS["warning"], label="Clock change inside the window"
    ),
    classical.QC_REASON_CIRCADIAN_NOT_APPLICABLE: Swatch(
        colour=INK_MUTED, label="Window too short for circadian features"
    ),
}


def _check_keys() -> None:
    """Refuse at import if a vocabulary grew without a colour for its new value.

    The keys above restate three vocabularies owned by preprocessing. Checking
    them here, against the owners, turns a silent missing colour into an
    import error the first time anyone draws anything.
    """
    for name, have, want in (
        ("GAP", set(GAP) - {None}, set(DEPLOYMENT_REGIMES)),
        ("SLEEP_STAGE", set(SLEEP_STAGE) - {None}, set(SLEEP_STAGES)),
        ("SPLIT_USE", set(SPLIT_USE) - {"clustered"}, set(TASK_SETS)),
        (
            "WINDOW_QC_REASON",
            set(WINDOW_QC_REASON),
            {
                getattr(classical, attr)
                for attr in dir(classical)
                if attr.startswith("QC_REASON_")
            },
        ),
    ):
        if have != want:
            raise RuntimeError(
                f"riseup.viz.palette.{name} is out of step with preprocessing: "
                f"missing {sorted(want - have)}, unknown {sorted(have - want)}."
            )


_check_keys()
