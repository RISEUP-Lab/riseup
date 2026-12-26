"""The home page: what RISE UP is for, what it is, and what it is not.

**Prose only.** The workflow diagram is off the page, and not packaged, until it is
redrawn without the parts not built (:func:`riseup.dashboard.style.figure` says how it
comes back). Nothing here reads a dataset, computes anything or
touches the store -- it is the page a visitor lands on, and every other tab is
where the work happens.

The copy lives in module constants rather than inline in :func:`render`, for
the reason every other string in this package does: one place to edit, and a
reviewer can read the text without reading the layout. :data:`PROGRESS` is the
one that dates, so it is deliberately coarse -- workstream-level, no counts that
change with every run.
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import style
from riseup.viz import docs
from riseup.viz.views import model as model_view

#: Why this exists. The argument is clinical before it is technical: the signal
#: is there and it arrives early, and what stands between it and a researcher is
#: plumbing.
MOTIVATION: str = """
Disruptions in rest-activity patterns, such as poor sleep and erratic energy
levels, and autonomic dysfunction are markers of ill health across various
neuropsychiatric conditions. Such changes usually predate the
onset of a full-blown disorder, or herald a new exacerbation of an established
one. Wearables capture those signals passively and near-continuously in
day-to-day life, so they could advance the understanding of disease processes as
well as enable remote monitoring and early intervention. However, analysing
wearable data and finding the model that works best takes programming expertise
and the stitching together of several different packages. This significantly
raises the barrier for clinical researchers and slows down progress.
"""

#: What RISE UP is, in one plain sentence, then what we deliver, from the point
#: of view of someone who will use it rather than build it. The claim that
#: matters is the one common format: it is what makes everything downstream work
#: the same way on the next cohort.
MISSION: str = """
RISE UP is an open-source research tool for studying the movement, sleep and
heart-rate data that wearable devices record, and for looking in it for early
signs of depression, anxiety and psychosis.
It brings data processing, modelling, analysis and visualisation into one
place, so that the same study can be run end to end without leaving the
platform. It is used either as a dashboard or as a Python package, catering for
different audiences with different needs and levels of programming expertise.
Whatever the device and whatever the cohort, a dataset is first brought to one
common format -- the canonical tables -- and that format is the contract
everything else is written against; a dataset already in it can be supplied
directly. On top of that contract sit processing and visualisation, and a suite
of models to pick from and compare for classification, clustering and
regression.
"""

#: How to begin, for someone who has just installed the app: point it at the
#: folder, and the Dataset tab, which measures that folder, says the rest; with no
#: data, the same tab makes a practice dataset. What a folder holds is said there,
#: against the reader's own folder, not restated here.
GETTING_STARTED: str = """
To start using RISE UP, point it to the folder where you keep your dataset. The
**Dataset** tab reads that folder, says what RISE UP found in it and what you can
do with it now, and what to add to unlock the rest. No data at hand? The
**Dataset** tab can make a practice dataset of invented people.
"""

#: Where a reader finds a short guide to every tab, for a build with no documentation
#: site to link to: a file in the repository, named in words (:func:`guide_line`).
GUIDE_LINE: str = "A short guide to every tab: `GUIDE.md`, in the RISE UP repository."


def guide_line() -> str:
    """The sentence sending a reader to the guide to every tab: a link to it on the documentation site."""
    link = docs.markdown_link(docs.GUIDE_PAGE, "the dashboard guide")
    return f"A short guide to every tab: {link}, in the RISE UP documentation." if link else GUIDE_LINE


#: Where we are. Kept to a few sentences, told through devices and what the
#: canonical tables lead to, never through cohorts: a page that lists counts or
#: datasets is a page that is wrong a week later. ``{explained}`` is
#: :data:`EXPLAINED` where the app shows the Explain tab, and nothing where it does
#: not (:func:`progress`).
PROGRESS: str = """
Today RISE UP reads raw recordings from Axivity, Empatica E4 and Empatica
EmbracePlus devices, and takes any other dataset once it is brought to the
canonical tables, whatever device recorded it. Readers for more devices and
formats are being added. From the canonical tables it computes measures of daily
rhythm and summary statistics over windows of days, and it trains and compares
models that tell groups apart, predict a number or find clusters among people:
classical machine learning on those measures
(logistic and ridge regression, random forests, gradient-boosted trees), neural
networks that read the recording itself, and frozen foundation models for time
series. Permutation controls train a model again on shuffled labels to check the
experiment itself{explained}. It runs a classification, regression or
clustering study from the Dataset tab to the reading of its results; a bespoke
pre-trained model is planned.
"""

#: What :data:`PROGRESS` adds where the app shows the Explain tab.
EXPLAINED: str = """, and a chosen model can be explained with permutation
importance, SHAP, feature effects, its linear terms, integrated gradients or
occlusion, read on the people the experiment held out, on the Explain tab (new,
and marked experimental) or from a terminal"""

#: What this is not. Reviewed wording: research and clinical *practice* are
#: different things, and the notice draws the line at decisions about a person's
#: care rather than at the word "clinical". The promise that none of the reader's
#: data leaves the machine carries no exception, because nothing the app does or
#: launches sends any of it off (the runs it launches never pass ``--wandb``); what
#: comes in, a foundation model's weights downloaded when asked, is not data sent.
REGULATORY_NOTICE: str = """
RISE UP is research software, provided strictly for scientific research. It is
**not a clinical decision support tool and not a medical device**: it is not
certified or intended for clinical use, and may not be used to support decisions
about a person's diagnosis, monitoring or treatment. The
data policy of the dataset you are working with applies, and complying with it
stays your responsibility. RISE UP runs on your own machine or virtual machine,
listens on that machine only, and sends none of your data anywhere.
"""


def progress() -> str:
    """The progress note, naming the Explain tab only where the app shows it (``viz.views.model.explain_shown``)."""
    return PROGRESS.format(explained=EXPLAINED if model_view.explain_shown() else "")


def render() -> None:
    """Draw the page."""
    st.markdown(f'<p class="riseup-banner">{style.BANNER}</p>', unsafe_allow_html=True)

    for heading, copy in (
        ("Motivation", MOTIVATION),
        ("Mission", MISSION),
    ):
        st.subheader(heading)
        _paragraph(copy)

    st.subheader("Getting started")
    style.prose(GETTING_STARTED + "\n\n" + guide_line())

    st.subheader("Progress")
    _paragraph(progress())

    st.subheader("Regulatory notice")
    st.warning(REGULATORY_NOTICE, icon="⚠️")


def _paragraph(copy: str) -> None:
    """One paragraph, as wide as the page's other blocks.

    The class carries the prose's styling -- the constant stays plain text a
    reviewer can edit.
    """
    st.markdown(
        f'<p class="riseup-prose">{" ".join(copy.split())}</p>',
        unsafe_allow_html=True,
    )
