"""The Streamlit script -- what ``streamlit run`` takes.

Deliberately separate from :mod:`riseup.dashboard.cli`. Streamlit runs a
*script*: it executes this file top to bottom on every interaction, so it can
hold no long-lived state and must not be the same file as the console entry
point, which is an ordinary function that has to return an exit code.

**The tabs are in the order the work happens in**, and the order a study is
designed and reported in: a dataset
is opened, processed and looked at; then the question is decided (Study design),
the models that can answer it chosen (Models), then what they found read
(Results), and what a kept model relies on (Explain, marked experimental, and
drawn only where ``viz.views.model.explain_shown`` says so).

The page's appearance comes from :mod:`riseup.dashboard.style` and nothing is
styled inline, so a change of look is one module and not a sweep through every
tab.
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import extras
from riseup.dashboard import navigation
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.dashboard.tabs import contact as contact_tab
from riseup.dashboard.tabs import dataset as dataset_tab
from riseup.dashboard.tabs import explain as explain_tab
from riseup.dashboard.tabs import explore as explore_tab
from riseup.dashboard.tabs import home as home_tab
from riseup.dashboard.tabs import models as models_tab
from riseup.dashboard.tabs import preprocess as preprocess_tab
from riseup.dashboard.tabs import results as results_tab
from riseup.dashboard.tabs import study_design as study_design_tab

st.set_page_config(page_title="RISE UP", page_icon="🌅", layout="wide")

#: The function drawing each tab, in the order of ``navigation.TAB_TITLES``, shown or not.
RENDERERS = dict(zip(navigation.TAB_TITLES, (
    home_tab.render,
    dataset_tab.render,
    preprocess_tab.render,
    explore_tab.render,
    study_design_tab.render,
    models_tab.render,
    results_tab.render,
    explain_tab.render,
    contact_tab.render,
), strict=True))

style.apply()
style.header()

# Lazy tabs: Streamlit otherwise runs every tab's body
# on every rerun, visible or not, so a read in a hidden tab would repeat on
# every click elsewhere. With `on_change="rerun"` the strip tracks which tab is
# open, and only that tab's body runs.
titles = navigation.shown_titles()
tabs = st.tabs(list(titles), key=navigation.TAB_KEY, on_change="rerun")

# A run the app launched may have ended since the last draw, with no page
# watching it: what the tabs cached of its dataset is dropped once, so every tab
# reads what the run wrote.
if state.has_root():
    cache.forget_root_after_runs(str(state.root()))

for tab, title in zip(tabs, titles, strict=True):
    if not tab.open:
        continue
    # A tab names the part of its page that needs the modelling library; whatever it does not name is caught here.
    with tab, extras.needs_models("The rest of this page"):
        RENDERERS[title]()

# Outside the tab container: one footer below whichever tab is open, rather
# than one copy in each tab.
style.footer()
