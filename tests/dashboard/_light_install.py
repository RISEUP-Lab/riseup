"""The dashboard as ``riseup[dashboard]`` alone installs it: the page drawn where the ``models`` extra is missing.

The page is drawn in a process of its own, because in the tests' the modelling library is already imported. There, the
import system does not find the extra's packages (:data:`ONLY_IN_THE_MODELS_EXTRA`), as where they are not installed.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import subprocess
import sys

from riseup.dashboard import cli
from riseup.dashboard import navigation
from riseup.dashboard import state

#: The packages of the ``models`` extra that ``riseup[dashboard]`` alone does not install, by the name each is
#: imported under (scikit-learn, h5py and Pillow come with it, through scikit-digital-health and Streamlit).
ONLY_IN_THE_MODELS_EXTRA = ("einops", "pydantic", "ruamel", "safetensors", "schedulefree", "skops", "tensorboard",
                            "torch", "torchaudio", "torchinfo", "torchvision", "wandb")

_DRAW = """
import json, sys
asked = json.loads(sys.argv[1])
class Without:  # a finder that does not find the packages named, as where they are not installed
    def __init__(self, finder):
        self.finder = finder
    def find_spec(self, name, path=None, target=None):
        return None if name.partition(".")[0] in asked["missing"] else self.finder.find_spec(name, path, target)
    def __getattr__(self, name):
        return getattr(self.finder, name)
sys.meta_path[:] = [Without(finder) for finder in sys.meta_path]
from streamlit.testing.v1 import AppTest
page = AppTest.from_file(asked["app"], default_timeout=300)
for key, value in asked["session"].items():
    page.session_state[key] = value
page.run()
print(json.dumps({"tabs": [tab.label for tab in page.tabs], "errors": [e.message for e in page.exception],
                  "subheaders": [s.value for s in page.subheader], "warnings": [w.value for w in page.warning]}))
"""


@dataclasses.dataclass(frozen=True)
class Page:
    """What the page showed: its tabs, the errors it raised, and the open tab's subheaders and warnings."""

    tabs: list[str]
    errors: list[str]
    subheaders: list[str]
    warnings: list[str]


def draw(root: pathlib.Path | str | None = None, tab: str | None = None) -> Page:
    """The page drawn once without the ``models`` extra: as it starts, or with ``tab`` open on the dataset ``root``."""
    session = {} if tab is None else {navigation.TAB_KEY: tab}
    if root is not None:
        session |= {state.ROOT_KEY: str(root), state.FILESYSTEM_KEY: None}
    asked = {"app": str(cli.app_script_path()), "missing": ONLY_IN_THE_MODELS_EXTRA, "session": session}
    drawn = subprocess.run([sys.executable, "-c", _DRAW, json.dumps(asked)], capture_output=True, text=True,
                           encoding="utf-8", check=False)
    assert drawn.returncode == 0, drawn.stderr[-3000:]
    return Page(**json.loads(drawn.stdout.splitlines()[-1]))
