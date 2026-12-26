"""The pipeline fills a recording's holes before it detects sleep, so sleep detection never warns of one.

``detect_sleep`` warns when its times have a hole (two samples more than 1.5 sampling intervals apart), which
scikit-digital-health would score like recorded signal. Run by the pipeline, it reads the non-wear step's output,
whose gap filling leaves no hole: the build of a demo recording raises no such warning.
"""

from __future__ import annotations

import importlib
import warnings

from tests.preprocessing import _demo_sessions as demo

run_e4 = importlib.import_module("riseup.run.e4")


def test_a_demo_build_raises_no_hole_warning(tmp_path):
    root = demo.write_demo(tmp_path / "riseup-demo-sessions")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = run_e4.run(run_e4.get_args(["--data-root", str(root), "--sensors", "accelerometer"]))
    assert code == 0
    holes = [str(w.message) for w in caught if "hole(s)" in str(w.message)]
    assert holes == []
