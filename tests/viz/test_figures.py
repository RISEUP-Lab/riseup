"""``riseup.viz.figures`` -- the one writer of ``<root>/figures/``."""

from __future__ import annotations

import io
import json

import pytest
from matplotlib.figure import Figure
from PIL import Image

from riseup.viz import figures


def _fig() -> Figure:
    fig = Figure(figsize=(2, 1.5))
    fig.subplots().plot([0, 1], [0, 1])
    return fig


PROV = {"figure": "column_distribution", "inputs": {"column": "age"}}


def _save(root, **kwargs):
    kwargs = {"tab": figures.TAB_DATASET, "name": "age_distribution", "provenance": PROV, **kwargs}
    return figures.save_figure(_fig(), root, **kwargs)


# --- layout -------------------------------------------------------------------


def test_the_layout_mirrors_the_tabs(tmp_path):
    assert figures.figure_dir(tmp_path, "dataset") == tmp_path / "figures" / "dataset"
    assert figures.figure_dir(tmp_path, "cohort") == tmp_path / "figures" / "cohort"
    assert (
        figures.figure_dir(tmp_path, "recording", "sub-002")
        == tmp_path / "figures" / "recording" / "sub-002"
    )


def test_a_bucket_root_keeps_its_scheme():
    assert (
        figures.figure_dir("gs://bucket-x", "recording", "p1")
        == "gs://bucket-x/figures/recording/p1"
    )


@pytest.mark.parametrize(
    "tab, pid",
    [("model", None), ("recording", None), ("dataset", "sub-002"), ("recording", "sub 002")],
)
def test_a_wrong_tab_and_participant_pairing_is_refused(tmp_path, tab, pid):
    with pytest.raises(ValueError):
        figures.figure_dir(tmp_path, tab, pid)


@pytest.mark.parametrize("name", ["", "age distribution", "a/b", "age.png", "age.JSON"])
def test_a_bad_name_is_refused(name):
    with pytest.raises(ValueError):
        figures.check_name(name)


def test_suggested_names_are_always_valid():
    assert figures.suggest_name("age", "distribution") == "age_distribution"
    assert figures.suggest_name("actigram", "sub 002", "2024-03-01") == "actigram_sub_002_2024-03-01"
    assert figures.suggest_name("ålder / år") == "lder_r"
    assert figures.suggest_name("") == "figure"
    for s in ("x y", "a//b", "...", "ÄÖÜ"):
        figures.check_name(figures.suggest_name(s))


# --- writing -------------------------------------------------------------------


def test_a_save_writes_the_image_and_its_sidecar(tmp_path):
    written = _save(tmp_path, formats=("png", "svg", "pdf"))
    assert set(written) == {"png", "svg", "pdf", "json"}
    for path in written.values():
        assert path.is_file()
    sidecar = json.loads(written["json"].read_text(encoding="utf-8"))
    assert sidecar["figure"] == "column_distribution"
    assert sidecar["inputs"] == {"column": "age"}
    assert sidecar["tab"] == "dataset" and sidecar["name"] == "age_distribution"
    assert sidecar["formats"] == ["png", "svg", "pdf"]
    assert sidecar["riseup_version"] and sidecar["created_utc"].endswith("Z")
    assert sidecar["sidecar_version"] == figures.SIDECAR_VERSION


def test_png_is_saved_at_300_dpi(tmp_path):
    written = _save(tmp_path)
    dpi = Image.open(io.BytesIO(written["png"].read_bytes())).info["dpi"]
    assert dpi == pytest.approx((figures.PNG_DPI, figures.PNG_DPI), abs=0.5)


def test_vector_formats_are_byte_identical_across_saves(tmp_path):
    a = _save(tmp_path / "a", formats=("svg", "pdf"))
    b = _save(tmp_path / "b", formats=("svg", "pdf"))
    assert a["svg"].read_bytes() == b["svg"].read_bytes()
    assert a["pdf"].read_bytes() == b["pdf"].read_bytes()


def test_a_clash_refuses_the_whole_set_and_writes_nothing(tmp_path):
    _save(tmp_path, formats=("png",))
    with pytest.raises(figures.FigureExistsError, match="already saved"):
        _save(tmp_path, formats=("png", "svg"))
    assert not (tmp_path / "figures" / "dataset" / "age_distribution.svg").exists()


def test_a_clash_on_the_sidecar_alone_still_refuses(tmp_path):
    directory = tmp_path / "figures" / "dataset"
    directory.mkdir(parents=True)
    (directory / "age_distribution.json").write_text("{}", encoding="utf-8", newline="\n")
    with pytest.raises(figures.FigureExistsError):
        _save(tmp_path)


def test_overwrite_replaces_deliberately(tmp_path):
    first = _save(tmp_path)
    before = json.loads(first["json"].read_text(encoding="utf-8"))
    second = _save(tmp_path, overwrite=True, provenance={**PROV, "inputs": {"column": "sex"}})
    assert json.loads(second["json"].read_text(encoding="utf-8"))["inputs"] == {"column": "sex"}
    assert before["inputs"] == {"column": "age"}


def _sidecar(tmp_path) -> dict:
    return json.loads((tmp_path / "figures" / "dataset" / "age_distribution.json").read_text(encoding="utf-8"))


def test_the_same_figure_in_a_format_not_yet_saved_is_added(tmp_path):
    """A PDF, then the same figure as a PNG under the same name: both kept, and the sidecar lists both."""
    _save(tmp_path, formats=("pdf",))
    written = _save(tmp_path, formats=("png",))
    assert set(written) == {"png", "json"}
    directory = tmp_path / "figures" / "dataset"
    assert (directory / "age_distribution.pdf").is_file() and (directory / "age_distribution.png").is_file()
    assert _sidecar(tmp_path)["formats"] == ["png", "pdf"]


def test_a_provenance_tuple_matches_the_list_it_was_saved_as(tmp_path):
    provenance = {**PROV, "inputs": {"columns": ("age", "sex")}}
    _save(tmp_path, formats=("pdf",), provenance=provenance)
    _save(tmp_path, formats=("svg",), provenance=provenance)
    assert _sidecar(tmp_path)["formats"] == ["svg", "pdf"]


def test_the_same_figure_in_a_format_already_saved_is_refused(tmp_path):
    _save(tmp_path, formats=("pdf",))
    with pytest.raises(figures.FigureExistsError) as raised:
        _save(tmp_path, formats=("png", "pdf"))
    assert raised.value.existing == ("age_distribution.pdf",) and not raised.value.different
    assert not (tmp_path / "figures" / "dataset" / "age_distribution.png").exists()
    assert _sidecar(tmp_path)["formats"] == ["pdf"]


def test_a_different_figure_in_another_format_is_refused(tmp_path):
    """The sidecar describes one drawing, so another drawing under the name is a clash in any format."""
    _save(tmp_path, formats=("pdf",))
    with pytest.raises(figures.FigureExistsError) as raised:
        _save(tmp_path, formats=("png",), provenance={**PROV, "inputs": {"column": "sex"}})
    assert raised.value.different
    assert set(raised.value.existing) == {"age_distribution.pdf", "age_distribution.json"}
    assert not (tmp_path / "figures" / "dataset" / "age_distribution.png").exists()


def test_replacing_the_same_figure_keeps_its_other_formats(tmp_path):
    _save(tmp_path, formats=("png", "pdf"))
    written = _save(tmp_path, formats=("png",), overwrite=True)
    assert set(written) == {"png", "json"}
    assert (tmp_path / "figures" / "dataset" / "age_distribution.pdf").is_file()
    assert _sidecar(tmp_path)["formats"] == ["png", "pdf"]


def test_replacing_with_a_different_figure_removes_the_old_one_s_other_formats(tmp_path):
    """The old PDF is another drawing, which the new sidecar would not describe, so it goes."""
    _save(tmp_path, formats=("png", "pdf"))
    _save(tmp_path, formats=("png",), overwrite=True, provenance={**PROV, "inputs": {"column": "sex"}})
    directory = tmp_path / "figures" / "dataset"
    assert not (directory / "age_distribution.pdf").exists()
    assert (directory / "age_distribution.png").is_file()
    assert _sidecar(tmp_path)["formats"] == ["png"] and _sidecar(tmp_path)["inputs"] == {"column": "sex"}


def test_an_image_without_its_sidecar_is_a_clash_in_any_format(tmp_path):
    """A save that did not finish: nothing says what the image is, so it is not the same figure."""
    directory = tmp_path / "figures" / "dataset"
    directory.mkdir(parents=True)
    (directory / "age_distribution.pdf").write_bytes(b"%PDF")
    with pytest.raises(figures.FigureExistsError):
        _save(tmp_path, formats=("png",))
    _save(tmp_path, formats=("png",), overwrite=True)
    assert not (directory / "age_distribution.pdf").exists()


@pytest.mark.parametrize(
    "provenance",
    [
        {"inputs": {}},  # no "figure"
        {"figure": "x", "tab": "cohort"},  # a reserved key
        {"figure": "x", "value": object()},  # not JSON
        {"figure": "x", "value": float("nan")},  # not strict JSON
    ],
)
def test_bad_provenance_is_refused_before_anything_is_written(tmp_path, provenance):
    with pytest.raises(ValueError):
        _save(tmp_path, provenance=provenance)
    assert not (tmp_path / "figures").exists()


def test_an_unknown_format_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Unknown format"):
        _save(tmp_path, formats=("jpg",))


def test_a_recording_figure_goes_under_its_participant(tmp_path):
    written = _save(tmp_path, tab="recording", participant_id="sub-002", name="actigram")
    assert written["png"] == tmp_path / "figures" / "recording" / "sub-002" / "actigram.png"
    assert json.loads(written["json"].read_text(encoding="utf-8"))["participant_id"] == "sub-002"


def test_a_bucket_root_writes_through_the_filesystem(tmp_path):
    """A pyarrow filesystem stands in for a bucket; nothing goes through Path."""
    from pyarrow import fs

    local = fs.SubTreeFileSystem(str(tmp_path), fs.LocalFileSystem())
    written = figures.save_figure(
        _fig(), "gs://bucket", tab="dataset", name="age", provenance=PROV, filesystem=local
    )
    assert written["png"] == "gs://bucket/figures/dataset/age.png"
    assert (tmp_path / "bucket" / "figures" / "dataset" / "age.png").is_file()


def test_fingerprint_is_a_content_hash(tmp_path):
    a = tmp_path / "a.parquet"
    b = tmp_path / "b.parquet"
    a.write_bytes(b"same")
    b.write_bytes(b"same")
    assert figures.fingerprint(a) == figures.fingerprint(b)
    assert figures.fingerprint(a).startswith("sha256:")
    b.write_bytes(b"different")
    assert figures.fingerprint(a) != figures.fingerprint(b)


def test_a_sidecar_path_is_relative_to_the_root(tmp_path):
    inside = tmp_path / "wearables" / "epochs" / "epoch_60s.parquet"
    assert figures.relative_to_root(tmp_path, inside) == "wearables/epochs/epoch_60s.parquet"
    assert figures.relative_to_root("gs://b", "gs://b/wearables/daily.parquet") == "wearables/daily.parquet"
    assert figures.relative_to_root(tmp_path, "/elsewhere/x.parquet") == "x.parquet"


def test_a_sidecar_names_a_file_under_the_root_with_forward_slashes_on_every_os(tmp_path):
    """A native Windows path (backslashes) is named as on macOS: relative, and with `/`."""
    file = tmp_path / "wearables" / "epochs_60s.parquet"
    assert figures.relative_to_root(tmp_path, file) == "wearables/epochs_60s.parquet"
    assert figures.relative_to_root(str(tmp_path), str(file)) == "wearables/epochs_60s.parquet"
    assert figures.relative_to_root(tmp_path / "elsewhere", file) == "epochs_60s.parquet"
