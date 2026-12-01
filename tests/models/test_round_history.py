"""What a round records -- ``history.parquet``, TensorBoard, and nothing for a round with no context.

The names it pins:
``riseup.models.train.logging.recording.RecordingContext`` and
``recording.recording_factory(*, wandb=None)``, whose factory ``experiments.pipeline.run_rounds``
hands to ``run_experiment(..., context_factory=)`` on every run. What it pins,
on an invented root (``tests/models/_recording.py``) under ``single_split``:

- **a network's round** (an ``mlp`` rung at toy size; its select and its refit round) holds
  ``history.parquet`` with exactly the columns and dtypes ``step`` int64, ``epoch`` Int64,
  ``set`` string, ``name`` string, ``value`` float64, ``n_participants`` Int64, ``seconds``
  float64, one row per (step, set, name); per epoch and set the loss and every tracked
  metric (the select round's ``fit`` and ``select`` sets; the refit's ``fit`` only, it has no
  selection data); per optimiser step the training loss, learning rate, gradient norm and
  throughput; and TensorBoard event files holding the same series;
- **a boosting round** (``hgb``, and ``xgboost`` in a process without torch) holds its
  per-iteration curve in ``history.parquet``, ``epoch`` the iteration; **other classical
  rounds** (``logreg``, ``dummy_prior``) hold no history and no event file;
- with W&B off no round holds ``wandb/`` and ``wandb`` is never called; no round writes
  ``plots/`` (a path rule only: nothing writes there yet);
- **a round with no context** (``context_factory=None``) holds none of these (the null
  context), and recording changes no prediction.

Where no name is pinned, the tests read the substance: the training set is
``fit`` (``fit/loss``; the training loop's ``train/loss`` accepted), a learning rate is ``lr`` or
``learning_rate``, a gradient norm a name holding ``grad``, a throughput a name holding
``per_s`` or ``throughput``; epochs may count from 0 or 1.
"""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import textwrap

import pandas as pd
import pytest

from riseup.models.train.logging import wandb_sink
from tests.models import _recording as rc

pytest.importorskip("sklearn")
pytest.importorskip("torch")

RUNGS = {"net": rc.MLP_RUNG, "boost": rc.BOOST_RUNG, "linear": rc.LINEAR_RUNG, "prior": rc.PRIOR_RUNG}
KEYS = ("mlp", "hgb", "logreg", "dummy_prior")
TRAINING_SETS = ("fit", "train")


def _run(root: pathlib.Path, spec: pathlib.Path, *, null_context: bool = False):
    """``experiments.run`` on ``root`` with a fake ``wandb`` in place; ``null_context`` drops the factory."""
    from riseup import experiments
    from riseup.models import experiment as ex

    with pytest.MonkeyPatch.context() as patch:
        fake = rc.install_fake_wandb(patch)
        if null_context:
            real = ex.run_experiment

            def without_context(plan, **kwargs):
                kwargs["context_factory"] = None
                return real(plan, **kwargs)

            patch.setattr(ex, "run_experiment", without_context)
        experiments.run(root, spec, progress=False, device="cpu")
    return fake


@pytest.fixture(scope="module")
def plain(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ms4-history")
    root = rc.write_root(directory / "root")
    fake = _run(root, rc.spec(directory, RUNGS))
    return root, fake


@pytest.fixture(scope="module")
def null(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ms4-null")
    root = rc.write_root(directory / "root")
    _run(root, rc.spec(directory, RUNGS), null_context=True)
    return root


def _rounds(root, model):
    rounds = rc.rounds_of(root, model, KEYS)
    assert set(rounds) == {"select", "refit"}, f"{model}: {sorted(rounds)}"
    return rounds


def _series(history: pd.DataFrame, set_name: str | None, name: str) -> pd.DataFrame:
    """The rows of one ``<set>/<name>`` series; ``set_name`` ``None`` for any set."""
    rows = history[history["name"] == name]
    return rows if set_name is None else rows[rows["set"] == set_name]


def _training(history: pd.DataFrame) -> pd.DataFrame:
    rows = history[history["set"].isin(TRAINING_SETS)]
    assert len(rows), f"no training rows (set {TRAINING_SETS}): sets {sorted(history['set'].unique())}"
    return rows


def _consecutive(values) -> list[int]:
    values = sorted(int(v) for v in values)
    assert values, "an empty series"
    assert values[0] in (0, 1) and values == list(range(values[0], values[0] + len(values))), values
    return values


# --- a network's round ------------------------------------------------------------------------


@pytest.mark.parametrize("role", ["select", "refit"])
def test_a_networks_round_holds_a_history_with_exactly_the_pinned_columns(plain, role):
    root, _ = plain
    history = rc.read_history(_rounds(root, "mlp")[role])
    assert {c: str(d) for c, d in history.dtypes.items()} == rc.HISTORY_DTYPES
    assert list(history.columns) == list(rc.HISTORY_DTYPES)
    assert len(history), "an empty history"


@pytest.mark.parametrize("role", ["select", "refit"])
def test_a_history_holds_one_row_per_step_set_and_name_each_named_as_the_sink_names_it(plain, role):
    root, _ = plain
    history = rc.read_history(_rounds(root, "mlp")[role])
    duplicated = history[history.duplicated(["step", "set", "name"], keep=False)]
    assert duplicated.empty, duplicated.head(10).to_string()
    names = (history["set"] + "/" + history["name"]).tolist()
    assert all(wandb_sink.SCALAR_NAME.match(n) for n in names), sorted({n for n in names
                                                                        if not wandb_sink.SCALAR_NAME.match(n)})
    assert (history["step"] >= 0).all()
    assert history["seconds"].notna().all() and (history["seconds"] >= 0).all(), "seconds since the round began"
    assert history["n_participants"].dropna().ge(1).all()


def test_seconds_run_forward_within_a_series(plain):
    root, _ = plain
    history = rc.read_history(_rounds(root, "mlp")["select"])
    for (set_name, name), series in history.groupby(["set", "name"]):
        ordered = series.sort_values("step")["seconds"].tolist()
        assert ordered == sorted(ordered), f"{set_name}/{name}: seconds run backwards"


def test_a_select_round_records_per_epoch_the_loss_and_every_tracked_metric_on_each_set(plain):
    """Per epoch and set, the loss and every tracked metric; patience above the budget, so every epoch runs."""
    root, _ = plain
    history = rc.read_history(_rounds(root, "mlp")["select"])
    per_epoch = history[history["epoch"].notna()]
    fit_epochs = _consecutive(_series(_training(per_epoch), None, "loss")["epoch"].unique())
    assert len(fit_epochs) == rc.MLP["max_epochs"], fit_epochs
    for name in ("loss", *rc.TRACKED):
        epochs = _series(per_epoch, "select", name)["epoch"].unique()
        assert sorted(int(e) for e in epochs) == fit_epochs, f"select/{name} at epochs {sorted(epochs)}"


def test_a_refit_round_records_its_training_per_epoch_and_nothing_on_selection_data(plain):
    root, _ = plain
    history = rc.read_history(_rounds(root, "mlp")["refit"])
    epochs = _consecutive(_series(_training(history), None, "loss")["epoch"].dropna().unique())
    assert 1 <= len(epochs) <= rc.MLP["max_epochs"]
    assert "select" not in set(history["set"]), "a refit has no selection data to record"


@pytest.mark.parametrize("role", ["select", "refit"])
def test_a_networks_round_records_per_step_the_loss_learning_rate_gradient_norm_and_throughput(plain, role):
    """Per (optimiser) step, finer than the epochs: an epoch here is several steps (12 or 24 people / 8)."""
    root, _ = plain
    training = _training(rc.read_history(_rounds(root, "mlp")[role]))
    names = set(training["name"])
    found = {
        "loss": [n for n in names if n == "loss"],
        "learning rate": [n for n in names if n in ("lr", "learning_rate")],
        "gradient norm": [n for n in names if "grad" in n],
        "throughput": [n for n in names if "per_s" in n or "throughput" in n],
    }
    missing = [what for what, matched in found.items() if not matched]
    assert not missing, f"no training {missing} in {sorted(names)}"
    n_epochs = training["epoch"].dropna().nunique()
    for what, (name, *_) in found.items():
        steps = training[training["name"] == name]["step"].nunique()
        assert steps > n_epochs, f"{what} ({name}) at {steps} steps over {n_epochs} epochs: not per step"


@pytest.mark.parametrize("role", ["select", "refit"])
def test_a_networks_round_holds_tensorboard_events_with_its_history(plain, role):
    pytest.importorskip("tensorboard")
    root, _ = plain
    round_dir = _rounds(root, "mlp")[role]
    assert rc.event_files(round_dir), f"{round_dir.name} holds no TensorBoard event file"
    history = rc.read_history(round_dir)
    tags = rc.tensorboard_scalars(round_dir)
    for (set_name, name), series in history.groupby(["set", "name"]):
        tag = f"{set_name}/{name}"
        assert tag in tags, f"{tag} is in the history but not in TensorBoard ({sorted(tags)})"
        assert tags[tag] == {int(s) for s in series["step"]}, tag


# --- boosting and the other classical rounds ---------------------------------------------------


def _check_curve(history: pd.DataFrame, where: str) -> None:
    assert {c: str(d) for c, d in history.dtypes.items()} == rc.HISTORY_DTYPES, where
    assert len(history), f"{where}: an empty curve"
    assert history["epoch"].notna().all(), f"{where}: epoch is the iteration, on every row"
    assert history["value"].map(rc.finite_number).all(), where
    for (set_name, name), series in history.groupby(["set", "name"]):
        assert wandb_sink.SCALAR_NAME.match(f"{set_name}/{name}"), (set_name, name)
        iterations = _consecutive(series["epoch"])
        assert len(iterations) == len(series), f"{where} {set_name}/{name}: two rows for one iteration"
        assert len(iterations) >= 2, f"{where} {set_name}/{name}: early stopping ran at least two iterations"


def test_a_boosting_round_holds_its_per_iteration_curve(plain):
    root, _ = plain
    round_dir = _rounds(root, "hgb")["select"]
    _check_curve(rc.read_history(round_dir), round_dir.name)


@pytest.mark.parametrize("model", ["logreg", "dummy_prior"])
def test_other_classical_rounds_hold_no_history(plain, model):
    root, _ = plain
    for role, round_dir in _rounds(root, model).items():
        assert not (round_dir / rc.HISTORY).exists(), f"{model} {role}: a classical round has no history"
        assert not rc.event_files(round_dir), f"{model} {role}: a classical round has no TensorBoard events"
        assert not (round_dir / rc.WANDB_DIR).exists(), f"{model} {role}"


_FRESH = """
    import json, sys
    from riseup import experiments
    experiments.run(sys.argv[1], sys.argv[2], progress=False)
    print(json.dumps({"torch": "torch" in sys.modules, "wandb": "wandb" in sys.modules}))
"""


@pytest.fixture(scope="module")
def fresh(tmp_path_factory):
    """XGBoost runs in a process where torch is never loaded (``models/openmp``: they crash together on macOS)."""
    pytest.importorskip("xgboost")
    directory = tmp_path_factory.mktemp("ms4-xgboost")
    root = rc.write_root(directory / "root")
    path = rc.spec(directory, {"xgb": rc.XGB_RUNG, "boost": rc.BOOST_RUNG, "prior": rc.PRIOR_RUNG})
    repo = pathlib.Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", textwrap.dedent(_FRESH), str(root), str(path)],
                            capture_output=True, text=True, timeout=600, cwd=repo, check=False, encoding="utf-8")
    assert result.returncode == 0, result.stderr[-3000:]
    return root, json.loads(result.stdout.strip().splitlines()[-1])


def test_an_xgboost_round_holds_its_per_iteration_curve(fresh):
    root, _ = fresh
    keys = ("xgboost", "hgb", "dummy_prior")
    round_dir = rc.rounds_of(root, "xgboost", keys)["select"]
    _check_curve(rc.read_history(round_dir), round_dir.name)
    for role, prior in rc.rounds_of(root, "dummy_prior", keys).items():
        assert not (prior / rc.HISTORY).exists(), f"dummy_prior {role}"


def test_a_table_only_experiment_records_without_loading_torch_or_wandb(fresh):
    """The recording context keeps ``riseup.run.experiment``'s promise: a table-only run loads no torch, and W&B off no wandb."""
    _, out = fresh
    assert out == {"torch": False, "wandb": False}, out


# --- what no round holds ---------------------------------------------------------------------


def test_with_wandb_off_no_round_holds_a_wandb_record_and_wandb_is_never_called(plain):
    root, fake = plain
    assert rc.fitted_rounds(root)
    assert fake.runs == [] and fake.logins == [], "W&B is opt-in"
    for round_dir in rc.round_dirs(root):
        assert not (round_dir / rc.WANDB_DIR).exists(), round_dir.name


def test_no_round_writes_plots_yet(plain):
    """``plots/`` is reserved by a path rule (``runs.plot_path``); nothing writes there yet."""
    root, _ = plain
    rounds = rc.round_dirs(root)
    assert rounds, "no round directory to look in"
    for round_dir in rounds:
        assert not (round_dir / rc.PLOTS).exists(), round_dir.name


def test_a_round_with_no_context_holds_none_of_these(null):
    rounds = rc.fitted_rounds(null)
    assert {rc.model_of(d, KEYS) for d in rounds} == set(KEYS), "every rung fitted under the null context"
    for round_dir in rounds:
        held = [name for name in (rc.HISTORY, rc.TENSORBOARD, rc.WANDB_DIR, rc.PLOTS) if (round_dir / name).exists()]
        assert not held, f"{round_dir.name} holds {held} with no context"


def test_recording_changes_no_prediction(plain, null):
    """A context watches; it decides nothing: every round's predictions equal those of the run with no context."""
    root, _ = plain
    for model in KEYS:
        recorded, bare = _rounds(root, model), _rounds(null, model)
        for role in ("select", "refit"):
            a, b = rc.predictions_of(recorded[role]), rc.predictions_of(bare[role])
            assert a.keys() == b.keys() and a, (model, role, sorted(a), sorted(b))
            for name in a:
                pd.testing.assert_frame_equal(a[name], b[name], obj=f"{model} {role} {name}")
