"""W&B -- the mode by root, the account, the mapping, the allow-list and the floor.

The names it pins: ``wandb_sink.mode_for_root(root) -> "offline" | "online"``, the
runner flags ``--wandb``, ``--wandb-project`` (required with it) and ``--wandb-entity``
(carried by ``ExperimentOptions``), and the recording context the pipeline passes
(``recording.recording_factory(*, wandb=...)``). **No test touches the network**: a
fake ``wandb`` module stands in ``sys.modules`` (``tests/models/_recording.FakeWandb``),
recording every ``init``, everything logged, and the file a real run would write in its
``dir``. What it pins, on invented roots running a toy ``mlp`` rung under ``single_split``
(a select round and its refit, so two W&B runs):

- **mode by root**: ``mode_for_root`` says ``offline`` for ``gs://`` and ``online``
  for a local root, reading nothing, and its docstring and a comment say offline holds until
  the data's terms allow. A local root runs online; a ``gs://`` root (a local
  directory standing in for the bucket, as the store's bucket tests do) runs offline, W&B's
  files written to a scratch directory outside the bucket, copied whole into the round's
  ``wandb/`` once the run is finished, and the scratch deleted; and the mode comes from
  ``mode_for_root`` alone (patched to ``offline``, a local root runs offline).
- **the account**: the project and entity come from the flags; no flag takes a key,
  token or email; ``--wandb-project`` is required with ``--wandb``; a key in the
  environment reaches no ``init`` argument and no file under the root; no email is sent.
- **the mapping**: one W&B run per round (its name or id holds the round's hash), the
  group the task node (its hash), the job type the learner (its hash), the config the
  setting (``fit.resolve_params``), and nothing of the task or the root in it.
- **the allow-list**: finite numbers only, no weights, files or media (the fake refuses
  them), no code, git or host metadata, system metrics on.
- **The floor** is ``wandb_sink.floor_for_root(root)``, ``max(declared, 20)`` on every root:
  every finite scalar of the round's ``history.parquet`` is sent exactly when
  it is over more than that many participants (or over none: a learning rate), so even an
  undeclared local root withholds a value over 20 people or fewer.
- W&B changes no prediction.
"""

from __future__ import annotations

import collections
import dataclasses
import inspect
import json
import math
import pathlib
import re

import pandas as pd
import pytest

from riseup.models.train.logging import wandb_sink
from tests.models import _recording as rc

pytest.importorskip("sklearn")
pytest.importorskip("torch")

PROJECT, ENTITY = "riseup-tests", "team"
RUNGS = {"net": rc.MLP_RUNG}
KEYS = ("mlp",)
#: A key in the environment, as ``wandb login`` or ``WANDB_API_KEY`` would leave one: it must reach nothing.
KEY = "riseuptestkey0123456789abcdef0123456789abcd"
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
REPO = pathlib.Path(__file__).resolve().parents[3]


def _experiments_run(root, spec, *, filesystem=None, patch_mode=None, **option_fields):
    """``experiments.run`` with W&B on and a fake ``wandb``; ``patch_mode`` replaces ``mode_for_root``'s answer."""
    from riseup import experiments

    with pytest.MonkeyPatch.context() as patch:
        fake = rc.install_fake_wandb(patch)
        if patch_mode is not None:
            patch.setattr(wandb_sink, "mode_for_root", lambda root: patch_mode)
        experiments.run(root, spec, filesystem=filesystem, progress=False, device="cpu",
                        options=rc.options(wandb=True, wandb_project=PROJECT, **option_fields))
    return fake


@pytest.fixture(scope="module")
def online(tmp_path_factory):
    """Through the runner, as a user types it, with a key in the environment."""
    from riseup.run import experiment as runner

    directory = tmp_path_factory.mktemp("ms4-wandb-online")
    root = rc.write_root(directory / "root")
    spec = rc.spec(directory, RUNGS)
    with pytest.MonkeyPatch.context() as patch:
        fake = rc.install_fake_wandb(patch)
        patch.setenv("WANDB_API_KEY", KEY)
        try:
            code = runner.main(["--data-root", str(root), "--experiment", str(spec), "--device", "cpu", "--wandb",
                                "--wandb-project", PROJECT, "--wandb-entity", ENTITY])
        except SystemExit as stop:
            code = stop.code
    assert code == 0, f"the runner exited {code}"
    return root, spec, fake


@pytest.fixture(scope="module", params=[5, 30], ids=["declared-5", "declared-30"])
def declared(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp(f"ms4-wandb-declared-{request.param}")
    root = rc.write_root(directory / "root", disclosure_floor=request.param)
    return root, request.param, _experiments_run(root, rc.spec(directory, RUNGS))


@pytest.fixture(scope="module")
def bucket(tmp_path_factory):
    """A ``gs://`` root, a local directory standing in for the bucket (``pyarrow.fs.SubTreeFileSystem``)."""
    from pyarrow import fs

    directory = tmp_path_factory.mktemp("ms4-wandb-bucket")
    root = rc.write_root(directory / "bucket" / "root")
    filesystem = fs.SubTreeFileSystem(str(directory), fs.LocalFileSystem())
    fake = _experiments_run("gs://bucket/root", rc.spec(directory / "specs", RUNGS), filesystem=filesystem)
    return root, directory / "bucket", fake


@pytest.fixture(scope="module")
def forced_offline(tmp_path_factory):
    directory = tmp_path_factory.mktemp("ms4-wandb-forced")
    root = rc.write_root(directory / "root")
    return root, _experiments_run(root, rc.spec(directory, RUNGS), patch_mode="offline")


@pytest.fixture(scope="module")
def without_wandb(tmp_path_factory):
    from riseup import experiments

    directory = tmp_path_factory.mktemp("ms4-wandb-off")
    root = rc.write_root(directory / "root")
    experiments.run(root, rc.spec(directory, RUNGS), progress=False, device="cpu")
    return root


def _rounds(root) -> dict[str, pathlib.Path]:
    rounds = rc.rounds_of(root, "mlp", KEYS)
    assert set(rounds) == {"select", "refit"}, sorted(rounds)
    return rounds


def _run_of(fake: rc.FakeWandb, round_dir: pathlib.Path) -> rc.FakeRun:
    """The one W&B run whose name or id holds the round's hash (a run is a setting's round)."""
    h = rc.level_hash(round_dir)
    runs = [r for r in fake.runs if h in f"{r.kwargs.get('name')} {r.kwargs.get('id')}"]
    assert len(runs) == 1, f"{len(runs)} W&B runs name {round_dir.name} (of {len(fake.runs)})"
    return runs[0]


def _setting(run: rc.FakeRun, key: str, default=None):
    settings = run.kwargs.get("settings")
    settings = settings if isinstance(settings, dict) else {}
    return settings.get(key, run.kwargs.get(key, default))


def _copied(run: rc.FakeRun, round_dir: pathlib.Path) -> list[pathlib.Path]:
    """The round's copies of the file the run wrote."""
    directory = round_dir / rc.WANDB_DIR
    return sorted(directory.rglob(f"run-{run.id}{rc.RUN_FILE_SUFFIX}")) if directory.exists() else []


# --- the mode by root --------------------------------------------------------------------------


@pytest.mark.parametrize("root, mode", [
    ("gs://example-bucket/root", "offline"),
    ("gs://never-a-real-bucket", "offline"),
    ("data/AoU", "online"),
    ("/tmp/somewhere/root", "online"),
    (pathlib.Path("/tmp/somewhere/root"), "online"),
])
def test_mode_for_root_is_offline_on_a_bucket_and_online_locally(root, mode):
    assert wandb_sink.mode_for_root(root) == mode


def test_mode_for_root_reads_nothing(tmp_path):
    """A pure function of the root's name: a local path that does not exist is still online."""
    assert wandb_sink.mode_for_root(tmp_path / "missing") == "online"
    assert list(tmp_path.iterdir()) == []


def test_mode_for_root_says_offline_holds_until_the_datas_terms_allow():
    """Its docstring and a comment say so, and lifting it is a change to this one function."""
    function = wandb_sink.mode_for_root
    assert re.search(r"terms\s+allow", function.__doc__ or "", re.IGNORECASE), function.__doc__
    comments = [line for line in inspect.getsource(function).splitlines() if line.strip().startswith("#")]
    assert any("terms allow" in line.lower() for line in comments), "no comment says offline waits for the terms"


def test_a_local_root_runs_wandb_online(online):
    root, _, fake = online
    assert len(fake.runs) == len(_rounds(root)) == 2
    for run in fake.runs:
        assert run.mode in (None, "online"), run.mode


def test_a_bucket_root_runs_wandb_offline(bucket):
    root, _, fake = bucket
    assert len(fake.runs) == len(_rounds(root)) == 2
    for run in fake.runs:
        assert run.mode == "offline", run.mode


def test_on_a_bucket_wandbs_files_go_to_scratch_outside_it_and_into_the_round_when_finished(bucket):
    root, stand_in, fake = bucket
    for role, round_dir in _rounds(root).items():
        run = _run_of(fake, round_dir)
        assert run.directory is not None, f"{role}: wandb.init was given no dir, so W&B would write into the cwd"
        assert stand_in.resolve() not in run.directory.resolve().parents, f"{role}: W&B wrote into the bucket"
        assert REPO not in run.directory.resolve().parents, f"{role}: W&B wrote into the repository"
        assert not run.directory.exists(), f"{role}: the scratch {run.directory} was not deleted"
        copies = _copied(run, round_dir)
        assert len(copies) == 1, f"{role}: the round's wandb/ holds {copies}"
        assert copies[0].read_text(encoding="utf-8") == run.text, f"{role}: the copy is not the finished run's files"
        assert run.text.rstrip().endswith("finished 0"), run.text
        assert (round_dir / rc.HISTORY).exists() and rc.event_files(round_dir), f"{role}: the round's own records"


def test_the_mode_comes_from_mode_for_root_alone(forced_offline):
    """Patched to say offline, a local root runs offline: lifting the bucket rule is a change to that one function."""
    root, fake = forced_offline
    for role, round_dir in _rounds(root).items():
        run = _run_of(fake, round_dir)
        assert run.mode == "offline", (role, run.mode)
        copies = _copied(run, round_dir)
        assert len(copies) == 1 and copies[0].read_text(encoding="utf-8") == run.text, (role, copies)


@pytest.mark.parametrize("which", ["online", "forced_offline"])
def test_every_run_is_finished_and_a_round_with_wandb_on_keeps_its_wandb_record(which, request):
    """With W&B on, a network's round holds ``wandb/``; scratch outside the round is deleted."""
    found = request.getfixturevalue(which)
    root, fake = found[0], found[-1]
    for role, round_dir in _rounds(root).items():
        run = _run_of(fake, round_dir)
        assert run.finish_calls >= 1 and run.finished == 0, (role, run.finish_calls, run.finished)
        assert run.directory is not None, f"{role}: wandb.init was given no dir"
        if round_dir.resolve() not in run.directory.resolve().parents and run.directory.resolve() != round_dir.resolve():
            assert not run.directory.exists(), f"{role}: the scratch {run.directory} was not deleted"
        copies = _copied(run, round_dir)
        assert len(copies) == 1 and copies[0].read_text(encoding="utf-8") == run.text, (role, copies)


# --- the account -------------------------------------------------------------------------------


def test_the_project_and_entity_come_from_the_flags(online, declared):
    _, _, fake = online
    for run in fake.runs:
        assert run.kwargs.get("project") == PROJECT and run.kwargs.get("entity") == ENTITY, run.kwargs
    _, _, unnamed = declared
    for run in unnamed.runs:
        assert run.kwargs.get("project") == PROJECT and run.kwargs.get("entity") is None, run.kwargs


def _parser_options(parser) -> list[str]:
    return [option for action in parser._actions for option in action.option_strings]


def test_no_flag_takes_a_key_a_token_or_an_email():
    """A command line is recorded (manifests, shell history), so a key is never a flag; the user logs in to W&B."""
    from riseup.run import experiment as runner
    from riseup.run import pretrain

    for module in (runner, pretrain):
        options = _parser_options(module.build_parser())
        bad = [o for o in options if re.search(r"key|token|secret|passw|e-?mail|login|user", o, re.IGNORECASE)]
        assert not bad, (module.__name__, bad)
    fields = [f.name for f in dataclasses.fields(rc.options())]
    assert not [f for f in fields if re.search(r"key|token|secret|passw|e-?mail", f, re.IGNORECASE)], fields


def test_wandb_project_is_required_with_wandb(online, capsys):
    from riseup.run import experiment as runner

    root, spec, _ = online
    before = sorted(p.name for p in rc.round_dirs(root))
    try:
        code = runner.main(["--data-root", str(root), "--experiment", str(spec), "--wandb"])
    except SystemExit as stop:
        code = stop.code
    assert code == 2, code
    assert "wandb-project" in capsys.readouterr().err
    assert sorted(p.name for p in rc.round_dirs(root)) == before


def test_the_key_reaches_no_argument_and_no_record(online):
    root, _, fake = online
    assert fake.runs
    for run in fake.runs:
        assert KEY not in json.dumps(run.kwargs, default=str), "the key was handed to wandb.init"
        assert KEY not in json.dumps(dict(run.config), default=str)
    for _, kwargs in fake.logins:
        assert "key" not in kwargs and KEY not in json.dumps(kwargs, default=str), kwargs
    leaked = [p for p in root.rglob("*") if p.is_file() and KEY.encode() in p.read_bytes()]
    assert not leaked, leaked


def test_no_email_is_sent(online):
    _, _, fake = online
    for run in fake.runs:
        sent_text = json.dumps({"init": run.kwargs, "config": dict(run.config), "summary": run.summary}, default=str)
        assert not EMAIL.search(sent_text), EMAIL.search(sent_text)
        assert "email" not in sent_text.lower()


# --- the mapping -------------------------------------------------------------------------------


def test_each_round_is_one_run_grouped_by_its_task_with_its_learner_as_job_type(online):
    root, _, fake = online
    rounds = _rounds(root)
    assert len(fake.runs) == len(rounds), "one W&B run per round"
    groups, job_types = set(), set()
    for role, round_dir in rounds.items():
        run = _run_of(fake, round_dir)
        task, learner = round_dir.parents[2], round_dir.parents[1]
        assert rc.level_hash(task) in str(run.kwargs.get("group")), (role, run.kwargs.get("group"), task.name)
        assert rc.level_hash(learner) in str(run.kwargs.get("job_type")), (role, run.kwargs.get("job_type"))
        groups.add(run.kwargs.get("group"))
        job_types.add(run.kwargs.get("job_type"))
    assert len(groups) == 1 and len(job_types) == 1, "the two rounds of one learner on one task share both"


def test_the_runs_config_is_the_setting(online):
    from riseup.models import fit

    root, _, fake = online
    setting = fit.resolve_params("mlp", rc.MLP)
    configs = []
    for role, round_dir in _rounds(root).items():
        config = rc.flatten(dict(_run_of(fake, round_dir).config))
        for key, value in setting.items():
            matches = [v for path, v in config.items() if path.split(".")[-1] == key]
            assert value in matches, f"{role}: the setting's {key}={value!r} is not in the config ({config})"
        text = json.dumps(config, default=str)
        assert str(root) not in text and rc.SPLIT not in text and rc.LABELLING not in text, text
        metadata = [p for p in config if re.search(r"git|host|code|commit|version|python|package", p, re.IGNORECASE)]
        assert not metadata, f"{role}: code, git or host metadata in the config: {metadata}"
        configs.append(config)
    assert configs[0] == configs[1], "the two rounds of one setting carry one config"


# --- the allow-list ----------------------------------------------------------------------------


@pytest.mark.parametrize("which", ["online", "bucket"])
def test_wandb_is_initialised_with_no_code_git_or_host_metadata_and_system_metrics_on(which, request):
    fake = request.getfixturevalue(which)[-1]
    assert fake.runs
    for run in fake.runs:
        assert _setting(run, "console") == "off", "stdout and stderr may quote data values"
        assert _setting(run, "save_code") is False
        assert _setting(run, "disable_git") is True
        assert _setting(run, "x_disable_meta") is True, "no host metadata"
        assert _setting(run, "x_disable_stats", False) is False, "system metrics stay on"


@pytest.mark.parametrize("which", ["online", "bucket"])
def test_nothing_but_finite_numbers_is_sent_and_no_route_for_weights_is_taken(which, request):
    fake = request.getfixturevalue(which)[-1]
    assert fake.forbidden == [], fake.forbidden
    assert any(run.logged for run in fake.runs), "nothing was sent, so nothing was checked"
    for run in fake.runs:
        for _, values in run.logged:
            for name, value in values.items():
                assert rc.finite_number(value), f"{name}={value!r} sent"
                if "/" in str(name):
                    assert wandb_sink.SCALAR_NAME.match(str(name)), name
        for name, value in run.summary.items():
            assert rc.finite_number(value), f"summary {name}={value!r}"


# --- the floor -----------------------------------------------------------------------------------


def _floor_check(root: pathlib.Path, fake: rc.FakeWandb, floor: int) -> tuple[list[int], list[int]]:
    """Each round's W&B run was sent exactly the finite history scalars over more than ``floor`` people (or over none).

    Returns the participant counts withheld and sent (``None`` counts left out).
    """
    withheld_all, sent_all = [], []
    for role, round_dir in _rounds(root).items():
        run = _run_of(fake, round_dir)
        history = rc.read_history(round_dir)
        expected: collections.Counter = collections.Counter()
        for row in history.itertuples(index=False):
            if not math.isfinite(row.value):
                continue
            n = row.n_participants
            if pd.isna(n) or int(n) > floor:
                expected[(f"{row.set}/{row.name}", float(row.value))] += 1
                if not pd.isna(n):
                    sent_all.append(int(n))
            else:
                withheld_all.append(int(n))
        actual = collections.Counter((name, float(value)) for name, value in rc.sent(run))
        assert actual == expected, (f"{role}: sent but not expected {sorted((actual - expected).elements())[:5]}; "
                                    f"expected but not sent {sorted((expected - actual).elements())[:5]}")
    return withheld_all, sent_all


def test_on_an_undeclared_local_root_a_value_over_twenty_or_fewer_is_withheld(online):
    """No root sends a statistic over 20 people or fewer: a selection metric over 12 is withheld, 24 sent."""
    root, _, fake = online
    withheld, sent = _floor_check(root, fake, floor=20)
    assert 12 in withheld, f"a value over 12 people sent from an undeclared local root (withheld {withheld})"
    assert any(n > 20 for n in sent), f"nothing over more than 20 people was sent ({sorted(set(sent))})"


def test_where_a_floor_is_declared_scalars_under_it_or_twenty_are_withheld(declared):
    """``max(declared, 20)``: declared 5 withholds a value over 12 people and sends one over 24; declared 30 withholds 24."""
    root, value, fake = declared
    floor = max(value, 20)
    withheld, sent = _floor_check(root, fake, floor=floor)
    if value == 5:
        assert 12 in withheld, f"a value over 12 people sent under a declared floor of 5 (withheld {withheld})"
        assert any(n > 20 for n in sent), f"nothing over more than 20 people was sent ({sorted(set(sent))})"
    else:
        assert any(20 < n <= 30 for n in withheld), f"nothing over 21 to 30 people withheld ({withheld})"


def test_on_a_bucket_the_floor_is_twenty(bucket):
    root, _, fake = bucket
    withheld, _ = _floor_check(root, fake, floor=20)
    assert withheld, "nothing over 20 people or fewer was withheld on a gs:// root"


# --- W&B decides nothing --------------------------------------------------------------------------


def test_wandb_changes_no_prediction(online, without_wandb):
    root, _, _ = online
    tracked, bare = _rounds(root), _rounds(without_wandb)
    for role in ("select", "refit"):
        a, b = rc.predictions_of(tracked[role]), rc.predictions_of(bare[role])
        assert a.keys() == b.keys() and a, (role, sorted(a), sorted(b))
        for name in a:
            pd.testing.assert_frame_equal(a[name], b[name], obj=f"{role} {name}")
