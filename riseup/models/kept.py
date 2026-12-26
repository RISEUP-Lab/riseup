"""Kept models: the deployable model of each rung an experiment fitted, its record of purpose, and the pointer to it.

A **kept model** is
a round of the run tree that holds a fitted model's weights (``model/``, written by
``models/io/artifacts.py``) beside its **record of purpose** (``kept.json``): what
it is for, what it reads, how it decides, where it came from. What is kept:

- **by default, the deployable model only**: under ``single_split`` the
  refit (the chosen select round's model when ``refit`` is false); under
  ``nested_cv`` the final round. A rung with replicate seeds keeps the
  replicate of the **first seed listed**, never the best one; a
  permutation control keeps nothing (it models nothing);
- a rung's ``keep_weights`` may ask for more: ``"top_k"`` with ``top_k: k``
  keeps the *k* best settings' select-round weights, ``"all"`` every setting's
  (under ``inner: "cv"`` a setting's weights are its inner rounds'). A
  :class:`SelectKeeper` maintains them **live**, while the search runs: a
  trial's round keeps its model when it is fitted, and the pool is cut back to
  the *k* best once the trial is scored, so at most *k* + 1 weight sets are on
  disk during a search and *k* after it. Settings tied at the pool's edge are
  ordered by a draw seeded with the rung's seed (:func:`edge_priority`), so a
  refit draws the same, and the tie is recorded in the learner's **weights
  record** (``learner-*/kept/weights-<h16>.json``, beside the pointers), which
  also claims the rounds it keeps: weights a pointer or another weights record
  claims are never deleted by a pool cutting back, so what one experiment kept
  survives another;
- an experiment run with ``--keep-scoring-models``
  (``models.experiment.ExperimentOptions.keep_scoring_models``) also keeps
  each **scoring model**: the model of each round whose predictions it scores
  on people held out from it. Under ``nested_cv`` that is each outer round's
  refit; under ``single_split`` a rung's scoring model is its deployable model
  already, and a permutation control's is its refit (its chosen select round
  when ``refit`` is false). A scoring round holds ``model/`` and no
  ``kept.json``: it is no deployable model, so no kept reference resolves to
  it, and it is found through the experiment's record and :func:`holds_model`.
  Its **scoring record** claims it (below).

What this module writes beside the weights:

``kept.json`` (in the kept round)
    :data:`KEPT_FIELDS`, exactly: ``kept_id`` (:func:`kept_id`, the hash
    of the round's identity chain), ``task``, ``inputs``, ``learner``,
    ``setting``, ``chosen_iteration``, ``decision_rule`` (the threshold, the
    aggregation, the level), ``normalisation`` (a network's fitted input
    statistics; ``null`` for a table model), ``provenance``, ``format``; and
    ``weights_sha256`` (:data:`OPTIONAL_KEPT_FIELDS`), the SHA-256 of each file
    of ``model/`` as ``artifacts.save_model`` recorded them
    (``artifacts.weights_checksum``), absent where unknown.
    Written once the round is complete, under its marker (``runs.amend_round``).
    A round is one kept model: the experiment that first keeps it writes its
    record, whose ``decision_rule`` is that experiment's. Another experiment
    keeping the same round under another decision rule (another threshold
    policy, a dummy shared by two experiments) adds its own rule under
    ``decision_rule["experiments"][<analysis_id>]`` when it is recorded
    (:func:`record_experiment`), and a reference naming that experiment
    decides by it (:func:`resolve`): an applied model decides as the
    experiment that names it evaluated it. A per-person detector's
    experiment leaves another experiment's ``kept.json`` untouched instead
    (a variant reusing a primary's stream round):
    its kept entry carries ``decision_rule_source`` :data:`RULE_IN_POINTER`,
    and its rule is held by its pointer alone.
the pointer ``learner-*/kept/<analysis_id>.json``
    ``{"analysis_id", "rungs": {<rung>: {"round", "kept_id"}}}``, ``round`` the
    kept round's path below ``runs/``, and ``weights_sha256``, the checksum of
    the weights the experiment evaluated, where known; rungs sharing a learner
    share it. A
    rung whose rule is not its round's ``kept.json``'s, and was kept so,
    carries it there too: ``"decision_rule"`` and ``"decision_rule_source":
    "pointer"``, which :func:`resolve` reads first.
    :func:`record_experiment` writes it once the experiment's ``analysis_id``
    exists (``experiments.pipeline.score_and_record`` calls it), and removes
    the pointers of the same id an earlier recording left under other
    learners: one reference names one round.
the weights record ``learner-*/kept/weights-<h16>.json``
    The settings a ``top_k`` or ``all`` keeping holds, ranked, every scored
    trial's score, and the tie at its edge (:class:`SelectKeeper`).
the scoring record ``learner-*/kept/scoring-<h16>.json``
    ``{"rounds": [<round id>, ...], "analysis_id"}``: the rounds under the
    learner an experiment keeps as scoring models, sorted, *h16* the hash of
    that list (:func:`write_scoring_records`). Written when the experiment's
    rounds are fitted, with ``analysis_id`` ``null`` (the id does not exist
    yet), and written again with it once the experiment is recorded, or found
    recorded already (:func:`record_scoring`). Its rounds are claimed as a
    pointer's are, so a pool cutting back never deletes a scoring model (under
    ``single_split`` with ``refit`` false a control's scoring round is a select
    round, which a pool could reach). One list of rounds is one record: a
    second experiment keeping the same rounds writes its own id into it.

A **kept reference** names a kept model: ``"<analysis_id>/<rung>"``,
resolved on the root holding the model, or a path to a round directory holding
``kept.json`` (:func:`resolve`). 🛑 A model kept on a ``gs://`` root is never
resolved for another root: applying it elsewhere waits until the data's terms
allow trained weights to leave governed storage, and the refusal comes
before any bucket is touched.
"""

from __future__ import annotations

import dataclasses
import json
import math
import os
import re
import typing as t

from riseup.models import schema
from riseup.models.io import artifacts, runs
from riseup.preprocessing.io import paths

__all__ = [
    "DEFAULT_KEEP_WEIGHTS",
    "KEEP_WEIGHTS",
    "CLUSTER_RULE",
    "CLUSTER_RULE_FIELDS",
    "KEPT_FIELDS",
    "KEPT_ID_PATTERN",
    "OPTIONAL_KEPT_FIELDS",
    "RULE_IN_POINTER",
    "RULE_SOURCE",
    "SCORING_RECORD",
    "SCORING_RECORD_FIELDS",
    "WEIGHTS_SHA256",
    "KeepPlan",
    "KeptModel",
    "KeptRefused",
    "SelectKeeper",
    "check_kept",
    "decision_rule",
    "edge_priority",
    "holds_kept_rule",
    "holds_model",
    "kept_id",
    "load_model",
    "model_dir",
    "parse_reference",
    "pointer_path",
    "read_kept",
    "read_scoring_record",
    "record_experiment",
    "record_scoring",
    "resolve",
    "scoring_record_path",
    "weights_record_path",
    "write_kept",
    "write_scoring_records",
]

#: A rung's ``keep_weights``: the deployable model only; or the *k* best settings' select-round
#: weights beside it; or every setting's.
KEEP_WEIGHTS: tuple[str, ...] = ("chosen", "top_k", "all")
#: What a rung keeps when its spec says nothing: resolved, so writing it moves no id.
DEFAULT_KEEP_WEIGHTS: str = "chosen"

#: ``kept.json``'s fields, exactly.
KEPT_FIELDS: tuple[str, ...] = ("kept_id", "task", "inputs", "learner", "setting", "chosen_iteration",
                                "decision_rule", "normalisation", "provenance", "format")
#: A kept model's id: ``kept-`` and the 16-hex hash of its round's identity chain.
#: The fields ``kept.json`` holds only when they say something: ``validated``, written
#: ``false`` when nothing validated the kept model (a task without labels of its kind); absent means it was
#: validated, as on every kept model of a labelled experiment, so no earlier ``kept.json`` changes.
#: ``weights_sha256``, the checksum of the files of ``model/`` (``artifacts.weights_checksum``), is written where
#: the weights recorded one: a model written before the checksum existed has none (unknown, never a mismatch).
OPTIONAL_KEPT_FIELDS: tuple[str, ...] = ("validated", "weights_sha256")

#: The checksum's field, in ``kept.json`` and in a pointer's rung entry.
WEIGHTS_SHA256: str = "weights_sha256"

KEPT_ID_PATTERN = re.compile(r"^kept-[0-9a-f]{16}$")
#: A weights record's name under ``learner-*/kept/`` (a pointer is ``ex-<h16>.json``).
WEIGHTS_RECORD = re.compile(r"^weights-[0-9a-f]{16}\.json$")
#: A scoring record's name under ``learner-*/kept/`` (:func:`write_scoring_records`).
SCORING_RECORD = re.compile(r"^scoring-[0-9a-f]{16}\.json$")
#: A scoring record's fields, exactly.
SCORING_RECORD_FIELDS: tuple[str, ...] = ("rounds", "analysis_id")
_POINTER = re.compile(r"^ex-[0-9a-f]{16}\.json$")
_REFERENCE = re.compile(
    r"^(?P<analysis_id>ex-[0-9a-f]{16})/(?P<rung>[A-Za-z0-9._-]+?)"
    rf"(?:{re.escape(schema.SEED_SEPARATOR)}(?P<seed>\d+))?$"
)


def parse_reference(text: t.Any) -> tuple[str, str, int | None] | None:
    """A kept reference's first form, ``<analysis_id>/<rung>[@seed<k>]``, read: its analysis id, its rung (without
    the replicate's suffix) and the seed it names; ``None`` for any other text (a round directory's path).

    The one grammar of a kept reference: :func:`resolve` reads it, and so does the ``apply`` protocol's spec
    (``models.experiment``).
    """
    match = _REFERENCE.fullmatch(str(text).strip())
    if match is None:
        return None
    return match["analysis_id"], match["rung"], None if match["seed"] is None else int(match["seed"])


class KeptRefused(ValueError):
    """A kept model that cannot be used as asked: an unknown reference, a model kept on a ``gs://`` root asked for
    elsewhere, a record off its contract. The message names what is refused."""


# --- the round's identity --------------------------------------------------------------


def kept_id(round_id: str) -> str:
    """A kept model's id: ``kept-`` + BLAKE2b (8 bytes) of the round's identity chain.

    The chain is the four level hashes of the round's path (task, learner,
    setting, round), never a label, an outer round's number or a rung's name:
    one round is one kept model, whichever experiment keeps it.
    """
    names = runs.split_round_id(round_id)
    chain = {level: name.rsplit("-", 1)[1] for level, name in names.items()}
    return "kept-" + runs.h16(chain)


def model_dir(root: paths.StorePath, round_id: str) -> paths.StorePath:
    """A round's ``model/`` directory (``runs.MODEL_DIRNAME``), without creating it."""
    return paths.join(runs.run_dir(root, round_id), runs.MODEL_DIRNAME)


def holds_model(root: paths.StorePath, round_id: str, *, filesystem=None) -> bool:
    """Whether the round holds a whole kept model (``artifacts.has_model``)."""
    return artifacts.has_model(model_dir(root, round_id), filesystem=filesystem) is not None


# --- kept.json -------------------------------------------------------------------------


def check_kept(record: t.Any) -> None:
    """``kept.json``'s gate: exactly :data:`KEPT_FIELDS`, a ``kept_id``, a known format, the decision rule's keys.

    Raises
    ------
    KeptRefused
        Naming what is off the contract.
    """
    if not isinstance(record, t.Mapping):
        raise KeptRefused(f"a kept model's record of purpose is a mapping, got {type(record).__name__}")
    missing, extra = sorted(set(KEPT_FIELDS) - set(record)), sorted(set(record) - set(KEPT_FIELDS))
    extra = [k for k in extra if k not in OPTIONAL_KEPT_FIELDS]
    if missing or extra:
        raise KeptRefused(f"kept.json holds exactly {list(KEPT_FIELDS)} (and {list(OPTIONAL_KEPT_FIELDS)} where it "
                          f"says so); missing {missing}, unexpected {extra}")
    if "validated" in record and record["validated"] is not False:
        raise KeptRefused(f"kept.json's validated is written only as false (nothing validated the model), got "
                          f"{record['validated']!r}")
    if not isinstance(record["kept_id"], str) or not KEPT_ID_PATTERN.fullmatch(record["kept_id"]):
        raise KeptRefused(f"kept.json's kept_id is 'kept-<16 hex>', got {record['kept_id']!r}")
    if record["format"] not in artifacts.MODEL_FORMATS:
        raise KeptRefused(f"kept.json's format is one of {list(artifacts.MODEL_FORMATS)}, got {record['format']!r}")
    rule = record["decision_rule"]
    if isinstance(rule, t.Mapping) and rule.get("rule") == CLUSTER_RULE:
        _check_cluster_rule(rule)
        return
    if isinstance(rule, t.Mapping) and rule.get("rule") == ALARM_RULE:
        _check_alarm_rule(rule)
        return
    if not isinstance(rule, t.Mapping) or not {"threshold", "aggregation", "level"} <= set(rule):
        raise KeptRefused(f"kept.json's decision_rule holds threshold, aggregation and level, got {rule!r}")


#: A kept clustering model's decision rule: it assigns each key to its nearest cluster,
#: in place of the threshold form every other task's kept model keeps.
CLUSTER_RULE: str = "nearest_cluster"

#: The keys of :data:`CLUSTER_RULE`'s rule, exactly (the later experiments' rules beside them, ``EXPERIMENT_RULES``).
CLUSTER_RULE_FIELDS: tuple[str, ...] = ("rule", "level", "pool", "n_clusters", "positive_cluster",
                                        "positive_cluster_from")


def _check_cluster_rule(rule: t.Mapping[str, t.Any]) -> None:
    """A clustering rule: exactly :data:`CLUSTER_RULE_FIELDS`; ``positive_cluster`` (the cluster with the largest
    share of the positive class, identified on the kept round's selection data) and ``positive_cluster_from``
    (``"task_select"`` or the select part it was read on) both set or both null (a round with no selection data:
    ``nested_cv``'s final round, ``descriptive``)."""
    keys = set(rule) - {EXPERIMENT_RULES}
    if keys != set(CLUSTER_RULE_FIELDS):
        raise KeptRefused(f"a kept clustering model's decision_rule holds exactly {list(CLUSTER_RULE_FIELDS)}, got "
                          f"{sorted(keys)}")
    if (rule["positive_cluster"] is None) != (rule["positive_cluster_from"] is None):
        raise KeptRefused("a kept clustering model's positive_cluster and positive_cluster_from are set together "
                          "(the cluster, and the selection data it was identified on) or both null")
    n = rule["n_clusters"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 2:
        raise KeptRefused(f"a kept clustering model's n_clusters is a whole number >= 2, got {n!r}")
    j = rule["positive_cluster"]
    if j is not None and (isinstance(j, bool) or not isinstance(j, int) or not 0 <= j < n):
        raise KeptRefused(f"a kept clustering model's positive_cluster is a cluster index below {n}, got {j!r}")


#: A kept novelty detector's decision rule: the alarm policy, the daily score's
#: *M* and the threshold the selection data calibrated to the budget, in place of the threshold form.
ALARM_RULE: str = "alarm_policy"

#: The keys of :data:`ALARM_RULE`'s rule, exactly (the later experiments' rules beside them, ``EXPERIMENT_RULES``).
ALARM_RULE_FIELDS: tuple[str, ...] = ("rule", "policy", "top_m", "threshold", "quiet_period_days", "budget",
                                      "calibrated_on", "population")


def _check_alarm_rule(rule: t.Mapping[str, t.Any]) -> None:
    """A novelty detector's rule: exactly :data:`ALARM_RULE_FIELDS`, a policy named, a finite threshold, *M* and *R*
    whole numbers of at least 1, a positive budget, the subsets it was calibrated on."""
    keys = set(rule) - {EXPERIMENT_RULES}
    if keys != set(ALARM_RULE_FIELDS):
        raise KeptRefused(f"a kept novelty detector's decision_rule holds exactly {list(ALARM_RULE_FIELDS)}, got "
                          f"{sorted(keys)}. A {runs.KEPT_NAME} written under earlier names is not read: delete it from "
                          "its round's folder and run its experiment again with --rescore, which writes it anew")
    if not isinstance(rule["policy"], t.Mapping) or not isinstance(rule["policy"].get("policy"), str):
        raise KeptRefused(f"a kept novelty detector's policy is {{\"policy\": <name>, ...}}, got {rule['policy']!r}")
    for name in ("top_m", "quiet_period_days"):
        value = rule[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise KeptRefused(f"a kept novelty detector's {name} is a whole number of at least 1, got {value!r}")
    for name in ("threshold", "budget"):
        value = rule[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise KeptRefused(f"a kept novelty detector's {name} is a finite number, got {value!r}")
    if rule["budget"] <= 0:
        raise KeptRefused(f"a kept novelty detector's budget is positive, got {rule['budget']!r}")
    if not isinstance(rule["calibrated_on"], list) or not rule["calibrated_on"] or not all(
            isinstance(s, str) for s in rule["calibrated_on"]):
        raise KeptRefused(f"a kept novelty detector's calibrated_on names the subsets, got {rule['calibrated_on']!r}")


def read_kept(directory: paths.StorePath, *, filesystem=None) -> dict | None:
    """A round's ``kept.json``, gated (:func:`check_kept`), or ``None`` when it holds none."""
    path = paths.join(directory, runs.KEPT_NAME)
    if not paths.exists(path, filesystem):
        return None
    record = json.loads(paths.read_text(path, filesystem))
    check_kept(record)
    return record


def write_kept(root: paths.StorePath, round_id: str, record: t.Mapping[str, t.Any], *, filesystem=None) -> dict:
    """Write a complete round's ``kept.json`` under its marker (``runs.amend_round``); return the record it holds.

    The round must hold its weights already, and the record takes their
    checksum (``weights_sha256``) from ``model/written.json``
    (``artifacts.weights_checksum``) where they recorded one. A record there is
    left as it is (one round, one kept model; an experiment deciding by another
    rule adds it when recorded, :func:`record_experiment`), unless it records
    another checksum than the weights now on disk: it described weights written
    again since (a round refitted), and is replaced. Either checksum unknown
    leaves it.

    Raises
    ------
    KeptRefused
        A record off the contract, another round's ``kept_id``, or a round
        holding no weights.
    """
    check_kept(record)
    if record["kept_id"] != kept_id(round_id):
        raise KeptRefused(f"kept.json's kept_id {record['kept_id']!r} is not round {round_id}'s")
    if not holds_model(root, round_id, filesystem=filesystem):
        raise KeptRefused(f"round {round_id} holds no weights (model/): its record of purpose would describe nothing")
    directory = runs.run_dir(root, round_id)
    record = {k: v for k, v in dict(record).items() if k != WEIGHTS_SHA256}
    checksum = artifacts.weights_checksum(model_dir(root, round_id), filesystem=filesystem)
    if checksum is not None:
        record[WEIGHTS_SHA256] = checksum
    with runs.amend_round(directory, filesystem=filesystem, command="amend kept.json"):
        held = read_kept(directory, filesystem=filesystem)
        if held is not None and not _other_weights(held.get(WEIGHTS_SHA256), checksum):
            return held
        body = json.dumps(record, indent=2, sort_keys=True, default=str).encode("utf-8")
        paths.write_bytes(paths.join(directory, runs.KEPT_NAME), body, filesystem)
    return record


def _other_weights(recorded: t.Mapping[str, str] | None, current: t.Mapping[str, str] | None) -> bool:
    """Whether two checksums of a round's weights are both known and differ (unknown is never a mismatch)."""
    return recorded is not None and current is not None and dict(recorded) != dict(current)


# --- the pointer ----------------------------------------------------------------------


def pointer_path(root: paths.StorePath, round_id: str, analysis_id: str) -> paths.StorePath:
    """``<root>/runs/<task>/<learner>/kept/<analysis_id>.json``: the pointer under the round's learner."""
    names = runs.split_round_id(round_id)
    return paths.join(runs.runs_dir(root), names["task"], names["learner"], runs.KEPT_DIRNAME, f"{analysis_id}.json")


#: The key of a kept entry (an experiment record's ``kept``, a pointer's rung) saying where its decision rule is held,
#: when it is not the round's ``kept.json``: :data:`RULE_IN_POINTER`.
RULE_SOURCE: str = "decision_rule_source"
#: The rule is the pointer's: the round's ``kept.json`` holds another experiment's, left untouched (module docstring).
RULE_IN_POINTER: str = "pointer"


def holds_kept_rule(held: t.Mapping[str, t.Any], rule: t.Mapping[str, t.Any]) -> bool:
    """Whether a round's ``kept.json`` (``held``) decides by ``rule``: its own rule, the later experiments' set aside,
    compared as the file stores it (canonical JSON)."""
    def plain(value):
        return json.loads(json.dumps(_rule(value), sort_keys=True, default=str))

    return plain(held["decision_rule"]) == plain(rule)


def record_experiment(plan: t.Any, outcome: t.Any, analysis_id: str) -> None:
    """Write the pointers of the experiment ``analysis_id`` to its kept models.

    One pointer per learner the experiment kept a model under,
    ``learner-*/kept/<analysis_id>.json``: ``{"analysis_id", "rungs": {<rung>:
    {"round", "kept_id", "weights_sha256"}}}``, the rung as the spec names it,
    the checksum the round's weights recorded (``artifacts.weights_checksum``;
    absent where unknown), which :func:`resolve` holds the round to. Read from the
    outcome's record (``record["kept"]``, written by
    ``models.experiment.run_experiment``); an experiment that kept nothing
    (``apply``; a rung whose final round failed) writes none for it. Called
    again, it writes the same pointers.

    A recording is the whole of an experiment's pointers: a pointer of the
    same ``analysis_id`` under another learner, left by an earlier recording
    whose rounds sat elsewhere, is removed, so one reference names one round
    (:func:`resolve`). The experiment's id hashes the build and each rung's
    inputs (``results.OPTIONAL_IDENTITY_FIELDS``), but not all the run tree's
    levels do: a setting's library defaults, filled in by ``fit.resolve_params``,
    move a round and not the id.

    The experiment's scoring records are written again with its id
    (:func:`record_scoring`).

    Parameters
    ----------
    plan : models.experiment.ExperimentPlan
    outcome : models.experiment.ExperimentOutcome
    analysis_id : str
        The experiment's id (``analysis.io.results.compute_experiment_id``).
    """
    kept = (getattr(outcome, "record", None) or {}).get("kept") or {}
    by_learner: dict[str, dict[str, dict[str, str]]] = {}
    for rung, entry in kept.items():
        if not entry or entry.get("round") is None:
            continue
        names = runs.split_round_id(entry["round"])
        pointed = {"round": str(entry["round"]), "kept_id": str(entry["kept_id"])}
        # The weights this experiment evaluated: the round's, as written when it was fitted (unknown: none).
        checksum = artifacts.weights_checksum(model_dir(plan.root, entry["round"]), filesystem=plan.filesystem)
        if checksum is not None:
            pointed[WEIGHTS_SHA256] = checksum
        if entry.get(RULE_SOURCE) == RULE_IN_POINTER:
            # Another experiment's kept.json, left as it is: this experiment's rule lives in its pointer alone.
            pointed.update({"decision_rule": dict(entry["decision_rule"]), RULE_SOURCE: RULE_IN_POINTER})
        elif entry.get("decision_rule") is not None:
            _record_rule(plan.root, entry["round"], analysis_id, entry["decision_rule"], filesystem=plan.filesystem)
        by_learner.setdefault(f"{names['task']}/{names['learner']}", {})[str(rung)] = pointed
    written: set[str] = set()
    for rungs in by_learner.values():
        path = pointer_path(plan.root, next(iter(rungs.values()))["round"], analysis_id)
        paths.mkdir(paths.parent(path), plan.filesystem)
        body = {"analysis_id": analysis_id, "rungs": {name: rungs[name] for name in sorted(rungs)}}
        paths.write_bytes(path, json.dumps(body, indent=2, sort_keys=True).encode("utf-8"), plan.filesystem)
        written.add(str(path))
    # The pointers an earlier recording of this experiment left under other learners are superseded by this one.
    for path in _pointer_paths(plan.root, analysis_id, plan.filesystem):
        if str(path) not in written:
            paths.remove_file(path, plan.filesystem)
    record_scoring(plan, outcome, analysis_id)


#: Where ``kept.json``'s ``decision_rule`` holds the rules of the later experiments keeping the round under
#: another rule: ``{<analysis_id>: <rule>}`` (module docstring).
EXPERIMENT_RULES: str = "experiments"


def _rule(rule: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    return {k: v for k, v in dict(rule).items() if k != EXPERIMENT_RULES}


def _record_rule(root, round_id: str, analysis_id: str, rule: t.Mapping[str, t.Any], *, filesystem) -> None:
    """Add an experiment's decision rule to a kept round's record when it is not the record's own."""
    directory = runs.run_dir(root, round_id)
    held = read_kept(directory, filesystem=filesystem)
    if held is None or _rule(held["decision_rule"]) == _rule(rule):
        return
    if (held["decision_rule"].get(EXPERIMENT_RULES) or {}).get(analysis_id) == _rule(rule):
        return
    with runs.amend_round(directory, filesystem=filesystem, command="amend kept.json"):
        held = read_kept(directory, filesystem=filesystem)
        rules = dict(held["decision_rule"].get(EXPERIMENT_RULES) or {})
        rules[analysis_id] = _rule(rule)
        held["decision_rule"] = {**held["decision_rule"], EXPERIMENT_RULES: rules}
        body = json.dumps(held, indent=2, sort_keys=True, default=str).encode("utf-8")
        paths.write_bytes(paths.join(directory, runs.KEPT_NAME), body, filesystem)


def decision_rule(record: t.Mapping[str, t.Any], analysis_id: str | None = None) -> dict[str, t.Any]:
    """The rule a kept model decides by when an experiment names it: that experiment's own, else the record's."""
    rules = record["decision_rule"].get(EXPERIMENT_RULES) or {}
    return dict(rules[analysis_id]) if analysis_id in rules else _rule(record["decision_rule"])


# --- resolving a kept reference ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class KeptModel:
    """A kept model found: where it is and its record of purpose.

    Attributes
    ----------
    root : Path or str
        The root holding it.
    round_id : str
        Its round's path below ``runs/``.
    directory : Path or str
        The round directory.
    record : dict
        Its ``kept.json``.
    reference : str
        As it was named (``<analysis_id>/<rung>``, or a path).
    rung : str or None
        The rung the reference named, in its first form.
    filesystem : pyarrow.fs.FileSystem or None
    weights_sha256 : dict or None
        The checksum its weights are held to when loaded (:func:`load_model`): the
        pointer's (the weights the named experiment evaluated), else
        ``kept.json``'s; ``None`` when unknown.
    """

    root: t.Any
    round_id: str
    directory: t.Any
    record: dict
    reference: str
    rung: str | None = None
    filesystem: t.Any = None
    weights_sha256: dict | None = None

    @property
    def kept_id(self) -> str:
        return str(self.record["kept_id"])


def _is_bucket(location: t.Any) -> bool:
    return location is not None and paths.is_remote(location)


def _same_root(a: t.Any, b: t.Any) -> bool:
    return a is not None and b is not None and str(a).rstrip("/") == str(b).rstrip("/")


def _refuse_bucket(where: t.Any, target_root: t.Any) -> None:
    """A model kept on a ``gs://`` root is applied on that root only, refused before it is touched."""
    if _is_bucket(where) and not _same_root(where, target_root):
        raise KeptRefused(
            f"the kept model is on {where}, in cloud storage: a model kept there is applied to that dataset folder "
            "only, and applying it elsewhere waits until the data's terms allow trained weights to leave governed "
            "storage. Nothing was read")


def _round_of_directory(directory: str) -> tuple[str, str]:
    """A round directory's root and round id: the four directory names above it and the ``runs/`` they sit in.

    A directory given from the root itself (``runs/task-*/.../round-*``) has the working directory, ``.``, as its
    root. Read from the path's text alone: nothing is touched. A local path on Windows is read with ``/`` for its
    separators, as a bucket's is.
    """
    text = str(directory)
    if os.sep != "/" and not paths.is_remote(text):
        text = text.replace(os.sep, "/")
    text = text.rstrip("/")
    parts = text.split("/")
    if len(parts) < 5 or parts[-5] != runs.RUNS_DIRNAME:
        raise KeptRefused(f"no kept model at {text}: it is not a round directory of a run tree "
                          "(<dataset folder>/runs/task-*/learner-*/setting-*/round-*); name a kept model by "
                          "<analysis_id>/<rung>, or by its round's directory")
    round_id = "/".join(parts[-4:])
    try:
        runs.split_round_id(round_id)
    except ValueError as error:
        raise KeptRefused(f"no kept model at {text}: {error}") from None
    if len(parts) == 5:
        return ".", round_id
    return "/".join(parts[:-5]) or "/", round_id


def _pointer_paths(root, analysis_id: str, filesystem) -> list:
    """Every pointer of one experiment on a root, ``learner-*/kept/<analysis_id>.json``, in listing-independent order."""
    base = runs.runs_dir(root)
    found = []
    if not paths.exists(base, filesystem):
        return found
    for task in runs.list_level(base, "task", filesystem=filesystem):
        for learner in runs.list_level(paths.join(base, task), "learner", filesystem=filesystem):
            path = paths.join(base, task, learner, runs.KEPT_DIRNAME, f"{analysis_id}.json")
            if paths.exists(path, filesystem):
                found.append(path)
    return found


def _pointers(root, analysis_id: str, filesystem) -> dict[str, dict]:
    """Every rung an experiment's pointers name, over the root's learners: rung -> entry.

    Raises
    ------
    KeptRefused
        Two pointers naming one rung with different rounds (an earlier
        recording's, not superseded by :func:`record_experiment`): which one
        the experiment keeps is not the listing's to decide.
    """
    found: dict[str, dict] = {}
    for path in _pointer_paths(root, analysis_id, filesystem):
        body = json.loads(paths.read_text(path, filesystem))
        for rung, entry in (body.get("rungs") or {}).items():
            rung, entry = str(rung), dict(entry)
            if rung in found and found[rung].get("round") != entry.get("round"):
                raise KeptRefused(f"experiment {analysis_id}'s pointers name two rounds for rung {rung!r}: "
                                  f"{found[rung].get('round')} and {entry.get('round')}; record the experiment "
                                  "again (--rescore), which keeps its current rounds' pointers only")
            found[rung] = entry
    return found


def _seed_of(record: t.Mapping[str, t.Any]) -> int | None:
    seed = (record.get("provenance") or {}).get("seed")
    return None if seed is None else int(seed)


def resolve(reference: t.Any, *, kept_root: t.Any = None, target_root: t.Any = None,
            filesystem=None) -> KeptModel:
    """The kept model a reference names, or the refusal with its reason.

    Parameters
    ----------
    reference : str or Path
        ``"<analysis_id>/<rung>"`` (``<rung>@seed<k>`` naming the seed a
        replicate rung kept is accepted), resolved on ``kept_root``; or a path
        to a round directory holding ``kept.json``.
    kept_root : Path or str, optional
        Where a ``<analysis_id>/<rung>`` reference is resolved; ``target_root``
        when ``None``.
    target_root : Path or str, optional
        The root the model is applied to: a model kept on a ``gs://`` root is
        refused for any other, before anything is read.
    filesystem : pyarrow.fs.FileSystem, optional
        For a kept root that is the target's own bucket, whichever form names
        the model.

    Raises
    ------
    KeptRefused
        An unknown experiment or rung, two pointers of the experiment naming
        the rung with different rounds (both named), a pointer whose weights'
        checksum is not the round's ``kept.json``'s (the round was refitted
        after the experiment recorded it; either unknown is accepted), a
        directory holding no ``kept.json`` or no whole ``model/``, a model kept
        on a bucket asked for elsewhere.
    """
    text = str(reference).strip()
    parsed = parse_reference(text)
    if parsed is not None:
        root = target_root if kept_root is None else kept_root
        _refuse_bucket(root, target_root)
        root_fs = filesystem if _same_root(root, target_root) else None
        analysis_id, rung, seed = parsed
        pointed = _pointers(root, analysis_id, root_fs)
        if not pointed:
            raise KeptRefused(f"no experiment {analysis_id} keeps a model under {root}/runs/ (no "
                              f"learner-*/kept/{analysis_id}.json): check the analysis id, or name the dataset folder "
                              "that holds it (--kept-root)")
        if rung not in pointed:
            raise KeptRefused(f"experiment {analysis_id} keeps no model for rung {rung!r}; it keeps a model for "
                              f"{sorted(pointed)}")
        round_id = pointed[rung]["round"]
        directory = runs.run_dir(root, round_id)
        record = read_kept(directory, filesystem=root_fs)
        if record is None:
            raise KeptRefused(f"rung {rung!r} of {analysis_id} points at round {round_id}, which holds no "
                              f"{runs.KEPT_NAME}")
        if seed is not None and seed != _seed_of(record):
            raise KeptRefused(f"rung {rung!r} of {analysis_id} keeps one replicate, its first listed seed's "
                              f"({_seed_of(record)}): name it {analysis_id}/{rung}")
        # The experiment the reference names decides by its own rule (module docstring): its pointer's, when the
        # round's kept.json is another experiment's and was left so.
        own = pointed[rung].get("decision_rule") if pointed[rung].get(RULE_SOURCE) == RULE_IN_POINTER else None
        record = {**record, "decision_rule": dict(own) if own is not None else decision_rule(record, analysis_id)}
        evaluated = pointed[rung].get(WEIGHTS_SHA256)
        if _other_weights(evaluated, record.get(WEIGHTS_SHA256)):
            raise KeptRefused(f"rung {rung!r} of {analysis_id} evaluated weights that round {round_id} no longer "
                              f"holds: the round was fitted again after {analysis_id} recorded it, and its "
                              f"{runs.KEPT_NAME} describes the new weights. Run the experiment again to evaluate them "
                              "and name the new record, or name the round's directory to take its weights as they are")
        found = KeptModel(root=root, round_id=round_id, directory=directory, record=record, reference=text, rung=rung,
                          filesystem=root_fs, weights_sha256=evaluated or record.get(WEIGHTS_SHA256))
    else:
        root, round_id = _round_of_directory(text)
        _refuse_bucket(root, target_root)
        root_fs = filesystem if _same_root(root, target_root) else None
        if not paths.exists(paths.join(text, runs.KEPT_NAME), root_fs):
            raise KeptRefused(f"no kept model at {text}: no round directory holding {runs.KEPT_NAME} there")
        record = read_kept(text, filesystem=root_fs)
        found = KeptModel(root=root, round_id=round_id, directory=text,
                          record={**record, "decision_rule": decision_rule(record)}, reference=text,
                          filesystem=root_fs, weights_sha256=record.get(WEIGHTS_SHA256))
    if found.record["kept_id"] != kept_id(found.round_id):
        raise KeptRefused(f"the kept.json at {found.directory} names {found.record['kept_id']}, not its round's "
                          f"{kept_id(found.round_id)}: it was not written for this round")
    # A record kept on a bucket and found elsewhere (a copy) is refused too: where it was kept travels with it.
    _refuse_bucket((found.record.get("provenance") or {}).get("root"), target_root)
    if not holds_model(found.root, found.round_id, filesystem=found.filesystem):
        raise KeptRefused(f"the kept model at {found.directory} holds no whole model/ (its weights)")
    return found


def load_model(found: KeptModel, *, device: str = "cpu") -> t.Any:
    """Load a kept model's weights, held to the checksum it was found with (``KeptModel.weights_sha256``).

    The one loader of a kept model (``models.apply``, ``models.explain.explanations``):
    ``artifacts.load_model`` compares the checksum on the bytes it reads, before
    building anything, and refuses other bytes (``artifacts.WeightsMismatch``).
    An unknown checksum checks nothing. A round that is no kept model (an outer
    round an explanation reads) is loaded by ``artifacts.load_model`` directly.
    """
    return artifacts.load_model(model_dir(found.root, found.round_id), filesystem=found.filesystem, device=device,
                                expected_sha256=found.weights_sha256)


# --- keeping more than the deployable model --------------------------------------------------


@dataclasses.dataclass(frozen=True)
class KeepPlan:
    """What one job keeps, handed by ``models.experiment`` to ``models.fit``.

    Attributes
    ----------
    deployable : bool
        Keep the job's deployable model: its refit, its chosen select round
        (no refit), or ``nested_cv``'s final round.
    select : str
        The rung's ``keep_weights`` (:data:`KEEP_WEIGHTS`): what of its select
        (or inner) rounds is kept beside it.
    k : int or None
        With ``"top_k"``.
    seed : int
        The rung's seed: it orders settings tied at the pool's edge (:func:`edge_priority`).
    scoring : bool
        Keep the job's scoring model, the model whose predictions the
        experiment scores on the people the job holds out: its refit, or its
        chosen select round without a refit (module docstring). Its round
        gets no ``kept.json``: it is kept, not deployable.
    """

    deployable: bool = False
    select: str = DEFAULT_KEEP_WEIGHTS
    k: int | None = None
    seed: int = 0
    scoring: bool = False

    @property
    def keeps_select(self) -> bool:
        """Whether select-round weights are kept beside the deployable model (``top_k`` or ``all``)."""
        return self.select in ("top_k", "all")

    @property
    def keeps_model(self) -> bool:
        """Whether the job's own model round (its refit, its chosen select round without a refit, or the final
        round) keeps its weights: it is the deployable model, or a scoring model."""
        return self.deployable or self.scoring


def edge_priority(setting: str, seed: int) -> str:
    """The draw that orders settings tied at one score: BLAKE2b of the rung's seed and the setting's hash.

    A fixed function of the two, so a pool maintained live and one ranked at
    the end order a tie alike, and a refit draws the same.
    """
    return runs.h16({"seed": int(seed), "setting": str(setting)})


def weights_record_path(root: paths.StorePath, round_id: str, *, scope: t.Mapping[str, t.Any]) -> paths.StorePath:
    """A keeping's weights record: ``learner-*/kept/weights-<h16>.json``, the hash of its ``scope``."""
    names = runs.split_round_id(round_id)
    return paths.join(runs.runs_dir(root), names["task"], names["learner"], runs.KEPT_DIRNAME,
                      f"weights-{runs.h16(dict(scope))}.json")


def scoring_record_path(root: paths.StorePath, round_ids: t.Sequence[str]) -> paths.StorePath:
    """A scoring record: ``learner-*/kept/scoring-<h16>.json`` under the rounds' learner, *h16* the hash of their ids
    sorted (module docstring).

    Raises
    ------
    ValueError
        No round, or rounds under more than one learner (one record is one learner's).
    """
    ids = sorted({str(r) for r in round_ids})
    if not ids:
        raise ValueError("a scoring record lists at least one round")
    learners = {(n["task"], n["learner"]) for n in map(runs.split_round_id, ids)}
    if len(learners) != 1:
        raise ValueError(f"a scoring record lists the rounds of one learner, got rounds under {len(learners)}")
    task, learner = learners.pop()
    return paths.join(runs.runs_dir(root), task, learner, runs.KEPT_DIRNAME, f"scoring-{runs.h16(ids)}.json")


def write_scoring_records(root: paths.StorePath, round_ids: t.Iterable[str], *, analysis_id: str | None = None,
                          filesystem=None) -> list:
    """Write the scoring records claiming the rounds an experiment keeps as scoring models; return their paths.

    One record per learner the rounds sit under (:func:`scoring_record_path`):
    ``{"rounds": [<round id>, ...], "analysis_id"}``, the rounds sorted,
    ``analysis_id`` ``None`` until the experiment's id exists. Written again
    with the same rounds, it is the same file, holding the id last given; an
    ``analysis_id`` of ``None`` (unknown) leaves an id it holds as it is.
    Nothing is written for no round.
    """
    by_learner: dict[tuple[str, str], list[str]] = {}
    for round_id in sorted({str(r) for r in round_ids}):
        names = runs.split_round_id(round_id)
        by_learner.setdefault((names["task"], names["learner"]), []).append(round_id)
    written = []
    for ids in by_learner.values():
        path = scoring_record_path(root, ids)
        paths.mkdir(paths.parent(path), filesystem)
        named = None if analysis_id is None else str(analysis_id)
        if named is None and paths.exists(path, filesystem):
            named = read_scoring_record(path, filesystem=filesystem)["analysis_id"]
        body = {"rounds": ids, "analysis_id": named}
        paths.write_bytes(path, json.dumps(body, indent=2, sort_keys=True).encode("utf-8"), filesystem)
        written.append(path)
    return written


def read_scoring_record(path: paths.StorePath, *, filesystem=None) -> dict:
    """A scoring record, gated: exactly :data:`SCORING_RECORD_FIELDS`, its rounds sorted, unique round ids of one
    learner, named by their hash (:func:`scoring_record_path`), and an ``analysis_id`` that is a string or ``null``.

    Raises
    ------
    KeptRefused
        Naming what is off the contract.
    """
    record = json.loads(paths.read_text(path, filesystem))
    if not isinstance(record, t.Mapping) or set(record) != set(SCORING_RECORD_FIELDS):
        raise KeptRefused(f"a scoring record holds exactly {list(SCORING_RECORD_FIELDS)}, got "
                          f"{sorted(record) if isinstance(record, t.Mapping) else type(record).__name__} at {path}")
    rounds = record["rounds"]
    if not isinstance(rounds, list) or not rounds or not all(isinstance(r, str) for r in rounds) \
            or rounds != sorted(set(rounds)):
        raise KeptRefused(f"a scoring record's rounds are round ids, sorted and unique, got {rounds!r} at {path}")
    if record["analysis_id"] is not None and not isinstance(record["analysis_id"], str):
        raise KeptRefused(f"a scoring record's analysis_id is a string or null, got {record['analysis_id']!r} "
                          f"at {path}")
    try:
        named = paths.basename(scoring_record_path(".", rounds))
    except ValueError as error:
        raise KeptRefused(f"a scoring record at {path}: {error}") from None
    if named != paths.basename(path):
        raise KeptRefused(f"the scoring record at {path} lists rounds whose record is {named}: it was not written "
                          "for these rounds")
    return dict(record)


def record_scoring(plan: t.Any, outcome: t.Any, analysis_id: str | None) -> list:
    """Write an experiment's scoring records with its id (:func:`write_scoring_records`): the rounds the outcome keeps
    as scoring models (``models.experiment.ExperimentOutcome.scoring_models``). Called when the experiment is
    recorded (:func:`record_experiment`), and when it is found recorded already (``experiments.pipeline.record``),
    so a re-run keeping its scoring models names it too. Writes nothing for an outcome that keeps none."""
    rounds = [r for ids in (getattr(outcome, "scoring_models", None) or {}).values() for r in ids]
    if not rounds:
        return []
    return write_scoring_records(plan.root, rounds, analysis_id=analysis_id, filesystem=plan.filesystem)


def _claims(learner_dir, *, besides: t.Any, filesystem) -> set[str]:
    """The rounds every pointer, every scoring record and every other weights record under a learner claims."""
    base = paths.join(learner_dir, runs.KEPT_DIRNAME)
    claimed: set[str] = set()
    if not paths.exists(base, filesystem):
        return claimed
    for name, is_file in paths.list_dir(base, filesystem):
        path = paths.join(base, name)
        if not is_file or str(path) == str(besides):
            continue
        if _POINTER.fullmatch(name):
            body = json.loads(paths.read_text(path, filesystem))
            claimed |= {str(e.get("round")) for e in (body.get("rungs") or {}).values()}
        elif WEIGHTS_RECORD.fullmatch(name):
            body = json.loads(paths.read_text(path, filesystem))
            claimed |= {str(r) for e in body.get("kept") or [] for r in e.get("rounds") or []}
        elif SCORING_RECORD.fullmatch(name):
            claimed |= set(read_scoring_record(path, filesystem=filesystem)["rounds"])
    return claimed


class SelectKeeper:
    """A job's ``top_k`` or ``all`` keeping of its select-round weights, maintained live (module docstring).

    Each scored trial is :meth:`offer`-ed: under ``top_k`` it enters the pool
    when it ranks among the *k* best (its rounds' weights written where a round
    fitted earlier holds none, ``ensure``), and a setting leaving the pool loses
    its rounds' weights unless a pointer or another weights record claims them.
    :meth:`settle` ranks the search's finished trials once more after the
    search, for a search replayed from its record (whose trials were not
    offered). The record, written after every change, holds every scored
    trial, the pool and the tie at its edge.

    Two rules keep the record true of the weights on disk. A pool read from a
    record is kept while it is still a pool the rule could draw (every setting
    clearly above the band tied at the edge, the rest of it in the band), as a
    finished search keeps its recorded choice while that choice is still among
    the best; only ``fresh`` draws the band again. So a rescore, which fits
    nothing, never moves the pool to a setting whose weights were released.
    And a setting enters the pool only holding its weights, or given them by
    its ``ensure``: one that holds none and cannot be given them in this step
    (its weights released, and no fit here to write them) is passed over for
    the next in the ranking, so the pool never names a setting without
    weights. The search's closing :meth:`settle`, which can write every
    setting's weights, then draws again.

    Parameters
    ----------
    root : Path or str
    plan : KeepPlan
    greater_is_better : bool
        The target's direction (the experiment's selection metric).
    scope : mapping
        What the keeping is of: the search's id, or the job's rounds. With the
        policy and ``k`` it names the weights record.
    first_round : str
        Any round of the job: its learner holds the record.
    filesystem : pyarrow.fs.FileSystem, optional
    fresh : bool
        Start from an empty pool (``--overwrite``: every round is fitted again).
    """

    def __init__(self, root, plan: KeepPlan, *, greater_is_better: bool, scope: t.Mapping[str, t.Any],
                 first_round: str, filesystem=None, fresh: bool = False) -> None:
        if not plan.keeps_select:
            raise ValueError("a SelectKeeper keeps top_k or all")
        if plan.select == "top_k" and (plan.k is None or int(plan.k) < 1):
            raise ValueError("top_k keeps k >= 1 settings")
        self.root, self.plan, self.filesystem = root, plan, filesystem
        self.greater = bool(greater_is_better)
        self.scope = {"scope": dict(scope), "policy": plan.select, "k": plan.k}
        self.path = weights_record_path(root, first_round, scope=self.scope)
        names = runs.split_round_id(first_round)
        self.learner_dir = paths.join(runs.runs_dir(root), names["task"], names["learner"])
        self.scored: dict[str, dict[str, t.Any]] = {}
        self.held: list[str] = []
        if fresh:
            paths.remove_file(self.path, filesystem)
        elif paths.exists(self.path, filesystem):
            body = json.loads(paths.read_text(self.path, filesystem))
            self.scored = {e["setting"]: {"score": float(e["score"]), "rounds": list(e["rounds"])}
                           for e in body.get("scored") or []}
            self.held = [e["setting"] for e in body.get("kept") or []]
        # The pool as recorded: kept while the band rule could still draw it (_candidates).
        self._recorded: list[str] | None = list(self.held) if self.held else None

    def _ranked(self) -> list[str]:
        """Every scored setting, best first; under ``top_k``, the settings tied at the pool's edge drawn by the seed.

        A tolerance is no sort key (three scores can each tie the next while the first and the last do not), so the
        tie is placed by one rule, the one ``models.search.choose`` follows for the best: rank by score, take the
        *k*-th best score as the pool's edge, and every setting whose score ties it (``schema.scores_tie``) is in
        the band tied at the edge. The settings above the band come first, by score; the band follows, ordered
        among itself by :func:`edge_priority`, so the draw decides which of it the pool keeps; the rest follow, by
        score. An exact tie elsewhere is ordered by :func:`edge_priority` too.
        """
        ranked = self._by_score()
        band = self._edge_band(ranked)
        if not band:
            return ranked
        first = ranked.index(band[0])
        above = ranked[:first]
        below = [s for s in ranked[first:] if s not in band]
        return above + sorted(band, key=lambda s: edge_priority(s, self.plan.seed)) + below

    def _by_score(self) -> list[str]:
        """Every scored setting by its score alone, best first; an exact tie ordered by :func:`edge_priority`."""
        def order(setting: str) -> tuple:
            score = float(self.scored[setting]["score"])
            return (-score if self.greater else score, edge_priority(setting, self.plan.seed))

        return sorted(self.scored, key=order)

    def _edge_band(self, by_score: list[str]) -> list[str]:
        """The settings whose score ties the *k*-th best of ``by_score`` (``schema.scores_tie``), in its order;
        empty unless ``top_k`` keeps fewer settings than were scored."""
        if self.plan.select != "top_k" or len(by_score) <= int(self.plan.k):
            return []
        edge = self.scored[by_score[int(self.plan.k) - 1]]["score"]
        return [s for s in by_score if schema.scores_tie(self.scored[s]["score"], edge)]

    def _limit(self) -> int:
        return len(self.scored) if self.plan.select == "all" else min(int(self.plan.k), len(self.scored))

    def _candidates(self) -> list[str]:
        """The ranking the pool is filled from: the recorded pool first while it is still one the rule could draw
        (:meth:`_drawable`), then the ranking (:meth:`_ranked`). A recorded pool the rule could no longer draw is
        dropped for good."""
        ranked = self._ranked()
        if self._recorded is not None and not self._drawable(self._recorded):
            self._recorded = None
        if self._recorded is None:
            return ranked
        return [s for s in ranked if s in self._recorded] + [s for s in ranked if s not in self._recorded]

    def _drawable(self, pool: t.Sequence[str]) -> bool:
        """Whether ``pool`` is one the band rule could draw: as many settings as the pool holds, every setting
        clearly above the band tied at the edge, the rest of it in the band (all of it under ``all``)."""
        if not set(pool) <= set(self.scored) or len(set(pool)) != self._limit():
            return False
        if self.plan.select == "all":
            return True
        by_score = self._by_score()
        band = self._edge_band(by_score)
        if not band:
            return set(pool) == set(by_score[:int(self.plan.k)])
        above = set(by_score[:by_score.index(band[0])])
        return above <= set(pool) and set(pool) - above <= set(band)

    def _has_weights(self, setting: str) -> bool:
        return all(holds_model(self.root, r, filesystem=self.filesystem) for r in self.scored[setting]["rounds"])

    def offer(self, setting: str, score: float | None, rounds: t.Sequence[str],
              ensure: t.Callable[[], None]) -> None:
        """Take one trial: keep its rounds' weights if it enters the pool, cut the pool back, write the record.

        ``score`` ``None`` (a failed trial) keeps nothing of it. ``ensure()``
        writes the trial's rounds' weights where a round fitted earlier holds none.
        """
        setting = str(setting)
        if score is None or not math.isfinite(float(score)):
            self._release(list(rounds))
            return
        self.scored[setting] = {"score": float(score), "rounds": list(rounds)}
        self._settle_pool({setting: ensure})

    def settle(self, trials: t.Sequence[t.Mapping[str, t.Any]],
               ensure_of: t.Callable[[str], t.Callable[[], None]]) -> None:
        """After the search: rank every finished trial (a replayed one included), the pool's weights held.

        ``trials`` are the search's visits (``setting``, ``status``, ``score``,
        ``rounds``); ``ensure_of(setting)`` returns the function that writes one
        setting's missing weights.
        """
        for visit in trials:
            setting = str(visit["setting"])
            if visit.get("status") == "ok" and visit.get("score") is not None and setting not in self.scored:
                self.scored[setting] = {"score": float(visit["score"]), "rounds": list(visit.get("rounds") or [])}
        self._settle_pool({s: ensure_of(s) for s in self.scored})

    def _settle_pool(self, ensures: t.Mapping[str, t.Callable[[], None]]) -> None:
        pool: list[str] = []
        for setting in self._candidates():
            if len(pool) == self._limit():
                break
            if not self._has_weights(setting) and setting in ensures:
                ensures[setting]()
            # Passed over when it holds no weights and none could be written here (class docstring).
            if self._has_weights(setting):
                pool.append(setting)
        leaving = [s for s in self.scored if s not in pool and (s in self.held or s in ensures)]
        self.held = pool
        self._write()
        for setting in leaving:
            self._release(self.scored[setting]["rounds"])

    def _release(self, rounds: t.Sequence[str]) -> None:
        """Delete the weights of rounds that neither this pool, a pointer nor another weights record claims."""
        mine = {r for s in self.held for r in self.scored[s]["rounds"]}
        claimed = _claims(self.learner_dir, besides=self.path, filesystem=self.filesystem) | mine
        for round_id in rounds:
            if round_id in claimed or not holds_model(self.root, round_id, filesystem=self.filesystem):
                continue
            directory = runs.run_dir(self.root, round_id)
            with runs.amend_round(directory, filesystem=self.filesystem, command="release kept weights"):
                paths.remove_tree(paths.join(directory, runs.MODEL_DIRNAME), self.filesystem)

    def edge_tie(self) -> dict[str, t.Any] | None:
        """The settings tied at the pool's edge when the tie straddles it (``top_k``): which were kept, and the draw."""
        if self.plan.select != "top_k":
            return None
        by_score, k = self._by_score(), int(self.plan.k)
        tied = self._edge_band(by_score)
        if len(tied) < 2 or all(s in self.held for s in tied):
            return None
        return {"settings": sorted(tied), "kept": [s for s in tied if s in self.held],
                "score": self.scored[by_score[k - 1]]["score"], "drawn_with_seed": int(self.plan.seed)}

    def _write(self) -> None:
        ranked = self._ranked()
        body = {**self.scope, "seed": int(self.plan.seed), "greater_is_better": self.greater,
                "scored": [{"setting": s, **self.scored[s]} for s in ranked],
                "kept": [{"setting": s, **self.scored[s]} for s in self.held],
                "tied_at_edge": self.edge_tie()}
        paths.mkdir(paths.parent(self.path), self.filesystem)
        paths.write_bytes(self.path, json.dumps(body, indent=2, sort_keys=True, default=str).encode("utf-8"),
                          self.filesystem)
