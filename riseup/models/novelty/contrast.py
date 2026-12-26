"""The directional contrast: a day's residuals read along a direction
declared in advance, weighted by the person's own correlation shrunk toward the peers'.

A per-person detector (:mod:`.scorer`) ranks each feature's residual on its own and averages the ranks within a
domain. When an episode moves several correlated features together, in a direction known beforehand (say, heart
rate up and steps down), one number that weighs them jointly is a stronger test than an average of ranks. The
**contrast** is that number:

- On a window D, the median forecaster gives a residual *r*ₖ on each of the rung's *k* features. Each is
  **standardised**, *ẑ*ₖ = *r*ₖ / *s*ₖ, *s*ₖ the SD (ddof 1) of the person's residuals on that feature over their
  **complete history days** (the history days with every one of the rung's features present).
- Over the same days, *R* is the Pearson correlation of the residuals, and the **shrunk** correlation is
  *R̂* = λ*T* + (1 − λ)*R*: *T* the **peers' target** (below), λ Schäfer and Strimmer's (2005) intensity for a target
  fixed in advance (:func:`intensity`).
- The contrast is *c* = *v*ᵀ*R̂*⁻¹*ẑ* / √(*v*ᵀ*R̂*⁻¹*v*), with *v* +1 on a ``high`` feature and −1 on a ``low`` one
  (equal weights; :func:`direction_vector`). For a shift along *v* it is the most powerful linear test; with no
  shift its SD is 1 whatever the correlation, so contrasts computed on different days, each with that day's *R̂*,
  are on one scale and each is stored as computed (:func:`value`).

*c* enters the scorer as the residual of one more feature, read ``high``, in the rung's one domain
(``scorer.Contrast``), so the existing chain ranks it, gates on it and writes its domain's score; seeding is
leave-one-out (:func:`leave_one_out`).

**The peers' target** *T* (:func:`fit_or_reuse`): one per rung and per window setting (``window``, ``window_days``,
``lag_days``), fitted once and reused. The **peers** are the split's sets the field names (``pretrain_fit`` and
``pretrain_select``, whom a state task never scores, ``models.novelty.peers``), every shard holding one or
``sample_shards`` of them (``common_mode.sample_shards``' rule). Each peer's features are adjusted by the
experiment's common-mode term as a scored person's are, then run through the scorer's residual path
(``scorer.history_residuals``) at the window setting, with gate ``none`` and no events: label-free, so no episode
makes a peer dormant, while a silence of ``reset_after_days`` starts a new burn-in as it does for a scored person,
the reference and the residuals kept. A peer
**contributes** when at least ``min_days`` of their history days are complete: their correlation matrix of those
residuals enters, and *T* is the element-wise mean over the contributing peers, each weighing one
(:func:`peer_correlation`, :func:`target_of`).

**Leakage.** The target reads the peers' ``epochs`` and ``intervals`` (a stream round's columns,
``rounds.READS``) and, through the common-mode term, the participants column of its strata; never a
``pretrain_held_out`` person and never a label. So the selection data stay ``task_fit`` ∪ ``task_select``
(``ModelSpec.fits_across_people`` false, as for the term and the population comparator).

**On disk**: ``<root>/normalisation/novelty_contrast/ct-<h16>.json`` (:func:`target_path`), written by this module
alone: the settings, the rung's features and *v*, the window setting, the common-mode term's id,
the split's id and the canonical build, the unit and the ``day`` block, the peers' fingerprint, the shards read, the
peers read and contributing, *T*, and the cost. The id hashes everything in it that decides *T* (:func:`identity`)
but the code; the record also carries the burn-in count the peers' residuals were made under
(``scorer.BURN_IN_MARKS``), and a record fitted under another (or before it was recorded) is **out of date**, never
reused, as a stream round scored under another is (:class:`TargetOutOfDate`, :func:`read`): a plan prices it as a fit
and says so, a run refuses it naming ``--overwrite`` and the file, and ``--overwrite`` fits it anew in its place
(:func:`fit_or_reuse`).

The choices marked **choice n** are the contrast's six design choices, each stated in the docstring of the one function
implementing it, so it can be undone there: 1
:func:`moments`, 2 :func:`value`, 3 :func:`statistic`, 4 :func:`scorer_config`, 5 :func:`target_of`, 6
:func:`plan_read`.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import json
import time
import typing as t

import numpy as np
from tqdm.auto import tqdm

from riseup.models.io import runs
from riseup.models.novelty import peers as peers_mod
from riseup.models.novelty import scorer as scorer_mod
from riseup.preprocessing import schema
from riseup.preprocessing.io import paths, processes
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "DIRNAME",
    "FIELDS",
    "FORECASTER",
    "MIN_COMPLETE_DAYS",
    "MODEL_KEY",
    "STATEMENT",
    "Statistic",
    "TargetOutOfDate",
    "WINDOW_KEYS",
    "check_field",
    "check_rung",
    "contrast_of",
    "direction_vector",
    "fit_or_reuse",
    "identity",
    "intensity",
    "leave_one_out",
    "moments",
    "peer_correlation",
    "plan_read",
    "price",
    "read",
    "refuse_members",
    "scorer_config",
    "settings_of",
    "shrink",
    "statistic",
    "target_of",
    "target_path",
    "value",
    "window_key",
    "window_setting",
]

#: The registry key of the contrast's stream model (``models.registry``).
MODEL_KEY: str = "directional_contrast"
#: The ``contrast`` field's keys, every one required.
FIELDS: tuple[str, ...] = ("people", "min_days", "sample_shards", "seed")
#: The forecaster whose residuals the contrast reads: a ``median`` rung's.
FORECASTER: str = "median"
#: The fewest complete history days a contrast is formed from: below three, *R* is ±1 or undefined (choice 3;
#: :func:`statistic`).
MIN_COMPLETE_DAYS: int = 3
#: The parameters of a stream setting that make a window setting: what a target is fitted per.
WINDOW_KEYS: tuple[str, ...] = ("window", "window_days", "lag_days")
#: Where the targets live, under the root's ``normalisation/`` (``paths.NORMALISATION_DIRNAME``).
DIRNAME: str = "novelty_contrast"
#: The gate the peers run under (:func:`scorer_config`).
PEER_GATE: str = "none"
#: What a contrast round records of whom its target reads.
STATEMENT: str = ("the directional contrast shrinks each person's correlation of their residuals toward the peers' "
                  "mean within-person correlation (the split's sets the contrast field names, never scored in a state "
                  "task, run through the residual path with gate none and no events); no label and no person held out "
                  "from pre-training is read, so the selection data stay task_fit+task_select")

_PID = schema.PARTICIPANT_ID_COLUMN


# --- the field and the rung ------------------------------------------------------------------------------------------


def _whole(value: t.Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def check_field(value: t.Any) -> dict[str, t.Any]:
    """The experiment's ``contrast`` field, checked for its form: every key of :data:`FIELDS`.

    ``people`` through ``peers.check_sets``; ``min_days`` a whole number of at least :data:`MIN_COMPLETE_DAYS` (a
    peer's correlation is formed from that many complete days at least); ``sample_shards`` null (every shard holding a
    peer) or a positive whole number; ``seed`` null exactly when ``sample_shards`` is, a whole number otherwise.

    Raises
    ------
    ValueError
        A missing or unknown key, or any part not of its form.
    """
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError(f"contrast is {{{', '.join(repr(k) + ': ...' for k in FIELDS)}}}, every key required (each "
                         f"decides the peers' target), got {value!r}")
    try:
        people = peers_mod.check_sets(value["people"])
    except ValueError as error:
        raise ValueError(f"contrast.people: {error}") from None
    if not _whole(value["min_days"]) or value["min_days"] < MIN_COMPLETE_DAYS:
        raise ValueError(f"contrast.min_days is a whole number of complete history days, at least "
                         f"{MIN_COMPLETE_DAYS} (a correlation's fewest), got {value['min_days']!r}")
    sample, seed = value["sample_shards"], value["seed"]
    if sample is not None and (not _whole(sample) or sample < 1):
        raise ValueError(f"contrast.sample_shards is null (every shard holding a peer) or a positive whole number, got "
                         f"{sample!r}")
    if (sample is None) != (seed is None) or (seed is not None and not _whole(seed)):
        raise ValueError(f"contrast.seed is null exactly when sample_shards is, and a whole number otherwise, got "
                         f"sample_shards {sample!r} and seed {seed!r}")
    return {"people": people, "min_days": int(value["min_days"]), "sample_shards": sample, "seed": seed}


def check_rung(name: str, domains: t.Sequence[tuple[str, t.Sequence[str]]], direction: t.Mapping[str, str]) -> None:
    """A ``directional_contrast`` rung's domains against the experiment's ``direction``, each refusal with its reason.

    Raises
    ------
    ValueError
        Other than exactly one domain; fewer than two features in it; a circular feature
        (``day_features.CIRCULAR``); a feature without a ``high`` or ``low`` direction.
    """
    if len(domains) != 1:
        raise ValueError(f"rung {name!r}: a directional contrast has exactly one domain, its contrast (M = 1), "
                         f"got {len(domains)}: {[d for d, _ in domains]}")
    features = list(domains[0][1])
    if len(features) < 2:
        raise ValueError(f"rung {name!r}: a directional contrast weighs two or more features jointly; with "
                         f"{features} it would be that feature's own score")
    circular = [f for f in features if f in day_features.CIRCULAR]
    if circular:
        raise ValueError(f"rung {name!r}: {circular} are circular (an hour of the day): a residual on a circle has "
                         "no sign along a direction, so it has no place in a contrast")
    undirected = [f for f in features if direction.get(f) not in scorer_mod.DIRECTIONS]
    if undirected:
        raise ValueError(f"rung {name!r}: {undirected} have no one-sided direction in the experiment's direction: a "
                         "contrast's direction is declared in advance, so each feature is 'high' or "
                         "'low' there")


def refuse_members(name: str, params: t.Mapping[str, t.Any], search: t.Mapping[str, t.Any] | None) -> None:
    """A ``directional_contrast`` rung asking for an ensemble, refused.

    Raises
    ------
    ValueError
        ``members`` in its params or its search: the contrast reads the median forecaster's residuals alone, and
        an ensemble's members give two residual vectors and no one contrast.
    """
    searched = (search.get("parameters") or {}) if isinstance(search, dict) else {}
    if "members" in params or "members" in searched:
        raise ValueError(f"rung {name!r}: a directional contrast reads the median forecaster's residuals alone, "
                         "and an ensemble's members give two residual vectors and no one contrast: remove members")


def direction_vector(features: t.Sequence[str], direction: t.Mapping[str, str]) -> tuple[float, ...]:
    """*v*: +1 on a ``high`` feature, −1 on a ``low`` one, in ``features``' order (equal weights, applied to
    residuals in units of the person's own residual SD).

    Raises
    ------
    ValueError
        A feature without a one-sided direction.
    """
    sign = {"high": 1.0, "low": -1.0}
    missing = [f for f in features if direction.get(f) not in sign]
    if missing:
        raise ValueError(f"{missing} have no one-sided direction: a contrast's direction is declared in advance")
    return tuple(sign[direction[f]] for f in features)


def window_setting(resolved: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """A resolved stream setting's window setting (:data:`WINDOW_KEYS` it holds): what a target is fitted per. A
    setting's gate is not in it: every gate reads the target fitted at gate ``none`` (:func:`scorer_config`)."""
    return {k: resolved[k] for k in WINDOW_KEYS if k in resolved}


def window_key(window: t.Mapping[str, t.Any]) -> str:
    """A window setting as one text key, e.g. ``window=lagged,window_days=90,lag_days=7``: what the plan and the record
    index a rung's targets by."""
    return ",".join(f"{k}={window[k]}" for k in WINDOW_KEYS if k in window)


# --- the statistic ---------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Statistic:
    """What a contrast is computed with (:func:`statistic`): over ``n`` complete history days, the residuals' SDs
    *s*ₖ, their correlation *R*, the intensity λ and the shrunk correlation *R̂*."""

    n: int
    sd: np.ndarray
    correlation: np.ndarray
    intensity: float
    shrunk: np.ndarray


def moments(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """``(sd, standardised, correlation)`` of complete rows ``(n, k)``: each column's SD (ddof 1), the rows centred
    and scaled by it, and their Pearson correlation, ``standardisedᵀ standardised / (n − 1)`` with a unit diagonal;
    ``None`` when a column's SD is 0 or ``n`` is below 2.

    **Moment estimates** (choice 1): the SD and the Pearson correlation, as the published intensity
    assumes (:func:`intensity`). Undone here by a robust correlation, which the intensity then no longer covers.
    """
    rows = np.asarray(rows, dtype="float64")
    n = len(rows)
    if n < 2:
        return None
    sd = rows.std(axis=0, ddof=1)
    if not np.all(sd > 0):
        return None
    standardised = (rows - rows.mean(axis=0)) / sd
    correlation = standardised.T @ standardised / (n - 1)
    correlation = (correlation + correlation.T) / 2.0
    np.fill_diagonal(correlation, 1.0)
    return sd, standardised, correlation


def intensity(standardised: np.ndarray, correlation: np.ndarray, target: np.ndarray) -> float:
    """λ, Schäfer and Strimmer's (2005, *Stat Appl Genet Mol Biol* 4:32, appendix A) shrinkage intensity toward a
    target fixed in advance: Σᵢ≠ⱼ Var̂(*r*ᵢⱼ) / Σᵢ≠ⱼ (*r*ᵢⱼ − *t*ᵢⱼ)², clipped to [0, 1]; 0 for a zero denominator.

    Var̂(*r*ᵢⱼ) = *n* / (*n* − 1)³ · Σₘ (*w*ₘᵢⱼ − *w̄*ᵢⱼ)², *w*ₘᵢⱼ the product of day *m*'s standardised residuals
    on features *i* and *j*, standardised as the paper standardises (centred and scaled by the SD, :func:`moments`), so
    *r*ᵢⱼ = *n* / (*n* − 1) · *w̄*ᵢⱼ. The general intensity's two further terms, a target-estimate covariance and a
    bias, vanish: *T* is fitted on other people and *r*ᵢⱼ is unbiased.
    """
    z = np.asarray(standardised, dtype="float64")
    n, k = z.shape
    w = z[:, :, None] * z[:, None, :]
    spread = ((w - w.mean(axis=0)) ** 2).sum(axis=0) * n / (n - 1) ** 3
    off = ~np.eye(k, dtype=bool)
    denominator = float(((np.asarray(correlation) - np.asarray(target)) ** 2)[off].sum())
    if denominator == 0.0:
        return 0.0
    return float(np.clip(spread[off].sum() / denominator, 0.0, 1.0))


def shrink(correlation: np.ndarray, target: np.ndarray, lam: float) -> np.ndarray:
    """*R̂* = λ*T* + (1 − λ)*R*."""
    return float(lam) * np.asarray(target, dtype="float64") + (1.0 - float(lam)) * np.asarray(correlation, "float64")


def contrast_of(z: np.ndarray, v: np.ndarray, shrunk: np.ndarray) -> float:
    """*c* = *v*ᵀ*R̂*⁻¹*ẑ* / √(*v*ᵀ*R̂*⁻¹*v*) (module docstring); NaN where *R̂* has no inverse or the quadratic form is
    not positive (neither happens for the invertible *R̂* :func:`statistic` admits)."""
    shrunk = np.asarray(shrunk, dtype="float64")
    v = np.asarray(v, dtype="float64")
    try:
        weights = np.linalg.solve(shrunk, v)
    except np.linalg.LinAlgError:
        return float("nan")
    scale = float(v @ weights)
    if not scale > 0:
        return float("nan")
    return float(weights @ np.asarray(z, dtype="float64") / np.sqrt(scale))


def statistic(history: np.ndarray, target: np.ndarray) -> Statistic | None:
    """The SDs, *R*, λ and *R̂* over the complete history days ``history`` ``(n, k)`` (every row complete); ``None``
    where no contrast is formed that day.

    **When there is a contrast** (choice 3): at least :data:`MIN_COMPLETE_DAYS` complete history
    days, a non-zero *s*ₖ on every feature, and *R̂* invertible (``numpy``'s matrix rank of *R̂* equal to *k*);
    otherwise none that day. Undone here.
    """
    rows = np.asarray(history, dtype="float64")
    if len(rows) < MIN_COMPLETE_DAYS:
        return None
    held = moments(rows)
    if held is None:                                   # a feature whose residual never varies: s_k = 0
        return None
    sd, standardised, correlation = held
    lam = intensity(standardised, correlation, target)
    shrunk = shrink(correlation, target, lam)
    if np.linalg.matrix_rank(shrunk) < rows.shape[1]:
        return None
    return Statistic(n=len(rows), sd=sd, correlation=correlation, intensity=lam, shrunk=shrunk)


def value(today: np.ndarray, history: np.ndarray, v: np.ndarray, target: np.ndarray) -> float:
    """The contrast on one window (module docstring): ``today`` its residuals on the contrast's features ``(k,)``,
    ``history`` the history days' ``(n, k)``, of which the complete rows are read. NaN where none is formed.

    **A window with a feature missing has no contrast** (choice 2): no projection on the features
    present. Undone here.
    """
    today = np.asarray(today, dtype="float64")
    if np.isnan(today).any():
        return float("nan")
    rows = np.asarray(history, dtype="float64")
    rows = rows[~np.isnan(rows).any(axis=1)] if rows.size else rows.reshape(0, len(today))
    held = statistic(rows, target)
    if held is None:
        return float("nan")
    return contrast_of(today / held.sd, v, held.shrunk)


def leave_one_out(rows: np.ndarray, v: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Each seed day's contrast against the other seed days (``rows`` ``(s, k)``, the seed days' residuals): its
    *s*ₖ, *R* and λ from the others alone, as the scorer seeds every history (``scorer`` module docstring, 1)."""
    rows = np.asarray(rows, dtype="float64")
    out = np.full(len(rows), np.nan)
    for s in range(len(rows)):
        out[s] = value(rows[s], np.delete(rows, s, axis=0), v, target)
    return out


# --- the peers' target -----------------------------------------------------------------------------------------------


def peer_correlation(residuals: np.ndarray, min_days: int) -> tuple[np.ndarray | None, int, str]:
    """One peer's correlation matrix (``moments``) over their complete history days, or ``None``; with the count of
    complete days and why (``"contributes"``, ``"short"``: fewer than ``min_days``, ``"constant"``: a feature's residual
    never varies, so no correlation exists and the peer cannot enter the mean).

    A peer's **history days** are every window whose residual entered one of their histories over the whole record
    (``scorer.history_residuals``: the seed days and every scored day, a restart's included); complete, every one of
    the contrast's features present.
    """
    rows = np.asarray(residuals, dtype="float64")
    rows = rows[~np.isnan(rows).any(axis=1)]
    if len(rows) < int(min_days):
        return None, int(len(rows)), "short"
    held = moments(rows)
    if held is None:
        return None, int(len(rows)), "constant"
    return held[2], int(len(rows)), "contributes"


def target_of(matrices: t.Sequence[np.ndarray]) -> np.ndarray:
    """*T*: the element-wise mean of the contributing peers' correlation matrices, each peer weighing one.

    **A plain mean** (choice 5), not a Fisher-*z* mean. Undone here.

    Raises
    ------
    ValueError
        No peer contributes: there is no target to shrink toward.
    """
    if not len(matrices):
        raise ValueError("no peer has min_days complete history days with every feature varying: the contrast has no "
                         "target")
    return np.mean(np.stack([np.asarray(m, dtype="float64") for m in matrices]), axis=0)


def scorer_config(features: t.Sequence[str], window: t.Mapping[str, t.Any], *, min_history_days: int,
                  reset_after_days: int) -> scorer_mod.ScorerConfig:
    """The configuration a peer runs under: the median forecaster on the contrast's ``features`` at the window setting
    ``window``, the task's burn-in and restart, no direction and gate :data:`PEER_GATE`.

    **The target is fitted at gate none** (choice 4): every gate setting of a rung reads the same
    target, since a vote gate would need the contrast it is fitting. Undone here.
    """
    lag = window.get("lag_days")
    return scorer_mod.ScorerConfig(
        forecasters=((MODEL_KEY, FORECASTER),), window=str(window["window"]),
        window_days=int(window.get("window_days") or 0), lag_days=None if lag is None else int(lag), gate=PEER_GATE,
        q_update=None, domains=((scorer_mod.CONTRAST, tuple(features)),), direction=(),
        min_history_days=int(min_history_days), reset_after_days=int(reset_after_days), features=tuple(features))


def identity(settings: t.Mapping[str, t.Any], *, features: t.Sequence[str], v: t.Sequence[float],
             window: t.Mapping[str, t.Any], common_mode_id: str | None, split_id: str, canonical_build_id: str | None,
             unit: t.Mapping[str, int], min_history_days: int, day: t.Mapping[str, t.Any],
             people_fingerprint: str) -> dict[str, t.Any]:
    """``{"id": "ct-<h16>", "settings", "features", "v", "window", "common_mode", "people_fingerprint"}``: one target's
    identity (``runs.h16``, the run store's one hash rule).

    The hash is over what decides *T*: the field's settings, the contrast's features and *v*, the window setting, the
    forecaster and the peers' gate, the common-mode term's id (``None`` without one: the peers' features unadjusted),
    the split, the canonical build, the streamed day's unit with its ``reset_after_days`` (a peer's restarts) and the
    task's ``min_history_days`` (their burn-in), the experiment's ``day`` block and the peers' fingerprint
    (``runs.people_fingerprint``).
    """
    window = window_setting(window)
    content = {"settings": dict(settings), "features": list(features), "v": [float(x) for x in v],
               "window": dict(window), "forecaster": FORECASTER, "gate": PEER_GATE, "common_mode": common_mode_id,
               "split_id": split_id, "canonical_build_id": canonical_build_id,
               "unit": {k: int(unit[k]) for k in ("epoch_length_s", "day_start_hour", "min_worn_hours",
                                                  "reset_after_days")},
               "min_history_days": int(min_history_days), "day": dict(day), "people_fingerprint": people_fingerprint}
    return {"id": f"ct-{runs.h16(content)}", "settings": dict(settings), "features": list(features),
            "v": [float(x) for x in v], "window": dict(window), "common_mode": common_mode_id,
            "people_fingerprint": people_fingerprint}


def settings_of(target_identity: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The field's settings out of an identity (:func:`identity`)."""
    return dict(target_identity["settings"])


def target_path(root: paths.StorePath, target_id: str) -> paths.StorePath:
    """``<root>/normalisation/novelty_contrast/ct-<h16>.json``."""
    return paths.join(root, paths.NORMALISATION_DIRNAME, DIRNAME, f"{target_id}.json")


class TargetOutOfDate(ValueError):
    """A contrast target's record whose peers' residuals were made under another burn-in count than this code's
    (``scorer.burn_in_marks_differ``): not today's *T*, so never reused (module docstring). ``path`` is the file;
    ``said`` how its marks differ."""

    def __init__(self, path: paths.StorePath, target_id: str, said: str) -> None:
        self.path, self.target_id, self.said = path, target_id, said
        super().__init__(f"the contrast target {target_id} ({path}) {said}, and this code counts the burn-in under "
                         f"{scorer_mod.BURN_IN_MARKS}: its peers' residuals are not today's; run the experiment again "
                         "with --overwrite to fit it anew in its place")


def read(root: paths.StorePath, target_id: str, *, settings: t.Mapping[str, t.Any] | None = None,
         filesystem=None) -> dict[str, t.Any] | None:
    """The target's record when the root holds it as this code fits it; ``None`` when it holds none.

    Raises
    ------
    TargetOutOfDate
        A record whose peers' residuals were made under another burn-in count than this code's
        (``scorer.BURN_IN_MARKS``, absent from a record fitted before they were recorded): not today's *T*. A plan
        reads it as not held and says so; a run refuses it unless ``--overwrite``, which fits it anew
        (:func:`fit_or_reuse`).
    ValueError
        A record naming another id, or other settings than ``settings``: never served for something else.
    """
    path = target_path(root, target_id)
    if not paths.exists(path, filesystem):
        return None
    record = json.loads(paths.read_text(path, filesystem))
    if record.get("id") != target_id or (settings is not None and record.get("settings") != dict(settings)):
        raise ValueError(f"{path} holds the contrast target {record.get('id')!r} under {record.get('settings')!r}, not "
                         f"{target_id!r} under {dict(settings or {})!r}")
    said = scorer_mod.burn_in_marks_differ(record)
    if said is not None:
        raise TargetOutOfDate(path, target_id, said)
    return record


def plan_read(root: paths.StorePath, *, settings: t.Mapping[str, t.Any], split: str, epoch_length_s: int,
              filesystem=None) -> peers_mod.PeerPlan:
    """Whom a fit reads (``peers.plan``): the field's ``people`` sets, every shard holding one, or ``sample_shards`` of
    those evenly spaced from ``seed`` (``common_mode.sample_shards``' rule).

    A k × k mean correlation of a few features needs few people, so a spec may read a few shards: how many is
    the spec's alone, never set here.
    """
    return peers_mod.plan(root, split=split, sets=settings["people"], epoch_length_s=int(epoch_length_s),
                          sample_shards=settings["sample_shards"], seed=settings["seed"], filesystem=filesystem)


def price(root: paths.StorePath, plan_: peers_mod.PeerPlan, *, epoch_length_s: int, filesystem=None) -> int | None:
    """The bytes one fit reads: a stream round's columns (``rounds.READS``: ``epochs`` and ``intervals``) of the shards
    holding the plan's people, from parquet footers
    (``rounds.price``, the one pricing rule); ``None`` when a table could not be priced."""
    from riseup.models.novelty import rounds

    per_table = rounds.price(root, plan_.people, epoch_length_s=int(epoch_length_s), filesystem=filesystem)
    return None if any(v is None for v in per_table.values()) else int(sum(per_table.values()))


def _fit_group(root, members: list[str], *, features: tuple[str, ...], contrast_features: tuple[str, ...],
               adjustment, window: dict, unit: dict, min_history_days: int, day: dict, min_days: int, filesystem,
               progress: bool) -> dict[str, t.Any]:
    """One shard's peers, read once: each one's streamed days and features (the rung's ``features``), less the
    common-mode term, through the residual path; their correlations and counts."""
    from riseup.models.novelty import rounds

    tables = rounds._read(root, members, epoch_length_s=int(unit["epoch_length_s"]), filesystem=filesystem)
    epochs, nights = (rounds._groups(tables[name]) for name in ("epochs", "intervals"))
    del tables
    config = scorer_config(contrast_features, window, min_history_days=min_history_days,
                           reset_after_days=int(unit["reset_after_days"]))
    matrices: list[np.ndarray] = []
    counts = {"contributes": 0, "short": 0, "constant": 0, "no_windows": 0}
    complete: list[int] = []
    for person in tqdm(members, desc="contrast peers", unit="peer", disable=not progress, leave=False):
        rows = epochs.get(person)
        if rows is None or rows.empty:
            counts["no_windows"] += 1
            continue
        days = stream.stream_windows(rows, nights.get(person), day_start_hour=int(unit["day_start_hour"]),
                                     min_worn_hours=int(unit["min_worn_hours"]),
                                     epoch_length_s=int(unit["epoch_length_s"]))
        frame = day_features.day_features(days, max_signal_value=day["max_signal_value"],
                                          hourly_wear_rule=day["hourly_wear_rule"], features=features)
        if adjustment is not None:
            frame = adjustment.apply(person, frame, days.dates)
        _, residuals = scorer_mod.history_residuals(days, frame, config)
        matrix, n_complete, why = peer_correlation(residuals, min_days)
        counts[why] += 1
        if matrix is not None:
            matrices.append(matrix)
            complete.append(n_complete)
    return {"matrices": matrices, "counts": counts, "complete_days": complete, "peak_rss_bytes": runs.peak_rss_bytes()}


def fit(root: paths.StorePath, plan_: peers_mod.PeerPlan, *, features: t.Sequence[str],
        contrast_features: t.Sequence[str], adjustment, window: t.Mapping[str, t.Any], unit: t.Mapping[str, int],
        min_history_days: int, day: t.Mapping[str, t.Any], min_days: int, workers: int | None = None,
        filesystem=None, progress: bool = True) -> tuple[np.ndarray, dict[str, t.Any]]:
    """*T* over ``plan_``'s peers (module docstring), one shard's peers to a process, at most ``workers`` at once
    (``None``: ``io.processes.default_workers``, by the cores alone, no memory a process holds being measured; 1 fits
    in this process). Writes nothing. Returns ``(T, facts)``: the peers by
    outcome, the complete days of the contributing peers (least, median, most) and the peak memory.

    ``features`` is the rung's feature list (``experiment.rung_features``), computed as a scored person's are;
    ``adjustment`` the experiment's common-mode term with each peer's stratum (``common_mode.Adjustment``), or
    ``None`` for none.
    """
    groups = [list(g) for g in plan_.groups if g]
    n_workers = max(1, min(int(workers if workers is not None else processes.default_workers()), max(1, len(groups))))
    kwargs = {"features": tuple(features), "contrast_features": tuple(contrast_features), "adjustment": adjustment,
              "window": window_setting(window), "unit": {k: int(v) for k, v in dict(unit).items()},
              "min_history_days": int(min_history_days), "day": dict(day), "min_days": int(min_days),
              "filesystem": filesystem}
    parts: dict[int, dict[str, t.Any]] = {}
    bar = tqdm(total=len(groups), desc="contrast target", unit="shard", disable=not progress)
    try:
        if n_workers == 1:
            for k, members in enumerate(groups):
                parts[k] = _fit_group(root, members, progress=progress, **kwargs)
                bar.update(1)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_fit_group, root, members, progress=False, **kwargs): k
                           for k, members in enumerate(groups)}
                for future in concurrent.futures.as_completed(futures):
                    parts[futures[future]] = future.result()
                    bar.update(1)
    finally:
        bar.close()
    matrices = [m for k in sorted(parts) for m in parts[k]["matrices"]]
    complete = [n for k in sorted(parts) for n in parts[k]["complete_days"]]
    counts = {name: int(sum(parts[k]["counts"][name] for k in parts))
              for name in ("contributes", "short", "constant", "no_windows")}
    peaks = [parts[k]["peak_rss_bytes"] for k in parts if parts[k]["peak_rss_bytes"] is not None]
    target = target_of(matrices)
    facts = {"n_peers_contributing": counts["contributes"], "n_peers_short": counts["short"],
             "n_peers_constant": counts["constant"], "n_peers_without_windows": counts["no_windows"],
             "complete_days": {"least": int(min(complete)), "median": float(np.median(complete)),
                               "most": int(max(complete))},
             "workers": n_workers,
             "peak_rss_bytes": {"parent": runs.peak_rss_bytes(),
                                "group_process": max(peaks) if peaks and n_workers > 1 else None}}
    return target, facts


def fit_or_reuse(root: paths.StorePath, *, target_identity: t.Mapping[str, t.Any], features: t.Sequence[str],
                 adjustment, split: str, split_id: str, canonical_build_id: str | None, unit: t.Mapping[str, int],
                 min_history_days: int, day: t.Mapping[str, t.Any], workers: int | None = None, filesystem=None,
                 progress: bool = True, overwrite: bool = False) -> tuple[np.ndarray, dict[str, t.Any]]:
    """The target ``target_identity`` names (:func:`identity`): read when the root holds it, else fitted
    (:func:`fit`) and written. Returns ``(T, record)``. ``overwrite`` (``--overwrite``) fits an out-of-date target
    (:class:`TargetOutOfDate`) anew and writes it in its place; a current one is read whatever ``overwrite`` says,
    since its id hashes everything that decides *T*.

    Raises
    ------
    TargetOutOfDate
        The root holds the target out of date, and not ``overwrite``.
    ValueError
        The peers the plan reads are not the people the identity's fingerprint names (the split or the store moved),
        or no peer contributes.
    """
    target_id = str(target_identity["id"])
    settings = settings_of(target_identity)
    try:
        held = read(root, target_id, settings=settings, filesystem=filesystem)
    except TargetOutOfDate:
        if not overwrite:
            raise
        held = None
    if held is not None:
        return np.asarray(held["target"], dtype="float64"), held
    started = time.perf_counter()
    unit = {k: int(unit[k]) for k in ("epoch_length_s", "day_start_hour", "min_worn_hours", "reset_after_days")}
    plan_ = plan_read(root, settings=settings, split=split, epoch_length_s=unit["epoch_length_s"],
                      filesystem=filesystem)
    fingerprint = runs.people_fingerprint(plan_.people)
    if fingerprint != target_identity["people_fingerprint"]:
        raise ValueError(f"the contrast target {target_id} names the peers "
                         f"{target_identity['people_fingerprint']}, and the split's {list(plan_.sets)} people the store "
                         f"holds are {fingerprint}")
    target, facts = fit(root, plan_, features=features, contrast_features=target_identity["features"],
                        adjustment=adjustment, window=target_identity["window"], unit=unit,
                        min_history_days=min_history_days, day=day, min_days=int(settings["min_days"]),
                        workers=workers, filesystem=filesystem, progress=progress)
    sets = " and ".join(plan_.sets)
    shards = "every shard holding one" if settings["sample_shards"] is None else \
        f"{settings['sample_shards']} evenly spaced shards of those holding one (seed {settings['seed']})"
    record = {
        "id": target_id, "settings": settings, "features": list(target_identity["features"]),
        "v": list(target_identity["v"]), "window": dict(target_identity["window"]), "forecaster": FORECASTER,
        "gate": PEER_GATE, "common_mode": target_identity["common_mode"], "split": split, "split_id": split_id,
        "canonical_build_id": canonical_build_id, "unit": unit, "min_history_days": int(min_history_days),
        **scorer_mod.BURN_IN_MARKS, "day": dict(day),
        "people": (f"the split's {sets} people the epochs store holds ({shards}); never scored in a state task, and no "
                   "label of theirs read"),
        "statement": STATEMENT, "shards": None if plan_.shards is None else list(plan_.shards),
        "n_shards_available": plan_.n_shards_available, "n_peers_read": len(plan_.people),
        "people_fingerprint": fingerprint, **facts, "target": [[float(x) for x in row] for row in target],
        "fit_seconds": round(time.perf_counter() - started, 3),
    }
    path = target_path(root, target_id)
    paths.mkdir(paths.parent(path), filesystem)
    paths.write_bytes(path, json.dumps(_plain(record), indent=2, sort_keys=True).encode("utf-8"), filesystem)
    return target, record


def _plain(value: t.Any) -> t.Any:
    """``value`` with numpy scalars as Python numbers, for JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
