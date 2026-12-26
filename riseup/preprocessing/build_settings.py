"""What a build of the canonical tables was made with: its settings, its software, and a fingerprint.

A store's build record (``wearables/_BUILD.json``, ``io/canonical.start_build``)
keeps the command a build ran, but a command names only the settings typed;
the rest are the runner's defaults of that day. So every build also records:

- ``settings``: every setting of the build as the runner resolved it, defaults
  included, by the option's ``dest``;
- ``software``: the versions of this package, the packages it wraps for the
  signal processing, and the libraries under them, and the Python;
- ``commit``: the git commit the code came from, ``-dirty`` with uncommitted
  changes (recorded, never part of the fingerprint: a commit that touched only
  the documentation would otherwise give the same tables a new one);
- ``fingerprint``: ``sha256:<16 hex>`` over the settings that decide what the
  tables hold and the versions of this package and the packages it wraps
  (:func:`fingerprinted_packages`: :data:`FINGERPRINTED_PACKAGES`, and a
  pathway's own in :data:`PATHWAY_PACKAGES`). Two stores with the same fingerprint were
  built the same way; a resume whose fingerprint differs from the build it
  continues is refused (``io/canonical.start_build``), because it would mix two
  builds in one store.

Some settings are recorded but left out of the fingerprint (``unhashed``):
which participants were processed and how many at a time, which decide who is
in the store and how fast it was written, never what a row holds.

The fingerprint is a hash of the configuration, not of the tables: hashing the
tables would mean reading them all, a cohort-scale read on a bucket.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import tomllib
import typing as t
from pathlib import Path

#: The packages whose versions enter every build's fingerprint: this package and
#: the one every pathway wraps for the signal processing (wrap rather than rebuild).
FINGERPRINTED_PACKAGES: tuple[str, ...] = ("riseup", "scikit-digital-health")

#: The wrapped packages only some pathways' builds use, by runner: they enter
#: those pathways' fingerprints alone, so installing or removing one moves no
#: other pathway's fingerprint (and refuses no other build's resume) with no
#: value changed. NeuroKit2, for skin conductance and the pulse, which the
#: Empatica pathways process and the others have no sensor for.
PATHWAY_PACKAGES: dict[str, tuple[str, ...]] = {"e4": ("neurokit2",), "eplus": ("neurokit2",)}

#: The packages a build records, the fingerprinted ones and the libraries under them.
RECORDED_PACKAGES: tuple[str, ...] = (
    *FINGERPRINTED_PACKAGES,
    *sorted({name for names in PATHWAY_PACKAGES.values() for name in names}),
    "numpy", "pandas", "scipy", "pyarrow",
)


def fingerprinted_packages(runner: str) -> tuple[str, ...]:
    """The packages whose versions enter a build's fingerprint on ``runner``'s pathway."""
    return (*FINGERPRINTED_PACKAGES, *PATHWAY_PACKAGES.get(runner, ()))


def software_versions() -> dict[str, str | None]:
    """The installed versions of :data:`RECORDED_PACKAGES`, ``None`` for one not installed, and Python's."""
    versions: dict[str, str | None] = {}
    for name in RECORDED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    versions["python"] = platform.python_version()
    return versions


#: The ``[project] name`` in the top-level ``pyproject.toml`` of RISE UP's own
#: repository.
_PROJECT_NAME: str = "riseup"


def _git(arguments: list[str], cwd: Path) -> subprocess.CompletedProcess | None:
    """``git <arguments>`` run in ``cwd``; ``None`` when git cannot be run at all."""
    try:
        return subprocess.run(
            ["git", *arguments], cwd=cwd, capture_output=True, text=True, encoding="utf-8",
            timeout=5, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _project_name(pyproject: Path) -> str | None:
    """The ``[project] name`` a ``pyproject.toml`` declares; ``None`` when it is absent or unreadable."""
    try:
        with pyproject.open("rb") as handle:
            project = tomllib.load(handle).get("project")
    except (OSError, tomllib.TOMLDecodeError):
        return None
    return project.get("name") if isinstance(project, dict) else None


def git_provenance() -> tuple[str | None, bool | None]:
    """``(sha, dirty)`` of the RISE UP repository this package is imported from,
    or ``(None, None)``. Never raises. Recorded, never hashed.

    git answers for whichever repository encloses a directory, and an installed
    copy of RISE UP usually sits inside someone else's: uv puts an environment
    in ``.venv/`` inside the user's own project by default, so git walks up from
    ``site-packages`` and answers with **that project's** commit. So a sha is
    given only when the enclosing repository is RISE UP's own: its top-level
    ``pyproject.toml`` names ``riseup`` (:data:`_PROJECT_NAME`) **and** it tracks
    this very file. Anywhere else (an installed wheel, a copy outside git, no
    git on the machine) the answer is ``(None, None)``, because a sha naming
    the wrong repository is worse than none.

    ``dirty`` is whether a tracked file has uncommitted changes; an untracked
    file does not count. The one definition: :func:`code_version` and every
    manifest recording a commit read it.
    """
    here = Path(__file__).resolve()
    top = _git(["rev-parse", "--show-toplevel"], here.parent)
    if top is None or top.returncode != 0 or not top.stdout.strip():
        return None, None
    if _project_name(Path(top.stdout.strip()) / "pyproject.toml") != _PROJECT_NAME:
        return None, None
    tracked = _git(["ls-files", "--error-unmatch", "--", here.name], here.parent)
    head = _git(["rev-parse", "HEAD"], here.parent)
    status = _git(["status", "--porcelain", "--untracked-files=no"], here.parent)
    if tracked is None or tracked.returncode != 0 or head is None or status is None:
        return None, None
    if head.returncode != 0 or not head.stdout.strip():
        return None, None
    return head.stdout.strip(), status.returncode == 0 and bool(status.stdout.strip())


def code_version() -> str | None:
    """The package's git commit, ``-dirty`` when a tracked file has uncommitted
    changes, or ``None`` where :func:`git_provenance` gives none (anywhere but
    RISE UP's own repository). Never raises. Recorded, never hashed."""
    sha, dirty = git_provenance()
    if sha is None:
        return None
    return sha + ("-dirty" if dirty else "")


#: Settings that earlier versions recorded under another name: the old name, then today's. Whoever shows or reads
#: a recorded setting asks for today's name through :func:`recorded_setting`, or maps the old one here.
RENAMED_SETTINGS: dict[str, str] = {"subjects": "participants"}


def recorded_setting(settings: t.Mapping[str, t.Any] | None, name: str) -> t.Any:
    """A build's setting ``name``, or what an earlier version recorded under its old name; ``None`` for neither.

    Examples
    --------
    >>> recorded_setting({"subjects": ["sub-001"]}, "participants")
    ['sub-001']
    """
    settings = settings or {}
    if settings.get(name) is not None:
        return settings[name]
    return next((settings[old] for old, new in RENAMED_SETTINGS.items()
                 if new == name and settings.get(old) is not None), None)


def _json_value(value: t.Any) -> t.Any:
    """A setting's value as JSON holds it: a path as text, a tuple as a list."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    return value


def shown(value: t.Any) -> str:
    """A recorded setting's value in plain words, for a message: ``16`` for ``16.0``, ``0.05 60`` for a range.

    A number as it reads (a whole float without its ``.0``), text without quotes, a list or a tuple as its values
    separated by spaces (as a range is typed on a command line), ``True`` and ``False`` as ``on`` and ``off``, and
    ``None`` as ``none``.

    Examples
    --------
    >>> shown(16.0), shown(0.25), shown([0.05, 60.0]), shown("detach"), shown(False), shown(None)
    ('16', '0.25', '0.05 60', 'detach', 'off', 'none')
    """
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (list, tuple)):
        return " ".join(shown(v) for v in value)
    if isinstance(value, float):
        short = f"{value:g}"
        return short if value != value or float(short) == value else repr(value)
    return str(value)


def fingerprint(payload: t.Mapping[str, t.Any]) -> str:
    """``sha256:<16 hex>`` over ``payload`` as sorted, compact JSON (the store's fingerprint format)."""
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


class BuildSettingsMismatch(ValueError):
    """A resume whose settings or software differ from those its build was started with."""


@dataclasses.dataclass(frozen=True)
class BuildSettings:
    """What one build of the canonical tables is made with.

    Attributes
    ----------
    runner : str
        ``"e4"``, ``"axivity"``, ``"eplus"``, ``"aou"``: which pathway built it.
    settings : dict
        Every setting by ``dest``, as resolved.
    unhashed : tuple of str
        The settings recorded but left out of the fingerprint.
    constants : tuple of str
        The settings no option of the runner sets (a method's own constants). They
        are recorded and fingerprinted as the rest; a resume that differs in one
        cannot be given the settings its build was started with.
    software : dict
        :func:`software_versions`.
    commit : str or None
        :func:`code_version`.
    names : mapping of str to str
        How a message names each setting, by its key: the option that sets it, as the user types it
        (``--min-valid-hours-per-day``), or plain words for one no option sets. Given by whoever composes the
        settings (``riseup.run._entry.build_settings``, which knows the command's options), so this module knows no
        command. Neither recorded nor fingerprinted: only :meth:`differences` reads it, and a setting it does not
        name is named by its key.
    """

    runner: str
    settings: dict[str, t.Any]
    unhashed: tuple[str, ...] = ()
    constants: tuple[str, ...] = ()
    software: dict[str, str | None] = dataclasses.field(default_factory=software_versions)
    commit: str | None = dataclasses.field(default_factory=code_version)
    names: t.Mapping[str, str] = dataclasses.field(default_factory=dict, compare=False)

    def hashed_settings(self) -> dict[str, t.Any]:
        """The settings the fingerprint covers."""
        return {k: v for k, v in self.settings.items() if k not in self.unhashed}

    @property
    def fingerprint(self) -> str:
        """The build's fingerprint: the pathway, the hashed settings and the fingerprinted versions."""
        return fingerprint({
            "runner": self.runner,
            "settings": {k: _json_value(v) for k, v in self.hashed_settings().items()},
            "software": {name: self.software.get(name) for name in fingerprinted_packages(self.runner)},
        })

    def record(self) -> dict[str, t.Any]:
        """The build record's keys for these settings."""
        return {
            "runner": self.runner,
            "settings": {k: _json_value(v) for k, v in self.settings.items()},
            "unhashed": sorted(self.unhashed),
            "software": dict(self.software),
            "commit": self.commit,
            "fingerprint": self.fingerprint,
        }

    def constants_differ(self, record: t.Mapping[str, t.Any]) -> bool:
        """Whether a build record differs in one of :attr:`constants`."""
        started = record.get("settings") or {}
        return any(started.get(key) != _json_value(self.settings.get(key)) for key in self.constants)

    def difference_items(self, record: t.Mapping[str, t.Any]) -> list[tuple[str, str, t.Any, t.Any]]:
        """How these settings differ from a build record's: one ``(kind, name, started, now)`` per difference.

        ``kind`` is :data:`DIFFERENT_COMMAND` (``name`` is ``"command"``, the values runner names),
        :data:`DIFFERENT_SETTING` (a setting by ``dest``, the values as recorded) or :data:`DIFFERENT_SOFTWARE` (a
        fingerprinted package, the values its versions). The command first, then each setting, then each package. A
        setting left out of the fingerprint is left out here too. What :meth:`differences` words for a command
        (:meth:`difference_line`), and a page in its own words.
        """
        items: list[tuple[str, str, t.Any, t.Any]] = []
        if record.get("runner") not in (None, self.runner):
            items.append((DIFFERENT_COMMAND, "command", record.get("runner"), self.runner))
        started = record.get("settings") or {}
        now = {k: _json_value(v) for k, v in self.settings.items()}
        for key in sorted(set(started) | set(now)):
            if key in self.unhashed or key in (record.get("unhashed") or ()):
                continue
            if started.get(key) != now.get(key):
                items.append((DIFFERENT_SETTING, key, started.get(key), now.get(key)))
        software = record.get("software") or {}
        for name in fingerprinted_packages(self.runner):
            if software.get(name) != self.software.get(name):
                items.append((DIFFERENT_SOFTWARE, name, software.get(name), self.software.get(name)))
        return items

    def difference_line(self, item: tuple[str, str, t.Any, t.Any]) -> str:
        """One difference of :meth:`difference_items` as a command says it: a setting by its name in :attr:`names`,
        each value in plain words (:func:`shown`)."""
        kind, name, started, now = item
        if kind == DIFFERENT_COMMAND:
            return f"the command: started with riseup.run.{started}, now riseup.run.{now}"
        if kind == DIFFERENT_SETTING:
            return f"{self.names.get(name, name)}: started with {shown(started)}, now {shown(now)}"
        return f"{name}: started with {started or 'none installed'}, now {now or 'none installed'}"

    def differences(self, record: t.Mapping[str, t.Any]) -> list[str]:
        """How these settings differ from a build record's, in words: one line per difference.

        ``--min-valid-hours-per-day: started with 16, now 10``: each setting by its name in :attr:`names`, each value
        in plain words (:func:`shown`); the command, where another one started the build, and each package whose
        version differs (:meth:`difference_items`, :meth:`difference_line`). A setting left out of the fingerprint
        is left out here too.
        """
        return [self.difference_line(item) for item in self.difference_items(record)]


#: The kinds of :meth:`BuildSettings.difference_items`: another command, another setting, another package version.
DIFFERENT_COMMAND: str = "command"
DIFFERENT_SETTING: str = "setting"
DIFFERENT_SOFTWARE: str = "software"


__all__ = [
    "BuildSettings",
    "BuildSettingsMismatch",
    "DIFFERENT_COMMAND",
    "DIFFERENT_SETTING",
    "DIFFERENT_SOFTWARE",
    "FINGERPRINTED_PACKAGES",
    "PATHWAY_PACKAGES",
    "RECORDED_PACKAGES",
    "RENAMED_SETTINGS",
    "code_version",
    "fingerprint",
    "fingerprinted_packages",
    "git_provenance",
    "recorded_setting",
    "shown",
    "software_versions",
]
