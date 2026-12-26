"""Check an installed ``riseup``: every module imports, every runner and the dashboard answer ``--help``, and the
dashboard's page is drawn.

Run it with the interpreter of the environment to check, from outside the repository, so that
``riseup`` is the installed one::

    python -I scripts/check_install.py --installed     # a wheel installed with some extras
    python -I scripts/check_install.py --strict        # a development environment, every extra

A module whose import, or a runner whose ``--help``, fails for want of a third-party package (an
extra not installed here) is reported and skipped; with ``--strict`` it fails. Anything else fails:
a ``riseup`` module missing from the installation, an exception at import, a runner whose
``--help`` does not exit 0, a dashboard command that does not answer.

The page is drawn wherever Streamlit is installed, and there a missing package fails too: the dashboard
starts with the ``dashboard`` extra alone, whatever its analyses need besides.

Exit status: 0 when everything passed or was skipped, 1 otherwise.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
import re
import subprocess
import sys
import sysconfig
from importlib import metadata
from pathlib import Path

#: Modules that are programs rather than libraries: importing one runs it.
NOT_IMPORTED = {
    "riseup.dashboard.app": "the Streamlit page, run by `streamlit run`",
}
#: Draws the dashboard's page once, as a browser opening it does, and exits 1 with what the page raised.
PAGE = """
import importlib.util, pathlib, sys
from streamlit.testing.v1 import AppTest
app = pathlib.Path(importlib.util.find_spec("riseup.dashboard").origin).with_name("app.py")
page = AppTest.from_file(str(app), default_timeout=300).run()
sys.exit("".join(f"{e.message}\\n" for e in page.exception) or (0 if page.tabs else "the page has no tabs"))
"""
MISSING = re.compile(r"ModuleNotFoundError: No module named '([^']+)'")


def module_names(package: Path) -> list[str]:
    """Every module of the package at ``package``, as a dotted name, sorted."""
    names = []
    for path in sorted(package.rglob("*.py")):
        parts = list(path.relative_to(package.parent).with_suffix("").parts)
        if parts[-1] == "__main__":
            continue
        if parts[-1] == "__init__":
            parts = parts[:-1]
        names.append(".".join(parts))
    return names


def third_party(name: str | None) -> bool:
    """Whether a missing module is another distribution's (an extra), not part of riseup."""
    return bool(name) and name.split(".")[0] != "riseup"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--strict", action="store_true", help="a missing third-party package fails too")
    parser.add_argument("--installed", action="store_true",
                        help="refuse a riseup imported from a source tree rather than installed")
    args = parser.parse_args(argv)

    try:  # on macOS torch must load before skdh (riseup.models.openmp), where torch is installed
        from riseup.models import openmp

        openmp.load_torch_first()
    except ImportError:
        pass
    import riseup

    package = Path(riseup.__file__).resolve().parent
    try:
        version = metadata.version("riseup")
    except metadata.PackageNotFoundError:
        version = "(no distribution installed)"
    print(f"riseup {version} from {package}")
    failed, skipped = [], []
    if args.installed and Path(sysconfig.get_paths()["purelib"]).resolve() not in package.parents:
        failed.append(f"riseup is imported from {package}, not from this environment's site-packages")

    for name in module_names(package):
        if name in NOT_IMPORTED:
            continue
        try:
            importlib.import_module(name)
        except ModuleNotFoundError as error:
            (skipped if third_party(error.name) and not args.strict else failed).append(
                f"import {name}: {type(error).__name__}: {error}")
        except BaseException as error:  # noqa: BLE001 -- report every failure, then exit 1
            failed.append(f"import {name}: {type(error).__name__}: {error}")

    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    runners = [path.stem for path in sorted((package / "run").glob("*.py")) if not path.stem.startswith("_")]
    commands = [[sys.executable, "-I", "-m", f"riseup.run.{name}", "--help"] for name in runners]
    scripts = Path(sysconfig.get_paths()["scripts"])
    dashboard = next((p for p in (scripts / "riseup-dashboard", scripts / "riseup-dashboard.exe") if p.exists()), None)
    if dashboard is None:
        failed.append(f"no riseup-dashboard command in {scripts}")
    else:
        commands.append([str(dashboard), "--help"])
    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=environment,
                                check=False)
        label = " ".join(Path(command[0]).name if i == 0 else part for i, part in enumerate(command))
        if result.returncode == 0:
            continue
        missing = MISSING.search(result.stderr)
        if missing and third_party(missing.group(1)) and not args.strict:
            skipped.append(f"{label}: needs {missing.group(1)}")
        else:
            failed.append(f"{label}: exit {result.returncode}\n{result.stderr.strip()[-2000:]}")

    if importlib.util.find_spec("streamlit") is None:
        (failed if args.strict else skipped).append("the dashboard's page: needs streamlit")
    else:
        page = subprocess.run([sys.executable, "-I", "-c", PAGE], capture_output=True, text=True, encoding="utf-8",
                              env=environment, check=False)
        if page.returncode != 0:
            failed.append(f"the dashboard's page: exit {page.returncode}\n{page.stderr.strip()[-2000:]}")

    for line in skipped:
        print(f"skipped (an extra not installed): {line}")
    for line in failed:
        print(f"FAILED: {line}")
    print(f"{len(module_names(package))} modules, {len(commands)} commands: "
          f"{len(failed)} failed, {len(skipped)} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
