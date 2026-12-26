"""``riseup-dashboard`` -- launch the app on loopback and open a browser.

Matches the runner convention the cohort scripts use --
``build_parser`` / ``run(args) -> int`` / ``main(argv=None) -> int`` -- so the
one function serves this console script and ``python -m riseup.dashboard``.

Streamlit is imported **inside** ``run``, not at module level, so that a user
who installed plain ``riseup`` gets a sentence telling them which extra they
need rather than an import traceback from a console script they were told to
run.
"""

from __future__ import annotations

import argparse
import pathlib
import socket
import sys
import warnings

#: Set as *flag* options rather than written to a config file, which is what
#: makes them beat a stale ``~/.streamlit/config.toml``. See
#: ``guards.flag_options`` for what that is and is not worth.
APP_SCRIPT: str = "app.py"

#: Streamlit's own default port, where the search for a free one starts when
#: ``--port`` is not given; and how many ports it tries, as Streamlit does.
FIRST_PORT: int = 8501
PORTS_TRIED: int = 100


def free_port(first: int = FIRST_PORT, tries: int = PORTS_TRIED) -> int:
    """The first port from ``first`` that nothing listens on at loopback.

    Chosen here rather than left to Streamlit, which also moves up from its
    default when that port is taken, so that the address printed
    (:func:`address_line`) is the one the server takes. Off Windows the probe
    sets ``SO_REUSEADDR``, as the server does, so that a port the previous run
    left waiting to close is taken again rather than skipped; on Windows that
    option would let it bind a port another program is listening on.
    """
    from riseup.dashboard import guards

    for port in range(first, first + tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if sys.platform != "win32":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                probe.bind((guards.LOOPBACK_ADDRESS, port))
            except OSError:
                continue
            return port
    raise OSError(f"no free port on {guards.LOOPBACK_ADDRESS} from {first} to {first + tries - 1}")


def address_line(port: int) -> str:
    """The line ``riseup-dashboard`` prints as the server starts: where the app is.

    Printed by RISE UP because the flag options withhold Streamlit's own
    start-up messages (``logger.hideWelcomeMessage``, ``guards.flag_options``).
    """
    from riseup.dashboard import guards

    return f"RISE UP is running at http://{guards.LOOPBACK_ADDRESS}:{port}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="riseup-dashboard",
        description=(
            "Launch the RISE UP dashboard. It binds 127.0.0.1 only: the app is "
            "always local to the machine it runs on, and on a cloud "
            "virtual machine it is reached through that platform's own port "
            "forwarding, exactly as a notebook server is."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Port on loopback. Default: the first free port from {FIRST_PORT}.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help=(
            "Do not open a browser. The right flag on a remote VM, where there "
            "is no browser to open."
        ),
    )
    parser.add_argument(
        "--print-command",
        action="store_true",
        help=(
            "Print the equivalent `python -m streamlit run` command and exit, "
            "without starting anything."
        ),
    )
    return parser


def app_script_path() -> pathlib.Path:
    """Absolute path of the script Streamlit runs."""
    return (pathlib.Path(__file__).parent / APP_SCRIPT).resolve()


def command_words(options: dict) -> list[str]:
    """The words of the equivalent ``python -m streamlit run`` command, unquoted: what ``--print-command`` joins.

    Streamlit as a module of this interpreter (``processes.python_word``): ``uv
    tool install`` puts only ``riseup-dashboard`` on ``PATH``, not
    ``streamlit``. Each of ``options`` is one word, ``--key=value``.
    """
    from riseup.preprocessing.io import processes

    return [processes.python_word(), "-m", "streamlit", "run", str(app_script_path()),
            *(f"--{key}={value}" for key, value in options.items())]


def run(args: argparse.Namespace) -> int:
    try:
        from streamlit.web import bootstrap
    except ModuleNotFoundError:
        print(
            "the dashboard needs Streamlit, which is not installed.\n"
            "  install it with:  pip install 'riseup[dashboard,models]'\n"
            "riseup itself does not depend on it, so that reading a table costs "
            "nobody a web framework."
        )
        return 1

    # Imported here rather than at module scope for the same reason streamlit
    # is: both import streamlit, and a user without the extra must get the
    # sentence above instead of a traceback.
    from riseup.dashboard import guards
    from riseup.dashboard import style

    script = app_script_path()
    if not script.is_file():
        print(f"the app script is missing from the installed package: {script}")
        return 1

    # The guards first and the theme second, because they answer different
    # questions and only the first is a rule: where the server listens is not
    # negotiable, what the page looks like is merely ours to choose. Both are
    # passed as flags so a stale `~/.streamlit/config.toml` decides neither.
    options = guards.flag_options(port=args.port, headless=args.headless)
    options.update(style.theme_options())

    if args.print_command:
        # Quoted, because this line is a promise: a value with a space in it
        # (`theme.font=sans serif`) splits into two words otherwise, and the
        # second is read as the script to run. A command that cannot be pasted
        # is worse than no command, since it is offered for a methods section.
        # Quoted as every command the app shows is (`processes.join_for_shell`):
        # for sh on macOS and Linux, for PowerShell on Windows (not cmd.exe).
        from riseup.preprocessing.io import processes

        print(processes.join_for_shell(command_words(options)))
        return 0

    # The port is fixed before the server starts, so that the address printed
    # is the one it takes; the printed command above leaves it to Streamlit.
    if args.port is None:
        options["server.port"] = free_port()
    print(address_line(options["server.port"]), flush=True)

    # The app's own work warns in this process (its unit building, through the cache), and the terminal it was
    # started from shows it: each warning is one plain line there, as a runner prints its own
    # (`riseup.run._entry.plain_warning`). Which warnings are shown, and how often, is unchanged; put back after,
    # so a caller that starts the app in-process keeps its own.
    from riseup.run import _entry

    formatwarning = warnings.formatwarning
    warnings.formatwarning = _entry.plain_warning
    try:
        # Flag options must be loaded before `run`, or the config file wins.
        bootstrap.load_config_options(flag_options=options)
        bootstrap.run(str(script), False, [], options)
    finally:
        warnings.formatwarning = formatwarning
    return 0


def main(argv: list[str] | None = None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
