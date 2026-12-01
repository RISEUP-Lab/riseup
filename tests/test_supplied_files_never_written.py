"""No module under ``riseup/`` writes a supplied file.

A dataset root's **supplied** files are the dataset owner's: the participants
file (``participants.tsv``, ``participants.csv`` or ``participants.parquet``),
its column dictionary ``participants.json``, and ``dataset_description.json``
("RISE UP's contract is a set of files on a dataset root").
RISE UP reads them and gates them; it
never writes, replaces, moves or deletes one. Code that curates a study's
participants file knows that study's conventions, so it lives outside
``riseup/``, in a study's own scripts, and is outside this sweep by design:
scripts and notebooks are not swept.

How the sweep decides, statically, so it covers code no test runs:

1. A **supplied path** is an expression that names one of those files: a string
   literal whose last path component is ``participants``,
   ``participants.<tsv|csv|parquet|json>`` or ``dataset_description.json``; an
   f-string whose literal parts spell one; a module- or class-level constant
   anywhere in ``riseup/`` holding such a value (``PARTICIPANTS_STEM``,
   ``DICTIONARY_FILENAME``, ``DESCRIPTION_NAME``, ...); a path built from one
   (``paths.join``, ``os.path.join``, ``Path(...)``, ``/``, ``+``,
   ``with_suffix``, ...); a local name bound to one; or a call to a ``riseup``
   function that returns one.
2. A **write** is a call that creates, replaces, moves or deletes the file at a
   path: pandas' ``to_*``, pyarrow's ``write_*``, ``open`` in a writing mode,
   ``Path.write_text``/``write_bytes``/``touch``/``unlink``,
   ``open_output_stream``, a copy (its destination), a move or rename (both
   ends), a removal, any function whose name starts with ``write`` or ``save``,
   and any ``riseup`` function that hands one of its own parameters to a write
   (found to a fixed point, so a private helper cannot hide one).
3. A write whose **target** is a supplied path is a violation.

One module is exempt (:data:`EXEMPT_MODULES`): the demo writer,
``riseup/demo/write.py``, which plays the dataset owner of a synthetic root and
writes into an empty folder only (held by a behavioural test).

Reading is never a write, so the readers and gates pass
(``tables/participants``, ``io/canonical``'s ``dataset_description.json``
readers, the dashboard's dataset report). And the target is what is checked,
never the data: a frame read from a participants file may be written elsewhere
(a label file built from its columns, ``riseup.run.labels``).
"""

from __future__ import annotations

import ast
import pathlib
import re
import textwrap

import pytest

import riseup

RISEUP_ROOT = pathlib.Path(riseup.__file__).parent
REPO_ROOT = RISEUP_ROOT.parent

SUPPLIED = "supplied"
_PLACEHOLDER = "\x00"

#: The last path component of a supplied file. ``participants`` alone is the
#: stem every format shares (``tables/participants.PARTICIPANTS_STEM``), and a
#: placeholder stands for an f-string's formatted extension.
_SUPPLIED_COMPONENT = re.compile(
    r"participants(?:\.(?:tsv|csv|parquet|json|\x00))?|dataset_description\.json"
)

#: Calls that build a path from their arguments (and receiver): a supplied
#: name in, a supplied path out.
PATH_BUILDERS = frozenset({
    "join", "Path", "PurePath", "PosixPath", "PurePosixPath", "WindowsPath", "fspath", "str",
    "joinpath", "with_suffix", "with_name", "with_stem", "resolve", "absolute", "expanduser",
    "as_posix", "format", "normpath", "abspath", "realpath",
})

#: Every argument (and the receiver) may be the target.
RECEIVER_OR_ARGUMENT_TARGET = frozenset({"write_text", "write_bytes", "touch", "unlink", "rmdir"})

#: Every argument may be the target; the receiver is the data (``frame.to_parquet(path)``).
ARGUMENT_TARGET = frozenset({
    "to_parquet", "to_csv", "to_json", "to_feather", "to_excel", "to_pickle", "to_hdf", "to_orc",
    "to_stata", "to_xml", "to_html", "to_latex", "to_markdown",
    "write_table", "write_csv", "write_feather", "write_to_dataset", "write_dataset",
    "open_output_stream", "open_append_stream",
    "remove", "remove_file", "remove_tree", "rmtree", "delete_file", "delete_dir", "delete_dir_contents",
    "savefig", "savez", "savez_compressed",
})

#: The destination is the target; the source is only read.
COPIES = frozenset({"copy", "copy2", "copyfile", "copytree", "copy_file"})

#: Both ends are targets: the source disappears, the destination is replaced.
MOVES = frozenset({"move", "rename", "replace"})

#: Modules whose ``open(path, mode)`` takes the path first.
_OPENER_MODULES = frozenset({"io", "builtins", "gzip", "bz2", "lzma", "codecs"})


def _names_supplied_file(text: str) -> bool:
    return bool(_SUPPLIED_COMPONENT.fullmatch(re.split(r"[/\\]", text)[-1]))


def _final_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[list[str], str | None]:
    a = node.args
    positional = [p.arg for p in (*a.posonlyargs, *a.args)]
    return positional + [p.arg for p in a.kwonlyargs], (a.vararg.arg if a.vararg else None)


class _Function:
    """A function's signature, and what it writes and returns, as the sweep learns them."""

    def __init__(self, node, *, is_method: bool) -> None:
        self.node = node
        self.params, self.vararg = _params(node)
        self.n_positional = len(node.args.posonlyargs) + len(node.args.args)
        self.is_method = is_method
        self.writes: set[str] = set()  # parameters it hands to a write
        self.returns: set[str] = set()  # SUPPLIED and/or "param:<name>"

    def bind(self, call: ast.Call, *, via_attribute: bool) -> list[tuple[str, ast.expr]]:
        """``(parameter, argument)`` pairs of a call to this function."""
        shift = 1 if (self.is_method and via_attribute) else 0
        pairs = []
        for i, arg in enumerate(call.args):
            if isinstance(arg, ast.Starred):
                arg = arg.value
            j = i + shift
            if j < self.n_positional:
                pairs.append((self.params[j], arg))
            elif self.vararg:
                pairs.append((self.vararg, arg))
        pairs += [(k.arg, k.value) for k in call.keywords if k.arg in self.params]
        return pairs


class Sweep:
    """The whole-package analysis: constants, then writers and path-returning functions to a fixed point."""

    def __init__(self, sources: dict[str, str]) -> None:
        self.trees = {name: ast.parse(source) for name, source in sources.items()}
        self.constants: set[str] = set()
        self.functions: dict[str, list[_Function]] = {}
        self.violations: list[tuple[str, int, str]] = []
        self.sources_seen: dict[str, int] = {}
        self._sources = sources
        for tree in self.trees.values():
            self._register(tree.body, in_class=False)
        self._fixed_point()

    # -- registration -------------------------------------------------------

    def _register(self, body, *, in_class: bool) -> None:
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                static = any(_final_name(d) == "staticmethod" for d in node.decorator_list)
                params, _ = _params(node)
                is_method = in_class and not static and bool(params) and params[0] in ("self", "cls")
                self.functions.setdefault(node.name, []).append(_Function(node, is_method=is_method))
                self._register(node.body, in_class=False)
            elif isinstance(node, ast.ClassDef):
                self._register(node.body, in_class=True)
            elif not isinstance(node, ast.Lambda):
                # a def under an if, a try or a with, at any depth
                self._register(list(ast.iter_child_nodes(node)), in_class=False)

    # -- taint ----------------------------------------------------------------

    def taint(self, e: ast.expr | None, env: dict[str, frozenset]) -> frozenset:
        if e is None:
            return frozenset()
        if isinstance(e, ast.Constant):
            return frozenset({SUPPLIED}) if isinstance(e.value, str) and _names_supplied_file(e.value) else frozenset()
        if isinstance(e, ast.JoinedStr):
            template = "".join(v.value if isinstance(v, ast.Constant) else _PLACEHOLDER for v in e.values)
            out = frozenset({SUPPLIED}) if _names_supplied_file(template) else frozenset()
            for v in e.values:
                if isinstance(v, ast.FormattedValue):
                    out |= self.taint(v.value, env)
            return out
        if isinstance(e, ast.Name):
            if e.id in env:
                return env[e.id]
            return frozenset({SUPPLIED}) if e.id in self.constants else frozenset()
        if isinstance(e, ast.Attribute):
            return frozenset({SUPPLIED}) if e.attr in self.constants else frozenset()
        if isinstance(e, ast.BinOp):
            return self.taint(e.left, env) | self.taint(e.right, env)
        if isinstance(e, ast.BoolOp):
            return frozenset().union(*(self.taint(v, env) for v in e.values))
        if isinstance(e, ast.IfExp):
            return self.taint(e.body, env) | self.taint(e.orelse, env)
        if isinstance(e, (ast.List, ast.Tuple, ast.Set)):
            return frozenset().union(*(self.taint(v, env) for v in e.elts))
        if isinstance(e, (ast.Starred, ast.Await, ast.Subscript)):
            return self.taint(e.value, env)
        if isinstance(e, ast.NamedExpr):
            return self.taint(e.value, env)
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            inner = dict(env)
            for generator in e.generators:
                self._bind(generator.target, self.taint(generator.iter, inner), inner)
            return self.taint(e.elt, inner)
        if isinstance(e, ast.Call):
            name = _final_name(e.func)
            out = frozenset()
            if name in PATH_BUILDERS:
                for arg in (*e.args, *(k.value for k in e.keywords)):
                    out |= self.taint(arg, env)
                if isinstance(e.func, ast.Attribute):
                    out |= self.taint(e.func.value, env)
            for function in self.functions.get(name, ()):
                if SUPPLIED in function.returns:
                    out |= {SUPPLIED}
                for param, arg in function.bind(e, via_attribute=isinstance(e.func, ast.Attribute)):
                    if f"param:{param}" in function.returns:
                        out |= self.taint(arg, env)
            return out
        return frozenset()

    @staticmethod
    def _bind(target: ast.expr, value: frozenset, env: dict[str, frozenset]) -> bool:
        changed = False
        names = [n.id for n in ast.walk(target) if isinstance(n, ast.Name)]
        for name in names:
            merged = env.get(name, frozenset()) | value
            if merged != env.get(name):
                env[name] = merged
                changed = True
        return changed

    # -- one scope ----------------------------------------------------------------

    @staticmethod
    def _scope(body) -> tuple[list[ast.AST], list[ast.AST]]:
        """The nodes of one scope, and the nested scopes it holds (analysed on their own)."""
        scopes = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
        nodes, nested = [], [node for node in body if isinstance(node, scopes)]
        stack = [node for node in body if not isinstance(node, scopes)]
        while stack:
            node = stack.pop()
            nodes.append(node)
            for child in ast.iter_child_nodes(node):
                if isinstance(child, scopes):
                    nested.append(child)
                else:
                    stack.append(child)
        return nodes, nested

    def _environment(self, nodes, env: dict[str, frozenset]) -> dict[str, frozenset]:
        env = dict(env)
        for _ in range(50):
            changed = False
            for node in nodes:
                if isinstance(node, ast.Assign):
                    value = self.taint(node.value, env)
                    for target in node.targets:
                        if isinstance(target, (ast.Name, ast.Tuple, ast.List, ast.Starred)):
                            changed |= self._bind(target, value, env)
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)) and node.value is not None:
                    if isinstance(node.target, ast.Name):
                        changed |= self._bind(node.target, self.taint(node.value, env), env)
                elif isinstance(node, (ast.For, ast.AsyncFor)):
                    changed |= self._bind(node.target, self.taint(node.iter, env), env)
                elif isinstance(node, ast.withitem) and node.optional_vars is not None:
                    changed |= self._bind(node.optional_vars, self.taint(node.context_expr, env), env)
                elif isinstance(node, ast.NamedExpr):
                    changed |= self._bind(node.target, self.taint(node.value, env), env)
            if not changed:
                return env
        return env

    def _targets(self, call: ast.Call) -> list[ast.expr]:
        """The expressions a call writes to, or ``[]`` when it is not a write."""
        name = _final_name(call.func)
        if name is None:
            return []
        receiver = call.func.value if isinstance(call.func, ast.Attribute) else None
        args = [a.value if isinstance(a, ast.Starred) else a for a in call.args]
        keywords = {k.arg: k.value for k in call.keywords if k.arg}
        if name == "open":
            if receiver is None or (isinstance(receiver, ast.Name) and receiver.id in _OPENER_MODULES):
                path, mode = (args[0] if args else keywords.get("file")), (args[1] if len(args) > 1 else keywords.get("mode"))
            elif args and isinstance(args[0], ast.Constant) and isinstance(args[0].value, str):
                path, mode = receiver, args[0]  # Path.open("w")
            else:
                path, mode = (args[0] if args else receiver), (args[1] if len(args) > 1 else keywords.get("mode"))
            if mode is None:
                return []
            if isinstance(mode, ast.Constant) and isinstance(mode.value, str) and not set("wax+") & set(mode.value):
                return []
            return [path]
        if name in RECEIVER_OR_ARGUMENT_TARGET:
            return [*( [receiver] if receiver is not None else []), *args, *keywords.values()]
        if name in ARGUMENT_TARGET or name.lstrip("_").startswith(("write", "save")):
            return [*args, *keywords.values()]
        if name in COPIES:
            destination = args[1] if len(args) > 1 else (keywords.get("dst") or keywords.get("dest")
                                                          or keywords.get("destination"))
            return [destination] if destination is not None else []
        if name in MOVES:
            if isinstance(receiver, ast.Name) and receiver.id in ("os", "shutil"):
                return [*args, *keywords.values()]
            if name == "move":
                return [*args, *keywords.values()]
            # Path.rename(target) / Path.replace(target): one positional argument. A bare string
            # is a pandas label (series.rename("participants")), never a path, and str.replace
            # takes two arguments.
            if len(args) == 1 and not call.keywords:
                ends = [receiver] if receiver is not None else []
                if not isinstance(args[0], ast.Constant):
                    ends.append(args[0])
                return ends
            return []
        return []

    def _analyse(self, module: str, body, env, *, function: _Function | None, collect: bool) -> bool:
        """One scope: its environment, its writes, its returns. Whether anything learned changed."""
        nodes, nested = self._scope(body)
        env = self._environment(nodes, env)
        changed = False
        for node in nodes:
            if collect and isinstance(node, (ast.Constant, ast.JoinedStr)) and self.taint(node, {}):
                self.sources_seen[module] = self.sources_seen.get(module, 0) + 1
            if isinstance(node, ast.Return) and function is not None:
                learned = {SUPPLIED} & self.taint(node.value, env) | {
                    t for t in self.taint(node.value, env) if t.startswith("param:")}
                if not learned <= function.returns:
                    function.returns |= learned
                    changed = True
            if not isinstance(node, ast.Call):
                continue
            hits: list[tuple[ast.expr, frozenset]] = [(t, self.taint(t, env)) for t in self._targets(node)]
            for callee in self.functions.get(_final_name(node.func), ()):
                for param, arg in callee.bind(node, via_attribute=isinstance(node.func, ast.Attribute)):
                    if param in callee.writes:
                        hits.append((arg, self.taint(arg, env)))
            for target, labels in hits:
                if collect and SUPPLIED in labels:
                    segment = ast.get_source_segment(self._sources[module], node) or ast.dump(node)
                    self.violations.append((module, node.lineno, " ".join(segment.split())[:160]))
                if function is not None:
                    written = {t.removeprefix("param:") for t in labels if t.startswith("param:")}
                    written &= set(function.params) | ({function.vararg} if function.vararg else set())
                    if not written <= function.writes:
                        function.writes |= written
                        changed = True
        for scope in nested:
            if isinstance(scope, ast.ClassDef):
                changed |= self._analyse(module, scope.body, env, function=None, collect=collect)
            elif isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = dict(env)
                record = next((f for f in self.functions.get(scope.name, ()) if f.node is scope), None)
                for param in [*_params(scope)[0], *([_params(scope)[1]] if _params(scope)[1] else [])]:
                    inner[param] = frozenset({f"param:{param}"})
                changed |= self._analyse(module, scope.body, inner, function=record, collect=collect)
        return changed

    def _constants(self) -> None:
        """Module- and class-level names holding a supplied name, to a fixed point (constants built from constants)."""
        for _ in range(20):
            before = set(self.constants)
            for tree in self.trees.values():
                scopes = [tree.body] + [n.body for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
                for body in scopes:
                    for node in body:
                        value = getattr(node, "value", None)
                        if isinstance(node, ast.Assign):
                            targets = node.targets
                        elif isinstance(node, ast.AnnAssign) and value is not None:
                            targets = [node.target]
                        else:
                            continue
                        if SUPPLIED in self.taint(value, {}):
                            for target in targets:
                                self.constants |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
            if self.constants == before:
                return

    def _fixed_point(self) -> None:
        self._constants()
        for _ in range(30):
            changed = False
            for module, tree in self.trees.items():
                changed |= self._analyse(module, tree.body, {}, function=None, collect=False)
            if not changed:
                break
        for module, tree in self.trees.items():
            self._analyse(module, tree.body, {}, function=None, collect=True)


def _package_sources() -> dict[str, str]:
    return {path.relative_to(REPO_ROOT).as_posix(): path.read_text(encoding="utf-8") for path in sorted(RISEUP_ROOT.rglob("*.py"))}


@pytest.fixture(scope="module")
def package_sweep() -> Sweep:
    return Sweep(_package_sources())


# --- the rule ---------------------------------------------------------------


def test_the_whole_package_is_swept():
    """Guard against the sweep passing over an empty glob."""
    assert len(_package_sources()) >= 100


#: The one module allowed to write supplied files, with its reason. Its condition (an empty folder only) is held
#: by a behavioural test below, since a static sweep cannot see it.
EXEMPT_MODULES: dict[str, str] = {
    "riseup/demo/write.py": "the demo writer plays the dataset owner of a synthetic root, and writes into an empty "
                            "folder only",
}


def test_no_module_under_riseup_writes_a_supplied_file(package_sweep):
    found = sorted({v for v in package_sweep.violations if v[0] not in EXEMPT_MODULES})
    assert not found, (
        "a module under riseup/ writes, replaces, moves or deletes a supplied file "
        "(participants.{tsv,csv,parquet}, participants.json, dataset_description.json):\n  "
        + "\n  ".join(f"{module}:{line}: {code}" for module, line, code in found)
        + "\nThese files are the dataset owner's: RISE UP reads and gates them, never writes them. Code that "
        "builds one for a study belongs in scripts/<cohort>/, outside riseup/."
    )


def test_the_exemption_is_narrow_and_still_needed(package_sweep):
    """The exempt module does write supplied files (so the exemption is not stale), and nothing else is exempt."""
    exempt = {module for module, _, _ in package_sweep.violations if module in EXEMPT_MODULES}
    assert exempt == set(EXEMPT_MODULES)


def test_the_demo_writer_writes_into_an_empty_folder_only(tmp_path):
    """The exemption's condition: a folder holding one file of the owner's is refused before anything is written."""
    import pandas as pd

    from riseup.demo import write
    from riseup.demo.root import DemoRoot

    owners = "participant_id\nmine\n"
    (tmp_path / "participants.tsv").write_text(owners, encoding="utf-8", newline="\n")
    demo = DemoRoot(kind="longitudinal", seed=0, description={}, participants=pd.DataFrame(), dictionary={},
                    settings={}, sourcedata=lambda: iter(()))
    with pytest.raises(write.FolderNotEmpty):
        write.write_root(tmp_path, demo, command="test")
    assert (tmp_path / "participants.tsv").read_text(encoding="utf-8") == owners
    assert sorted(p.name for p in tmp_path.iterdir()) == ["participants.tsv"]


def test_the_sweep_sees_the_supplied_names_where_they_are_read(package_sweep):
    """The sources are found in real code, so a clean result is not a blind one.

    ``tables/participants`` is the participants file's gate and reader;
    ``io/canonical`` reads ``dataset_description.json``.
    """
    for module in ("riseup/preprocessing/tables/participants.py", "riseup/preprocessing/io/canonical.py"):
        assert package_sweep.sources_seen.get(module, 0) >= 1, module
    assert {"PARTICIPANTS_STEM", "DICTIONARY_FILENAME", "DESCRIPTION_NAME"} <= package_sweep.constants


# --- the sweep itself, on snippets --------------------------------------------


#: Stand-ins for the package's own constants, which the snippets below name as the package does
#: (``test_the_sweep_sees_the_supplied_names_where_they_are_read`` checks the real ones are found).
_CONTEXT = {
    "participants.py": "PARTICIPANTS_STEM = 'participants'\nDICTIONARY_FILENAME = f'{PARTICIPANTS_STEM}.json'\n",
    "canonical.py": "DESCRIPTION_NAME = 'dataset_description.json'\n",
}


def _violations(source: str, **more: str) -> list[tuple[str, int, str]]:
    sources = {**_CONTEXT, "snippet.py": textwrap.dedent(source), **{k: textwrap.dedent(v) for k, v in more.items()}}
    return Sweep(sources).violations


@pytest.mark.parametrize("source", [
    # pandas and pyarrow, the path built every usual way
    "def f(root, frame):\n    frame.to_parquet(root / 'participants.parquet')",
    "def f(root, frame):\n    frame.to_csv(os.path.join(root, 'participants.tsv'), sep='\\t')",
    "def f(root, frame, fmt):\n    frame.to_parquet(paths.join(root, f'participants.{fmt}'))",
    "def f(root, table):\n    pq.write_table(table, str(root) + '/participants.parquet')",
    # a constant, here or in another module, and a constant built from a constant
    "STEM = 'participants'\ndef f(root, frame, ext):\n    frame.to_csv(paths.join(root, f'{STEM}.{ext}'))",
    "def f(root, frame):\n    frame.to_parquet(root / f'{participants.PARTICIPANTS_STEM}.parquet')",
    "NAME = 'dataset_description.json'\ndef f(root, text):\n    (root / NAME).write_text(text)",
    "def f(root, text):\n    paths.write_text(paths.join(root, canonical.DESCRIPTION_NAME), text, None)",
    "def f(root, data, fs):\n    paths.write_bytes(paths.join(root, participants_table.DICTIONARY_FILENAME), data, fs)",
    # open in a writing mode, json.dump through it, an output stream
    "def f(root, d):\n    with open(root / 'participants.json', 'w') as fh:\n        json.dump(d, fh)",
    "def f(root):\n    with (root / 'dataset_description.json').open('a') as fh:\n        fh.write('x')",
    "def f(root, fs):\n    with fs.open_output_stream(f'{root}/participants.parquet') as out:\n        pass",
    # a local name, a loop, a branch
    "def f(root, frame):\n    target = root / 'participants.csv'\n    frame.to_csv(target)",
    "def f(root, frame):\n    for name in ('participants.csv', 'participants.tsv'):\n        frame.to_csv(root / name)",
    "def f(root, frame, x):\n    p = root / ('participants.csv' if x else 'participants.tsv')\n    frame.to_csv(p)",
    # replacing, moving onto, removing, copying onto
    "def f(root, tmp):\n    tmp.replace(root / 'participants.parquet')",
    "def f(root):\n    os.remove(os.path.join(root, 'dataset_description.json'))",
    "def f(root, fs):\n    paths.remove_file(paths.join(root, 'participants.json'), fs)",
    "def f(root, src):\n    shutil.copy(src, root / 'participants.parquet')",
    "def f(root, dst):\n    shutil.move(root / 'participants.parquet', dst)",
    "def f(root):\n    (root / 'participants.tsv').unlink()",
    # a helper that hides the write, and a function that returns the path
    "def _dump(path, d):\n    with open(path, 'w') as fh:\n        json.dump(d, fh)\n"
    "def f(root, d):\n    _dump(root / 'participants.json', d)",
    "def _persist(where, frame):\n    frame.to_parquet(where)\n"
    "def _relay(target, frame):\n    _persist(target, frame)\n"
    "def f(root, frame):\n    _relay(root / 'participants.parquet', frame)",
    "def where(root):\n    return root / 'participants.parquet'\n"
    "def f(root, frame):\n    frame.to_parquet(where(root))",
    "class Store:\n    def __init__(self, root):\n        self.root = root\n"
    "    def save_participants(self, frame):\n        frame.to_parquet(self.root / 'participants.parquet')",
])
def test_the_sweep_flags_every_form_of_a_write(source):
    assert _violations(source), source


def test_the_sweep_follows_a_writer_and_a_constant_across_modules():
    helper = "PARTICIPANTS_FILE = 'participants.parquet'\ndef persist(path, frame):\n    frame.to_parquet(path)\n"
    caller = "def f(root, frame):\n    helpers.persist(root / helpers.PARTICIPANTS_FILE, frame)\n"
    assert _violations(caller, **{"helpers.py": helper})


@pytest.mark.parametrize("source", [
    # reading, and gating what was read
    "def f(root):\n    return pd.read_parquet(root / 'participants.parquet')",
    "def f(root, fs):\n    return json.loads(paths.read_text(paths.join(root, 'dataset_description.json'), fs))",
    "def f(root):\n    with open(root / 'participants.json') as fh:\n        return json.load(fh)",
    "def f(root):\n    with open(root / 'participants.json', 'r', encoding='utf-8') as fh:\n        return fh.read()",
    "def f(root, fs):\n    return paths.exists(paths.join(root, 'participants.tsv'), fs)",
    # what was read, written elsewhere: the target is checked, never the data
    "def f(root, out):\n    frame = pd.read_parquet(root / 'participants.parquet')\n    frame.to_parquet(out / 'labels' / 'x.parquet')",
    "def f(root):\n    rows = read_participants(root / 'participants.csv')\n    write_label_file(root, 'status', rows, mode='session')",
    # a copy *from* a supplied file is a read
    "def f(root, backup):\n    shutil.copy(root / 'participants.parquet', backup / 'participants.pre.parquet')",
    # messages, labels and other strings that merely mention the files
    "def f(log):\n    log.write('no participants.json here')",
    "def f(series):\n    return series.rename('participants')",
    "def f(text):\n    return text.replace('participants.tsv', 'participants.csv')",
    "def f(root, frame):\n    frame.to_parquet(root / 'wearables' / 'epochs' / 'epoch_60s.parquet')",
    "def f(root, frame, name):\n    frame.to_parquet(root / 'labels' / f'{name}.parquet')",
])
def test_the_sweep_lets_reads_and_unrelated_writes_pass(source):
    assert not _violations(source), source
