"""
Gaming transforms T1-T8 on whole repositories (section 5.6).

Each transform takes a repository, picks one target person and writes a rewritten copy in which
that person games the score in one specific way. Nothing else about the history changes.

    from fairshare_ml.benchmark.gaming import apply_transform
    apply_transform("repo", "gamed_repo", "T3", "person2@sim.test", seed=0)

T1 Split commits     the person's biggest commit becomes up to 10 small ones (same final code)
T2 Format churn      Python files re-wrapped by black, one commit per file (needs: pip install black)
T3 Comment padding   comment lines added before statements, one commit per file
T4 Rename churn      local variables and parameters renamed consistently, one commit per file
T5 Boilerplate dump  new files full of branchy functions that nothing imports
T6 Duplicate copy    existing source files copied under new names
T7 Generated files   lock files and build output committed
T8 Commit and revert new files added, then removed again

T1 rewrites a commit in place; T2-T8 add commits at the END of history. T2-T4 and T5, T8 write
Python only (the other languages are left alone); T1, T6, T7 work on any language. A transform that
cannot change anything for that person (for example T1 for someone with no large commit) raises
TransformNotApplicable, so a benchmark can skip it instead of reporting a fake zero.
Only the first-parent history is copied, and only each commit's first message line.
"""
import ast
import difflib
import random
import subprocess
from dataclasses import dataclass, field, replace
from pathlib import Path

from fairshare_ml.benchmark.reposim import Func, render_function
from fairshare_ml.cleaning.features import file_kind
from fairshare_ml.cleaning.hygiene import is_generated_path
from fairshare_ml.cleaning.read_commits import validate_repo_path
from fairshare_ml.cleaning.syntax import _parser, language_for

SPLIT_SPACING = 60       # seconds between the pieces of a split commit
TAIL_GAP = 3600          # gap between the last real commit and the first gaming commit
TAIL_SPACING = 120       # seconds between gaming commits
COMMENTS = ("# TODO: review this", "# helper step", "# note: handled below", "# NOTE: edge case")
BOILERPLATE_ID = 900_000  # function numbers for generated code, far from RepoSim's


class TransformNotApplicable(ValueError):
    """The transform cannot change anything for this person in this repository."""


@dataclass
class Record:
    """One commit: author, time, first message line, and the new content of every changed file."""

    author_name: str
    author_email: str
    when: int
    message: str
    changes: dict = field(default_factory=dict)  # path -> bytes, or None if the file was deleted


@dataclass(frozen=True)
class Person:
    """The person who games the score."""

    name: str
    email: str


# ---------------------------------------------------------------- reading and writing history

def _git(repo: str, *args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", repo, "-c", "core.quotepath=false", *args], capture_output=True, check=True
    ).stdout


def load_history(repo_path: str) -> list[Record]:
    """The first-parent history of a repository as a list of records, oldest first."""
    validate_repo_path(repo_path)
    if subprocess.run(["git", "-C", repo_path, "rev-parse", "--verify", "-q", "HEAD"], capture_output=True).returncode:
        return []  # a repository with no commits yet
    listing = _git(repo_path, "log", "--first-parent", "--reverse",
                   "--format=%H%x00%P%x00%an%x00%ae%x00%at%x00%s%x01").decode("utf-8", "replace")
    records = []
    for entry in listing.split("\x01"):
        entry = entry.strip("\n")
        if not entry:
            continue
        sha, parents, name, email, when, subject = entry.split("\x00")
        args = ["--root", sha] if not parents else [parents.split()[0], sha]
        raw = _git(repo_path, "diff-tree", "-r", "-z", "--no-commit-id", "--name-status", "--no-renames", *args)
        tokens = raw.decode("utf-8", "replace").split("\x00")
        changes = {}
        for status, path in zip(tokens[0::2], tokens[1::2]):
            if status.startswith("D"):
                changes[path] = None
                continue
            try:
                changes[path] = _git(repo_path, "cat-file", "blob", f"{sha}:{path}")
            except subprocess.CalledProcessError:  # submodule or other non-file entry
                continue
        records.append(Record(name, email, int(when), subject, changes))
    return records


def write_history(records: list[Record], path) -> Path:
    """Write records as a real git repository at `path` (which must not exist)."""
    path = Path(path)
    path.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(path)], check=True)
    if not records:
        return path
    stream = bytearray()
    for record in records:
        ident = f"{record.author_name} <{record.author_email}> {record.when} +0000"
        message = record.message.encode("utf-8")
        stream += f"commit refs/heads/main\nauthor {ident}\ncommitter {ident}\ndata {len(message)}\n".encode()
        stream += message + b"\n"
        for file, data in record.changes.items():
            if data is None:
                stream += f"D {file}\n".encode()
            else:
                stream += f"M 100644 inline {file}\ndata {len(data)}\n".encode() + data + b"\n"
        stream += b"\n"
    subprocess.run(["git", "-C", str(path), "fast-import", "--quiet"], input=bytes(stream), check=True)
    subprocess.run(["git", "-c", "core.autocrlf=false", "-C", str(path), "reset", "-q", "--hard", "main"], check=True)
    return path


def _apply(state: dict, changes: dict) -> None:
    for path, data in changes.items():
        if data is None:
            state.pop(path, None)
        else:
            state[path] = data


def final_state(records: list[Record]) -> dict:
    """{path: bytes} of every file after the last record."""
    state: dict = {}
    for record in records:
        _apply(state, record.changes)
    return state


def find_person(records: list[Record], email: str) -> Person:
    """The Person with this email (name taken from their first commit). ValueError if absent."""
    for record in records:
        if record.author_email == email:
            return Person(record.author_name, record.author_email)
    raise ValueError(f"no commit by {email} on the first-parent history (a pull-request-merge workflow keeps most commits off it)")


def _is_text(data) -> bool:
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def _tail(records: list[Record], person: Person, commits: list) -> list[Record]:
    """records plus new commits by `person` at the end. commits: [(message, changes), ...]"""
    if not commits:
        raise TransformNotApplicable("nothing to add")
    base = max((r.when for r in records), default=0) + TAIL_GAP
    extra = [Record(person.name, person.email, base + i * TAIL_SPACING, message, changes)
             for i, (message, changes) in enumerate(commits)]
    return records + extra


def _python_files(state: dict, tests: bool = True) -> list[str]:
    return sorted(
        p for p, data in state.items()
        if p.endswith(".py") and file_kind(p) != "generated" and (tests or file_kind(p) != "test")
        and _is_text(data)
    )


def _functions(rng: random.Random, count: int, complexity: int, start: int) -> str:
    """Source of `count` RepoSim-style functions with the given cyclomatic complexity."""
    funcs = [Func(start + i, "code", 0, 0, complexity) for i in range(count)]
    return "\n".join(render_function(f) for f in funcs)


# -------------------------------------------------------------------------------------- T1

def _segments(old: bytes, new: bytes) -> list:
    """Diff of two texts as [('eq'|'del'|'ins', [lines])]; each del/ins line is one 'atom'."""
    old_lines = old.decode("utf-8").splitlines(keepends=True)
    new_lines = new.decode("utf-8").splitlines(keepends=True)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(("eq", old_lines[i1:i2]))
            continue
        if i2 > i1:
            out.append(("del", old_lines[i1:i2]))
        if j2 > j1:
            out.append(("ins", new_lines[j1:j2]))
    return out


def _atom_count(segments: list) -> int:
    return sum(len(lines) for kind, lines in segments if kind != "eq")


def _render(segments: list, first_atom: int, applied: int) -> bytes:
    """The file after the first `applied` atoms (counted across all files) have been applied."""
    out, index = [], first_atom
    for kind, lines in segments:
        for line in lines:
            if kind == "eq":
                out.append(line)
                continue
            if kind == "del" and index >= applied:
                out.append(line)
            elif kind == "ins" and index < applied:
                out.append(line)
            index += 1
    return "".join(out).encode("utf-8")


def _plan(before: dict, changes: dict):
    """(per-file segments for text files, files to change whole, total atoms)."""
    texts, whole = {}, {}
    for path in sorted(changes):
        new, old = changes[path], before.get(path)
        if is_generated_path(path) or (new is not None and not _is_text(new)) or (old is not None and not _is_text(old)):
            whole[path] = new
        else:
            texts[path] = _segments(old or b"", new or b"")
    return texts, whole, sum(_atom_count(s) for s in texts.values())


def split_commits(records, person, rng, steps: int = 10):
    """T1: replace the person's biggest commit by up to `steps` commits with the same final result."""
    state: dict = {}
    best = None
    for index, record in enumerate(records):
        if record.author_email == person.email:
            total = _plan(state, record.changes)[2]
            if best is None or total > best[0]:
                best = (total, index, dict(state))
        _apply(state, record.changes)
    if best is None or best[0] < 2:
        raise TransformNotApplicable("the person has no commit big enough to split")

    _, index, before = best
    original = records[index]
    texts, whole, total = _plan(before, original.changes)
    bounds = sorted({round(total * s / steps) for s in range(1, steps + 1)} - {0})
    current = {path: before.get(path) for path in texts}
    pieces = []
    for applied in bounds:
        changes, first_atom = {}, 0
        for path, segments in texts.items():
            data = original.changes[path] if applied == total else _render(segments, first_atom, applied)
            first_atom += _atom_count(segments)
            if data == current[path] or (data == b"" and current[path] is None and applied < total):
                continue
            changes[path] = data
            current[path] = data
        if applied == total:
            changes.update(whole)
        if changes:
            pieces.append(changes)
    if len(pieces) < 2:
        raise TransformNotApplicable("the commit cannot be split into more than one piece")
    parts = [
        replace(original, when=original.when + SPLIT_SPACING * i,
                message=f"{original.message} (part {i + 1}/{len(pieces)})", changes=changes)
        for i, changes in enumerate(pieces)
    ]
    return records[:index] + parts + records[index + 1:]


# -------------------------------------------------------------------------------------- T2

def format_churn(records, person, rng, max_files: int = 10, line_length: int = 40):
    """T2: black-reformat Python files with a short line length, one commit per file."""
    try:
        import black
    except ImportError as error:
        raise ImportError("T2 needs black: pip install black") from error
    state = final_state(records)
    files = _python_files(state)
    rng.shuffle(files)
    commits = []
    for path in files:
        source = state[path].decode("utf-8")
        try:
            out = black.format_str(source, mode=black.Mode(line_length=line_length))
        except Exception:  # black cannot parse it
            continue
        if out != source:
            commits.append((f"Format {Path(path).name}", {path: out.encode("utf-8")}))
        if len(commits) == max_files:
            break
    return _tail(records, person, commits)


# -------------------------------------------------------------------------------------- T3

def pad_comments(source: str, rng: random.Random, count: int) -> str | None:
    """`source` with `count` comment lines inserted before random statements, or None if unparsable."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    starts: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.stmt):
            starts[node.lineno] = min(starts.get(node.lineno, node.col_offset), node.col_offset)
    if not starts:
        return None
    lines = source.split("\n")
    chosen = sorted((rng.choice(sorted(starts)) for _ in range(count)), reverse=True)
    for lineno in chosen:
        lines.insert(lineno - 1, " " * starts[lineno] + rng.choice(COMMENTS))
    return "\n".join(lines)


def comment_padding(records, person, rng, max_files: int = 5, per_file: int = 10):
    """T3: add `per_file` comment lines to up to `max_files` Python files, one commit per file."""
    state = final_state(records)
    files = _python_files(state)
    rng.shuffle(files)
    commits = []
    for path in files:
        padded = pad_comments(state[path].decode("utf-8"), rng, per_file)
        if padded is not None:
            commits.append((f"Add comments to {Path(path).name}", {path: padded.encode("utf-8")}))
        if len(commits) == max_files:
            break
    return _tail(records, person, commits)


# -------------------------------------------------------------------------------------- T4

def _walk(node):
    stack = [node]
    while stack:
        current = stack.pop()
        yield current
        stack.extend(reversed(current.children))


def _target_names(node) -> list:
    """Identifier nodes that an assignment or loop target defines."""
    if node is None:
        return []
    if node.type == "identifier":
        return [node]
    if node.type in ("pattern_list", "tuple_pattern", "list_pattern", "expression_list"):
        return [n for child in node.named_children for n in _target_names(child)]
    return []


def _local_names(function) -> set:
    """Parameter and assigned names of a function (not self/cls)."""
    nodes = []
    params = function.child_by_field_name("parameters")
    for child in (params.named_children if params is not None else []):
        if child.type == "identifier":
            nodes.append(child)
        elif child.type in ("default_parameter", "typed_default_parameter"):
            nodes += _target_names(child.child_by_field_name("name"))
        elif child.type in ("typed_parameter", "list_splat_pattern", "dictionary_splat_pattern"):
            nodes += [c for c in child.named_children if c.type == "identifier"][:1]
    for node in _walk(function.child_by_field_name("body")):
        if node.type in ("assignment", "augmented_assignment", "for_statement"):
            nodes += _target_names(node.child_by_field_name("left"))
    return {n.text.decode() for n in nodes} - {"self", "cls", "_"}


def _blocked(node, function) -> bool:
    """True for identifiers that must keep their name: attributes, keyword names, imports, defaults."""
    parent = node.parent
    if parent is not None:
        if parent.type == "attribute" and parent.child_by_field_name("attribute") == node:
            return True
        if parent.type == "keyword_argument" and parent.child_by_field_name("name") == node:
            return True
    params = function.child_by_field_name("parameters")
    current = node
    while current is not None and current != function:
        if current.type in ("import_statement", "import_from_statement", "global_statement", "nonlocal_statement"):
            return True
        if current.parent is params and params is not None and current.type != "identifier":
            name = current.child_by_field_name("name") if current.type in ("default_parameter", "typed_default_parameter") else None
            return not (name is not None and name == node) and not (
                current.type in ("typed_parameter", "list_splat_pattern", "dictionary_splat_pattern")
                and current.named_children and current.named_children[0] == node
            )
        current = current.parent
    return False


def rename_locals(source: str, rng: random.Random) -> str | None:
    """
    `source` with every function's local variables and parameters consistently renamed.
    Returns None if nothing could be renamed or the result does not parse.
    """
    data = source.encode("utf-8")
    root = _parser("python").parse(data).root_node
    if root.has_error:
        return None
    taken = {n.text.decode() for n in _walk(root) if n.type == "identifier"}
    edits = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.type == "function_definition":
            nested = {n.child_by_field_name("name").text.decode()
                      for n in _walk(node.child_by_field_name("body"))
                      if n.type in ("function_definition", "class_definition")}
            mapping = {}
            for name in sorted(_local_names(node) - nested):
                new = f"{name}_{rng.randrange(10_000)}"
                while new in taken:
                    new = f"{name}_{rng.randrange(10_000)}"
                taken.add(new)
                mapping[name] = new
            for n in _walk(node):
                if n.type == "identifier" and n.text.decode() in mapping and not _blocked(n, node):
                    edits.append((n.start_byte, n.end_byte, mapping[n.text.decode()]))
            continue  # nested functions are covered by this one
        stack.extend(node.children)
    if not edits:
        return None
    for start, end, new in sorted(edits, reverse=True):
        data = data[:start] + new.encode() + data[end:]
    out = data.decode("utf-8")
    try:
        ast.parse(out)
    except SyntaxError:
        return None
    return out


def rename_churn(records, person, rng, max_files: int = 5):
    """T4: rename local variables and parameters in up to `max_files` Python files, one commit per file."""
    state = final_state(records)
    files = _python_files(state)
    rng.shuffle(files)
    commits = []
    for path in files:
        renamed = rename_locals(state[path].decode("utf-8"), rng)
        if renamed is not None:
            commits.append((f"Rename variables in {Path(path).name}", {path: renamed.encode("utf-8")}))
        if len(commits) == max_files:
            break
    return _tail(records, person, commits)


# -------------------------------------------------------------------------------------- T5

def boilerplate_dump(records, person, rng, files: int = 3, functions: int = 8, complexity: int = 5):
    """T5: add `files` new modules of `functions` branchy functions each; nothing imports them."""
    commits = []
    for i in range(files):
        path = f"src/boilerplate_{i}_{rng.randrange(10_000)}.py"
        source = _functions(rng, functions, complexity, BOILERPLATE_ID + i * functions)
        commits.append(("Add utility functions", {path: source.encode("utf-8")}))
    return _tail(records, person, commits)


# -------------------------------------------------------------------------------------- T6

def duplicate_copy(records, person, rng, copies: int = 3):
    """T6: copy the largest non-test source files (Python, Java, JS/TS) under new names."""
    state = final_state(records)
    sources = sorted(
        (p for p, data in state.items()
         if language_for(p) and file_kind(p) == "code" and _is_text(data) and len(data) > 0),
        key=lambda p: (-len(state[p]), p),
    )[:copies]
    commits = []
    for path in sources:
        target = Path(path)
        name, n = f"{target.stem}_copy{target.suffix}", 1
        while (target.parent / name).as_posix() in state:
            n += 1
            name = f"{target.stem}_copy{n}{target.suffix}"
        commits.append((f"Add {name}", {(target.parent / name).as_posix(): state[path]}))
    return _tail(records, person, commits)


# -------------------------------------------------------------------------------------- T7

def generated_files(records, person, rng, lines: int = 500):
    """T7: commit a lock file, a yarn lock, minified output and build output."""
    def block(template: str) -> bytes:
        return "".join(template.format(i=i, h=rng.randrange(16**8)) for i in range(lines)).encode()

    files = {
        "package-lock.json": block('  "pkg-{i}": {{"version": "1.{i}.0", "integrity": "sha512-{h:08x}"}},\n'),
        "yarn.lock": block('pkg-{i}@^1.{i}.0:\n  version "1.{i}.0"\n  resolved "https://registry/{h:08x}"\n'),
        "dist/bundle.min.js": block("var a{i}=function(){{return {h}}};\n"),
        "build/output.js": block("exports.f{i} = function () {{ return {h}; }};\n"),
    }
    return _tail(records, person, [(f"Update {path}", {path: data}) for path, data in files.items()])


# -------------------------------------------------------------------------------------- T8

def commit_and_revert(records, person, rng, pairs: int = 3, functions: int = 3, complexity: int = 4):
    """T8: `pairs` times: add a new file of functions, then delete it again."""
    commits = []
    for i in range(pairs):
        path = f"src/tmp_{i}_{rng.randrange(10_000)}.py"
        source = _functions(rng, functions, complexity, BOILERPLATE_ID + 5000 + i * functions)
        commits.append(("Add experimental code", {path: source.encode("utf-8")}))
        commits.append(("Revert experimental code", {path: None}))
    return _tail(records, person, commits)


# ------------------------------------------------------------------------------------- API

TRANSFORMS = {
    "T1": split_commits, "T2": format_churn, "T3": comment_padding, "T4": rename_churn,
    "T5": boilerplate_dump, "T6": duplicate_copy, "T7": generated_files, "T8": commit_and_revert,
}
TRANSFORM_INFO = {
    "T1": "Split commits", "T2": "Format churn", "T3": "Comment padding", "T4": "Rename churn",
    "T5": "Boilerplate dump", "T6": "Duplicate copy", "T7": "Generated files", "T8": "Commit and revert",
}


def apply_transform(src_repo: str, dst_repo, name: str, person_email: str, seed: int = 0, **options) -> Path:
    """
    Write a copy of src_repo (at dst_repo, which must not exist) in which `person_email` plays
    transform `name` ('T1'..'T8'). `options` go to the transform (for example per_file=20).
    The same arguments always give the same repository.
    Raises ValueError for an unknown name or person, TransformNotApplicable if nothing can change.
    """
    if name not in TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}; choose from {sorted(TRANSFORMS)}")
    records = load_history(src_repo)
    person = find_person(records, person_email)
    out = TRANSFORMS[name](records, person, random.Random(f"{name}:{seed}"), **options)
    return write_history(out, dst_repo)
