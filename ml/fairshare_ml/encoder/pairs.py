"""
Training pairs for the contrastive code-change encoder (section 5.11).

Positive pair: a function and a gaming-transformed copy (T2 format churn, T3 comment padding,
T4 rename churn - the three that can be applied to a single function's text). Hard negative:
the same function with ONE real condition flipped (different behaviour, almost same text).
Python only, using the standard library `ast`, so no extra dependency.
"""
import ast
import random
import re

COMMENTS = ["# TODO review this", "# helper step", "# note: see docs", "# NOTE: edge case handled below"]


def pad_comments(code: str, rng: random.Random, n: int = 3) -> str:
    """T3: insert n comment lines at random line positions inside the function body."""
    lines = code.split("\n")
    for _ in range(n):
        i = rng.randrange(1, len(lines) + 1)
        indent = re.match(r"\s*", lines[min(i, len(lines) - 1)]).group()
        lines.insert(i, indent + rng.choice(COMMENTS))
    return "\n".join(lines)


def reformat(code: str, rng: random.Random) -> str:
    """T2: change spacing only (extra blank lines, spaces around operators removed or added)."""
    out = re.sub(r"\s*([<>=+\-*/]=?)\s*", lambda m: m.group(1) if rng.random() < 0.5 else f" {m.group(1)} ", code)
    lines = out.split("\n")
    return "\n".join(l + ("\n" if rng.random() < 0.2 else "") for l in lines)


def rename_identifiers(code: str, rng: random.Random) -> str:
    """T4: consistently rename every local variable and argument to a fresh name."""
    tree = ast.parse(code)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    names |= {a.arg for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) for a in n.args.args}
    mapping = {old: f"v{rng.randrange(10**4)}_{i}" for i, old in enumerate(sorted(names))}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and n.id in mapping:
            n.id = mapping[n.id]
        elif isinstance(n, ast.arg) and n.arg in mapping:
            n.arg = mapping[n.arg]
    return ast.unparse(tree)


def flip_condition(code: str, rng: random.Random) -> str | None:
    """Hard negative: change one comparison operator (a real behaviour change). None if there is none."""
    tree = ast.parse(code)
    compares = [n for n in ast.walk(tree) if isinstance(n, ast.Compare)]
    if not compares:
        return None
    node = rng.choice(compares)
    swap = {ast.Gt: ast.LtE, ast.Lt: ast.GtE, ast.GtE: ast.Lt, ast.LtE: ast.Gt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
    op = node.ops[0]
    if type(op) not in swap:
        return None
    node.ops[0] = swap[type(op)]()
    return ast.unparse(tree)


TRANSFORMS = (pad_comments, reformat, rename_identifiers)


def make_pairs(functions: list[str], seed: int = 0) -> list[dict]:
    """
    One record per function that parses: {"anchor", "positive", "hard_negative" (or None)}.
    Other functions in the batch act as the usual negatives during training.
    """
    rng = random.Random(seed)
    out = []
    for code in functions:
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        transform = rng.choice(TRANSFORMS)
        out.append({"anchor": code, "positive": transform(code, rng), "hard_negative": flip_condition(code, rng)})
    return out
