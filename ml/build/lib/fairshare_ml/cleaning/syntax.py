import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import tree_sitter_java
import tree_sitter_javascript
import tree_sitter_python
import tree_sitter_typescript
from tree_sitter import Language, Parser

MIN_NODES = 20

LANGUAGE_OF = {
    ".py": "python",
    ".java": "java",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
}
GRAMMARS = {
    "python": tree_sitter_python.language,
    "java": tree_sitter_java.language,
    "javascript": tree_sitter_javascript.language,
    "typescript": tree_sitter_typescript.language_typescript,
    "tsx": tree_sitter_typescript.language_tsx,
}
SCRIPT_FUNCTIONS = {
    "function_declaration", "generator_function_declaration", "method_definition",
    "function_expression", "arrow_function",
}
FUNCTION_TYPES = {
    "python": {"function_definition"},
    "java": {"method_declaration", "constructor_declaration"},
    "javascript": SCRIPT_FUNCTIONS,
    "typescript": SCRIPT_FUNCTIONS,
    "tsx": SCRIPT_FUNCTIONS,
}
IDENTIFIERS = {
    "identifier", "property_identifier", "type_identifier", "field_identifier",
    "shorthand_property_identifier", "shorthand_property_identifier_pattern",
}


@dataclass(frozen=True)
class FunctionSpan:
    """One function: its 1-based first and last line, its syntax fingerprint and its size."""

    start: int
    end: int
    digest: str
    size: int


def language_for(path: str):
    """The language name for a file path, or None if it is not Python, Java, JavaScript or TypeScript."""
    return LANGUAGE_OF.get(Path(path).suffix.lower())


@lru_cache(maxsize=None)
def _parser(language: str) -> Parser:
    """A parser for the language (built once and reused)."""
    return Parser(Language(GRAMMARS[language]()))


def _without_docstring(children: list) -> list:
    """A Python block's children, minus a leading docstring."""
    named = [child for child in children if child.is_named]
    first = named[0] if named else None
    if first is not None and first.type == "expression_statement":
        inner = first.named_children
        if len(inner) == 1 and inner[0].type == "string":
            return [child for child in children if child is not first]
    return children


def _fingerprint(node, language: str) -> tuple:
    """
    (digest, size) of a function's syntax tree.

    Comments, docstrings and whitespace are ignored, and every identifier is
    replaced by a number in order of first appearance, so consistent renaming
    changes nothing. Literal values and the shape of the code do count.
    """
    names: dict = {}
    tokens: list = []
    size = 0
    stack = [(node, False)]
    while stack:
        current, closing = stack.pop()
        if closing:
            tokens.append(")")
            continue
        if "comment" in current.type:
            continue
        size += current.is_named
        children = current.children
        if not children:
            if current.type in IDENTIFIERS:
                tokens.append(f"I{names.setdefault(current.text, len(names))}")
            else:
                tokens.append(current.text.decode("utf-8", "replace"))
            continue
        if language == "python" and current.type == "block":
            children = _without_docstring(children)
        tokens.append(f"({current.type}")
        stack.append((current, True))
        stack.extend((child, False) for child in reversed(children))
    return hashlib.sha1("\x00".join(tokens).encode("utf-8")).hexdigest(), size


def parse_functions(path: str, source) -> list[FunctionSpan]:
    """
    Every function in a source file that is at least MIN_NODES syntax nodes big,
    sorted by first line. Functions with syntax errors are skipped, and so are
    files in languages other than Python, Java, JavaScript and TypeScript.
    """
    language = language_for(path)
    if language is None:
        return []
    data = source.encode("utf-8") if isinstance(source, str) else source
    spans = []
    stack = [_parser(language).parse(data).root_node]
    while stack:
        node = stack.pop()
        if node.type in FUNCTION_TYPES[language] and not node.has_error:
            digest, size = _fingerprint(node, language)
            if size >= MIN_NODES:
                row, column = node.end_point
                spans.append(FunctionSpan(node.start_point[0] + 1, row + (1 if column else 0), digest, size))
        stack.extend(reversed(node.children))
    return sorted(spans, key=lambda span: (span.start, span.end))
