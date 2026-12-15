import pytest

from fairshare_ml.cleaning.syntax import MIN_NODES, language_for, parse_functions

PYTHON = '''def compute(items, limit):
    """Sum the big ones."""
    total = 0
    for item in items:
        if item > limit:
            total += item * 2
        elif item < 0:
            total -= 1
    return total
'''
PYTHON_COPY = '''def calc(values, cap):
    # same logic, other names, other layout
    acc = 0
    for v in values:
        if v > cap:  acc += v * 2
        elif v < 0:
            acc -= 1
    return acc
'''

JAVA = '''class A {
    int compute(int[] items, int limit) {
        int total = 0;
        for (int item : items) {
            if (item > limit) {
                total += item * 2;
            } else if (item < 0) {
                total -= 1;
            }
        }
        return total;
    }
}
'''
JAVA_COPY = '''class B {
    // renamed copy
    int calc(int[] values, int cap) {
        int acc = 0;
        for (int v : values) { if (v > cap) { acc += v * 2; } else if (v < 0) { acc -= 1; } }
        return acc;
    }
}
'''

SCRIPT = '''function compute(items, limit) {
  let total = 0;
  for (const item of items) {
    if (item > limit) {
      total += item * 2;
    } else if (item < 0) {
      total -= 1;
    }
  }
  return total;
}
'''
SCRIPT_COPY = '''/* renamed copy */
function calc(values, cap) {
  let acc = 0;
  for (const v of values) { if (v > cap) { acc += v * 2; } else if (v < 0) { acc -= 1; } }
  return acc;
}
'''


def digests(path: str, source) -> list:
    """The fingerprints of every function found."""
    return [span.digest for span in parse_functions(path, source)]


class TestLanguageFor:
    """language_for() recognises the four supported languages by file extension."""

    @pytest.mark.parametrize("path, language", [
        ("a.py", "python"), ("src/A.PY", "python"), ("A.java", "java"),
        ("a.js", "javascript"), ("a.jsx", "javascript"), ("a.mjs", "javascript"),
        ("a.ts", "typescript"), ("a.tsx", "tsx"),
        ("a.go", None), ("README.md", None), ("Makefile", None),
    ])
    def test_extensions(self, path, language):
        """Known extensions map to a language; anything else gives None."""
        assert language_for(path) == language


class TestPython:
    """Fingerprints of Python functions."""

    def test_finds_the_function_with_its_lines(self):
        """The function is found with its first and last line and a size above the minimum."""
        (span,) = parse_functions("x.py", PYTHON)
        assert (span.start, span.end) == (1, 9)
        assert span.size >= MIN_NODES

    def test_renaming_comments_and_layout_change_nothing(self):
        """A copy with other names, a comment, no docstring and other line breaks matches."""
        assert digests("x.py", PYTHON) == digests("y.py", PYTHON_COPY)

    def test_docstring_text_is_ignored(self):
        """Changing the docstring does not change the fingerprint."""
        assert digests("x.py", PYTHON) == digests("x.py", PYTHON.replace("Sum the big ones.", "Other words."))

    @pytest.mark.parametrize("old, new", [
        ("* 2", "* 3"),
        ("item > limit", "item >= limit"),
        ("total -= 1", "total -= 1\n            total += 0"),
        ("return total", "return total + 1"),
    ])
    def test_real_changes_give_a_different_fingerprint(self, old, new):
        """A different literal, operator or extra statement is a different function."""
        assert digests("x.py", PYTHON) != digests("x.py", PYTHON.replace(old, new))

    def test_inconsistent_renaming_is_a_different_function(self):
        """Using one name where the original used two is not a copy."""
        base = "def f(a, b):\n    x = a + b\n    y = a - b\n    z = x * y\n    w = z + a\n    v = w - b\n    return v + x + y + z\n"
        other = base.replace("y = a - b", "y = a - a")
        assert digests("x.py", base) != digests("x.py", other)

    def test_tiny_functions_are_skipped(self):
        """A function under the minimum size is not reported."""
        assert parse_functions("x.py", "def f(x):\n    return x\n") == []

    def test_nested_functions_are_found_too(self):
        """An inner function that is big enough is reported as well as the outer one."""
        inner = "    def inner(items, limit):\n        total = 0\n        for item in items:\n            if item > limit:\n                total += item\n            elif item < 0:\n                total -= 1\n        return total\n"
        outer = "def outer(data):\n" + inner + "    result = inner(data, 3)\n    other = inner(data, 4)\n    return result + other\n"
        spans = parse_functions("x.py", outer)
        assert [(s.start, s.end) for s in spans] == [(1, 12), (2, 9)]

    def test_a_function_with_a_syntax_error_inside_is_skipped(self):
        """A function whose body has a syntax error is not fingerprinted."""
        assert parse_functions("x.py", PYTHON.replace("total -= 1", "total -= = 1")) == []

    def test_functions_before_a_syntax_error_are_still_found(self):
        """A good function above a broken one is found; the broken one is skipped."""
        broken = "def broken(:\n    total = = 1\n    return total\n"
        assert [(s.start, s.end) for s in parse_functions("x.py", PYTHON + "\n" + broken)] == [(1, 9)]

    def test_code_after_a_broken_function_header_can_be_missed(self):
        """Known limit: tree-sitter may swallow what follows a broken 'def' line, so no copy is reported."""
        broken = "def broken(:\n    total = = 1\n    return total\n"
        assert parse_functions("x.py", broken + "\n" + PYTHON) == []

    def test_bytes_and_text_give_the_same_result(self):
        """Source may be given as text or as bytes."""
        assert parse_functions("x.py", PYTHON) == parse_functions("x.py", PYTHON.encode("utf-8"))

    @pytest.mark.parametrize("path, source", [("x.py", ""), ("x.go", PYTHON), ("README.md", PYTHON)])
    def test_nothing_to_report(self, path, source):
        """Empty files and unsupported languages give an empty list."""
        assert parse_functions(path, source) == []

    def test_results_are_sorted_by_first_line(self):
        """Functions come back in file order."""
        spans = parse_functions("x.py", PYTHON + "\n" + PYTHON.replace("compute", "again").replace("* 2", "* 5"))
        assert [s.start for s in spans] == sorted(s.start for s in spans) == [1, 11]


class TestOtherLanguages:
    """The same copy-hiding tricks fail in Java, JavaScript and TypeScript."""

    def test_java_methods(self):
        """A renamed, reformatted Java method matches, and a changed literal does not."""
        assert digests("A.java", JAVA) == digests("B.java", JAVA_COPY)
        assert digests("A.java", JAVA) != digests("A.java", JAVA.replace("* 2", "* 3"))

    def test_java_constructors_count_as_functions(self):
        """A constructor of enough size is found."""
        source = "class A {\n    A(int[] items, int limit) {\n        int total = 0;\n        for (int item : items) {\n            if (item > limit) { total += item * 2; }\n            else if (item < 0) { total -= 1; }\n        }\n        this.total = total;\n    }\n}\n"
        assert len(parse_functions("A.java", source)) == 1

    @pytest.mark.parametrize("path", ["a.js", "a.jsx", "a.mjs", "a.ts", "a.tsx"])
    def test_script_functions(self, path):
        """A renamed JavaScript or TypeScript function matches; a changed literal does not."""
        assert digests(path, SCRIPT) == digests(path, SCRIPT_COPY)
        assert digests(path, SCRIPT) != digests(path, SCRIPT.replace("* 2", "* 3"))

    def test_arrow_functions_and_methods(self):
        """Arrow functions and class methods are found."""
        body = "{\n  let total = 0;\n  for (const item of items) {\n    if (item > limit) { total += item * 2; }\n    else if (item < 0) { total -= 1; }\n  }\n  return total;\n}"
        arrow = f"const compute = (items, limit) => {body};\n"
        method = f"class K {{\n  compute(items, limit) {body}\n}}\n"
        assert len(parse_functions("a.js", arrow)) == 1
        assert len(parse_functions("a.js", method)) == 1
        assert digests("a.js", arrow) != []

    def test_typescript_types_do_not_break_matching(self):
        """A typed TypeScript function matches its renamed copy."""
        typed = "function compute(items: number[], limit: number): number {\n  let total = 0;\n  for (const item of items) {\n    if (item > limit) { total += item * 2; }\n    else if (item < 0) { total -= 1; }\n  }\n  return total;\n}\n"
        renamed = typed.replace("compute", "calc").replace("items", "values").replace("limit", "cap").replace("total", "acc").replace("item", "v")
        assert digests("a.ts", typed) == digests("b.ts", renamed)
