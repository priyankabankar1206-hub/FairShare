"""
Which names are local to a Python function (parameters and assigned variables), shared by the rename
transform (benchmark/gaming.py) and the syntax no-op detection (cleaning/noop.py).
"""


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
