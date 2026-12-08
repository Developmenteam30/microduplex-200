"""Small YAML reader for the configs in this repository.

Supports the subset those files use: nested maps, lists of scalars, lists of
maps, comments, quoted strings, booleans, null, integers, and floats.
"""

from __future__ import annotations


def parse_yaml(text: str):
    lines: list[tuple[int, str]] = []
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        lines.append((indent, stripped))
    value, index = _parse_block(lines, 0, 0)
    if index != len(lines):
        raise ValueError(f"YAML trailing content at line record {index}")
    return value


def _parse_block(lines: list[tuple[int, str]], index: int, indent: int):
    if index >= len(lines) or lines[index][0] < indent:
        return {}, index
    if lines[index][1].startswith("- "):
        return _parse_list(lines, index, indent)
    return _parse_map(lines, index, indent)


def _parse_map(lines: list[tuple[int, str]], index: int, indent: int):
    mapping: dict = {}
    while index < len(lines):
        current, content = lines[index]
        if current < indent:
            break
        if current > indent or content.startswith("- "):
            break
        key, raw_value = _split_pair(content)
        if raw_value == "":
            index += 1
            nested, index = _parse_block(lines, index, indent + 2)
            mapping[key] = nested
        else:
            mapping[key] = _scalar(raw_value)
            index += 1
    return mapping, index


def _parse_list(lines: list[tuple[int, str]], index: int, indent: int):
    items: list = []
    while index < len(lines):
        current, content = lines[index]
        if current < indent:
            break
        if current != indent or not content.startswith("- "):
            break
        item = content[2:].strip()
        if item == "":
            index += 1
            nested, index = _parse_block(lines, index, indent + 2)
            items.append(nested)
            continue
        if ":" in item and not item.startswith(("'", '"')):
            key, raw_value = _split_pair(item)
            node: dict = {}
            if raw_value == "":
                index += 1
                nested, index = _parse_block(lines, index, indent + 2)
                node[key] = nested
            else:
                node[key] = _scalar(raw_value)
                index += 1
            while index < len(lines) and lines[index][0] > indent and not lines[index][1].startswith("- "):
                key, raw_value = _split_pair(lines[index][1])
                child_indent = lines[index][0]
                if raw_value == "":
                    index += 1
                    nested, index = _parse_block(lines, index, child_indent + 2)
                    node[key] = nested
                else:
                    node[key] = _scalar(raw_value)
                    index += 1
            items.append(node)
        else:
            items.append(_scalar(item))
            index += 1
    return items, index


def _split_pair(content: str) -> tuple[str, str]:
    if content.startswith(("'", '"')):
        raise ValueError(f"Quoted mapping keys are not supported: {content}")
    key, separator, value = content.partition(":")
    if not separator:
        raise ValueError(f"Expected key/value, got {content!r}")
    return key.strip(), value.strip()


def _scalar(token: str):
    if token in {"[]", "{}"}:
        return [] if token == "[]" else {}
    if len(token) >= 2 and token[0] == token[-1] and token[0] in {"'", '"'}:
        return token[1:-1]
    lowered = token.lower()
    if lowered in {"true", "yes"}:
        return True
    if lowered in {"false", "no"}:
        return False
    if lowered in {"null", "~", "none"}:
        return None
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        return token
