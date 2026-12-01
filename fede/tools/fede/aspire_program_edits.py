"""Apply localized edits to a hash-bound artifact without executing its code.

All offsets and the replacement limit use Unicode characters, not UTF-8 bytes.
The source hash binds the complete UTF-8 artifact, including its terminal LF.
The returned ``program`` omits exactly one LF because the runner adds it back.
This verifies textual scope only, never program semantics or physical success.
"""
from __future__ import annotations

import ast
import hashlib
import io
import keyword
import math
import re
import tokenize
import unicodedata
from itertools import pairwise


def _sha(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def function_change_options(options: dict) -> tuple[list[str], list[str]]:
    """Validate explicit public names; an omitted/empty pair disables this gate."""
    if not isinstance(options, dict):
        # Keep malformed contracts on the runner's existing ValueError rejection path.
        raise ValueError("function change options must be a configuration object")  # noqa: TRY004
    groups = []
    for key in ("required_changed_functions", "preserved_functions"):
        names = options.get(key, [])
        if not isinstance(names, list):
            raise ValueError(f"{key} must be a list of unique public function names")  # noqa: TRY004
        checked = []
        for name in names:
            if (not isinstance(name, str) or not name.isidentifier() or name.startswith("_")
                    or keyword.iskeyword(name) or unicodedata.normalize("NFKC", name) != name):
                raise ValueError(f"{key}: invalid public function name {name!r}")
            if name in checked:
                raise ValueError(f"{key}: duplicate function {name!r}")
            checked.append(name)
        groups.append(checked)
    overlap = set(groups[0]) & set(groups[1])
    if overlap:
        raise ValueError(f"function change lists overlap: {', '.join(sorted(overlap))}")
    return groups[0], groups[1]


class _WithoutDocstrings(ast.NodeTransformer):
    def generic_visit(self, node):
        node = super().generic_visit(node)
        if (isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.body and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)):
            node.body = node.body[1:]
        return node


def _function_ast_hashes(source: str, names: list[str], label: str) -> dict[str, str]:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"function change contract ({', '.join(names)}): {label} source must be parseable Python") from exc
    hashes = {}
    for name in names:
        definitions = [node for node in tree.body
                       if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                       and node.name == name]
        if len(definitions) != 1 or not isinstance(definitions[0], ast.FunctionDef):
            raise ValueError(f"function {name!r}: {label} source must contain exactly one top-level FunctionDef")
        normalized = _WithoutDocstrings().visit(definitions[0])
        hashes[name] = _sha(ast.dump(normalized, annotate_fields=True, include_attributes=False))
    return hashes


def build_function_change_contract(source: str, *, source_sha256: str,
                                   required_changed_functions: list,
                                   preserved_functions: list) -> dict | None:
    """Bind structural edit coverage to the complete verified base, without execution."""
    required, preserved = function_change_options({
        "required_changed_functions": required_changed_functions, "preserved_functions": preserved_functions})
    if not required and not preserved:
        return None
    if (not isinstance(source, str) or not source.endswith("\n")
            or not isinstance(source_sha256, str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", source_sha256) is None
            or _sha(source) != source_sha256):
        raise ValueError("function change contract requires the complete verified base source hash")
    hashes = _function_ast_hashes(source, required + preserved, "base")
    return {
        "schema": "fede.aspire.function_change_contract.v1",
        "base_source_sha256": source_sha256,
        "required_changed_functions": required, "preserved_functions": preserved,
        "base_functions": [{"name": name, "ast_sha256": hashes[name]} for name in required + preserved],
        "normalization": "Python AST structure excluding location attributes, comments and true docstrings; "
                         "decorators, defaults, annotations and other statements are retained.",
        "limitations": ["Source edit coverage only; a structural change does not prove a useful change.",
                        "No semantic, data-flow, caller-execution, global-binding or physical correctness proof.",
                        "Preserved function ASTs may still behave differently through changed dependencies.",
                        "No controller execution; native success still requires the registered-source evaluator."],
    }


def _verify_function_changes(source: str, edited: str, source_sha256: str, contract: dict) -> dict:
    if not isinstance(contract, dict):
        raise ValueError("function change contract must be a source-bound object")  # noqa: TRY004
    required, preserved = function_change_options(contract)
    expected = build_function_change_contract(source, source_sha256=source_sha256,
        required_changed_functions=required, preserved_functions=preserved)
    if expected is None or contract != expected:
        raise ValueError("function change contract does not match the verified base source and configured functions")
    new_hashes = _function_ast_hashes(edited, required + preserved, "edited")
    rows = []
    for row in expected["base_functions"]:
        name = row["name"]
        changed = row["ast_sha256"] != new_hashes[name]
        if name in required and not changed:
            raise ValueError(f"required changed function {name!r}: AST structure is unchanged")
        if name in preserved and changed:
            raise ValueError(f"preserved function {name!r}: AST structure changed")
        rows.append({"name": name, "requirement": "changed" if name in required else "preserved",
                     "base_ast_sha256": row["ast_sha256"], "new_ast_sha256": new_hashes[name], "changed": changed})
    return {**expected, "new_source_sha256": _sha(edited), "functions": rows,
            "passed": True, "semantic_verified": False, "physical_verified": False}


def _line_count(text: str) -> int:
    """Count LF-delimited lines occupied by a snippet, including blank lines."""
    return len(text.split("\n")) - int(text.endswith("\n")) if text else 0


def _lf_lines(text: str) -> list[str]:
    """Match StringIO.readline/tokenize, not Unicode splitlines separators."""
    parts = text.split("\n")
    return [part + "\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _unique_start(source: str, old: str, edit_index: int) -> int:
    start = source.find(old)
    # Advancing by one character also detects overlapping occurrences.
    if start < 0 or source.find(old, start + 1) >= 0:
        raise ValueError(f"edit {edit_index}: old snippet must occur exactly once in original source")
    return start


def _multiline_strings(source: str) -> list[tuple[int, int]]:
    """Character spans, without parsing or executing string contents."""
    lines = _lf_lines(source)
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line))
    try:
        spans, fstrings = [], []
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            start = None
            if token.type == tokenize.STRING:
                start = token.start
            elif tokenize.tok_name[token.type] == "FSTRING_START":
                fstrings.append(token.start)
            elif tokenize.tok_name[token.type] == "FSTRING_END":
                start = fstrings.pop()
            if start is not None and start[0] != token.end[0]:
                spans.append((offsets[start[0] - 1] + start[1],
                              offsets[token.end[0] - 1] + token.end[1]))
        return spans
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        raise ValueError("indented block matching requires tokenizable Python") from exc


def _indented_block(source: str, old: str, new: str, index: int) -> dict:
    """Translate a shared ASCII-space indent; never repair relative indentation."""
    old_lines, new_lines = _lf_lines(old), _lf_lines(new)
    proposal_indent = len(old_lines[0]) - len(old_lines[0].lstrip(" "))
    if (any(char in old + new for char in ("\t", "\r"))
            or len([line for line in old_lines if line.strip()]) < 2
            or not old_lines[0].strip()
            or old_lines[0][proposal_indent].isspace()):
        raise ValueError(f"edit {index}: indented fallback requires a complete multiline block")

    def remove_proposal_indent(lines):
        widths = [len(line) - len(line.lstrip(" ")) for line in lines if line.strip()]
        if widths and min(widths) != proposal_indent:
            raise ValueError(f"edit {index}: old and new must share the proposal indentation baseline")
        # Blank lines retain their exact bytes in both directions.
        return "".join(line[proposal_indent:] if line.strip() else line for line in lines)

    plain_old = remove_proposal_indent(old_lines)
    plain_new = remove_proposal_indent(new_lines)
    # Parsing snippets rejects partial statements; token checks prevent changes
    # to literal content from the otherwise purely mechanical indent operation.
    try:
        ast.parse(plain_old)
        ast.parse(plain_new)
    except SyntaxError as exc:
        raise ValueError(f"edit {index}: indented fallback requires complete Python statements") from exc
    if _multiline_strings(plain_old) or _multiline_strings(plain_new):
        raise ValueError(f"edit {index}: indented fallback cannot transform multiline strings")
    strings = _multiline_strings(source)

    def indent(block, prefix):
        # Preserve empty/whitespace-only lines exactly as supplied.
        return "".join(prefix + line if line.strip() else line
                       for line in _lf_lines(block))

    candidates, offset = [], 0
    for line in _lf_lines(source):
        width = len(line) - len(line.lstrip(" "))
        if width != proposal_indent:
            prefix = " " * width
            actual_old = indent(plain_old, prefix)
            end = offset + len(actual_old)
            if (source.startswith(actual_old, offset)
                    and (actual_old.endswith("\n") or end == len(source) or source[end:end + 1] == "\n")
                    and not any(offset < hi and end > lo for lo, hi in strings)):
                candidates.append({"index": index, "start": offset, "end": end,
                                   "old": actual_old, "new": indent(plain_new, prefix),
                                   "match_mode": "uniform_indent", "indent_spaces": width - proposal_indent,
                                   "proposal_indent": proposal_indent, "source_indent": width,
                                   "proposal_old_sha256": _sha(old), "proposal_new_sha256": _sha(new)})
        offset += len(line)
    if len(candidates) != 1:
        raise ValueError(f"edit {index}: indented block must match exactly one complete source block")
    return candidates[0]


def _indented_line(source: str, old: str, new: str, index: int) -> dict:
    """Translate a shared ASCII indent for one complete physical source line."""
    if any(char in old + new for char in ("\t", "\r", "\n")):
        raise ValueError(f"edit {index}: indented line fallback requires one complete physical line")
    proposal_indent = len(old) - len(old.lstrip(" "))
    new_indent = len(new) - len(new.lstrip(" "))
    if not old.strip() or new_indent != proposal_indent:
        raise ValueError(f"edit {index}: old and new must share the line indentation baseline")
    plain_old, plain_new = old[proposal_indent:], new[proposal_indent:]
    if not plain_old or not plain_new:
        raise ValueError(f"edit {index}: indented line fallback requires nonempty content")
    strings = _multiline_strings(source)
    candidates, offset = [], 0
    for line in _lf_lines(source):
        content = line.removesuffix("\n")
        width = len(content) - len(content.lstrip(" "))
        if width != proposal_indent and content == (" " * width) + plain_old:
            end = offset + len(content)
            if not any(offset < hi and end > lo for lo, hi in strings):
                actual_new = (" " * width) + plain_new
                candidates.append({"index": index, "start": offset, "end": end,
                                   "old": content, "new": actual_new,
                                   "match_mode": "uniform_indent_line", "indent_spaces": width - proposal_indent,
                                   "proposal_indent": proposal_indent, "source_indent": width,
                                   "proposal_old_sha256": _sha(old), "proposal_new_sha256": _sha(new)})
        offset += len(line)
    if len(candidates) != 1:
        raise ValueError(f"edit {index}: indented line must match exactly one complete source line")
    return candidates[0]


def apply_program_edits(
    source: str,
    *,
    source_sha256: str,
    edits: list,
    max_edits: int = 12,
    max_replaced_fraction: float = 0.5,
    allow_indented_blocks: bool = False,
    function_change_contract: dict | None = None,
) -> dict:
    """Validate every edit against the original source, then assemble once.

    Each edit must be a dict with string ``old`` and ``new`` entries. Additional
    metadata is ignored, never evaluated or copied into the receipt. Individual
    no-op edits count toward both limits; an unchanged final artifact is rejected.
    Deletion is allowed, but removing the artifact's terminal LF is rejected so
    ``program + '\\n'`` exactly reproduces the edited artifact. Invalid proposals
    raise ValueError and produce no partial result or side effects.
    """
    if not isinstance(source, str) or not source.endswith("\n"):
        raise ValueError("source must be a complete string artifact ending in LF")
    if (not isinstance(source_sha256, str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", source_sha256) is None
            or _sha(source) != source_sha256):
        raise ValueError("source_sha256 must exactly match the complete UTF-8 artifact hash")
    if type(max_edits) is not int or max_edits < 1:
        raise ValueError("max_edits must be a positive integer")
    if type(allow_indented_blocks) is not bool:
        raise ValueError("allow_indented_blocks must be boolean")
    if (type(max_replaced_fraction) not in (int, float)
            or not 0 < max_replaced_fraction <= 1
            or not math.isfinite(max_replaced_fraction)):
        raise ValueError("max_replaced_fraction must be finite and in (0, 1]")
    if not isinstance(edits, list) or not edits or len(edits) > max_edits:
        raise ValueError("edits must be a nonempty list within max_edits")

    located = []
    for index, edit in enumerate(edits):
        if (not isinstance(edit, dict) or not isinstance(edit.get("old"), str)
                or not isinstance(edit.get("new"), str) or not edit["old"]):
            raise ValueError(f"edit {index}: nonempty old and string new are required")
        old, new = edit["old"], edit["new"]
        if allow_indented_blocks and old not in source:
            if "\n" not in old and "\r" not in old:
                located.append(_indented_line(source, old, new, index))
            else:
                located.append(_indented_block(source, old, new, index))
        else:
            start = _unique_start(source, old, index)
            located.append({"index": index, "start": start, "end": start + len(old),
                            "old": old, "new": new})
    located.sort(key=lambda row: row["start"])
    for previous, current in pairwise(located):
        if current["start"] < previous["end"]:
            raise ValueError("edit spans overlap in original source")

    replaced_chars = sum(len(row["old"]) for row in located)
    fraction = replaced_chars / len(source)
    if fraction > max_replaced_fraction:
        raise ValueError("original replacement spans exceed max_replaced_fraction")

    pieces, unchanged, receipt_edits = [], [], []
    cursor = 0
    for row in located:
        start, end, old, new = row["start"], row["end"], row["old"], row["new"]
        untouched = source[cursor:start]
        unchanged.append(untouched)
        pieces.extend((untouched, new))
        receipt_edits.append({
            "edit_index": row["index"],
            "start_char": start, "end_char_exclusive": end,
            "start_line": source.count("\n", 0, start) + 1,
            "end_line_inclusive": source.count("\n", 0, end - 1) + 1,
            "old_line_count": _line_count(old), "new_line_count": _line_count(new),
            "old_sha256": _sha(old), "new_sha256": _sha(new),
            "old_chars": len(old), "new_chars": len(new),
            "old_bytes": len(old.encode("utf-8")), "new_bytes": len(new.encode("utf-8")),
            "match_count": 1, "changed": old != new,
        })
        if row.get("match_mode"):
            receipt_edits[-1].update({key: row[key] for key in
                                     ("match_mode", "indent_spaces", "proposal_indent", "source_indent",
                                      "proposal_old_sha256", "proposal_new_sha256")})
        cursor = end
    unchanged.append(source[cursor:])
    pieces.append(unchanged[-1])
    edited_source = "".join(pieces)
    if edited_source == source:
        raise ValueError("edits must change the artifact; no-op proposals are rejected")
    if not edited_source.endswith("\n"):
        raise ValueError("edited artifact must preserve terminal LF for runner serialization")
    if any(row.get("match_mode") for row in located):
        try:
            ast.parse(edited_source)
        except SyntaxError as exc:
            raise ValueError("indented block edits must produce parseable Python") from exc

    function_changes = (_verify_function_changes(source, edited_source, source_sha256, function_change_contract)
                        if function_change_contract is not None else None)

    program = edited_source.removesuffix("\n")
    source_bytes = len(source.encode("utf-8"))
    replaced_bytes = sum(row["old_bytes"] for row in receipt_edits)
    result = {
        "schema": "fede.aspire.verified_program_edits.v1",
        "program": program,
        "base_source_sha256": source_sha256,
        "program_sha256": _sha(program),
        "artifact_sha256": _sha(edited_source),
        "source_chars": len(source), "source_bytes": source_bytes,
        "artifact_chars": len(edited_source), "artifact_bytes": len(edited_source.encode("utf-8")),
        "edit_count": len(located),
        "changed_edit_count": sum(row["changed"] for row in receipt_edits),
        "replaced_chars": replaced_chars, "replaced_bytes": replaced_bytes,
        "replaced_fraction": fraction, "replaced_byte_fraction": replaced_bytes / source_bytes,
        "limits": {"max_edits": max_edits, "max_replaced_fraction": max_replaced_fraction,
                   "fraction_unit": "original_source_unicode_characters"},
        "span_convention": "zero-based half-open character offsets; one-based inclusive LF line numbers",
        "edits": receipt_edits,
        "outside_spans_sha256": _sha("".join(unchanged)),
        "outside_spans_preserved": True,
        "semantic_verified": False, "physical_verified": False,
    }
    if function_changes is not None:
        result["function_change_validation"] = function_changes
    return result
