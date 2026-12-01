"""Parsing and compilation of FEDE's block-oriented Python programs."""

from __future__ import annotations

import ast
import hashlib
import linecache
import re
import textwrap
from dataclasses import dataclass
from types import CodeType
from typing import Any

from .gate import GateResult, check_program

CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
BLOCK_NAME = re.compile(r"^block_(\d+)_.+$")
RECOVERY_STRATEGIES = frozenset(
    {
        "retry_same",
        "alternate_arm",
        "alternate_contact",
        "regrasp",
        "reposition",
        "release_and_retry",
        "other",
        "steady",
        "retry",
    }
)


class ProgramError(ValueError):
    pass


@dataclass(frozen=True)
class ProgramBlock:
    name: str
    index: int
    line: int


@dataclass(frozen=True)
class Program:
    source: str
    metadata: dict[str, Any]
    blocks: tuple[ProgramBlock, ...]
    helpers: tuple[str, ...]
    code_hash: str
    gate: GateResult

    @property
    def block_names(self) -> tuple[str, ...]:
        return tuple(block.name for block in self.blocks)

    def compile(self, attempt_id: str = "program") -> CodeType:
        filename = f"cap://{attempt_id}/program.py"
        register_source(filename, self.source)
        return compile(self.source, filename, "exec")


def extract_source(response: str) -> str:
    """Extract exactly one Python fenced block, or use plain response text."""

    if not isinstance(response, str):
        raise ProgramError("provider response must be text")
    blocks = list(CODE_FENCE.finditer(response))
    if len(blocks) > 1:
        raise ProgramError("response contains more than one code block")
    source = blocks[0].group(1) if blocks else response
    source = textwrap.dedent(source).strip() + "\n"
    if not source.strip():
        raise ProgramError("empty program source")
    return source


def normalize_source(source: str) -> str:
    return textwrap.dedent(source).strip() + "\n"


def _metadata(tree: ast.Module) -> dict[str, Any]:
    values = [node for node in tree.body if isinstance(node, (ast.Assign, ast.AnnAssign))]
    program_nodes = []
    for node in values:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if any(isinstance(target, ast.Name) and target.id == "PROGRAM" for target in targets):
            program_nodes.append(node)
    if len(program_nodes) != 1:
        raise ProgramError("program must define exactly one PROGRAM literal")
    node = program_nodes[0]
    value = node.value
    try:
        metadata = ast.literal_eval(value)
    except (ValueError, TypeError, SyntaxError) as exc:
        raise ProgramError("PROGRAM must be a literal") from exc
    if not isinstance(metadata, dict):
        raise ProgramError("PROGRAM must contain a dictionary")
    if metadata.get("schema") != "fede.program.v1":
        raise ProgramError("unsupported PROGRAM schema")
    strategy = metadata.get("recovery_strategy")
    if strategy is not None and strategy not in RECOVERY_STRATEGIES:
        raise ProgramError(f"unsupported recovery strategy: {strategy}")
    return metadata


def parse_program(
    response: str,
    *,
    self_attrs: set[str] | None = None,
    max_blocks: int = 30,
    max_lines: int = 400,
    max_chars: int = 20_000,
) -> Program:
    source = extract_source(response)
    gate = check_program(
        source,
        self_attrs=self_attrs,
        max_blocks=max_blocks,
        max_lines=max_lines,
        max_chars=max_chars,
    )
    if not gate.ok:
        raise ProgramError(
            "static gate rejected program: {}".format(
                "; ".join(error.message for error in gate.errors)
            )
        )
    try:
        tree = ast.parse(source, filename="<fede-program>")
    except SyntaxError as exc:  # gate already parses, keep a stable public error
        raise ProgramError(f"syntax error: {exc.msg}") from exc
    metadata = _metadata(tree)
    blocks: list[ProgramBlock] = []
    helpers: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        match = BLOCK_NAME.match(node.name)
        if match:
            blocks.append(ProgramBlock(node.name, int(match.group(1)), node.lineno))
        elif node.name.startswith("helper_"):
            helpers.append(node.name)
    if not blocks:
        raise ProgramError("program must define at least one block_NN_* function")
    indexes = [block.index for block in blocks]
    if len(set(indexes)) != len(indexes):
        raise ProgramError("block indexes must be unique")
    if indexes != sorted(indexes):
        raise ProgramError("blocks must be ordered by numeric index")
    normalized = normalize_source(source)
    digest = "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return Program(normalized, metadata, tuple(blocks), tuple(helpers), digest, gate)


def register_source(filename: str, source: str) -> None:
    """Register source text so generated tracebacks show source lines."""

    lines = source.splitlines(True)
    linecache.cache[filename] = (len(source), None, lines, filename)


def compile_program(program: Program | str, attempt_id: str = "program") -> CodeType:
    parsed = parse_program(program) if isinstance(program, str) else program
    return parsed.compile(attempt_id)
