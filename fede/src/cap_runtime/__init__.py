"""Shared CAP runtime protocol.

The package keeps the historic ``cap.*`` contract spelling while delegating
implementation-heavy, simulator-independent helpers to ``fede_runtime``.
"""
from .campaign import CampaignLedger
from .contracts import (
    Attempt,
    AttemptKind,
    Candidate,
    CandidateRole,
    Checkpoint,
    CheckpointKind,
    Episode,
    Failure,
    FailureType,
    Observability,
    Outcome,
    Stage,
    Status,
    Verdict,
    VerdictRecord,
    derive_attempt_outcome,
    derive_episode_result,
)
from .export import export_robotwin_hdf5, load_xpolicylab_hdf5, xpolicylab_dataloader_smoke
from .fake_world import FakeWorker, FakeWorld
from .gate import GateError, GateResult, check_program
from .ids import canonical_json, new_id, sha256, state_digest
from .metrics_core import bootstrap, paired_bootstrap, pass_at_k
from .monitors import EventMonitor, MonitorConfig, MonitorEvent, detect_events
from .program import (
    Program,
    ProgramBlock,
    ProgramError,
    compile_program,
    extract_source,
    parse_program,
)
from .report import build_report
from .stream import (
    NativeActionStream,
    read_stream,
    replay_prefix,
    stream_digest,
    write_stream,
)
from .taxonomy import RECOVERABLE, default_observability, is_recoverable, stage_for_api
from .version import GATE_VERSION, GRADER_VERSION, MONITOR_VERSION, PROTOCOL_VERSION, SCHEMA_VERSION
from .wire import WireClient, decode_message, encode_message, make_message, serve_unix

__all__ = [
    "GATE_VERSION",
    "GRADER_VERSION",
    "MONITOR_VERSION",
    "PROTOCOL_VERSION",
    "RECOVERABLE",
    "SCHEMA_VERSION",
    "Attempt",
    "AttemptKind",
    "CampaignLedger",
    "Candidate",
    "CandidateRole",
    "Checkpoint",
    "CheckpointKind",
    "Episode",
    "EventMonitor",
    "Failure",
    "FailureType",
    "FakeWorker",
    "FakeWorld",
    "GateError",
    "GateResult",
    "MonitorConfig",
    "MonitorEvent",
    "NativeActionStream",
    "Observability",
    "Outcome",
    "Program",
    "ProgramBlock",
    "ProgramError",
    "Stage",
    "Status",
    "Verdict",
    "VerdictRecord",
    "WireClient",
    "bootstrap",
    "build_report",
    "canonical_json",
    "check_program",
    "compile_program",
    "decode_message",
    "default_observability",
    "derive_attempt_outcome",
    "derive_episode_result",
    "detect_events",
    "encode_message",
    "export_robotwin_hdf5",
    "extract_source",
    "is_recoverable",
    "load_xpolicylab_hdf5",
    "make_message",
    "new_id",
    "paired_bootstrap",
    "parse_program",
    "pass_at_k",
    "read_stream",
    "replay_prefix",
    "serve_unix",
    "sha256",
    "stage_for_api",
    "state_digest",
    "stream_digest",
    "write_stream",
    "xpolicylab_dataloader_smoke",
]
