"""Load hash-bound external reviews of explicitly allowed public training files.

This validates provenance and selected quoted returns, not a reviewer's derived
geometry or physical conclusions. It never opens a heldout or simulator file.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

SCHEMA = "fede.aspire.public_receiver_geometry_evidence.v1"
SOURCE_SCHEMA = "fede.aspire.public_source_review.v1"
STATIC_SCHEMA = "fede.aspire.static_source_review.v1"
_FIELDS = {"schema", "scope", "revision_id", "seed", "source", "public_feedback", "result",
           "public_returns", "reconstruction", "retention_context", "secondary_state_issue", "limitations"}
_REVISION = re.compile(r"r\d{3,}_[0-9a-f]{12}")
_STATUS = (
    "External reviewer material, not model-observed facts or a certified skill. "
    "File hashes, current repair-source binding and explicitly listed public-return checks were verified. "
    "Derived arithmetic, branch reconstruction, semantic labels and causal interpretations remain reviewer claims; "
    "they are not native object poses, physical contact/collision truth or proof of task success. "
    "Use the original source and public trace to assess those claims."
)


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _hash(value) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"(?:sha256:)?[0-9a-f]{64}", value):
        raise ValueError("public review requires a SHA-256 digest")
    return value if value.startswith("sha256:") else "sha256:" + value


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field in public review material")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError("nonfinite JSON number in public review material")


def _json(data):
    return json.loads(data, object_pairs_hook=_object, parse_constant=_invalid_number)


def _resolve(value, project_root: Path) -> Path:
    if not isinstance(value, str) or not value or ".." in Path(value).parts:
        raise ValueError("invalid public-review path")
    path = Path(value)
    return (path if path.is_absolute() else project_root / path).resolve()


def _reference(record, kind, project_root, roots, revision, seed, *, static_paths=()):
    if not isinstance(record, dict) or not {"path", "sha256"} <= record.keys():
        raise ValueError("public review file reference needs path and sha256")
    path = _resolve(record["path"], project_root)
    owners = [root for root in roots if path.is_relative_to(root)]
    if not owners:
        raise ValueError("public review reference is outside explicit training campaigns")
    root = max(owners, key=lambda item: len(item.parts))
    relative = path.relative_to(root)
    program = Path("revisions") / revision / "program.py"
    attempt = Path("revisions") / revision / "train" / f"seed_{seed:03d}"
    if kind == "source":
        allowed = relative == program
    elif kind in {"static_error", "static_result"}:
        allowed = path in static_paths
    elif kind in {"public_feedback", "result"}:
        allowed = relative == attempt / f"{kind}.json"
    else:
        allowed = (relative.parent == attempt / "media"
                   and relative.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
    if not allowed:
        raise ValueError("public review reference is not an allowed program/train artifact")
    if not path.is_file():
        raise ValueError("public review referenced file is missing")
    data = path.read_bytes()
    digest = _digest(data)
    if digest != _hash(record["sha256"]):
        raise ValueError("public review referenced file hash mismatch")
    return path, data, {"kind": kind, "path": str(path), "sha256": digest}


def _static_source_binding(source_path, source_raw, revision):
    """Bind a static error to its registered source and exact generating call.

    Read only public registration/proposal/validator records. Never infer the call
    number from revision order, and never open a caller-selected generation path.
    """
    root = source_path.parents[2]
    references = []

    def safe_path(relative):
        path = root
        for part in Path(relative).parts:
            if part in {".", ".."} or Path(part).is_absolute():
                raise ValueError("invalid static-review registration path")
            path /= part
            if path.is_symlink():
                raise ValueError("symlink in static-review registration path")
        return path

    def read(relative, kind):
        path = safe_path(relative)
        if not path.is_file():
            raise ValueError("static review requires registered source/provenance artifacts")
        raw = path.read_bytes()
        value = _json(raw)
        if not isinstance(value, dict):
            raise ValueError("static registration artifact must be a JSON object")  # noqa: TRY004 - malformed artifact
        references.append({"kind": kind, "path": str(path), "sha256": _digest(raw)})
        return value, raw

    def ledger_hash(value):
        # Same public canonical representation as TaskDebugSession; no state file.
        return _digest(json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode())

    protocol, _ = read("learning/protocol.json", "static_protocol")
    row, _ = read(f"learning/revisions/{revision}.json", "static_registration")
    if (protocol.get("schema") != "fede.task_debug.protocol.v1"
            or not isinstance(protocol.get("protocol"), dict)
            or protocol.get("protocol_hash") != ledger_hash(protocol["protocol"])):
        raise ValueError("static review protocol hash mismatch")
    source, hypothesis = row.get("source"), row.get("hypothesis")
    version = int(revision.split("_", 1)[0][1:])
    identity = {"task": row.get("task"), "protocol_hash": protocol["protocol_hash"],
                "version": row.get("version"), "source": source, "hypothesis": hypothesis,
                "parent_revision_id": row.get("parent_revision_id")}
    revision_hash = ledger_hash(identity)
    if (row.get("revision_id") != revision or type(row.get("version")) is not int
            or row["version"] != version or row.get("revision_hash") != revision_hash
            or revision_hash[7:19] != revision.split("_", 1)[1]
            or row.get("task") != protocol["protocol"].get("task")
            or not isinstance(source, str) or not source.strip()
            or row.get("source_hash") != _digest(source.encode())
            or source_raw != (source + "\n").encode() or not isinstance(hypothesis, dict)):
        raise ValueError("static review registered source/revision hash mismatch")
    prefix = f"revisions/{revision}"
    provenance, _ = read(prefix + "/provenance.json", "static_provenance")
    generation = provenance.get("generation")
    if (not isinstance(generation, str) or not Path(generation).is_absolute()
            or ".." in Path(generation).parts
            or Path(generation).parent.resolve() != root / "generation"
            or not re.fullmatch(r"call_\d{3,}", Path(generation).name)
            or provenance.get("source_sha256") != _digest(source_raw)):
        raise ValueError("static review generation provenance mismatch")
    call = "generation/" + Path(generation).name
    revision_proposal, _ = read(prefix + "/proposal.json", "static_revision_proposal")
    generation_proposal, _ = read(call + "/proposal.json", "static_generation_proposal")
    generation_hypothesis = {key: value for key, value in hypothesis.items()
                            if key not in {"static_validation", "retention_contract_validation"}}
    if (not _equal(revision_proposal, hypothesis)
            or not _equal(generation_proposal, generation_hypothesis)
            or generation_proposal.get("program") != source):
        raise ValueError("static review proposal/source registration mismatch")
    revision_error, revision_error_raw = read(prefix + "/static_error.json", "static_revision_error")
    generation_error, error_raw = read(call + "/static_error.json", "static_generation_error")
    validation = hypothesis.get("static_validation", {})
    if (not isinstance(validation, dict) or validation.get("passed") is not False
            or revision_error_raw != error_raw or generation_error.get("physical_execution_started") is not False
            or not _equal(validation.get("error"), revision_error)):
        raise ValueError("static review validator error/source mismatch")
    contract_error = (revision_error if revision_error.get("type") == "RetentionContractRejected"
                      else revision_error.get("retention_contract_error"))
    contract = hypothesis.get("retention_contract_validation")
    if contract is not None:
        receipt, receipt_raw = read(call + "/retention_contract_receipt.json", "static_generation_contract")
        revision_receipt, revision_receipt_raw = read(prefix + "/retention_contract_receipt.json", "static_revision_contract")
        if (not isinstance(contract, dict) or type(contract.get("passed")) is not bool
                or receipt_raw != revision_receipt_raw or not _equal(receipt, revision_receipt)
                or contract.get("receipt_sha256") != _digest(receipt_raw)
                or receipt.get("schema") != "fede.aspire.retention-contract.v1"
                or receipt.get("physical_execution_started") is not False
                or receipt.get("source_sha256") != row["source_hash"]
                or receipt.get("source_artifact_sha256") != _digest(source_raw)
                or receipt.get("passed") is not contract["passed"]
                or receipt.get("spec_sha256") != contract.get("spec_sha256")
                or receipt.get("suite_sha256") != contract.get("suite_sha256")):
            raise ValueError("static review retention receipt/source mismatch")
        for key in ("spec_sha256", "suite_sha256"):
            _hash(contract.get(key))
        if ((contract["passed"] is False and not isinstance(contract_error, dict))
                or (contract_error is not None and
                    (not isinstance(contract_error, dict) or contract["passed"] is not False
                     or contract_error.get("receipt_sha256") != _digest(receipt_raw)))):
            raise ValueError("static review retention rejection linkage mismatch")
    elif contract_error is not None:
        raise ValueError("static review retention rejection lacks a registered receipt")
    train = safe_path(prefix + "/train")
    if (train.exists() and any(train.iterdir())) or any(
            safe_path(prefix + "/" + part).exists() for part in ("selection", "test", "heldout")):
        raise ValueError("static review revision has physical attempt artifacts")
    episodes = safe_path("learning/episodes")
    if episodes.exists():
        for path in episodes.iterdir():
            if not re.fullmatch(r"td_[0-9a-f]{16}_ep\d{5,}\.json", path.name):
                raise ValueError("unexpected static-review episode registration filename")
            episode, _ = read("learning/episodes/" + path.name, "episode_registration_metadata")
            if episode.get("revision_id") == revision:
                raise ValueError("static review revision has a registered physical episode")
    return {root / prefix / "static_error.json", root / call / "static_error.json"}, {
        "revision_id": revision, "revision_hash": revision_hash,
        "source_sha256": row["source_hash"], "source_artifact_sha256": _digest(source_raw),
        "generation": str(root / call), "error_sha256": _digest(error_raw),
        "references": references, "registered_policy_attempts_for_revision": 0,
        "scope": "Protocol/revision hashes, source, generating-call provenance, proposal, static error "
                 "and optional retention receipt checked; no controller or contract function executed. "
                 "Episode registration metadata checked without native observation or state files.",
    }


def _pointer(document, pointer, *, static=False):
    allowed_prefix = (isinstance(pointer, str) and
                      (pointer.startswith("/calls/") or (static and pointer in {"/error", "/type", "/physical_execution_started"})))
    if not allowed_prefix:
        raise ValueError("public return pointer must address public calls")
    value = document
    for part in pointer[1:].split("/"):
        if re.search(r"~(?![01])", part):
            raise ValueError("invalid JSON pointer escape")
        part = part.replace("~1", "/").replace("~0", "~")
        try:
            if isinstance(value, list):
                if not re.fullmatch(r"0|[1-9]\d*", part):
                    raise ValueError("invalid JSON pointer array index")
                value = value[int(part)]
            elif isinstance(value, dict):
                value = value[part]
            else:
                raise ValueError("public return pointer does not resolve")  # noqa: TRY004 - malformed artifact
        except (KeyError, IndexError) as exc:
            raise ValueError("public return pointer does not resolve") from exc
    return value


def _equal(left, right):
    # JSON equality must not equate True with 1; numeric int/float equality is OK.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right


def load_public_review(path, expected_sha256, *, project_root, campaign_roots,
                       repair_targets, max_chars=32000, policy="required"):
    """Return an explicitly labeled review body and its narrow verification receipt.

    ``repair_targets`` must be the caller's already provenance-validated targets.
    This loader matches their exact source path/hash. Static reviews additionally
    verify their own public registration and generating-call provenance.
    The explicit matching-source policy may omit a valid obsolete review, but
    only after all referenced artifacts and quoted public returns are checked.
    """
    if policy not in ("required", "matching_source_only"):
        raise ValueError("public review policy must be required or matching_source_only")
    if type(max_chars) is not int or not 0 < max_chars <= 32000:
        raise ValueError("public review max_chars must be between 1 and 32000")
    project_root = Path(project_root).resolve()
    review_path = _resolve(str(path), project_root)
    with review_path.open("rb") as stream:
        data = stream.read(max_chars * 4 + 1)
    if len(data) > max_chars * 4 or len(data.decode("utf-8")) > max_chars:
        raise ValueError("public review exceeds character budget; no truncation")
    if _digest(data) != _hash(expected_sha256):
        raise ValueError("public review document hash mismatch")
    review = _json(data)
    if not isinstance(review, dict) or set(review) != _FIELDS or review["schema"] not in (SCHEMA, SOURCE_SCHEMA, STATIC_SCHEMA):
        raise ValueError("unsupported or malformed public review schema")
    revision, seed = review["revision_id"], review["seed"]
    if not isinstance(revision, str) or not _REVISION.fullmatch(revision):
        raise ValueError("invalid public review revision")
    if type(seed) is not int or not 101 <= seed <= 125:
        raise ValueError("public review must use a permitted training seed")
    if (not isinstance(review["scope"], str) or not isinstance(review["public_returns"], list)
            or not isinstance(review["limitations"], list)
            or not all(isinstance(item, str) for item in review["limitations"])
            or not all(isinstance(review[key], dict) for key in
                       ("reconstruction", "retention_context", "secondary_state_issue"))):
        raise ValueError("malformed public review field types")
    roots = [Path(root).resolve() for root in campaign_roots]
    refs, contents, paths = [], {}, {}
    static_paths, static_binding = (), None
    reference_kinds = ("source", "static_error", "static_result") if review["schema"] == STATIC_SCHEMA else ("source", "public_feedback", "result")
    for field, kind in zip(("source", "public_feedback", "result"), reference_kinds):
        ref_path, raw, receipt = _reference(review[field], kind, project_root, roots, revision, seed,
                                            static_paths=static_paths)
        paths[field], contents[field] = ref_path, raw
        refs.append(receipt)
        if field == "source" and review["schema"] == STATIC_SCHEMA:
            static_paths, static_binding = _static_source_binding(ref_path, raw, revision)
    if review["schema"] != STATIC_SCHEMA and paths["public_feedback"].parent != paths["result"].parent:
        raise ValueError("public feedback and result must describe the same training attempt")
    if review["schema"] != STATIC_SCHEMA and paths["public_feedback"].parents[2] != paths["source"].parent:
        raise ValueError("public review source and attempt must belong to the same revision")
    matching = [target for target in repair_targets if isinstance(target, dict)
                and isinstance(target.get("source_path"), str)
                and _resolve(target["source_path"], project_root) == paths["source"]
                and target.get("source_sha256") == refs[0]["sha256"]]
    context = review["retention_context"]
    has_image = "fresh_image" in context or "fresh_image_sha256" in context
    if has_image:
        image_path, _, image_receipt = _reference(
            {"path": context.get("fresh_image"), "sha256": context.get("fresh_image_sha256")},
            "image", project_root, roots, revision, seed)
        if image_path.parent != paths["public_feedback"].parent / "media":
            raise ValueError("public review image must belong to the same training attempt")
        refs.append(image_receipt)
    feedback, result = _json(contents["public_feedback"]), _json(contents["result"])
    if not isinstance(feedback, dict) or not isinstance(result, dict):
        raise ValueError("public feedback and result must be JSON objects")  # noqa: TRY004 - malformed artifact
    if ((review["schema"] != STATIC_SCHEMA and "seed" in result and not _equal(result["seed"], seed))
            or ("program_hash" in result and result["program_hash"] != refs[0]["sha256"])):
        raise ValueError("public result seed or program identity mismatch")
    for key in ("execution_complete", "infrastructure_failure", "native_success"):
        if key in review["result"] and not _equal(review["result"][key], result.get(key)):
            raise ValueError("public review result value mismatch")
    if "terminal_error" in review["result"] and not _equal(review["result"]["terminal_error"], result.get("error")):
        raise ValueError("public review terminal error mismatch")
    checks = []
    for quote in review["public_returns"]:
        if not isinstance(quote, dict) or set(quote) != {"pointer", "role", "value"} or not isinstance(quote["role"], str):
            raise ValueError("malformed public return quote")
        actual = _pointer(feedback, quote["pointer"], static=review["schema"] == STATIC_SCHEMA)
        stated = quote["value"]
        subset = (isinstance(stated, list) and bool(stated)
                  and all(isinstance(row, dict) and set(row) == {"output_index", "score"} for row in stated))
        if subset:
            seen = set()
            for row in stated:
                index = row["output_index"]
                if (type(index) is not int or index in seen or not isinstance(actual, list)
                        or not 0 <= index < len(actual) or not isinstance(actual[index], dict)
                        or "score" not in actual[index] or not _equal(actual[index]["score"], row["score"])):
                    raise ValueError("public return selected score mismatch")
                seen.add(index)
            scope = "selected_output_indices_and_scores_only; mask arrays and other fields not compared"
        else:
            if not _equal(actual, stated):
                raise ValueError("public return quoted value mismatch")
            scope = "exact_value_at_pointer"
        checks.append({"pointer": quote["pointer"], "scope": scope})
    evidence_id = "external-review:" + _digest(data)[7:]
    receipt = {"schema": "fede.aspire.public_review_receipt.v1", "review_path": str(review_path),
               "review_sha256": _digest(data), "review_schema": review["schema"], "review_chars": len(data.decode("utf-8")),
               "max_chars": max_chars, "truncated": False, "references": refs,
               "review_source": {"source_path": str(paths["source"]), "source_sha256": refs[0]["sha256"]},
               "current_repair_match": None, "evidence_id": evidence_id, "policy": policy,
               "verified_public_returns": checks, "derivations_or_physical_claims_verified": False,
               "selection_or_heldout_read": False}
    if static_binding is not None:
        receipt["static_source_binding"] = static_binding
    if not matching:
        if policy == "required":
            raise ValueError("public review source does not match a validated current repair target")
        if not repair_targets or any(not isinstance(target, dict) or not isinstance(target.get("source_path"), str)
                                     or not isinstance(target.get("source_sha256"), str) for target in repair_targets):
            raise ValueError("matching_source_only requires validated current repair targets")
        receipt.update(status="skipped_source_mismatch", injected=False,
            current_repair_sources=[{"source_path": str(_resolve(target["source_path"], project_root)),
                                     "source_sha256": _hash(target["source_sha256"])} for target in repair_targets],
            registration_scope="Review document, references and quoted returns verified; current repair source differs. "
                               "Review content was omitted. Caller-provided target ledgers were not reread; "
                               "static review registration was separately verified when applicable.")
        return None, receipt
    receipt.update(status="applied", injected=True,
        current_repair_match={"source_path": str(paths["source"]), "source_sha256": refs[0]["sha256"]},
        registration_scope=("Exact source path/hash matched caller-provided validated repair_targets; "
                            + ("static review registration and generating-call provenance independently checked."
                               if static_binding else "ledgers not reread.")))
    protocol = {key: _json(json.dumps(matching[0][key])) for key in
                ("source_tool_protocol", "current_tool_protocol", "tool_protocol_transition")
                if key in matching[0]}
    body = {"kind": "external_static_failure_review" if review["schema"] == STATIC_SCHEMA else "external_public_review",
            "evidence_id": evidence_id,
            "epistemic_status": _STATUS, "review": review,
            "tool_protocol_provenance": {
                **protocol,
                "scope": "Copied from the matched validated repair target. This review describes its source training attempt; "
                         "it is not an outcome of a newer tool protocol, grasping scope or repaired program.",
                "protocol_metadata_available": bool(protocol)}}
    return body, receipt
