#!/usr/bin/env python3
"""Persistent CaP program development, native full-case validation and release.

All commands resume an existing session by default. A repair must name its
parent revision; evaluations execute its exact bundle on every frozen case.
"""
from __future__ import annotations

import argparse
import base64
import fcntl
import ipaddress
import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from fede.rsi.program import (
    ProgramSession,
    digest,
    evaluate,
    generation_source_names,
    load,
    write_new,
)


def parse_json_response(text: str) -> dict:
    import re
    candidates = [text.strip(), *re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)]
    for candidate in candidates:
        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(result, dict):
            return result
    raise ValueError("generator must return a JSON proposal")


def generation_context(session: ProgramSession, parent: str | None, extra: dict | None) -> dict:
    config = session.config
    context = session.repair_context(parent) if parent else {
        "task": config["task"], "cases": config["cases"], "contracts": config["contracts"],
        "initial_program_resources": config.get("generation_context", {}),
        "dependency_manifest": config["dependency_manifest"],
        "dependency_sources": {name: Path(config["dependency_manifest"][name]["path"]).read_text()
                               for name in generation_source_names(config)}}
    if config["backend"] == "eal":
        from fede.eal.offline_cap import CONTRACT
        context["api_contract"] = CONTRACT
        context["live_state_access"] = "run(api) begins by api.observe(); all world facts and robot knowledge are authorized"
    else:
        from tools.fede.aspire_data_engine import official_yaml_block
        from tools.fede.aspire_native_worker import public_api_documentation
        context["api_contract"] = public_api_documentation(agent_profile="offline_data_engine")
        context["official_task_prompt"] = official_yaml_block("prompt")
    context["additional_context"] = extra or {}
    context["mode"] = "hash_bound_repair" if parent else "bootstrap"
    context["required_output"] = ({"base_hash": context["base_hash"], "edits": [{"old": "unique exact parent snippet", "new": "replacement"}],
        "hypothesis": "one testable explanation", "evidence_refs": ["native receipt evidence_id from native_evidence"],
        "expected_effect": "physical prediction and counterevidence condition"} if parent else
        {"program": "complete executable Python source", "hypothesis": "initial plan"})
    from tools.fede.cap_agent_strategy import development_instructions
    context["agent_development_strategy"] = development_instructions(context)
    return context


def generation_provider_config(config: dict) -> dict:
    """Resolve a credential-free, explicit generation transport and controls.

    Legacy configurations retain Codex CLI/medium. API generation requires
    ``generation_provider={provider: openai-compatible, endpoint: ...}``;
    optional controls are reasoning_effort, thinking_type, api_key_env,
    allow_anonymous (loopback only), verify_tls, use_proxy, http_host and
    connect_to (verified HTTPS through an explicit loopback TCP forward).
    Canonical response aliases may be frozen in allowed_response_models.
    Repeated model/effort declarations must agree; effort is never translated.
    """
    supplied = config.get("generation_provider", {})
    if not isinstance(supplied, dict):
        raise ValueError("generation_provider must be an object")
    allowed = {"provider", "model", "endpoint", "api_key_env", "reasoning_effort", "thinking_type",
               "allow_anonymous", "verify_tls", "use_proxy", "http_host", "connect_to", "allowed_response_models"}
    if set(supplied) - allowed:
        raise ValueError("generation_provider has unsupported fields; credentials must use api_key_env")
    for key in config:
        if re.search(r"api[_-]?key|authorization|access[_-]?token|password|credentials|secret", str(key), re.IGNORECASE):
            raise ValueError("generation credentials must be supplied only through an environment variable")
    route = dict(supplied)
    name = route.get("provider", "codex-cli")
    if not isinstance(name, str) or name.replace("_", "-") not in {"codex-cli", "openai-compatible"}:
        raise ValueError("generation_provider.provider must be codex-cli or openai-compatible")
    route["provider"] = name.replace("_", "-")
    model = config.get("model", "gpt-6.1-sol")
    if not isinstance(model, str) or not model.strip() or model != model.strip():
        raise ValueError("generation model must be a nonempty string")
    if "model" in route and route["model"] != model:
        raise ValueError("generation_provider model differs from config model")
    route["model"] = model
    if "reasoning_effort" in route and "reasoning_effort" in config and route["reasoning_effort"] != config["reasoning_effort"]:
        raise ValueError("generation_provider reasoning_effort differs from config reasoning_effort")
    effort = route.get("reasoning_effort", config.get("reasoning_effort"))
    if route["provider"] == "codex-cli":
        if set(route) - {"provider", "model", "reasoning_effort"}:
            raise ValueError("Codex CLI generation does not accept API transport controls")
        if "deepseek" in model.lower():
            raise ValueError("DeepSeek requires an explicit openai-compatible generation_provider")
        effort = "medium" if effort is None else effort
    if effort is not None:
        if not isinstance(effort, str) or not effort.strip():
            raise ValueError("generation reasoning_effort must be a nonempty string")
        if route["provider"] == "openai-compatible" and effort not in {"none", "low", "high", "max"}:
            raise ValueError("openai-compatible reasoning_effort must be none, low, high or max; no automatic mapping")
        route["reasoning_effort"] = effort
    if route["provider"] == "codex-cli":
        return route
    endpoint = route.get("endpoint")
    if not isinstance(endpoint, str) or not endpoint.strip() or any(c.isspace() for c in endpoint):
        raise ValueError("openai-compatible generation requires an explicit endpoint")
    parsed = urlsplit(endpoint)
    if parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment:
        raise ValueError("generation endpoint must not contain credentials, query parameters or fragments")
    try:
        loopback = parsed.hostname == "localhost" or ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        loopback = False
    if not parsed.hostname or parsed.scheme not in {"http", "https"} or parsed.scheme == "http" and not loopback:
        raise ValueError("generation endpoint requires HTTPS or a loopback HTTP address")
    route["endpoint"] = endpoint.rstrip("/")
    for key, default in (("allow_anonymous", False), ("verify_tls", True), ("use_proxy", True)):
        if type(route.get(key, default)) is not bool:
            raise ValueError("generation_provider " + key + " must be boolean")
        route.setdefault(key, default)
    if route["allow_anonymous"] and not loopback:
        raise ValueError("anonymous generation is restricted to an explicit loopback endpoint")
    if not route["verify_tls"] and not loopback:
        raise ValueError("generation TLS verification may be disabled only on loopback")
    key_env = route.setdefault("api_key_env", "FEDE_API_KEY")
    if not isinstance(key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key_env):
        raise ValueError("api_key_env must name an environment variable, not contain a credential")
    if "thinking_type" in route and (not isinstance(route["thinking_type"], str) or route["thinking_type"] not in {"enabled", "disabled"}):
        raise ValueError("generation_provider thinking_type must be enabled or disabled")
    if "allowed_response_models" in route:
        models = route["allowed_response_models"]
        if (not isinstance(models, list) or not models
                or any(not isinstance(item, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:/+@-]*", item) for item in models)
                or len(set(models)) != len(models)):
            raise ValueError("allowed_response_models must be a nonempty list of exact model identifiers without wildcards")
    if "http_host" in route and (not isinstance(route["http_host"], str)
            or not re.fullmatch(r"[A-Za-z0-9.\-:\[\]]+", route["http_host"])):
        raise ValueError("generation_provider http_host must be a plain HTTP host")
    if "connect_to" in route:
        from fede.providers.openai_compatible import validate_connect_to
        route["connect_to"] = validate_connect_to(route["connect_to"])
        if route["connect_to"] is not None:
            if parsed.scheme != "https" or not route["verify_tls"]:
                raise ValueError("connect_to requires HTTPS with TLS verification enabled")
            if route.get("http_host", parsed.netloc) != parsed.netloc:
                raise ValueError("connect_to http_host must match the HTTPS endpoint authority")
            route["use_proxy"] = False
    return route


def _generation_backend(route: dict, timeout: float):
    if route["provider"] == "codex-cli":
        from fede.eal.offline_cap import CODEX_GENERATION_COMMAND
        from fede.providers.codex_cli import CodexCLIProvider
        return CodexCLIProvider(command=CODEX_GENERATION_COMMAND, model_id=route["model"], timeout_s=timeout)
    from fede.providers.base import ProviderError
    from fede.providers.openai_compatible import OpenAICompatibleProvider
    credential = os.environ.get(route["api_key_env"])
    if not credential and not route["allow_anonymous"]:
        raise ProviderError("missing credential environment variable: " + route["api_key_env"])
    if "thinking_type" not in route and os.getenv("FEDE_OPENAI_THINKING_TYPE") is not None:
        raise ValueError("generation_provider must explicitly freeze thinking_type instead of inheriting FEDE_OPENAI_THINKING_TYPE")
    provider = OpenAICompatibleProvider(endpoint=route["endpoint"], api_key=credential or "",
        timeout_s=timeout, verify_tls=route["verify_tls"], use_proxy=route["use_proxy"],
        http_host=route.get("http_host"), connect_to=route.get("connect_to"))
    # The reusable provider has legacy fallback environment variables. This
    # explicit route owns its one credential source, including anonymous use.
    provider.api_key = credential or None
    return provider


def _generation_identity(request: dict) -> dict:
    metadata = request.get("metadata", {})
    return {"model": request["model"],
        "reasoning_effort": metadata.get("reasoning_effort", "medium" if "generation_provider" not in metadata else None),
        **({"generation_provider": metadata["generation_provider"]} if "generation_provider" in metadata else {})}


def _verify_generation_response(response: dict, request: dict, directory: Path) -> None:
    route = request.get("metadata", {}).get("generation_provider", {})
    if route.get("provider") != "openai-compatible":
        return
    allowed = route.get("allowed_response_models", [request["model"]])
    check = {"requested_model": request["model"], "returned_model": response.get("model_id"),
        "allowed_response_models": allowed, "request_sha256": digest(request),
        "response_sha256": digest(response), "matched_frozen_model": response.get("model_id") in allowed}
    write_new(directory / "model_identity.json", check)
    if not check["matched_frozen_model"]:
        raise ValueError("generation response model is outside the frozen allowed_response_models; pin exact aliases before dispatch")


def generate(session: ProgramSession, *, parent: str | None, context_path: Path | None, request_id: str | None) -> tuple[dict, dict]:
    from fede.providers.base import GenerationRequest
    from fede.providers.reliable import ReliableProvider
    session.verify_dependencies()
    if session.learning.revisions and parent is None:
        raise ValueError("existing session requires an explicit champion or exploration parent before model dispatch")
    if parent is not None:
        session.bundle(parent)
    remaining = min(session.learning.remaining_budget("wall_seconds"), session.runtime.remaining())
    config = session.config
    route = generation_provider_config(config)
    request_id = request_id or "request_" + uuid.uuid4().hex
    if not request_id or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in request_id):
        raise ValueError("request-id must be a safe identifier")
    directory = session.root / "generation" / request_id
    if (directory / "response.json").is_file():
        response = load(directory / "response.json")
        registration = load(directory / "registration.json")
        if registration["parent_revision_id"] != parent:
            raise ValueError("request-id belongs to another parent")
        costs = {"provider_calls": response.get("provider_attempt_count", 1),
                 "wall_seconds": response.get("generation_wall_seconds", response.get("latency_s", 0.))}
        if response.get("usage_is_exact") is True:
            costs.update(input_tokens=response["usage"].get("input_tokens", 0),
                         output_tokens=response["usage"].get("output_tokens", 0))
        settlement = session.learning.settle_costs(request_id, costs)
        write_new(directory / "settlement.json", settlement)
        original_request = load(directory / "request.json")
        if config.get("generation_provider") is not None and original_request.get("metadata", {}).get("generation_provider") != route:
            raise ValueError("saved generation provider differs from the frozen configuration")
        _verify_generation_response(response, original_request, directory)
        return parse_json_response(response["text"]), {"request_id": request_id, "response_sha256": digest(response),
            "request_sha256": digest(original_request), "usage_is_exact": response.get("usage_is_exact"),
            **_generation_identity(original_request)}
    if directory.exists():
        raise ValueError("prior provider request has unknown/failed outcome; inspect it before an explicit new request")
    if remaining <= 0 or session.learning.remaining_budget("provider_calls") < 1:
        raise ValueError("insufficient session budget for generation and finalization")
    extra = load(context_path) if context_path else None
    context = generation_context(session, parent, extra)
    content = [{"type": "text", "text": json.dumps(context, ensure_ascii=False, allow_nan=False)}]
    for evidence in context.get("native_evidence", []):
        for image_path in evidence["attached_images"]:
            path = Path(image_path)
            mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
            content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()}})
    timeout = min(float(config.get("generation_timeout_seconds", 600.)), float(remaining))
    request = GenerationRequest(model=route["model"], max_output_tokens=int(config.get("max_output_tokens_per_call", 8192)),
        messages=({"role": "system", "content": "You are FEDE's offline Data Engine program developer. All world facts, native predicates and authored controllers are authorized read inputs. Keep native physical actions and frozen graders. Return only the requested JSON. A repair must modify the complete supplied parent using exact hash-bound localized edits; preserve previous successes. Never reset or teleport simulator state."},
                  {"role": "user", "content": content}),
        metadata={**{key: route[key] for key in ("reasoning_effort", "thinking_type") if key in route},
                  "generation_provider": route, "request_id": request_id,
                  "no_external_io": True, "execution_tooling": False})
    provider = _generation_backend(route, timeout)
    # Requests are durable before dispatch; ambiguous calls are not replayed.
    directory.mkdir(parents=True, exist_ok=False)
    write_new(directory / "registration.json", {"request_id": request_id, "parent_revision_id": parent,
        "protocol_hash": session.protocol_hash, "status": "submitted", "timeout_seconds": timeout})
    write_new(directory / "request.json", request.as_dict())
    runtime = session.scoped_runtime("requests", request_id, limit_s=timeout)
    provider = ReliableProvider(provider, directory / "provider_requests", deadline=runtime.deadline,
        observer=lambda actual_id, actual_root: runtime.register_work("provider", actual_id, actual_root))
    started = time.monotonic()
    try:
        with runtime.phase("repair" if parent else "generate", request_id=request_id):
            response = provider.generate(request)
    except Exception as exc:
        if isinstance(exc, OSError) and exc.errno == 122:
            raise
        session.learning.settle_costs(request_id, {"provider_calls": getattr(provider, "last_attempt_count", 1), "wall_seconds": time.monotonic() - started})
        write_new(directory / "failure.json", {"status": "unknown" if "timeout" in type(exc).__name__.lower() else "failed",
            "error_type": type(exc).__name__, "error": str(exc), "automatic_replay": False})
        runtime.finalize(status="aborted", reason=type(exc).__name__ + ": " + str(exc))
        raise
    elapsed = time.monotonic() - started
    data = response.as_dict()
    data.update(generation_wall_seconds=elapsed, provider_attempt_count=getattr(provider, "last_attempt_count", 1))
    write_new(directory / "response.json", data)
    costs = {"provider_calls": getattr(provider, "last_attempt_count", 1), "wall_seconds": elapsed}
    if data.get("usage_is_exact") is True:
        costs.update(input_tokens=response.input_tokens, output_tokens=response.output_tokens)
    settlement = session.learning.settle_costs(request_id, costs)
    write_new(directory / "settlement.json", settlement)
    runtime.finalize()
    session.runtime.checkpoint("generation_settled:" + request_id)
    _verify_generation_response(data, request.as_dict(), directory)
    return parse_json_response(response.text), {"request_id": request_id, "response_sha256": digest(data),
        "request_sha256": digest(request.as_dict()), "usage_is_exact": data.get("usage_is_exact"),
        **_generation_identity(request.as_dict())}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    sub = result.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="freeze configuration and full case matrix")
    init.add_argument("--config", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    develop = sub.add_parser("develop", help="bootstrap once, then apply an explicit parent-bound repair")
    develop.add_argument("--session", type=Path, required=True)
    parent = develop.add_mutually_exclusive_group()
    parent.add_argument("--parent")
    parent.add_argument("--parent-policy", choices=("champion", "exploration", "release"),
                        help="explicitly select a registered head; never defaults to latest")
    source = develop.add_mutually_exclusive_group(required=True)
    source.add_argument("--program", type=Path)
    source.add_argument("--proposal", type=Path)
    source.add_argument("--generate", action="store_true")
    develop.add_argument("--context", type=Path)
    develop.add_argument("--request-id")
    for name in ("evaluate", "freeze", "resume", "status", "retain-exploration", "clear-exploration", "activate-release"):
        command = sub.add_parser(name)
        command.add_argument("--session", type=Path, required=True)
        if name in {"evaluate", "freeze", "retain-exploration", "activate-release"}:
            command.add_argument("--revision", required=True)
        if name in {"retain-exploration", "clear-exploration", "activate-release"}:
            command.add_argument("--reason", required=True)
        if name == "retain-exploration":
            command.add_argument("--evidence-ref", action="append", required=True)
    # The outer AgentRound/archive commands share this entry point without
    # coupling their experiment protocol to program-development seed rules.
    try:
        from tools.fede import cap_round_commands
    except ImportError:
        cap_round_commands = None
    if cap_round_commands is not None:
        cap_round_commands.add_subparsers(sub)
    return result


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    if args.command not in {"init", "develop", "evaluate", "freeze", "resume", "status", "retain-exploration", "clear-exploration", "activate-release"}:
        from tools.fede.cap_round_commands import dispatch
        return dispatch(args)
    directory = args.output if args.command == "init" else args.session
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".session.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = load(args.config) if args.command == "init" else None
        if config is not None:
            generation_provider_config(config)
        session = ProgramSession(directory, config)
        if args.command in {"init", "resume", "status"}:
            value = session.status()
            if args.command == "resume":
                value["runtime_reconciliation"] = session.runtime.reconcile_tree()
        elif args.command == "evaluate":
            value = evaluate(session, args.revision)
        elif args.command == "freeze":
            value = session.freeze(args.revision)
        elif args.command == "retain-exploration":
            value = session.retain_exploration(args.revision, reason=args.reason, evidence_refs=args.evidence_ref)
        elif args.command == "clear-exploration":
            value = session.clear_exploration(reason=args.reason)
        elif args.command == "activate-release":
            value = session.activate_release(args.revision, reason=args.reason)
        else:
            if args.parent_policy:
                args.parent = session.select_parent(args.parent_policy)
            provenance = ({"parent_selection": {"policy": args.parent_policy, "revision_id": args.parent}}
                          if args.parent_policy else None)
            proposal = load(args.proposal) if args.proposal else None
            program = args.program.read_text() if args.program else None
            if args.generate:
                generated, provenance = generate(session, parent=args.parent, context_path=args.context, request_id=args.request_id)
                if args.parent_policy:
                    provenance["parent_selection"] = {"policy": args.parent_policy, "revision_id": args.parent}
                if args.parent:
                    proposal = generated
                else:
                    program = generated.get("program")
                    provenance["hypothesis"] = generated.get("hypothesis", "model bootstrap")
            value = session.add_revision(program=program, parent_revision_id=args.parent, proposal=proposal, provenance=provenance)
    print(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
