"""Direct HTTPS forwarding with CPU socket/TLS doubles; no live API requests."""
from __future__ import annotations

import copy
import io
import json
import ssl
from types import SimpleNamespace

import pytest

from fede.providers import openai_compatible as module
from fede.providers.base import BusyError, GenerationRequest, ProviderError
from tools.fede import run_cap_continuous as cli

ENDPOINT = "https://llm.example.com/plan/v1/chat/completions"
CONNECT_TO = {"host": "127.0.0.1", "port": 18443}


def _socket_transport(monkeypatch, *, status=200, tls_error=None):
    observed = {"sent": [], "socket_destinations": [], "sni": [], "closed": 0}
    data = {"model": "deepseek-v4-1-flash-261017", "choices": [{"message": {"content": "ok"}}],
            "usage": {"prompt_tokens": 31, "completion_tokens": 7}}
    body = json.dumps(data).encode()

    class Socket:
        def setsockopt(self, *args):
            pass

        def sendall(self, content):
            observed["sent"].append(bytes(content))

        def makefile(self, *args):
            return io.BytesIO(f"HTTP/1.1 {status} fixture\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)

        def close(self):
            observed["closed"] += 1

    socket = Socket()

    def connect(destination, timeout, source_address):
        observed["socket_destinations"].append((destination, timeout, source_address))
        return socket

    def wrap_socket(raw, *, server_hostname):
        assert raw is socket
        observed["sni"].append(server_hostname)
        if tls_error is not None:
            raise tls_error
        return raw

    context = SimpleNamespace(check_hostname=True, verify_mode=ssl.CERT_REQUIRED,
                              post_handshake_auth=False, wrap_socket=wrap_socket)
    observed["context"] = context
    monkeypatch.setattr(module.socket, "create_connection", connect)
    monkeypatch.setattr(module, "_verified_tls_context", lambda: context)
    for name in ("urlopen", "build_opener"):
        monkeypatch.setattr(module, name, lambda *a, **kw: pytest.fail("tunnel must bypass urllib/proxies"))
    monkeypatch.setattr(module.ssl, "_create_unverified_context",
                        lambda *a, **kw: pytest.fail("remote TLS must be verified"))
    return observed


@pytest.mark.parametrize("authority", ["llm.example.com", "llm.example.com:443", "llm.example.com:9443"])
def test_connect_to_preserves_host_sni_payload_and_bypasses_proxies(monkeypatch, authority):
    observed = _socket_transport(monkeypatch)
    for name in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.setenv(name, "http://proxy.invalid:9999")
    monkeypatch.delenv("FEDE_OPENAI_THINKING_TYPE", raising=False)
    provider = module.OpenAICompatibleProvider(endpoint=f"https://{authority}/plan/v1/chat/completions",
        api_key="cpu-fixture-credential", timeout_s=29., connect_to=CONNECT_TO, use_proxy=True)
    request = GenerationRequest(model="deepseek-v4.1-flash", max_output_tokens=32768,
        messages=({"role": "user", "content": "Return an action."},), temperature=.1, top_p=.95,
        metadata={"thinking_type": "enabled", "reasoning_effort": "max", "response_format": "json_object"})
    response = provider.generate(request)
    header, body = b"".join(observed["sent"]).split(b"\r\n\r\n", 1)
    assert header.startswith(b"POST /plan/v1/chat/completions HTTP/1.1\r\n")
    assert f"\r\nHost: {authority}\r\n".encode() in header + b"\r\n"
    assert b"127.0.0.1" not in header
    assert observed["socket_destinations"] == [(("127.0.0.1", 18443), 29., None)]
    assert observed["sni"] == ["llm.example.com"]
    assert provider.use_proxy is False and provider.verify_tls is True
    assert observed["context"].check_hostname is True
    assert observed["context"].verify_mode == ssl.CERT_REQUIRED
    assert observed["closed"] == 1
    assert json.loads(body) == {"model": "deepseek-v4.1-flash", "max_tokens": 32768,
        "messages": [{"role": "user", "content": "Return an action."}], "temperature": .1, "top_p": .95,
        "thinking": {"type": "enabled"}, "reasoning_effort": "max", "response_format": {"type": "json_object"}}
    assert response.text == "ok" and response.input_tokens == 31 and response.output_tokens == 7


@pytest.mark.parametrize("invalid", [
    {}, {"host": "127.0.0.1"}, {"host": "127.0.0.1", "port": 18443, "proxy": True},
    {"host": "example.com", "port": 18443}, {"host": "0.0.0.0", "port": 18443},
    {"host": "127.0.0.1.evil.invalid", "port": 18443}, {"host": 127, "port": 18443},
    {"host": "127.0.0.1", "port": 0}, {"host": "127.0.0.1", "port": 65536},
    {"host": "127.0.0.1", "port": True}, {"host": "127.0.0.1", "port": "18443"},
    "127.0.0.1:18443",
])
def test_invalid_connect_to_rejected_by_provider_and_route(invalid):
    with pytest.raises(ValueError, match="connect_to"):
        module.OpenAICompatibleProvider(endpoint=ENDPOINT, api_key="cpu-fixture", connect_to=invalid)
    with pytest.raises(ValueError, match="connect_to"):
        cli.generation_provider_config(_config(connect_to=invalid))


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "127.0.0.2", "::1"])
def test_connect_to_accepts_only_explicit_loopback_destinations(host):
    source = {"host": host, "port": 18443}
    assert module.validate_connect_to(source) == source
    assert module.validate_connect_to(source) is not source


@pytest.mark.parametrize("kwargs", [
    {"verify_tls": False}, {"endpoint": "http://llm.example.com/plan/v1"},
    {"http_host": "different.invalid"},
])
def test_tunnel_cannot_disable_tls_or_replace_remote_host(kwargs):
    arguments = {"endpoint": ENDPOINT, "api_key": "cpu-fixture", "connect_to": CONNECT_TO, **kwargs}
    with pytest.raises(ValueError):
        module.OpenAICompatibleProvider(**arguments)
    with pytest.raises(ValueError):
        cli.generation_provider_config(_config(**kwargs))


@pytest.mark.parametrize("status, error", [(429, BusyError), (503, BusyError), (403, ProviderError), (302, ProviderError)])
def test_tunnel_keeps_http_error_accounting_without_redirecting(monkeypatch, status, error):
    observed = _socket_transport(monkeypatch, status=status)
    provider = module.OpenAICompatibleProvider(endpoint=ENDPOINT, api_key="cpu-fixture", connect_to=CONNECT_TO)
    with pytest.raises(error) as raised:
        provider.generate(GenerationRequest(model="deepseek-fixture"))
    assert raised.value.__cause__.code == status
    assert len(observed["socket_destinations"]) == 1 and observed["closed"] == 1


def test_tunnel_does_not_suppress_certificate_verification_failure(monkeypatch):
    error = ssl.SSLCertVerificationError("CPU fixture verification rejection")
    observed = _socket_transport(monkeypatch, tls_error=error)
    provider = module.OpenAICompatibleProvider(endpoint=ENDPOINT, api_key="cpu-fixture", connect_to=CONNECT_TO)
    with pytest.raises(ProviderError, match="certificate verification") as raised:
        provider.generate(GenerationRequest(model="deepseek-fixture"))
    assert raised.value.__cause__ is error
    assert observed["sni"] == ["llm.example.com"] and observed["closed"] == 1


@pytest.mark.parametrize("default_cafile", [None, "/fixture/default-ca.pem"])
def test_tls_context_uses_system_ca_when_project_default_is_missing(monkeypatch, default_cafile):
    calls = []
    monkeypatch.setattr(module.ssl, "get_default_verify_paths", lambda: SimpleNamespace(cafile=default_cafile))
    context = object()
    monkeypatch.setattr(module.ssl, "create_default_context", lambda **kw: calls.append(kw) or context)
    assert module._verified_tls_context() is context
    assert calls == ([{"cafile": "/etc/ssl/certs/ca-certificates.crt"}] if default_cafile is None else [{}])


def _config(**changes):
    route = {"provider": "openai-compatible", "endpoint": ENDPOINT, "api_key_env": "FEDE_TUNNEL_FIXTURE_KEY",
             "connect_to": copy.deepcopy(CONNECT_TO), "thinking_type": "enabled", "reasoning_effort": "max",
             **changes}
    return {"model": "deepseek-v4.1-flash", "reasoning_effort": "max", "generation_provider": route}


def test_generation_route_freezes_and_forwards_tunnel_settings(monkeypatch):
    monkeypatch.setenv("FEDE_TUNNEL_FIXTURE_KEY", "cpu-fixture-credential")
    settings = _config(use_proxy=True)
    route = cli.generation_provider_config(settings)
    assert route["connect_to"] == CONNECT_TO and route["use_proxy"] is False and route["verify_tls"] is True
    settings["generation_provider"]["connect_to"]["port"] = 9999
    assert route["connect_to"]["port"] == 18443
    captured = {}
    provider = SimpleNamespace()

    def build(**kwargs):
        captured.update(kwargs)
        return provider

    monkeypatch.setattr(module, "OpenAICompatibleProvider", build)
    assert cli._generation_backend(route, 37.) is provider
    assert captured["endpoint"] == ENDPOINT and captured["connect_to"] == CONNECT_TO
    assert captured["use_proxy"] is False and captured["verify_tls"] is True and captured["timeout_s"] == 37.
    assert provider.api_key == "cpu-fixture-credential"
