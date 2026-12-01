"""OpenAI Chat Completions compatible provider.

The implementation uses only the standard library so M0 remains offline and
the same provider works with OpenAI, DeepSeek, Moonshot and local gateways.
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import os
import socket
import ssl
import time
from collections.abc import Callable, Mapping
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener, urlopen

from .base import (
    BusyError,
    GenerationRequest,
    GenerationResponse,
    Provider,
    ProviderError,
    ProviderTimeout,
    scrub_secrets,
)
from ..eal.timing import timing_span


def validate_connect_to(value):
    """Restrict an explicit TCP destination override to a local forward."""
    if value is None:
        return None
    if not isinstance(value, Mapping) or set(value) != {"host", "port"}:
        raise ValueError("connect_to must contain exactly host and port")
    host, port = value["host"], value["port"]
    if not isinstance(host, str):
        raise ValueError("connect_to host must be loopback")
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ValueError("connect_to host must be loopback")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("connect_to port must be an integer in 1..65535")
    return {"host": host, "port": port}


def _verified_tls_context():
    # Some project Pythons point OpenSSL at a nonexistent /usr/local/ssl CA
    # store. Use the system CA bundle while retaining hostname verification.
    fallback = "/etc/ssl/certs/ca-certificates.crt"
    if ssl.get_default_verify_paths().cafile is None and os.path.isfile(fallback):
        return ssl.create_default_context(cafile=fallback)
    return ssl.create_default_context()


class _ConnectToHTTPSConnection(http.client.HTTPSConnection):
    """Change TCP routing only; HTTPSConnection retains the URL host and SNI."""

    def __init__(self, host, port, *, connect_to, timeout, context):
        super().__init__(host, port=port, timeout=timeout, context=context)
        self.connect_to = (connect_to["host"], connect_to["port"])
        self._create_connection = self._connect_loopback

    def _connect_loopback(self, destination, timeout, source_address):
        with timing_span("provider.loopback_socket_connect", category="network",
                destination_kind="local_reverse_tunnel", remote_service_connect_observable=False) as span:
            span["metrics"].update(remote_dns_seconds=None, remote_tcp_connect_seconds=None,
                unavailable_reason="only the local forward socket is observable")
            return socket.create_connection(self.connect_to, timeout, source_address)


class OpenAICompatibleProvider(Provider):
    native_output_limit_enforced = True
    native_provider_kind = "openai_compatible"
    native_output_limit_parameter = "max_tokens"
    def __init__(
        self,
        *,
        endpoint: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 120.0,
        organization: str | None = None,
        transport: Callable[[str, Mapping[str, Any], Mapping[str, str], float], Mapping[str, Any]]
        | None = None,
        verify_tls: bool = True,
        use_proxy: bool = True,
        http_host: str | None = None,
        connect_to: Mapping[str, Any] | None = None,
    ) -> None:
        self.endpoint = (
            endpoint
            or os.getenv("FEDE_OPENAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        if not self.endpoint.endswith("/chat/completions"):
            self.endpoint += "/chat/completions"
        self.api_key = (
            api_key
            or os.getenv("FEDE_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("DEEPSEEK_API_KEY")
        )
        self.timeout_s = float(timeout_s)
        self.organization = organization or os.getenv("OPENAI_ORG_ID")
        self.transport = transport
        self.verify_tls, self.use_proxy, self.http_host = verify_tls, use_proxy, http_host
        self.connect_to = validate_connect_to(connect_to)
        if not verify_tls and urlparse(self.endpoint).hostname not in {"127.0.0.1", "::1", "localhost"}:
            raise ValueError("TLS verification may only be disabled for an explicit loopback forward")
        if self.connect_to is not None:
            parsed = urlparse(self.endpoint)
            if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                    or parsed.password is not None or not verify_tls):
                raise ValueError("connect_to requires an HTTPS endpoint with TLS verification enabled")
            if http_host is not None and http_host != parsed.netloc:
                raise ValueError("connect_to http_host must match the HTTPS endpoint authority")
            self.use_proxy = False

    def _request_connect_to(self, payload, headers):
        parsed = urlparse(self.endpoint)
        connection = _ConnectToHTTPSConnection(parsed.hostname, parsed.port or 443,
            connect_to=self.connect_to, timeout=self.timeout_s, context=_verified_tls_context())
        target = parsed.path or "/"
        if parsed.query:
            target += "?" + parsed.query
        try:
            # The TCP peer is loopback; HTTP Host and TLS SNI remain the remote
            # URL authority. This path never consults environment proxy settings.
            with timing_span("provider.request_body_serialization", category="provider_local"):
                body = json.dumps(payload).encode()
            with timing_span("provider.http_send_and_connect", category="network",
                    combined_connect_tls_and_write=True):
                connection.request("POST", target, body=body, headers={**headers, "Host": parsed.netloc})
            with timing_span("provider.http_wait_response_headers", category="provider_wait",
                    includes_network_server_queue_and_inference=True) as span:
                span["metrics"].update(server_queue_seconds=None, inference_seconds=None,
                    time_to_first_token_seconds=None, unavailable_reason="non-streaming HTTP response")
                response = connection.getresponse()
            if response.status >= 300:
                raise HTTPError(self.endpoint, response.status, response.reason, response.headers, None)
            with timing_span("provider.http_read_body", category="provider_transfer",
                    includes_server_body_wait=True) as body_span:
                data = response.read()
                body_span["metrics"]["response_bytes"] = len(data)
            with timing_span("provider.response_json_decode", category="provider_local"):
                return json.loads(data.decode("utf-8"))
        finally:
            connection.close()

    def _request(self, request: GenerationRequest) -> Mapping[str, Any]:
        payload = {
            "model": request.model,
            "messages": [dict(item) for item in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_output_tokens,
        }
        thinking_type = request.metadata.get("thinking_type", os.getenv("FEDE_OPENAI_THINKING_TYPE"))
        if "thinking_type" in request.metadata and (
                not isinstance(thinking_type, str) or thinking_type not in {"enabled", "disabled"}):
            raise ValueError("thinking_type must be enabled or disabled")
        if request.top_p is not None:
            payload["top_p"] = request.top_p
        if thinking_type in {"enabled", "disabled"}:
            payload["thinking"] = {"type": thinking_type}
        # Request metadata is part of the cache key; these controls must not
        # depend on a process-wide effort setting or change unspecified requests.
        if "reasoning_effort" in request.metadata:
            effort = request.metadata["reasoning_effort"]
            if not isinstance(effort, str) or effort not in {"none", "low", "high", "max"}:
                raise ValueError("reasoning_effort must be one of: none, low, high, max")
            payload["reasoning_effort"] = effort
        if "response_format" in request.metadata:
            response_format = request.metadata["response_format"]
            if isinstance(response_format, Mapping) and set(response_format) == {"type"}:
                response_format = response_format["type"]
            if not isinstance(response_format, str) or response_format not in {"json_object", "text"}:
                raise ValueError("response_format must be json_object or text, or a type-only mapping")
            payload["response_format"] = {"type": response_format}
        headers = {"Content-Type": "application/json"}
        if self.http_host:
            headers["Host"] = self.http_host
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        if self.organization:
            headers["OpenAI-Organization"] = self.organization
        if self.transport:
            with timing_span("provider.custom_transport", category="provider_wait",
                    transport_subphases_observable=False):
                return self.transport(self.endpoint, payload, headers, self.timeout_s)
        with timing_span("provider.request_body_serialization", category="provider_local"):
            request_obj = Request(
                self.endpoint, data=json.dumps(payload).encode(), headers=headers, method="POST"
            )
        try:
            if self.connect_to is not None:
                return self._request_connect_to(payload, headers)
            if self.verify_tls and self.use_proxy:
                open_request = urlopen
            else:
                handlers = [] if self.use_proxy else [ProxyHandler({})]
                if not self.verify_tls:
                    handlers.append(HTTPSHandler(context=ssl._create_unverified_context()))
                open_request = build_opener(*handlers).open
            with timing_span("provider.http_open_to_headers", category="provider_wait",
                    includes_dns_connect_tls_write_server_queue_and_inference=True) as span:
                span["metrics"].update(dns_seconds=None, tcp_connect_seconds=None, tls_seconds=None,
                    server_queue_seconds=None, inference_seconds=None, time_to_first_token_seconds=None,
                    unavailable_reason="urllib returns after response headers; transport subphases are not exposed")
                response = open_request(request_obj, timeout=self.timeout_s)
            with response:
                with timing_span("provider.http_read_body", category="provider_transfer",
                        includes_server_body_wait=True) as body_span:
                    data = response.read()
                    body_span["metrics"]["response_bytes"] = len(data)
                with timing_span("provider.response_json_decode", category="provider_local"):
                    return json.loads(data.decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 429 or exc.code >= 500:
                raise BusyError(f"provider busy (HTTP {exc.code})") from exc
            raise ProviderError(f"provider rejected request (HTTP {exc.code})") from exc
        except (URLError, TimeoutError) as exc:
            raise ProviderTimeout("provider request timed out") from exc
        except ssl.SSLError as exc:
            raise ProviderError("provider TLS handshake or certificate verification failed") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise ProviderError("provider connection failed") from exc

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        started = time.monotonic()
        data = self._request(request)
        with timing_span("provider.response_parse", category="provider_local", provider="OpenAICompatibleProvider"):
            return self._decode_response(data, request, started)

    def _decode_response(self, data, request, started):
        try:
            choice = data["choices"][0]
            message = choice.get("message", {})
            text = message.get("content", "") if isinstance(message, Mapping) else str(message)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("provider response did not contain choices") from exc
        usage_raw = data.get("usage", {}) if isinstance(data, Mapping) else {}
        usage = {
            "input_tokens": int(usage_raw.get("prompt_tokens", usage_raw.get("input_tokens", 0))),
            "output_tokens": int(
                usage_raw.get("completion_tokens", usage_raw.get("output_tokens", 0))
            ),
        }
        return GenerationResponse(
            str(text),
            str(data.get("model", request.model)),
            usage,
            latency_s=time.monotonic() - started,
            raw={**scrub_secrets(data), "fede_timing": {
                "requested_model_id": request.model, "returned_model_id": data.get("model"),
                "returned_model_identity_source": "response.model" if data.get("model") else "unavailable_from_response",
                "transport": "custom" if self.transport else "reverse_tunnel" if self.connect_to else "urllib",
                "streaming": False, "time_to_first_token_seconds": None,
                "dns_seconds": None, "tcp_connect_seconds": None, "tls_seconds": None,
                "server_queue_seconds": None, "inference_seconds": None,
                "unavailable_reason": "non-streaming API does not expose token arrival or server subphase timings"}},
            cache_hit=False,
        )


ProviderOpenAICompatible = OpenAICompatibleProvider
