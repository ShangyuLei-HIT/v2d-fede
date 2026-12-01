"""Official-source and credential boundaries without downloading model weights."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.fede.aspire_sam3_service import (
    DEFAULT_MODEL_ROOT,
    OFFICIAL_ENDPOINT,
    OFFICIAL_REPOSITORY,
    download_checkpoint,
    setup_environment,
    verified_checkpoint,
)


def test_model_directory_matches_user_corrected_storage_root():
    assert DEFAULT_MODEL_ROOT == Path("/workspace/models/sam3")


def test_download_uses_only_official_endpoint_and_never_persists_token(tmp_path, monkeypatch):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = tmp_path / "models--facebook--sam3" / "snapshots" / ("a" * 40) / "sam3.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"test-checkpoint")
        return str(path)

    fake = SimpleNamespace(get_token=lambda: "private-test-token", hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    result = download_checkpoint(tmp_path)
    assert calls[0]["repo_id"] == OFFICIAL_REPOSITORY
    assert calls[0]["endpoint"] == OFFICIAL_ENDPOINT
    assert calls[0]["cache_dir"] == str(tmp_path)
    assert result["resolved_revision"] == "a" * 40
    assert "private-test-token" not in json.dumps(result)
    for manifest in tmp_path.rglob("*.json"):
        assert "private-test-token" not in manifest.read_text()
    path, metadata = verified_checkpoint(tmp_path)
    assert metadata["sha256"] and path.read_bytes() == b"test-checkpoint"
    path.write_bytes(b"changed-checkpoint")
    with pytest.raises(ValueError, match="hash"):
        verified_checkpoint(tmp_path)


def test_gated_download_reports_authorization_without_sensitive_error(tmp_path, monkeypatch):
    class GatedError(Exception):
        response = SimpleNamespace(status_code=401)

    def download(**kwargs):
        raise GatedError("do not print private-test-token or this response")

    fake = SimpleNamespace(get_token=lambda: None, hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    result = download_checkpoint(tmp_path)
    assert result["status"] == "authorization_required"
    assert result["http_status"] == 401
    assert "private-test-token" not in json.dumps(result)
    assert not (tmp_path / "checkpoint.json").exists()


def test_lazy_http_import_error_is_dependency_failure_not_authorization(tmp_path, monkeypatch):
    def download(**kwargs):
        raise ImportError("missing HTTP transport dependency")

    fake = SimpleNamespace(get_token=lambda: None, hf_hub_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    result = download_checkpoint(tmp_path)
    assert result["status"] == "missing_dependency"
    assert "hf-client" in result["instruction"]


def test_setup_cannot_modify_main_or_worker_environment(tmp_path):
    with pytest.raises(ValueError, match="dedicated"):
        setup_environment(Path("/workspace/.venv/bin/python"), tmp_path, tmp_path)


def test_serve_rejects_unverified_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="official"):
        verified_checkpoint(tmp_path)
