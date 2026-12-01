"""Pinned author provenance and complete-loading checks without model downloads."""
import json
import sys
from types import SimpleNamespace

import pytest

from tools.fede.aspire_litetext_service import (
    MODEL_FILENAME,
    MODEL_REPOSITORY,
    MODEL_REVISION,
    checked_checkpoint_load,
    download_checkpoint,
    model_identity,
    verified_checkpoint,
)


def test_author_download_is_anonymous_pinned_and_hash_verified(tmp_path, monkeypatch):
    requests = []

    def download(**kwargs):
        requests.append(kwargs)
        path = tmp_path / "author-model.pt"
        path.write_bytes(b"test-author-checkpoint")
        return str(path)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))
    manifest = download_checkpoint(tmp_path)
    assert requests[0]["token"] is False
    assert requests[0]["repo_id"] == MODEL_REPOSITORY
    assert requests[0]["revision"] == MODEL_REVISION
    assert requests[0]["filename"] == MODEL_FILENAME
    assert requests[0]["endpoint"] == "https://huggingface.co"
    path, verified = verified_checkpoint(tmp_path)
    assert verified["checkpoint_sha256"] == manifest["checkpoint_sha256"]
    assert not manifest["fully_loaded"]
    path.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="hash"):
        verified_checkpoint(tmp_path)


def test_other_checkpoint_revision_cannot_silently_replace_pinned_model(tmp_path):
    manifest = {**model_identity("irrelevant", False), "status": "downloaded",
                "model_revision": "wrong-revision"}
    (tmp_path / "checkpoint.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="matching"):
        verified_checkpoint(tmp_path)


class FakeModel:
    def __init__(self):
        self.loaded = False

    def state_dict(self):
        return {"vision.weight": 1, "text.weight": 2, "point_tracker.weight": 3}

    def load_state_dict(self, state, strict=False):
        self.loaded = True
        return SimpleNamespace(missing_keys=[], unexpected_keys=[])


def test_missing_point_tracker_weights_are_rejected_even_if_upstream_is_nonstrict():
    model, report = FakeModel(), {}

    def original_loader(model, path):
        model.load_state_dict({"vision.weight": 1, "text.weight": 2}, strict=False)

    with pytest.raises(ValueError, match="1 missing"):
        checked_checkpoint_load(model, "author.pt", original_loader, report)
    assert not model.loaded and not report["fully_loaded"]
    assert report["missing_keys"] == ["point_tracker.weight"]
    assert "load_state_dict" not in model.__dict__


def test_complete_author_mapping_loads_and_restores_original_method():
    model, report = FakeModel(), {}

    def original_loader(model, path):
        model.load_state_dict(model.state_dict(), strict=False)

    checked_checkpoint_load(model, "author.pt", original_loader, report)
    assert model.loaded and report["fully_loaded"]
    assert report["required_keys"] == 3
    assert "load_state_dict" not in model.__dict__


def test_no_actual_state_loading_cannot_claim_fully_loaded():
    with pytest.raises(ValueError, match="never supplied"):
        checked_checkpoint_load(FakeModel(), "author.pt", lambda model, path: None, {})
