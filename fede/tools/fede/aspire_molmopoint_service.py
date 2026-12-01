"""Offline MolmoPoint grounding behind ASPIRE's original localhost Molmo wire API.

The official model decodes its own special point tokens. This adapter only maps
its pixel coordinates to the legacy percent-tag format; it supplies no targets.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import logging
import math
import os
import threading
import time
from importlib.metadata import version
from pathlib import Path

MODEL_ID = "allenai/MolmoPoint-8B"
REVISION = "188130f961c8e0888a34e11121a1423c461a01ba"
ALIASES = (MODEL_ID, "allenai/Molmo2-8B")
MODEL_ROOT = Path("/workspace/models/molmopoint8b")
MAX_NEW_TOKENS = 200


class IncompleteGenerationError(RuntimeError):
    """A truncated output must never be used as a visual target."""


def require_terminal_eos(token_ids, eos_token_id, pad_token_id=None):
    """Validate generated IDs, including EOS exactly at the requested token cap."""
    eos = set(eos_token_id if isinstance(eos_token_id, (list, tuple)) else [eos_token_id])
    eos.discard(None)
    end = len(token_ids) - 1
    while end >= 0 and token_ids[end] == pad_token_id and pad_token_id not in eos:
        end -= 1
    if not eos or end < 0 or token_ids[end] not in eos:
        raise IncompleteGenerationError("generation ended without a terminal EOS; no points returned")


def sha_file(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def parse_request(body):
    """Accept the original one-image request, never remote URLs or local paths."""
    from PIL import Image

    if not isinstance(body, dict) or body.get("model") not in ALIASES:
        raise ValueError("unsupported model; use the advertised model or compatibility alias")
    if body.get("stream"):
        raise ValueError("streaming is not supported")
    messages = body.get("messages")
    if (not isinstance(messages, list) or len(messages) != 1
            or not isinstance(messages[0], dict) or messages[0].get("role") != "user"):
        raise ValueError("one user message containing one image and a point query is required")
    content = messages[0].get("content")
    if not isinstance(content, list):
        raise ValueError("multimodal content must be a list")
    texts, images = [], []
    for part in content:
        if not isinstance(part, dict):
            raise ValueError("invalid message content part")
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
            images.append(part["image_url"].get("url"))
        else:
            raise ValueError("only text and an inline image_url are supported")
    prompt = "\n".join(texts).strip()
    if not prompt or len(prompt) > 2000 or len(images) != 1:
        raise ValueError("one image and a nonempty query up to 2000 characters are required")
    url = images[0]
    if not isinstance(url, str) or not url.startswith(("data:image/png;base64,", "data:image/jpeg;base64,")):
        raise ValueError("image must be inline PNG/JPEG data; external URLs and paths are disabled")
    if len(url) > 24 * 1024 * 1024:
        raise ValueError("inline image exceeds the encoded-size limit")
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
        image = Image.open(io.BytesIO(data))
        if image.width > 2048 or image.height > 2048:
            raise ValueError("image exceeds 2048 pixels per dimension")
        image.load()
        image = image.convert("RGB")
    except Exception as exc:
        raise ValueError("invalid or oversized inline image") from exc
    requested = body.get("max_tokens", MAX_NEW_TOKENS)
    if type(requested) is not int or requested <= 0:
        raise ValueError("max_tokens must be a positive integer")
    return prompt, image, min(requested, MAX_NEW_TOKENS)


def legacy_point_tags(points, image_size):
    """Preserve floor(official pixel) through the original client's percent/int path."""
    width, height = image_size
    valid, discarded = [], 0
    for row in points:
        if len(row) != 4:
            raise ValueError("official point decoder returned an unexpected shape")
        object_id, image_id, x, y = (float(value) for value in row)
        if (not all(math.isfinite(value) for value in (object_id, image_id, x, y))
                or image_id != 0 or not 0 <= x < width or not 0 <= y < height):
            discarded += 1
            continue
        valid.append({"object_id": object_id, "image_id": 0, "x": x, "y": y,
                      "legacy_pixel_x": math.floor(x), "legacy_pixel_y": math.floor(y)})
    # The original client floors back to integer pixels. Encode each such pixel's
    # center to avoid decimal serialization moving integer boundaries by one pixel.
    # Raw official floating-point coordinates above remain available unchanged.
    text = "\n".join(f'<point x="{(row["legacy_pixel_x"] + 0.5) * 100 / width:.10f}" '
                     f'y="{(row["legacy_pixel_y"] + 0.5) * 100 / height:.10f}"></point>' for row in valid)
    return text, valid, discarded


def verify_download(root):
    manifest_path = root / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("repository") != MODEL_ID or manifest.get("revision") != REVISION
            or manifest.get("complete") is not True or manifest.get("anonymous_download") is not True):
        raise ValueError("model download manifest is incomplete or has the wrong identity")
    records = manifest["files"]
    for row in records:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid model manifest path")
        path = root / "model" / relative
        if path.stat().st_size != row["size"] or sha_file(path) != row["sha256"]:
            raise ValueError("model file no longer matches its pinned manifest: " + str(relative))
        if relative.suffix == ".safetensors" and (
                row.get("verified_official_lfs") is not True
                or row.get("official_lfs_sha256") != row["sha256"]):
            raise ValueError("weight shard lacks the official LFS hash verification")
    index = json.loads((root / "model/model.safetensors.index.json").read_text())
    required = set(index["weight_map"].values())
    available = {row["path"] for row in records if row["path"].endswith(".safetensors")}
    if available != required or len(required) != 8:
        raise ValueError("checkpoint shard set differs from its official weight index")
    review = json.loads((root / "source_review.json").read_text())
    code = {row["path"]: row["sha256"] for row in records if row["path"].endswith(".py")}
    if review.get("reviewed_remote_python_sha256") != code:
        raise ValueError("remote Python source differs from the reviewed revision")
    return manifest


class MolmoPointRuntime:
    def __init__(self, root):
        # Load local, reviewed source and safetensors only. Runtime needs no login/network.
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                          HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
        os.environ["HF_MODULES_CACHE"] = str(root / "runtime_modules")
        self.root = root
        self.manifest = verify_download(root)
        # Identify the artifacts loaded by this process, even if disk files later change.
        self.checkpoint_sha256 = sha_file(root / "download_manifest.json")
        self.adapter_sha256 = sha_file(Path(__file__))
        self.source_review_sha256 = sha_file(root / "source_review.json")
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for this pinned serving configuration")
        self.torch = torch
        self.lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(
            root / "model", trust_remote_code=True, local_files_only=True,
            token=False, padding_side="left", use_fast=False)
        self.model, self.loading = AutoModelForImageTextToText.from_pretrained(
            root / "model", trust_remote_code=True, local_files_only=True, token=False,
            dtype=torch.float32, device_map="cuda:0", use_safetensors=True,
            output_loading_info=True)
        if any(self.loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError("official checkpoint did not load completely")
        self.model.eval()
        self.runtime_packages = {name: version(name) for name in (
            "torch", "torchvision", "transformers", "accelerate", "einops", "decord2",
            "Pillow", "numpy", "tokenizers", "safetensors", "huggingface-hub", "fastapi", "uvicorn")}
        self.loaded_at = time.time()

    def metadata(self):
        return {"backend": "molmopoint", "variant": "MolmoPoint-8B",
                "model_repository": MODEL_ID, "model_revision": REVISION,
                "checkpoint_sha256": self.checkpoint_sha256,
                "checkpoint_hash_kind": "manifest", "fully_loaded": True,
                "adapter_sha256": self.adapter_sha256,
                "source_review_sha256": self.source_review_sha256,
                "model_class": type(self.model).__name__,
                "processor_class": type(self.processor).__name__,
                "service_model": MODEL_ID, "accepted_aliases": list(ALIASES),
                "alias_is_model_equivalence_claim": False,
                "inference": {"weight_dtype": "float32", "autocast_dtype": "bfloat16",
                              "autocast_cache_enabled": False,
                              "device": "cuda:0", "max_new_tokens": MAX_NEW_TOKENS,
                              "do_sample": False, "official_point_logits_processor": True,
                              "official_pixel_point_decoder": True, "runtime_offline": True,
                              "require_terminal_eos": True, "truncated_output_http_status": 503,
                              "legacy_pixel_quantization": "floor official decoded pixel; percent tag encodes that pixel center"},
                "runtime_packages": self.runtime_packages,
                "checkpoint_loading": self.loading,
                "license": "Apache-2.0; model card also states third-party data academic/non-commercial research-use limitations",
                "loaded_at_unix": self.loaded_at}

    def infer(self, prompt, image, max_tokens):
        torch = self.torch
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt},
                                                    {"type": "image", "image": image}]}]
        with self.lock, torch.inference_mode():
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
                return_dict=True, padding=True, return_pointing_metadata=True)
            metadata = inputs.pop("metadata")
            inputs = {key: value.to("cuda") for key, value in inputs.items()}
            # Keep only transient BF16 casts so other local GPU services retain headroom.
            with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                output = self.model.generate(
                    **inputs, logits_processor=self.model.build_logit_processor_from_inputs(inputs),
                    max_new_tokens=max_tokens, do_sample=False)
            generated = output[:, inputs["input_ids"].size(1):]
            require_terminal_eos(generated[0].tolist(), self.model.generation_config.eos_token_id,
                                 self.model.generation_config.pad_token_id)
            raw_text = self.processor.post_process_image_text_to_text(
                generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
            decoded = self.model.extract_image_points(raw_text, metadata["token_pooling"],
                metadata["subpatch_mapping"], metadata["image_sizes"])
            text, points, discarded = legacy_point_tags(decoded, image.size)
            return {"text": text, "points": points, "discarded_points": discarded,
                    "generation_complete": True,
                    "official_generated_text": raw_text,
                    "prompt_tokens": int(inputs["input_ids"].size(1)),
                    "completion_tokens": int(generated.size(1))}


def create_app(runtime):
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Offline MolmoPoint for ASPIRE", version="1")

    @app.get("/metadata")
    def metadata():
        return runtime.metadata()

    @app.get("/health")
    def health():
        return {"ready": True, "model": MODEL_ID}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model", "owned_by": "allenai"}]}

    @app.post("/v1/chat/completions")
    def completion(body: dict):
        try:
            prompt, image, maximum = parse_request(body)
        except (ValueError, TypeError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        started = time.monotonic()
        try:
            result = runtime.infer(prompt, image, maximum)
            if result.get("generation_complete") is not True:
                raise IncompleteGenerationError("generation completion was not established")
        except IncompleteGenerationError as exc:
            logging.getLogger(__name__).warning("MolmoPoint incomplete generation: %s", exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            logging.getLogger(__name__).exception("MolmoPoint inference failed")
            raise HTTPException(status_code=500, detail="MolmoPoint inference failed: " + type(exc).__name__) from exc
        return {"id": f"molmopoint-{time.time_ns()}", "object": "chat.completion", "created": int(time.time()),
                "model": MODEL_ID, "choices": [{"index": 0, "message": {"role": "assistant", "content": result["text"]},
                                                "finish_reason": "stop"}],
                "usage": {"prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                          "total_tokens": result["prompt_tokens"] + result["completion_tokens"]},
                "molmopoint": {key: value for key, value in result.items() if key not in (
                    "text", "prompt_tokens", "completion_tokens")}, "latency_s": time.monotonic() - started}

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve", "verify"])
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--port", type=int, default=8122)
    parser.add_argument("--state-file", type=Path,
                        default=Path("runs/test/aspire_molmopoint_preflight/service.json"))
    args = parser.parse_args()
    if args.command == "verify":
        manifest = verify_download(args.model_root)
        print(json.dumps({"verified": True, "model": MODEL_ID, "revision": REVISION,
                          "files": len(manifest["files"])}))
        return
    import uvicorn

    runtime = MolmoPointRuntime(args.model_root)
    args.state_file.parent.mkdir(parents=True, exist_ok=True)
    args.state_file.write_text(json.dumps({"pid": os.getpid(), "host": "127.0.0.1", "port": args.port,
                                          **runtime.metadata()}, indent=2) + "\n")
    uvicorn.run(create_app(runtime), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
