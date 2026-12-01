"""Apache-2.0 GroundingDINO + SAM2.1 behind ASPIRE's text/point HTTP contract.

This separate, disclosed perception backend uses RGB only. It never imports the
robot environment. Serving is offline after verifying the official model files.
"""

import argparse
import asyncio
import base64
import contextlib
import hashlib
import importlib.metadata
import inspect
import io
import json
import logging
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = ROOT / ".venv-aspire-open-seg/bin/python"
DEFAULT_MANIFEST = Path("/workspace/models/open_segmentation/manifest.json")
DEFAULT_STATE = ROOT / "runs/test/aspire_open_segmentation/service.json"
DETECTOR_REPOSITORY = "IDEA-Research/grounding-dino-base"
DETECTOR_REVISION = "12bdfa3120f3e7ec7b434d90674b3396eccf88eb"
SEGMENTER_REPOSITORY = "facebook/sam2.1-hiera-large"
SEGMENTER_REVISION = "665f8e2ad61cf5f53d65644ff27c8ee525124610"
SAM2_COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
LOG = logging.getLogger(__name__)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def process_identity(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def running(state):
    pid = state.get("pid")
    return bool(isinstance(pid, int) and state.get("start_ticks")
                and process_identity(pid) == state["start_ticks"])


def verify_manifest(path):
    """Verify immutable official revisions and every model/config/tokenizer byte."""
    manifest = read_json(path)
    for role, repository, revision in (
        ("detector", DETECTOR_REPOSITORY, DETECTOR_REVISION),
        ("segmenter", SEGMENTER_REPOSITORY, SEGMENTER_REVISION),
    ):
        model = manifest.get(role, {})
        if (model.get("repository") != repository or model.get("revision") != revision
                or model.get("license") != "Apache-2.0" or not model.get("files")):
            raise ValueError(f"Missing matching official Apache-2.0 {role} manifest")
        for entry in model["files"]:
            artifact = Path(entry["path"])
            if (not artifact.is_file() or artifact.stat().st_size != entry["size_bytes"]
                    or sha256(artifact) != entry["sha256"]):
                raise ValueError(f"Model artifact failed integrity verification: {artifact}")
    if manifest["segmenter"].get("source_commit") != SAM2_COMMIT:
        raise ValueError("SAM2 source commit differs from the audited official source")
    root = Path(manifest["segmenter"]["source_root"])
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    changes = subprocess.check_output(
        ["git", "-C", str(root), "diff", "--name-only", "HEAD"], text=True).strip()
    if commit != SAM2_COMMIT or changes:
        raise ValueError("SAM2 source must be clean at the pinned official commit")
    detector_dir = Path(manifest["detector"]["directory"]).resolve()
    detector_files = {Path(entry["path"]).resolve() for entry in manifest["detector"]["files"]}
    if detector_dir / "config.json" not in detector_files:
        raise ValueError("Detector config is not included in the verified manifest")
    checkpoint = Path(manifest["segmenter"]["checkpoint_path"]).resolve()
    if checkpoint not in {Path(entry["path"]).resolve()
                          for entry in manifest["segmenter"]["files"]}:
        raise ValueError("Segmenter checkpoint is not included in the verified manifest")
    return manifest


def model_identity(manifest, manifest_digest, options):
    """Stable identity: excludes process IDs, port numbers and startup timestamps."""
    return {
        "backend": "groundingdino-sam2.1",
        "variant": "GroundingDINO-base+SAM2.1-hiera-large",
        "model_repository": DETECTOR_REPOSITORY + "+" + SEGMENTER_REPOSITORY,
        "model_revision": DETECTOR_REVISION + "+" + SEGMENTER_REVISION,
        "model_filename": "grounding-dino-base/model.safetensors+sam2.1_hiera_large.pt",
        "source_commit": SAM2_COMMIT,
        "checkpoint_sha256": manifest_digest,
        "checkpoint_hash_kind": "sha256 of the complete immutable combined model manifest",
        "fully_loaded": False,
        "license": "Apache-2.0",
        "detector": {key: manifest["detector"][key]
                     for key in ("repository", "revision", "license", "files")},
        "segmenter": {key: manifest["segmenter"][key]
                      for key in ("repository", "revision", "license", "files", "source_commit")},
        "inference": dict(options),
        "adapter_sha256": sha256(Path(__file__)),
    }


def encode_text_results(masks, boxes, scores, label):
    import numpy as np

    if not (len(masks) == len(boxes) == len(scores)):
        raise ValueError("Model returned inconsistent candidate counts")
    results = []
    for mask, box, score in zip(masks, boxes, scores, strict=True):
        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        if mask.ndim != 2 or len(box) != 4 or not math.isfinite(float(score)):
            raise ValueError("Model returned an invalid mask candidate")
        results.append({"mask_base64": base64.b64encode(mask.tobytes()).decode(),
                        "shape": list(mask.shape), "box": [float(v) for v in box],
                        "score": float(score), "label": label})
    results.sort(key=lambda item: item["score"], reverse=True)
    return {"results": results}


def encode_point_results(masks, scores):
    import numpy as np

    masks, scores = np.asarray(masks, dtype=bool), np.asarray(scores, dtype=float)
    if masks.size == 0 and scores.size == 0:
        return {"scores": [], "masks_base64": "", "masks_shape": [0, 0, 0],
                "masks_dtype": "float32"}
    if masks.ndim != 3 or scores.ndim != 1 or masks.shape[0] != len(scores):
        raise ValueError("Model returned invalid point-prompt shapes")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Model returned non-finite point-prompt scores")
    order = np.argsort(-scores, kind="stable")
    masks = np.ascontiguousarray(masks[order])
    return {"scores": scores[order].tolist(),
            "masks_base64": base64.b64encode(masks.tobytes()).decode(),
            "masks_shape": list(masks.shape), "masks_dtype": str(masks.dtype)}


class GroundedSam2Backend:
    def __init__(self, manifest, options, device, loading_report):
        import torch
        from transformers import AutoConfig, AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device, self.options = device, options
        detector_path = manifest["detector"]["directory"]
        config = AutoConfig.from_pretrained(detector_path, local_files_only=True)
        config.disable_custom_kernels = True
        self.processor = AutoProcessor.from_pretrained(detector_path, local_files_only=True)
        self.detector, info = AutoModelForZeroShotObjectDetection.from_pretrained(
            detector_path, config=config, local_files_only=True, output_loading_info=True,
        )
        loading_report["detector"] = info
        if any(info.get(key) for key in
               ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise ValueError("GroundingDINO checkpoint did not load completely")
        self.detector.to(device).eval()
        source = Path(manifest["segmenter"]["source_root"]).resolve()
        sys.path.insert(0, str(source))
        import sam2
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        if not Path(sam2.__file__).resolve().is_relative_to(source):
            raise ValueError("SAM2 import does not resolve to the verified official checkout")
        model = build_sam2(manifest["segmenter"]["config"], ckpt_path=None, device=device)
        state = torch.load(manifest["segmenter"]["checkpoint_path"], map_location="cpu",
                           weights_only=True, mmap=True)["model"]
        required_keys, supplied_keys = set(model.state_dict()), set(state)
        loading_report["segmenter"] = {"required_keys": len(required_keys),
                                       "supplied_keys": len(supplied_keys),
                                       "missing_keys": sorted(required_keys - supplied_keys),
                                       "unexpected_keys": sorted(supplied_keys - required_keys)}
        model.load_state_dict(state, strict=True)
        del state
        self.predictor = SAM2ImagePredictor(model)
        loading_report["fully_loaded"] = True

    def _autocast(self):
        import torch

        return (torch.autocast("cuda", dtype=torch.bfloat16)
                if str(self.device).startswith("cuda") else contextlib.nullcontext())

    def segment(self, image, text):
        import numpy as np
        import torch

        prompt = text.strip().lower().rstrip(".") + "."
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = self.detector(**inputs)
        postprocess = self.processor.post_process_grounded_object_detection
        threshold_name = ("threshold" if "threshold" in inspect.signature(postprocess).parameters
                          else "box_threshold")
        detections = postprocess(
            outputs, inputs.input_ids, **{threshold_name: self.options["box_threshold"]},
            text_threshold=self.options["text_threshold"], target_sizes=[image.size[::-1]],
        )[0]
        boxes = detections["boxes"].detach().cpu().numpy()
        scores = detections["scores"].detach().cpu().numpy()
        order = np.argsort(-scores, kind="stable")[:self.options["max_boxes"]]
        if not len(order):
            return {"results": []}
        masks, result_boxes, result_scores = [], [], []
        with torch.inference_mode(), self._autocast():
            self.predictor.set_image(np.array(image, copy=True))
            for index in order:
                mask, _, _ = self.predictor.predict(box=boxes[index], multimask_output=False)
                masks.append(mask[0] > 0)
                result_boxes.append(boxes[index])
                result_scores.append(scores[index])
        return encode_text_results(masks, result_boxes, result_scores, text)

    def segment_point(self, image, coords):
        import numpy as np
        import torch

        with torch.inference_mode(), self._autocast():
            self.predictor.set_image(np.array(image, copy=True))
            masks, scores, _ = self.predictor.predict(
                point_coords=np.asarray([coords], dtype=np.float32),
                point_labels=np.array([1], dtype=np.int64), multimask_output=True,
            )
        return encode_point_results(masks, scores)


def create_app(backend, identity):
    """Match the paper request/response fields without importing its SAM3 model."""
    from fastapi import FastAPI, HTTPException
    from PIL import Image
    from pydantic import BaseModel

    class SegmentRequest(BaseModel):
        image_base64: str
        text_prompt: str

    class PointRequest(BaseModel):
        image_base64: str
        point_coords: list[float]

    app = FastAPI(title="FEDE GroundingDINO + SAM2.1")
    semaphore = asyncio.Semaphore(1)

    def decode(encoded):
        try:
            return Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image data") from exc

    @app.get("/metadata")
    def metadata():
        return dict(identity)

    async def infer(function, *args):
        if not identity.get("fully_loaded"):
            raise HTTPException(status_code=503, detail="Models not fully initialized")
        async with semaphore:
            try:
                return await asyncio.to_thread(function, *args)
            except Exception as exc:
                LOG.exception("Segmentation inference failed")
                raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc

    @app.post("/segment")
    async def segment(request: SegmentRequest):
        image = decode(request.image_base64)
        if not request.text_prompt.strip():
            raise HTTPException(status_code=422, detail="text_prompt must not be empty")
        return await infer(backend.segment, image, request.text_prompt)

    @app.post("/segment_point")
    async def segment_point(request: PointRequest):
        image = decode(request.image_base64)
        coords = request.point_coords
        if (len(coords) != 2 or not all(math.isfinite(v) for v in coords)
                or not 0 <= coords[0] < image.width or not 0 <= coords[1] < image.height):
            raise HTTPException(status_code=422, detail="point_coords must be an in-image [x,y] point")
        return await infer(backend.segment_point, image, coords)

    return app


def serve(args):
    if Path(sys.prefix).resolve() != args.python.absolute().parent.parent.resolve():
        if not args.python.is_file():
            raise ValueError("Dedicated open-segmentation Python is missing")
        os.execv(str(args.python), [str(args.python), str(Path(__file__).resolve()), *sys.argv[1:]])
    if running(read_json(args.state_file)):
        raise ValueError("This open-segmentation service state already has a live process")
    manifest = verify_manifest(args.manifest)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    options = {"box_threshold": args.box_threshold, "text_threshold": args.text_threshold,
               "max_boxes": args.max_boxes, "detector_custom_kernels": False,
               "detector_dtype": "float32", "sam2_cuda_autocast": "bfloat16",
               "text_score": "GroundingDINO grounding confidence",
               "text_mask": "SAM2.1 single mask per detector box",
               "point_masks": "SAM2.1 multimask sorted by predicted mask quality",
               "text_normalization": "lowercase, strip outer whitespace, final period"}
    identity = model_identity(manifest, sha256(args.manifest), options)
    identity["runtime_packages"] = {name: importlib.metadata.version(name)
                                    for name in ("torch", "torchvision", "transformers", "numpy",
                                                 "pillow", "fastapi", "uvicorn", "hydra-core")}
    loading = {}
    state = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()),
             "state": "loading", "host": "127.0.0.1", "port": args.port,
             "python": sys.executable, "device": args.device,
             "identity": identity, "loading_report": loading,
             "manifest_path": str(args.manifest.resolve()), "started_unix": time.time()}
    write_json(args.state_file, state)
    try:
        import torch
        import uvicorn

        if str(args.device).startswith("cuda"):
            torch.cuda.set_device(torch.device(args.device))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        backend = GroundedSam2Backend(manifest, options, args.device, loading)
        identity["fully_loaded"] = bool(loading.get("fully_loaded"))
        state["state"] = "models_loaded"
        write_json(args.state_file, state)
        uvicorn.run(create_app(backend, identity), host="127.0.0.1", port=args.port)
    finally:
        state.update(state="stopped", stopped_unix=time.time())
        write_json(args.state_file, state)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("serve", "status", "stop"))
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    parser.add_argument("--port", type=int, default=8117)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--max-boxes", type=int, default=32)
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.max_boxes <= 900:
        raise ValueError("Invalid service port or max-boxes")
    if not all(0 <= value <= 1 for value in (args.box_threshold, args.text_threshold)):
        raise ValueError("Detection thresholds must lie in [0,1]")
    if args.command == "serve":
        return serve(args)
    state = read_json(args.state_file)
    if args.command == "stop" and running(state):
        os.kill(state["pid"], signal.SIGTERM)
        deadline = time.monotonic() + 5
        while running(state) and time.monotonic() < deadline:
            time.sleep(0.1)
    result = {**state, "running": running(state)}
    print(json.dumps(result, ensure_ascii=False))
    return int(args.command == "stop" and result["running"])


if __name__ == "__main__":
    raise SystemExit(main())
