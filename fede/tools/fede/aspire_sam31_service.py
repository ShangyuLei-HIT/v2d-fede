"""SAM 3.1 ModelScope checkpoint behind ASPIRE's image API.

The pinned ASPIRE service speaks an image/point HTTP protocol while upstream
SAM 3.1 exposes a session predictor with a native single-image mode. This adapter keeps the
HTTP contract and records the checkpoint/source identity.  It runs on an
alternate port until its task-level smoke test passes; it never replaces the
existing 8114 service implicitly.
"""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SAM31_SOURCE = ROOT / "renference/code/sam3_1_upstream"
MODEL_ROOT = Path("/workspace/models/sam3.1")
CHECKPOINT = MODEL_ROOT / "sam3.1_multiplex.pt"
CHECKPOINT_SHA256 = "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
SAM31_COMMIT = "9f22cb976fb6e38dad5bb34940fad852dd897d0e"
DEFAULT_STATE = ROOT / "runs/test/aspire_sam31_service/service.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def process_identity(pid: int) -> str | None:
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def verify() -> dict:
    if not CHECKPOINT.is_file() or sha256(CHECKPOINT) != CHECKPOINT_SHA256:
        raise ValueError("SAM 3.1 checkpoint is missing or has the wrong SHA256")
    import subprocess

    commit = subprocess.check_output(
        ["git", "-C", str(SAM31_SOURCE), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != SAM31_COMMIT:
        raise ValueError(f"SAM 3.1 source is not pinned to {SAM31_COMMIT}: {commit}")
    return {
        "repository": "facebook/sam3.1",
        "checkpoint": str(CHECKPOINT),
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "checkpoint_bytes": CHECKPOINT.stat().st_size,
        "source": str(SAM31_SOURCE),
        "source_commit": commit,
        "license_metadata": "ModelScope mirror carries Meta SAM license/extra gated fields",
    }


def load_predictor():
    """Load ModelScope weights with the upstream two-load key convention.

    The ModelScope checkpoint stores tracker keys as ``tracker.model.*``.  The
    upstream builder first loads a bare tracker and then the combined demo
    model, so only the first torch.load needs that prefix removed.
    """
    import sys

    import torch

    sys.path.insert(0, str(SAM31_SOURCE))
    original_load = torch.load
    original_load_state = torch.nn.Module.load_state_dict
    load_count = {"value": 0}
    state_loads = []

    def audited_load_state(model, *args, **kwargs):
        result = original_load_state(model, *args, **kwargs)
        state_loads.append({"module": type(model).__name__,
                            "missing_keys": list(result.missing_keys),
                            "unexpected_keys": list(result.unexpected_keys)})
        return result

    def compatible_load(*args, **kwargs):
        value = original_load(*args, **kwargs)
        load_count["value"] += 1
        if load_count["value"] == 1 and isinstance(value, dict):
            if isinstance(value.get("model"), dict):
                value = value["model"]
            value = {key[len("tracker.model."):]: tensor
                     for key, tensor in value.items() if key.startswith("tracker.model.")}
        return value

    torch.load = compatible_load
    torch.nn.Module.load_state_dict = audited_load_state
    try:
        from sam3 import build_sam3_predictor

        predictor = build_sam3_predictor(
            checkpoint_path=str(CHECKPOINT), version="sam3.1", compile=False,
            warm_up=False, use_fa3=False, use_rope_real=False,
            max_num_objects=16, multiplex_count=16, async_loading_frames=False,
        )
    finally:
        torch.load = original_load
        torch.nn.Module.load_state_dict = original_load_state
    if not state_loads or state_loads[-1]["missing_keys"] or state_loads[-1]["unexpected_keys"]:
        raise ValueError(f"SAM3.1 combined model did not load completely: {state_loads[-1:]}")
    return predictor, {"torch_load_count": load_count["value"],
                       "final_model_state": state_loads[-1],
                       "intermediate_tracker_missing_keys": len(state_loads[0]["missing_keys"])}


class Sam31Backend:
    def __init__(self):
        import tempfile

        from PIL import Image

        self.Image = Image
        self.tempfile = tempfile
        self.predictor, self.loading = load_predictor()
        self.frame_root = ROOT / "runs/test/aspire_sam31_frames"
        self.frame_root.mkdir(parents=True, exist_ok=True)

    def _run_prompt(self, image, *, text=None, point=None):
        import torch

        with self.tempfile.TemporaryDirectory(prefix="sam31-frame-", dir=self.frame_root) as directory:
            image_path = Path(directory) / "00000.png"
            image.save(image_path)
            session = self.predictor.handle_request({
                # A directory selects video semantics, including a different
                # detection threshold. A file selects upstream image mode.
                "type": "start_session", "resource_path": str(image_path),
            })["session_id"]
            try:
                request = {
                    "type": "add_prompt", "session_id": session, "frame_index": 0,
                }
                if text is not None:
                    request["text"] = text
                else:
                    # ASPIRE allows a point prompt as the first request. The
                    # pinned SAM3.1 image path otherwise drops its computed
                    # mask because _build_sam2_output returns early when this
                    # frame has no cached output yet. Seed only the empty
                    # frame entry; preserve any existing masks.
                    state = self.predictor._get_session(session)["state"]
                    state["cached_frame_outputs"].setdefault(0, {})
                    # Upstream SAM 3.1 interprets interactive points as
                    # relative coordinates by default.
                    request["points"] = [[point[0] / image.width, point[1] / image.height]]
                    request["point_labels"] = [1]
                    request["obj_id"] = 1
                # The HTTP handler runs in a worker thread; the predictor's
                # constructor autocast context is thread-local, so establish
                # it explicitly around every request.
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    return self.predictor.handle_request(request)["outputs"]
            finally:
                self.predictor.handle_request({"type": "close_session", "session_id": session})

    def _resize_mask(self, mask, width, height):
        import numpy as np

        mask = np.asarray(mask, dtype=np.uint8)
        if mask.shape == (height, width):
            return mask.astype(bool)
        from PIL import Image

        return np.asarray(Image.fromarray(mask).resize((width, height), Image.Resampling.NEAREST), dtype=bool)

    def segment(self, image, text):
        import numpy as np

        outputs = self._run_prompt(image, text=text)
        masks = np.asarray(outputs.get("out_binary_masks", []))
        boxes = np.asarray(outputs.get("out_boxes_xywh", []))
        scores = np.asarray(outputs.get("out_probs", []), dtype=float)
        results = []
        for index in range(len(masks)):
            box = boxes[index].tolist() if len(boxes) > index else [0, 0, 1, 1]
            x, y, w, h = [float(v) for v in box]
            results.append({"mask": self._resize_mask(masks[index], image.width, image.height),
                            "box": [x * image.width, y * image.height,
                                    (x + w) * image.width, (y + h) * image.height],
                            "score": float(scores[index]) if len(scores) > index else 0.0,
                            "label": text})
        results.sort(key=lambda row: row["score"], reverse=True)
        return results

    def segment_point(self, image, point):
        import numpy as np

        outputs = self._run_prompt(image, point=point)
        masks = np.asarray(outputs.get("out_binary_masks", []))
        scores = np.asarray(outputs.get("out_probs", []), dtype=float)
        return [(self._resize_mask(mask, image.width, image.height),
                 float(scores[index]) if len(scores) > index else 0.0)
                for index, mask in enumerate(masks)]


def create_app(backend, identity):
    from fastapi import FastAPI, HTTPException
    from PIL import Image
    from pydantic import BaseModel

    class SegmentRequest(BaseModel):
        image_base64: str
        text_prompt: str

    class PointRequest(BaseModel):
        image_base64: str
        point_coords: list[float]

    app = FastAPI(title="FEDE SAM 3.1 adapter")
    semaphore = asyncio.Semaphore(1)

    def decode(encoded):
        try:
            return Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))).convert("RGB")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid image data") from exc

    def encode_mask(mask):
        import numpy as np

        mask = np.ascontiguousarray(mask, dtype=np.uint8)
        return {"mask_base64": base64.b64encode(mask.tobytes()).decode(),
                "shape": list(mask.shape)}

    @app.get("/metadata")
    def metadata():
        return identity

    @app.post("/segment")
    async def segment(request: SegmentRequest):
        if not request.text_prompt.strip():
            raise HTTPException(status_code=422, detail="text_prompt must not be empty")
        async with semaphore:
            rows = await asyncio.to_thread(backend.segment, decode(request.image_base64), request.text_prompt)
        return {"results": [{**encode_mask(row["mask"]), "box": row["box"],
                              "score": row["score"], "label": row["label"]} for row in rows]}

    @app.post("/segment_point")
    async def segment_point(request: PointRequest):
        if len(request.point_coords) != 2:
            raise HTTPException(status_code=422, detail="point_coords must be [x,y]")
        image = decode(request.image_base64)
        if not (0 <= request.point_coords[0] < image.width and 0 <= request.point_coords[1] < image.height):
            raise HTTPException(status_code=422, detail="point is outside image")
        async with semaphore:
            rows = await asyncio.to_thread(backend.segment_point, image, request.point_coords)
        return {"scores": [score for _, score in rows],
                "masks_base64": base64.b64encode(b"".join(
                    __import__("numpy").ascontiguousarray(mask, dtype=bool).tobytes()
                    for mask, _ in rows)).decode(),
                "masks_shape": [len(rows), image.height, image.width],
                "masks_dtype": "bool"}

    return app


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("serve", choices=["serve"])
    parser.add_argument("--port", type=int, default=8117)
    parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE)
    args = parser.parse_args(argv)
    identity = {"backend": "sam3.1-modelscope", "variant": "SAM3.1 Object Multiplex",
                "api": "/segment,/segment_point", "fully_loaded": False, **verify()}
    import uvicorn

    backend = Sam31Backend()
    identity.update(fully_loaded=True, **backend.loading,
                    input_session_mode="native_single_image_file",
                    output_box_contract="normalized xywh to pixel xyxy",
                    adapter_sha256=sha256(Path(__file__)))
    write_json(args.state_file, {"pid": os.getpid(), "start_ticks": process_identity(os.getpid()),
                                 "state": "models_loaded", "port": args.port,
                                 "identity": identity, "started_unix": time.time()})
    try:
        uvicorn.run(create_app(backend, identity), host="127.0.0.1", port=args.port)
    finally:
        write_json(args.state_file, {"state": "stopped", "stopped_unix": time.time(),
                                     "identity": identity})


if __name__ == "__main__":
    main()
