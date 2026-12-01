"""Acquire pinned public robot files without executing upstream code."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any


def fetch_github_description(profile: dict[str, Any], root: Path) -> dict[str, Any]:
    source = profile["source"]
    repository, revision = source["repository"], source["revision"]
    match = re.fullmatch(r"https://github\.com/([\w.-]+/[\w.-]+)", repository or "")
    if not match or not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Acquisition requires a GitHub repository and pinned 40-character commit")
    repo = match.group(1)
    prefix = source["subdirectory"].rstrip("/") + "/"
    if ".." in PurePosixPath(prefix).parts or prefix.startswith("/"):
        raise ValueError("Unsafe source subdirectory")
    package = (root / profile["asset_directory"]).resolve()
    if not package.is_relative_to(root.resolve()):
        raise ValueError("Asset directory escapes workspace")

    def read(url: str) -> bytes:
        last_error = None
        for _ in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    return response.read()
            except (OSError, TimeoutError) as error:
                last_error = error
        raise RuntimeError(f"Download failed: {url}") from last_error

    tree = json.loads(read(f"https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1"))
    if tree.get("truncated"):
        raise ValueError("Refusing an incomplete GitHub tree")
    files = [item for item in tree["tree"] if item["type"] == "blob" and item["path"].startswith(prefix)]
    if not files:
        raise ValueError(f"No files found under {prefix}")

    def fetch(item: dict[str, Any]) -> dict[str, Any]:
        relative = "source/" + item["path"][len(prefix):]
        path = (package / relative).resolve()
        if not path.is_relative_to(package):
            raise ValueError(f"Unsafe upstream path: {item['path']}")
        raw = path.read_bytes() if path.is_file() else read(
            f"https://raw.githubusercontent.com/{repo}/{revision}/{item['path']}")
        blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
        if blob != item["sha"]:
            raise ValueError(f"Source content mismatch; refusing to overwrite {path}")
        if raw.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"Unresolved Git LFS pointer: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(raw)
        return {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(),
                "git_blob_sha1": blob, "bytes": len(raw)}

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        manifest_files = list(pool.map(fetch, files))
    license_path = package / "source" / source.get("license_file", "LICENSE")
    if not license_path.is_file():
        raise ValueError("Acquired package is missing its declared license")
    manifest = {"repository": repository, "revision": revision,
                "source_subdirectory": source["subdirectory"], "license": source["license"],
                "license_path": str(license_path.relative_to(package)), "files": manifest_files}
    package.mkdir(parents=True, exist_ok=True)
    (package / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
