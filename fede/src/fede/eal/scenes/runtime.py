"""Resolve a sealed scene's native paths without sampling or rewriting it."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path


def native_directory(manifest_path, manifest):
    path = Path(manifest_path).resolve()
    root = path.parent if path.is_file() else path
    return (root / manifest["sidecars"]["native_manifest"]).parent


@contextmanager
def resolver_context(manifest_path, manifest):
    """Keep the frozen static USD resolver active for the entire native session."""
    from pxr import Ar

    path = Path(manifest_path).resolve()
    root = path.parent if path.is_file() else path
    paths = [str((root / name).resolve()) for name in
             manifest.get("metadata", {}).get("resolver_search_paths", [])]
    if paths:
        with Ar.ResolverContextBinder(Ar.DefaultResolverContext(paths)):
            yield
    else:
        yield


def configure_material_search(manifest_path, manifest):
    """Bind archived MDL roots after Kit starts, before loading the stage."""
    names = manifest.get("metadata", {}).get("mdl_runtime_search_roots", [])
    if not names:
        return
    import carb

    path = Path(manifest_path).resolve()
    root = path.parent if path.is_file() else path
    paths = [str((root / name).resolve()) for name in names]
    if any(not Path(path).is_dir() for path in paths):
        raise ValueError("An archived MDL search root is missing")
    carb.settings.get_settings().set("/renderer/mdl/searchPaths/custom", paths)
