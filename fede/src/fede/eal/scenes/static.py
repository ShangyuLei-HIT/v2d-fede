"""Import an authored EAL scene without changing any USD or native sidecar byte.

Static imports have their own spec schema: no fabricated sampling seed or RNG
streams. USD files retain their original relative tree below dependencies/fs.
Absolute resources fail by default. An explicitly requested wrapper may remap
asset-valued attributes/metadata to archived identical bytes. Absolute USD
composition arcs use separately derived parent-linked layers, validated against
all original authored specs and composed fields. Absolute native JSON resource
references, network resources and unresolved dependencies remain unsupported.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path, PurePosixPath

STATIC_SCHEMA = "fede.eal.static_scene_spec.v1"
ROBOTS = {"logistics_sorting": "g1_dex3", "tote_exchange": "pal_tiago_dual"}
SIDECAR_NAMES = ("manifest.json", "isaac_manifest.json", "task_scene.json", "semantics.json",
    "physics_mapping.json", "world_static.json", "parcel_manifest.json", "map.npz", "map.npy",
    "map.png", "map.json", "settings.toml", "camera_calibration.json")
SDK_MDL = Path("/isaac-sim/kit/mdl")


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _logical(path):
    return "dependencies/fs/" + Path(path).absolute().as_posix().lstrip("/")


def _write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _relative_asset(value, *, owner):
    value = str(value)
    if not value:
        return
    if (Path(value).is_absolute() or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value)
            or "[" in value or "\\" in value):
        raise ValueError(f"static asset cannot be relocated without rewriting bytes: {owner}: {value}")


def _shader_search_paths():
    # Order is explicit and becomes part of the imported scene input contract.
    return [p for p in (SDK_MDL / "core/Base", SDK_MDL / "core/mdl", SDK_MDL / "core", SDK_MDL / "user") if p.is_dir()]


def _mdl_references(path, search):
    # Unused SDK modules can have example resource defaults unrelated to this scene.
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(encoding="utf-8"), flags=re.DOTALL)
    references = re.findall(r'(?:texture_2d|texture_3d|texture_cube|light_profile|bsdf_measurement)\s*\(\s*"([^"\n]+)"', text)
    builtins = {"anno", "base", "df", "math", "state", "tex", "debug", "limits", "scene", "distilling_support"}
    for kind, name in re.findall(r"^\s*(using|import)\s+([:A-Za-z_0-9*]+)", text, re.MULTILINE):
        parts = [part for part in name.split("::") if part]
        if kind == "import":
            parts = parts[:-1]
        if not parts or parts[0] in builtins:
            continue
        module = "/".join(parts) + ".mdl"
        candidates = [path.parent / module, *(directory / module for directory in search)]
        if not any(candidate.is_file() for candidate in candidates):
            raise FileNotFoundError(f"unresolved static MDL import: {path}: {name}")
        references.append(module)
    return references


def _layer_references(layer):
    from pxr import Sdf

    references = set(layer.GetCompositionAssetDependencies()) | set(layer.GetExternalAssetDependencies())

    def inspect(value):
        if isinstance(value, Sdf.AssetPath):
            if value.path:
                references.add(value.path)
        elif isinstance(value, dict):
            for child in value.values():
                inspect(child)
        elif isinstance(value, (list, tuple)) or type(value).__name__ == "AssetPathArray":
            for child in value:
                inspect(child)

    def visit(path):
        obj = layer.GetObjectAtPath(path)
        if obj is None:  # Traversal also visits namespace-only variant paths.
            return
        for key in obj.ListInfoKeys():
            if key == "subLayerOffsets":  # Numeric offsets have no asset refs; SDK lacks a Python converter.
                continue
            inspect(obj.GetInfo(key))

    # Includes variants and inactive specs; dependency methods alone omit asset
    # attributes, including absolute shader defaults in flattened .usdc files.
    layer.Traverse("/", visit)
    return references


def _collect_dependencies(root, source, *, relocate_assets=False):
    from pxr import Ar, UsdUtils

    search = _shader_search_paths()
    with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(p) for p in search])):
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(root))
    if unresolved:
        raise FileNotFoundError("unresolved static USD dependencies: " + ", ".join(sorted(unresolved)))
    paths = {Path(layer.realPath).absolute() for layer in layers if layer.realPath}
    paths.update(Path(path).absolute() for path in assets)
    for layer in layers:
        for reference in set(layer.GetCompositionAssetDependencies()) | set(layer.GetExternalAssetDependencies()):
            if not (relocate_assets and Path(reference).is_absolute() and Path(reference).is_file()):
                _relative_asset(reference, owner=layer.realPath)
        for reference in _layer_references(layer):
            if relocate_assets and Path(reference).is_absolute():
                if not Path(reference).is_file():
                    raise FileNotFoundError(f"absolute static resource is unavailable: {reference}")
                paths.add(Path(reference).absolute())
            else:
                _relative_asset(reference, owner=layer.realPath)
    paths.update(source / name for name in SIDECAR_NAMES if (source / name).is_file())
    # USD does not traverse MDL imports. Preserve complete material folders and
    # the frozen SDK module tree, then audit literal resources below. Built-in
    # MDL modules belong to the runtime, whose version the native worker binds.
    mdl_paths = [path for path in paths if path.suffix == ".mdl"]
    active_mdl, pending_mdl = set(), list(mdl_paths)
    while pending_mdl:
        path = pending_mdl.pop()
        if path in active_mdl:
            continue
        active_mdl.add(path)
        for reference in _mdl_references(path, search):
            _relative_asset(reference, owner=path)
            target = next((p for p in [path.parent / reference, *(d / reference for d in search)] if p.is_file()), None)
            if target is None:
                raise FileNotFoundError(f"unresolved static MDL resource: {path}: {reference}")
            target = Path(os.path.abspath(target))
            paths.add(target)
            if target.suffix == ".mdl":
                pending_mdl.append(target)
    if mdl_paths:
        paths.update(path.absolute() for path in SDK_MDL.rglob("*") if path.is_file())
    for path in mdl_paths:
        paths.update(p.absolute() for p in path.parent.rglob("*") if p.is_file())
    # Native manifests can contain resource paths independently of composed USD.
    # Preserve their bytes and reject absolute executable resource references.
    def native_refs(value, owner):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {"asset_reference", "stage_file", "stage", "usd_path"} and isinstance(child, str):
                    _relative_asset(child, owner=owner)
                    candidate = Path(os.path.abspath(owner.parent / child))
                    if not candidate.is_file():
                        raise FileNotFoundError(f"missing native resource: {owner}: {child}")
                    # A source alias is copied as an additional byte-identical
                    # file when a JSON relative path uses a different spelling.
                    paths.add(candidate)
                elif isinstance(child, (dict, list)):
                    native_refs(child, owner)
        elif isinstance(value, list):
            for child in value:
                native_refs(child, owner)
    for name in ("manifest.json", "isaac_manifest.json"):
        path = source / name
        if path.is_file():
            native_refs(json.loads(path.read_text()), path)
    if any(not path.is_file() for path in paths):
        raise FileNotFoundError("static dependency closure contains missing resources")
    return sorted(paths), search, active_mdl


def _placements(paths, search, active_mdl, *, relocate_assets=False):
    """Preserve relative lookup even where historical '..' paths cross '/' .

    POSIX clamps such authored paths at its root. A nested package needs an
    additional byte-identical alias at the actual relative lookup location;
    aliases are normal indexed files, never package-external symlinks.
    """
    from pxr import Sdf

    result = {_logical(path): path for path in paths}
    pending = list(result.items())
    scanned = set()
    while pending:
        logical, source = pending.pop()
        if logical in scanned:
            continue
        scanned.add(logical)
        references = []
        if source.suffix.lower() in {".usd", ".usda", ".usdc"}:
            layer = Sdf.Layer.FindOrOpen(str(source))
            if not layer:
                raise ValueError(f"cannot open original static layer: {source}")
            references = list(_layer_references(layer))
        elif source.name in {"manifest.json", "isaac_manifest.json"}:
            def visit(value, references=references):
                if isinstance(value, dict):
                    for key, child in value.items():
                        if key in {"asset_reference", "stage_file", "stage", "usd_path"} and isinstance(child, str):
                            references.append(child)
                        elif isinstance(child, (dict, list)):
                            visit(child)
                elif isinstance(value, list):
                    for child in value:
                        visit(child)
            visit(json.loads(source.read_text()))
        elif source in active_mdl:
            references = _mdl_references(source, search)
        for reference in references:
            if not reference:
                continue
            if relocate_assets and Path(reference).is_absolute() and source.suffix.lower() in {".usd", ".usda", ".usdc"}:
                result.setdefault(_logical(reference), Path(reference).absolute())
                continue  # Original bytes retain the path; explicit wrapper owns relocation.
            _relative_asset(reference, owner=source)
            target = Path(os.path.abspath(source.parent / reference))
            if not target.is_file():
                found = next((directory / reference for directory in search if (directory / reference).is_file()), None)
                if found is None:
                    raise FileNotFoundError(f"static resource cannot be resolved: {source}: {reference}")
                target, destination = found.absolute(), _logical(found)
            else:
                destination = os.path.normpath(str(PurePosixPath(logical).parent / reference))
                if destination == ".." or destination.startswith("../") or Path(destination).is_absolute():
                    raise ValueError(f"static relative dependency escapes export package: {source}: {reference}")
            existing = result.get(destination)
            if existing is not None and _hash(existing) != _hash(target):
                raise ValueError(f"static dependency aliases conflict at {destination}")
            if existing is None:
                result[destination] = target
                pending.append((destination, target))
        if len(result) > 100000:
            raise ValueError("static dependency alias graph exceeds finite import budget")
    return result


def _composition_fields(stage, *, package_root=None, layer_identities=None):
    """Hash every composed field, normalizing only resource path spelling by bytes."""
    from pxr import Ar, Sdf, Usd

    from fede.eal.schema import sha256

    hashes, resources, file_hashes = {}, set(), {}
    layer_identities = layer_identities or {}
    owner = None

    def resource_identity(resolved):
        resolved = Path(resolved).resolve()
        if not resolved.is_file():
            raise ValueError(f"composed resource is unavailable: {resolved}")
        if package_root is not None and not resolved.is_relative_to(package_root.resolve()):
            raise ValueError(f"effective composed resource is outside static package: {resolved}")
        resources.add(str(resolved))
        if resolved not in file_hashes:
            file_hashes[resolved] = layer_identities.get(str(resolved), _hash(resolved))
        return file_hashes[resolved]

    def normalized(value):
        if isinstance(value, Sdf.AssetPath):
            if not value.path:
                return {"asset_bytes": None}
            resolved = Path(value.resolvedPath or str(Ar.GetResolver().Resolve(value.path)) or value.path)
            if not resolved.is_absolute() or not resolved.is_file():
                raise ValueError(f"composed asset cannot be independently resolved: {value.path}")
            return {"asset_bytes": resource_identity(resolved)}
        if isinstance(value, (Sdf.Reference, Sdf.Payload)) and layer_identities:
            identities = set()
            if value.assetPath:
                prim = owner.GetPrim() if hasattr(owner, "GetPrim") else owner
                for spec in prim.GetPrimStack() if prim else []:
                    for key in ("references", "payload"):
                        if not spec.HasInfo(key):
                            continue
                        operation = spec.GetInfo(key)
                        items = [item for name in ("explicitItems", "addedItems", "prependedItems",
                            "appendedItems", "deletedItems", "orderedItems") for item in getattr(operation, name)]
                        if value in items:
                            anchored = Sdf.ComputeAssetPathRelativeToLayer(spec.layer, value.assetPath)
                            resolved = str(Ar.GetResolver().Resolve(anchored))
                            if resolved:
                                identities.add(resource_identity(resolved))
                if len(identities) != 1:
                    raise ValueError(f"composition arc has ambiguous or missing source identity: {value}")
            return {"type": type(value).__name__, "asset_bytes": next(iter(identities), None),
                "prim_path": str(value.primPath), "offset": value.layerOffset.offset,
                "scale": value.layerOffset.scale, "custom_data": normalized(getattr(value, "customData", {}))}
        if layer_identities and type(value).__name__.endswith("ListOp"):
            return {"type": type(value).__name__, "explicit": value.isExplicit,
                **{name: normalized(getattr(value, name)) for name in ("explicitItems", "addedItems",
                    "prependedItems", "appendedItems", "deletedItems", "orderedItems")}}
        if isinstance(value, dict):
            return {str(key): normalized(child) for key, child in value.items()}
        if value is None or type(value) in (str, bool, int):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else {"nonfinite": repr(value)}
        try:
            buffer = memoryview(value)
        except TypeError:
            pass
        else:
            # Numeric USD arrays can contain millions of mesh components.
            # Exact typed buffer hashes preserve every component without a
            # huge lossy/truncated string or Python-list conversion.
            return {"type": type(value).__name__, "format": buffer.format,
                    "shape": list(buffer.shape),
                    "buffer_sha256": "sha256:" + hashlib.sha256(buffer.tobytes()).hexdigest()}
        try:
            return {"type": type(value).__name__, "items": [normalized(v) for v in value]}
        except TypeError:
            return {"type": type(value).__name__, "value": str(value)}

    def remember(key, value, source=None):
        nonlocal owner
        owner = source
        hashes[key] = sha256(normalized(value))

    for key in ("defaultPrim", "upAxis", "metersPerUnit", "timeCodesPerSecond", "framesPerSecond",
                "startTimeCode", "endTimeCode", "customLayerData", "documentation"):
        remember("stage:" + key, stage.GetMetadata(key))
    if layer_identities:
        instance_groups = {}
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.IsInstance():
                instance_groups.setdefault(str(prim.GetPrototype().GetPath()), []).append(str(prim.GetPath()))
        # Prototype names are generated by USD; the actual sharing partition
        # is semantic and must survive relocation without deinstancing.
        remember("stage:instance_sharing_groups", sorted(sorted(group) for group in instance_groups.values()))
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        remember(path + "#metadata", prim.GetAllMetadata(), prim)
        remember(path + "#flags", [prim.IsActive(), prim.IsLoaded(), prim.IsInstance(), prim.IsInstanceable()])
        for attr in prim.GetAttributes():
            name = str(attr.GetPath())
            remember(name + "#metadata", attr.GetAllMetadata())
            remember(name + "#default", attr.Get())
            remember(name + "#connections", attr.GetConnections())
            for time in attr.GetTimeSamples():
                remember(name + "#time:" + repr(time), attr.Get(time))
        for relationship in prim.GetRelationships():
            name = str(relationship.GetPath())
            remember(name + "#metadata", relationship.GetAllMetadata())
            remember(name + "#targets", relationship.GetTargets())
    return {"schema": "fede.eal.static_composed_fields.v1", "field_sha256": hashes,
            "normalized_scope": "all composed prim metadata, attributes/defaults/time samples/connections and relationships; asset content identity only"}, resources


def _verify_composition_derivation(root, record):
    """Rebuild each derived layer from its archived parent; permit only path edits.

    This validates every authored spec (including inactive variants and list-op
    order), independently of the separate composed-stage field comparison.
    No original filesystem locator is opened during this verification.
    """
    from pxr import Sdf, UsdUtils

    root = Path(root).resolve()
    layers = record["composition_layers"]
    by_derived = {item["derived_layer"]: item for item in layers}
    if len(by_derived) != len(layers) or not layers:
        raise ValueError("derived composition requires unique parent-linked layers")

    def local(logical):
        path = (root / logical).resolve()
        if Path(logical).is_absolute() or not path.is_relative_to(root) or not path.is_file():
            raise ValueError("derived composition target escapes or is missing")
        return path

    identities = {}
    for item in layers:
        original = local(item["original_layer"])
        derived = local(item["derived_layer"])
        if (_hash(original) != item["original_sha256"] or _hash(derived) != item["derived_sha256"]
                or original == derived):
            raise ValueError("derived composition parent/child bytes differ from provenance")
        paths = {row["before"]: row for row in item["asset_paths"]}
        if len(paths) != len(item["asset_paths"]):
            raise ValueError("derived layer has ambiguous path mappings")
        for row in paths.values():
            target = local(row["target"])
            parent = local(row["target_original"])
            if (_hash(parent) != row["target_original_sha256"]
                    or (derived.parent / row["after"]).resolve() != target):
                raise ValueError("derived composition path target is inconsistent")
            if row["target"] in by_derived:
                bound = by_derived[row["target"]]
                if (bound["original_layer"] != row["target_original"]
                        or bound["original_sha256"] != row["target_original_sha256"]):
                    raise ValueError("derived composition arc points to a different original layer")
            elif target != parent:
                raise ValueError("derived asset target must be archived original bytes")
        expected = Sdf.Layer.CreateAnonymous("expected.usda")
        original_layer = Sdf.Layer.FindOrOpen(str(original))
        expected.TransferContent(original_layer)
        seen = set()

        def rewrite(value, paths=paths, seen=seen):
            if not value:
                return value
            if value not in paths:
                raise ValueError("derived layer omits an authored asset path")
            seen.add(value)
            return paths[value]["after"]

        UsdUtils.ModifyAssetPaths(expected, rewrite)
        actual = Sdf.Layer.FindOrOpen(str(derived))
        if seen != paths.keys() or expected.ExportToString() != actual.ExportToString():
            raise ValueError("derived layer changed authored fields beyond declared path relocation")
        identities[str(derived)] = item["original_sha256"]
    return identities


def _composition_wrapper(source_stage, destination, original_root, search, placements):
    """Relocate the full USD graph into new parent-linked layers, never flatten.

    The archive retains all original bytes. New layers preserve references,
    payloads, instanceability, variants, offsets, list operations and time data.
    """
    from pxr import Ar, Sdf, Usd, UsdUtils

    originals = {}
    for logical, source in sorted(placements.items()):
        canonical = str(source.resolve())
        if canonical not in originals or logical == _logical(source):
            originals[canonical] = {"source": source, "logical": logical}
    layer_sources = {key: item for key, item in originals.items()
                     if item["source"].suffix.lower() in {".usd", ".usda", ".usdc"}}
    records = {}
    for key, item in layer_sources.items():
        logical = "composition/" + hashlib.sha256(key.encode()).hexdigest() + ".usda"
        records[key] = {"original_layer": item["logical"], "original_sha256": _hash(item["source"]),
                        "derived_layer": logical, "asset_paths": []}
    (destination / "composition").mkdir()
    with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(p) for p in search])):
        for key, item in layer_sources.items():
            parent = Sdf.Layer.FindOrOpen(str(item["source"]))
            record = records[key]
            target_path = destination / record["derived_layer"]
            child = Sdf.Layer.CreateNew(str(target_path))
            child.TransferContent(parent)
            mapped = {}

            def rewrite(value, mapped=mapped, parent=parent, target_path=target_path):
                if not value:
                    return value
                if value in mapped:
                    return mapped[value]["after"]
                if re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", value) or "[" in value or "\\" in value:
                    raise ValueError("unsupported derived composition asset path: " + value)
                anchored = Sdf.ComputeAssetPathRelativeToLayer(parent, value)
                resolved = str(Ar.GetResolver().Resolve(anchored))
                canonical = str(Path(resolved).resolve()) if resolved else ""
                if canonical not in originals:
                    raise ValueError("derived composition asset is not in original archive: " + value)
                original = originals[canonical]
                target = records[canonical]["derived_layer"] if canonical in records else original["logical"]
                after = os.path.relpath(destination / target, target_path.parent)
                mapped[value] = {"before": value, "after": after, "target": target,
                    "target_original": original["logical"], "target_original_sha256": _hash(original["source"])}
                return after

            UsdUtils.ModifyAssetPaths(child, rewrite)
            child.Save()
            record.update(asset_paths=list(mapped.values()), derived_sha256=_hash(target_path))
        source_identities = {key: row["original_sha256"] for key, row in records.items()}
        source_fields, _ = _composition_fields(source_stage, layer_identities=source_identities)
    effective = records[str(Path(source_stage.GetRootLayer().realPath).resolve())]["derived_layer"]
    record = {"schema": "fede.eal.static_asset_remaps.v1", "mode": "explicit_recursive_composition_layers",
        "original_root_usd": original_root, "original_root_sha256": _hash(destination / original_root),
        "effective_root_usd": effective, "effective_root_sha256": _hash(destination / effective),
        "remaps": [], "composition_layers": list(records.values()),
        "composed_fields_checked": len(source_fields["field_sha256"])}
    identities = _verify_composition_derivation(destination, record)
    with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(destination / _logical(p)) for p in search])):
        stage = Usd.Stage.Open(str(destination / effective))
        if not stage or stage.GetCompositionErrors():
            raise ValueError("derived composition does not compose without errors")
        actual_fields, _ = _composition_fields(stage, package_root=destination, layer_identities=identities)
        if actual_fields != source_fields:
            changed = sorted(k for k in source_fields["field_sha256"].keys() | actual_fields["field_sha256"].keys()
                if source_fields["field_sha256"].get(k) != actual_fields["field_sha256"].get(k))
            raise ValueError(f"derived composition altered composed fields: {changed[:10]}")
    _write(destination / "source_composed_fields.json", source_fields)
    _write(destination / "asset_remaps.json", record)
    return record


def _asset_wrapper(source_stage, destination, original_root, search, placements):
    """Write a narrow stronger layer for absolute asset-valued leaves only."""
    from pxr import Ar, Sdf, Usd

    if any(Path(value).is_absolute() for source in placements.values()
           if source.suffix.lower() in {".usd", ".usda", ".usdc"}
           for value in Sdf.Layer.FindOrOpen(str(source)).GetCompositionAssetDependencies()):
        return _composition_wrapper(source_stage, destination, original_root, search, placements)

    layer = Sdf.Layer.CreateNew(str(destination / "static_assets.usda"))
    layer.subLayerPaths = [original_root]
    original_layer = source_stage.GetRootLayer()
    for key in original_layer.pseudoRoot.ListInfoKeys():
        if key not in {"subLayers", "subLayerOffsets"}:
            layer.pseudoRoot.SetInfo(key, original_layer.pseudoRoot.GetInfo(key))
    layer.Save()
    remaps = []
    with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(p) for p in search])):
        source_fields, _ = _composition_fields(source_stage)
    with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(destination / _logical(p)) for p in search])):
        stage = Usd.Stage.Open(layer)
        if not stage:
            raise ValueError("cannot compose static asset wrapper")

        def remap(asset, *, path, metadata_key=None, dictionary_key=None, time=None):
            if not asset.path or not Path(asset.path).is_absolute():
                return None
            source = Path(asset.path).absolute()
            logical = _logical(source)
            target = destination / logical
            if not target.is_file() or _hash(target) != _hash(source):
                raise ValueError(f"static wrapper target is not the original resource bytes: {source}")
            item = {"object_path": path, "metadata_key": metadata_key,
                    "dictionary_key": dictionary_key, "time": time,
                    "before": asset.path, "after": logical, "content_sha256": _hash(target),
                    "source_resolved_path": str(source.resolve())}
            remaps.append(item)
            return Sdf.AssetPath(logical)

        def metadata(obj, target):
            def visit(value, key, nested=()):
                if isinstance(value, Sdf.AssetPath):
                    changed = remap(value, path=str(obj.GetPath()), metadata_key=key,
                                    dictionary_key=list(nested) if nested else None)
                    if changed is not None:
                        if nested:
                            target.SetMetadataByDictKey(key, ":".join(nested), changed)
                        else:
                            target.SetMetadata(key, changed)
                elif isinstance(value, dict):
                    for child_key, child in value.items():
                        visit(child, key, (*nested, str(child_key)))
                elif type(value).__name__ == "AssetPathArray" and any(Path(v.path).is_absolute() for v in value):
                    raise ValueError("static asset arrays need a separately validated relocation implementation")
            for key, value in obj.GetAllMetadata().items():
                visit(value, key)

        for prim in Usd.PrimRange.Stage(source_stage, Usd.TraverseInstanceProxies()):
            target = stage.GetPrimAtPath(prim.GetPath())
            if prim.IsInstanceProxy():
                # Any unhandled absolute field is caught by package-local
                # composition comparison. Never deinstance to force an edit.
                continue
            metadata(prim, target)
            for attr in prim.GetAttributes():
                target_attr = target.GetAttribute(attr.GetName())
                metadata(attr, target_attr)
                for time in [None, *attr.GetTimeSamples()]:
                    value = attr.Get() if time is None else attr.Get(time)
                    if isinstance(value, Sdf.AssetPath):
                        changed = remap(value, path=str(attr.GetPath()), time=time)
                        if changed is not None:
                            target_attr.Set(changed, Usd.TimeCode.Default() if time is None else time)
                    elif type(value).__name__ == "AssetPathArray" and any(Path(v.path).is_absolute() for v in value):
                        raise ValueError("static asset arrays need a separately validated relocation implementation")
            for relationship in prim.GetRelationships():
                metadata(relationship, target.GetRelationship(relationship.GetName()))
        layer.Save()
        effective_fields, _ = _composition_fields(stage, package_root=destination)
        if source_fields != effective_fields:
            changed = sorted(k for k in source_fields["field_sha256"].keys() | effective_fields["field_sha256"].keys()
                if source_fields["field_sha256"].get(k) != effective_fields["field_sha256"].get(k))
            raise ValueError(f"static wrapper altered composed content beyond equivalent asset relocation: {changed[:10]}")
    _write(destination / "source_composed_fields.json", source_fields)
    record = {"schema": "fede.eal.static_asset_remaps.v1", "mode": "explicit_asset_path_wrapper",
              "original_root_usd": original_root, "original_root_sha256": _hash(destination / original_root),
              "effective_root_usd": "static_assets.usda", "effective_root_sha256": _hash(destination / "static_assets.usda"),
              "remaps": remaps, "composed_fields_checked": len(source_fields["field_sha256"])}
    _write(destination / "asset_remaps.json", record)
    return record


def _measure_entities(stage, task, native):
    from pxr import Usd, UsdGeom, UsdPhysics

    registry, bindings, owners, barcodes = {}, {}, {}, {}
    cache = UsdGeom.XformCache()
    bounds = UsdGeom.BBoxCache(0., [UsdGeom.Tokens.default_, UsdGeom.Tokens.render,
                                 UsdGeom.Tokens.proxy], useExtentsHint=False)
    by_path = {}

    def add(identity, role, path, declared=None):
        if path in by_path:
            return by_path[path]
        if identity in registry:
            raise ValueError(f"duplicate static physical identity: {identity}")
        prim = stage.GetPrimAtPath(path)
        if not prim or not prim.IsActive():
            raise ValueError(f"static sidecar references missing/inactive prim: {identity}: {path}")
        matrix = cache.GetLocalToWorldTransform(prim)
        q = matrix.ExtractRotationQuat().GetNormalized()
        box = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
        finite_bounds = not box.IsEmpty() and all(math.isfinite(x) for v in (box.GetMin(), box.GetMax()) for x in v)
        collisions, bodies = [], []
        for child in Usd.PrimRange(prim):
            if child.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(child).GetCollisionEnabledAttr().Get() is not False:
                collisions.append(str(child.GetPath()))
            if child.HasAPI(UsdPhysics.RigidBodyAPI):
                mass = UsdPhysics.MassAPI(child).GetMassAttr().Get() if child.HasAPI(UsdPhysics.MassAPI) else None
                bodies.append({"prim_path": str(child.GetPath()), "authored_mass_kg": mass,
                    "kinematic": bool(UsdPhysics.RigidBodyAPI(child).GetKinematicEnabledAttr().Get())})
        result = {"entity_id": identity, "task_role": role, "prim_path": path,
            "parent_frame": "world", "position": list(matrix.ExtractTranslation()),
            "orientation": [*q.GetImaginary(), q.GetReal()],
            "geometry": {"world_bounds": [list(box.GetMin()), list(box.GetMax())] if finite_bounds else None,
                         "source": "composed_USD_readback"},
            "physics": {"dynamic": any(not b["kinematic"] for b in bodies),
                        "collision_prims": collisions, "rigid_bodies": bodies,
                        "mass_scope": "authored values; native density-derived mass not measured"},
            "authored_binding": copy.deepcopy(declared or {})}
        registry[identity], by_path[path] = result, identity
        return identity

    if task == "logistics_sorting":
        for identity, item in native["objects"].items():
            add(identity, "parcel", item["prim_path"], item)
            value = item.get("barcode", {}).get("value")
            if value:
                barcodes[identity] = str(value)
        targets = list(native["objects"])
        bindings["task_parcels"] = targets
        semantics = native.get("semantic_entities", {})
        for identity, item in semantics.items():
            if identity in registry or identity == "robot":
                continue
            role = {"feed_trough": "supply_fixture", "belt_platform": "conveyor", "reject_tray": "reject_region"}.get(identity, "fixture")
            bound = add(identity, role, item["prim_path"], item)
            if role != "fixture":
                bindings[role] = [bound]
        scanner = native["logistics_cycle"]["camera"]
        bindings["scanner"] = [add("scanner", "scanner", scanner["prim_path"], scanner)]
        task_binding = {"native_manifest": native, "task_contract": "physical_sorting_v2"}
        for required in ("supply_fixture", "conveyor"):
            if not bindings.get(required):
                raise ValueError(f"static sorting source lacks {required}")
    else:
        goal = native["task_spec"]["goal"]
        for item in native["bins"]:
            add(item["id"], "tote", item["prim_path"], item)
            if item.get("code"):
                barcodes[item["id"]] = item["code"]
        for item in native["products"] + native.get("inventory_products", []):
            add(item["id"], "goods", item["prim_path"], item)
            owners[item["id"]] = item["belongs_to"]
        targets = list(goal["product_ids"])
        bindings.update(loaded_tote=[goal["old_bin_id"]], spare_totes=list(goal["spare_bin_ids"]), target_goods=targets)
        for role, key in (("target_slot", "slot_id"), ("old_tote_destination", "destination_id"),
                          ("spare_region", "reserve_id"), ("terminal", "terminal_id")):
            item = native["regions"][goal[key]]
            entity_role = {"old_tote_destination": "destination"}.get(role, role)
            bindings[role] = [add(item["id"], entity_role, item["prim_path"], item)]
            if item.get("code"):
                barcodes[bindings[role][0]] = item["code"]
        for item in native.get("fixtures", []):
            add(item["id"], "fixture", item["prim_path"], item)
        task_binding = {"native_manifest": native, "task_contract": native["task_spec"]}
    robot = native["robot"]
    bindings["robot"] = [add("robot", "robot", robot["prim_path"], robot)]
    for identity, owner in owners.items():
        if owner not in registry or identity not in registry:
            raise ValueError("static inventory ownership references an unknown physical identity")
    if not targets or any(target not in registry for target in targets):
        raise ValueError("static task targets must name existing physical entities")
    return list(registry.values()), bindings, {"owners": owners, "target_entity_ids": targets,
        "barcodes": barcodes}, task_binding


def _initialization(task, native, source):
    """Freeze the actual legacy startup parameters without initializing Kit."""
    import ast
    import tomllib

    dependencies = []
    if task == "tote_exchange":
        clocks = {"physics_hz": native["physics_hz"], "control_hz": native["physics_hz"],
                  "policy_hz": 20, "settle_ticks": 480}
    else:
        repository = Path(__file__).absolute().parents[4]
        benchmark = repository / "assets/real2sim/logistics_sorting_benchmark"
        config = benchmark / "src/logistics_benchmark/runtime/session/config.py"
        defaults = next(node for node in ast.parse(config.read_text()).body
                        if isinstance(node, ast.ClassDef) and node.name == "Physics")
        values = {node.target.id: ast.literal_eval(node.value) for node in defaults.body
                  if isinstance(node, ast.AnnAssign) and node.target.id in
                  {"timestep", "control_hz", "policy_hz"}}
        base = benchmark / "configs/simulation.toml"
        dependencies.extend([config, base])
        for path in (base, source / "settings.toml"):
            if path.is_file():
                values.update(tomllib.loads(path.read_text()).get("physics", {}))
        frequency = 1.0 / values["timestep"]
        if not frequency.is_integer():
            raise ValueError("static native physics frequency must be integral")
        clocks = {"physics_hz": int(frequency), "control_hz": values["control_hz"],
                  "policy_hz": values["policy_hz"], "settle_ticks": int(10 * frequency)}
    return {**clocks, "robot": copy.deepcopy(native["robot"]),
            "devices": "fresh_session", "terminal": "empty_ledger",
            "source": "legacy_native_startup_contract", "native_state_measured": False}, dependencies


def _source_units(stage, task, native):
    from pxr import UsdGeom

    observed = {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
                "up_axis": str(UsdGeom.GetStageUpAxis(stage))}
    expected = {"meters_per_unit": 1.0, "up_axis": "Z"}
    if observed != expected:
        # Historical tote overlay roots omit metadata (USD falls back to cm/Y).
        # Its unchanged native World constructor applies metres/Z in memory.
        # Freeze that existing behavior; do not author a new overlay or rescale.
        layer = stage.GetRootLayer().pseudoRoot
        if (task != "tote_exchange" or native.get("meters_per_unit") != 1.0
                or native.get("up_axis") != "Z" or layer.HasInfo("metersPerUnit")
                or layer.HasInfo("upAxis")):
            raise ValueError("static source units disagree with the legacy native startup contract")
    return {"authored_stage_metadata": observed, "native_stage_units": expected,
            "native_override": "isaacsim.core.api.World(stage_units_in_meters=1); SimulationContext sets Z"}


def validate_static_spec(document):
    """Validate static inputs independently of the procedural sampler schema."""
    from fede.eal.scenes.contracts import REQUIRED_BINDINGS, TASK_ROLES, UNITS
    from fede.eal.schema import SchemaError, canonical_bytes

    required = {"schema", "task", "embodiment", "split", "episode_seed", "seed_policy_version",
                "streams", "units", "entities", "role_bindings", "inventory", "initialization",
                "task_binding", "source", "metadata"}
    if not isinstance(document, dict) or document.keys() != required:
        raise SchemaError("static SceneSpec has missing or unknown fields")
    canonical_bytes(document)
    if document["schema"] != STATIC_SCHEMA or document["metadata"].get("scene_mode") != "static":
        raise SchemaError("static SceneSpec requires its own schema and explicit static mode")
    if (document["episode_seed"] is not None or document["seed_policy_version"] != "not_applicable"
            or document["streams"] != {}):
        raise SchemaError("static SceneSpec cannot claim sampled seed or RNG streams")
    task = document["task"]["id"]
    if task not in ROBOTS or document["embodiment"]["id"] != ROBOTS[task]:
        raise SchemaError("unsupported static task/embodiment pair")
    if document["split"] not in {"train", "dev", "test"} or document["units"] != UNITS:
        raise SchemaError("invalid static split or units")
    by_id, paths = {}, set()
    for entity in document["entities"]:
        identity, prim = entity["entity_id"], entity["prim_path"]
        if not identity or identity in by_id or prim in paths or not prim.startswith("/"):
            raise SchemaError("static entity identities and physical paths must be unique")
        if entity["task_role"] not in TASK_ROLES[task] or entity["parent_frame"] != "world":
            raise SchemaError("static entities require known roles and measured world poses")
        if len(entity["position"]) != 3 or len(entity["orientation"]) != 4:
            raise SchemaError("invalid static measured pose")
        if abs(sum(v*v for v in entity["orientation"]) - 1) > 1e-8:
            raise SchemaError("static quaternion is not normalized")
        by_id[identity] = entity
        paths.add(prim)
    bindings = document["role_bindings"]
    if not REQUIRED_BINDINGS[task] <= bindings.keys():
        raise SchemaError("static task is missing required role bindings")
    for targets in bindings.values():
        if not isinstance(targets, list) or not targets or any(t not in by_id for t in targets):
            raise SchemaError("static role binding references missing entities")
    inventory = document["inventory"]
    if not inventory["target_entity_ids"] or any(t not in by_id for t in inventory["target_entity_ids"]):
        raise SchemaError("static inventory targets must exist")
    for identity, owner in inventory["owners"].items():
        if identity not in by_id or owner not in by_id:
            raise SchemaError("static inventory ownership must resolve")
    expected = bindings["task_parcels" if task == "logistics_sorting" else "target_goods"]
    if inventory["target_entity_ids"] != expected:
        raise SchemaError("static inventory must preserve the complete authored task")
    initialization = document["initialization"]
    for key in ("physics_hz", "control_hz", "policy_hz", "settle_ticks"):
        if type(initialization[key]) not in (int, float) or initialization[key] <= 0:
            raise SchemaError("invalid static initialization clock")
    if initialization["native_state_measured"] is not False:
        raise SchemaError("static import is not a native-state measurement")
    return copy.deepcopy(document)


def verify_static_manifest_files(document, root, resolver=None):
    """Verify every byte and static semantic binding without importing OpenUSD."""
    from fede.eal.scenes.contracts import (
        initialization_spec_hash,
        scene_spec_hash,
        validate_scene_manifest,
    )
    from fede.eal.schema import SchemaError

    manifest = validate_scene_manifest(document)
    if manifest.get("metadata", {}).get("scene_mode") != "static":
        raise SchemaError("not an explicit static scene manifest")
    root = Path(root).resolve()
    resolver = dict(resolver or {})
    if resolver.keys() - manifest["files"].keys():
        raise SchemaError("static resolver contains unknown logical paths")
    resolved, size = {}, 0
    for logical, expected in manifest["files"].items():
        path = Path(resolver[logical]) if logical in resolver else root / logical
        if logical not in resolver:
            current = root
            for part in PurePosixPath(logical).parts:
                current /= part
                if current.is_symlink():
                    raise SchemaError(f"static package symlink is forbidden: {logical}")
            if not path.resolve().is_relative_to(root):
                raise SchemaError(f"static package path escapes root: {logical}")
        if not path.is_file() or _hash(path) != expected:
            raise SchemaError(f"static dependency missing or hash mismatch: {logical}")
        resolved[logical], size = path, size + path.stat().st_size
    spec = validate_static_spec(json.loads(resolved[manifest["scene_spec_path"]].read_text()))
    if scene_spec_hash(spec) != manifest["scene_spec_hash"]:
        raise SchemaError("static SceneSpec identity mismatch")
    if initialization_spec_hash(spec["initialization"]) != manifest["initialization_spec_hash"]:
        raise SchemaError("static initialization identity mismatch")
    for key in ("task", "embodiment", "units", "entities"):
        if spec[key] != manifest[key]:
            raise SchemaError(f"static manifest {key} differs from frozen spec")
    if spec["role_bindings"] != manifest["bindings"]:
        raise SchemaError("static manifest bindings differ from frozen spec")
    native = json.loads(resolved[manifest["sidecars"]["native_manifest"]].read_text())
    if native != spec["task_binding"]["native_manifest"]:
        raise SchemaError("static native sidecar differs from frozen task binding")
    original_root = spec["source"].get("original_root_usd", manifest["root_usd"])
    if _hash(resolved[original_root]) != spec["source"]["root_usd_sha256"]:
        raise SchemaError("static root USD is not the original authored byte stream")
    if manifest["root_usd"] != spec["source"].get("effective_root_usd", original_root):
        raise SchemaError("static effective root differs from frozen source contract")
    if spec["source"].get("asset_relocation"):
        relocation = spec["source"]["asset_relocation"]
        record = json.loads(resolved[relocation["remap_path"]].read_text())
        if (record["effective_root_usd"] != manifest["root_usd"]
                or record["original_root_usd"] != original_root
                or record["original_root_sha256"] != spec["source"]["root_usd_sha256"]
                or record["effective_root_sha256"] != _hash(resolved[manifest["root_usd"]])):
            raise SchemaError("static wrapper does not match the frozen original/effective byte identities")
        for remap in record["remaps"]:
            if remap["after"] not in resolved or _hash(resolved[remap["after"]]) != remap["content_sha256"]:
                raise SchemaError("static wrapper resource differs from archived original bytes")
    if spec["source"]["resolver_search_paths"] != manifest["metadata"]["resolver_search_paths"]:
        raise SchemaError("static resolver search order differs from frozen source contract")
    if spec["source"]["resolver_search_paths"] != manifest["metadata"].get("mdl_runtime_search_roots"):
        raise SchemaError("static MDL search roots differ from the frozen resolver contract")
    if json.loads(resolved[manifest["sidecars"]["initialization"]].read_text()) != spec["initialization"]:
        raise SchemaError("static initialization sidecar differs from frozen source contract")
    return {"status": "passed", "files_checked": len(resolved), "bytes_checked": size,
            "scene_content_hash": manifest["scene_content_hash"], "scene_mode": "static"}


def validate_static_scene(path):
    """Reopen the imported composition and prove its dependencies stay in-package.

    V1 remains unknown: readback does not prove manipulation feasibility. Neither
    procedural map thresholds nor native certificates are applied to old scenes.
    """
    from fede.eal.scenes.contracts import logical_path

    path = Path(path)
    root = path.parent if path.is_file() else path
    manifest_path = path if path.is_file() else root / "scene_manifest.json"
    report = {"schema": "fede.eal.scene_static_validation.v1", "valid": False,
        "scope": "static_original_bytes", "levels": {
        "V0": {"status": "failed", "checks": []},
        "V1": {"status": "unknown", "checks": ["authored legacy scene; feasibility not certified"]},
        "V2": {"status": "not_run", "checks": []}, "V3": {"status": "not_run", "checks": []}},
        "errors": []}
    try:
        from pxr import Ar, Usd, UsdUtils

        manifest = json.loads(manifest_path.read_text())
        report["bytes"] = verify_static_manifest_files(manifest, root)
        spec = json.loads((root / manifest["scene_spec_path"]).read_text())
        relocation = spec["source"].get("asset_relocation")
        remap_record = json.loads((root / relocation["remap_path"]).read_text()) if relocation else None
        layer_identities = None
        if remap_record and remap_record.get("mode") == "explicit_recursive_composition_layers":
            declared = {item[key] for item in remap_record["composition_layers"]
                        for key in ("original_layer", "derived_layer")}
            declared.update(row[key] for item in remap_record["composition_layers"]
                            for row in item["asset_paths"] for key in ("target", "target_original"))
            if not declared <= manifest["files"].keys():
                raise ValueError("derived composition provenance references unindexed bytes")
            layer_identities = _verify_composition_derivation(root, remap_record)
        archived_absolute = {value for item in remap_record["remaps"]
            for value in (item["before"], item["source_resolved_path"])} if remap_record else set()
        search = [root / logical_path(p) for p in manifest["metadata"]["resolver_search_paths"]]
        root = root.resolve()
        with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(p.resolve()) for p in search])):
            stage = Usd.Stage.Open(str(root / manifest["root_usd"]))
            if not stage:
                raise ValueError("static root USD cannot be composed")
            if stage.GetCompositionErrors():
                raise ValueError(f"static USD composition errors: {stage.GetCompositionErrors()}")
            layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(root / manifest["root_usd"]))
            unresolved = [p for p in unresolved if p not in archived_absolute]
            if unresolved:
                raise ValueError(f"static dependencies remain unresolved: {sorted(unresolved)}")
            checked = set()
            for dependency in [*(layer.realPath for layer in layers), *assets]:
                dependency = Path(dependency).resolve()
                if not dependency.is_relative_to(root):
                    if str(dependency) in archived_absolute:
                        continue  # Retained raw layer metadata is shadowed by a verified wrapper leaf.
                    raise ValueError(f"static composition used an external dependency: {dependency}")
                logical = dependency.relative_to(root).as_posix()
                if logical not in manifest["files"]:
                    raise ValueError(f"static composed dependency is unindexed: {logical}")
                checked.add(logical)
            if remap_record:
                composed, effective_resources = _composition_fields(stage, package_root=root,
                                                                    layer_identities=layer_identities)
                expected = json.loads((root / relocation["source_composition_path"]).read_text())
                if composed != expected:
                    changed = sorted(key for key in expected["field_sha256"].keys() | composed["field_sha256"].keys()
                                     if expected["field_sha256"].get(key) != composed["field_sha256"].get(key))
                    raise ValueError(f"static wrapper does not preserve all original composed fields: {changed[:20]}")
                for resource in effective_resources:
                    logical = Path(resource).relative_to(root).as_posix()
                    if logical not in manifest["files"]:
                        raise ValueError(f"effective static asset is unindexed: {logical}")
                    checked.add(logical)
            # UsdUtils stops at MDL assets. Independently follow the actual
            # module/resource closure using the frozen package search order.
            pending_mdl = [Path(p) for p in assets if str(p).endswith(".mdl")]
            checked_mdl = set()
            while pending_mdl:
                material = pending_mdl.pop().resolve()
                if material in checked_mdl:
                    continue
                checked_mdl.add(material)
                for reference in _mdl_references(material, search):
                    _relative_asset(reference, owner=material)
                    target = next((p for p in [material.parent / reference,
                        *(directory / reference for directory in search)] if p.is_file()), None)
                    if target is None or not target.resolve().is_relative_to(root):
                        raise ValueError(f"static MDL resource is not package local: {reference}")
                    target = target.resolve()
                    if target.relative_to(root).as_posix() not in manifest["files"]:
                        raise ValueError(f"static MDL resource is unindexed: {target}")
                    if target.suffix == ".mdl":
                        pending_mdl.append(target)
            native = json.loads((root / manifest["sidecars"]["native_manifest"]).read_text())
            if _source_units(stage, manifest["task"]["id"], native) != spec["initialization"]["stage_units"]:
                raise ValueError("static authored stage units differ from original source")
            measured = _measure_entities(stage, manifest["task"]["id"], native)
            if measured[0] != spec["entities"] or measured[1] != spec["role_bindings"] or measured[2] != spec["inventory"]:
                raise ValueError("static USD readback differs from original source geometry or inventory")
        report["valid"] = True
        report["levels"]["V0"] = {"status": "passed", "checks": [
            "all indexed original bytes verified", "composed USD references resolve inside package",
            "entity pose/geometry/physics/inventory readback agrees with original source"],
            "measurements": {"resolved_dependencies": len(checked),
                "equivalent_asset_remaps": len(remap_record["remaps"]) if remap_record else 0}}
        if layer_identities:
            report["levels"]["V0"]["checks"].append(
                "every derived USD layer equals its archived parent after declared path-only edits")
            report["levels"]["V0"]["measurements"].update(
                derived_composition_layers=len(layer_identities),
                composed_fields_checked=remap_record["composed_fields_checked"])
    except Exception as exc:  # noqa: BLE001 - report SDK failures without certifying them
        report["errors"].append(f"{type(exc).__name__}: {exc}")
    for level in report["levels"].values():
        level.setdefault("measurements", {})
        level.setdefault("evidence_refs", [])
    return report


def import_static_scene(source, output, *, task, robot=None, split="dev", relocate_assets=False):
    """Create a new, original-byte static package; never mutate the source."""
    from pxr import Ar, Usd

    from fede.eal.scenes.contracts import (
        UNITS,
        initialization_spec_hash,
        scene_content_hash,
        scene_spec_hash,
        validate_scene_manifest,
    )
    from fede.eal.schema import sha256

    if task not in ROBOTS or robot not in (None, "g1_dex3", "pal_tiago_dual"):
        raise ValueError("unsupported static task/embodiment pair")
    if type(relocate_assets) is not bool:
        raise ValueError("static asset relocation must be explicitly boolean")
    source, output = Path(source).absolute(), Path(output).absolute()
    if not source.is_dir():
        raise FileNotFoundError(f"static scene root is not a directory: {source}")
    root = source / "scene.usda"
    native_path = source / ("manifest.json" if task == "tote_exchange" else "isaac_manifest.json")
    if not root.is_file() or not native_path.is_file():
        raise FileNotFoundError("static source needs scene.usda and its native task manifest")
    partial = output.with_name("." + output.name + ".partial")
    if output.exists() or partial.exists():
        raise FileExistsError(f"refusing to overwrite static import or partial evidence: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial.mkdir()
    try:
        native = json.loads(native_path.read_text())
        initialization, configs = _initialization(task, native, source)
        paths, search, active_mdl = _collect_dependencies(root, source, relocate_assets=relocate_assets)
        paths.extend(configs)
        placements = _placements(paths, search, active_mdl, relocate_assets=relocate_assets)
        with Ar.ResolverContextBinder(Ar.DefaultResolverContext([str(p) for p in search])):
            stage = Usd.Stage.Open(str(root))
            if not stage or stage.GetCompositionErrors():
                raise ValueError("original static scene does not compose without errors")
            initialization["stage_units"] = _source_units(stage, task, native)
            entities, bindings, inventory, task_binding = _measure_entities(stage, task, native)
        dependencies = []
        for logical, original in sorted(placements.items()):
            destination = partial / logical
            destination.parent.mkdir(parents=True, exist_ok=True)
            before = _hash(original)
            shutil.copyfile(original, destination)
            if _hash(original) != before or _hash(destination) != before:
                raise ValueError(f"source changed during static byte import: {original}")
            dependencies.append({"logical_path": logical, "sha256": before,
                "kind": "original_authored_bytes", "source_path": str(original),
                "storage_commitment": "embedded_original_bytes"})
        resolver_paths = [_logical(p) for p in search if any(p in f.parents for f in paths)]
        remap_record = _asset_wrapper(stage, partial, _logical(root), search, placements) if relocate_assets else None
        effective_root = remap_record["effective_root_usd"] if remap_record else _logical(root)
        source_identity = {"root_usd_sha256": _hash(root), "native_manifest_sha256": _hash(native_path),
            "original_files": {item["logical_path"]: item["sha256"] for item in dependencies},
            "importer_sha256": _hash(__file__), "resolver_search_paths": resolver_paths,
            "original_root_usd": _logical(root), "effective_root_usd": effective_root,
            "asset_relocation": {"mode": remap_record["mode"], "remap_path": "asset_remaps.json",
                "source_composition_path": "source_composed_fields.json"} if remap_record else None}
        selected_robot = robot or ROBOTS[task]
        spec = {"schema": STATIC_SCHEMA, "task": {"id": task, "version":
                    "physical_sorting_v2" if task == "logistics_sorting" else native["task_spec"]["task_version"]},
            "embodiment": {"id": selected_robot, "profile_sha256": sha256(native["robot"]),
                           "version": "authored_native_robot_contract"},
            "split": split, "episode_seed": None, "seed_policy_version": "not_applicable", "streams": {},
            "units": UNITS, "entities": entities, "role_bindings": bindings, "inventory": inventory,
            "initialization": initialization, "task_binding": task_binding, "source": source_identity,
            "metadata": {"scene_mode": "static", "randomization_applied": False,
                         "initialization_scope": "authored poses and legacy startup; no measured native state"}}
        validate_static_spec(spec)
        _write(partial / "static_scene_spec.json", spec)
        _write(partial / "static_geometry.json", {"entities": entities, "bindings": bindings,
                                                   "inventory": inventory, "units": UNITS})
        _write(partial / "initialization.json", initialization)
        files = {p.relative_to(partial).as_posix(): _hash(p)
                 for p in sorted(partial.rglob("*")) if p.is_file()}
        sidecars = {"native_manifest": _logical(native_path), "scene_geometry": "static_geometry.json",
                    "initialization": "initialization.json"}
        if remap_record:
            sidecars.update(asset_remaps="asset_remaps.json", source_composed_fields="source_composed_fields.json")
        for name in SIDECAR_NAMES:
            if (source / name).is_file():
                sidecars[Path(name).stem] = _logical(source / name)
        manifest = {"schema": "fede.eal.scene_manifest.v1", "scene_spec_hash": scene_spec_hash(spec),
            "scene_content_hash": scene_content_hash(files),
            "initialization_spec_hash": initialization_spec_hash(initialization),
            "task": spec["task"], "embodiment": spec["embodiment"], "root_usd": effective_root,
            "scene_spec_path": "static_scene_spec.json", "files": files, "entities": entities,
            "sidecars": sidecars, "dependencies": dependencies, "units": UNITS, "bindings": bindings,
            "metadata": {"scene_mode": "static", "source_root": str(source),
                "native_qualification": "not_certified", "resolver": "ArDefaultResolver_explicit_search_path_v1",
                "resolver_search_paths": resolver_paths,
                "mdl_runtime_search_roots": [_logical(p) for p in search]
                    if any(p.suffix == ".mdl" for p in paths) else [],
                "asset_reference_relocation": source_identity["asset_relocation"],
                "effective_root_sha256": _hash(partial / effective_root),
                "original_root_sha256": source_identity["root_usd_sha256"]}}
        validate_scene_manifest(manifest)
        _write(partial / "scene_manifest.json", manifest)
        report = validate_static_scene(partial)
        _write(partial / "static_validation.json", report)
        if not report["valid"]:
            raise ValueError("static relocation validation failed: " + "; ".join(report["errors"]))
        os.rename(partial, output)
        return manifest
    except Exception as exc:
        _write(partial / "import_error.json", {"status": "failed", "reason": f"{type(exc).__name__}: {exc}",
            "source_writes_performed": False, "partial_retained": True})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=sorted(ROBOTS), required=True)
    parser.add_argument("--robot")
    parser.add_argument("--split", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--relocate-assets", action="store_true",
                        help="explicit original-byte archive plus equivalent asset-path-only wrapper")
    args = parser.parse_args()
    manifest = import_static_scene(args.scene, args.output, task=args.task, robot=args.robot,
                                  split=args.split, relocate_assets=args.relocate_assets)
    print(json.dumps({"scene_manifest": str(args.output / "scene_manifest.json"),
                      "scene_content_hash": manifest["scene_content_hash"], "scene_mode": "static"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
