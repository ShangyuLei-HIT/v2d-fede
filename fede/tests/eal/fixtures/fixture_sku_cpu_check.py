"""SDK-only USD integration fixture; never imports or starts SimulationApp."""

import copy
import json
import sys
from pathlib import Path
from unittest import mock

from pxr import Gf, Sdf, Usd, UsdShade

from fede.eal.scenes.compiler import _asset_logical, compile_scene
from fede.eal.scenes.fixture_skus import compare_original_opinions, validate_dispatch_geometry
from fede.eal.scenes.tote import sample_scene
from fede.eal.scenes.validation import validate_scene


def check(root, seed):
    spec = sample_scene(seed=seed, profile="fixture_sku_cpu_dev", split="dev")
    manifest = compile_scene(spec, root)
    report = validate_scene(root)
    assert report["valid"], report
    assert report["levels"]["V1"]["status"] == "unknown"
    assert report["fidelity"]["status"] == "passed"
    family = spec["task_binding"]["fixture_sku"]["family_id"]
    summary = {"family": family, "V0": report["levels"]["V0"]["status"],
               "V1": "unknown", "native_qualified": False,
               "scene_content_hash": manifest["scene_content_hash"], "negative_cases": []}
    if family == "source":
        return summary
    stage = Usd.Stage.Open(str(root / manifest["root_usd"]))
    stage.SetEditTarget(stage.GetSessionLayer())
    entry = spec["task_binding"]["fixture_sku"]["asset"]
    raw = Usd.Stage.Open(str(root / _asset_logical(Path(entry["asset_directory"]) / entry["root_usd"])))
    prefix = "/World/Fixtures/DispatchTable/NaturalSKU/Asset"
    original = compare_original_opinions(raw, stage, prefix)
    assert original["status"] == "passed", original
    assert original["checked_original_prims"] > 10
    dimensions = report["fixture_family"]["measurements"]
    assert dimensions["full_tote_and_acceptance_region_inside_support"]
    assert dimensions["raw_dependency_files"] >= 20
    assembly = json.loads((root / "fixture_sku_assembly.json").read_text())
    assert assembly["raw_authored_opinions_preserved"]
    assert len(assembly["mdl_closure"]["modules"]) == 4
    for module in assembly["mdl_closure"]["modules"]:
        assert manifest["files"][module["logical_path"]] == module["sha256"]
    for row in assembly["portable_PBR_added_from_original_inputs"]:
        assert row["pixel_equivalence"] == "not_established"
        uv = UsdShade.Shader(stage.GetPrimAtPath(row["material"] + "/SourceUVTransform"))
        assert all(abs(a - b) < 1e-7 for a, b in zip(uv.GetInput("scale").Get(), row["source_UV_scale"]))
        material = UsdShade.Material(stage.GetPrimAtPath(row["material"]))
        assert material.GetSurfaceOutput("mdl").HasConnectedSource()
        normal = UsdShade.Shader(stage.GetPrimAtPath(row["material"] + "/NormalTexture"))
        assert normal.GetInput("scale").Get()[1] == (-2.0 if row["source_normal_flip_V"] else 2.0)

    broken = copy.deepcopy(manifest)
    broken["dependencies"] = [d for d in broken["dependencies"] if not d["source_path"].startswith(entry["asset_directory"])]
    failure = validate_dispatch_geometry(stage, spec, broken, root)
    assert any("complete manifest closure" in error for error in failure["errors"])
    summary["negative_cases"].append("dependency_omission")
    changed = copy.deepcopy(spec)
    changed["task_binding"]["fixture_sku"]["asset"]["geometry"]["dimensions_m"][0] += 0.01
    failure = validate_dispatch_geometry(stage, changed, manifest, root)
    assert "closed raw SKU differs from frozen natural geometry" in failure["errors"]
    summary["negative_cases"].append("changed_geometry_catalog")

    native_path = root / manifest["sidecars"]["native_manifest"]
    read_text = Path.read_text
    for change in ("support", "label"):
        altered = json.loads(read_text(native_path))
        if change == "support":
            altered["regions"]["old_tote_destination"]["center_xyz"][2] += 0.02
        else:
            altered["fixture_family_geometry"]["label_world_center_xyz"][0] += 0.02

        def read(path, *args, payload=altered, **kwargs):
            return json.dumps(payload) if path == native_path else read_text(path, *args, **kwargs)

        with mock.patch.object(Path, "read_text", read):
            assert validate_dispatch_geometry(stage, spec, manifest, root)["status"] == "failed"
        summary["negative_cases"].append("changed_" + change + "_sidecar")

    top_path = prefix + entry["geometry"]["support_mesh"][len("/RootNode"):]
    top = stage.GetPrimAtPath(top_path)
    source_shader = next(p for p in Usd.PrimRange(stage.GetPrimAtPath(prefix))
                         if p.GetAttribute("info:mdl:sourceAsset"))
    for change in ("mesh", "mdl_parameter", "mdl_connection", "mdl_default_override",
                   "mdl_default_connection", "winning_material"):
        if change == "mesh":
            attribute = top.GetAttribute("points")
            values = attribute.Get()
            values[0] += Gf.Vec3f(0.01, 0, 0)
            attribute.Set(values)
        elif change == "mdl_parameter":
            UsdShade.Shader(source_shader).SetSourceAssetSubIdentifier("changed_material", "mdl")
        elif change == "mdl_connection":
            material = UsdShade.Material(source_shader.GetParent())
            material.GetSurfaceOutput("mdl").DisconnectSource()
        elif change in {"mdl_default_override", "mdl_default_connection"}:
            name = "inputs:reflection_roughness_constant"
            original_input = source_shader.GetAttribute(name)
            assert not (original_input and original_input.HasAuthoredValueOpinion())
            value = UsdShade.Shader(source_shader).CreateInput(
                "reflection_roughness_constant", Sdf.ValueTypeNames.Float)
            if change == "mdl_default_override":
                value.Set(0.99)
            else:
                shader = UsdShade.Shader.Define(stage, "/World/InjectedValue")
                shader.CreateIdAttr("UsdPrimvarReader_float")
                shader.CreateOutput("result", Sdf.ValueTypeNames.Float)
                value.ConnectToSource(shader.ConnectableAPI(), "result")
        else:
            material = UsdShade.Material.Define(stage, "/World/Injected")
            shader = UsdShade.Shader.Define(stage, "/World/Injected/Surface")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 0, 1))
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath("/World/Fixtures/DispatchTable")).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants)
        failed = compare_original_opinions(raw, stage, prefix)
        assert failed["status"] == "failed", (change, failed)
        if change.startswith("mdl_default_"):
            assert any(error.startswith("original_shader_parameter_added:") for error in failed["errors"])
        assert validate_dispatch_geometry(stage, spec, manifest, root)["status"] == "failed"
        summary["negative_cases"].append(change)
        stage.GetSessionLayer().Clear()
    assert compare_original_opinions(raw, stage, prefix)["status"] == "passed"
    return summary


if __name__ == "__main__":
    print(json.dumps(check(Path(sys.argv[1]).absolute(), int(sys.argv[2])), sort_keys=True))
