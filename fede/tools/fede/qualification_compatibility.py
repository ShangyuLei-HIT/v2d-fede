"""Carry native interface checks across explicitly isolated helper-only fixes.

This does not declare new helpers physically verified. All native backends,
actions, predicates, drivers and timing writers must remain byte-identical.
Only the three named high-level helpers, which neither fixed native check
program invokes, may differ. Operational handoff tooling is separately bound.
"""
from __future__ import annotations
import ast
import hashlib
import json
from pathlib import Path

HELPERS = frozenset({"select_grasp", "move_to_pose", "move_synchronized"})
HELPER_PATH = "src/fede/eal/logistics_skills.py"
OPERATIONAL = frozenset({"tools/fede/qualification_compatibility.py",
                         "tools/fede/resume_after_recording_preflight.py",
                         "tools/fede/preflight_cap_logistics.py","tools/fede/preflight_tote_full_api.py"})
SEARCH_PATH = "src/fede/eal/full_workflow.py"
SOURCE_READ_PATH = "src/fede/eal/research_native_cap.py"


def file_hash(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(source, *, omit_helpers=False):
    tree = ast.parse(source)
    if omit_helpers:
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "LogisticsSkills":
                node.body = [method for method in node.body if not isinstance(method, ast.FunctionDef) or method.name not in HELPERS]
    return ast.dump(tree, include_attributes=False)


def validate(parent_campaign, destination_campaign):
    parent_campaign, destination_campaign = Path(parent_campaign).resolve(), Path(destination_campaign).resolve()
    old, new = [json.loads((path / "execution_tree.json").read_text()) for path in (parent_campaign,destination_campaign)]
    for manifest in (old,new):
        for name, expected in manifest["copied_files"].items():
            if file_hash(Path(manifest["tree"]) / name) != expected:
                raise ValueError("qualification execution tree changed: " + name)
    a,b = old["copied_files"],new["copied_files"]
    changed = {name for name in a.keys() | b.keys() if a.get(name) != b.get(name)}
    if changed - (OPERATIONAL | {HELPER_PATH, SEARCH_PATH, SOURCE_READ_PATH}):
        raise ValueError("native qualification cannot carry across these changed sources: " + str(sorted(changed)))
    parent_root,destination_root = Path(old["tree"]),Path(new["tree"])
    if SOURCE_READ_PATH in changed:
        before=ast.parse((parent_root/SOURCE_READ_PATH).read_text())
        after=ast.parse((destination_root/SOURCE_READ_PATH).read_text())
        found=[]
        for node in after.body:
            if isinstance(node,ast.ClassDef) and node.name == "ResearchSortingDataEngineAPI":
                found=[method for method in node.body if isinstance(method,ast.FunctionDef) and method.name == "source_excerpt"]
                node.body=[method for method in node.body if method not in found]
        if len(found)!=1 or ast.dump(before,include_attributes=False)!=ast.dump(after,include_attributes=False):
            raise ValueError("sorting source changes exceed the added read-only excerpt tool")
    if SEARCH_PATH in changed:
        before = ast.parse((parent_root/SEARCH_PATH).read_text())
        after = ast.parse((destination_root/SEARCH_PATH).read_text())
        found = False
        for node in after.body:
            if isinstance(node,ast.ClassDef) and node.name == "EvolutionarySearch":
                search = next(method for method in node.body if isinstance(method,ast.FunctionDef) and method.name == "search")
                loop = next(part for part in search.body if isinstance(part,ast.For))
                expected = ast.parse("if (best.score or 0.0) >= self.threshold:\n    break\n").body[0]
                if ast.dump(loop.body[0],include_attributes=False) != ast.dump(expected,include_attributes=False):
                    raise ValueError("search change is not the explicit initial-convergence guard")
                loop.body.pop(0);found = True
        if not found or ast.dump(before,include_attributes=False) != ast.dump(after,include_attributes=False):
            raise ValueError("search changes exceed the isolated early-convergence fix")
    if normalized((parent_root/HELPER_PATH).read_text(),omit_helpers=True) != normalized((destination_root/HELPER_PATH).read_text(),omit_helpers=True):
        raise ValueError("changes extend beyond the independently tested high-level helpers")
    # Check the actual fixed programs rather than infer coverage from a label.
    from_tools = [parent_root/"tools/fede/preflight_tote_full_api.py",parent_root/"tools/fede/preflight_compact_recording.py"]
    for path in from_tools:
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in {"SOURCE","PROGRAM"} for t in node.targets):
                source = ast.literal_eval(node.value)
                for call in ast.walk(ast.parse(source)):
                    if isinstance(call,ast.Call) and ((isinstance(call.func,ast.Attribute) and call.func.attr in HELPERS)
                        or isinstance(call.func,ast.Name) and call.func.id in HELPERS):
                        raise ValueError("fixed native qualification invokes a changed helper")
    for name in ("source_plan.json","materialized_deployments.json"):
        if (parent_campaign/name).read_bytes() != (destination_campaign/name).read_bytes():
            raise ValueError("qualification plan or native materialization changed")
    return {"schema":"fede.native_qualification_helper_compatibility.v1","parent_campaign":str(parent_campaign),
        "destination_campaign":str(destination_campaign),"parent_tree_manifest_sha256":file_hash(parent_campaign/"execution_tree.json"),
        "destination_tree_manifest_sha256":file_hash(destination_campaign/"execution_tree.json"),
        "changed_sources":sorted(changed),"unexercised_helper_changes":sorted(HELPERS),
        "native_execution_sources_unchanged":True,"helpers_native_validated":False,
        "search_initial_convergence_only": SEARCH_PATH in changed,
        "added_source_read_tool_unexercised_by_fixed_native_checks":SOURCE_READ_PATH in changed,
        "native_checks_replayed":False,"automatic_replay":False}
