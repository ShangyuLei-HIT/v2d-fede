"""Qualification reuse is limited to isolated, unexercised high-level helpers."""
import hashlib
import json
from pathlib import Path
import pytest
from tools.fede.qualification_compatibility import validate, HELPER_PATH


def pair(tmp_path, *, helper="select_grasp", check_calls_helper=False, backend_changed=False):
    outputs=[]
    for label in ("parent","new"):
        output=tmp_path/label;tree=output/"execution_tree";tree.mkdir(parents=True)
        sources={HELPER_PATH: "class LogisticsSkills:\n    def select_grasp(self):\n        return 1\n    def get_robot_state(self):\n        return 2\n",
            "src/native_backend.py":"# native action source\n",
            "tools/fede/preflight_tote_full_api.py":"SOURCE = 'def policy(api):\\n    api.get_robot_state()\\n'\n",
            "tools/fede/preflight_compact_recording.py":"PROGRAM = 'def run(api):\\n    api.get_robot_state()\\n'\n"}
        if check_calls_helper:sources["tools/fede/preflight_tote_full_api.py"]="SOURCE = 'def policy(api):\\n    api.select_grasp({})\\n'\n"
        if label=="new":
            sources[HELPER_PATH]=sources[HELPER_PATH].replace("return 1" if helper=="select_grasp" else "return 2","return 3")
            if backend_changed:sources["src/native_backend.py"]+="# changed native semantics\n"
        manifest={}
        for name,source in sources.items():
            path=tree/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source)
            manifest[name]="sha256:"+hashlib.sha256(path.read_bytes()).hexdigest()
        (output/"execution_tree.json").write_text(json.dumps({"tree":str(tree),"copied_files":manifest}))
        for name in ("source_plan.json","materialized_deployments.json"):(output/name).write_text("{}\n")
        outputs.append(output)
    return outputs


def test_unexercised_helper_fix_preserves_native_interface_qualification(tmp_path):
    parent,new=pair(tmp_path)
    result=validate(parent,new)
    assert result["native_execution_sources_unchanged"] and not result["helpers_native_validated"]
    assert result["changed_sources"]==[HELPER_PATH]


@pytest.mark.parametrize("damage",["backend","other_method","check_invokes_helper"])
def test_unrelated_native_changes_or_used_helper_changes_rejected(tmp_path,damage):
    args={"backend_changed":True} if damage=="backend" else {"helper":"get_robot_state"} if damage=="other_method" else {"check_calls_helper":True}
    parent,new=pair(tmp_path,**args)
    with pytest.raises(ValueError):validate(parent,new)


@pytest.mark.parametrize("extra_change",[False,True])
def test_search_qualification_accepts_only_the_exact_early_convergence_guard(tmp_path,extra_change):
    parent,new=pair(tmp_path)
    relative="src/fede/eal/full_workflow.py"
    before="class EvolutionarySearch:\n    def search(self):\n        best = execute(initial)\n        for index in range(self.rounds):\n            evaluate_population()\n"
    after=before.replace("            evaluate_population()", "            if (best.score or 0.0) >= self.threshold:\n                break\n            evaluate_population()")
    if extra_change:after=after.replace("evaluate_population()","skip_physical_evaluation()")
    for campaign,source in ((parent,before),(new,after)):
        path=campaign/"execution_tree"/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(source)
        m=json.loads((campaign/"execution_tree.json").read_text());m["copied_files"][relative]="sha256:"+hashlib.sha256(path.read_bytes()).hexdigest()
        (campaign/"execution_tree.json").write_text(json.dumps(m))
    if extra_change:
        with pytest.raises(ValueError,match="exceed"):validate(parent,new)
    else:assert validate(parent,new)["search_initial_convergence_only"]
