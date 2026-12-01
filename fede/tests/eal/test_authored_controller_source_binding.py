"""CPU import/archive provenance; no native/GPU/model execution or grasp proof."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from fede.eal.functional_alignment_acceptance import NATIVE_ACTION_SOURCES, REQUIRED_SOURCES
from fede.rsi.round_archive import snapshot_agent
from tools.fede import prepare_eal_agent_research as preparation


CANONICAL='assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark/scripted.py'
EXPANDED='src/logistics_benchmark/scripted.py'
ROOT=Path(__file__).resolve().parents[2]


def test_normal_catalog_imports_canonical_scripted_even_with_an_expanded_shadow_copy(tmp_path):
    # Fresh interpreter avoids an already imported package disguising which
    # path the normal worker's catalog-first startup actually selects.
    shadow=tmp_path/'expanded/src/logistics_benchmark'
    shadow.mkdir(parents=True)
    (shadow/'__init__.py').write_text('')
    (shadow/'scripted.py').write_text("raise AssertionError('unexecuted expanded copy was selected')\n")
    code='''import hashlib,json,sys
from pathlib import Path
root,shadow=map(Path,sys.argv[1:])
sys.path[:0]=[str(shadow),str(root/'src'),str(root)]
from fede.eal.scenes.catalog import sorting_runtime_contract
sorting_runtime_contract()
import logistics_benchmark.scripted as scripted
p=Path(scripted.__file__).resolve()
print(json.dumps({'path':str(p),'sha256':'sha256:'+hashlib.sha256(p.read_bytes()).hexdigest()}))
'''
    result=subprocess.run([sys.executable,'-c',code,str(ROOT),str(shadow.parent)],
        cwd=tmp_path,check=True,capture_output=True,text=True)
    actual=json.loads(result.stdout.strip().splitlines()[-1])
    expected=ROOT/CANONICAL
    assert actual=={'path':str(expected.resolve()),
        'sha256':'sha256:'+hashlib.sha256(expected.read_bytes()).hexdigest()}
    assert (shadow/'scripted.py').read_bytes()!=expected.read_bytes()


def test_selected_sources_and_actual_agent_archive_use_the_same_canonical_key(tmp_path,monkeypatch):
    workspace=tmp_path/'workspace'
    canonical=workspace/CANONICAL;canonical.parent.mkdir(parents=True)
    canonical.write_text('# CPU fixture canonical executed source\n')
    expanded=workspace/EXPANDED;expanded.parent.mkdir(parents=True)
    expanded.write_text('# CPU fixture unused expanded source with different bytes\n')
    launcher=workspace/'tools/run_isaac_python.sh';launcher.parent.mkdir(parents=True)
    launcher.write_text('# CPU fixture launcher; never executed\n')
    # selected_sources archives source calibration and the full frozen guide.
    for name in ('assets/robots/pal_tiago_dual/grasp_calibration.json',
                 'assets/real2sim/logistics_sorting_benchmark/assets/robot/calibration.json'):
        calibration=workspace/name;calibration.parent.mkdir(parents=True,exist_ok=True)
        calibration.write_text('{"CPU_fixture_only":true}\n')
    guide_name='configs/fede/skills/native_protocols/loaded_tote_tools_v1.md'
    guide=workspace/guide_name;guide.parent.mkdir(parents=True,exist_ok=True)
    guide.write_text('# CPU fixture full protocol guide; never physical evidence\n')
    monkeypatch.setattr(preparation,'ROOT',workspace)
    files=preparation.selected_sources({'source_files':[]})
    assert CANONICAL in files and EXPANDED not in files
    snapshot=snapshot_agent(tmp_path/'archive',workspace,files,{'cpu_fixture_only':True})
    digest='sha256:'+hashlib.sha256(canonical.read_bytes()).hexdigest()
    assert snapshot['files'][CANONICAL]['sha256']==digest
    assert EXPANDED not in snapshot['files']
    blob=tmp_path/'archive/agent_revisions'/snapshot['agent_revision'][7:]/snapshot['files'][CANONICAL]['blob']
    assert blob.read_bytes()==canonical.read_bytes()
    guide_blob=tmp_path/'archive/agent_revisions'/snapshot['agent_revision'][7:]/snapshot['files'][guide_name]['blob']
    assert guide_name in files and guide_blob.read_bytes()==guide.read_bytes()
    assert CANONICAL in REQUIRED_SOURCES and CANONICAL in NATIVE_ACTION_SOURCES
    assert EXPANDED not in REQUIRED_SOURCES


def test_native_worker_imports_canonical_grasp_before_task_initialization(tmp_path):
    # A staged tree expands src/logistics_benchmark into a second real copy.
    # TIAGO tote does not prime the package through the sorting catalog.
    # Execute the actual entry module in a fresh interpreter with a broken
    # expanded copy first, then resolve the real grasp/config implementations.
    import shutil

    worker = 'tools/run_eal_scene_native.py'
    workspace = tmp_path/'frozen'
    entry = workspace/worker
    entry.parent.mkdir(parents=True)
    shutil.copy2(ROOT/worker,entry)
    package = 'assets/real2sim/logistics_sorting_benchmark/src/logistics_benchmark'
    shutil.copytree(ROOT/package,workspace/package,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shadow = workspace/'src/logistics_benchmark'
    shadow.mkdir(parents=True)
    (shadow/'__init__.py').write_text("raise AssertionError('expanded benchmark selected before native initialization')\n")
    code = '''import hashlib,json,runpy,sys
from pathlib import Path
sys.dont_write_bytecode=True
root,frozen=map(Path,sys.argv[1:])
sys.path[:0]=[str(frozen/'src'),str(root/'src'),str(root)]
runpy.run_path(str(frozen/'tools/run_eal_scene_native.py'),run_name='source_binding_query')
from logistics_benchmark.runtime.helpers import grasp
from logistics_benchmark.runtime.session import config
assert callable(grasp.candidates) and config.Grasp().aperture_error == .008
assert 'isaacsim' not in sys.modules and 'carb' not in sys.modules
print(json.dumps({name:{'path':str(Path(module.__file__).resolve()),
    'sha256':'sha256:'+hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
    for name,module in [('grasp',grasp),('config',config)]}))
'''
    result=subprocess.run([sys.executable,'-c',code,str(ROOT),str(workspace)],
        cwd=tmp_path,check=True,capture_output=True,text=True)
    actual=json.loads(result.stdout.strip().splitlines()[-1])
    for name,relative in [('grasp','runtime/helpers/grasp.py'),('config','runtime/session/config.py')]:
        expected=workspace/package/relative
        assert actual[name]=={'path':str(expected.resolve()),
            'sha256':'sha256:'+hashlib.sha256((ROOT/package/relative).read_bytes()).hexdigest()}
    assert worker in REQUIRED_SOURCES and worker in NATIVE_ACTION_SOURCES
    assert worker in preparation.selected_sources({'source_files':[]})
