"""Isolated CPU staging fixtures; no real campaign, SDK, provider or assets."""
from pathlib import Path
import copy,json,subprocess,shutil
import pytest
from tools.fede import focused_parcel_rsi as stage
from tools.fede import prepare_eal_agent_research as prepare
from fede.eal.schema import sha256
from fede.eal.scenes.contracts import file_sha256
from fede.rsi.round_archive import snapshot_agent,verify_agent

BENCH=Path('assets/real2sim/logistics_sorting_benchmark')
CALIBRATIONS=stage.NATIVE_CALIBRATION_FILES

def write(p,text):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text);return p

@pytest.fixture
def fixture(tmp_path,monkeypatch):
 workspace=tmp_path/'CPU_fixture_workspace';workspace.mkdir()
 for directory in ['src/fede','src/fede_runtime','tools/fede','configs/eal/planning',str(BENCH/'src/logistics_benchmark'),str(BENCH/'vendor'),str(BENCH/'configs')]:
  (workspace/directory).mkdir(parents=True,exist_ok=True)
 for name in ['src/fede/__init__.py','src/sentinel.py','tools/fede/focused_parcel_rsi.py','tools/run_isaac_python.sh',str(BENCH/'src/logistics_benchmark/__init__.py')]:write(workspace/name,'# CPU fixture only\n')
 for n in CALIBRATIONS:write(workspace/n,json.dumps({'CPU_fixture':True,'source':n})+'\n')
 write(workspace/'configs/fede/skills/native_protocols/loaded_tote_tools_v1.md',
       '# CPU fixture frozen protocol guide\n')
 for n in ['assets/robots/pal_tiago_dual/profile.json','assets/robots/pal_tiago_dual/large.usd','assets/robots/other/profile.json',str(BENCH/'assets/robot/large_mesh.stl'),str(BENCH/'assets/models/large.pt'),'.venv/lib/fake_package.py']:
  write(workspace/n,'CPU fixture external alias; no package/asset data\n')
 paper=workspace/'renference/code/ASPIRE-paper';executor=workspace/'renference/code/ASPIRE'
 write(paper/'.git','CPU git marker\n');write(executor/'.git','CPU git marker\n');upstream=write(paper/'selected.py','# CPU pinned upstream\n');provider=write(executor/'src/cap_harness/__init__.py','# CPU provider\n')
 pin={'repository':str(paper),'executor':{'repository':str(executor)},'source_files':{str(upstream):file_sha256(upstream),str(provider):file_sha256(provider)}}
 config={'integrations':{'aspire':{'upstream_boundary':pin}}};source=write(workspace/'source_config.json',json.dumps(config));active=[source];calls=[]
 def CPU_boundary_builder(command,*,cwd,env,check,timeout):
  # The real child is a boundary-pin rewriter. It is replaced here, so this
  # test executes the actual stage/alias/copy/registration path without I/O
  # to a model, GPU, SDK, actual Git repos or actual source workspace.
  assert command[:2]==[stage.sys.executable,'-c']and check is True and timeout==60
  calls.append(command);value=json.loads(active[0].read_text());base=workspace
  if value.get('execution_base_registration'):base=Path(json.loads(Path(value['execution_base_registration']).read_text())['tree'])
  pin=value['integrations']['aspire']['upstream_boundary']
  pin['repository']=str(Path(cwd)/Path(pin['repository']).relative_to(base))
  pin['executor']['repository']=str(Path(cwd)/Path(pin['executor']['repository']).relative_to(base))
  pin['source_files']={str(Path(cwd)/Path(n).relative_to(base)):h for n,h in pin['source_files'].items()}
  (Path(cwd).parent/'execution_source_config.json').write_text(json.dumps(value))
  return subprocess.CompletedProcess(command,0)
 monkeypatch.setattr(stage,'ROOT',workspace);monkeypatch.setattr(prepare,'ROOT',workspace);monkeypatch.setattr(stage.subprocess,'run',CPU_boundary_builder)
 return workspace,source,active,calls

def fresh(fixture,name='fresh'):
 workspace,source,active,calls=fixture;active[0]=source;output=workspace/'runs'/name;return output,stage.stage_execution_tree(source,output)

def test_actual_stage_copies_two_json_without_writing_through_aliases(fixture):
 workspace,source,active,calls=fixture;host={str(p.relative_to(workspace)):p.read_bytes()for p in(workspace/'assets').rglob('*')if p.is_file()}
 output,registration=fresh(fixture);tree=Path(registration['tree'])
 for n in CALIBRATIONS:
  p=tree/n;assert p.is_file()and not p.is_symlink()and p.read_bytes()==(workspace/n).read_bytes()
  assert p.resolve().is_relative_to(tree)and registration['copied_files'][n]==file_sha256(p)
  for parent in p.parents:
   if parent==tree:break
   assert not parent.is_symlink()
 assert host=={str(p.relative_to(workspace)):p.read_bytes()for p in(workspace/'assets').rglob('*')if p.is_file()}
 assert not(tree/'assets/robots/pal_tiago_dual/large.usd').is_symlink()
 assert registration['copied_files']['assets/robots/pal_tiago_dual/large.usd']==file_sha256(tree/'assets/robots/pal_tiago_dual/large.usd')
 assert (tree/BENCH/'assets/robot/large_mesh.stl').is_symlink()
 assert (tree/BENCH/'assets/models').is_symlink()and(tree/'.venv').is_symlink()
 assert registration['copied_sources_hash']==sha256(registration['copied_files'])and len(calls)==1

def test_frozen_json_is_independent_of_later_host_change(fixture):
 workspace,*_=fixture;output,registration=fresh(fixture);tree=Path(registration['tree'])
 for n in CALIBRATIONS:
  frozen=(tree/n).read_bytes();(workspace/n).write_text('{"CPU_fixture":"later source version"}')
  assert (tree/n).read_bytes()==frozen and file_sha256(tree/n)==registration['copied_files'][n]

def test_old_base_missing_json_manifest_rejected_without_host_fallback(fixture):
 workspace,source,active,calls=fixture;first,registered=fresh(fixture)
 # The main workspace and even the old tree both have the new JSON. Removing
 # only its frozen declaration simulates a legacy registration that exposed
 # mutable assets through aliases. It must still be refused before mutation.
 old=copy.deepcopy(registered);old['copied_files'].pop(CALIBRATIONS[0]);old['copied_sources_hash']=sha256(old['copied_files']);previous=write(workspace/'old_registration.json',json.dumps(old))
 value=json.loads((first/'execution_source_config.json').read_text());value['execution_base_registration']=str(previous);value['execution_overlay_files']=['src/sentinel.py'];value['execution_overlay_root']=str(workspace)
 config=write(workspace/'old_overlay.json',json.dumps(value));active[0]=config;output=workspace/'runs/old_overlay_refused'
 with pytest.raises(ValueError,match='lacks frozen native calibration JSON: '+CALIBRATIONS[0]):stage.stage_execution_tree(config,output)
 assert not output.exists()and len(calls)==1

def test_new_base_python_overlay_keeps_both_frozen_json(fixture):
 workspace,source,active,calls=fixture;first,registration=fresh(fixture);old_bytes={n:(Path(registration['tree'])/n).read_bytes()for n in CALIBRATIONS}
 for n in CALIBRATIONS:(workspace/n).write_text('{"CPU_fixture":"different host version"}')
 overlay=workspace/'CPU_overlay';write(overlay/'src/sentinel.py','# CPU new Python only\n')
 value=json.loads((first/'execution_source_config.json').read_text());value.update(execution_base_registration=str(first/'execution_tree.json'),execution_overlay_root=str(overlay),execution_overlay_files=['src/sentinel.py'])
 config=write(workspace/'overlay.json',json.dumps(value));active[0]=config;output=workspace/'runs/new_overlay';second=stage.stage_execution_tree(config,output)
 assert (Path(second['tree'])/'src/sentinel.py').read_text()=='# CPU new Python only\n'
 for n in CALIBRATIONS:assert (Path(second['tree'])/n).read_bytes()==old_bytes[n]

def test_json_cannot_be_injected_as_python_overlay(fixture):
 workspace,source,active,calls=fixture;first,registration=fresh(fixture);value=json.loads((first/'execution_source_config.json').read_text());value.update(execution_base_registration=str(first/'execution_tree.json'),execution_overlay_files=[CALIBRATIONS[0]])
 config=write(workspace/'bad_overlay.json',json.dumps(value));active[0]=config;output=workspace/'runs/json_overlay_refused'
 with pytest.raises(ValueError,match='relative Python/shell'):stage.stage_execution_tree(config,output)
 assert not output.exists()and len(calls)==1

def test_actual_selected_sources_archives_both_json_and_detects_later_change(fixture):
 workspace,source,active,calls=fixture;pin=json.loads(source.read_text())['integrations']['aspire']['upstream_boundary'];names=prepare.selected_sources(pin)
 assert set(CALIBRATIONS)<=set(names)
 assert 'configs/fede/skills/native_protocols/loaded_tote_tools_v1.md' in names
 archive=workspace/'runs/CPU_agent_archive';snapshot=snapshot_agent(archive,workspace,names,{'CPU_fixture':True})
 assert all(n in snapshot['files']for n in CALIBRATIONS)
 verify_agent(archive,snapshot['agent_revision'],workspace=workspace)
 n=CALIBRATIONS[0];entry=snapshot['files'][n];blob=archive/'agent_revisions'/snapshot['agent_revision'][7:]/entry['blob'];before=blob.read_bytes();(workspace/n).write_text('{"CPU_fixture":"source changed"}')
 assert blob.read_bytes()==before
 with pytest.raises(ValueError):verify_agent(archive,snapshot['agent_revision'],workspace=workspace)
 assert not calls

@pytest.mark.parametrize('missing',CALIBRATIONS)
def test_missing_selected_json_refused_before_any_stage_mutation(fixture,missing):
 workspace,source,active,calls=fixture;path=workspace/missing;path.rename(path.with_suffix('.missing_fixture_backup'))
 output=workspace/'runs/missing_json_refused'
 with pytest.raises(FileNotFoundError,match='native calibration JSON source is missing'):stage.stage_execution_tree(source,output)
 assert not output.exists()and not calls

def test_json_change_during_copy_refuses_unregistered_partial_tree(fixture,monkeypatch):
 workspace,source,active,calls=fixture;original=stage.shutil.copy2
 def change_after_copy(src,dst,*args,**kwargs):
  result=original(src,dst,*args,**kwargs)
  if Path(src)==workspace/CALIBRATIONS[0]:Path(src).write_text('{"CPU_fixture":"concurrent changed bytes"}')
  return result
 monkeypatch.setattr(stage.shutil,'copy2',change_after_copy);output=workspace/'runs/concurrent_change_refused'
 with pytest.raises(ValueError,match='changed while staging'):stage.stage_execution_tree(source,output)
 assert (output/'execution_tree').exists()and not(output/'execution_tree.json').exists()and not calls

def test_public_quota_error_propagates_without_fallback_or_registration(fixture,monkeypatch):
 workspace,source,active,calls=fixture;original=stage.shutil.copy2;after_failure=[];failed=[False]
 def quota(src,dst,*args,**kwargs):
  if failed[0]:after_failure.append(str(src))
  if Path(src)==workspace/CALIBRATIONS[0]:
   failed[0]=True;raise OSError(122,'CPU fixture EDQUOT; no real quota error')
  return original(src,dst,*args,**kwargs)
 monkeypatch.setattr(stage.shutil,'copy2',quota);output=workspace/'runs/quota_refused'
 with pytest.raises(OSError)as error:stage.stage_execution_tree(source,output)
 assert error.value.errno==122 and not(output/'execution_tree.json').exists()and not(output/'execution_source_config.json').exists()and not calls
 assert after_failure==[]

def install_actual_tiago_package_fixture(fixture):
 """Copy 14MiB real source/asset bytes and historical receipts, without SDK."""
 workspace,*_=fixture;original=Path(__file__).resolve().parents[2]
 package=workspace/'assets/robots/pal_tiago_dual'
 package.rename(package.with_name('pal_tiago_dual_CPU_placeholder_backup'))
 shutil.copytree(original/'assets/robots/pal_tiago_dual',package)
 shutil.copy2(original/'configs/robots/catalog.json',write(workspace/'configs/robots/catalog.json','').resolve())
 profile=json.loads((package/'profile.json').read_text());receipt=profile['validation']['receipt'];path=workspace/receipt;path.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original/receipt,path)
 data=json.loads(path.read_text());native=data['native_receipt'];target=workspace/native;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(original/native,target)
 return workspace,original,package

def test_real_registry_and_public_robot_contract_validate_frozen_small_package(fixture,monkeypatch):
 from fede.robots.registry import asset_status,_inside
 from fede.eal import aspire_trial
 from fede.eal.scenes import embodiments
 workspace,original,package=install_actual_tiago_package_fixture(fixture)
 before={str(p.relative_to(package)):file_sha256(p)for p in package.rglob('*')if p.is_file()}
 assert not any(p.is_symlink()for p in package.rglob('*'))
 expected=aspire_trial.public_robot_contract('pal_tiago_dual')
 output,registration=fresh(fixture,'real_package_source_only');tree=Path(registration['tree']);frozen=tree/'assets/robots/pal_tiago_dual'
 status=asset_status('pal_tiago_dual',root=tree)
 assert status['source_verified']is True and status['usd_verified']is True and status['structural_validation']is True and status['physics_validation']is True and status['errors']==[]
 # Those are historical asset receipts, never a new native task success.
 manifest=json.loads((frozen/'source_manifest.json').read_text())
 for item in manifest['files']:
  assert _inside(frozen,item['path']).is_relative_to(frozen)
 for relative,sha in before.items():
  p=frozen/relative;assert not p.is_symlink()and file_sha256(p)==sha
  assert registration['copied_files']['assets/robots/pal_tiago_dual/'+relative]==sha
 assert before=={str(p.relative_to(package)):file_sha256(p)for p in package.rglob('*')if p.is_file()}
 monkeypatch.setattr(embodiments,'ROOT',tree)
 assert aspire_trial.public_robot_contract('pal_tiago_dual')==expected

def test_real_registry_rejects_previous_partial_alias_layout(fixture):
 from fede.robots.registry import asset_status
 workspace,original,package=install_actual_tiago_package_fixture(fixture)
 old=workspace/'runs/previous_broken_CPU_layout';old_package=old/'assets/robots/pal_tiago_dual';old_package.mkdir(parents=True)
 for p in package.iterdir():
  if p.name=='grasp_calibration.json':shutil.copy2(p,old_package/p.name)
  else:(old_package/p.name).symlink_to(p,target_is_directory=p.is_dir())
 shutil.copy2(workspace/'configs/robots/catalog.json',write(old/'configs/robots/catalog.json',''))
 (old/'runs').symlink_to(workspace/'runs',target_is_directory=True)
 with pytest.raises(ValueError,match='Asset path escapes package: source/CHANGELOG.md'):
  asset_status('pal_tiago_dual',root=old)

def test_strict_copy_directory_quota_stops_before_later_item(tmp_path,monkeypatch):
 source=tmp_path/'source';write(source/'a_fail/first.txt','CPU fixture');write(source/'z_later/must_not_copy.txt','CPU fixture')
 destination=tmp_path/'destination';original=Path.mkdir;after=[];failed=[False]
 def mkdir(path,*args,**kwargs):
  if failed[0]:after.append(str(path))
  if path==destination/'a_fail':
   failed[0]=True;raise OSError(122,'CPU injected mkdir EDQUOT')
  return original(path,*args,**kwargs)
 monkeypatch.setattr(Path,'mkdir',mkdir)
 with pytest.raises(OSError)as error:stage._stage_copytree(source,destination)
 assert error.value.errno==122 and not(destination/'z_later').exists()and after==[]

def test_strict_copy_directory_metadata_quota_stops_before_later_item(tmp_path,monkeypatch):
 source=tmp_path/'source';write(source/'a_fail/copied_before_metadata.txt','CPU fixture');write(source/'z_later/must_not_copy.txt','CPU fixture')
 destination=tmp_path/'destination';original=shutil.copystat;after=[];failed=[False]
 def stat(src,dst,*args,**kwargs):
  if failed[0]:after.append(str(dst))
  if Path(dst)==destination/'a_fail':
   failed[0]=True;raise OSError(122,'CPU injected copystat EDQUOT')
  return original(src,dst,*args,**kwargs)
 monkeypatch.setattr(shutil,'copystat',stat)
 with pytest.raises(OSError)as error:stage._stage_copytree(source,destination)
 assert error.value.errno==122 and(destination/'a_fail/copied_before_metadata.txt').exists()and not(destination/'z_later').exists()and after==[]

def test_strict_copy_preserves_ignore_source_alias_merge_and_mode_semantics(tmp_path):
 source=tmp_path/'source';write(source/'script.py','# CPU fixture');(source/'script.py').chmod(0o750);write(source/'ignored.pyc','ignored');write(source/'__pycache__/ignored.pyc','ignored')
 external=write(tmp_path/'external_file.txt','CPU alias bytes');external_dir=tmp_path/'external_dir';write(external_dir/'nested.txt','CPU dir alias bytes')
 (source/'file_alias.txt').symlink_to(external);(source/'dir_alias').symlink_to(external_dir,target_is_directory=True)
 destination=tmp_path/'destination';write(destination/'keep_existing.txt','CPU merge bytes')
 stage._stage_copytree(source,destination,ignore=shutil.ignore_patterns('__pycache__','*.pyc'),dirs_exist_ok=True)
 assert(destination/'keep_existing.txt').read_text()=='CPU merge bytes'
 assert(destination/'file_alias.txt').read_text()==external.read_text()and not(destination/'file_alias.txt').is_symlink()
 assert(destination/'dir_alias/nested.txt').read_text()=='CPU dir alias bytes'and not(destination/'dir_alias').is_symlink()
 assert not(destination/'ignored.pyc').exists()and not(destination/'__pycache__').exists()
 assert(destination/'script.py').stat().st_mode&0o777==0o750
