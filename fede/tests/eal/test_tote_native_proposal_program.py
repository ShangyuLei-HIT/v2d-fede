"""Read-only proposal provenance; these CPU fixtures are not native grasp passes."""
import ast
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from fede.eal.interactive_trial import compile_trial_program

ROOT = Path(__file__).resolve().parents[2]
PROGRAM = ROOT/'tools/fede/functional_alignment_programs/tote_v11.py'


@pytest.fixture
def program():
    return compile_trial_program(PROGRAM.read_text(),str(PROGRAM),execution_mode='native_api_program').__globals__


def test_subset_preserves_actual_pixels_timestamp_and_invalid_depth_gaps(program):
    parent={'shape':[3,5],'runs':[[1,4],[8,4]],'timestamp_s':3.25,'camera':'ego'}
    # Only valid-depth pixels survived the host's point cloud; holes remain.
    pixels=[[1,0],[3,0],[3,1],[0,2]]
    result=program['native_subset_mask'](parent,pixels,[1,3])
    assert result['runs']==[[3,1],[10,1]]
    assert result['timestamp_s']==3.25 and result['camera']=='ego'
    assert parent['runs']==[[1,4],[8,4]]
    with pytest.raises(ValueError,match='outside'):
        program['native_subset_mask'](parent,[[0,0]],[0])
    with pytest.raises(ValueError,match='one-to-one'):
        program['native_subset_mask'](parent,[[1,0],[1,0]],[0,1])


def bin_item():
    return {'id':'bin','collision_model':'compound_open_top_with_end_grip_apertures',
        'half_extents_xyz':[.3000240898132324,.2002172660827637,.21403823856264353],
        'grasp_sites':[{'position_local_xyz':[.3000240898132324,0.,.14403823856264353],
                        'approach_xyz':[-1.,0.,0.]}]}


def test_region_is_authored_contact_rail_and_rejects_unsupported_site(program):
    item=bin_item();roi=program['authored_handle_roi'](item,item['grasp_sites'][0])
    assert np.subtract(roi['upper_local'],roi['lower_local'])==pytest.approx([.018,.14,.025])
    assert roi['upper_local'][0]==pytest.approx(item['half_extents_xyz'][0])
    assert roi['upper_local'][2]==pytest.approx(item['half_extents_xyz'][2]-.0055)
    assert roi['full_cargo_grasp_claimed'] is False
    assert roi['authoring_reference_sha256']=='sha256:'+hashlib.sha256((ROOT/'tools/build_tote_exchange_scenes.py').read_bytes()).hexdigest()
    malformed=copy.deepcopy(item['grasp_sites'][0]);malformed['position_local_xyz'][1]=.02
    assert program['authored_handle_roi'](item,malformed) is None
    assert program['authored_handle_roi']({**item,'collision_model':'unknown'},item['grasp_sites'][0]) is None


class ProposalAPI:
    def __init__(self,*,bin_visible=False,points_inside=False):
        self.identity='bin' if bin_visible else 'small_native_item'
        self.parent={'shape':[8,8],'runs':[[0,64]],'timestamp_s':2.,'camera':'ego'}
        self.item=bin_item()
        self.generator_calls=[]
        self.points_inside=points_inside

    def get_robot_state(self):return {'timestamp_s':2.}
    def segment_text(self,camera,text):
        assert (camera,text)==('head','box')
        return {'ok':True,'labels':[self.identity],'masks':[self.parent]}
    def knowledge(self,name):
        assert name=='native_manifest'
        return {'bins':[self.item]}
    def observe(self):return {'world_fact':{'tote_exchange':{'bins':{'bin':{
        'position':[0.,0.,0.],'quaternion_xyzw':[0.,0.,0.,1.]}}}}}
    def mask_to_point_cloud(self,mask,camera,frame):
        assert mask is self.parent and (camera,frame)==('head','world')
        points=([[.29,-.04+i*.007,.195]for i in range(12)] if self.points_inside
                else [[0.,0.,0.]for i in range(12)])
        return {'points':points,'pixels_uv':[[i%8,i//8]for i in range(12)],
            'pixel_shape':[8,8],'pixel_camera':'ego','timestamp_s':2.,
            'source_mask_sha256':'sha256:'+hashlib.sha256(json.dumps(mask,sort_keys=True,separators=(',',':')).encode()).hexdigest()}
    def generate_grasps(self,camera,mask,**options):
        assert camera=='head' and options=={'arm':'left','max_candidates':32}
        self.generator_calls.append(copy.deepcopy(mask))
        source_hash='sha256:'+hashlib.sha256(json.dumps(self.parent,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        return {'ok':True,'reason':None,'cloud_sha256':'sha256:'+'1'*64,'cloud_timestamp_s':2.,
            'cloud_point_count':12,'source_mask_sha256':source_hash,
            'grasps':[{'pose_contract':'native_tcp','grasp_verified':False,'pose':{
            'position':[0.,0.,0.],'quaternion_wxyz':[1.,0.,0.,0.],'frame':'world'}}]}
    def select_grasp(self,generated,strategy):
        assert strategy=='highest_score'
        return generated['grasps'][0]
    def command(self,value):raise AssertionError('proposal capture must never issue native commands')


def test_actual_visible_nonbin_mask_is_prioritized_and_unchanged(program):
    api,memory=ProposalAPI(),{}
    program['capture_tote_native_proposals'](api,memory,'initial_tools')
    assert api.generator_calls==[api.parent]
    assert memory['grasp_proposal_status']=='selected_native_tcp_geometry_only'
    assert memory['grasp_proposal_captures'][0]['native_actions_added']==0
    assert memory['grasp_proposal_captures'][0]['proposal_consumed_by_bilateral_controller'] is False
    assert len(memory['grasp_proposal_captures'][0]['parent_clouds'][0]['point_cloud']['points'])==12


def test_no_actual_handle_pixels_is_explicit_pending_and_never_fake_selection(program):
    api,memory=ProposalAPI(bin_visible=True),{}
    program['capture_tote_native_proposals'](api,memory,'initial_tools')
    assert api.generator_calls==[api.parent] and memory.get('grasp_proposal') is None
    assert 'positive selection remains unverified' in memory['grasp_proposal_status']
    reason=memory['grasp_proposal_captures'][0]['attempts'][0]['reason']
    assert reason=='no sufficient actual visible handle-region pixels'


def test_all_invalid_depth_parent_is_explicit_no_fit_without_synthetic_pixels(program):
    class EmptyDepthAPI(ProposalAPI):
        def mask_to_point_cloud(self,*args):
            value=super().mask_to_point_cloud(*args)
            value['points']=[];value['pixels_uv']=[]
            return value
        def generate_grasps(self,*args,**kwargs):
            result=super().generate_grasps(*args,**kwargs)
            result['cloud_point_count']=0
            return result
    api,memory=EmptyDepthAPI(bin_visible=True),{}
    program['capture_tote_native_proposals'](api,memory,'initial_tools')
    assert memory.get('grasp_proposal') is None and api.generator_calls==[api.parent]
    assert memory['grasp_proposal_captures'][0]['attempts'][0]['reason']=='insufficient actual positive-depth parent pixels'


def test_visible_authored_roi_keeps_parent_mapping_and_provenance(program):
    api,memory=ProposalAPI(bin_visible=True,points_inside=True),{}
    program['capture_tote_native_proposals'](api,memory,'first_native_loaded_lift')
    attempt=memory['grasp_proposal_captures'][0]['attempts'][0]
    assert attempt['roi']['selected_point_count']==12
    assert attempt['roi']['selected_native_pixels_uv']==[[i%8,i//8]for i in range(12)]
    assert api.generator_calls[1]['runs']==[[0,12]]
    assert attempt['parent_cloud_record_index']==0 and attempt['parent_cloud_sha256'].startswith('sha256:')
    assert attempt['parent_mask']==api.parent
    assert attempt['parent_mask_sha256'].startswith('sha256:')
    assert attempt['roi']['source_grasp_site']==api.item['grasp_sites'][0]


def test_controller_and_physical_calls_are_original_after_read_only_captures(program):
    class StripReadOnlyCapture(ast.NodeTransformer):
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='capture_tote_native_proposals':
                return None
            return self.generic_visit(node)
    def function(path,name):
        tree=ast.parse(path.read_text())
        node=next(node for node in tree.body if isinstance(node,ast.FunctionDef)and node.name==name)
        return ast.dump(StripReadOnlyCapture().visit(node),include_attributes=False)
    old=PROGRAM.with_name('tote_v10.py')
    assert function(PROGRAM,'native_tote_combination')==function(old,'native_tote_combination')
    for name in ['wait_native_stability_window','measured_tote_grips','grip_relation_errors','carried_geometry_evidence']:
        assert function(PROGRAM,name)==function(old,name)
