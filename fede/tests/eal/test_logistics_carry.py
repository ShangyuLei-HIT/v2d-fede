"""Geometric membership fixtures, never native carry success evidence."""
import copy
import pytest
import numpy as np
from scipy.spatial.transform import Rotation
from fede.eal.logistics_carry import contained_members,shape_spheres


def example():
    manifest={'bins':[{'id':'tote','expected_product_ids':['inside','spilled','inventory']}],
        'product_geometry':{key:{'half_extents':[.03]*3} for key in ('inside','spilled')},
        'inventory_product_geometry':{'inventory':{'half_extents':[.02]*3}},
        'bin_geometry':{'tote':{'interior_half_extents':[.2,.2,.15]}}}
    objects={key:{'position':point,'quaternion_xyzw':[0,0,0,1]}
             for key,point in [('tote',[1.,2.,.5]),('inside',[1.05,2.,.5]),
                               ('spilled',[1.5,2.,.5]),('inventory',[1.,2.1,.5])]}
    spec={'thresholds':{'containment_tolerance_m':.001}}
    return manifest,objects,spec


def test_only_measured_contained_goods_join_carry_hypothesis_without_state_writes():
    manifest,objects,spec=example()
    before=copy.deepcopy((manifest,objects,spec))
    result=contained_members({'tote':['left','right']},objects,manifest,spec)
    assert set(result)=={'inside','inventory'}
    assert result['inside']['arms']==['left','right']
    assert result['inside']['container_id']=='tote'
    assert result['inside']['rigid_follow_verified'] is False
    assert (manifest,objects,spec)==before
    assert contained_members({},objects,manifest,spec)=={}


@pytest.mark.parametrize('missing',['pose','geometry'])
def test_unknown_contents_cannot_silently_be_excluded_from_carried_volume(missing):
    manifest,objects,spec=example()
    if missing=='pose':objects.pop('inside')
    else:manifest['product_geometry'].pop('inside')
    with pytest.raises(ValueError,match='lack native pose or source geometry'):
        contained_members({'tote':['left']},objects,manifest,spec)


def test_source_body_cover_preserves_volume_and_capacity_at_rotated_tcp():
    import itertools
    vertices=np.asarray(list(itertools.product([-.3,.3],[-.01,.01],[-.15,.15])))
    record={'vertices':vertices,'rigid_body_path':'wall','requires_native_body_pose':True}
    body=np.eye(4);body[:3,:3]=Rotation.from_euler('z',23,degrees=True).as_matrix();body[:3,3]=[1,2,3]
    counts=[]
    rng=np.random.default_rng(18)
    points=np.r_[vertices,rng.uniform(vertices.min(0),vertices.max(0),(300,3))]
    for angles in [[0,0,0],[0,45,0],[45,45,0]]:
        tcp=np.eye(4);tcp[:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix()
        spheres=shape_spheres(record,{'wall':body},tcp)
        counts.append(len(spheres))
        actual=np.linalg.inv(tcp)@body
        local=points@actual[:3,:3].T+actual[:3,3]
        centers=np.asarray([s['center'] for s in spheres]);radii=np.asarray([s['radius'] for s in spheres])
        assert np.all(np.any(np.linalg.norm(local[:,None]-centers,axis=-1)<=radii,axis=1))
    assert counts[0]==counts[1]==counts[2]
    with pytest.raises(ValueError,match='missing native body-root pose'):
        shape_spheres(record,{},np.eye(4))
