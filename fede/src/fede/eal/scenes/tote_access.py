"""Shared fixed workstations for both tote embodiments, before world freezing."""
from __future__ import annotations
import copy,math
from .catalog import digest,entity


def original_inventory_fingerprint(native):
    return digest({'shelf_bins':[b for b in native['bins'] if b.get('shelf_slot_id')],
        'shelf_slots':native['inventory_layout']['shelf_slots'],
        'products':native['products'],'inventory_products':native.get('inventory_products',[])})


def prepare_common_access_spec(spec):
    """Install actual low tables and two-high compact reserve stands.

    Original shelf bodies and goods are checked unchanged. New workstations
    replace the old static fixtures; they are never resized imported meshes.
    Short scenes use two stands for2+1 allowed spares; long scenes use4×2.
    """
    from ..common_access_workstations import normalize_config,expected_geometry
    from .clutter import _footprint
    from .tote_lift import resample_reserved_clutter,elevation_sweep_report
    s=copy.deepcopy(spec)
    if s['task']['id']!='tote_exchange':raise ValueError('common tote access requires a tote scene')
    binding=s['task_binding'];n=binding['native_manifest']
    if binding.get('common_access_workstations'):
        from .tote_service_layout import prepare_service_layout_spec
        return prepare_service_layout_spec(s)
    before=original_inventory_fingerprint(n);records={e['entity_id']:e for e in s['entities']};fixtures={f['id']:f for f in n['fixtures']};original_fixture_ids=set(fixtures);configs=[];replacements=[];disabled=[]
    # A single allowed legacy reserve region spans both real short-task stands.
    # Full-shelf subgoals retain one distinct reserve region per stand.
    long=bool(n['task_spec']['goal'].get('targets'));reserve_parent='/World/Fixtures/AccessReserve'
    def replace_fixture(identity,kind,xy,dimensions,top,yaw,inset,old=None):
        old=copy.deepcopy(fixtures[identity] if old is None else old);oldpath=old['prim_path']
        path=('/World/Fixtures/AccessDispatch/'+identity if kind=='dispatch_table' else reserve_parent+'/'+identity)
        c=normalize_config({'station_id':identity,'root_prim_path':path,'kind':kind,
            'center_xy_m':list(xy),'dimensions_xy_m':list(dimensions),'top_z_m':top,'yaw_rad':yaw,
            'top_thickness_m':.05,'leg_inset_xy_m':[inset,inset], 'leg_width_m':.06,
            'foot_dimensions_xy_m':[.14,.14],'foot_thickness_m':.01})
        geom=expected_geometry(c);new=copy.deepcopy(old)
        for key in ('asset','derived_geometry','natural_dimensions_xyz','measured_bounds_world'):new.pop(key,None)
        new.update(id=identity,prim_path=path,position_xyz=geom['position_xyz'],dimensions_xyz=geom['dimensions_xyz'],
            yaw_degrees=math.degrees(yaw),derived_geometry={'kind':'fixed_common_access_workstation','parameters':c})
        fixtures[identity]=new;configs.append(c)
        if identity in original_fixture_ids:disabled.append(oldpath)
        record=entity(identity,'fixture',path,geom['position_xyz'],geom['rotation_xyzw'],digest(c),
            geometry={'half_extents':[x/2 for x in geom['dimensions_xyz']],
                      'common_access_workstation':c,'new_grounded_hardware':True})
        if identity in records:
            index=next(i for i,e in enumerate(s['entities']) if e['entity_id']==identity);s['entities'][index]=record
        else:s['entities'].append(record)
        records[identity]=record;replacements.append({'entity_id':identity,'disabled_source_prim_path':oldpath if identity in original_fixture_ids else None,'new_prim_path':path,'config':c})
        return old,new
    table_ids=['DispatchTable']+(['FullShelfDispatchTable'] if long else [])
    old_by_destination={t['destination_id']:t['old_bin_id'] for t in n['task_spec']['goal'].get('targets',[])}
    original_bins={b['id']:b for b in n['bins']}
    for identity in table_ids:
        old=fixtures[identity];yaw=math.radians(old.get('yaw_degrees',0.))
        shift=[.12,0.];xy=[old['position_xyz'][i]+shift[i] for i in range(2)]
        old,new=replace_fixture(identity,'dispatch_table',xy,[1.914,1.33],.60,yaw,.14)
        for r in n['regions'].values():
            if r.get('support_prim_path')!=old['prim_path']:continue
            old_center_z=r['center_xyz'][2]
            tote_id=old_by_destination.get(r['id'],n['task_spec']['goal']['old_bin_id'])
            center_z=.60+original_bins[tote_id]['half_extents_xyz'][2]
            r['support_prim_path']=new['prim_path'];r['center_xyz']=[r['center_xyz'][i]+shift[i] for i in range(2)]+[center_z]
            r['placement_settle_offset_m']=0.
            if 'physical_support_center_xyz' in r:r['physical_support_center_xyz']=[r['physical_support_center_xyz'][i]+shift[i] for i in range(2)]+[.60]
            if 'label_surface_world_xyz' in r:r['label_surface_world_xyz']=[r['label_surface_world_xyz'][i]+shift[i] for i in range(2)]+[r['label_surface_world_xyz'][2]+center_z-old_center_z]
            # The legacy single-slot alias can share the exact list object
            # with its entity. Assign a detached absolute pose, never apply
            # the height translation twice through two aliases.
            if r['id'] in records:records[r['id']]['position']=r['center_xyz'][:]
        # The legacy marker is separate from the physical table but must move
        # to the same new top, even when long-task targets use eight new cells.
    reserve_ids=['ReservePallet','FullShelfReserve2']+(['FullShelfReserve3','FullShelfReserve4'] if long else [])
    if not long:
        old=copy.deepcopy(fixtures['ReservePallet']);old.update(id='FullShelfReserve2',prim_path='/World/Fixtures/UnusedShortReserveTemplate',position_xyz=[-4.15,-1.35,old['position_xyz'][2]])
        fixtures['FullShelfReserve2']=old
    reserve_new=[]
    for identity in reserve_ids:
        old=fixtures[identity];old,new=replace_fixture(identity,'reserve_pedestal',old['position_xyz'][:2],[.64,.44],.25,0.,.10)
        reserve_new.append(new)
        for r in n['regions'].values():
            if r.get('support_prim_path',r.get('prim_path'))==old['prim_path']:
                if r.get('prim_path')==old['prim_path']:r['prim_path']=new['prim_path']
                r['support_prim_path']=new['prim_path'];r['center_xyz'][2]=.25
                if 'physical_support_center_xyz' in r:r['physical_support_center_xyz']=[*new['position_xyz'][:2],.25]
                if r['id'] in records:records[r['id']]['position']=r['center_xyz'][:]
    spares=n['task_spec']['goal']['spare_bin_ids']
    bins={b['id']:b for b in n['bins']}
    for index,identity in enumerate(sorted(spares)):
        stand=reserve_new[index//2];half=bins[identity]['half_extents_xyz'][2];position=[*stand['position_xyz'][:2],.25+half+(index%2)*(2*half-.004)]
        # Opposite dispatch rows do not alter the replacement's final shelf
        # pose. These initial reserve bodies and attached code surfaces face
        # north on the north supports, south on the south supports.
        q=[0.,0.,1.,0.] if index//2<2 else [0.,0.,0.,1.]
        bins[identity].update(position_xyz=position,rotation_xyzw=q);records[identity].update(position=position[:],orientation=q[:])
    legacy=n['regions']['spare_stack'];legacy['prim_path']=reserve_parent;legacy['support_prim_path']=reserve_parent
    xy=[f['position_xyz'][:2] for f in reserve_new];low=[min(p[i]-.32 if i==0 else p[i]-.22 for p in xy) for i in range(2)];high=[max(p[i]+.32 if i==0 else p[i]+.22 for p in xy) for i in range(2)]
    legacy['center_xyz']=[(low[i]+high[i])/2 for i in range(2)]+[.25];legacy['half_extents_xyz']=[(high[i]-low[i])/2 for i in range(2)]+[.02];legacy['yaw_rad']=0.;legacy.pop('rotation_xyzw',None);legacy['physical_support_prim_paths']=[f['prim_path'] for f in reserve_new]
    if 'spare_stack' in records:records['spare_stack'].update(prim_path=reserve_parent,position=legacy['center_xyz'][:],orientation=[0.,0.,0.,1.])
    n['fixtures']=list(fixtures.values());binding['disabled_prims']=list(dict.fromkeys([*binding['disabled_prims'],*disabled]))
    # All native subgoal and public regions are frozen from the same new data.
    n['task_spec']['regions']=copy.deepcopy(n['regions']);n['inventory_layout']['reserve_stack_max_count']=2
    n['physical_mapping']={row['id']:row['prim_path'] for name in ('bins','products','inventory_products') for row in n.get(name,[])}
    destinations={**old_by_destination,'old_tote_destination':n['task_spec']['goal']['old_bin_id']}
    for identity,tote_id in destinations.items():
        r=n['regions'][identity]
        if abs(r['center_xyz'][2]-original_bins[tote_id]['half_extents_xyz'][2]-.60)>1e-10:
            raise ValueError('new dispatch placement bottom differs from its declared top')
        if identity in records and (records[identity]['position']!=r['center_xyz']
                or records[identity]['position'] is r['center_xyz']):
            raise ValueError('dispatch region and detached entity poses must agree')
    binding.pop('fixture_sku',None)
    reservations=binding.setdefault('additional_clutter_reservations',[])
    for c in configs:reservations.append(_footprint([*c['center_xy_m'],c['top_z_m']/2],[*c['dimensions_xy_m'],c['top_z_m']],c['yaw_rad']))
    for stand in reserve_new:
        x,y=stand['position_xyz'][:2];reservations.append([[x-.83,y+.7-.83],[x+.83,y+1.65+.83]])
    binding['common_access_workstations']={'schema':'fede.eal.common_access_assembly.v1','workstations':configs,
        'replacements':replacements,'short_reserve_group_prim_path':reserve_parent,
        'original_inventory_sha256':before,'native_access_verified':False,
        'reach_preflight_scope':'source_fullbody_hulls_and_discrete_FK_not_native_qualification',
        'dispatch_rigid_translation_xy_m':[.12,0.],
        'legacy_marker_attachment':{'table_id':'DispatchTable','surface_drop_below_top_m':.08,'backing_clearance_from_table_m':.002}}
    after=original_inventory_fingerprint(n)
    if before!=after:raise ValueError('common access construction changed original shelf bodies or goods')
    resample_reserved_clutter(s,phase='common_access_workstations_v1')
    if binding.get('elevation_station'):
        report=elevation_sweep_report(s)
        if not report['valid']:raise ValueError('common access fixture overlaps physical machine sweep: '+str(report['collisions']))
        binding['elevation_station_sweep']=report
    from .tote_service_layout import prepare_service_layout_spec
    return prepare_service_layout_spec(s)


def compile_common_access(stage,spec):
    assembly=spec['task_binding'].get('common_access_workstations')
    if not assembly:return None
    from ..common_access_workstations import author_workstations
    return author_workstations(stage,assembly['workstations'])


def validate_common_access_geometry(stage,spec,native):
    """Compare frozen target bottoms with actual authored load surfaces.

    Micrometre tolerance accounts for USD float32 shape dimensions. It does
    not replace any native contact, task tolerance, stability or scan gate.
    """
    import numpy as np
    from pxr import Usd,UsdGeom,UsdPhysics,UsdShade
    assembly=spec['task_binding'].get('common_access_workstations')
    if not assembly:return {'valid':True,'applicable':False,'errors':[]}
    boxes=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],useExtentsHint=False)
    transforms=UsdGeom.XformCache();errors=[];surfaces={};parts=[];tolerance=2e-6
    for c in assembly['workstations']:
        root=c['root_prim_path'];plate=stage.GetPrimAtPath(root+'/TopPlate')
        if not plate:errors.append('missing_physical_load_plate:'+root);continue
        top=float(boxes.ComputeWorldBound(plate).ComputeAlignedBox().GetMax()[2]);surfaces[root]=top
        if abs(top-c['top_z_m'])>tolerance:errors.append('authored_load_surface_height_differs:'+root)
        shapes=[p for p in Usd.PrimRange(stage.GetPrimAtPath(root)) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if len(shapes)!=9:errors.append('workstation_requires_nine_real_components:'+root)
        for p in shapes:
            role=p.GetAttribute('eal:workstation_component').Get();bounds=boxes.ComputeWorldBound(p).ComputeAlignedBox()
            if role=='grounded_foot' and abs(float(bounds.GetMin()[2]))>tolerance:errors.append('workstation_foot_not_grounded:'+str(p.GetPath()))
            material=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial('physics')[0]
            if not material or str(material.GetPath())!=c['physics_material_prim_path']:errors.append('workstation_contact_material_differs:'+str(p.GetPath()))
        parts.append({'prim_path':root,'actual_top_z_m':top,'physical_components':len(shapes)})
    bins={b['id']:b for b in native['bins']};goal=native['task_spec']['goal'];targets={t['destination_id']:t['old_bin_id'] for t in goal.get('targets',[])};targets['old_tote_destination']=goal['old_bin_id'];rows=[]
    bodies=[row for name in ('bins','products','inventory_products') for row in native.get(name,[])]
    physical=native.get('physical_mapping',{})
    if set(physical)!={row['id'] for row in bodies} or len(set(physical.values()))!=len(physical):errors.append('native_actor_mapping_must_cover_all_bodies_uniquely')
    for body in bodies:
        prim=stage.GetPrimAtPath(body['prim_path'])
        shapes=([p for p in Usd.PrimRange(prim) if p.IsActive() and p.HasAPI(UsdPhysics.CollisionAPI)
                 and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get() is not False] if prim else [])
        if (physical.get(body['id'])!=body['prim_path'] or not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI) or not shapes):errors.append('native_actor_mapping_has_no_active_rigid_collision_root:'+body['id'])
    for identity,tote in targets.items():
        region=native['regions'][identity];path=region['support_prim_path'];prim=stage.GetPrimAtPath(region['prim_path']);actual_position=list(transforms.GetLocalToWorldTransform(prim).ExtractTranslation());top=surfaces.get(path);bottom=region['center_xyz'][2]-bins[tote]['half_extents_xyz'][2]
        if top is None or abs(bottom-top)>tolerance:errors.append('placement_box_bottom_differs_from_actual_tabletop:'+identity)
        if not np.allclose(actual_position,region['center_xyz'],atol=tolerance,rtol=0.):errors.append('placement_entity_and_region_pose_differ:'+identity)
        if region.get('placement_settle_offset_m')!=0.:errors.append('new_workstation_has_unaccounted_placement_preload:'+identity)
        rows.append({'region_id':identity,'old_bin_id':tote,'actual_entity_position_xyz':actual_position,'declared_region_center_xyz':region['center_xyz'],'expected_box_bottom_z_m':bottom,'actual_tabletop_z_m':top})
    return {'schema':'fede.eal.common_access_geometry.v1','applicable':True,'valid':not errors,'errors':errors,'author_numeric_tolerance_m':tolerance,'workstations':parts,'placement_regions':rows,'physical_actor_count':len(bodies),'native_access_verified':False}


def synchronize_common_access_marker(stage,spec):
    """Rigidly attach the original complete marker to the new table's front.

    Only initial USD construction changes. The mesh/code/material/normal and
    its backing remain intact; the logical placement region stays independent.
    """
    import itertools
    import numpy as np
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    assembly=spec['task_binding'].get('common_access_workstations')
    if not assembly:return None
    attachment=assembly['legacy_marker_attachment'];config=next(c for c in assembly['workstations'] if c['station_id']==attachment['table_id']);native=spec['task_binding']['native_manifest'];region=native['regions']['old_tote_destination'];label=stage.GetPrimAtPath(region['prim_path']+'/LocationLabel')
    if not label or not label.IsA(UsdGeom.Mesh):raise ValueError('original physical destination marker is missing')
    cache=UsdGeom.XformCache();matrix=cache.GetLocalToWorldTransform(label);points=[matrix.Transform(Gf.Vec3d(*p)) for p in UsdGeom.Mesh(label).GetPointsAttr().Get()];center=sum(points,Gf.Vec3d(0))/len(points);normal=Gf.Cross(points[1]-points[0],points[2]-points[0]).GetNormalized();yaw=config['yaw_rad'];front=Gf.Vec3d(math.sin(yaw),-math.cos(yaw),0.)
    if Gf.Dot(front,normal)<1-1e-6:raise ValueError('destination marker normal differs from its physical table frame')
    projected=[]
    for prim in Usd.PrimRange(label):
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
        if prim.IsA(UsdGeom.Mesh):vertices=UsdGeom.Mesh(prim).GetPointsAttr().Get()
        elif prim.IsA(UsdGeom.Cube):
            half=float(UsdGeom.Cube(prim).GetSizeAttr().Get())/2;vertices=list(itertools.product([-half,half],repeat=3))
        else:raise ValueError('unsupported physical destination marker backing')
        tf=cache.GetLocalToWorldTransform(prim);projected.extend(Gf.Dot(tf.Transform(Gf.Vec3d(*p))-center,front) for p in vertices)
    if not projected:raise ValueError('destination marker has no real collision surface')
    distance=config['dimensions_xy_m'][1]/2-min(projected)+attachment['backing_clearance_from_table_m'];desired=Gf.Vec3d(config['center_xy_m'][0],config['center_xy_m'][1],config['top_z_m']-attachment['surface_drop_below_top_m'])+front*distance
    relocated=Gf.Matrix4d(matrix);relocated.SetTranslateOnly(matrix.ExtractTranslation()+desired-center);parent=cache.GetLocalToWorldTransform(label.GetParent());UsdGeom.Xformable(label).MakeMatrixXform().Set(relocated*parent.GetInverse())
    return {'scope':'initial_rigid_original_marker_attachment','surface_center_xyz':list(desired),'surface_normal_xyz':list(front),'complete_backing_projected_depth_m':-min(projected),'backing_clearance_from_table_m':attachment['backing_clearance_from_table_m'],'logical_region_center_xyz':region['center_xyz'],'runtime_pose_write':False}
