"""Candidate rigid workstations, authored only during initial construction.

Frozen construction: dimensions are declared before native robot collision/FK
preflight. This author never moves an executing robot, tote or product. Imported
rack assets are not edited. It replaces neither source fixture nor task spec by
itself; the caller must declare source disabling, identities and label bindings.
"""
from __future__ import annotations
import copy,hashlib,itertools,json,math,re

SCHEMA='fede.eal.common_access_workstation.v1'

def _number(value,name,*,positive=False):
    if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or positive and value<=0:
        raise ValueError(name+' must be finite'+(' and positive' if positive else ''))
    return float(value)

def normalize_config(value):
    c=copy.deepcopy(value)
    if c.get('schema',SCHEMA)!=SCHEMA:raise ValueError('unsupported workstation schema')
    c['schema']=SCHEMA
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',str(c.get('station_id',''))):raise ValueError('invalid workstation identity')
    root=c.get('root_prim_path','')
    if not isinstance(root,str) or not root.startswith('/World/Fixtures/') or '..' in root or '//' in root or root.endswith('/'):
        raise ValueError('workstation needs a unique absolute fixture prim path')
    if c.get('kind') not in {'dispatch_table','reserve_pedestal'}:raise ValueError('unsupported workstation kind')
    for name in ['center_xy_m','dimensions_xy_m']:
        if not isinstance(c.get(name),(list,tuple)) or len(c[name])!=2:raise ValueError(name+' requires two values')
        c[name]=[_number(x,name,positive=name=='dimensions_xy_m') for x in c[name]]
    c['top_z_m']=_number(c['top_z_m'],'top_z_m',positive=True)
    c['yaw_rad']=_number(c.get('yaw_rad',0.),'yaw_rad')
    for name,default in [('top_thickness_m',.03),('leg_width_m',.06),('foot_thickness_m',.01),('contact_offset_m',.002)]:
        c[name]=_number(c.get(name,default),name,positive=True)
    c['rest_offset_m']=_number(c.get('rest_offset_m',0.),'rest_offset_m')
    for name,default in [('foot_dimensions_xy_m',[.14,.14]),('leg_inset_xy_m',[.10,.10])]:
        values=c.get(name,default)
        if not isinstance(values,(list,tuple)) or len(values)!=2:raise ValueError(name+' requires two values')
        c[name]=[_number(x,name,positive=True) for x in values]
    if c['top_z_m']<=c['top_thickness_m']+c['foot_thickness_m']:raise ValueError('tabletop requires positive grounded leg height')
    for i in range(2):
        half=c['dimensions_xy_m'][i]/2;inset=c['leg_inset_xy_m'][i];foot=c['foot_dimensions_xy_m'][i]
        if inset<max(foot,c['leg_width_m'])/2 or inset>=half or c['leg_width_m']>foot:
            raise ValueError('four legs and feet must fit under the real tabletop')
    if c['rest_offset_m']>=c['contact_offset_m']:raise ValueError('contact offset must exceed rest offset')
    for name,default in [('physics_material_prim_path','/World/Looks/Contact'),('visual_material_prim_path','/World/Looks/EngineeringSupportSteel')]:
        c[name]=c.get(name,default)
        if not isinstance(c[name],str) or not c[name].startswith('/World/Looks/'):raise ValueError('frozen source material path is required')
    c['native_access_verified']=False
    return c

def component_geometry(config):
    """All real boxes in the fixture-center local frame; floor is world Z0."""
    c=normalize_config(config);w,d=c['dimensions_xy_m'];top=c['top_z_m'];plate=c['top_thickness_m'];foot=c['foot_thickness_m'];leg=top-plate-foot
    parts=[{'name':'TopPlate','dimensions_xyz':[w,d,plate],'center_xyz':[0.,0.,top/2-plate/2],'role':'load_surface'}]
    for index,signs in enumerate(itertools.product([-1.,1.],repeat=2)):
        xy=[signs[i]*(c['dimensions_xy_m'][i]/2-c['leg_inset_xy_m'][i]) for i in range(2)]
        parts += [
            {'name':f'Leg_{index}','dimensions_xyz':[c['leg_width_m'],c['leg_width_m'],leg],
             'center_xyz':[*xy,foot+leg/2-top/2],'role':'grounded_support'},
            {'name':f'Foot_{index}','dimensions_xyz':[*c['foot_dimensions_xy_m'],foot],
             'center_xyz':[*xy,foot/2-top/2],'role':'grounded_foot'}]
    return parts

def expected_geometry(config):
    c=normalize_config(config);w,d=c['dimensions_xy_m'];yaw=c['yaw_rad'];half=[(abs(math.cos(yaw))*w+abs(math.sin(yaw))*d)/2,(abs(math.sin(yaw))*w+abs(math.cos(yaw))*d)/2]
    return {'position_xyz':[*c['center_xy_m'],c['top_z_m']/2],
        'rotation_xyzw':[0.,0.,math.sin(yaw/2),math.cos(yaw/2)],
        'dimensions_xyz':[w,d,c['top_z_m']],
        'world_bounds':[[c['center_xy_m'][0]-half[0],c['center_xy_m'][1]-half[1],0.],
                        [c['center_xy_m'][0]+half[0],c['center_xy_m'][1]+half[1],c['top_z_m']]],
        'physical_collision_components':len(component_geometry(c)),'native_access_verified':False}

def author_workstation(stage,config):
    """Author real fixed tabletop/legs/feet with existing source materials."""
    from pxr import Gf,Sdf,UsdGeom,UsdPhysics,UsdShade
    c=normalize_config(config);root=c['root_prim_path']
    if stage.GetPrimAtPath(root):raise ValueError('workstation author cannot overwrite an existing physical identity')
    materials={name:UsdShade.Material.Get(stage,c[name]) for name in ['physics_material_prim_path','visual_material_prim_path']}
    if not all(materials.values()):raise ValueError('frozen source visual and contact materials must already exist')
    xform=UsdGeom.Xform.Define(stage,root);xform.AddTranslateOp().Set(Gf.Vec3d(*expected_geometry(c)['position_xyz']));yaw=c['yaw_rad'];xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(math.cos(yaw/2),Gf.Vec3d(0,0,math.sin(yaw/2))))
    prim=xform.GetPrim();prim.CreateAttribute('eal:structural_role',Sdf.ValueTypeNames.Token).Set('fixture');prim.CreateAttribute('eal:workstation_id',Sdf.ValueTypeNames.String).Set(c['station_id']);prim.CreateAttribute('eal:workstation_schema',Sdf.ValueTypeNames.String).Set(SCHEMA)
    encoded=json.dumps(c,sort_keys=True,separators=(',',':'),allow_nan=False).encode();prim.CreateAttribute('eal:workstation_config_sha256',Sdf.ValueTypeNames.String).Set('sha256:'+hashlib.sha256(encoded).hexdigest())
    paths=[]
    for part in component_geometry(c):
        path=root+'/'+part['name'];cube=UsdGeom.Cube.Define(stage,path);cube.CreateSizeAttr(1.);cube.AddTranslateOp().Set(Gf.Vec3d(*part['center_xyz']));cube.AddScaleOp().Set(Gf.Vec3f(*part['dimensions_xyz']));shape=cube.GetPrim();UsdPhysics.CollisionAPI.Apply(shape);shape.AddAppliedSchema('PhysxCollisionAPI');shape.CreateAttribute('physxCollision:contactOffset',Sdf.ValueTypeNames.Float).Set(c['contact_offset_m']);shape.CreateAttribute('physxCollision:restOffset',Sdf.ValueTypeNames.Float).Set(c['rest_offset_m']);shape.CreateAttribute('eal:structural_role',Sdf.ValueTypeNames.Token).Set('fixture');shape.CreateAttribute('eal:workstation_component',Sdf.ValueTypeNames.Token).Set(part['role']);bindings=UsdShade.MaterialBindingAPI.Apply(shape);bindings.Bind(materials['physics_material_prim_path'],materialPurpose='physics');bindings.Bind(materials['visual_material_prim_path']);paths.append(path)
    return {'config':c,'expected_geometry':expected_geometry(c),'collider_paths':paths,'native_access_verified':False}

def author_workstations(stage,configs):
    normalized=[normalize_config(c) for c in configs]
    if len({c['station_id'] for c in normalized})!=len(normalized) or len({c['root_prim_path'] for c in normalized})!=len(normalized):raise ValueError('distinct workstation physical identities are required')
    return [author_workstation(stage,c) for c in normalized]
