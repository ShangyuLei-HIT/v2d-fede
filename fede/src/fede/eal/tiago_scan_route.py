"""Public two-station barcode planning; native reads retain all authority.

Only authored workcell bounds, nominal label locations and source head FK are
used. Estimated time is a ranking heuristic, never a freshness qualification.
"""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping

import numpy as np

from .tiago_camera import solve_head_aim, tiago_head_camera_mount
from .tiago_exchange_policy import astar_path, normalize_navigation, obstacle_contains, wrap_angle


def _stations(point, navigation, normal):
    outward = np.array(normal[:2], dtype=float, copy=True)
    outward /= np.linalg.norm(outward)
    tangent = np.array([-outward[1], outward[0]])
    bounds = np.asarray(navigation["bounds_xy"], dtype=float)
    result = []
    for dx in np.arange(-1.6, 1.601, .2):
        for dy in np.arange(-2.1, -.799, .2):
            xy = point[:2] + dx * tangent - dy * outward
            if np.any(xy < bounds[0] + .635) or np.any(xy > bounds[1] - .635):
                continue
            if any(obstacle_contains(xy, obstacle, .65) for obstacle in navigation["obstacles"]):
                continue
            distance = math.hypot(dx, dy)
            if distance <= 2.18 and -dy / distance >= .5:
                result.append(xy)
    return result


def _near_heading(bearing, travel_heading):
    return wrap_angle(bearing + float(np.clip(wrap_angle(travel_heading - bearing), -.85, .85)))


def _measure(profile, kin, targets, xy, yaw, point, normal):
    from scipy.spatial.transform import Rotation

    base = np.eye(4)
    base[:2, 3] = xy
    base[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
    aim, quality = solve_head_aim(kin, targets, base, point)
    optical = kin.frames({**targets, **aim}, base)["head_2_link"] @ tiago_head_camera_mount()
    delta = np.asarray(point) - optical[:3, 3]
    distance = float(np.linalg.norm(delta))
    facing = float(np.dot(-delta, normal) / max(distance, 1e-9))
    margin = min(min(value - profile["joints"][name]["control_limits"][0],
        profile["joints"][name]["control_limits"][1] - value) for name, value in aim.items())
    valid = (.15 <= distance <= 1.97 and facing >= .54 and margin >= .04
        and quality["pointing_error_rad"] < .01 and quality["target_in_front"])
    return {"range_m": distance, "facing_cosine": facing, "head_limit_margin_rad": margin,
        "head_joints": aim, "eye_xyz": optical[:3, 3].tolist(),
        "pointing_error_rad": quality["pointing_error_rad"], "nominal_pass": bool(valid)}


def _label_geometry(labels, source, old):
    if labels is None:
        labels = {
            "replacement": {"position": source + [0., -.202217266, .02], "normal": [0., -1., 0.]},
            "slot": {"position": source + [0., -.24, -.2690382386], "normal": [0., -1., 0.]},
            "old_tote": {"position": old + [0., -.202217266, .02], "normal": [0., -1., 0.]},
        }
    if not isinstance(labels, Mapping) or set(labels) != {"replacement", "slot", "old_tote"}:
        raise ValueError("Two-station scan planning requires exactly replacement, slot and old_tote labels")
    result = {}
    for name, label in labels.items():
        if not isinstance(label, Mapping):
            raise ValueError("Two-station scan planning requires finite measured label geometry")  # noqa: TRY004
        point = np.array(label.get("position"), dtype=float, copy=True)
        normal = np.array(label.get("normal"), dtype=float, copy=True)
        if (point.shape != (3,) or normal.shape != (3,) or not np.isfinite([point, normal]).all()
                or abs(np.linalg.norm(normal) - 1.) > 1e-6 or np.linalg.norm(normal[:2]) <= 1e-9):
            raise ValueError("Two-station scan labels require finite XYZ and unit normals with a horizontal component")
        result[name] = {"position": point, "normal": normal}
    return result


def _route_geometry(route, first_label, old_label, reverse):
    headings = [wrap_angle(math.atan2(b[1] - a[1], b[0] - a[0]) + (math.pi if reverse else 0.))
        for a, b in itertools.pairwise(route)]
    if not headings:
        return None
    first, last = np.asarray(route[0]), np.asarray(route[-1])
    yaw1 = _near_heading(math.atan2(*(first_label[:2] - first)[::-1]), headings[0])
    yaw2 = _near_heading(math.atan2(*(old_label[:2] - last)[::-1]), headings[-1])
    turns = sum(abs(wrap_angle(b - a)) for a, b in itertools.pairwise([yaw1, *headings, yaw2]))
    length = sum(math.dist(a, b) for a, b in itertools.pairwise(route))
    return {"source_station_xy": first.tolist(), "destination_station_xy": last.tolist(),
        "first_yaw_rad": yaw1, "last_yaw_rad": yaw2, "reverse": reverse,
        "route_length_m": length, "estimated_seconds": length / .25 + turns / .07}


def _search_ranked_two_station_route(profile, kin, navigation, source_xyz, placed_old_xyz, targets, *, labels=None,
                                     planning_limit_seconds=None):
    """Choose an unloaded route with bounded source-model head commands.

    ``placed_old_xyz`` is the public placement target, including its front
    offset. Optional measured ``labels`` replace all legacy offsets and normals.
    The caller must reach and preorient at the source station before
    the first fresh read. No identity or receipt is inferred by this planner.
    Robot self-occlusion, pixels, actual first hits and 60 s TTL require native
    evidence. Every executed route is replanned by the normal .03 m controller.
    """
    source, old = np.asarray(source_xyz, dtype=float), np.asarray(placed_old_xyz, dtype=float)
    if source.shape != (3,) or old.shape != (3,) or not np.isfinite([source, old]).all():
        raise ValueError("Two-station scan planning requires finite public XYZ")
    if planning_limit_seconds is not None and (isinstance(planning_limit_seconds, bool)
            or not math.isfinite(planning_limit_seconds) or planning_limit_seconds <= 0):
        raise ValueError("Scan route planning limit must be finite and positive")
    labels = _label_geometry(labels, source, old)
    nav = normalize_navigation(navigation)
    first_label, slot_label, old_label = (labels[name]["position"] for name in ("replacement", "slot", "old_tote"))
    coarse = []
    for first, last in itertools.product(
            _stations(first_label, nav, labels["replacement"]["normal"]),
            _stations(old_label, nav, labels["old_tote"]["normal"])):
        heading = math.atan2(*(last - first)[::-1])
        first_bearing = math.atan2(*(first_label[:2] - first)[::-1])
        last_bearing = math.atan2(*(old_label[:2] - last)[::-1])
        for reverse in (False, True):
            travel = wrap_angle(heading + (math.pi if reverse else 0.))
            yaw1, yaw2 = _near_heading(first_bearing, travel), _near_heading(last_bearing, travel)
            turns = abs(wrap_angle(yaw1 - travel)) + abs(wrap_angle(yaw2 - travel))
            coarse.append((math.dist(first, last) / .25 + turns / .07, first, last, reverse))
    coarse.sort(key=lambda row: row[0])
    routed = []
    for _, first, last, reverse in coarse[:180]:
        try:
            route = astar_path(first, last, nav, radius=.62, resolution=.12)
        except ValueError:
            continue
        geometry = _route_geometry(route, first_label, old_label, reverse)
        if geometry is not None:
            routed.append(geometry)
    routed.sort(key=lambda row: row["estimated_seconds"])
    for row in routed[:120]:
        try:
            route = astar_path(row["source_station_xy"], row["destination_station_xy"],
                nav, radius=.62, resolution=.03)
        except ValueError:
            continue
        # Recompute headings/time from the route at the controller's resolution;
        # coarse-grid turns cannot attest the actual nominal camera poses.
        row = _route_geometry(route, first_label, old_label, row["reverse"])
        if row is None:
            continue
        # A coarse grid can route around a narrow, real passage which the
        # controller's finer grid resolves. Its ordering therefore does not
        # prove the first camera-feasible candidate also meets the time
        # budget. Continue the same bounded search instead of returning an
        # over-budget candidate and rejecting all later candidates upstream.
        if planning_limit_seconds is not None and row["estimated_seconds"] > planning_limit_seconds:
            continue
        measurements = {name: _measure(profile, kin, targets, xy, yaw, point, labels[name]["normal"])
            for name, xy, yaw, point in [
                ("replacement", row["source_station_xy"], row["first_yaw_rad"], first_label),
                ("slot", row["source_station_xy"], row["first_yaw_rad"], slot_label),
                ("old_tote", row["destination_station_xy"], row["last_yaw_rad"], old_label)]}
        if not all(value["nominal_pass"] for value in measurements.values()):
            continue
        return {**row, "route": route, "measurements": measurements,
            "native_verified": False, "ttl_verified": False,
            "provenance": "authored_public_geometry_and_source_head_FK_only",
            "time_estimate_scope": "ranking heuristic .25 m/s and .07 rad/s; not measured runtime"}
    return None


def _fk_viewpoints(profile,kin,navigation,targets,labels,names,anchor):
    """Finite camera-feasible body headings, checked by the source head FK."""
    lo,hi=profile['joints']['head_1_joint']['control_limits']
    maximum=min(1.15,min(abs(lo),abs(hi))-.04)
    if maximum<=0:raise ValueError('source head limits leave no scan planning margin')
    offsets=sorted({float(np.clip(v,-maximum,maximum)) for v in (-1.15,-.9,-.6,-.3,0.,.3,.6,.9,1.15)})
    point=labels[anchor]['position'];result=[]
    for xy in _stations(point,navigation,labels[anchor]['normal']):
        bearing=math.atan2(*(point[:2]-xy)[::-1]);valid=[]
        for offset in offsets:
            yaw=wrap_angle(bearing+offset)
            measurements={name:_measure(profile,kin,targets,xy,yaw,labels[name]['position'],labels[name]['normal']) for name in names}
            if all(m['nominal_pass'] for m in measurements.values()):valid.append({'yaw':yaw,'measurements':measurements})
        if valid:result.append({'xy':xy.tolist(),'valid':valid})
    return result


def search_two_station_route(profile,kin,navigation,source_xyz,placed_old_xyz,targets,*,labels=None,
                             planning_limit_seconds=None):
    """Choose legal head/body viewpoints before spending the finite route budget.

    The legacy caller retains its previous ranking recipe. A bounded procedural
    job reserves the same45s heuristic/60s native TTL, while considering source
    head-feasible headings beyond the old arbitrary±.85rad bearing heuristic.
    Real range, facing, pointing and joint margins are unchanged. No native
    read, receipt, first hit or task success is inferred from this plan.
    """
    if planning_limit_seconds is None:
        return _search_ranked_two_station_route(profile,kin,navigation,source_xyz,placed_old_xyz,targets,labels=labels)
    if isinstance(planning_limit_seconds,bool) or not math.isfinite(planning_limit_seconds) or planning_limit_seconds<=0:
        raise ValueError('Scan route planning limit must be finite and positive')
    source,old=np.asarray(source_xyz,dtype=float),np.asarray(placed_old_xyz,dtype=float)
    if source.shape!=(3,) or old.shape!=(3,) or not np.isfinite([source,old]).all():raise ValueError('Two-station scan planning requires finite public XYZ')
    resolved=_label_geometry(labels,source,old);nav=normalize_navigation(navigation)
    first=_fk_viewpoints(profile,kin,nav,targets,resolved,('replacement','slot'),'replacement')
    last=_fk_viewpoints(profile,kin,nav,targets,resolved,('old_tote',),'old_tote')
    candidates=[]
    for a,b in itertools.product(first,last):
        heading=math.atan2(*(np.asarray(b['xy'])-a['xy'])[::-1]);costs=[]
        for reverse in (False,True):
            travel=wrap_angle(heading+(math.pi if reverse else 0.))
            turns=min(abs(wrap_angle(v['yaw']-travel)) for v in a['valid'])+min(abs(wrap_angle(v['yaw']-travel)) for v in b['valid'])
            costs.append(math.dist(a['xy'],b['xy'])/.25+turns/.07)
        candidates.append((min(costs),a,b))
    candidates.sort(key=lambda row:row[0])
    for _,a,b in candidates[:180]:
        try:route=astar_path(a['xy'],b['xy'],nav,radius=.62,resolution=.03)
        except ValueError:continue
        length=sum(math.dist(x,y) for x,y in itertools.pairwise(route));options=[]
        for reverse in (False,True):
            headings=[wrap_angle(math.atan2(*(np.asarray(y)-x)[::-1])+(math.pi if reverse else 0.)) for x,y in itertools.pairwise(route)]
            if not headings:continue
            av=min(a['valid'],key=lambda v:abs(wrap_angle(v['yaw']-headings[0])));bv=min(b['valid'],key=lambda v:abs(wrap_angle(v['yaw']-headings[-1])))
            sequence=[av['yaw'],*headings,bv['yaw']];turns=sum(abs(wrap_angle(y-x)) for x,y in itertools.pairwise(sequence));estimate=length/.25+turns/.07
            options.append({'source_station_xy':a['xy'],'destination_station_xy':b['xy'],'first_yaw_rad':av['yaw'],'last_yaw_rad':bv['yaw'],'reverse':reverse,'route_length_m':length,'estimated_seconds':estimate,'route':route,'measurements':{**av['measurements'],**bv['measurements']}})
        if not options:continue
        result=min(options,key=lambda row:row['estimated_seconds'])
        if result['estimated_seconds']<=planning_limit_seconds:
            return {**result,'native_verified':False,'ttl_verified':False,
                'provenance':'authored_public_geometry_and_source_head_FK_only',
                'time_estimate_scope':'ranking heuristic .25 m/s and .07 rad/s; not measured runtime',
                'heading_selection':'finite_source_FK_feasible_body_head_pairs',
                'planning_limit_seconds':planning_limit_seconds}
    return None
