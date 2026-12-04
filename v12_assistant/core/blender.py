"""Small helpers for Blender data, used everywhere: the active scene and
collection, selecting, object mode, bounding boxes, aiming a camera or light,
geometry-nodes inputs, finding an object by name, which vehicle rig an object
belongs to, and the folder rendered pictures go to.
"""

import json
import math
import os
import tempfile

import bpy
from mathutils import Matrix, Vector

from .errors import ToolError


def _scene():
    return bpy.context.scene


def _view_layer():
    return bpy.context.view_layer


def _collection():
    try:
        return bpy.context.view_layer.active_layer_collection.collection
    except Exception:
        return bpy.context.scene.collection


def _link(obj):
    _collection().objects.link(obj)


def _select_only(*objs, active=None):
    vl = _view_layer()
    for o in vl.objects:
        try:
            o.select_set(False)
        except (RuntimeError, AttributeError):  # an object removed a moment ago
            pass
    for o in objs:
        try:
            o.select_set(True)
        except RuntimeError:
            pass
    vl.objects.active = active or (objs[0] if objs else None)


def _override(active=None, selected=None):
    """Context override so operators work from timers and background mode."""
    kw = {}
    wm = bpy.context.window_manager
    win = bpy.context.window or (wm.windows[0] if wm and len(wm.windows) else None)
    if win is not None:
        kw["window"] = win
        area = next((a for a in win.screen.areas if a.type == 'VIEW_3D'), None)
        if area is not None:
            kw["area"] = area
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is not None:
                kw["region"] = region
    if active is not None:
        kw["active_object"] = active
        kw["object"] = active
    if selected is not None:
        kw["selected_objects"] = list(selected)
        kw["selected_editable_objects"] = list(selected)
    return bpy.context.temp_override(**kw)


def ensure_object_mode():
    """Data-API edits are lost in Edit/Sculpt/Pose mode, so always start in Object mode."""
    if bpy.context.mode == 'OBJECT':
        return
    obj = _view_layer().objects.active
    if obj is not None:
        with _override(active=obj, selected=[obj]):
            bpy.ops.object.mode_set(mode='OBJECT')


def _require_mesh(obj):
    if obj.type != 'MESH':
        raise ToolError(f"'{obj.name}' is a {obj.type.lower()}, not a mesh")


def _world_bbox(obj):
    _view_layer().update()  # matrix_world is stale right after setting location
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


_GEOMETRY_TYPES = {'MESH', 'CURVE', 'CURVES', 'SURFACE', 'META', 'FONT', 'POINTCLOUD', 'VOLUME',
                   'GREASEPENCIL', 'GPENCIL'}


def _hierarchy_bbox(obj):
    """World bbox of an object plus everything parented under it (an empty that groups parts
    measures as the whole group)."""
    _view_layer().update()
    geo = [o for o in [obj, *obj.children_recursive] if o.type in _GEOMETRY_TYPES and
           (o is obj or not o.get("v12_base_piece"))]
    if not geo or (len(geo) == 1 and geo[0] == obj):
        return _world_bbox(obj)
    boxes = [_world_bbox(o) for o in geo]
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes),
                 min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes),
                 max(b[1].z for b in boxes)))
    return lo, hi


def _aim_at(obj, target_point):
    direction = Vector(target_point) - obj.location
    if direction.length > 1e-6:
        obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


def _track_to(obj, target):
    con = obj.constraints.new('TRACK_TO')
    con.target = target
    con.track_axis = 'TRACK_NEGATIVE_Z'
    con.up_axis = 'UP_Y'


def _require_saved_for_relative(path):
    if path.startswith("//") and not bpy.data.is_saved:
        raise ToolError("Save the .blend file first (this path is relative to it), "
                        "or give a full folder path")


def _dir_vector(azimuth_deg, elevation_deg):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def _place_and_aim(obj, position, look_at):
    """Put obj at position looking at look_at (exact, no constraint)."""
    for con in [c for c in obj.constraints if c.type in ('TRACK_TO', 'DAMPED_TRACK',
                                                          'LOCKED_TRACK')]:
        obj.constraints.remove(con)
    direction = Vector(look_at) - Vector(position)
    if direction.length < 1e-6:
        direction = Vector((0, 1, 0))
    rot = direction.to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    scale = Matrix.Diagonal(Vector(obj.matrix_world.to_scale()).to_4d())
    obj.matrix_world = Matrix.Translation(position) @ rot @ scale


def _vehicle_rig(obj):
    """The rig_vehicle armature for obj (the rig itself, the vehicle, or one of its parts)."""
    if obj.type == 'ARMATURE' and obj.get("v12_rig"):
        return obj
    for o in [obj, *_parents(obj)]:
        if o.type == 'ARMATURE' and o.get("v12_rig"):
            return o
    for a in bpy.data.objects:
        if a.type == 'ARMATURE' and a.get("v12_rig"):
            try:
                if json.loads(a["v12_rig"]).get("vehicle", "").lower() == obj.name.lower():
                    return a
            except ValueError:
                pass
    raise ToolError(f"'{obj.name}' has no vehicle rig yet; rig it as a vehicle first")


def _parents(o):
    out = []
    while o.parent is not None and o.parent not in out:
        o = o.parent
        out.append(o)
    return out


def _rig_info(arm):
    info = json.loads(arm["v12_rig"])
    f = info.get("front", "-Y")
    fwd = Vector((0, 0, 0))
    fwd["XY".index(f[1])] = -1.0 if f[0] == "-" else 1.0
    return info, fwd


def _gn_get(mod, ident):
    ins = getattr(getattr(mod, "properties", None), "inputs", None)
    if ins is not None:  # Blender 5: typed inputs
        return getattr(ins, ident).value
    return mod[ident]    # Blender 4: custom properties


def _gn_set(mod, ident, value):
    ins = getattr(getattr(mod, "properties", None), "inputs", None)
    if ins is not None:
        getattr(ins, ident).value = value
    else:
        mod[ident] = value
    mod.id_data.update_tag()


def _find_object(name):
    o = bpy.data.objects.get(name)
    if o is None and name:
        o = next((x for x in bpy.data.objects if x.name.lower() == name.lower()), None)
    return o


_VIEW_FOLDER = "v12_views"


def _views_dir():
    d = os.path.join(bpy.app.tempdir or tempfile.gettempdir(), _VIEW_FOLDER)
    os.makedirs(d, exist_ok=True)
    return d
