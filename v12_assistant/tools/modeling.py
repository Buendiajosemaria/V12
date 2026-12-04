"""Modelling tools: shapes, moving, rotating, scaling, exact sizes, placing
objects relative to each other, copies, parenting, joining, modifiers,
boolean cuts, and pressing one object into another (press_into).
"""

import math

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector

from ..core.errors import ToolError
from ..core.params import P_bool, P_choice, P_int, P_num, P_obj, P_str, P_vec
from ..core.threads import _call_on_main
from ..core.blender import (
    _find_object, _gn_get, _gn_set, _hierarchy_bbox, _link, _override, _require_mesh,
    _select_only, _view_layer, _world_bbox,
)
from ..core.registry import tool
from ..core.units import _own_scale, _scene_unit
from ..parts.finder import _loose_pieces


SHAPES = {
    "cube": "A box with six square faces: crates, boxes, buildings, dice.",
    "uv_sphere": "A smooth round ball built from rings: balls, planets, eyes.",
    "ico_sphere": "A round ball made of even triangles: rocks, low-poly spheres, geodesic domes.",
    "cylinder": "A tube with flat round caps: cans, pillars, wheels, pipes.",
    "cone": "A round base narrowing to a point: cones, spikes, roofs, funnels.",
    "plane": "A single flat square: floor, ground, wall, table top, sheet of cloth.",
    "monkey": "Suzanne, Blender's monkey head test model.",
}


@tool("add_primitive", "modeling", "primitives",
      "Create a new basic mesh shape as editable geometry with UVs.",
      params={
          "shape": P_choice("which basic shape to create", SHAPES, "cube"),
          "name": P_str("name for the new object (empty = use the shape name)"),
          "size": P_num("overall size in meters (edge length or diameter)", 2.0, 0.001, 1000.0),
          "location": P_vec("position [x, y, z] in meters", (0, 0, 0)),
      }, creates=True)
def t_add_primitive(a, st):
    shape, s = a["shape"], a["size"]
    name = a["name"].strip() or shape.replace("_", " ").title().replace(" ", "")
    bm = bmesh.new()
    try:
        bm.loops.layers.uv.new("UVMap")
        if shape == "cube":
            bmesh.ops.create_cube(bm, size=s, calc_uvs=True)
        elif shape == "uv_sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=s / 2, calc_uvs=True)
        elif shape == "ico_sphere":
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=s / 2, calc_uvs=True)
        elif shape in ("cylinder", "cone"):
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=32,
                                  radius1=s / 2, radius2=s / 2 if shape == "cylinder" else 0.0,
                                  depth=s, calc_uvs=True)
        elif shape == "plane":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=s / 2, calc_uvs=True)
        elif shape == "monkey":
            bmesh.ops.create_monkey(bm, matrix=Matrix.Scale(s / 2, 4), calc_uvs=True)
        else:
            raise ToolError(f"Unknown shape '{shape}'")
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, me)
    _link(obj)
    obj.location = a["location"]
    _select_only(obj)
    return f"Created {shape.replace('_', ' ')} '{obj.name}' ({s * _scene_unit():g} m)", obj


def _set_world_location(obj, loc):
    """Place an object's origin at a point in the scene, whatever it hangs from (0.20 set the
    position in its parent's space: on an import under a scaled root it landed far away)."""
    mw = obj.matrix_world.copy()
    mw.translation = Vector(loc)
    obj.matrix_world = mw
    _view_layer().update()


@tool("move_object", "modeling", "transform",
      "Move an existing object to a position, or by an offset. Not rotation or scale.",
      params={
          "object": P_obj("object to move"),
          "location": P_vec("target position, or offset if relative, in meters", (0, 0, 0)),
          "relative": P_bool("true = move BY this offset, false = move TO this position", False),
      })
def t_move(a, st):
    obj = a["object"]
    v = Vector(a["location"])
    _set_world_location(obj, obj.matrix_world.translation + v if a["relative"] else v)
    w = obj.matrix_world.translation
    return f"Moved '{obj.name}' to {tuple(round(x, 3) for x in w)}", obj


@tool("rotate_object", "modeling", "transform",
      "Rotate an existing object (degrees around X, Y, Z). Not moving or scaling.",
      params={
          "object": P_obj("object to rotate"),
          "rotation_degrees": P_vec("rotation [x, y, z] in degrees", (0, 0, 0)),
          "relative": P_bool("true = rotate BY this amount, false = set this rotation", True),
      })
def t_rotate(a, st):
    """About the scene's own X, Y and Z, around the object's origin (0.20 turned the object about
    its parent's axes, which an import's root has turned)."""
    obj = a["object"]
    R = Euler([math.radians(d) for d in a["rotation_degrees"]], 'XYZ').to_matrix().to_4x4()
    mw = obj.matrix_world.copy()
    t = mw.translation.copy()
    if a["relative"]:
        new = Matrix.Translation(t) @ R @ Matrix.Translation(-t) @ mw
    else:
        loc, _, sca = mw.decompose()
        new = Matrix.LocRotScale(loc, R.to_quaternion(), sca)
    obj.matrix_world = new
    _view_layer().update()
    deg = tuple(round(math.degrees(x), 1) for x in obj.matrix_world.to_euler('XYZ'))
    note = ""
    if obj.parent is not None and _uneven(obj.parent):
        note = (f" (approximate: '{obj.parent.name}' is scaled unevenly, and a turn under it "
                "would need a slant Blender's objects can't hold)")
    return f"Rotated '{obj.name}' to {deg} degrees{note}", obj


@tool("scale_object", "modeling", "transform",
      "Scale an existing object by factors on X, Y, Z (2 = twice as big). Not exact sizes "
      "in meters, not moving or rotating.",
      params={
          "object": P_obj("object to scale"),
          "scale": P_vec("scale factors [x, y, z]; [2,2,2] doubles the size", (1, 1, 1)),
          "relative": P_bool("true = multiply current scale, false = set scale exactly", True),
      })
def t_scale(a, st):
    obj = a["object"]
    f = Vector([max(1e-4, x) for x in a["scale"]])
    obj.scale = Vector(x * y for x, y in zip(obj.scale, f)) if a["relative"] else f
    return f"Scaled '{obj.name}' to {tuple(round(x, 3) for x in obj.scale)}", obj


def _uneven(obj):
    sc = [abs(x) for x in obj.matrix_world.to_scale()]
    return max(sc) > 1.02 * min(sc)


def _scale_note(obj):
    k = _own_scale(obj)
    if _uneven(obj):
        return (f"; '{obj.name}' is scaled unevenly in the scene, so the size is only right on "
                "average: Blender's modifier keeps one size in the object's own units")
    return "" if abs(k - 1) < 1e-3 else f"; '{obj.name}' is scaled {k:.4g}x in the scene, " \
                                        "so its modifier holds that size divided by it"


@tool("add_bevel", "modeling", "modifiers",
      "Round off / chamfer the sharp edges of a mesh (Bevel modifier). Not smoothing the "
      "whole surface.",
      params={
          "object": P_obj("mesh to bevel"),
          "width": P_num("bevel width in meters", 0.02, 0.0001, 10.0),
          "segments": P_int("number of segments (1 = flat chamfer, 3+ = rounded)", 3, 1, 32),
      })
def t_bevel(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Bevel", 'BEVEL')
    m.width = a["width"] / _own_scale(obj)
    m.segments = a["segments"]
    m.limit_method = 'ANGLE'
    return (f"Bevel on '{obj.name}' (width {a['width'] * _scene_unit():g} m, {a['segments']} segments"
            f"{_scale_note(obj)})"), obj


@tool("add_subdivision", "modeling", "modifiers",
      "Smooth the whole shape by subdividing it into more, rounder faces (Subdivision "
      "Surface). Not edge-only rounding.",
      params={
          "object": P_obj("mesh to subdivide"),
          "levels": P_int("subdivision levels (each level x4 faces)", 2, 1, 5),
      })
def t_subsurf(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Subdivision", 'SUBSURF')
    m.levels = a["levels"]
    m.render_levels = a["levels"]
    return f"Subdivision level {a['levels']} on '{obj.name}'", obj


@tool("add_mirror", "modeling", "modifiers",
      "Make one mesh symmetric by mirroring its own geometry across its axis (Mirror "
      "modifier). Not a separate copied object.",
      params={
          "object": P_obj("mesh to mirror"),
          "axis": P_choice("axis to mirror across", {
              "x": "Left/right symmetry (across the X axis).",
              "y": "Front/back symmetry (across the Y axis).",
              "z": "Top/bottom symmetry (across the Z axis).",
          }, "x"),
      })
def t_mirror(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Mirror", 'MIRROR')
    m.use_axis = [a["axis"] == ax for ax in "xyz"]
    return f"Mirror across {a['axis'].upper()} on '{obj.name}'", obj


@tool("add_array", "modeling", "modifiers",
      "Repeat the object as a row or grid of copies (Array modifier): fences, stairs, chains.",
      params={
          "object": P_obj("mesh to repeat"),
          "count": P_int("number of copies including the original", 3, 2, 1000),
          "relative_offset": P_vec("offset between copies as multiples of object size, "
                                   "e.g. [1,0,0] = side by side along X", (1, 0, 0)),
      })
def t_array(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Array", 'ARRAY')
    m.count = a["count"]
    m.use_relative_offset = True
    m.relative_offset_displace = a["relative_offset"]
    return f"Array of {a['count']} on '{obj.name}'", obj


@tool("add_solidify", "modeling", "modifiers",
      "Give a thin surface real thickness (Solidify modifier): walls, sheets, shells.",
      params={
          "object": P_obj("mesh to thicken"),
          "thickness": P_num("thickness in meters", 0.05, 0.0001, 100.0),
      })
def t_solidify(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Solidify", 'SOLIDIFY')
    m.thickness = a["thickness"] / _own_scale(obj)
    return f"Solidify {a['thickness'] * _scene_unit():g} m on '{obj.name}'{_scale_note(obj)}", obj


@tool("set_shading", "modeling", "shading",
      "Make a mesh's faces render smooth (soft) or flat (faceted). Does not change geometry.",
      params={
          "object": P_obj("mesh to shade"),
          "smooth": P_bool("true = smooth shading, false = flat shading", True),
      })
def t_shading(a, st):
    obj = a["object"]
    _require_mesh(obj)
    me = obj.data
    if a["smooth"] and hasattr(me, "shade_smooth"):
        me.shade_smooth()
    elif not a["smooth"] and hasattr(me, "shade_flat"):
        me.shade_flat()
    else:
        me.polygons.foreach_set("use_smooth", [a["smooth"]] * len(me.polygons))
        me.update()
    return f"{'Smooth' if a['smooth'] else 'Flat'} shading on '{obj.name}'", obj


# --- MODELING: real-world size -------------------------------------------------


@tool("set_dimensions", "modeling", "transform",
      "Resize an object to exact real-world dimensions in meters (e.g. a sedan is about "
      "1.8 wide, 4.7 long, 1.45 high). Not a scale factor.",
      params={
          "object": P_obj("object to resize"),
          "dimensions": P_vec("size [x = left-right width, y = front-back length, "
                              "z = height] in meters; 0 = keep that axis", (0, 0, 0)),
          "keep_proportions": P_bool("if only one axis is given, scale the others by the same "
                                     "factor", True),
      })
def t_set_dimensions(a, st):
    obj = a["object"]
    _view_layer().update()
    if obj.type != 'MESH':
        raise ToolError(f"'{obj.name}' is a {obj.type.lower()}; only meshes can be sized")
    # obj.dimensions is measured along the object's own axes. Map them to world axes so
    # "x = left-right width" stays true after a rotation (exact for 90-degree turns).
    rot = obj.matrix_world.to_3x3().normalized()
    to_world = [max(range(3), key=lambda j: abs(rot.col[i][j])) for i in range(3)]
    if sorted(to_world) != [0, 1, 2]:
        to_world = [0, 1, 2]  # odd angle: fall back to the object's own axes
    # its size in the scene along each of its own axes, parents' scale included (0.20 read
    # obj.dimensions, which leaves out the parents: an import's root made sizes 17x off)
    mw3 = obj.matrix_world.to_3x3()
    bb = [Vector(c) for c in obj.bound_box]
    local = Vector([(max(c[i] for c in bb) - min(c[i] for c in bb)) * mw3.col[i].length
                    for i in range(3)])
    cur = [0.0, 0.0, 0.0]
    for i in range(3):
        cur[to_world[i]] = local[i]
    want = [max(0.0, x) for x in a["dimensions"]]
    given = [i for i in range(3) if want[i] > 0]
    if not given:
        raise ToolError("No dimensions given")
    new = list(cur)
    if len(given) == 1 and a["keep_proportions"]:
        i = given[0]
        if cur[i] <= 0:
            raise ToolError("That axis has zero size, so it can't be scaled proportionally")
        f = want[i] / cur[i]
        new = [c * f for c in cur]
    else:
        for i in given:
            if cur[i] <= 0:
                raise ToolError(f"'{obj.name}' is flat along {'XYZ'[i]}, so it can't be "
                                "given a size there — use add_solidify for thickness")
            new[i] = want[i]
    for i in range(3):
        if local[i] > 1e-12:
            obj.scale[i] = obj.scale[i] * new[to_world[i]] / local[i]
    _view_layer().update()
    lo, hi = _world_bbox(obj)
    d = tuple(round(x * _scene_unit(), 3) for x in (hi - lo))
    return f"'{obj.name}' is now {d[0]} x {d[1]} x {d[2]} m (width x length x height)", obj


# --- MODELING: relative placement ------------------------------------------------


ANCHORS = {
    "on_top_of": "Resting on top of the reference: its bottom touches the reference's top, "
                 "centered on it.",
    "under": "Directly below the reference: its top touches the reference's bottom.",
    "in_front_of": "In front of the reference (the -Y side, toward the Front view).",
    "behind": "Behind the reference (the +Y side).",
    "left_of": "To the left of the reference (the -X side).",
    "right_of": "To the right of the reference (the +X side).",
    "centered_on": "At the same center as the reference (inside it, or overlapping it).",
    "front_left_corner": "Centered on the reference's bottom front-left corner: wheels, legs.",
    "front_right_corner": "Centered on the reference's bottom front-right corner: wheels, legs.",
    "back_left_corner": "Centered on the reference's bottom back-left corner: wheels, legs.",
    "back_right_corner": "Centered on the reference's bottom back-right corner: wheels, legs.",
    "on_ground": "Resting on the ground (its bottom at height 0), no reference needed.",
}
_SIDE_ANCHORS = {"in_front_of", "behind", "left_of", "right_of"}


def _place_delta(lo, hi, anchor, ref_box, vertical="same_floor", gap=0.0, inset_fb=0.0,
                 inset_lr=0.0, offset=(0, 0, 0)):
    """How far to move something with world bbox (lo, hi) so it sits at `anchor` of ref_box."""
    size, c_o = hi - lo, (lo + hi) / 2
    t = Vector(c_o)
    if ref_box is not None:
        rlo, rhi = ref_box
        c_r = (rlo + rhi) / 2
    if anchor == "on_ground":
        t.z = size.z / 2
    elif anchor == "on_top_of":
        t = Vector((c_r.x, c_r.y, rhi.z + gap + size.z / 2))
    elif anchor == "under":
        t = Vector((c_r.x, c_r.y, rlo.z - gap - size.z / 2))
    elif anchor == "centered_on":
        t = Vector(c_r)
    elif anchor in _SIDE_ANCHORS:
        t = Vector(c_r)
        if anchor == "in_front_of":
            t.y = rlo.y - gap - size.y / 2
        elif anchor == "behind":
            t.y = rhi.y + gap + size.y / 2
        elif anchor == "left_of":
            t.x = rlo.x - gap - size.x / 2
        else:
            t.x = rhi.x + gap + size.x / 2
        t.z = rlo.z + size.z / 2 if vertical == "same_floor" else c_r.z
    else:  # corners
        front, left = anchor.startswith("front"), "_left_" in anchor
        x = rlo.x if left else rhi.x
        y = rlo.y if front else rhi.y
        x += inset_lr if left else -inset_lr
        y += inset_fb if front else -inset_fb
        t = Vector((x, y, rlo.z))
    t += Vector(offset)
    return t - c_o


def _top_of(o):
    while o.parent is not None:
        o = o.parent
    return o


def _place_check(obj_name, ref_name, anchor, vertical, gap, inset_fb, inset_lr, offset):
    """Main thread, while planning: moving one part of a model relative to another part of
    the same model takes it out of place (0.19.3: a fix step put a donut's sprinkles 'on top
    of' its glaze, which lifted them off it)."""
    o, r = _find_object(obj_name), _find_object(ref_name)
    if o is None or r is None or o == r or _top_of(o) != _top_of(r) or _top_of(o) in (o, r):
        return []
    lo, hi = _hierarchy_bbox(o)
    d = _place_delta(lo, hi, anchor, _hierarchy_bbox(r), vertical, gap, inset_fb, inset_lr,
                     offset)
    if d.length < 1e-4:
        return []
    return [f"'{o.name}' and '{r.name}' are both parts of '{_top_of(o).name}': this moves "
            f"'{o.name}' {d.length:.3g} m out of its place in the model, so this step waits "
            "for your approval"]


def _prepare_place(cfg, request, step, args, usage, report):
    return args, _call_on_main(_place_check, args.get("object", ""), args.get("reference", ""),
                               args.get("anchor", "on_top_of"), args.get("vertical",
                                                                         "same_floor"),
                               float(args.get("gap") or 0.0),
                               float(args.get("inset_front_back") or 0.0),
                               float(args.get("inset_left_right") or 0.0),
                               tuple(args.get("offset") or (0, 0, 0)))


@tool("place_relative", "modeling", "placement",
      "Place an object relative to another object (on top, under, beside, in front, behind, "
      "at a corner, centered) or on the ground. Positions come from the real sizes of both "
      "objects when the step runs.",
      params={
          "object": P_obj("object to place"),
          "anchor": P_choice("where the object goes relative to the reference", ANCHORS,
                             "on_top_of"),
          "reference": P_obj("object to place it relative to (empty only for on_ground)",
                             optional=True),
          "vertical": P_choice("for side placements, how it lines up vertically", {
              "same_floor": "Both stand on the same floor (bottoms aligned): furniture, "
                            "objects standing next to each other.",
              "centered": "Attached at mid-height (centers aligned): handles, lights, mirrors, "
                          "signs on the side of something.",
          }, "same_floor"),
          "gap": P_num("space between the two objects in meters (negative = overlap/embed)",
                       0.0, -100.0, 100.0),
          "inset_front_back": P_num("for corners: move this far (m) toward the reference's "
                                    "center along front-back", 0.0, -100.0, 100.0),
          "inset_left_right": P_num("for corners: move this far (m) toward the reference's "
                                    "center along left-right", 0.0, -100.0, 100.0),
          "offset": P_vec("final nudge [x, y, z] in meters (+X right, -Y front, +Z up)",
                          (0, 0, 0)),
      }, prepare=_prepare_place)
def t_place_relative(a, st):
    obj, ref, anchor = a["object"], a["reference"], a["anchor"]
    if ref is None and anchor != "on_ground":
        raise ToolError(f"'{anchor.replace('_', ' ')}' needs a reference object")
    if ref is not None and ref == obj:
        raise ToolError("An object can't be placed relative to itself")
    lo, hi = _hierarchy_bbox(obj)
    delta = _place_delta(lo, hi, anchor, _hierarchy_bbox(ref) if ref is not None else None,
                         a["vertical"], a["gap"], a["inset_front_back"],
                         a["inset_left_right"], a["offset"])
    obj.matrix_world.translation += delta
    _view_layer().update()
    where = anchor.replace("_", " ") + (f" '{ref.name}'" if ref is not None else "")
    return f"Placed '{obj.name}' {where}", obj


# --- MODELING: duplicates ----------------------------------------------------------


MIRRORS = {
    "none": "A plain copy in the same place (move it afterwards).",
    "left_right": "Mirrored to the opposite left/right side (across X): the right wheel from "
                  "the left wheel, the other headlight.",
    "front_back": "Mirrored to the opposite front/back side (across Y): rear wheels from front "
                  "wheels.",
    "up_down": "Mirrored to the opposite top/bottom side (across Z).",
}


@tool("duplicate_object", "modeling", "duplicate",
      "Make a separate copy of an object, optionally mirrored to the opposite side of a "
      "reference object. Not a modifier: the copy is its own object.",
      params={
          "object": P_obj("object to copy"),
          "name": P_str("name for the copy"),
          "mirror": P_choice("where the copy goes", MIRRORS, "none"),
          "reference": P_obj("object whose center the mirror goes through (empty = world "
                             "center)", optional=True),
          "linked": P_bool("true = copy shares the original's mesh (edit one, both change)",
                           False),
          "offset": P_vec("extra move [x, y, z] in meters for the copy", (0, 0, 0)),
      }, creates=True)
def t_duplicate(a, st):
    obj = a["object"]
    _view_layer().update()
    new = obj.copy()
    if obj.data is not None and not a["linked"]:
        new.data = obj.data.copy()
    new.name = a["name"].strip() or f"{obj.name}.copy"
    for coll in obj.users_collection:
        coll.objects.link(new)
    if a["mirror"] != "none":
        axis = {"left_right": 0, "front_back": 1, "up_down": 2}[a["mirror"]]
        if a["reference"] is not None:
            rlo, rhi = _hierarchy_bbox(a["reference"])
            c = (rlo + rhi) / 2
        else:
            c = Vector((0, 0, 0))
        n = Vector((0, 0, 0))
        n[axis] = 1.0
        refl = Matrix.Scale(-1.0, 4, n)
        world = Matrix.Translation(c) @ refl @ Matrix.Translation(-c)
        # reflect in world, then reflect locally so the copy keeps positive scale
        new.matrix_world = world @ obj.matrix_world @ refl
    if any(a["offset"]):
        new.matrix_world.translation += Vector(a["offset"])
    _select_only(new)
    side = "" if a["mirror"] == "none" else f", mirrored {a['mirror'].replace('_', '/')}"
    return f"Copied '{obj.name}' to '{new.name}'{side}", new


# --- MODELING: assembly ------------------------------------------------------------


@tool("parent_object", "modeling", "assembly",
      "Make one object the child of another so it follows it when moved, keeping where it "
      "is now.",
      params={
          "object": P_obj("child object (the one that follows)"),
          "parent": P_obj("parent object (the one that leads)"),
      })
def t_parent(a, st):
    child, parent = a["object"], a["parent"]
    if child == parent:
        raise ToolError("An object can't be its own parent")
    p = parent
    while p is not None:
        if p == child:
            raise ToolError(f"'{parent.name}' is already under '{child.name}'")
        p = p.parent
    _view_layer().update()
    mw = child.matrix_world.copy()
    child.parent = parent
    child.matrix_world = mw
    return f"'{child.name}' now follows '{parent.name}'", child


@tool("join_objects", "modeling", "assembly",
      "Merge one mesh object into another so they become a single object.",
      params={
          "object": P_obj("object that gets merged in (it stops existing on its own)"),
          "target": P_obj("object that remains and receives the geometry"),
      }, destructive="merge or join objects together into one object")
def t_join(a, st):
    src, dst = a["object"], a["target"]
    if src == dst:
        raise ToolError("Choose two different objects to join")
    for o in (src, dst):
        _require_mesh(o)
    name = src.name
    _select_only(src, dst, active=dst)
    with _override(active=dst, selected=[src, dst]):
        bpy.ops.object.join()
    return f"Joined '{name}' into '{dst.name}'", dst


BOOLEAN_FACE_LIMIT = 150_000   # combined evaluated faces; above this a live cut can freeze
EXACT_FACE_LIMIT = 20_000      # the precise solver is only used on small open meshes
_HEAVY_MODIFIERS = {'SUBSURF', 'MULTIRES', 'BEVEL'}


def _evaluated_mesh_info(obj):
    """(face count, is closed/manifold) of the object as it currently displays."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        faces = len(me.polygons)
        closed = True
        if faces and faces <= BOOLEAN_FACE_LIMIT:
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                closed = all(e.is_manifold for e in bm.edges) and \
                    not any(e.is_boundary for e in bm.edges)
            finally:
                bm.free()
        return faces, closed
    finally:
        ev.to_mesh_clear()


def _boolean_cutter_check(obj_name, cutter_name, hide):
    """Main thread: a cutter with its own material looks like a real part of a model (a
    donut's sprinkles), not a throwaway shape; hiding it is then probably not what is meant."""
    c = _find_object(cutter_name)
    if not hide or c is None or c.type != 'MESH':
        return []
    if any(sl.material is not None for sl in c.material_slots):
        return [f"'{c.name}' has its own material, so it looks like a real part, but the cut "
                "shows it as a wireframe and leaves it out of renders. If it should stay "
                "visible (sprinkles sitting in grooves, a peg in its hole), pressing it in is "
                "the better step: this step waits for your approval"]
    return []


def _prepare_boolean(cfg, request, step, args, usage, report):
    return args, _call_on_main(_boolean_cutter_check, args.get("object", ""),
                               args.get("cutter", ""), bool(args.get("hide_cutter", True)))


@tool("boolean_cut", "modeling", "modifiers",
      "Cut the shape of one object out of another (Boolean difference): holes, windows, "
      "wheel arches — sharp-edged, and the cutter is usually just a shape that is hidden. The "
      "cutter stays editable. For soft dents or grooves where one object rests in another, "
      "use pressing in instead.",
      params={
          "object": P_obj("object to cut into"),
          "cutter": P_obj("object whose shape is removed"),
          "hide_cutter": P_bool("true when the cutter is only a shape for the hole (shown as "
                                "a wireframe, left out of renders); false when it is a real "
                                "part that stays visible", True),
      }, prepare=_prepare_boolean)
def t_boolean(a, st):
    obj, cutter = a["object"], a["cutter"]
    if obj == cutter:
        raise ToolError("An object can't cut itself")
    _require_mesh(obj)
    _require_mesh(cutter)
    # The cut is recalculated live on every change, so size it before adding it. Measure the
    # object WITHOUT its smoothing modifiers, because the cut is inserted before them.
    heavy = [m for m in obj.modifiers if m.type in _HEAVY_MODIFIERS and m.show_viewport]
    for m in heavy:
        m.show_viewport = False
    try:
        obj_faces, obj_closed = _evaluated_mesh_info(obj)
    finally:
        for m in heavy:
            m.show_viewport = True
    cut_faces, cut_closed = _evaluated_mesh_info(cutter)
    total = obj_faces + cut_faces
    if total > BOOLEAN_FACE_LIMIT:
        raise ToolError(f"Refused: the cut would work on {total:,} faces (limit "
                        f"{BOOLEAN_FACE_LIMIT:,}) and could freeze Blender. Lower the "
                        f"subdivision of '{obj.name}' or '{cutter.name}' first")
    if obj_closed and cut_closed:
        solver, why = 'MANIFOLD', "fast solver, both meshes are closed"
    elif total <= EXACT_FACE_LIMIT:
        solver, why = 'EXACT', "precise solver, small open mesh"
    else:
        solver, why = 'FLOAT', "fast solver; the mesh is open, so check the result"
    m = obj.modifiers.new("Cut", 'BOOLEAN')
    m.operation = 'DIFFERENCE'
    m.object = cutter
    try:
        m.solver = solver
    except TypeError:
        solver, why = m.solver, "default solver"
    m.show_in_editmode = False
    # Cut first, smooth after: cheaper, and the smoothing then rounds the cut's edges.
    first_heavy = next((i for i, x in enumerate(obj.modifiers)
                        if x.type in _HEAVY_MODIFIERS and x != m), None)
    if first_heavy is not None:
        obj.modifiers.move(len(obj.modifiers) - 1, first_heavy)
    if a["hide_cutter"]:
        cutter.display_type = 'WIRE'
        cutter.hide_render = True
    order = " (placed before smoothing)" if first_heavy is not None else ""
    return (f"'{cutter.name}' cuts into '{obj.name}' — {solver.lower()} solver ({why}), "
            f"{total:,} faces{order}"), obj


# --- MODELING: pressing one object softly into another ------------------------------------
# Sprinkles settled into icing, pebbles pressed into sand, a ball resting in a cushion: soft
# dents in the surface wherever the other object touches or nearly touches it. Done with a
# Geometry Nodes modifier on the surface (Depth, Softness, Detail stay editable inputs), and
# each piece of the pressing object lowered into its dent once, as plain mesh edits, so the
# two objects never depend on each other's result (that would be a dependency cycle).
PRESS_FACE_LIMIT = 2_000_000
PRESS_GROUP = "V12 Press In"
# 2 (0.20.1): Depth and Softness are scene metres, converted inside the group to the surface's
# own units. Version 1 used them as the surface's own units, so a model under a scaled root
# (an import scaled 17x) got dents 17x too deep and too wide.
PRESS_GROUP_VERSION = 2
# The soft edge reaches this share of a piece's thickness beyond it (0.20.0: all of it, which
# made each dent about three times as wide as its sprinkle).
PRESS_SOFT_SHARE = 0.3


def _is_press_group(ng):
    return ng is not None and (ng.get("v12_press") or 0) >= 1


def _press_group():
    ng = next((g for g in bpy.data.node_groups
               if g.get("v12_press") == PRESS_GROUP_VERSION), None)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(PRESS_GROUP, "GeometryNodeTree")
    ng["v12_press"] = PRESS_GROUP_VERSION
    try:
        ng.is_modifier = True
    except AttributeError:
        pass
    it = ng.interface
    it.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    it.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    s = it.new_socket("Presser", in_out='INPUT', socket_type='NodeSocketObject')
    s.description = "The object pressed into this surface"
    s = it.new_socket("Depth", in_out='INPUT', socket_type='NodeSocketFloat')
    s.subtype, s.default_value, s.min_value = 'DISTANCE', 0.005, 0.0
    s.description = "How deep the dents are"
    s = it.new_socket("Softness", in_out='INPUT', socket_type='NodeSocketFloat')
    s.subtype, s.default_value, s.min_value = 'DISTANCE', 0.01, 0.0
    s.description = "How far the dents' soft edges reach beyond the pressing object"
    s = it.new_socket("Detail", in_out='INPUT', socket_type='NodeSocketInt')
    s.default_value, s.min_value, s.max_value = 2, 0, 6
    s.description = "Smooth subdivision levels of the surface, so small dents have the points " \
                    "to show (each level makes four times the faces)"
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    sub = N("GeometryNodeSubdivisionSurface")
    info = N("GeometryNodeObjectInfo")
    info.transform_space = 'RELATIVE'
    real = N("GeometryNodeRealizeInstances")
    prox = N("GeometryNodeProximity")
    prox.target_element = 'FACES'
    # a point INSIDE the pressing object counts as touching it (distance 0): otherwise the
    # floor of a groove is shallower in its middle, where the nearest side is farther away
    side = N("GeometryNodeSampleNearestSurface")
    try:
        side.data_type = 'FLOAT_VECTOR'
    except (AttributeError, TypeError):
        pass
    side_n = N("GeometryNodeInputNormal")
    pos = N("GeometryNodeInputPosition")
    away = N("ShaderNodeVectorMath")
    away.operation = 'SUBTRACT'
    signed = N("ShaderNodeVectorMath")
    signed.operation = 'DOT_PRODUCT'
    behind = N("ShaderNodeMath")      # the point is behind the side it is nearest to...
    behind.operation = 'LESS_THAN'
    behind.inputs[1].default_value = -1e-7
    close = N("ShaderNodeMath")       # ...and close to it: a point inside a piece can't be
    close.operation = 'LESS_THAN'     # farther from its side than the soft edge reaches
    inside = N("ShaderNodeMath")      # (pieces that overlap each other confuse the first test
    inside.operation = 'MULTIPLY'     # alone, far from either)
    outside = N("ShaderNodeMath")
    outside.operation = 'SUBTRACT'
    outside.inputs[0].default_value = 1.0
    eff = N("ShaderNodeMath")
    eff.operation = 'MULTIPLY'
    fall = N("ShaderNodeMapRange")
    fall.interpolation_type, fall.clamp = 'SMOOTHSTEP', True
    fall.inputs["From Min"].default_value = 0.0
    fall.inputs["To Min"].default_value = 1.0
    fall.inputs["To Max"].default_value = 0.0
    deep = N("ShaderNodeMath")
    deep.operation = 'MULTIPLY'
    inward = N("ShaderNodeMath")
    inward.operation = 'MULTIPLY'
    inward.inputs[1].default_value = -1.0
    normal = N("GeometryNodeInputNormal")
    scale = N("ShaderNodeVectorMath")
    scale.operation = 'SCALE'
    setp = N("GeometryNodeSetPosition")
    # Distances below are measured in the surface's own units (the pressing object comes in
    # relative to it); Depth and Softness are scene metres. Convert with the surface's scale in
    # the scene, parents included (uneven scales: their average).
    me_obj = N("GeometryNodeSelfObject")
    me_info = N("GeometryNodeObjectInfo")
    me_info.transform_space = 'ORIGINAL'
    me_abs = N("ShaderNodeVectorMath")
    me_abs.operation = 'ABSOLUTE'
    me_avg = N("ShaderNodeVectorMath")
    me_avg.operation = 'DOT_PRODUCT'
    me_avg.inputs[1].default_value = (1 / 3, 1 / 3, 1 / 3)
    depth_own = N("ShaderNodeMath")
    depth_own.operation = 'DIVIDE'
    soft_own = N("ShaderNodeMath")
    soft_own.operation = 'DIVIDE'
    L(me_obj.outputs[0], me_info.inputs["Object"])
    L(me_info.outputs["Scale"], me_abs.inputs[0])
    L(me_abs.outputs["Vector"], me_avg.inputs[0])
    L(gi.outputs["Depth"], depth_own.inputs[0])
    L(me_avg.outputs["Value"], depth_own.inputs[1])
    L(gi.outputs["Softness"], soft_own.inputs[0])
    L(me_avg.outputs["Value"], soft_own.inputs[1])
    L(gi.outputs["Geometry"], sub.inputs[0])
    L(gi.outputs["Detail"], sub.inputs["Level"])
    L(gi.outputs["Presser"], info.inputs["Object"])
    L(info.outputs["Geometry"], real.inputs[0])
    L(real.outputs[0], prox.inputs[0])
    vec_in = next((i for i in side.inputs if i.name == "Value" and i.type == 'VECTOR'), None)
    vec_out = next((o for o in side.outputs if o.type == 'VECTOR'), None)
    if vec_in is not None and vec_out is not None:
        L(real.outputs[0], side.inputs[0])
        L(side_n.outputs["Normal"], vec_in)
        # the side's direction AT the nearest point the distance came from, so a point about
        # as far from two pieces can't take one's distance and the other's direction
        L(prox.outputs["Position"], side.inputs["Sample Position"])
        L(pos.outputs["Position"], away.inputs[0])
        L(prox.outputs["Position"], away.inputs[1])
        L(away.outputs["Vector"], signed.inputs[0])
        L(vec_out, signed.inputs[1])
        L(signed.outputs["Value"], behind.inputs[0])
        L(prox.outputs["Distance"], close.inputs[0])
        L(soft_own.outputs[0], close.inputs[1])
        L(behind.outputs[0], inside.inputs[0])
        L(close.outputs[0], inside.inputs[1])
        L(inside.outputs[0], outside.inputs[1])
        L(outside.outputs[0], eff.inputs[0])
        L(prox.outputs["Distance"], eff.inputs[1])
        L(eff.outputs[0], fall.inputs["Value"])
    else:   # a Blender whose sampling node can't give a vector: plain distance
        for n in (side, side_n, pos, away, signed, behind, close, inside, outside, eff):
            ng.nodes.remove(n)
        side = side_n = pos = away = signed = behind = close = inside = outside = eff = None
        L(prox.outputs["Distance"], fall.inputs["Value"])
    L(soft_own.outputs[0], fall.inputs["From Max"])
    L(fall.outputs["Result"], deep.inputs[0])
    L(depth_own.outputs[0], deep.inputs[1])
    L(deep.outputs[0], inward.inputs[0])
    L(normal.outputs["Normal"], scale.inputs["Vector"])
    L(inward.outputs[0], scale.inputs["Scale"])
    L(sub.outputs[0], setp.inputs["Geometry"])
    L(scale.outputs["Vector"], setp.inputs["Offset"])
    L(setp.outputs["Geometry"], go.inputs["Geometry"])
    for i, n in enumerate(n for n in (gi, sub, info, real, prox, side, side_n, pos, away,
                                      signed, behind, close, inside, outside, eff, fall, deep,
                                      inward, normal, scale, setp, go) if n is not None):
        n.location = (220 * i, 0)
    for i, n in enumerate((me_obj, me_info, me_abs, me_avg, depth_own, soft_own)):
        n.location = (220 * i, -420)
    return ng


def _press_input_ids(ng):
    return {it.name: it.identifier for it in ng.interface.items_tree
            if getattr(it, "item_type", "") == 'SOCKET' and it.in_out == 'INPUT'}


def _world_coords(o, me=None):
    import numpy as np
    me = me or o.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(o.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def _press_earlier(obj, presser):
    """V12 press-ins already on `obj` by this same presser: running the step again replaces
    them instead of stacking a second set of dents (and lowering the pieces twice)."""
    out = []
    for m in obj.modifiers:
        if m.type != 'NODES' or not _is_press_group(m.node_group):
            continue
        try:
            if _gn_get(m, _press_input_ids(m.node_group)["Presser"]) == presser:
                out.append(m)
        except Exception:
            pass
    return out


def _press_sunk(obj, mod):
    """How far an earlier press-in lowered the pieces. Recorded on the surface object from
    0.20.1; before that (0.20.0) the pieces were lowered by exactly the Depth it was given."""
    rec = obj.get("v12_press_sunk")
    if rec is not None and mod.name in rec.keys():
        return float(rec[mod.name]), True
    try:
        return float(_gn_get(mod, _press_input_ids(mod.node_group)["Depth"])), False
    except Exception:
        return 0.0, False


def _press_record(obj, mod_name, sunk):
    rec = obj.get("v12_press_sunk")
    if rec is None:
        obj["v12_press_sunk"] = {}
        rec = obj["v12_press_sunk"]
    rec[mod_name] = float(sunk)


def _press_forget(obj, mod_name):
    rec = obj.get("v12_press_sunk")
    if rec is not None and mod_name in rec.keys():
        del rec[mod_name]


def _press_move_pieces(obj, presser, pieces, amount, reach, outward):
    """Move each piece of `presser` that rests on `obj` by `amount` along the surface's normal
    where it is nearest: inward to lower it into its dent, outward to lift it back out.
    The surface as it is evaluated now. -> how many pieces moved."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(obj, dg)
    mw, mw_inv = obj.matrix_world, obj.matrix_world.inverted()
    nmat = mw_inv.transposed().to_3x3()
    world = _world_coords(presser)
    local = np.empty(len(presser.data.vertices) * 3)
    presser.data.vertices.foreach_get("co", local)
    local = local.reshape(-1, 3)
    to_local = np.array(presser.matrix_world.inverted().to_3x3())
    sign = 1.0 if outward else -1.0
    moved = 0
    for vs in pieces:
        c = world[vs].mean(axis=0)
        loc, n, _, _ = tree.find_nearest(mw_inv @ Vector(c))
        if loc is None:
            continue
        if ((mw @ loc) - Vector(c)).length > reach + float(np.ptp(world[vs], axis=0).max()) / 2:
            continue   # not resting on this surface
        nw = (nmat @ n).normalized()
        local[vs] += to_local @ (sign * np.array(nw) * amount)
        moved += 1
    presser.data.vertices.foreach_set("co", local.ravel())
    presser.data.update()
    return moved


def _press_measure(obj, presser, replacing=()):
    """Main thread. Sizes that decide the automatic depth, softness and detail:
    thickness of the presser's pieces (median of each piece's smallest side), the surface's
    median edge length and face count, and the room beneath it, with every earlier press-in
    turned off. Earlier press-ins in `replacing` don't count towards the detail already
    added (they are about to be removed)."""
    import numpy as np
    pieces = _loose_pieces(presser) or [list(range(len(presser.data.polygons)))]
    world = _world_coords(presser)
    me = presser.data
    polys_v = [p.vertices for p in me.polygons]
    piece_verts, thick = [], []
    for faces in pieces:
        vs = np.unique(np.fromiter((v for f in faces for v in polys_v[f]), dtype=np.int64))
        if not len(vs):
            continue
        piece_verts.append(vs)
        pts = world[vs] - world[vs].mean(axis=0)
        if len(vs) < 4:
            thick.append(float(np.ptp(pts, axis=0).max()))
            continue
        # the piece's own axes, so a sprinkle lying at an angle is as thick as it really is
        _, axes = np.linalg.eigh(pts.T @ pts)
        thick.append(float(np.ptp(pts @ axes, axis=0).min()))
    t = float(np.median(thick)) if thick else 0.0
    if t <= 1e-6:   # flat pieces (decals, planes): go by their size instead
        sizes = [float(np.ptp(world[vs], axis=0).max()) for vs in piece_verts]
        t = 0.2 * float(np.median(sizes)) if sizes else 0.01
    off = [m for m in obj.modifiers if m.type == 'NODES' and _is_press_group(m.node_group)
           and m.show_viewport]
    prior = 0   # the detail earlier press-ins already add: the levels of each one multiply
    for m in off:
        if m not in replacing:
            try:
                prior += int(_gn_get(m, _press_input_ids(m.node_group)["Detail"]))
            except Exception:
                pass
        m.show_viewport = False
    try:
        _view_layer().update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        mesh = ev.to_mesh()
        try:
            faces = len(mesh.polygons)
            co = _world_coords(obj, mesh)
            ed = np.empty(len(mesh.edges) * 2, dtype=np.int64)
            mesh.edges.foreach_get("vertices", ed)
            ed = ed.reshape(-1, 2)
            edge = float(np.median(np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1))) \
                if len(ed) else 0.0
        finally:
            ev.to_mesh_clear()
        # the room beneath the surface as it was before any dent (0.20.0 measured it with
        # earlier dents on, which made a second press-in's room look smaller than it is)
        gap, under = _press_room(obj, presser, piece_verts, world, t)
    finally:
        for m in off:
            m.show_viewport = True
        _view_layer().update()
    return {"pieces": piece_verts, "thickness": t, "faces": faces, "edge": edge,
            "prior": prior, "gap": gap, "under": under}


def _press_room(obj, presser, piece_verts, world, t):
    """How far the surface can go in before it reaches what is beneath it: another object
    (the donut under its icing) or its own other side (a thick shell). Measured straight in
    from the surface under each piece; the 10th percentile, so few dents can go through.
    -> (gap in meters or None when nothing is beneath within reach, the name of what is)."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    mine = BVHTree.FromObject(obj, dg)
    mw, mw_inv = obj.matrix_world, obj.matrix_world.inverted()
    nmat = mw_inv.transposed().to_3x3()
    lo, hi = _hierarchy_bbox(obj)
    others = []
    for o in bpy.context.view_layer.objects:
        if o in (obj, presser) or o.type != 'MESH' or not o.visible_get():
            continue
        olo, ohi = _hierarchy_bbox(o)
        if all(olo[i] <= hi[i] and ohi[i] >= lo[i] for i in range(3)):
            others.append((o, BVHTree.FromObject(o, dg), o.matrix_world.inverted()))
    reach = max(10 * t, 1e-4)
    hits, names = [], {}
    step = max(1, len(piece_verts) // 400)
    for vs in piece_verts[::step]:
        c = world[vs].mean(axis=0)
        loc, n, _, _ = mine.find_nearest(mw_inv @ Vector(c))
        if loc is None:
            continue
        p = mw @ loc
        nw = (nmat @ n).normalized()
        start = p - nw * (1e-4 * max(1.0, reach))
        best, who = None, None
        hit = mine.ray_cast(mw_inv @ start, (mw_inv.to_3x3() @ -nw).normalized(), reach)
        if hit[0] is not None:
            best, who = ((mw @ hit[0]) - p).length, obj.name
        for o, tree, inv in others:
            h = tree.ray_cast(inv @ start, (inv.to_3x3() @ -nw).normalized(), reach)
            if h[0] is not None:
                d = ((o.matrix_world @ h[0]) - p).length
                if best is None or d < best:
                    best, who = d, o.name
        if best is not None:
            hits.append(best)
            names[who] = names.get(who, 0) + 1
    if len(hits) < max(3, len(piece_verts[::step]) // 4):
        return None, ""
    return float(np.percentile(hits, 10)), max(names, key=names.get)


def _press_settings(meas, depth=0.0, softness=0.0):
    """Automatic values: dents 40% of a piece's thickness deep, soft edges reaching
    PRESS_SOFT_SHARE of its thickness beyond it, and enough smooth subdivision that a piece
    spans four of the surface's edges and its soft edge two (fewer makes a groove's outline
    jagged) — within PRESS_FACE_LIMIT faces."""
    t = meas["thickness"]
    gap = meas.get("gap")
    notes = []
    if not depth:
        depth = 0.4 * t
        if gap is not None and depth > 0.6 * gap:   # leave room above what is beneath
            depth = 0.6 * gap
            notes.append(f"dents kept to {depth * _scene_unit() * 1000:.3g} mm so they don't reach "
                         f"'{meas.get('under', '')}' beneath ({gap * _scene_unit() * 1000:.3g} mm in)")
    elif gap is not None and depth > 0.8 * gap:
        notes.append(f"dents {depth * _scene_unit() * 1000:.3g} mm deep reach '{meas.get('under', '')}' beneath "
                     f"({gap * _scene_unit() * 1000:.3g} mm in), so it may show through")
    softness = softness or PRESS_SOFT_SHARE * t
    want_edge = max(1e-6, min(t / 4, softness / 2))
    prior = meas.get("prior", 0)   # an earlier press-in on this surface already subdivides
    level = 0
    while level < 6 and meas["edge"] / (2 ** (prior + level)) > want_edge:
        level += 1
    while level and meas["faces"] * 4 ** (prior + level) > PRESS_FACE_LIMIT:
        level -= 1
    got = meas["edge"] / (2 ** (prior + level))
    if got > 1.5 * want_edge:   # a little short of the aim doesn't show; this much does
        notes.append(f"the surface can't be made fine enough for these dents within "
                     f"{PRESS_FACE_LIMIT:,} faces (its edges {got * _scene_unit() * 1000:.3g} mm, against "
                     f"{want_edge * _scene_unit() * 1000:.3g} mm wanted), so they will look coarse")
    return depth, softness, level, notes


def _press_check(obj_name, presser_name, depth, softness):
    """Main thread, while planning: what pressing in will do, in numbers."""
    o, pr = _find_object(obj_name), _find_object(presser_name)
    if o is None or pr is None:
        return []
    u = _scene_unit()           # the planner's metres, in this scene's units (as run_step does)
    depth, softness = (depth or 0.0) / u, (softness or 0.0) / u
    if o.type != 'MESH' or pr.type != 'MESH':
        return []
    earlier = _press_earlier(o, pr)
    meas = _press_measure(o, pr, replacing=earlier)
    d, s, level, notes = _press_settings(meas, depth, softness)
    total = meas["faces"] * 4 ** (meas["prior"] + level)
    out = [f"{len(meas['pieces'])} piece(s) of '{pr.name}', about {meas['thickness'] * 1000:.3g} "
           f"mm thick: dents {d * _scene_unit() * 1000:.3g} mm deep with soft edges {s * _scene_unit() * 1000:.3g} mm wide; "
           f"'{o.name}' smoothly subdivided {level}x more ({total:,} faces)"]
    for m in earlier:
        sunk, recorded = _press_sunk(o, m)
        if recorded:
            out.append(f"replaces the earlier press-in '{m.name}' by '{pr.name}': its dents are "
                       f"removed and the pieces lifted back {sunk * _scene_unit() * 1000:.3g} mm first")
        else:
            out.append(f"replaces the earlier press-in '{m.name}' by '{pr.name}' (made by V12 "
                       f"0.20.0, which got the dents' size wrong on scaled models): its dents are "
                       f"removed and the pieces lifted back by its Depth, {sunk * _scene_unit() * 1000:.3g} mm, "
                       "before pressing in again. Unsure if that Depth was edited by hand since: "
                       "waits for your approval (Ctrl+Z on that earlier run is the exact undo)")
    sc = o.matrix_world.to_scale()
    if max(abs(x) for x in sc) > 1.02 * min(abs(x) for x in sc):
        out.append(f"'{o.name}' is scaled unevenly in the scene ({sc.x:.3g}, {sc.y:.3g}, "
                   f"{sc.z:.3g}): the dents' sizes are only approximate")
    for m in o.modifiers:
        if m.type == 'BOOLEAN' and getattr(m, "object", None) == pr:
            out.append(f"'{o.name}' still has the boolean cut '{m.name}' by '{pr.name}': remove "
                       "it if the grooves should be soft (this step leaves it)")
    if pr.display_type in ('WIRE', 'BOUNDS') or pr.hide_render:
        out.append(f"'{pr.name}' is shown as a wireframe or left out of renders (an earlier "
                   "cut does that): it will be shown normally again")
    return out + notes


def _prepare_press(cfg, request, step, args, usage, report):
    return args, _call_on_main(_press_check, args.get("object", ""), args.get("presser", ""),
                               float(args.get("depth") or 0.0),
                               float(args.get("softness") or 0.0))


@tool("press_into", "modeling", "modifiers",
      "Press one object softly into another's surface: soft dents or grooves wherever it "
      "touches or nearly touches it, and each of its pieces lowered into its dent — "
      "sprinkles settled into icing or glaze, pebbles pressed into sand, a ball resting in a "
      "cushion, studs sunk into leather. Both objects stay visible. The dents are an "
      "editable Geometry Nodes modifier (depth, softness, detail). Not a hole: for that, a "
      "boolean cut.",
      params={
          "object": P_obj("the soft surface that gets the dents (icing, glaze, sand, cushion)"),
          "presser": P_obj("the object pressed into it (sprinkles, pebbles, a ball)"),
          "depth": P_num("how deep the dents are, in meters (0 = automatic: 40% of the "
                         "thickness of the presser's pieces)", 0.0, 0.0, 10.0),
          "softness": P_num("how far the dents' soft edges reach beyond the presser, in "
                            "meters (0 = automatic)", 0.0, 0.0, 10.0),
          "sink": P_bool("also lower each piece of the presser into its dent so it rests in "
                         "it", True),
      }, prepare=_prepare_press)
def t_press_into(a, st):
    import numpy as np
    from mathutils.bvhtree import BVHTree
    obj, pr = a["object"], a["presser"]
    if obj == pr:
        raise ToolError("An object can't be pressed into itself")
    _require_mesh(obj)
    _require_mesh(pr)
    can_move = pr.data.users == 1 and pr.data.shape_keys is None
    notes = []
    # 0. an earlier press-in by the same presser is replaced, not stacked: its dents go and
    #    its pieces are lifted back out first, so they aren't lowered twice
    earlier = _press_earlier(obj, pr)
    if earlier:
        lift = 0.0
        names = []
        for m in earlier:
            sunk_m, _ = _press_sunk(obj, m)
            lift += sunk_m
            names.append(m.name)
            # flat again but still subdivided: the very surface the pieces were lowered along,
            # so lifting them retraces the same normals
            try:
                _gn_set(m, _press_input_ids(m.node_group)["Depth"], 0.0)
            except Exception:
                pass
        _view_layer().update()
        back = 0
        if lift > 0 and can_move:
            pre = _press_measure(obj, pr)
            back = _press_move_pieces(obj, pr, pre["pieces"], lift,
                                      2 * pre["thickness"] + lift, outward=True)
        for m in earlier:
            _press_forget(obj, m.name)
            obj.modifiers.remove(m)
        _view_layer().update()
        notes.append(f"replaced the earlier press-in {', '.join(repr(n) for n in names)}"
                     + (f": {back} pieces lifted back {lift * _scene_unit() * 1000:.3g} mm first" if back else ""))
    meas = _press_measure(obj, pr)
    depth, soft, level, more = _press_settings(meas, a["depth"], a["softness"])
    notes += more
    total = meas["faces"] * 4 ** (meas["prior"] + level)
    if total > PRESS_FACE_LIMIT:
        raise ToolError(f"Refused: '{obj.name}' already has {meas['faces']:,} faces; pressing "
                        f"in needs it under {PRESS_FACE_LIMIT:,}")
    # 1. the modifier, still flat (Depth 0): the surface as it will be once subdivided
    ng = _press_group()
    mod = obj.modifiers.new("Press In", 'NODES')
    mod.node_group = ng
    ids = _press_input_ids(ng)
    _gn_set(mod, ids["Presser"], pr)
    _gn_set(mod, ids["Depth"], 0.0)
    _gn_set(mod, ids["Softness"], float(soft))
    _gn_set(mod, ids["Detail"], int(level))
    _view_layer().update()
    world = _world_coords(pr)
    if not a["depth"]:
        # smooth subdivision draws a coarse surface in a little: measure the room again on
        # the subdivided surface, so the dents can't go through what is beneath
        gap, under = _press_room(obj, pr, meas["pieces"], world, meas["thickness"])
        if gap is not None and depth > 0.6 * gap:
            depth = 0.6 * gap
            notes = [n for n in notes if not n.startswith("dents kept to")]
            notes.append(f"dents kept to {depth * _scene_unit() * 1000:.3g} mm so they don't reach '{under}' "
                         f"beneath ({gap * _scene_unit() * 1000:.3g} mm in)")
    # 2. lower each piece into the surface, along the surface's normal where it is nearest
    sunk = 0
    if a["sink"]:
        if pr.data.users > 1:
            notes.append(f"pieces not lowered: '{pr.name}' shares its mesh with other objects")
        elif pr.data.shape_keys is not None:
            notes.append(f"pieces not lowered: '{pr.name}' has shape keys")
        else:
            sunk = _press_move_pieces(obj, pr, meas["pieces"], depth,
                                      2 * meas["thickness"] + soft, outward=False)
    # remembered, so running the step again can lift them back out before pressing anew
    _press_record(obj, mod.name, depth if sunk else 0.0)
    # 3. the dents
    _gn_set(mod, ids["Depth"], float(depth))
    shown = ""
    if pr.display_type in ('WIRE', 'BOUNDS') or pr.hide_render:
        pr.display_type, pr.hide_render = 'TEXTURED', False
        shown = f"; '{pr.name}' shown normally again"
    _view_layer().update()
    left = [m.name for m in obj.modifiers if m.type == 'BOOLEAN' and
            getattr(m, "object", None) == pr]
    if left:
        notes.append(f"the boolean cut '{left[0]}' by '{pr.name}' is still on '{obj.name}'")
    msg = (f"'{pr.name}' pressed into '{obj.name}': dents {depth * _scene_unit() * 1000:.3g} mm deep, soft "
           f"edges {soft * _scene_unit() * 1000:.3g} mm, detail {level} ({total:,} faces)"
           + (f"; {sunk} of {len(meas['pieces'])} pieces lowered into them" if a["sink"] else "")
           + shown + ". Depth, Softness and Detail are on its 'Press In' modifier")
    return msg + (f" ({'; '.join(notes)})" if notes else ""), obj
