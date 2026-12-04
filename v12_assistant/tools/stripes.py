"""add_stripes: racing stripes, a centre stripe or a band painted into the
existing material, only on the outside of the body.
"""

import bpy
from mathutils import Matrix, Vector

from ..core.errors import ToolError
from ..core.params import P_choice, P_color, P_num, P_obj
from ..core.blender import _hierarchy_bbox, _rig_info, _scene, _vehicle_rig
from ..core.registry import tool
from ..core.describe import _color_name, _STRIPE_TAG, _top_level
from ..parts.skin import SKIN_END, SKIN_SIDE, _skin_survey, SKIN_TOP
from .paint import (
    _build_stripes, _drop_outside_marks, _mark_outside, _remember_materials, _remove_stripes,
    _see_through, STRIPE_LAYOUTS,
)


def _paintable(m):
    """Has a Principled BSDF and isn't see-through (glass is never striped)."""
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) \
        if m is not None and m.node_tree else None
    return b is not None and not _see_through(m)


def _paint_rgb(m):
    """The plain paint colour of a material, looking under any V12 stripes; None if its colour
    comes from a texture or other nodes."""
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    sock = b.inputs["Base Color"]
    if sock.is_linked and sock.links[0].from_node.name == f"{_STRIPE_TAG} Mix":
        sock = next(x for x in sock.links[0].from_node.inputs if x.identifier == "A_Color")
    return None if sock.is_linked else tuple(sock.default_value[:3])


def _stripe_scope(obj):
    """(top object or rig, every mesh of it, the meshes that may be painted)."""
    try:
        top = _vehicle_rig(obj)
    except ToolError:
        top = _top_level(obj)
    meshes = [o for o in [top, *top.children_recursive] if o.type == 'MESH' and
              not o.get("v12_base_piece") and len(o.data.polygons)]
    return top, meshes, ([obj] if obj.type == 'MESH' else meshes)


def _paint_target(obj):
    """(meshes of the whole object/vehicle, top object or rig, the paint material) by sheer
    area. Only the fallback now: stripes choose their paint from the outer skin."""
    top, meshes, pool = _stripe_scope(obj)
    area = {}
    for o in pool:
        me = o.data
        sx, sy, sz = o.matrix_world.to_scale()
        k = abs(sx * sy * sz) ** (2 / 3)
        for poly in me.polygons:
            if poly.material_index < len(me.materials):
                m = me.materials[poly.material_index]
                if m is not None:
                    area[m] = area.get(m, 0.0) + poly.area * k
    ranked = sorted((m for m in area if _paintable(m)), key=lambda m: -area[m])
    if not ranked:
        raise ToolError(f"'{obj.name}' has no paint material to put stripes on; give it a "
                        "color first")
    return meshes, top, ranked[0]


def _stripe_paints(pool, survey, frame, lay, half):
    """Which materials the stripes belong on: whatever covers the OUTSIDE of the object where
    the stripes will run (seen from above or from the ends; from the sides for a band).
    Returns ([materials, the main one first], {material: striped area}, (zmin, zmax, length)).

    This replaces 'the material covering the most surface', which on a detailed model is the
    chassis and interior, not the paint."""
    inv = frame.matrix_world.inverted_safe()
    want = SKIN_TOP | (SKIN_SIDE if lay == "band" else SKIN_END)
    ax, run = (1, 0) if lay == "band" else (0, 1)   # across the stripes / along them
    score, span = {}, {}
    for o in pool:
        d = survey.get(o.name)
        if d is None:
            continue
        mats = o.data.materials
        ok = [m is not None and _paintable(m) for m in mats]
        local = inv @ o.matrix_world
        pts = None
        for p, f, area, c in zip(o.data.polygons, d["flags"], d["area"], d["center"]):
            if not f & want or p.material_index >= len(mats) or not ok[p.material_index]:
                continue
            if pts is None:  # this mesh's vertices in the stripes' own space, once
                pts = [local @ v.co for v in o.data.vertices]
            # How much of the face lies under the stripes: by its extent across them, not
            # by its centre (a low-poly hood is one face much wider than a stripe).
            across = [pts[i][ax] for i in p.vertices]
            a0, a1 = min(across), max(across)
            cover = min(a1, half) - max(a0, -half)
            if cover <= 0:
                continue
            m = mats[p.material_index]
            score[m] = score.get(m, 0.0) + area * (cover / (a1 - a0) if a1 - a0 > 1e-9 else 1.0)
            along = [pts[i][run] for i in p.vertices]
            sp = span.setdefault(m, [c.z, c.z, min(along), max(along)])
            sp[0], sp[1] = min(sp[0], c.z), max(sp[1], c.z)
            sp[2], sp[3] = min(sp[2], *along), max(sp[3], *along)
    if not score:
        return [], {}, None
    best = max(score, key=score.get)
    mine = [m for m in score if m.get("v12_made") and score[m] >= 0.25 * score[best]]
    if mine:  # the paint V12 itself just put on (the step before 'add a stripe')
        best = max(mine, key=score.get)
    rgb = _paint_rgb(best)
    chosen = [best]
    for m in sorted(score, key=score.get, reverse=True):
        other = _paint_rgb(m) if m is not best else None
        if m is not best and score[m] >= 0.1 * score[best] and rgb and other and \
                sum((x - y) ** 2 for x, y in zip(rgb, other)) ** 0.5 < 0.12:
            chosen.append(m)  # the same paint under another name (hood and roof, say)
    sp = [span[m] for m in chosen]
    return chosen, score, (min(x[0] for x in sp), max(x[1] for x in sp),
                           max(x[3] for x in sp) - min(x[2] for x in sp))


def _stripe_frame(top, meshes, name):
    """An empty on the object's centre line, local Y along its length, Z up: the stripes'
    coordinate system. Moving / rotating / scaling it moves the stripes."""
    lo, hi = _hierarchy_bbox(top)
    center = (lo + hi) / 2
    up = Vector((0, 0, 1))
    if top.type == 'ARMATURE' and top.get("v12_rig"):
        _, fwd = _rig_info(top)
        along = (top.matrix_world.to_3x3() @ fwd).normalized()
        along.z = 0
        along.normalize()
    else:
        along = Vector((1, 0, 0)) if (hi.x - lo.x) >= (hi.y - lo.y) else Vector((0, 1, 0))
    side = along.cross(up)  # local X = Y x Z
    width = abs((hi - lo).dot(side))
    length = abs((hi - lo).dot(along))
    emp = bpy.data.objects.get(name)
    if emp is None or emp.type != 'EMPTY':
        emp = bpy.data.objects.new(name, None)
        (top.users_collection[0] if top.users_collection else _scene().collection
         ).objects.link(emp)
    emp.empty_display_type = 'ARROWS'
    emp.empty_display_size = max(0.2, width * 0.3)
    emp.hide_render = True
    mw = Matrix((side, along, up)).transposed().to_4x4()
    mw.translation = center
    emp.parent = None
    emp.matrix_world = mw
    if top.type == 'ARMATURE' and top.pose.bones.get("Body"):  # follow the car when it drives
        emp.parent, emp.parent_type, emp.parent_bone = top, 'BONE', "Body"
    else:
        emp.parent = top
    emp.matrix_world = mw
    emp["v12_stripe_frame"] = True
    return emp, width, length


def _drop_stripe_frames(top):
    """Delete the stripes' guide empties of this object (V12 made them)."""
    n = 0
    for o in list(bpy.data.objects):
        if o.get("v12_stripe_frame") and (o.parent == top or o.name == f"{top.name} Stripes"):
            bpy.data.objects.remove(o, do_unlink=True)
            n += 1
    return n


@tool("add_stripes", "texturing", "markings",
      "Paint stripes ONTO an object's existing paint, keeping the paint underneath: racing "
      "stripes or a centre stripe running front to back down the middle, or a band across. "
      "Lined up with the object's (or vehicle's) length and centre line, and painted only on "
      "its OUTSIDE (top, front and back as seen from outside; never the underside or the "
      "interior); works on whole cars made of many parts without needing UVs. Adding stripes "
      "again REPLACES the old ones, so this is also how to fix, recolor, widen or redo "
      "stripes.",
      params={
          "object": P_obj("the object or vehicle to stripe (for a vehicle: its rig, body or "
                          "any part)"),
          "layout": P_choice("which stripes", STRIPE_LAYOUTS, "twin"),
          "color": P_color("stripe color [r, g, b], 0-1", (0.02, 0.02, 0.02)),
          "width": P_num("width of each stripe in meters (0 = automatic, in proportion to "
                         "the object)", 0, 0, 20),
          "gap": P_num("gap between the two twin stripes in meters (0 = automatic)", 0, 0, 20),
      })
def t_add_stripes(a, st):
    obj = a["object"]
    top, meshes, pool = _stripe_scope(obj)
    if not meshes:
        raise ToolError(f"'{obj.name}' has no mesh to put stripes on")
    every = {m for o in meshes for m in o.data.materials if m is not None and m.node_tree}
    if a["layout"] == "remove":
        n = sum(bool(_remove_stripes(m)) for m in every)
        if not n:
            raise ToolError(f"There are no V12 stripes on '{top.name}' to remove")
        _drop_stripe_frames(top)
        _drop_outside_marks(meshes)
        return f"Removed the stripes from {n} material(s) of '{top.name}'", top
    _remember_materials(meshes)
    frame, width, length = _stripe_frame(top, meshes, f"{top.name} Stripes")
    lay = a["layout"]
    w = a["width"] or (0.11 * width if lay == "twin" else 0.2 * width if lay == "center"
                       else 0.1 * length)
    gap = (a["gap"] or 0.05 * width) if lay == "twin" else 0.0
    if lay != "band" and (gap + 2 * w if lay == "twin" else w) > width * 0.95:
        raise ToolError(f"Stripes {w:.2f} m wide won't fit on '{top.name}' "
                        f"({width:.2f} m across)")
    half = gap / 2 + w if lay == "twin" else w / 2
    axes = frame.matrix_world.to_3x3()
    survey = _skin_survey(meshes, axes)
    paints, score, extent = _stripe_paints(pool, survey, frame, lay, half) if survey else \
        ([], {}, None)
    outside = bool(paints)
    if not paints:  # nothing found on the outside (or too much geometry): the biggest paint
        paints = [_paint_target(obj)[2]]
    older = [m.name for m in every if m not in paints and _remove_stripes(m)]
    if outside:
        _mark_outside(meshes, survey)
    for m in paints:
        _build_stripes(m, frame, lay, a["color"], w, gap, outside=outside, extent=extent)
    c = _color_name(a["color"])
    words = {"twin": f"{c} twin racing stripes", "center": f"a {c} centre stripe",
             "band": f"a {c} band"}[lay]
    size = (f"each {w:.2f} m wide, {gap:.2f} m apart" if lay == "twin" else f"{w:.2f} m wide")
    run = "across the middle" if lay == "band" else "front to back along the centre line"
    users = [o.name for o in meshes if any(m in paints for m in o.data.materials)]
    on = ", ".join(f"'{m.name}'" for m in paints)
    msg = (f"Painted {words} ({size}) {run} onto {on}, the paint of "
           f"{', '.join(users[:3])}{' and more' if len(users) > 3 else ''}")
    if outside:
        msg += (f": only on the outside of '{top.name}' as seen from above and from "
                f"{'the sides' if lay == 'band' else 'the ends'} "
                f"({sum(score[m] for m in paints):.2f} m² between z {extent[0]:.2f} and "
                f"{extent[1]:.2f} m, {extent[2]:.2f} m long); nothing underneath or inside is "
                "painted")
    else:
        msg += (" (V12 couldn't tell this object's outside from its inside, so the stripes go "
                "right through it)")
    if older:
        msg += f". Removed the earlier stripes from {', '.join(repr(n) for n in older[:3])}"
    return (msg + f". The paint underneath is kept, and the stripes stay if you repaint it. "
                  f"To nudge them, move, rotate or scale the empty '{frame.name}'; to change "
                  "what they cover, add the stripes again"), top
