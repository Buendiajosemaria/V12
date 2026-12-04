"""Blender's own mesh and UV commands (mesh_operation, uv_operation).

Instead of one hand-written tool per kind of edit, V12 reads Blender's
live list of commands, shortlists 12, lets Jev choose, has the planner
fill in the values, and runs the command on the part the step names.
"""

import json
import math
import re

import bpy

from ..core.errors import _NoFit, ServiceError, StepBlocked, ToolError
from ..core.params import P_choice, P_internal, P_obj, P_str
from ..core.threads import _call_on_main
from ..core.words import _tokens
from ..core.blender import ensure_object_mode, _override, _select_only, _view_layer
from ..core.registry import tool
from ..core.units import _own_scale, _scene_unit
from ..core.describe import _alive
from ..services.llm import _choice_result, _fmt_top, jev_ask, llm_json
from ..parts.finder import _area_faces, AREA_HINT, AREAS, P_part, _region_face_map, _region_for
from .modeling import _uneven


# Instead of one hand-written tool per kind of edit, V12 reads Blender's own list of mesh and
# UV operations while it runs, keeps the ones that are safe to offer, lets Jev choose the one
# a step means from a shortlist, has the planner fill in only the values the step decides (in
# metres and degrees), and runs it on the part the step names, in edit mode, putting the mode
# and the selection back afterwards. Every such step waits for approval.


# What V12's phase 0 trial saw each operation do on a test part (the middle of a subdivided
# cube's top), without Blender's window, in Blender 5.2.3 (28 Nov 2026):
#   C changed the part          V changed it once given a value   S changed only the selection
#   N ran, nothing to do there   R refused, saying what it needs   X cancelled (needs the mouse)
#   W needs Blender's window or an editor                         ! crashed Blender
OP_TRIED_CODES = {
    "C": ("mesh.bridge_edge_loops mesh.circularize mesh.convex_hull mesh.delete "
           "mesh.delete_edgeloop mesh.dissolve_edges mesh.dissolve_faces mesh.dissolve_limited "
           "mesh.dissolve_mode mesh.dissolve_verts mesh.duplicate_move mesh.edge_collapse "
           "mesh.edge_face_add mesh.edge_rotate mesh.edge_split mesh.extrude_context "
           "mesh.extrude_context_move mesh.extrude_edges_indiv mesh.extrude_edges_move "
           "mesh.extrude_faces_indiv mesh.extrude_faces_move mesh.extrude_manifold "
           "mesh.extrude_region mesh.extrude_region_move mesh.extrude_region_shrink_fatten "
           "mesh.extrude_repeat mesh.extrude_vertices_move mesh.extrude_verts_indiv "
           "mesh.faces_shade_smooth mesh.fill mesh.fill_grid mesh.flip_normals "
           "mesh.flip_quad_tessellation mesh.inset mesh.intersect mesh.mark_seam mesh.mark_sharp "
           "mesh.merge mesh.merge_normals mesh.offset_edge_loops_slide mesh.poke "
           "mesh.primitive_circle_add mesh.primitive_cone_add mesh.primitive_cube_add "
           "mesh.primitive_cylinder_add mesh.primitive_grid_add mesh.primitive_ico_sphere_add "
           "mesh.primitive_monkey_add mesh.primitive_plane_add mesh.primitive_torus_add "
           "mesh.primitive_uv_sphere_add mesh.quads_convert_to_tris mesh.separate mesh.solidify "
           "mesh.split mesh.split_normals mesh.subdivide mesh.symmetrize mesh.unsubdivide "
           "mesh.uv_texture_remove mesh.uvs_reverse mesh.uvs_rotate mesh.wireframe uv.align "
           "uv.cube_project uv.cylinder_project uv.lightmap_pack uv.mark_seam uv.pack_islands "
           "uv.reset uv.smart_project uv.sphere_project uv.unwrap uv.weld "),
    "V": ("mesh.bevel uv.randomize_uv_transform "),
    "S": ("mesh.bisect mesh.delete_loose mesh.edges_select_sharp mesh.faces_select_linked_flat "
           "mesh.hide mesh.mod_weighted_strength mesh.select_all mesh.select_by_pole_count "
           "mesh.select_edge_loop_multi mesh.select_edge_ring_multi mesh.select_face_by_sides "
           "mesh.select_less mesh.select_linked mesh.select_loose mesh.select_mirror "
           "mesh.select_more mesh.select_nth mesh.select_random mesh.select_similar "
           "mesh.shortest_path_select uv.hide uv.select uv.select_all uv.select_by_winding "
           "uv.select_edge_ring uv.select_linked uv.select_linked_pick uv.select_loop "
           "uv.select_overlap uv.select_tile "),
    "N": ("mesh.average_normals mesh.beautify_fill mesh.colors_reverse mesh.colors_rotate "
           "mesh.customdata_custom_splitnormals_add mesh.customdata_skin_add mesh.decimate "
           "mesh.dissolve_degenerate mesh.face_make_planar mesh.face_split_by_edges "
           "mesh.faces_shade_flat mesh.fill_holes mesh.flatten mesh.intersect_boolean "
           "mesh.loop_to_region mesh.mark_freestyle_edge mesh.mark_freestyle_face "
           "mesh.normals_make_consistent mesh.point_normals mesh.region_to_loop mesh.remove_doubles "
           "mesh.reorder_vertices_spatial mesh.reveal mesh.select_interior_faces "
           "mesh.select_next_item mesh.select_non_manifold mesh.select_prev_item "
           "mesh.select_similar_region mesh.set_normals_from_faces mesh.set_sharpness_by_angle "
           "mesh.smooth_normals mesh.space_edge_loops_evenly mesh.subdivide_edgering "
           "mesh.symmetry_snap mesh.tris_convert_to_quads mesh.uv_texture_add mesh.vert_connect "
           "mesh.vert_connect_concave mesh.vert_connect_nonplanar mesh.vertices_smooth "
           "mesh.vertices_smooth_laplacian uv.align_rotation uv.arrange_islands "
           "uv.average_islands_scale uv.copy uv.copy_mirrored_faces uv.minimize_stretch uv.paste "
           "uv.pin uv.remove_doubles uv.reveal uv.rip uv.rip_move uv.select_pinned uv.select_split "),
    "R": ("mesh.blend_from_shape mesh.normals_tools mesh.screw mesh.select_boundary_loop_multi "
           "mesh.shape_propagate_to_all mesh.sort_elements mesh.spin mesh.vert_connect_path "
           "uv.follow_active_quads "),
    "X": ("mesh.customdata_custom_splitnormals_clear mesh.loopcut mesh.loopcut_slide "
           "mesh.select_axis mesh.select_linked_pick mesh.select_mode uv.seams_from_islands "),
    "W": ("mesh.attribute_set mesh.customdata_face_sets_clear mesh.customdata_mask_clear "
           "mesh.customdata_skin_clear mesh.dupli_extrude_cursor mesh.edgering_select "
           "mesh.knife_project mesh.knife_tool mesh.loop_select mesh.polybuild_delete_at_cursor "
           "mesh.polybuild_dissolve_at_cursor mesh.polybuild_extrude_at_cursor_move "
           "mesh.polybuild_face_at_cursor mesh.polybuild_face_at_cursor_move "
           "mesh.polybuild_split_at_cursor mesh.polybuild_split_at_cursor_move "
           "mesh.polybuild_transform_at_cursor mesh.polybuild_transform_at_cursor_move "
           "mesh.primitive_cube_add_gizmo mesh.rip mesh.rip_edge mesh.rip_edge_move mesh.rip_move "
           "mesh.select_by_attribute mesh.select_ungrouped mesh.shortest_path_pick "
           "uv.custom_region_set uv.move_on_axis uv.project_from_view uv.select_box uv.select_circle "
           "uv.select_lasso uv.select_less uv.select_mode uv.select_more uv.select_similar "
           "uv.shortest_path_pick uv.shortest_path_select uv.snap_cursor uv.snap_selected "),
    "!": ("uv.stitch "),
}
OP_TRIED = {op: c for c, names in OP_TRIED_CODES.items() for op in names.split()}
OP_TRIED_WORDS = {
    "C": "it changed a test part in V12's tests",
    "V": "it changed a test part in V12's tests once given a value",
    "S": "on V12's test part it only changed the selection",
    "N": "it ran in V12's tests, with nothing to change on that test part",
    "R": "on V12's test part it refused, saying what it needs",
    "X": "it was cancelled on V12's test part",
    "W": "V12's tests couldn't try it: it needs Blender's window or an editor, and may refuse",
    "": "V12's tests haven't tried it (it is new in this Blender)",
}
OP_DENY = {"uv.stitch": "it crashed Blender in V12's tests"}
# Never offered: selecting and hiding (they change nothing a person keeps), and operations
# that follow the mouse or the 3D cursor, or add a new primitive (add_primitive does that).
_OP_SKIP = re.compile(r"select|^hide|^reveal|cursor|_pick|polybuild|gizmo|^loopcut|knife_tool|"
                      r"^rip|^primitive_|^dupli_extrude")
_OP_FILE_PROPS = {"filepath", "directory", "filename", "files"}
OP_SHORTLIST = 12
OP_MAX_MESHES = 8
OP_CONFIRM = ("Runs one of Blender's own operations, chosen from Blender's live list: always "
              "shown for your OK first")
# Everyday words -> words in Blender's names and descriptions (for the shortlist only; Jev
# makes the choice).
_OP_WORDS = {
    "hole": "fill holes", "gap": "fill bridge", "close": "fill", "cap": "fill",
    "thicken": "solidify thickness", "thick": "solidify thickness",
    "triangulate": "triangulate tris", "triangle": "tris", "quad": "quads tris",
    "double": "merge distance doubles", "overlapping": "merge distance doubles",
    "weld": "merge", "join": "merge bridge", "connect": "bridge connect",
    "round": "bevel circularize", "chamfer": "bevel", "circle": "circularize",
    "pull": "extrude", "push": "extrude", "raise": "extrude", "grow": "extrude",
    "outline": "wireframe", "mirror": "symmetrize", "symmetric": "symmetrize",
    "normal": "normals", "inside": "flip normals", "outward": "recalculate consistent normals",
    "recalculate": "consistent normals", "seam": "seam", "pack": "pack islands",
    "straighten": "align", "spread": "pack", "remove": "delete dissolve", "erase": "delete",
    "simplify": "dissolve limited decimate unsubdivide", "decimate": "decimate",
    "cut": "subdivide bisect", "smooth": "smooth", "flatten": "flatten",
}


def _op_family(oid):
    fam, _, name = oid.partition(".")
    return getattr(getattr(bpy.ops, fam), name)


_OP_CATALOG = {}


def _op_catalogue(family):
    """Main thread: the operations of one family ('mesh' or 'uv') V12 may offer, read from the
    running Blender: [{id, label, desc, tried}]. The rules come from the operator plan:
    registered and undoable, not internal, no file path, not selection or mouse-driven, not
    on the deny list; the ones that need a window only when Blender has one."""
    has_window = bool(bpy.context.window_manager and bpy.context.window_manager.windows)
    key = (family, has_window)
    if key in _OP_CATALOG:
        return _OP_CATALOG[key]
    out = []
    mod = getattr(bpy.ops, family)
    for name in sorted(dir(mod)):
        oid = f"{family}.{name}"
        if name.startswith("_") or _OP_SKIP.search(name) or oid in OP_DENY:
            continue
        tried = OP_TRIED.get(oid, "")
        if tried == "!" or (tried == "W" and not has_window):
            continue
        try:
            op = getattr(mod, name)
            rna = op.get_rna_type()
            opts = set(op.bl_options)
        except Exception:
            continue
        if "INTERNAL" in opts or "REGISTER" not in opts:
            continue
        # No undo step of its own: only when V12's tests saw it change a part (UV packing runs
        # as a job and makes its own). V12's plan is one undo step either way.
        if "UNDO" not in opts and tried not in ("C", "V"):
            continue
        if any(p.identifier in _OP_FILE_PROPS for p in rna.properties):
            continue
        out.append({"id": oid, "label": rna.name or name.replace("_", " ").title(),
                    "desc": " ".join((rna.description or "").split()), "tried": tried})
    _OP_CATALOG[key] = out
    return out


def _op_shortlist(cat, words, k=OP_SHORTLIST):
    """The operations whose name or description shares the step's words, best first."""
    q = set(_tokens(words))
    for w in list(q):
        q |= set(_tokens(_OP_WORDS.get(w, "")))
    scored = []
    for e in cat:
        name_t = set(_tokens(e["id"].partition(".")[2].replace("_", " ") + " " + e["label"]))
        desc_t = set(_tokens(e["desc"]))
        s = 3 * len(q & name_t) + len(q & desc_t)
        if s:
            scored.append((s, e))
    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    return [e for _, e in scored[:k]]


def _op_param(p, key=None, macro=None):
    d = {"key": key or p.identifier, "id": p.identifier, "name": p.name or p.identifier,
         "desc": " ".join((p.description or "").split()), "type": p.type,
         "subtype": getattr(p, "subtype", "NONE"), "unit": getattr(p, "unit", "NONE"),
         "macro": macro, "array": p.array_length if getattr(p, "is_array", False) else 0}
    if p.type in ('FLOAT', 'INT'):
        d.update(min=p.hard_min, max=p.hard_max, soft_min=p.soft_min, soft_max=p.soft_max,
                 default=list(p.default_array) if d["array"] else p.default)
    elif p.type == 'BOOLEAN':
        d["default"] = list(p.default_array) if d["array"] else p.default
    elif p.type == 'ENUM':
        d["items"] = [(i.identifier, i.name) for i in p.enum_items]
        d["flag"] = p.is_enum_flag
        d["default"] = sorted(p.default_flag) if p.is_enum_flag else p.default
    else:
        d["default"] = getattr(p, "default", "")
    # A move (an extrude's translate) is in the scene's units and directions; every other
    # length of an edit operation, a push along the normals included, is in the object's own
    # units (measured by the rule tests on scaled and turned roots).
    d["length"] = d["unit"] == 'LENGTH' or d["subtype"] in ('DISTANCE', 'TRANSLATION')
    d["world"] = bool(macro and macro.startswith("TRANSFORM_OT_")
                      and d["subtype"] == 'TRANSLATION')
    d["angle"] = d["unit"] == 'ROTATION' or d["subtype"] in ('ANGLE', 'EULER')
    return d


def _op_params(oid):
    """Main thread: the settings a person can give the operation (a macro's move is offered
    as '<part>.value')."""
    rna = _op_family(oid).get_rna_type()
    out = []
    for p in rna.properties:
        if p.identifier == "rna_type" or p.is_hidden:
            continue
        if p.type != 'POINTER' and p.is_readonly:
            continue
        if p.type == 'POINTER':
            ft = getattr(p, "fixed_type", None)
            if ft is not None and ft.identifier.startswith("TRANSFORM_OT_") and \
                    "value" in ft.properties:
                sub = ft.properties["value"]
                d = _op_param(sub, key=f"{p.identifier}.value", macro=p.identifier)
                d["name"] = {"TRANSFORM_OT_translate": "Move by",
                             "TRANSFORM_OT_shrink_fatten": "Push out by"}.get(
                                 p.identifier, f"{p.identifier[13:].replace('_', ' ')} amount")
                out.append(d)
            continue
        if p.type in ('COLLECTION', 'POINTER'):
            continue
        out.append(_op_param(p))
    return out


def _len_words(m):
    m = float(m)
    return f"{m * 1000:.4g} mm" if abs(m) < 0.01 else f"{m * 100:.4g} cm" if abs(m) < 1 \
        else f"{m:.4g} m"


def _op_param_line(p):
    if p["type"] == 'ENUM':
        opts = ", ".join(i for i, _ in p["items"][:12])
        kind = f"{'any of' if p.get('flag') else 'one of'}: {opts}"
    elif p["type"] == 'BOOLEAN':
        kind = "on/off"
    elif p["type"] in ('FLOAT', 'INT'):
        unit = (" in metres" + (" along the scene's X, Y, Z (up = +Z)" if p["array"] else "")
                if p["length"] else " in degrees" if p["angle"] else
                " (percent)" if p["subtype"] == 'PERCENTAGE' else "")
        num = "whole number" if p["type"] == 'INT' else "number"
        kind = (f"[x, y, z] {num}s" if p["array"] == 3 else
                f"{p['array']} {num}s" if p["array"] else num) + unit
    else:
        kind = "text"
    dflt = p.get("default")
    if p["length"] and isinstance(dflt, (int, float)):
        dflt = _len_words(dflt) + " (in the object's own units)" if not p["world"] else dflt
    return f"- {p['key']} ({p['name']}): {p['desc'] or '-'}; {kind}; default {dflt}"


def _op_schema(params):
    props = {}
    for p in params:
        if p["type"] == 'BOOLEAN' and not p["array"]:
            s = {"type": "boolean"}
        elif p["type"] == 'ENUM':
            ids = [i for i, _ in p["items"]]
            s = ({"type": "array", "items": {"type": "string", "enum": ids}} if p.get("flag")
                 else {"type": "string", "enum": ids})
        elif p["type"] in ('FLOAT', 'INT') and p["array"]:
            s = {"type": "array", "items": {"type": "number"}, "minItems": p["array"],
                 "maxItems": p["array"]}
        elif p["type"] == 'INT':
            s = {"type": "integer"}
        elif p["type"] == 'FLOAT':
            s = {"type": "number"}
        else:
            continue
        s["description"] = p["name"]
        props[p["key"]] = s
    return {"type": "object", "properties": props, "required": []}


OPVALUES_SYSTEM = """You fill in the settings of ONE of Blender's own mesh or UV operations \
for one step. Reply only with JSON that matches the schema.
Rules:
- Give ONLY the settings the step's own words decide: a size, a count, an angle, a direction, \
or an option the step names. Leave every other setting out, so Blender's default is used.
- Sizes in metres in the scene, angles in degrees. A direction is [x, y, z]: up = +Z, \
front = -Y, back = +Y, left = -X, right = +X.
- "20 cm up" is [0, 0, 0.2]; "5 mm" is 0.005."""


def _op_value(p, v, k_local, unit):
    """One setting from metres / degrees to what Blender's operation takes."""
    def num(x):
        x = float(x)
        if p["length"]:
            x = x / (unit if p["world"] else k_local)
        elif p["angle"]:
            x = math.radians(x)
        if p["type"] == 'INT':
            x = int(round(x))
        lo, hi = p.get("min"), p.get("max")
        if lo is not None and x < lo:
            x = lo
        if hi is not None and x > hi:
            x = hi
        return x
    if p["type"] == 'BOOLEAN':
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "on", "yes")
        return bool(v)
    if p["type"] == 'ENUM':
        ids = {i.lower(): i for i, _ in p["items"]}
        names = {n.lower(): i for i, n in p["items"]}

        def one(x):
            x = str(x).strip().lower()
            if x in ids:
                return ids[x]
            if x in names:
                return names[x]
            raise ValueError(f"not one of {', '.join(i for i, _ in p['items'][:10])}")
        return {one(x) for x in (v if isinstance(v, (list, tuple)) else [v])} \
            if p.get("flag") else one(v)
    if p["type"] in ('FLOAT', 'INT'):
        if p["array"]:
            vals = list(v) if isinstance(v, (list, tuple)) else [v] * p["array"]
            if len(vals) != p["array"]:
                raise ValueError(f"needs {p['array']} numbers")
            return tuple(num(x) for x in vals)
        return num(v)
    return str(v)


def _op_show(p, v):
    if p["type"] in ('FLOAT', 'INT') and p["length"]:
        if isinstance(v, (list, tuple)):
            return "(" + ", ".join(_len_words(x) for x in v) + ")"
        return _len_words(v)
    if p["type"] in ('FLOAT', 'INT') and p["angle"]:
        return f"{v}°"
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)


def _op_kwargs(oid, values, obj):
    """Main thread: the planner's settings (metres, degrees) as keyword arguments for the
    operation on obj. Lengths go into the object's own units (its scale in the scene and the
    scene's unit); a move is in the scene's own units and directions."""
    params = {p["key"]: p for p in _op_params(oid)}
    k_local = _own_scale(obj) * _scene_unit()
    kw, shown, notes = {}, [], []
    for key, v in (values or {}).items():
        p = params.get(key)
        if p is None:
            notes.append(f"'{key}' isn't a setting of {oid}, so it was left out")
            continue
        try:
            val = _op_value(p, v, k_local, _scene_unit())
        except (TypeError, ValueError) as e:
            raise ToolError(f"'{p['name']}' can't take {v!r}: {e}")
        if p["macro"]:
            kw.setdefault(p["macro"], {})[p["id"]] = val
        else:
            kw[key] = val
        shown.append(f"{p['name'].lower()} {_op_show(p, v)}")
        if p["length"] and not p["world"] and _uneven(obj):
            notes.append(f"'{obj.name}' is scaled unevenly in the scene, so "
                         f"{p['name'].lower()} is only right on average")
    return kw, shown, notes


def _op_mesh_stats(o):
    import numpy as np
    me = o.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    nrm = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", nrm)
    w = np.arange(1, len(nrm) + 1)
    uv = 0.0
    if me.uv_layers.active is not None and len(me.loops):
        u = np.empty(len(me.loops) * 2)
        me.uv_layers.active.data.foreach_get("uv", u)
        # the same whichever order a face lists its corners in (flipping a face isn't a UV edit)
        uv = round(float(u.sum() + (u * u).sum() + (u[0::2] * u[1::2]).sum()), 4)

    def count(attr):
        try:
            return sum(1 for e in me.edges if getattr(e, attr))
        except AttributeError:
            return 0
    return {"points": len(me.vertices), "edges": len(me.edges), "faces": len(me.polygons),
            "shape": round(float(np.abs(co).sum()), 5),
            "normals": round(float((nrm * w).sum()), 4) if len(nrm) else 0.0,
            "uv": uv, "seams": count("use_seam"), "sharp": count("use_edge_sharp"),
            "smooth": sum(1 for f in me.polygons if f.use_smooth)}


def _op_changes(b, a):
    out = []
    for k, word in (("faces", "faces"), ("points", "points"), ("edges", "edges"),
                    ("seams", "seam edges"), ("sharp", "sharp edges"),
                    ("smooth", "smooth-shaded faces")):
        if b[k] != a[k]:
            out.append(f"{word} {b[k]:,} → {a[k]:,}")
    if b["points"] == a["points"] and abs(b["shape"] - a["shape"]) > 1e-4 * max(1, b["shape"]):
        out.append("the shape changed")
    if b["faces"] == a["faces"] and abs(b["normals"] - a["normals"]) > 1e-3:
        out.append("face directions (normals) changed")
    if abs(b["uv"] - a["uv"]) > 1e-3:
        out.append("UVs changed")
    return out


def _run_op_on(o, faces, oid, label, kw):
    """Main thread: run the operation on these faces of o (None = all of it) in edit mode.
    The mode, the active and selected objects, and the mesh's own selection (when the mesh
    still has the same points) are put back. Returns (Blender's answer, before, after)."""
    import bmesh
    vl = _view_layer()
    prev_active = vl.objects.active
    prev_sel = [x for x in vl.objects if x.select_get()]
    me = o.data
    sel = ([v.select for v in me.vertices], [e.select for e in me.edges],
           [f.select for f in me.polygons])
    before = _op_mesh_stats(o)
    op = _op_family(oid)
    _select_only(o)
    try:
        with _override(active=o, selected=[o]):
            bpy.ops.object.mode_set(mode='EDIT')
            try:
                bpy.ops.mesh.select_mode(type='FACE')
                bpy.ops.mesh.select_all(action='DESELECT' if faces is not None else 'SELECT')
                if faces is not None:
                    want = set(faces)
                    bm = bmesh.from_edit_mesh(me)
                    bm.faces.ensure_lookup_table()
                    for f in bm.faces:
                        if f.index in want:
                            f.select_set(True)
                    bm.select_flush_mode()
                    bmesh.update_edit_mesh(me)
                try:
                    ok = op.poll()
                except Exception:
                    ok = False
                if not ok:
                    raise ToolError(f"Blender says '{label}' can't run here"
                                    + (" (it needs Blender's window or an editor open)"
                                       if OP_TRIED.get(oid) == "W" else
                                       " (it needs something this part doesn't have)"))
                try:
                    res = op('EXEC_DEFAULT', **kw)
                except (RuntimeError, TypeError) as e:
                    msg = (str(e).strip().splitlines() or [type(e).__name__])[-1]
                    raise ToolError(f"Blender refused '{label}': {msg.replace('Error: ', '')}")
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
    finally:
        if len(me.vertices) == len(sel[0]) and len(me.edges) == len(sel[1]) and \
                len(me.polygons) == len(sel[2]):
            me.vertices.foreach_set("select", sel[0])
            me.edges.foreach_set("select", sel[1])
            me.polygons.foreach_set("select", sel[2])
            me.update()
        live = [x for x in prev_sel if _alive(x)]
        _select_only(*live, active=prev_active if prev_active is not None and
                     _alive(prev_active) else None)
    return res, before, _op_mesh_stats(o)


def _choose_operation(cfg, request, step, words, family, where, usage):
    """Shortlist Blender's operations by the step's words, then Jev chooses one.
    Returns (entry or None for 'none of these', confidence, [(label, p)], shortlist, catalogue)."""
    noun = "mesh" if family == "mesh" else "UV"
    cat = _call_on_main(_op_catalogue, family)
    short = _op_shortlist(cat, f"{words} {step}")
    if not short:
        return None, 1.0, [], short, cat
    keys = {f"o{i + 1}": e for i, e in enumerate(short)}
    crit = {k: f"{e['label']} ({e['id']}): {e['desc'] or 'no description'}"
            for k, e in keys.items()}
    crit["none"] = "None of these does what this step asks."
    ans = jev_ask(cfg, {"user_request": request, "this_step": step, "on": where},
                  {"which": {"type": "choice", "instructions":
                             f"Which ONE of Blender's own {noun} operations does exactly what "
                             f"this step asks ('{words}'), applied to {where}? Judge by what "
                             "each one does, as its description says.", "criteria": crit}},
                  usage)
    choice, conf, top = _choice_result(ans.get("which", {}))
    named = [((keys[k]["label"] if k in keys else "none of them"), v) for k, v in top]
    return keys.get(choice), conf, named, short, cat


def _prepare_operation(family):
    noun = "mesh" if family == "mesh" else "UV"

    def prepare(cfg, request, step, args, usage, report):
        words = (args.get("operation") or "").strip() or step
        obj = (args.get("object") or "").strip()
        part = (args.get("part") or "").strip()
        where = (f"the {part} of {obj}" if part else obj) or "the object"
        report(f"Jev: which of Blender's {noun} operations is '{words}'…")
        e, conf, named, short, cat = _choose_operation(cfg, request, step, words, family,
                                                       where, usage)
        if not short:
            raise _NoFit(f"no {noun} operation of Blender's has a name or description like "
                         f"'{words}'")
        if e is None:
            raise _NoFit(f"none of Blender's {noun} operations fits ({_fmt_top(named)})")
        if conf < cfg["reject"]:
            raise StepBlocked(f"Couldn't tell which of Blender's {noun} operations '{words}' "
                              f"is ({_fmt_top(named)}). Name it as Blender does.",
                              step_args=args)
        notes = [f"'{words}' = Blender's '{e['label']}' ({e['id']}), chosen from "
                 f"{len(short)} of its {len(cat)} {noun} operations (Jev {conf:.0%}); "
                 f"{OP_TRIED_WORDS.get(e['tried'], OP_TRIED_WORDS[''])}"]
        if conf < cfg["auto"]:
            notes.append(f"Jev unsure which operation is meant ({_fmt_top(named)})")
        params = _call_on_main(_op_params, e["id"])
        values = {}
        if params:
            report(f"Planner: the settings of '{e['label']}'…")
            user = (f"User request: {request}\nThis step: {step}\nWhat to do: {words}\n"
                    f"Operation: {e['label']} ({e['id']}): {e['desc']}\n"
                    "Its settings (key (name): what it does; kind; Blender's default):\n"
                    + "\n".join(_op_param_line(p) for p in params[:40]))
            try:
                raw = llm_json(cfg, OPVALUES_SYSTEM, user, _op_schema(params[:40]), usage)
            except ServiceError as ex:
                raise StepBlocked(f"The planner couldn't fill in the settings of "
                                  f"'{e['label']}' ({ex})", step_args=args)
            known = {p["key"]: p for p in params}
            for k, v in (raw or {}).items():
                p = known.get(k)
                if p is None:
                    continue
                try:
                    _op_value(p, v, 1.0, 1.0)   # the value is checked now, converted when run
                except (TypeError, ValueError) as ex:
                    notes.append(f"'{p['name']}' = {v!r} left out ({ex})")
                    continue
                values[k] = v
            if values:
                notes.append("settings: " + "; ".join(
                    f"{known[k]['name'].lower()} {_op_show(known[k], v)}"
                    for k, v in values.items()) + "; everything else as Blender's defaults")
            else:
                notes.append("settings: Blender's defaults (the step gives no values)")
        return dict(args, op=e["id"], values=json.dumps(values)), notes
    return prepare


def _run_operation(family, a):
    obj = a["object"]
    oid = (a.get("op") or "").strip()
    if not oid:
        raise ToolError("Plan this step again: which of Blender's operations it means is "
                        "decided while planning")
    if oid in OP_DENY:
        raise ToolError(f"'{oid}' isn't run by V12: {OP_DENY[oid]}")
    try:
        op = _op_family(oid)
        label = op.get_rna_type().name or oid
    except (AttributeError, KeyError):
        raise ToolError(f"This Blender has no operation '{oid}'")
    try:
        values = json.loads(a.get("values") or "{}")
    except ValueError:
        values = {}
    region = _region_for(obj, a)
    fmap = _region_face_map(obj, region)
    fmap = {o: f for o, f in fmap.items() if o.type == 'MESH'}
    if not fmap:
        raise ToolError(f"'{obj.name}' has no mesh for '{label}' to work on")
    note = ""
    if a.get("area") and a["area"] != "all":
        fmap, note = _area_faces(obj, fmap, a["area"])
    if len(fmap) > OP_MAX_MESHES:
        raise ToolError(f"'{obj.name}' is made of {len(fmap)} meshes; name the part")
    ensure_object_mode()
    done, notes_all, settings = [], [], ""
    for o, faces in fmap.items():
        if faces is not None and not len(faces):
            continue
        kw, shown, notes = _op_kwargs(oid, values, o)
        notes_all += [n for n in notes if n not in notes_all]
        res, b, af = _run_op_on(o, faces, oid, label, kw)
        if 'CANCELLED' in res:
            raise ToolError(f"Blender cancelled '{label}' on '{o.name}' (it found nothing it "
                            "could do there, or it needs something this part doesn't have)")
        n = "all of it" if faces is None else f"{len(faces):,} face{'s' * (len(faces) != 1)}"
        ch = "; ".join(_op_changes(b, af)) or "no change"
        done.append(ch if len(fmap) == 1 else f"'{o.name}' ({n}): {ch}")
        settings = "; ".join(shown)
    _view_layer().update()
    words = (a.get("part") or "").strip()
    where = f"the {words} of '{obj.name}'" if words and region else f"'{obj.name}'"
    head = f"Blender's '{label}' ({oid}) on {where}{note}" + \
        (f", with {settings}" if done and settings else "")
    if not done or all(d.endswith("no change") for d in done):
        return (head + f". Nothing changed: Blender's '{label}' found nothing to do there"
                + (f" ({'; '.join(notes_all)})" if notes_all else "")), obj
    return (head + ". " + " | ".join(done)
            + (f" ({'; '.join(notes_all)})" if notes_all else "")), obj


def _op_tool_params(noun, examples):
    return {
        "object": P_obj(f"the object whose {noun} to work on (for one part, name the whole "
                        "object here and the part below)"),
        "part": P_part("which part of the object, in the user's words (empty = the whole "
                       "object)"),
        "operation": P_str(f"what to do, in the user's words, with any size, count, angle "
                           f"or direction they give: {examples}"),
        "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                         "all", when=AREA_HINT),
        "op": P_internal("Blender's operation, chosen while planning"),
        "values": P_internal("its settings in metres and degrees, found while planning"),
    }


@tool("mesh_operation", "modeling", "edit_mesh",
      "Edit the mesh itself, on the whole object or one part of it, with ONE of Blender's own "
      "mesh operations, chosen from Blender's live list: extrude or pull out faces, inset, "
      "bevel edges into the mesh, bridge edge loops, fill holes, subdivide or triangulate, "
      "dissolve or delete, merge points by distance, flip or recalculate normals, mark seams "
      "or sharp edges, split, symmetrize, make a wireframe, smooth points. Changes the "
      "geometry for good, not with a modifier.",
      params=_op_tool_params("mesh", "'extrude 20 cm upward', 'inset by 1 cm', 'fill the "
                                     "holes', 'merge points closer than 1 mm', 'flip the "
                                     "normals'"),
      confirm=OP_CONFIRM, prepare=_prepare_operation("mesh"))
def t_mesh_operation(a, st):
    return _run_operation("mesh", a)


@tool("uv_operation", "texturing", "uv_edit",
      "Work on the UVs an object already has, on the whole object or one part of it, with ONE "
      "of Blender's own UV operations, chosen from Blender's live list: pack the islands, "
      "average their scale, align, weld, rotate or reset UVs, minimize stretch, or a "
      "projection that isn't one of the unwrap tool's methods.",
      params=_op_tool_params("UVs", "'pack the islands with a 1% margin', 'average the "
                                    "island scale', 'reset the UVs'"),
      confirm=OP_CONFIRM, prepare=_prepare_operation("uv"))
def t_uv_operation(a, st):
    return _run_operation("uv", a)
