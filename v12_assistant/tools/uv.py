"""uv_unwrap: unwrapping, with a report of how good the result is."""

import math

import bpy
from mathutils import Vector

from ..core.errors import ToolError
from ..core.params import P_bool, P_choice, P_internal, P_num, P_obj
from ..core.blender import _override, _scene, _select_only, _view_layer
from ..core.registry import tool
from ..parts.finder import P_part, _region_face_map, _region_for


UV_METHODS = {
    "smart": "Automatic islands split at sharp angles: good for most models, props, "
             "hard-surface objects.",
    "cube": "Box projection from six sides: boxy objects, crates, buildings, walls, floors.",
    "cylinder": "Wrapped around the object's up axis: bottles, cans, pipes, tree trunks, "
                "columns.",
    "sphere": "Wrapped like a globe: balls, planets, eyes, domes.",
    "lightmap": "Every face its own spot with no overlaps: for baking lighting or textures.",
}
V12_UV_NAME = "V12 UVs"


def _uv_stats(obj, faces=None):
    """Islands, share of the 0-1 texture space used, stretch and out-of-bounds faces: of the
    whole mesh, or of only these faces of it."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.active
    if uv is None:
        bm.free()
        return None
    bm.faces.ensure_lookup_table()
    only = None if faces is None else set(faces)
    parent = list(range(len(bm.faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def same(l1, l2):
        return (l1[uv].uv - l2[uv].uv).length_squared < 1e-10

    # Two faces belong to one island if they meet along an edge and agree on its UVs there.
    # Edges are matched by where they are, not by shared points: exported models give every
    # face its own copies of its corner points.
    def spot(v):
        return (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
    sides = {}
    for f in bm.faces:
        if only is not None and f.index not in only:
            continue
        for l in f.loops:
            k = tuple(sorted((spot(l.vert), spot(l.link_loop_next.vert))))
            sides.setdefault(k, []).append(l)
    for ls in sides.values():
        if len(ls) != 2:
            continue
        a, b = ls
        # the two faces run along a shared edge in opposite directions (or the same, if one
        # of them is flipped)
        if (same(a, b.link_loop_next) and same(a.link_loop_next, b)) or \
                (same(a, b) and same(a.link_loop_next, b.link_loop_next)):
            ra, rb = find(a.face.index), find(b.face.index)
            if ra != rb:
                parent[ra] = rb
    islands = len({find(i) for i in (range(len(bm.faces)) if only is None else only)})
    uv_area, ratios, outside = 0.0, [], 0
    for f in bm.faces:
        if only is not None and f.index not in only:
            continue
        pts = [l[uv].uv for l in f.loops]
        # the outline's own area (a fan of triangles counts too much on an inward-bent face)
        ar = abs(sum(pts[i].x * pts[i - 1].y - pts[i - 1].x * pts[i].y
                     for i in range(len(pts)))) / 2
        uv_area += ar
        if f.calc_area() > 1e-12:
            ratios.append(ar / f.calc_area())
        if any(p.x < -1e-4 or p.x > 1.0001 or p.y < -1e-4 or p.y > 1.0001 for p in pts):
            outside += 1
    bm.free()
    stretch = "n/a"
    if ratios:
        import statistics
        mean = statistics.fmean(ratios)
        cv = statistics.pstdev(ratios) / mean if mean > 0 else 0.0
        stretch = "low" if cv < 0.35 else "medium" if cv < 0.8 else "high"
    return {"islands": islands, "used": min(1.0, uv_area), "stretch": stretch,
            "outside": outside, "faces": len(ratios)}


def _uv_summary(obj, faces=None):
    s = _uv_stats(obj, faces)
    if s is None:
        return "no UVs"
    out = (f"{s['islands']} island(s), {s['used']:.0%} of the texture space used, "
           f"{s['stretch']} stretch")
    if s["outside"]:
        out += f", {s['outside']} face(s) outside the 0-1 square (they repeat the texture)"
    return out


@tool("uv_unwrap", "texturing", "uv",
      "UV-unwrap an object, or one part of it (flatten it into texture coordinates) so image "
      "textures map onto it: smart islands, cube, cylinder or sphere projection, or a "
      "lightmap layout for baking. Keeps a model's existing UV map (its textures use it) by "
      "adding a new one. For an object made of several meshes, each one is unwrapped.",
      params={
          "object": P_obj("object to unwrap (for one part, name the whole object here and the "
                          "part below)"),
          "part": P_part("which part of the object, in the user's words, e.g. 'cap', 'body' "
                         "(empty = the whole object)"),
          "method": P_choice("how to unwrap it", UV_METHODS, "smart"),
          "island_margin": P_num("gap between UV islands (0-0.5; 0 = automatic, smaller "
                                 "for dense meshes)", 0, 0.0, 0.5),
          "keep_existing": P_bool("keep an existing UV map and add a new one (true), or "
                                  "replace it (false)", True),
          "region": P_internal("the part of the object chosen while planning"),
      })
def t_uv_unwrap(a, st):
    obj = a["object"]
    region = _region_for(obj, a)
    fmap = _region_face_map(obj, region)
    if not fmap:
        raise ToolError(f"'{obj.name}' ({obj.type.lower()}) has no mesh to unwrap")
    if len(fmap) > 40:
        raise ToolError(f"'{obj.name}' is made of {len(fmap)} meshes; name the part to unwrap")
    words = (a.get("part") or "").strip()
    done = []
    for o, faces in fmap.items():
        if faces is not None and len(faces) >= len(o.data.polygons):
            faces = None
        done.append(_unwrap_one(o, faces, a, words if region else ""))
    m = a["method"]
    return f"{m.capitalize()} UV unwrap of " + "; ".join(done), obj


def _unwrap_one(obj, faces, a, words=""):
    """Unwrap one mesh object, or only these faces of it. Returns the words for the result."""
    me = obj.data
    had = len(me.uv_layers)
    note = ""
    if had and a["keep_existing"]:
        layer = me.uv_layers.get(V12_UV_NAME) or me.uv_layers.new(name=V12_UV_NAME)
        if layer is None:
            raise ToolError(f"'{obj.name}' already has the maximum number of UV maps")
        me.uv_layers.active = layer  # unwrap into the new map; textures keep the old one
        note = (f"; into a new UV map '{V12_UV_NAME}' — the model's own UV map stays the one "
                "its textures use")
    elif not had:
        me.uv_layers.new(name="UVMap")
    m = a["method"]
    nf = len(me.polygons) if faces is None else len(faces)
    margin = a["island_margin"] or (0.02 if nf < 2000 else 0.005 if nf < 20000 else 0.001)
    a = dict(a, island_margin=margin)
    # Exported models (glTF, FBX) usually give every face its own copies of its corner
    # points. Blender's unwrap follows shared points, so on such a mesh each face becomes its
    # own island and almost none of the texture is used. Unwrap a welded copy instead and
    # carry the result back corner by corner; the model's own mesh is not changed.
    welded = _welded_twin(obj) if m in ("smart", "lightmap") else None
    if welded is not None:
        try:
            _unwrap_ops(welded, m, a, faces)
            n = _copy_uvs_back(welded, obj)
            note += f"; the mesh's split corner points were treated as joined ({n:,} corners)"
        finally:
            tmp = welded.data
            bpy.data.objects.remove(welded, do_unlink=True)
            bpy.data.meshes.remove(tmp)
            _view_layer().update()
            _select_only(obj)
    else:
        _unwrap_ops(obj, m, a, faces)
    part = "" if faces is None else \
        (f"the {words} of " if words else "part of ") 
    count = "" if faces is None else f" ({len(faces):,} of its {len(me.polygons):,} faces)"
    return f"{part}'{obj.name}'{count}: {_uv_summary(obj, faces)}{note}"


def _unwrap_ops(obj, m, a, faces=None):
    """Run Blender's unwrap operator `m` on obj's faces (all, or only these face numbers of
    the ORIGINAL mesh), into its active UV map. Faces left out keep the UVs they had."""
    import bmesh
    _select_only(obj)
    with _override(active=obj, selected=[obj]):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            if faces is None:
                bpy.ops.mesh.select_all(action='SELECT')
            else:
                want = set(faces)
                bpy.ops.mesh.select_mode(type='FACE')
                bpy.ops.mesh.select_all(action='DESELECT')
                bm = bmesh.from_edit_mesh(obj.data)
                lay = bm.faces.layers.int.get(_UV_FACE)  # a welded copy remembers the numbers
                for f in bm.faces:
                    f.select_set((f[lay] if lay is not None else f.index) in want)
                bm.select_flush_mode()
                bmesh.update_edit_mesh(obj.data)
            if m == "smart":
                bpy.ops.uv.smart_project(angle_limit=math.radians(66),
                                         island_margin=a["island_margin"])
            elif m == "cube":
                bpy.ops.uv.cube_project(scale_to_bounds=True)
            elif m == "cylinder":
                bpy.ops.uv.cylinder_project(direction='ALIGN_TO_OBJECT', align='POLAR_ZX',
                                            scale_to_bounds=True)
            elif m == "sphere":
                bpy.ops.uv.sphere_project(direction='ALIGN_TO_OBJECT', align='POLAR_ZX',
                                          scale_to_bounds=True)
            else:
                bpy.ops.uv.lightmap_pack(PREF_CONTEXT='ALL_FACES',
                                         PREF_MARGIN_DIV=max(0.01, a["island_margin"] * 10))
        except (RuntimeError, TypeError) as e:
            raise ToolError(f"Blender couldn't {m}-unwrap '{obj.name}' ({e})")
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')


_UV_CORNER = "v12_corner"
_UV_FACE = "v12_face"


def _welded_twin(obj):
    """A throwaway copy of the mesh with points at the same spot merged, each face corner
    remembering which corner of the original it is. None if the mesh isn't split (or merging
    would change its faces)."""
    import bmesh
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.loops.layers.int.new(_UV_CORNER)
    flay = bm.faces.layers.int.new(_UV_FACE)
    i = 0
    for k, f in enumerate(bm.faces):  # same order as the mesh's own faces and corners
        f[flay] = k
        for l in f.loops:
            l[lay] = i
            i += 1
    n_verts, n_faces = len(bm.verts), len(bm.faces)
    lo = Vector((min((v.co.x for v in bm.verts), default=0), min((v.co.y for v in bm.verts),
                 default=0), min((v.co.z for v in bm.verts), default=0)))
    hi = Vector((max((v.co.x for v in bm.verts), default=0), max((v.co.y for v in bm.verts),
                 default=0), max((v.co.z for v in bm.verts), default=0)))
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=max(1e-7, 1e-5 * (hi - lo).length))
    if len(bm.verts) > 0.9 * n_verts or len(bm.faces) < 0.98 * n_faces:
        bm.free()  # hardly anything was split, or welding would eat faces: unwrap as it is
        return None
    tmp = bpy.data.meshes.new(f"{me.name} (V12 unwrap copy)")
    bm.to_mesh(tmp)
    bm.free()
    if not tmp.uv_layers:
        tmp.uv_layers.new(name="UVMap")
    want = me.uv_layers.active.name if me.uv_layers.active else None
    if want and want in tmp.uv_layers:
        tmp.uv_layers.active = tmp.uv_layers[want]
    twin = bpy.data.objects.new(f"{obj.name} (V12 unwrap copy)", tmp)
    (obj.users_collection[0] if obj.users_collection else _scene().collection).objects.link(twin)
    twin.matrix_world = obj.matrix_world
    _view_layer().update()
    return twin


def _copy_uvs_back(twin, obj):
    """Give each corner of obj's active UV map the UV its twin's matching corner got."""
    src, dst = twin.data, obj.data
    corner = src.attributes.get(_UV_CORNER)
    if corner is None or src.uv_layers.active is None:
        raise ToolError(f"Couldn't carry the unwrap of '{obj.name}' back onto its mesh")
    n = len(src.loops)
    idx = [0] * n
    corner.data.foreach_get("value", idx)
    got = [0.0] * (2 * n)
    src.uv_layers.active.data.foreach_get("uv", got)
    out = [0.0] * (2 * len(dst.loops))
    dst.uv_layers.active.data.foreach_get("uv", out)
    moved = 0
    for i, j in enumerate(idx):
        if 0 <= j < len(dst.loops):
            out[2 * j], out[2 * j + 1] = got[2 * i], got[2 * i + 1]
            moved += 1
    dst.uv_layers.active.data.foreach_set("uv", out)
    dst.update()
    return moved
