"""Shared painting code used by the material and stripe tools: finishes, making
and assigning materials, painting one found part of a mesh, and building or
removing stripes inside a material.
"""

import json

import bpy

from ..core.errors import ToolError
from ..core.describe import _color_name, _STRIPE_TAG
from ..parts.skin import OUTSIDE_ATTR, SKIN_SEEN
from ..parts.finder import (
    _area_faces, _faces_of, _majority_material, ORIG_ATTR, ORIG_KEY, _region_face_map,
    _region_ids, _region_objects, _region_words, _split_region,
)


FINISHES = {
    "matte": "Non-shiny, diffuse surface: chalk, unpolished paint, clay, paper, concrete.",
    "glossy": "Shiny non-metal: glossy plastic, lacquer, ceramic glaze, new car paint, painted "
              "wheel rims.",
    "polished_metal": "Mirror-like metal: chrome, polished steel, gold or silver jewelry.",
    "brushed_metal": "Satin/brushed or worn metal: brushed aluminium, steel, iron, copper.",
    "glass": "Transparent and refractive: glass, water, ice, clear plastic.",
    "rubber": "Very rough soft surface: rubber, tyres, felt, foam, fabric.",
    "emissive": "Glows and emits light: neon tube, lamp shade, screen, lava.",
}

_FINISH_VALUES = {
    "matte": dict(metallic=0.0, roughness=0.8),
    "glossy": dict(metallic=0.0, roughness=0.15),
    "polished_metal": dict(metallic=1.0, roughness=0.08),
    "brushed_metal": dict(metallic=1.0, roughness=0.35),
    "glass": dict(metallic=0.0, roughness=0.0, transmission=1.0, ior=1.5),
    "rubber": dict(metallic=0.0, roughness=0.95),
    "emissive": dict(metallic=0.0, roughness=0.5, emission=5.0),
}


def _set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
    return False


def _new_material(name):
    mat = bpy.data.materials.new(name)
    mat["v12_made"] = True  # so 'restore original materials' can clean up after itself
    try:
        if not mat.use_nodes:
            mat.use_nodes = True
    except Exception:
        pass  # Blender 5+: node materials are always on
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        raise ToolError("Could not find a Principled BSDF node in the new material")
    return mat, bsdf


def _set_viewport_color(mat, rgb, finish="matte"):
    """Solid-view and Workbench colors come from these, not from the shader nodes."""
    v = _FINISH_VALUES.get(finish, _FINISH_VALUES["matte"])
    mat.diffuse_color = (*rgb, 0.35 if finish == "glass" else 1.0)
    mat.metallic = v["metallic"]
    mat.roughness = v["roughness"]


def _apply_finish(bsdf, finish, rgb):
    v = _FINISH_VALUES[finish]
    _set_input(bsdf, ["Base Color"], (*rgb, 1.0))
    _set_input(bsdf, ["Metallic"], v["metallic"])
    _set_input(bsdf, ["Roughness"], v["roughness"])
    if "transmission" in v:
        _set_input(bsdf, ["Transmission Weight", "Transmission"], v["transmission"])
        _set_input(bsdf, ["IOR"], v["ior"])
    if "emission" in v:
        _set_input(bsdf, ["Emission Color", "Emission"], (*rgb, 1.0))
        _set_input(bsdf, ["Emission Strength"], v["emission"])


def _assign_material(obj, mat):
    if not hasattr(obj.data, "materials"):
        raise ToolError(f"'{obj.name}' ({obj.type.lower()}) can't hold materials")
    if len(obj.data.materials):
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def _set_all_slots(o, mat):
    me = o.data
    if not len(me.materials):
        me.materials.append(mat)
    for i in range(len(me.materials)):
        me.materials[i] = mat


def _region_material(obj, region):
    """The material that region shows now (to copy its finish)."""
    ids = _region_ids(region)
    if len(ids) > 1:
        region = ids[0]
    if not region:
        o = obj if obj.type == 'MESH' else next(
            (x for x in obj.children_recursive if x.type == 'MESH'), None)
        return o.active_material if o is not None else None
    o, rest = _split_region(region)
    if o is None:
        return None
    try:
        return _majority_material(o, _faces_of(o, rest)) if rest else o.active_material
    except ToolError:
        return o.active_material


def _remember_materials(meshes):
    """Before V12 first changes a mesh's materials, note what it had: the material in every
    slot (kept alive with a fake user) and which slot each face used. That record is what
    'restore original materials' puts back. Stored in the .blend, on the object and mesh."""
    for o in meshes:
        if o is None or o.type != 'MESH' or ORIG_KEY in o.keys():
            continue
        me = o.data
        mats = list(me.materials)
        o[ORIG_KEY] = json.dumps({"mats": [m.name if m else None for m in mats],
                                  "fake": [bool(m.use_fake_user) if m else False for m in mats]})
        for m in mats:
            if m is not None:
                m.use_fake_user = True
        if len(me.polygons) and ORIG_ATTR not in me.attributes:
            try:
                attr = me.attributes.new(ORIG_ATTR, 'INT', 'FACE')
                idx = [0] * len(me.polygons)
                me.polygons.foreach_get("material_index", idx)
                attr.data.foreach_set("value", idx)
            except (RuntimeError, TypeError, AttributeError):
                pass


def _region_materials(obj, region):
    """Every material the region shows now (the ones an assignment would replace)."""
    mats = []
    try:
        for o, faces in _region_face_map(obj, region).items():
            me = o.data
            if faces is None:
                mats += list(me.materials)
            else:
                used = {me.polygons[f].material_index for f in faces}
                mats += [me.materials[i] for i in sorted(used) if i < len(me.materials)]
    except ToolError:
        pass
    return list(dict.fromkeys(m for m in mats if m is not None))


def _assign_faces(o, faces, mat):
    """Put mat on exactly these faces of mesh o. If they already have a material slot to
    themselves, that slot is reused; otherwise they get a new one (the mesh is never cut)."""
    me = o.data
    n = len(me.polygons)
    fs = set(faces)
    if len(fs) >= n:
        _set_all_slots(o, mat)
        return
    cur = [0] * n
    me.polygons.foreach_get("material_index", cur)
    idx = {cur[f] for f in fs}
    if len(idx) == 1:
        si = next(iter(idx))
        if si < len(me.materials) and sum(1 for x in cur if x == si) == len(fs):
            me.materials[si] = mat
            me.update()
            return
    if not len(me.materials):
        me.materials.append(None)
    me.materials.append(mat)
    si = len(me.materials) - 1
    for f in fs:
        cur[f] = si
    me.polygons.foreach_set("material_index", cur)
    me.update()


def _assign_part(obj, a, region, mat):
    """_assign_region, worded with the user's own name for the part. Remembers the original
    materials first, and keeps V12 stripes that were on the paint being replaced."""
    spec = next((sp for sp in (_stripe_spec(m) for m in _region_materials(obj, region)
                               if m is not mat) if sp), None)
    _remember_materials(_region_objects(obj, region))
    where = _assign_region(obj, region, mat, a.get("area") or "all")
    words = (a.get("part") or "").strip()
    if words:
        mat["v12_part"] = words[:60]
    out = f"the {words} ({where})" if words and region else where
    if spec and not _see_through(mat):
        _build_stripes(mat, spec["frame"], spec["layout"], spec["color"], spec["width"],
                       spec["gap"], outside=spec["outside"], extent=spec["extent"])
        out += f"; the {_color_name(spec['color'])} stripes were kept on top"
    return out


def _assign_region(obj, region, mat, area="all"):
    """Put mat on the region (optionally only one area of it); returns words for the message.
    Only those faces change."""
    ids = _region_ids(region)
    fmap = _region_face_map(obj, region)
    if not fmap:
        raise ToolError(f"'{obj.name}' ({obj.type.lower()}) has no surfaces to texture")
    before = {rid: _region_material(obj, rid) for rid in ids}
    note = ""
    if area and area != "all":
        fmap, note = _area_faces(obj, fmap, area)
    for o, faces in fmap.items():
        if faces is None:
            _set_all_slots(o, mat)
        else:
            _assign_faces(o, faces, mat)
    if not ids:
        if obj.type == 'MESH':
            return f"'{obj.name}'" + note
        return f"all {len(fmap)} part(s) of '{obj.name}'" + note
    if len(ids) == 1:
        return _region_words(ids[0], before[ids[0]]) + note
    whole = [f"'{r}'" for r in ids if "#" not in r]
    inside = {}
    for r in ids:
        if "#" in r:
            inside[r.partition("#")[0]] = inside.get(r.partition("#")[0], 0) + 1
    done = whole + [f"{k} pieces of '{name}'" for name, k in inside.items()]
    return f"{len(ids)} parts (" + ", ".join(done) + ")" + note


STRIPE_LAYOUTS = {
    "twin": "Two parallel racing stripes with a small gap, running front to back down the "
            "middle (classic muscle-car / rally stripes).",
    "center": "One single stripe running front to back down the middle.",
    "band": "One band going across / around the middle, perpendicular to the length.",
    "remove": "Remove stripes added earlier, restoring the paint underneath.",
}


def _remove_stripes(mat):
    nt = mat.node_tree
    mix = nt.nodes.get(f"{_STRIPE_TAG} Mix")
    if mix is None:
        return False
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    a_in = next(s for s in mix.inputs if s.identifier == "A_Color")
    if bsdf is not None:
        if a_in.is_linked:
            nt.links.new(a_in.links[0].from_socket, bsdf.inputs["Base Color"])
        else:
            for l in list(bsdf.inputs["Base Color"].links):
                nt.links.remove(l)
            bsdf.inputs["Base Color"].default_value = a_in.default_value
    for n in [n for n in nt.nodes if n.name.startswith(_STRIPE_TAG)]:
        nt.nodes.remove(n)
    if "v12_stripes" in mat.keys():
        del mat["v12_stripes"]
    return True


def _mark_outside(meshes, survey):
    """Write the survey onto the meshes as a face attribute the stripe shader reads:
    1 = outside (seen from above, an end or a side), 0 = underneath or inside. It's ordinary
    mesh data: visible in the Spreadsheet, editable, saved with the file."""
    for o in meshes:
        d = survey.get(o.name)
        me = o.data
        if d is None or len(d["flags"]) != len(me.polygons):
            continue
        attr = me.attributes.get(OUTSIDE_ATTR)
        if attr is not None and (attr.domain != 'FACE' or attr.data_type != 'FLOAT'):
            me.attributes.remove(attr)
            attr = None
        if attr is None:
            attr = me.attributes.new(OUTSIDE_ATTR, 'FLOAT', 'FACE')
        attr.data.foreach_set("value", [1.0 if f & SKIN_SEEN else 0.0 for f in d["flags"]])
        me.update()


def _drop_outside_marks(meshes):
    for o in meshes:
        attr = o.data.attributes.get(OUTSIDE_ATTR) if o.type == 'MESH' else None
        if attr is not None:
            o.data.attributes.remove(attr)


def _build_stripes(mat, frame, lay, color, w, gap, outside=False, extent=None):
    """The stripe node group on one material: a mask measured in the frame empty's space,
    mixed over whatever feeds Base Color. Replaces earlier V12 stripes on that material.
    outside=True multiplies the mask by the meshes' 'v12_outside' face attribute, so only
    faces that can be seen from outside are painted."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        raise ToolError(f"The material '{mat.name}' has no Principled BSDF to put stripes on")
    _remove_stripes(mat)
    x0, y0 = bsdf.location.x - 300, bsdf.location.y + 420
    nodes = []

    def node(kind, label, dx, dy, **props):
        n = nt.nodes.new(kind)
        n.name = f"{_STRIPE_TAG} {label}"
        n.label = label
        n.location = (x0 + dx, y0 + dy)
        for k, v in props.items():
            setattr(n, k, v)
        nodes.append(n)
        return n

    def math(label, op, dx, dy, *ins):
        n = node("ShaderNodeMath", label, dx, dy, operation=op)
        for i, v in enumerate(ins):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    tc = node("ShaderNodeTexCoord", "Stripe space", -1500, 0, object=frame)
    sep = node("ShaderNodeSeparateXYZ", "Split", -1320, 0)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    wv = node("ShaderNodeValue", "Stripe width (m)", -1320, -200)
    wv.outputs[0].default_value = w
    gv = node("ShaderNodeValue", "Gap between stripes (m)", -1320, -320)
    gv.outputs[0].default_value = gap
    coord = sep.outputs["Y" if lay == "band" else "X"]
    half = math("Half width", 'MULTIPLY', -1120, -220, wv.outputs[0], 0.5)
    dist = math("Distance from centre line", 'ABSOLUTE', -1120, 0, coord)
    if lay == "twin":
        centre = math("Stripe centres", 'MULTIPLY_ADD', -940, -220, gv.outputs[0], 0.5, half)
        dist = math("Distance from a stripe", 'ABSOLUTE', -760, 0,
                    math("Offset", 'SUBTRACT', -940, 0, dist, centre))
    edge = 0.002  # 2 mm soft edge: crisp, without jaggies
    lo_ = math("Inner edge", 'SUBTRACT', -760, -220, half, edge)
    hi_ = math("Outer edge", 'ADD', -760, -340, half, edge)
    mr = node("ShaderNodeMapRange", "Stripe mask", -560, 0, interpolation_type='SMOOTHSTEP')
    mr.clamp = True
    nt.links.new(dist, mr.inputs["Value"])
    nt.links.new(lo_, mr.inputs["From Min"])
    nt.links.new(hi_, mr.inputs["From Max"])
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 1.0, 0.0
    mask = mr.outputs["Result"]
    if outside:
        at = node("ShaderNodeAttribute", "Outside faces only", -560, -300,
                  attribute_type='GEOMETRY', attribute_name=OUTSIDE_ATTR)
        mask = math("Only on the outside (mute to paint through)", 'MULTIPLY', -380, -160,
                    mask, at.outputs["Fac"])
    mix = node("ShaderNodeMix", "Mix", -300 + (140 if outside else 0), 0, data_type='RGBA',
               blend_type='MIX')
    mix.name = f"{_STRIPE_TAG} Mix"
    sock = {s.identifier: s for s in mix.inputs}
    nt.links.new(mask, sock["Factor_Float"])
    base = bsdf.inputs["Base Color"]
    if base.is_linked:  # keep the paint, textured or not, underneath
        nt.links.new(base.links[0].from_socket, sock["A_Color"])
    else:
        sock["A_Color"].default_value = base.default_value
    sock["B_Color"].default_value = (*color, 1.0)
    nt.links.new(mix.outputs["Result"], base)
    fr = nt.nodes.new("NodeFrame")
    fr.name = fr.label = f"{_STRIPE_TAG}: edit 'Stripe width' and 'Gap' here; move the " \
                         f"'{frame.name}' empty to shift them"
    for n in nodes:
        n.parent = fr
    info = {"layout": lay, "color": _color_name(color), "width": round(w, 3),
            "gap": round(gap, 3), "frame": frame.name, "outside": bool(outside)}
    if extent:
        info["z"] = [round(extent[0], 2), round(extent[1], 2)]
        info["length"] = round(extent[2], 2)
    mat["v12_stripes"] = json.dumps(info)


def _stripe_spec(mat):
    """The stripes on a material as they are NOW (the user may have edited the nodes), or
    None: what's needed to paint the same stripes on another material."""
    if mat is None or mat.node_tree is None or not mat.get("v12_stripes"):
        return None
    nt = mat.node_tree
    mix = nt.nodes.get(f"{_STRIPE_TAG} Mix")
    if mix is None:
        return None
    try:
        info = json.loads(mat["v12_stripes"])
        frame = bpy.data.objects.get(info["frame"])
        if frame is None:
            return None
        rgb = list(next(s for s in mix.inputs if s.identifier == "B_Color").default_value[:3])
        wv = nt.nodes.get(f"{_STRIPE_TAG} Stripe width (m)")
        gv = nt.nodes.get(f"{_STRIPE_TAG} Gap between stripes (m)")
        return {"layout": info["layout"], "color": rgb, "frame": frame,
                "width": wv.outputs[0].default_value if wv else info["width"],
                "gap": gv.outputs[0].default_value if gv else info["gap"],
                "outside": nt.nodes.get(f"{_STRIPE_TAG} Outside faces only") is not None,
                "extent": (*info["z"], info["length"]) if info.get("z") else None}
    except (ValueError, KeyError, StopIteration, TypeError):
        return None


def _see_through(mat):
    b = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) \
        if mat is not None and mat.node_tree else None
    return b is not None and any(n in b.inputs and b.inputs[n].default_value > 0.5
                                 for n in ("Transmission Weight", "Transmission"))
