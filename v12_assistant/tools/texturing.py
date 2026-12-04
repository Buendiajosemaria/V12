"""restore_materials (puts back what V12 replaced), image textures and
photo-scanned library textures.
"""

import json
import os
import re

import bpy

from ..core.errors import _NoFit, ToolError
from ..core.params import P_choice, P_internal, P_num, P_obj, P_str
from ..core.blender import ensure_object_mode, _scene, _vehicle_rig
from ..core.config import cfg_from_prefs
from ..core.registry import tool, TOOLS
from ..core.describe import _image_average, _top_level
from ..services.libraries import asset_ready, prepare_library_texture
from ..parts.finder import (
    AREA_HINT, AREAS, ORIG_ATTR, ORIG_KEY, P_part, _part_label, _region_for, _region_objects,
)
from .paint import (
    _apply_finish, _assign_part, _drop_outside_marks, _new_material, _region_material,
    _remove_stripes, _set_viewport_color,
)
from .materials import _mapping_chain, _per_world_meter
from .library import _add_credit
from .stripes import _drop_stripe_frames
from .uv import t_uv_unwrap


@tool("restore_materials", "texturing", "restore",
      "UNDO V12's material and texture changes: put back the ORIGINAL materials and textures "
      "an object (or every object) had before V12 recolored, textured or striped it, and "
      "remove V12's stripes. For 'reset / revert / restore the materials (or textures, paint, "
      "look)'. Does not touch position or animation.",
      params={
          "object": P_obj("the object or vehicle to restore (empty = every object V12 changed)",
                          optional=True),
      },
      confirm="Puts back the materials from before V12 changed them; the materials V12 made "
              "for this object are removed")
def t_restore_materials(a, st):
    obj = a["object"]
    ensure_object_mode()
    if obj is None:
        top, group = None, list(_scene().objects)
    else:
        try:
            top = _vehicle_rig(obj)
        except ToolError:
            top = _top_level(obj)
        group = [top, *top.children_recursive]
    meshes = [o for o in group if o.type == 'MESH']
    restored, missing = 0, []
    for o in meshes:
        if ORIG_KEY not in o.keys():
            continue
        try:
            rec = json.loads(o[ORIG_KEY])
        except (ValueError, TypeError):
            rec = {"mats": [], "fake": []}
        me = o.data
        me.materials.clear()
        for name, fake in zip(rec.get("mats", []), rec.get("fake", [])):
            m = bpy.data.materials.get(name) if name else None
            if name and m is None:
                missing.append(name)
            me.materials.append(m)
            if m is not None and not fake:
                m.use_fake_user = False
        attr = me.attributes.get(ORIG_ATTR)
        if attr is not None:
            if len(attr.data) == len(me.polygons):
                idx = [0] * len(me.polygons)
                attr.data.foreach_get("value", idx)
                me.polygons.foreach_set("material_index", idx)
            me.attributes.remove(attr)
        me.update()
        del o[ORIG_KEY]
        restored += 1
    stripes = 0
    for m in {m for o in meshes for m in o.data.materials if m is not None}:
        if m.node_tree is not None:
            stripes += bool(_remove_stripes(m))
    frames = sum(_drop_stripe_frames(t) for t in ([top] if top is not None else
                                                  [o for o in group if o.parent is None]))
    if stripes or frames:
        _drop_outside_marks(meshes)
    name = f"'{top.name}'" if top is not None else "the scene"
    if not restored and not stripes and not frames:
        raise ToolError(
            f"V12 has no record of the original materials of {name}. It notes them the first "
            "time it changes an object, from version 0.16 on — for changes made before that, "
            "use Edit › Undo History (each Run is one undo step) or import the model again")
    gone = 0
    for m in list(bpy.data.materials):
        if m.get("v12_made") and m.users == 0:
            bpy.data.materials.remove(m)
            gone += 1
    bits = []
    if restored:
        bits.append(f"put back the original materials of {restored} part(s)")
    if stripes or frames:
        bits.append("removed the stripes")
    if not restored:
        bits.append("the materials themselves were left as they are, because V12 has no "
                    "record of the originals (it notes them from version 0.16 on; for older "
                    "changes use Edit › Undo History or import the model again)")
    if gone:
        bits.append(f"deleted {gone} unused V12 material(s)")
    if missing:
        bits.append("could NOT find " + ", ".join(sorted(set(missing))[:4]) +
                    " (deleted from the file since), so those slots are empty")
    return f"Restored {name}: " + "; ".join(bits), top or (meshes[0] if meshes else None)


# --- images ------------------------------------------------------------------------------


@tool("apply_image_texture", "texturing", "images",
      "Put an image FILE THE USER NAMED (a path to a .png / .jpg on this computer) on an "
      "object or one part of it, mapped with its UVs or projected from all sides. Only when "
      "the user gives a file; for 'a wood texture' etc. without a file, use a library texture "
      "or a procedural pattern.",
      params={
          "object": P_obj("object to put the image on (for one part, name the whole object "
                          "here and the part below)"),
          "part": P_part("which part of the object, in the user's words (empty = the whole "
                         "object)"),
          "image_path": P_str("the full path of the image file exactly as the user wrote it "
                              "(empty if the user named no file)", ""),
          "mapping": P_choice("how the image is placed", {
              "uv": "Follow the object's UV map (unwrapped automatically if it has none): "
                    "best for models made for textures, labels, characters.",
              "box": "Project from the six sides, repeating by size: best for crates, walls, "
                     "floors, rocks, anything boxy, or models without good UVs.",
          }, "box"),
          "scale": P_num("for box: how many times the image repeats per meter; for uv: how "
                         "many times it repeats across the UV map", 1.0, 0.001, 1000),
          "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                           "all", when=AREA_HINT),
          "region": P_internal("the part of the object chosen while planning"),
      })
def t_apply_image(a, st):
    obj = a["object"]
    path = bpy.path.abspath(a["image_path"].strip().strip('"'))
    if not path or not os.path.isfile(path):
        raise ToolError(f"Image file not found: '{a['image_path']}'. Give the full path of a "
                        "file on this computer, e.g. C:\\Users\\<you>\\Pictures\\my_image.jpg")
    try:
        img = bpy.data.images.load(path, check_existing=True)
    except RuntimeError as e:
        raise ToolError(f"Blender couldn't read that image ({e})")
    region = _region_for(obj, a)
    targets = _region_objects(obj, region)
    old = _region_material(obj, region)
    if old is not None and old.node_tree is not None and any(
            n.type == 'BSDF_PRINCIPLED' for n in old.node_tree.nodes):
        mat = old.copy()  # keep its finish; the original stays untouched for other parts
        mat.name = f"{old.name}_image"
        mat["v12_made"] = True
    else:
        mat, b = _new_material(f"{_part_label(obj, region, a)}_image")
        _apply_finish(b, "matte", (0.8, 0.8, 0.8))
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    note = ""
    if a["mapping"] == "uv":
        for o in targets:
            if not o.data.uv_layers:
                t_uv_unwrap({"object": o, "method": "smart", "island_margin": 0,
                             "keep_existing": True}, st)
                note = "; it had no UVs, so it was unwrapped automatically first"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = tex.label = "V12 Image"
    tex.image = img
    tex.location = (bsdf.location.x - 330, bsdf.location.y)
    if a["mapping"] == "box":
        tex.projection, tex.projection_blend = 'BOX', 0.15
    k = a["scale"] * (_per_world_meter(targets) if a["mapping"] == "box" else 1.0)
    mp = _mapping_chain(nt, tex.location.x, tex.location.y,
                        "Object" if a["mapping"] == "box" else "UV", k)
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.nodes.active = tex
    where = _assign_part(obj, a, region, mat)
    w, h = img.size
    return (f"Image '{os.path.basename(path)}' ({w}×{h}) on {where} "
            f"({'box projection' if a['mapping'] == 'box' else 'UV mapped'}, repeating "
            f"{a['scale']:g}×{' per meter' if a['mapping'] == 'box' else ''}){note}; adjust "
            "placement with the Mapping node"), obj


def prepare_image_texture(cfg, request, step, args, usage, report):
    """No file named: this isn't the right tool for the step (route it elsewhere)."""
    path = (args.get("image_path") or "").strip().strip('"')
    if not path or not re.search(r"\.(png|jpe?g|tiff?|bmp|exr|hdr|webp|tga)$", path, re.I):
        raise _NoFit("the request names no image file")
    return args, []


# --- library textures (Poly Haven, CC0) -----------------------------------------------------


@tool("apply_library_texture", "texturing", "surfaces",
      "Cover an object, or one part of it, with a realistic photo-scanned surface from a free "
      "texture library (Poly Haven, CC0): wood with real grain, stone, brick, concrete, rusty "
      "or worn metal, fabric, leather, marble, plaster, tiles, ground. Color, roughness and "
      "bumps at real-world scale; needs no image file and no UVs. Not for paint, glass, "
      "chrome, plastic or tyres (the library's 'rubber' is floor tiles): those are plain "
      "materials.",
      params={
          "object": P_obj("object to texture (for one part, name the whole object here and the "
                          "part below)"),
          "part": P_part("which part of the object, in the user's words, e.g. 'cap', 'body', "
                         "'table top' (empty = the whole object)"),
          "query": P_str("the surface to search for, in a few words (e.g. 'oak wood', 'red "
                         "brick', 'brushed metal')"),
          "size": P_num("size of one repeat of the texture in meters (0 = its real-world "
                        "size)", 0.0, 0.0, 1000.0),
          "mapping": P_choice("how the texture is placed", {
              "box": "Projected from the six sides at real-world size: works on any model, "
                     "no UVs needed.",
              "uv": "Follow the object's UV map: for models whose UVs were made for "
                    "texturing.",
          }, "box"),
          "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                           "all", when=AREA_HINT),
          "region": P_internal("the part of the object chosen while planning"),
          "asset": P_internal("the library texture chosen while planning"),
          "candidates": P_internal("every texture found, for the thumbnail picker"),
      },
      confirm="Downloads a texture from the internet (Poly Haven, CC0) — check the pick before "
              "you run it")
def t_library_texture(a, st):
    cfg = cfg_from_prefs()
    try:
        asset = json.loads(a["asset"])
        asset["title"]
    except (ValueError, KeyError, TypeError):
        raise ToolError("No library texture was chosen for this step; plan it again")
    main = asset_ready(cfg, asset)
    if not main:
        raise ToolError(f"'{asset['title']}' isn't downloaded yet; press Run again")
    folder = os.path.dirname(main)
    try:
        with open(os.path.join(folder, "v12_ready.json"), encoding="utf-8") as f:
            maps = json.load(f).get("maps") or {"diffuse": os.path.basename(main)}
    except (OSError, ValueError):
        maps = {"diffuse": os.path.basename(main)}
    obj = a["object"]
    region = _region_for(obj, a)
    targets = _region_objects(obj, region)
    note = ""
    if a["mapping"] == "uv":
        for o in targets:
            if not o.data.uv_layers:
                t_uv_unwrap({"object": o, "method": "smart", "island_margin": 0,
                             "keep_existing": True}, st)
                note = "; it had no UVs, so it was unwrapped automatically first"
    size = a["size"] or float(asset.get("size_m") or 0) or 1.0
    mat = _pbr_material(asset["title"], {k: os.path.join(folder, v) for k, v in maps.items()},
                        a["mapping"], (1.0 / size) * _per_world_meter(targets)
                        if a["mapping"] == "box" else 1.0)
    mat["v12_texture"] = f"photo texture '{asset['title']}' from Poly Haven"
    where = _assign_part(obj, a, region, mat)
    _add_credit(f"Texture \"{asset['title']}\" by {asset['author']} — {asset['page']} — "
                f"CC0 (no credit required). Powered by Poly Haven.")
    have = ", ".join(k for k in ("color", "roughness", "bumps", "metal") if
                     {"color": "diffuse", "roughness": "rough", "bumps": "normal",
                      "metal": "metal"}[k] in maps)
    return (f"'{asset['title']}' (Poly Haven, CC0) on {where}: {have}; one repeat = "
            f"{size:g} m ({'box projection' if a['mapping'] == 'box' else 'UV mapped'}){note}. "
            "Resize it with the Mapping node's Scale"), obj


def _pbr_material(name, maps, mapping, scale):
    """Image maps -> one Principled material: color (sRGB), roughness / metal / normal
    (non-color), all sharing one editable Mapping node."""
    mat, bsdf = _new_material(name)
    nt = mat.node_tree
    x, y = bsdf.location.x - 420, bsdf.location.y
    mp = _mapping_chain(nt, x - 300, y, "Object" if mapping == "box" else "UV", scale)
    nodes = {}
    for i, key in enumerate(("diffuse", "rough", "metal", "normal")):
        if key not in maps or not os.path.isfile(maps[key]):
            continue
        img = bpy.data.images.load(maps[key], check_existing=True)
        if key != "diffuse":
            try:
                img.colorspace_settings.name = 'Non-Color'
            except TypeError:
                pass
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image, t.label = img, key
        t.location = (x, y - 280 * i)
        if mapping == "box":
            t.projection, t.projection_blend = 'BOX', 0.2
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        nodes[key] = t
    if "diffuse" not in nodes:
        raise ToolError(f"The texture '{name}' has no color image")
    nt.links.new(nodes["diffuse"].outputs["Color"], bsdf.inputs["Base Color"])
    if "rough" in nodes:
        nt.links.new(nodes["rough"].outputs["Color"], bsdf.inputs["Roughness"])
    if "metal" in nodes:
        nt.links.new(nodes["metal"].outputs["Color"], bsdf.inputs["Metallic"])
    if "normal" in nodes:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (x + 220, y - 840)
        nt.links.new(nodes["normal"].outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.nodes.active = nodes["diffuse"]  # what Workbench shows
    avg = _image_average(nodes["diffuse"].image)
    _set_viewport_color(mat, avg or (0.6, 0.6, 0.6),
                        "matte" if "rough" in nodes else "glossy")
    return mat


# --- UV unwrapping -----------------------------------------------------------------------


TOOLS["apply_library_texture"]["prepare"] = prepare_library_texture
TOOLS["apply_library_texture"]["downloads"] = True
TOOLS["apply_image_texture"]["prepare"] = prepare_image_texture
