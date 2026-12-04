"""import_asset: bringing a free library model into the scene at real size,
with its author and licence recorded.
"""

import json
import traceback

import bpy
from mathutils import Vector

from ..core.errors import ToolError
from ..core.params import P_internal, P_num, P_str, P_vec
from ..core.blender import (
    _collection, ensure_object_mode, _GEOMETRY_TYPES, _override, _view_layer, _world_bbox,
)
from ..core.config import cfg_from_prefs
from ..core.registry import tool, TOOLS
from ..core.describe import _alive, _show_textures_in_solid_view
from ..services.libraries import _ASSET_KEYS, asset_ready, prepare_import_asset


CREDITS_NAME = "V12 Credits"


def _move_to_collection(obj, coll):
    for c in list(obj.users_collection):
        if c != coll:
            c.objects.unlink(obj)
    if coll not in obj.users_collection:
        coll.objects.link(obj)


def _split_base_pieces(geo):
    """Separate 'ground/display' pieces bundled with a model (a floor, plinth or cloth that is
    wider than everything else and sits under it) from the model itself."""
    if len(geo) < 2:
        return list(geo), []
    boxes = {o: _world_bbox(o) for o in geo}
    bases, rest = [], list(geo)
    for o in sorted(geo, key=lambda x: -((boxes[x][1] - boxes[x][0]).x *
                                         (boxes[x][1] - boxes[x][0]).y))[:2]:
        others = [x for x in rest if x is not o]
        if not others:
            break
        lo = Vector((min(boxes[x][0].x for x in others), min(boxes[x][0].y for x in others),
                     min(boxes[x][0].z for x in others)))
        hi = Vector((max(boxes[x][1].x for x in others), max(boxes[x][1].y for x in others),
                     max(boxes[x][1].z for x in others)))
        ob = boxes[o][1] - boxes[o][0]
        # wider than everything else AND entirely underneath it (a floor, plinth or cloth),
        # not a body that merely starts lower than the windows sitting on it
        if ob.x >= 1.15 * (hi.x - lo.x) and ob.y >= 1.15 * (hi.y - lo.y) and \
                boxes[o][1].z <= lo.z + 0.25 * (hi.z - lo.z):
            bases.append(o)
            rest = others
    return rest, bases


def _group_box(objs):
    boxes = [_world_bbox(o) for o in objs]
    return (Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes),
                    min(b[0].z for b in boxes))),
            Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes),
                    max(b[1].z for b in boxes))))


def _add_credit(line):
    txt = bpy.data.texts.get(CREDITS_NAME) or bpy.data.texts.new(CREDITS_NAME)
    if line not in txt.as_string():
        if not txt.as_string():
            txt.write("Credits for library models used in this file (written by V12 "
                      "Assistant). Keep these with any work that uses the models.\n\n")
        txt.write(line + "\n")


@tool("import_asset", "assets", "library",
      "Find a free ready-made model in an online library (Poly Haven, Icosa Gallery, Poly "
      "Pizza, Sketchfab) "
      "that matches "
      "a description, then import it scaled to real size and standing on the ground. Its "
      "author and license are recorded in the file.",
      params={
          "query": P_str("what to search for, in a few words (e.g. 'red sports car')"),
          "name": P_str("name for the imported model in the scene"),
          "size": P_num("real-world size of its LONGEST side in meters (0 = keep the file's "
                        "size)", 0.0, 0.0, 1000.0),
          "location": P_vec("where its bottom center goes [x, y, z] in meters", (0, 0, 0)),
          "asset": P_internal("the library model chosen while planning"),
          "candidates": P_internal("every model found, for the thumbnail picker"),
      }, creates=True,
      confirm="Downloads a model from the internet — check its license before you run it")
def t_import_asset(a, st):
    cfg = cfg_from_prefs()
    try:
        asset = json.loads(a["asset"])
        asset["title"]
    except (ValueError, KeyError, TypeError):
        raise ToolError("No library model was chosen for this step; plan it again")
    main = asset_ready(cfg, asset)
    if not main:
        raise ToolError(f"'{asset['title']}' isn't downloaded yet; press Run again")
    ensure_object_mode()
    before = set(bpy.data.objects)
    try:
        with _override():
            bpy.ops.import_scene.gltf(filepath=main)
    except RuntimeError as e:
        raise ToolError(f"Blender couldn't import '{asset['title']}': {e}")
    new = [o for o in bpy.data.objects if o not in before]
    dropped = 0
    if not cfg.get("keep_imported_cameras"):
        for o in [o for o in new if o.type in ('CAMERA', 'LIGHT')]:
            bpy.data.objects.remove(o, do_unlink=True)
            dropped += 1
        new = [o for o in new if _alive(o)]
    geo = [o for o in new if o.type in _GEOMETRY_TYPES]
    if not geo:
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
        raise ToolError(f"'{asset['title']}' contained no geometry")
    name = a["name"].strip() or asset["title"]
    coll = bpy.data.collections.new(name)
    _collection().children.link(coll)
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = 'PLAIN_AXES'
    coll.objects.link(root)
    _view_layer().update()
    for o in new:
        _move_to_collection(o, coll)
        if o.parent is None or o.parent not in new:
            mw = o.matrix_world.copy()
            o.parent = root
            o.matrix_world = mw
    _view_layer().update()
    for m in {sl.material for o in geo for sl in getattr(o, "material_slots", []) if sl.material}:
        _show_textures_in_solid_view(m)
    subject, bases = _split_base_pieces(geo)
    for b in bases:
        b["v12_base_piece"] = True  # left out of size, placement and framing measurements
    lo, hi = _group_box(subject)
    longest = max(hi - lo)
    if a["size"] > 0 and longest > 1e-9:
        f = a["size"] / longest
        root.scale = (f, f, f)
        _view_layer().update()
        lo, hi = _group_box(subject)
    target = Vector(a["location"])
    root.location += target - Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    _view_layer().update()
    lo, hi = _group_box(subject)
    meta = {k: asset.get(k) for k in _ASSET_KEYS}
    root["v12_asset"] = json.dumps(meta)
    credit = (f"{name}: \"{asset['title']}\" by {asset['author']}, from "
              f"{asset['source_label']} ({asset.get('page', '')}), license "
              f"{asset.get('license_label', asset.get('license'))} "
              f"{asset.get('license_url', '')}. Imported and resized with V12 Assistant.")
    if asset["source"] == "sketchfab":
        credit += " Model provided by Sketchfab."
    elif asset["source"] == "polypizza":
        credit += " Via poly.pizza."
    elif asset["source"] == "icosa":
        credit += " Via icosa.gallery."
    _add_credit(credit)
    if cfg.get("mark_as_asset", True):
        try:
            coll.asset_mark()
            ad = coll.asset_data
            ad.description = f"\"{asset['title']}\" by {asset['author']} ({asset['source_label']})"
            ad.author = str(asset["author"])[:60]
            ad.license = str(asset.get("license_label", ""))[:60]
            ad.copyright = str(asset.get("page", ""))[:60]
            for t in (asset.get("tags") or [])[:6]:
                ad.tags.new(str(t)[:60], skip_if_exists=True)
        except Exception:
            traceback.print_exc()
    faces = sum(len(o.data.polygons) for o in geo if o.type == 'MESH' and _alive(o))
    size = hi - lo
    notes = []
    if dropped:
        notes.append(f"left out {dropped} camera(s)/light(s) that came with it")
    if bases:
        notes.append("kept " + ", ".join(f"'{b.name}'" for b in bases) +
                     ", which looks like a ground or display piece; delete it if unwanted")
    msg = (f"Imported \"{asset['title']}\" by {asset['author']} ({asset['source_label']}, "
           f"{asset.get('license_label', '')}) as '{root.name}': {size.x:.2f} x {size.y:.2f} x "
           f"{size.z:.2f} m, {faces:,} faces")
    if notes:
        msg += "; " + "; ".join(notes)
    return msg, root


# --- vehicle rig ------------------------------------------------------------------------


TOOLS["import_asset"]["prepare"] = prepare_import_asset
TOOLS["import_asset"]["downloads"] = True
