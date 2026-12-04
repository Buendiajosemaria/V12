"""The scene as the planner sees it: a text snapshot of every object
(scene_snapshot), a detailed summary of the objects a request names,
and a rendered picture of them.
"""

import base64
import json
import math
import os
import re
import traceback

import bpy

from ..core.logs import log
from ..core.threads import _call_on_main
from ..core.blender import (
    _dir_vector, _hierarchy_bbox, _override, _place_and_aim, _scene, _view_layer, _views_dir,
)
from ..core.describe import (
    _color_name, _lend_true_colors, _material_desc, _return_colors, _top_level,
)
from ..services.libraries import _safe_name
from ..parts.skin import _skin_shares, _skin_survey, _skin_words
from ..parts.finder import (
    _group_desc, _majority_material, _matching_groups, _material_names, ORIG_KEY,
    _part_candidates, _part_meshes, _part_regions, _region_area,
)
from ..tools.geometry_nodes import _modifier_lines
from ..tools.rendering import _render_words
from ..tools.vehicles import DIST_PATH, _fcurve, _fps, STEER_PATH
from .prompts import _is_top


# --- what an object is made of: a dossier for the planner -------------------------------------
# The planner used to see one line per object (name, type, position). The dossier is what a
# person reads off Blender before texturing something: how big it is, which meshes it has,
# which of them are outer skin, what each is made of (materials, loose pieces, sections), the
# names its author left (materials, images, vertex groups), its UV maps, modifiers, rig and
# animation. All of it is computed from the file, nothing is guessed.
MAX_DOSSIERS = 12


def _uv_health(o):
    """The state of a mesh's active UV map in a few words ('' if there is none or it can't be
    read): how much of the texture square it fills, whether it is collapsed, overlapping or
    outside the square, and how evenly it is scaled. Measured, and fast enough (numpy, no
    bmesh) to be part of what the planner reads about every mesh."""
    me = o.data
    layer, n = me.uv_layers.active, len(me.polygons)
    if layer is None or not n or n > 400_000:
        return ""
    import numpy as np
    try:
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        start = np.empty(n, dtype=np.int32)
        total = np.empty(n, dtype=np.int32)
        area3 = np.empty(n, dtype=np.float32)
        me.polygons.foreach_get("loop_start", start)
        me.polygons.foreach_get("loop_total", total)
        me.polygons.foreach_get("area", area3)
    except (RuntimeError, TypeError, ValueError):
        return ""
    if n > 1 and not bool(np.all(np.diff(start) > 0)):
        return ""
    uv = uv.reshape(-1, 2).astype(np.float64)
    nxt = np.arange(len(uv)) + 1
    nxt[start + total - 1] = start
    cross = uv[:, 0] * uv[nxt, 1] - uv[nxt, 0] * uv[:, 1]
    a = np.abs(np.add.reduceat(cross, start)) / 2
    surface = float(area3.sum())
    if surface <= 0:
        return ""
    flat = float(area3[a < 1e-10].sum()) / surface
    if flat > 0.5:
        return (f"UNUSABLE: {flat:.0%} of the surface is squeezed to a point or a line in it, "
                "so an image texture can't show there; it needs unwrapping")
    off = ((uv < -1e-4) | (uv > 1.0001)).any(axis=1).astype(np.int8)
    outside = float(area3[np.maximum.reduceat(off, start) > 0].sum()) / surface
    used = float(a.sum())
    ok = (area3 > 1e-12) & (a >= 1e-10)
    ratio = a[ok] / area3[ok]
    cv = float(ratio.std() / ratio.mean()) if len(ratio) and ratio.mean() > 0 else 0.0
    words = [f"fills {used:.0%} of the texture square" if used <= 1.05 else
             f"its faces add up to {used:.1f}x the texture square, so they overlap or repeat "
             "the texture"]
    if outside > 0.02:
        words.append(f"{outside:.0%} of the surface lies outside the 0-1 square")
    if flat > 0.02:
        words.append(f"{flat:.0%} of the surface has no area in it")
    words.append("evenly scaled" if cv < 0.35 else "unevenly scaled" if cv < 0.8 else
                 "very unevenly scaled (textures will look stretched)")
    return ", ".join(words)


def _mesh_data_line(o):
    """The mesh-data facts of one mesh that matter for texturing and UV work."""
    me = o.data
    bits = [f"{len(me.polygons):,} faces"]
    if me.uv_layers:
        try:
            health = _uv_health(o)
        except Exception:
            traceback.print_exc()
            health = ""
        active = me.uv_layers.active.name if me.uv_layers.active else ""
        bits.append("UV map" + ("s" if len(me.uv_layers) > 1 else "") + " " +
                    ", ".join(f"'{l.name}'" for l in me.uv_layers[:3]) +
                    (f" ({'the active one, ' + repr(active) + ', ' if len(me.uv_layers) > 1 else ''}"
                     f"{health})" if health else ""))
    else:
        bits.append("NO UV map")
    slots = [m.name for m in me.materials if m is not None]
    if len(slots) > 1:
        bits.append(f"{len(slots)} materials (" + ", ".join(f"'{n}'" for n in slots[:4]) +
                    ("…" if len(slots) > 4 else "") + ")")
    if o.vertex_groups:
        bits.append(f"{len(o.vertex_groups)} vertex groups (" +
                    ", ".join(f"'{g.name}'" for g in o.vertex_groups[:5]) +
                    ("…" if len(o.vertex_groups) > 5 else "") + ")")
    if o.modifiers:
        bits.append("modifiers: " + ", ".join(m.type.lower() for m in o.modifiers[:4]))
    if me.shape_keys is not None:
        bits.append(f"{len(me.shape_keys.key_blocks)} shape keys")
    if me.color_attributes:
        bits.append("has vertex colours")
    return f"{o.name}: " + "; ".join(bits)


def _object_dossier(top):
    """Plain-text description of one top-level object and what it is made of ('' if it has no
    mesh). Main thread."""
    meshes = _part_meshes(top)
    if not meshes:
        return ""
    lo, hi = _hierarchy_bbox(top)
    size = hi - lo
    nf = sum(len(o.data.polygons) for o in meshes)
    head = (f"{top.name}: {size.x:.2f} x {size.y:.2f} x {size.z:.2f} m, {nf:,} faces in "
            f"{len(meshes)} mesh{'es' if len(meshes) != 1 else ''}")
    notes = []
    if top.type == 'ARMATURE':
        notes.append("rigged as a vehicle" if top.get("v12_rig") else "has an armature")
    elif any(m.type == 'ARMATURE' for o in meshes for m in o.modifiers):
        notes.append("deformed by an armature")
    if any(getattr(o.animation_data, "action", None) is not None
           for o in [top, *top.children_recursive] if o.animation_data):
        notes.append("animated")
    if any(ORIG_KEY in o.keys() for o in meshes):
        notes.append("V12 has changed its materials (the originals can be restored)")
    if any(m is not None and m.get("v12_stripes") for o in meshes for m in o.data.materials):
        notes.append("has V12 stripes")
    lines = [head + (" (" + "; ".join(notes) + ")" if notes else "")]
    try:
        regions = _part_regions(top)
    except Exception:
        traceback.print_exc()
        regions = []
    if regions:
        kind = "parts" if any(r.get("of") for r in regions) else \
            "meshes" if len(meshes) > 1 else \
            {"slot": "materials", "piece": "separate pieces", "seg": "sections of one surface",
             "group": "vertex groups"}.get(
                regions[0]["id"].partition("#")[2].rstrip("0123456789"), "parts")
        # matching parts (4 tyres, 40 bolts) are one line, like the choices Jev gets
        groups = sorted(_matching_groups(regions),
                        key=lambda g: -sum(_region_area(m) for m in g["members"]))
        lines.append(f"  Its parts ({len(regions)} {kind}"
                     + (f", {len(groups)} kinds" if len(groups) != len(regions) else "") + "):")
        for g in groups[:8]:
            d = _group_desc(g["members"])
            if len(d) > 320:  # shorten the measurements, never what it currently looks like
                facts, sep, look = d.partition("; currently ")
                d = facts[:max(120, 318 - len(sep) - len(look))] + "…" + sep + look
            lines.append("  - " + d)
        if len(groups) > 8:
            lines.append(f"  - … and {len(groups) - 8} smaller kinds")
    else:
        o = meshes[0]
        m = _majority_material(o)
        look = (_material_desc(o, short=True, mat=m) + _material_names(m)) if m else \
            "no material"
        lines.append(f"  One piece that doesn't split into parts; currently {look}")
    lines.append("  Mesh data: " + " | ".join(_mesh_data_line(o) for o in meshes[:5])
                 + (f" | … {len(meshes) - 5} more" if len(meshes) > 5 else ""))
    try:
        lines += _modifier_lines(meshes)
    except Exception:
        traceback.print_exc()
    return "\n".join(lines)


def _focus_names(scene, text, limit=3):
    """Which objects a request or step is about: the ones it names; else the selected or
    active one; else the only one there is."""
    dossiers = scene.get("_dossier") or {}
    if not dossiers:
        return []
    low = " " + re.sub(r"[^a-z0-9]+", " ", (text or "").lower()) + " "
    hits = []
    for key, d in dossiers.items():
        name = re.sub(r"[^a-z0-9]+", " ", key).strip()
        words = [w for w in name.split() if len(w) >= 3 and not w.isdigit()]
        if f" {name} " in low:
            hits.append((0, key))
        elif words and all(f" {w}" in low for w in words):
            hits.append((1, key))
        elif any(f" {w} " in low or f" {w}s " in low for w in words):
            hits.append((2, key))
    if hits:
        return [k for _, k in sorted(hits)][:limit]
    top_of = scene.get("_top_of", {})
    chosen = [top_of.get(n.lower()) for n in
              ([scene.get("active_object")] if scene.get("active_object") else []) +
              list(scene.get("selected") or [])]
    chosen = list(dict.fromkeys(k for k in chosen if k in dossiers))
    if chosen:
        return chosen[:limit]
    return list(dossiers)[:1] if len(dossiers) == 1 else []


def _dossier_text(scene, text, limit=3):
    names = _focus_names(scene, text, limit)
    if not names:
        return ""
    return ("\n\nWhat the objects this is about are made of (measured from the file):\n" +
            "\n".join(scene["_dossier"][n] for n in names))


def render_object_look(top, res=512):
    """Main thread. One picture of the object ALONE as it looks now (its own materials and
    textures, evenly lit), from the front-left and above: so a model that can see gets to
    look at what it is planning for. The user's scene, view and data are not touched."""
    meshes = _part_meshes(top)
    if not meshes:
        return None
    tmp = bpy.data.scenes.new("V12 Look")
    world = cam_data = cam = None
    linked, lent = [], []
    try:
        for o in meshes:
            tmp.collection.objects.link(o)
            linked.append(o)
        lent = _lend_true_colors({sl.material for o in meshes for sl in o.material_slots
                                  if sl.material})
        lo, hi = _hierarchy_bbox(top)
        center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.01)
        world = bpy.data.worlds.new("V12 Look")
        world.color = (0.75, 0.75, 0.78)
        tmp.world = world
        tmp.render.engine = 'BLENDER_WORKBENCH'
        sh = tmp.display.shading
        sh.light, sh.color_type = 'STUDIO', 'TEXTURE'
        sh.show_object_outline, sh.show_cavity = False, True
        tmp.render.resolution_x = tmp.render.resolution_y = int(res)
        tmp.render.resolution_percentage = 100
        tmp.render.film_transparent = False
        tmp.render.image_settings.file_format = 'PNG'
        tmp.render.image_settings.color_mode = 'RGB'
        cam_data = bpy.data.cameras.new("V12 Look")
        cam = bpy.data.objects.new("V12 Look", cam_data)
        tmp.collection.objects.link(cam)
        tmp.camera = cam
        cam_data.lens = 50
        dist = radius / math.sin(0.85 * math.atan(cam_data.sensor_width / (2 * cam_data.lens)))
        cam_data.clip_start = max(0.001, (dist - radius * 1.5) * 0.5)
        cam_data.clip_end = dist + radius * 4
        _place_and_aim(cam, center + _dir_vector(-40, 30) * dist, center)
        folder = os.path.join(_views_dir(), "parts")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{_safe_name(top.name)}_look.png")
        tmp.render.filepath = path
        with _override():
            bpy.ops.render.render(write_still=True, scene=tmp.name)
        with open(path, "rb") as f:
            return {"label": f"'{top.name}' alone, as it looks now, from the front-left and "
                             "above", "path": path,
                    "b64": base64.b64encode(f.read()).decode("ascii")}
    finally:
        _return_colors(lent)
        for o in linked:
            try:
                tmp.collection.objects.unlink(o)
            except RuntimeError:
                pass
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        if cam_data is not None:
            bpy.data.cameras.remove(cam_data)
        bpy.data.scenes.remove(tmp)
        if world is not None:
            bpy.data.worlds.remove(world)


def _planner_look(cfg, scene, prompt, report):
    """A picture of the object the request is about, for a planner that can see ([] if that
    is off, there is no clear object, or it can't be rendered)."""
    if not cfg.get("vision_planner", True) or not cfg.get("part_views", True):
        return [], ""
    names = _focus_names(scene, prompt, 1)
    if not names:
        return [], ""
    name = (scene.get("_parts", {}).get(names[0]) or {}).get("name") or \
        next((n for n in scene.get("_all_names", []) if n.lower() == names[0]), None)
    if not name:
        return [], ""
    res = int(min(640, max(320, cfg.get("view_res", 768))))

    def render():
        top = bpy.data.objects.get(name)
        return render_object_look(top, res) if top is not None else None
    try:
        if report:
            report(f"Rendering '{name}' for the planner to look at…")
        view = _call_on_main(render)
    except Exception as e:
        log(f"VIEW the look of '{name}' couldn't be rendered ({type(e).__name__}: {e})")
        return [], ""
    if not view:
        return [], ""
    return [view["b64"]], f"\n\nThe picture shows {view['label']}."


def _outliner_lines(sc, limit=14):
    """The collection tree as the Outliner shows it, one line per collection that holds
    anything: 'Props > Kitchen: 12 objects (hidden in renders)'. [] for a file that only has
    the default collection."""
    lines = []

    def walk(col, path, shut):
        for c in col.children:
            here = path + [c.name]
            off = shut or c.hide_render
            n = len(c.objects)
            if n and len(lines) < limit:
                lines.append(" > ".join(here) + f": {n} object{'s' if n != 1 else ''}"
                             + (" (hidden in renders)" if off else ""))
            walk(c, here, off)
    walk(sc.collection, [], False)
    if len(lines) == 1 and not sc.collection.objects and "hidden" not in lines[0]:
        return []  # everything in one collection: nothing to tell
    if sc.collection.objects and lines:
        n = len(sc.collection.objects)
        lines.insert(0, f"(not in any collection): {n} object{'s' if n != 1 else ''}")
    return lines


def _world_words(sc):
    """What lights the scene besides its lamps: the world's colour or sky picture."""
    w = sc.world
    if w is None:
        return "none (black background, no light from the surroundings)"
    nt = getattr(w, "node_tree", None)
    if nt is not None:
        for n in nt.nodes:
            if n.type == 'TEX_ENVIRONMENT' and n.image is not None and any(
                    o.is_linked for o in n.outputs):
                return f"sky picture '{n.image.name}'"
            if n.type == 'TEX_SKY' and any(o.is_linked for o in n.outputs):
                return "procedural sky"
        bg = next((n for n in nt.nodes if n.type == 'BACKGROUND'), None)
        if bg is not None and not bg.inputs["Color"].is_linked:
            c = bg.inputs["Color"].default_value
            return (f"plain {_color_name(c[:3])} background, strength "
                    f"{bg.inputs['Strength'].default_value:g}")
        return "custom world nodes"
    return f"plain {_color_name(tuple(w.color))} background"


def scene_snapshot():
    """Capture what the planner needs. Main thread only. Big imported models can have hundreds
    of parts, so rigs, cameras and lights always come first, each top-level object is listed
    once with a count of its parts, and only then are single parts added (up to a cap).
    '_all_names' is for code checks only and is never sent to a model."""
    sc, vl = _scene(), _view_layer()
    allo = list(sc.objects)

    def entry(o):
        e = {"name": o.name, "type": o.type.lower(),
             "location": [round(x, 2) for x in o.matrix_world.translation]}
        where = [c.name for c in o.users_collection if c != sc.collection]
        if where:
            e["collection"] = where[0]
        try:
            unseen = [w for w, off in (("viewport", o.hide_get() or o.hide_viewport),
                                       ("renders", o.hide_render)) if off]
        except RuntimeError:
            unseen = []
        if unseen:
            e["hidden"] = " and ".join(unseen)
        if o.type == 'LIGHT':
            e["detail"] = f"{o.data.type.lower()} light, strength {o.data.energy:g}"
        elif o.type == 'CAMERA':
            e["detail"] = f"{o.data.lens:g} mm" + (", the active camera" if sc.camera == o
                                                   else "")
        elif o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection:
            e["detail"] = f"an instance of the collection '{o.instance_collection.name}'"
        if o.get("v12_stripe_frame"):
            e["note"] = ("only a guide for nudging the stripes sideways or along; moving it "
                         "does NOT change which surfaces are striped. To fix stripes, add them "
                         "again")
        return e
    kind = {'ARMATURE': 0, 'CAMERA': 1, 'LIGHT': 2}
    tops = sorted((o for o in allo if _is_top(o) or o.type in kind),
                  key=lambda o: kind.get(o.type, 3))
    owner = {}  # each part belongs to its nearest top-level ancestor
    for o in allo:
        if _is_top(o) or o.type in kind:
            continue
        p = o.parent
        while p is not None and not _is_top(p):
            p = p.parent
        if p is not None:
            owner.setdefault(p.name, []).append(o)
    listed, objs = set(), []
    for o in tops:
        e = entry(o)
        parts = owner.get(o.name, [])
        if parts:
            e["parts"] = len(parts)
            e["part_examples"] = [c.name for c in parts[:6]]
            pm = [c for c in parts if c.type == 'MESH' and not c.get("v12_base_piece")
                  and len(c.data.polygons)]
            if 2 <= len(pm) <= 12:  # what each piece is, geometrically: outer shell or hidden
                try:
                    sv = _skin_survey(pm)
                    sh = _skin_shares(sv) if sv else {}
                    e["pieces"] = [f"{c.name} = {_skin_words(*sh[c.name])}" for c in pm
                                   if c.name in sh]
                except Exception:
                    traceback.print_exc()
        objs.append(e)
        listed.add(o.name)
    cap = max(80, len(objs))
    for o in allo:
        if len(objs) >= cap:
            break
        if o.name not in listed:
            objs.append(entry(o))
            listed.add(o.name)
    rigs = []
    for a in (o for o in allo if o.type == 'ARMATURE' and o.get("v12_rig")):
        try:
            info = json.loads(a["v12_rig"])
        except ValueError:
            continue
        keyed = [w for w, path in (("steering", STEER_PATH), ("driving", DIST_PATH))
                 if _fcurve(a, path, -1) is not None]
        rigs.append({"rig": a.name, "vehicle": info.get("vehicle"),
                     "wheels": [w["bone"] for w in info.get("wheels", [])],
                     "steering_bones": bool(info.get("steering")),
                     "animated": ", ".join(keyed) or "not yet",
                     "how_to_animate": f"one step per motion, e.g. 'Animate {a.name} steering "
                                       f"left, then right' or 'Drive {a.name} 10 m forward'"})
    active = vl.objects.active
    selected = [o.name for o in vl.objects if o.select_get()][:20]
    parts, top_of = {}, {}
    for o in allo:
        t = _top_level(o)
        top_of[o.name.lower()] = t.name.lower()
    for t in [o for o in allo if o.parent is None][:40]:
        try:
            cands = _part_candidates(t)
        except Exception:
            traceback.print_exc()
            cands = []
        if cands:
            parts[t.name.lower()] = {"name": t.name, "cands": cands}
    dossier = {}
    for t in [o for o in allo if o.parent is None][:40]:
        if len(dossier) >= MAX_DOSSIERS:
            break
        try:
            d = _object_dossier(t)
        except Exception:
            traceback.print_exc()
            d = ""
        if d:
            dossier[t.name.lower()] = d
    out = {"active_object": active.name if active else None, "selected": selected,
           "object_count": len(allo), "objects": objs, "_dossier": dossier,
           "outliner": _outliner_lines(sc), "world": _world_words(sc),
           "frame_range": [sc.frame_start, sc.frame_end], "fps": round(_fps(), 3),
           "render_engine": sc.render.engine, "render": _render_words(sc),
           "_all_names": [o.name for o in allo],
           "_parts": parts, "_top_of": top_of}
    if rigs:
        out["vehicle_rigs"] = rigs
    if len(objs) < len(allo):
        out["note"] = (f"{len(allo) - len(objs)} more objects are parts of the listed ones and "
                       "aren't shown")
    return out


def _llm_scene(scene, limit=40):
    """The snapshot as models see it: code-only keys removed and one short line per object
    (JSON with coordinate arrays costs the local model ~3x the tokens)."""
    out = {k: v for k, v in scene.items() if not k.startswith("_") and k not in
           ("objects", "note") and not (k == "outliner" and not v)
           and not (k == "render_engine" and scene.get("render"))}
    lines = []
    for o in scene["objects"][:limit]:
        line = f"{o['name']} ({o['type']}"
        if o.get("parts"):
            line += f", {o['parts']} parts, e.g. " + ", ".join(o.get("part_examples", [])[:3])
        if o.get("detail"):
            line += ", " + o["detail"]
        loc = ", ".join(f"{x:g}" for x in o["location"])
        lines.append(line + f") at ({loc})"
                     + (f", in collection '{o['collection']}'" if o.get("collection") and
                        scene.get("outliner") else "")
                     + (f", HIDDEN in {o['hidden']}" if o.get("hidden") else "")
                     + (f" [{o['note']}]" if o.get("note") else "")
                     + ("; its pieces: " + "; ".join(o["pieces"]) if o.get("pieces") else ""))
    out["objects"] = lines
    hidden = scene.get("object_count", len(scene["objects"])) - len(lines)
    if hidden > 0:
        out["note"] = (f"{hidden} more objects aren't listed (mostly parts of the listed "
                       "ones); any object name the user gives still exists")
    return out
