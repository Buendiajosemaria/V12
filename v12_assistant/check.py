"""The visual check after a plan runs, and fix plans.

On the main thread: scene_facts measures the scene and capture_views renders
labelled pictures. In the background: the planner writes yes/no questions
(CHECKS_SYSTEM), Jev answers them from the pictures (judge_checks), and plan_fix
plans new steps for the questions that failed (FIX_SYSTEM).
"""

import base64
import json
import math
import os
import re
import time
import traceback

import bpy
from mathutils import Matrix, Vector

from .core.errors import ServiceError, ToolError
from .core.blender import (
    _dir_vector, _GEOMETRY_TYPES, _hierarchy_bbox, _override, _place_and_aim, _scene, _view_layer,
    _views_dir, _world_bbox,
)
from .core.describe import (
    _alive, _box_gap, _box_overlap, _camera_view_of, _has_geometry, _has_shader_pattern,
    _is_ground_like, _lend_true_colors, _material_desc, _renders, _return_colors, _support_text,
    _top_level,
)
from .services.llm import jev_ask, llm_json
from .parts.skin import _skin_shares, _skin_survey, _skin_words
from .parts.finder import _part_regions
from .tools.rendering import _render_words, _side_name
from .tools.uv import _uv_summary
from .tools.vehicles import _vehicle_motion_text
from .planning.prompts import _capabilities_text
from .planning.scene_view import _world_words
from .planning.router import request_parts, route_steps


def scene_facts(focus=()):
    """Exact, plain-text measurements of the scene for the checks. Main thread only."""
    _view_layer().update()
    sc = _scene()
    focus = [o for o in focus if o is not None and _alive(o)]
    focus_roots = {_top_level(o) for o in focus}
    roots = [o for o in sc.objects if o.parent is None and _has_geometry(o) and _renders(o)]
    boxes = {o: _hierarchy_bbox(o) for o in roots}
    # Changed objects first, then the nearest ones: in a big scene only 25 are listed.
    fb = [boxes[o] for o in roots if o in focus_roots]
    fc = sum(((b[0] + b[1]) / 2 for b in fb), Vector()) / len(fb) if fb else None
    roots.sort(key=lambda o: (o not in focus_roots,
                              ((boxes[o][0] + boxes[o][1]) / 2 - fc).length if fc else 0,
                              o.name))
    lines = ["Units: meters. Z is up; the ground is z = 0. Front = -Y, back = +Y, "
             "left = -X, right = +X. Size = width (X) x length (Y) x height (Z)."]
    lines.append("Objects:" if roots else "Objects: none that render.")
    for o in roots[:25]:
        lo, hi = boxes[o]
        size, c = hi - lo, (lo + hi) / 2
        parts = [x for x in o.children_recursive if x.type in _GEOMETRY_TYPES and _renders(x)]
        kind = f"group of {len(parts)} parts" if o.type == 'EMPTY' else \
            f"rig carrying {len(parts)} parts" if o.type == 'ARMATURE' else _material_desc(o)
        if o.type in ('EMPTY', 'ARMATURE'):
            body = [x for x in parts if x.type == 'MESH' and not x.get("v12_base_piece")]
            if body:  # the look of a group is the look of its biggest part
                def _volume(x):
                    d = _world_bbox(x)[1] - _world_bbox(x)[0]
                    return max(d.x, 1e-4) * max(d.y, 1e-4) * max(d.z, 1e-4)
                main = max(body, key=_volume)
                kind += f", mostly {_material_desc(main, short=True)}"
        holder = next((x for x in [o, *o.children_recursive] if x.get("v12_asset")), None)
        if holder is not None:
            try:
                am = json.loads(holder["v12_asset"])
                kind += f", library model \"{am['title']}\" by {am['author']}"
            except (ValueError, KeyError):
                pass
        tag = ", just changed" if o in focus_roots else ""
        others = [(x, boxes[x]) for x in roots if x is not o]
        rel = [_support_text(o, boxes[o], others)]
        for x, b in others:
            ov = _box_overlap(boxes[o], b)
            if min(ov) > 0.05 * max(min(size), 0.1) and not _is_ground_like(b) and \
                    not _is_ground_like(boxes[o]):
                rel.append(f"intersects {x.name}")
        lines.append(f"- {o.name} ({kind}{tag}): size {size.x:.2f} x {size.y:.2f} x "
                     f"{size.z:.2f}, center ({c.x:.2f}, {c.y:.2f}, {c.z:.2f}), bottom z "
                     f"{lo.z:.2f}, top z {hi.z:.2f}; {'; '.join(rel[:3])}.")
        based = [x for x in parts if x.get("v12_base_piece")]
        parts = [x for x in parts if not x.get("v12_base_piece")]
        if o in focus_roots and len([x for x in [o, *parts] if x.type == 'MESH']) == 1:
            try:  # one mesh holding several pieces / materials: describe each one
                for r in _part_regions(o)[:8]:
                    lines.append(f"  - {r['desc']}.")
            except Exception:
                pass
        for x in based:
            lines.append(f"  - {x.name}: a ground/display piece that came with the model (not "
                         "counted in its size).")
        if o in focus_roots and len(parts) > 1:
            skin = {}
            try:
                sv = _skin_survey([x for x in parts if x.type == 'MESH'])
                skin = _skin_shares(sv) if sv else {}
            except Exception:
                traceback.print_exc()
            pboxes = {x: _world_bbox(x) for x in parts[:16]}
            for x, b in pboxes.items():
                near = min(((y, _box_gap(b, bb)) for y, bb in pboxes.items() if y is not x),
                           key=lambda t: t[1])
                ps = b[1] - b[0]
                tol = max(0.005, 0.02 * max(ps))
                link = f"touches {near[0].name}" if near[1] <= tol else \
                    f"DETACHED: {near[1]:.2f} m from the nearest part ({near[0].name})"
                lines.append(f"  - part {x.name} ({_material_desc(x)}): size {ps.x:.2f} x "
                             f"{ps.y:.2f} x {ps.z:.2f}, bottom z {b[0].z:.2f}; "
                             + (f"{_skin_words(*skin[x.name])}; " if x.name in skin else "")
                             + f"{link}.")
    uvm = [o for o in focus if o.type == 'MESH' and o.data.uv_layers and
           len(o.data.polygons) <= 60000][:6]
    if uvm:
        lines.append("UV maps of the changed meshes (the active map):")
        for o in uvm:
            lines.append(f"- {o.name}, map '{o.data.uv_layers.active.name}': {_uv_summary(o)}.")
    cams = [o for o in sc.objects if o.type == 'CAMERA']
    if cams:
        lines.append("Cameras (what each one sees):")
        targets = [o for o in roots if not _is_ground_like(boxes[o])][:5]
        subject = targets[0] if targets else None
        azimuths = []
        for cam in cams[:6]:
            p = cam.matrix_world.translation
            seen = []
            where = ""
            if subject is not None:
                cc = (boxes[subject][0] + boxes[subject][1]) / 2
                v = p - cc
                az = math.degrees(math.atan2(v.x, -v.y))
                el = math.degrees(math.atan2(v.z, math.hypot(v.x, v.y)))
                azimuths.append(az)
                where = (f" looks at {subject.name} from the {_side_name(az)} "
                         f"({el:.0f}° {'above' if el >= 0 else 'below'}), {v.length:.1f} m away;")
            for t in targets:
                status, span = _camera_view_of(cam, boxes[t])
                extra = f", spans {min(span, 9.99):.0%} of the frame" if "in frame" in status \
                    and "not" not in status else ""
                seen.append(f"{t.name} {status}{extra}")
            active = ", active" if sc.camera == cam else ""
            lens = f"{cam.data.lens:g} mm" if cam.data.type == 'PERSP' else cam.data.type.lower()
            lines.append(f"- {cam.name} ({lens}{active}) at ({p.x:.1f}, {p.y:.1f}, {p.z:.1f}):"
                         f"{where} " + ("; ".join(seen) or "nothing to see") + ".")
        if len(azimuths) >= 2:
            a = sorted(x % 360 for x in azimuths)
            gaps = [(a[(i + 1) % len(a)] - a[i]) % 360 for i in range(len(a))]
            arc = 360 - max(gaps) if max(gaps) > 0 else 0
            sides = sorted({_side_name(x) for x in azimuths})
            note = "all from the SAME side" if arc < 20 else \
                "spread around it" if arc >= 180 else "within one part of the circle"
            lines.append(f"Camera spread around {subject.name}: their directions cover {arc:.0f}° "
                         f"of the circle ({note}; sides: {', '.join(sides)}).")
        lenses = [c.data.lens for c in cams[:6] if c.data.type == 'PERSP']
        if len(lenses) >= 2:
            diff = "all different" if len(set(round(x) for x in lenses)) == len(lenses) else \
                "some are the SAME"
            lines.append("Focal lengths: " + ", ".join(f"{x:g} mm" for x in lenses) +
                         f" ({diff}).")
    rigs = [o for o in sc.objects if o.type == 'ARMATURE' and o.get("v12_rig")]
    if rigs:
        lines.append("Rigs:")
        for r in rigs[:6]:
            try:
                info = json.loads(r["v12_rig"])
            except ValueError:
                continue
            wl = "; ".join(f"{w['bone']} (radius {w['radius']:.2f} m)" for w in info["wheels"])
            lines.append(f"- {r.name} rigs {info['vehicle']}: {len(r.data.bones)} bones; wheels "
                         f"{wl}; steering {'yes' if info['steering'] else 'no'}; front "
                         f"{info['front']}. Animation: {_vehicle_motion_text(r)}.")
    lights = [o for o in sc.objects if o.type == 'LIGHT']
    if lights:
        lines.append("Lights:")
        ref = next((o for o in roots if not _is_ground_like(boxes[o])), None)
        for li in lights[:8]:
            p = li.matrix_world.translation
            dist = ""
            if ref is not None:
                cc = (boxes[ref][0] + boxes[ref][1]) / 2
                dist = f", {(p - cc).length:.1f} m from {ref.name}"
            lines.append(f"- {li.name} ({li.data.type.lower()}, {li.data.energy:g} W) at "
                         f"({p.x:.1f}, {p.y:.1f}, {p.z:.1f}){dist}.")
    lines.append(f"Render settings (read from Blender): {_render_words(sc)}.")
    lines.append(f"World: {_world_words(sc)}.")
    return "\n".join(lines)


def _jev_size(w, h):
    """Jev needs every side 280-1568 px; scale up or down keeping the aspect ratio."""
    f = 1.0
    if min(w, h) < 300:
        f = 300 / min(w, h)
    if max(w, h) * f > 1568:
        f = 1568 / max(w, h)
    return max(280, int(round(w * f))), max(280, int(round(h * f)))


def capture_views(focus, cfg):
    """Render up to 4 labelled views. Returns [{label, path, b64, size}]. Main thread only.
    All render settings are restored afterwards; the temporary camera is removed."""
    sc = _scene()
    _view_layer().update()
    res = int(min(1568, max(320, cfg.get("view_res", 768))))
    max_views = int(min(4, max(1, cfg.get("max_views", 4))))
    focus = [o for o in focus if o is not None and _alive(o)]
    cams_touched = [o for o in focus if o.type == 'CAMERA']
    lights_touched = any(o.type == 'LIGHT' for o in focus)
    shader_made = any(_has_shader_pattern(m) for f in focus for o in [f, *f.children_recursive]
                      for m in getattr(getattr(o, "data", None), "materials", []) or [])
    roots = sorted({_top_level(o) for o in focus if _has_geometry(_top_level(o))},
                   key=lambda o: o.name)
    if not roots:
        roots = [o for o in sc.objects if o.parent is None and _has_geometry(o) and _renders(o)]
    boxes = [_hierarchy_bbox(o) for o in roots]
    if len(boxes) > 1 and any(not _is_ground_like(b) for b in boxes):
        boxes = [b for b in boxes if not _is_ground_like(b)]
    if not boxes:
        raise ToolError("there is nothing in the scene to look at")
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes), min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes), max(b[1].z for b in boxes)))
    center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.1)

    views = []
    if cams_touched:
        for cam in cams_touched[:max_views]:
            views.append(("camera", cam, f"View through camera '{cam.name}' "
                          f"({cam.data.lens:g} mm), exactly as it will render"))
    else:
        cam = sc.camera
        if cam is not None and _alive(cam) and any(
                "in frame" in _camera_view_of(cam, b)[0] and
                "not" not in _camera_view_of(cam, b)[0] for b in boxes):
            views.append(("camera", cam, f"View through the active camera '{cam.name}' "
                          f"({cam.data.lens:g} mm), exactly as it will render"))
        orbit = [("persp", -45, 25, "3/4 view from the front-left, slightly above"),
                 ("ortho", 0, 0, "Front view, orthographic: the scene's right side is on the "
                                 "right of the image"),
                 ("ortho", 90, 0, "Side view from the right, orthographic: the scene's front "
                                  "is on the LEFT of the image"),
                 ("ortho", 0, 90, "Top view, orthographic: the scene's front is at the bottom "
                                  "of the image")]
        if views:  # with a camera view, skip the front view
            orbit = [orbit[0], orbit[2], orbit[3]]
        for v in orbit:
            if len(views) >= max_views:
                break
            views.append(("orbit", v, v[3]))

    shading = sc.display.shading
    saved = {
        "engine": sc.render.engine, "rx": sc.render.resolution_x,
        "ry": sc.render.resolution_y, "pct": sc.render.resolution_percentage,
        "path": sc.render.filepath, "fmt": sc.render.image_settings.file_format,
        "mode": sc.render.image_settings.color_mode, "camera": sc.camera,
        "transparent": sc.render.film_transparent,
        "shading": {k: getattr(shading, k) for k in ("light", "color_type",
                                                     "show_object_outline", "show_cavity")},
    }
    try:
        saved["eevee_samples"] = sc.eevee.taa_render_samples
    except Exception:
        pass
    aspect = (saved["ry"] * sc.render.pixel_aspect_y) / max(1, saved["rx"] *
                                                             sc.render.pixel_aspect_x)
    folder, out, temp_cam, saved_active = _views_dir(), [], None, []
    temp_light, saved_world = None, None
    try:
        if lights_touched or shader_made:
            # Workbench ignores scene lights and shader-built patterns (stripes, procedural
            # textures): those need EEVEE to be seen
            for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
                try:
                    sc.render.engine = eng
                    break
                except TypeError:
                    continue
            try:
                sc.eevee.taa_render_samples = 16
            except Exception:
                pass
            temp_light, saved_world = _temp_lighting(sc)
        else:
            sc.render.engine = 'BLENDER_WORKBENCH'
            shading.light = 'STUDIO'
            shading.color_type = 'TEXTURE'  # textures where they exist, material color elsewhere
            shading.show_object_outline = True
            shading.show_cavity = True
            saved_active = _lend_true_colors(bpy.data.materials)
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = False
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_mode = 'RGB'
        for i, (kind, what, label) in enumerate(views):
            if kind == "camera":
                sc.camera = what
                w, h = _jev_size(res, res * aspect)
            else:
                if temp_cam is None:
                    data = bpy.data.cameras.new("V12 Check Camera")
                    temp_cam = bpy.data.objects.new("V12 Check Camera", data)
                    sc.collection.objects.link(temp_cam)
                proj, az, el, _ = what
                d = temp_cam.data
                if proj == "ortho":
                    d.type, d.ortho_scale = 'ORTHO', radius * 2.3
                    dist = radius * 4 + 1
                else:
                    d.type, d.lens, d.sensor_fit = 'PERSP', 50, 'AUTO'
                    dist = radius / math.sin(0.85 * math.atan(d.sensor_width / (2 * d.lens)))
                d.clip_start = max(0.01, (dist - radius * 1.5) * 0.5)
                d.clip_end = dist + radius * 4
                if el >= 89:  # straight down, image up = +Y (back of the scene)
                    temp_cam.matrix_world = Matrix.Translation(center + Vector((0, 0, dist)))
                else:
                    _place_and_aim(temp_cam, center + _dir_vector(az, el) * dist, center)
                sc.camera = temp_cam
                w = h = res
            sc.render.resolution_x, sc.render.resolution_y = w, h
            path = os.path.join(folder, f"view_{i + 1}.png")
            sc.render.filepath = path
            with _override():
                bpy.ops.render.render(write_still=True)
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            name = f"V12 View {i + 1}"
            img = bpy.data.images.get(name)
            if img is not None and bpy.path.abspath(img.filepath) == path:
                img.reload()
            else:
                img = bpy.data.images.load(path)
                img.name = name
            out.append({"label": label, "path": path, "b64": b64, "size": [w, h]})
    finally:
        sc.render.engine = saved["engine"]
        sc.render.resolution_x, sc.render.resolution_y = saved["rx"], saved["ry"]
        sc.render.resolution_percentage = saved["pct"]
        sc.render.filepath = saved["path"]
        sc.render.image_settings.file_format = saved["fmt"]
        sc.render.image_settings.color_mode = saved["mode"]
        sc.render.film_transparent = saved["transparent"]
        sc.camera = saved["camera"] if saved["camera"] is None or _alive(saved["camera"]) \
            else None
        for k, v in saved["shading"].items():
            setattr(shading, k, v)
        _return_colors(saved_active)
        if "eevee_samples" in saved:
            try:
                sc.eevee.taa_render_samples = saved["eevee_samples"]
            except Exception:
                pass
        if temp_cam is not None:
            data = temp_cam.data
            bpy.data.objects.remove(temp_cam, do_unlink=True)
            bpy.data.cameras.remove(data)
        _undo_temp_lighting(sc, temp_light, saved_world)
    return out


def _temp_lighting(sc):
    """EEVEE shows only real lights: a scene with none (e.g. a library model whose lights
    were left out) renders black. For the snapshot only, add a soft sun and lift a dark
    world. Returns what _undo_temp_lighting needs."""
    if any(o.type == 'LIGHT' and _renders(o) for o in sc.objects):
        return None, None
    ld = bpy.data.lights.new("V12 temporary sun", 'SUN')
    ld.energy, ld.angle = 3.0, math.radians(30)
    light = bpy.data.objects.new("V12 temporary sun", ld)
    light.rotation_euler = (math.radians(45), 0, math.radians(-35))
    sc.collection.objects.link(light)
    saved = {"world": sc.world}
    w = sc.world
    bg = None
    if w is not None and w.node_tree is not None:
        bg = next((n for n in w.node_tree.nodes if n.type == 'BACKGROUND'), None)
    if w is None or (bg is not None and not bg.inputs["Color"].is_linked and
                     max(bg.inputs["Color"].default_value[:3]) *
                     bg.inputs["Strength"].default_value < 0.25):
        if w is None:
            w = bpy.data.worlds.new("V12 temporary world")
            sc.world = w
            saved["created"] = w
            bg = next((n for n in w.node_tree.nodes if n.type == 'BACKGROUND'), None) \
                if w.node_tree else None
        if bg is not None:
            saved["bg"] = (bg, tuple(bg.inputs["Color"].default_value),
                           bg.inputs["Strength"].default_value)
            bg.inputs["Color"].default_value = (0.4, 0.4, 0.4, 1.0)
            bg.inputs["Strength"].default_value = 1.0
        else:
            saved["color"] = tuple(w.color)
            w.color = (0.4, 0.4, 0.4)
    return light, saved


def _undo_temp_lighting(sc, light, saved):
    if light is not None:
        data = light.data
        bpy.data.objects.remove(light, do_unlink=True)
        bpy.data.lights.remove(data)
    if not saved:
        return
    if "bg" in saved:
        bg, col, strength = saved["bg"]
        try:
            bg.inputs["Color"].default_value = col
            bg.inputs["Strength"].default_value = strength
        except ReferenceError:
            pass
    if "color" in saved and sc.world is not None:
        sc.world.color = saved["color"]
    sc.world = saved["world"]
    if "created" in saved:
        bpy.data.worlds.remove(saved["created"])


CHECKS_SYSTEM = """You write acceptance checks for a Blender scene that an assistant just \
changed. Return 2 to 6 checks. Each check has:
- question: a yes/no question whose answer is YES when the request was carried out well.
- tests: the exact words of the user's request that the question checks, or "sanity" for a \
physical sanity check.
Rules:
- One fact per question. Never join two things with "or".
- Test the OUTCOME the user asked for, not the current numbers. Never copy coordinates, sizes \
or other values from the measurements into a question.
  Bad: "Is Camera1 at (-5.8, -5.8, 3.0) with a 50 mm lens?"
  Good: "Do the three cameras have different focal lengths?"
  Good: "Do the cameras look at the Crate from clearly different directions?"
- Never add details the request didn't give (colors, sizes, positions, counts).
  Bad (request said "glossy metallic"): "Is the Crate's material glossy and metallic grey?"
  Good: "Is the Crate's material glossy and metallic?"
- At most 2 sanity checks, only for objects involved: things rest on what they should, the \
parts of one object touch each other, subjects are fully in frame for cameras meant to show \
them.
- Name objects as they are named in the scene."""

CHECK_SCHEMA = {"type": "object", "properties": {"checks": {
    "type": "array", "minItems": 1, "maxItems": 6, "items": {
        "type": "object", "properties": {"question": {"type": "string"},
                                         "tests": {"type": "string"}},
        "required": ["question", "tests"]}}}, "required": ["checks"]}

_COORDS = re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)")
_OR = re.compile(r"\bor\b", re.IGNORECASE)


def _check_issue(q):
    if _COORDS.search(q):
        return "copies coordinates from the measurements instead of testing the request"
    if _OR.search(q):
        return "asks two things joined by 'or'"
    return ""


def _parse_checks(out):
    items = []
    for it in out.get("checks") or []:
        if isinstance(it, str):
            q, t = it, ""
        elif isinstance(it, dict):
            q, t = str(it.get("question") or ""), str(it.get("tests") or "")
        else:
            continue
        q = " ".join(q.split())
        if q:
            items.append((q if q.endswith("?") else q + "?", t.strip()))
    return items


def _screen_checks(cfg, request, items, usage):
    """Drop checks that can't test the request. Code catches copied numbers and 'or'
    questions; Jev decides whether a check adds something the user never asked for."""
    kept, rejected, seen, sanity = [], [], set(), 0
    for q, t in items:
        if q.lower() in seen:
            continue
        seen.add(q.lower())
        issue = _check_issue(q)
        if issue:
            rejected.append((q, issue))
            continue
        is_sanity = t.lower().strip(" .\"'") == "sanity"
        if is_sanity:
            if sanity >= 2:
                rejected.append((q, "more than 2 sanity checks"))
                continue
            sanity += 1
        kept.append((q, is_sanity))
    asks = {f"r{i}": {"type": "noul", "instructions":
                      f'Does the question "{q}" test only something the user\'s request asks '
                      "for, without adding any detail the request doesn't mention (such as a "
                      "color, size, position or number the user never gave)?"}
            for i, (q, sane) in enumerate(kept) if not sane}
    answers, items_ = {}, list(asks.items())
    for k in range(0, len(items_), 8):
        answers.update(jev_ask(cfg, {"user_request": request}, dict(items_[k:k + 8]), usage))
    out = []
    for i, (q, sane) in enumerate(kept):
        p = float(answers.get(f"r{i}", {}).get("noul", 1.0)) if not sane else 1.0
        if p < 0.5:
            rejected.append((q, f"adds something the request didn't ask for (Jev {p:.0%})"))
        else:
            out.append(q)
    return out, rejected


FIX_SYSTEM = """You are the planning layer of a Blender assistant. It carried out the user's \
request, but some checks of the result FAILED. Write the steps that fix the failed checks.
Rules:
- Fix only what failed. Don't redo or undo what already works.
- A step that already ran with the same values won't change the result: if you repeat an \
action, change the value that caused the failure (e.g. a different color or finish).
- Change existing objects instead of creating new ones; use their exact names.
- One action per step, each matching one action from the list at the end. Position things \
relative to other objects ("Place Red Car on top of Crate"), never with coordinates.
- Never delete or merge objects unless the user's request asked for it.
- The measurements are exact; the images show what the result looks like.
- If no available action can fix a failure, leave it out. Return an empty list if nothing can \
be fixed.
- Directions: front = -Y, back = +Y, left = -X, right = +X, up = +Z.
Available actions (each step must match one):
"""

PASS_THRESHOLD = 0.5


def write_checks(cfg, request, facts, usage):
    """Planner proposes checks, screening removes bad ones, one retry if too few survive.
    Returns (checks, rejected [(question, why)])."""
    user = f"User request: {request}\n\nThe scene after the change (exact):\n{facts}"
    checks, rejected = _screen_checks(
        cfg, request, _parse_checks(llm_json(cfg, CHECKS_SYSTEM, user, CHECK_SCHEMA, usage)),
        usage)
    if len(checks) < 2:
        retry = user + "\n\nThese checks were rejected; write better ones:\n" + \
            "\n".join(f"- {q} ({why})" for q, why in rejected)
        if checks:
            retry += "\nAlready accepted (don't repeat): " + "; ".join(checks)
        more, rej2 = _screen_checks(
            cfg, request, _parse_checks(llm_json(cfg, CHECKS_SYSTEM, retry, CHECK_SCHEMA,
                                                 usage)), usage)
        have = {c.lower() for c in checks}
        checks += [q for q in more if q.lower() not in have]
        rejected += rej2
    # The user's own words are always checked, first: the planner's checks can be true but
    # beside the point ('is the car on the ground?' after 'add race stripes').
    parts = request_parts(request)
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", " ".join(request.split()))
                 if len(x.strip()) > 3]
    if 0 < len(parts) <= 2:
        own = [f"Has this part of the request been carried out: '{x}'?" for x in parts]
    elif 2 <= len(sentences) <= 5:
        # A long request: one check per sentence, so a failure says WHICH part went wrong
        # (one check for the lot only says 'something did', and the fix has to guess).
        own = [f"Has this part of the request been carried out: '{x.rstrip('.!?')}'?"
               for x in sentences]
    else:
        own = [f"Has this request been carried out: '{' '.join(request.split())}'?"]
    if not checks:
        rejected.append(("(fallback)", "the planner's checks were all rejected, so each part "
                                       "of your request is checked in your own words"))
    return (own + [c for c in checks if c not in own])[:6 if len(own) <= 2 else 8], rejected


def _check_state(request, facts, views, text_only):
    head = f"User request: {request}\n\nMeasured from the scene (exact):\n{facts}"
    if text_only or not views:
        return head + "\n\n(No images are attached; judge from the measurements.)"
    state = [head + f"\n\n{len(views)} rendered view(s) of the scene follow, each after its "
                    "label. Objects are shown in their material colors with dark outlines."]
    for i, v in enumerate(views):
        state.append(f"Image {i + 1}: {v['label']}")
        state.append({"type": "image_url",
                      "image_url": {"url": "data:image/png;base64," + v["b64"]}})
    return state


def judge_checks(cfg, request, facts, views, checks, usage):
    """Jev answers every check as a yes/no probability. Returns ([(question, p)], text_only)."""
    text_only = not views
    qs = {f"c{i}": {"type": "noul", "instructions": q + " Judge from the images and the "
                    "measurements; the measurements are exact."} for i, q in enumerate(checks)}

    def ask(state):
        answers, items = {}, list(qs.items())
        for k in range(0, len(items), 6):
            answers.update(jev_ask(cfg, state, dict(items[k:k + 6]), usage))
        return answers
    try:
        answers = ask(_check_state(request, facts, views, text_only))
    except ServiceError as e:
        if text_only or e.code not in (400, 413, 415, 422):
            raise
        text_only = True  # images rejected (format, size or model): judge from numbers only
        answers = ask(_check_state(request, facts, views, True))
    return [(q, float(answers.get(f"c{i}", {}).get("noul", 0.0)))
            for i, q in enumerate(checks)], text_only


def plan_fix(cfg, request, facts, views, failed, prev_steps, scene, report, usage,
             passed=None):
    user = (f"User request: {request}\n\nSteps already carried out:\n" +
            ("\n".join(f"- {x}" for x in prev_steps) or "(none)") +
            "\n\nChecks that FAILED (Jev's probability that the answer is yes):\n" +
            "\n".join(f"- {q} ({p:.0%})" for q, p in failed) +
            ("\n\nChecks that PASSED — these already work, so write NO step that redoes or "
             "changes what they cover:\n" + "\n".join(f"- {q} ({p:.0%})" for q, p in passed)
             if passed else "") +
            f"\n\nThe scene now (exact measurements):\n{facts}")
    if views and cfg.get("vision_planner", True):
        user += "\n\nAttached images, in order: " + "; ".join(
            f"{i + 1}) {v['label']}" for i, v in enumerate(views))
    dec = llm_json(cfg, FIX_SYSTEM + _capabilities_text(), user,
                   {"type": "object", "properties": {"steps": {
                       "type": "array", "items": {"type": "string"},
                       "minItems": 0, "maxItems": 8}}, "required": ["steps"]}, usage,
                   images=[v["b64"] for v in views] if views else None, hard=True)
    steps = [str(x).strip() for x in (dec.get("steps") or []) if str(x).strip()][:8]
    if not steps:
        return []
    return route_steps(cfg, request, steps, scene, report, usage)


def verify_job(cfg, request, checks, facts, views, round_no, report):
    """Background: (write checks) -> Jev judges. Never changes the scene. No bpy access."""
    usage = {"jev_calls": 0, "jev_tokens": 0, "llm_calls": 0, "llm_cost": 0.0}
    t0 = time.time()
    rejected = []
    if not checks:
        report("Planner: writing checks for the result…")
        checks, rejected = write_checks(cfg, request, facts, usage)
    report(f"Jev: looking at {len(views)} view(s)…" if views else "Jev: checking the result…")
    results, text_only = judge_checks(cfg, request, facts, views, checks, usage)
    usage["seconds"] = round(time.time() - t0, 1)
    return {"checks": results, "rejected": rejected, "usage": usage, "text_only": text_only,
            "round": round_no}


def fix_job(cfg, request, facts, views, failed, prev_steps, scene, passed=None, report=None):
    """Background: plan steps for the failed checks the user chose. Returns a plan to review."""
    usage = {"jev_calls": 0, "jev_tokens": 0, "llm_calls": 0, "llm_cost": 0.0}
    t0 = time.time()
    report = report or (lambda m: None)
    report("Planner: working out fixes…")
    plan = plan_fix(cfg, request, facts, views, failed, prev_steps, scene, report, usage,
                    passed=passed)
    usage["seconds"] = round(time.time() - t0, 1)
    return {"plan": plan, "usage": usage, "failed": failed}
