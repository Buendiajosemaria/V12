"""Settings benchmark: does V12 find the setting a step means, and read
its value right?
"""

import json
import os
import traceback

import bpy

from .. import bl_info
from ..core.errors import ServiceError
from ..core.logs import log
from ..core.blender import _views_dir
from ..core.config import cfg_from_prefs
from ..tools.settings import (
    _ask_which_setting, _can_take, _ID_KINDS, _parse_setting_value, _rank_settings,
    SETTING_CANDIDATES, SETTING_CLOSEST_LEAD, SETTING_CLOSEST_SHARE, _settings_catalog,
    _SETTINGS_SCENE, _settle_setting, _show_value,
)
from ..ui.jobs import _start_job


# The settings layer decides in two stages, and they fail differently: V12's own word matching
# shortlists 12 settings (if the right one isn't among them, Jev can't choose it), then Jev
# chooses, and V12 settles what to do with the answer (use it, propose the closest setting and
# wait for approval, or turn the step down). This measures all three, on throwaway things in a
# throwaway scene. Nothing of the user's is read or changed.
SETTING_BENCH_TEXT = "V12 Settings Benchmark"
# (the thing, 'of' words, setting words, value, the step, the settings that are right).
# A right answer: (owner kind:name, setting id); 'input:Name' = a geometry-nodes input.
# Several = any of them is right. None = no such setting exists: 'none' is the right answer.
SETTING_CASES = [
    ("table", "bevel modifier", "width", "0.05 m",
     "Set the width of the Bevel modifier of {table} to 0.05 m", [("modifier:Bevel", "width")]),
    ("table", "bevel", "roundness", "x2", "Make the bevel of {table} rounder",
     [("modifier:Bevel", "segments")]),
    ("table", "bevel", "segments", "4", "Set the bevel segments of {table} to 4",
     [("modifier:Bevel", "segments")]),
    ("table", "bevel", "limit method", "angle",
     "Limit the bevel of {table} to sharp edges, by angle", [("modifier:Bevel", "limit_method")]),
    ("table", "subdivision", "smoothness", "3", "Make {table} smoother by raising its "
     "subdivision", [("modifier:Subdivision", "levels"), ("modifier:Subdivision",
                                                           "render_levels")]),
    ("table", "subdivision modifier", "render levels", "3",
     "Set the render levels of the Subdivision modifier of {table} to 3",
     [("modifier:Subdivision", "render_levels")]),
    ("table", "subdivision modifier", "show in viewport", "off",
     "Switch off the Subdivision modifier of {table} in the viewport",
     [("modifier:Subdivision", "show_viewport")]),
    ("table", "array", "number of copies", "8", "Make 8 copies in the array of {table}",
     [("modifier:Array", "count")]),
    ("table", "array modifier", "spacing between copies", "x2",
     "Space the copies of the array of {table} twice as far apart",
     # (0.19.3: Constant Offset was also counted right until here; it is off on a new Array,
     # so changing it moves nothing — the answer key was wrong)
     [("modifier:Array", "relative_offset_displace")]),
    ("table", "solidify", "thickness", "x2", "Make the solidify of {table} twice as thick",
     [("modifier:Solidify", "thickness")]),
    ("table", "material", "roughness", "0.2",
     "Set the roughness of the material of {table} to 0.2",
     [("material:Bench Oak", "node:Principled BSDF|in:Roughness")]),
    ("table", "material", "shininess", "x0.5", "Make the material of {table} shinier",
     [("material:Bench Oak", "node:Principled BSDF|in:Roughness"),
      ("material:Bench Oak", "node:Principled BSDF|in:Specular IOR Level")]),
    ("table", "material", "metallic", "1", "Make the material of {table} fully metallic",
     [("material:Bench Oak", "node:Principled BSDF|in:Metallic")]),
    ("table", "material", "base colour", "0.02, 0.2, 0.05",
     "Change the base colour of the material of {table} to dark green",
     [("material:Bench Oak", "node:Principled BSDF|in:Base Color")]),
    ("table", "material", "glow strength", "0.5", "Make the material of {table} glow faintly",
     [("material:Bench Oak", "node:Principled BSDF|in:Emission Strength")]),
    ("ground", "geometry nodes", "Density", "12",
     "Set the Density input of the geometry nodes of {ground} to 12",
     [("modifier:Scatter", "input:Density")]),
    ("ground", "geometry nodes", "how many rocks", "x3",
     "Scatter three times as many rocks on {ground}", [("modifier:Scatter", "input:Density")]),
    ("ground", "geometry nodes", "random seed", "7",
     "Give the scatter on {ground} a different random layout",
     [("modifier:Scatter", "input:Seed")]),
    ("ground", "geometry nodes", "rock size", "x0.5",
     "Make the scattered rocks on {ground} half as big",
     [("modifier:Scatter", "input:Rock Scale")]),
    ("ground", "geometry nodes", "rock object", "{vase}",
     "Use {vase} as the rock in the geometry nodes of {ground}",
     [("modifier:Scatter", "input:Rock")]),
    ("key", "light", "strength", "500", "Set the strength of {key} to 500",
     [("data", "energy")]),
    ("key", "light", "brightness", "x2", "Make {key} twice as bright", [("data", "energy")]),
    ("key", "light", "colour", "warm white", "Change the colour of {key} to warm white",
     [("data", "color")]),
    ("key", "light", "size", "x2", "Make {key} bigger so its shadows are softer",
     [("data", "size"), ("data", "size_y"), ("data", "shadow_soft_size")]),
    ("spot", "spot light", "cone angle", "30 degrees", "Narrow the cone of {spot} to 30 degrees",
     [("data", "spot_size")]),
    ("spot", "spot light", "edge softness", "0.5", "Soften the edge of the cone of {spot}",
     [("data", "spot_blend")]),
    ("cam", "camera", "focal length", "85 mm", "Set the focal length of {cam} to 85 mm",
     [("data", "lens")]),
    ("cam", "camera", "zoom", "x1.5", "Zoom {cam} in", [("data", "lens")]),
    ("cam", "camera", "depth of field", "on", "Turn on depth of field on {cam}",
     [("data", "dof.use_dof")]),
    ("cam", "camera", "aperture f-stop", "1.8",
     "Blur the background more on {cam} with a wider aperture",
     [("data", "dof.aperture_fstop")]),
    ("cam", "camera", "far clipping distance", "1000 m",
     "Let {cam} see farther before things are cut off", [("data", "clip_end")]),
    ("cam", "camera", "projection type", "orthographic", "Make {cam} orthographic",
     [("data", "type")]),
    ("flag", "cloth", "mass", "x2", "Make the cloth of {flag} twice as heavy",
     [("modifier:Cloth", "settings.mass")]),
    ("flag", "cloth", "stiffness", "x2", "Make the cloth of {flag} stiffer",
     [("modifier:Cloth", "settings.tension_stiffness"),
      ("modifier:Cloth", "settings.compression_stiffness"),
      ("modifier:Cloth", "settings.bending_stiffness"),
      ("modifier:Cloth", "settings.shear_stiffness")]),
    ("vase", "track to constraint", "influence", "0.5",
     "Make the Track To constraint of {vase} half as strong",
     [("constraint:Track To", "influence")]),
    ("vase", "object", "visibility in renders", "on", "Hide {vase} in renders",
     [("object", "hide_render")]),
    ("vase", "object", "viewport display", "wire", "Show {vase} as wireframe in the viewport",
     [("object", "display_type")]),
    ("", "render settings", "transparent background", "on",
     "Turn on transparent background in the render settings", [("render", "film_transparent")]),
    ("", "output", "file format", "png", "Save renders as PNG",
     [("render", "image_settings.file_format")]),
    ("", "render settings", "resolution scale", "50%", "Render at half resolution",
     [("render", "resolution_percentage")]),
    ("", "render settings", "frame rate", "30", "Set the frame rate to 30",
     [("render", "fps")]),
    ("", "colour management", "look", "high contrast",
     "Use a more contrasty look in colour management", [("color", "look")]),
    ("", "colour management", "exposure", "1", "Raise the exposure by one stop",
     [("color", "exposure")]),
    ("table", "", "flux capacitor", "5", "Set the flux capacitor of {table} to 5", None),
    ("table", "bevel modifier", "tyre pressure", "2", "Set the tyre pressure of the bevel of "
     "{table} to 2 bar", None),
]
# Added in 0.19.2, after the first real run, and reported apart from the steps above: none of
# these was used to adjust V12's word lists, the question or the rule for proposing the
# closest setting. Thirteen with a right answer, in words Blender doesn't use; five that name a
# real thing and ask for something it doesn't have (where proposing "the closest" would be
# wrong).
SETTING_CASES_NEW = [
    ("table", "array modifier", "merge copies", "on",
     "Merge the touching copies of the array of {table}",
     [("modifier:Array", "use_merge_vertices")]),
    ("table", "solidify modifier", "direction", "1",
     "Make the solidify of {table} grow outwards only", [("modifier:Solidify", "offset")]),
    ("table", "material", "transparency", "0.5", "Make the material of {table} half see-through",
     [("material:Bench Oak", "node:Principled BSDF|in:Alpha"),
      ("material:Bench Oak", "node:Principled BSDF|in:Transmission Weight")]),
    ("key", "light", "shadows", "off", "Stop {key} from casting shadows",
     [("data", "use_shadow")]),
    ("spot", "spot light", "brightness", "x0.5", "Dim {spot} to half", [("data", "energy")]),
    ("cam", "camera", "sensor width", "36 mm", "Set the sensor width of {cam} to 36 mm",
     [("data", "sensor_width")]),
    ("cam", "camera", "focus distance", "3 m", "Focus {cam} at 3 m",
     [("data", "dof.focus_distance")]),
    ("flag", "cloth", "simulation accuracy", "10",
     "Make the cloth simulation of {flag} more accurate", [("modifier:Cloth", "settings.quality")]),
    ("vase", "object", "selectable", "on", "Make {vase} unselectable",
     [("object", "hide_select")]),
    ("vase", "object", "shadow", "off", "Stop {vase} from casting shadows in renders",
     [("object", "visible_shadow")]),
    ("", "render settings", "width", "1920", "Set the render width to 1920 pixels",
     [("render", "resolution_x")]),
    ("", "render settings", "render engine", "cycles", "Switch the render engine to Cycles",
     [("render", "engine")]),
    ("", "colour management", "view transform", "filmic", "Use the Filmic view transform",
     [("color", "view_transform")]),
    ("key", "light", "focal length", "50 mm", "Set the focal length of {key} to 50 mm", None),
    ("cam", "camera", "roughness", "0.3", "Set the roughness of {cam} to 0.3", None),
    ("flag", "cloth", "waterproofing", "on", "Make the cloth of {flag} waterproof", None),
    ("vase", "track to constraint", "wattage", "60",
     "Set the wattage of the Track To constraint of {vase} to 60 W", None),
    ("", "render settings", "number of wheels", "6",
     "Set the number of wheels in the render settings to 6", None),
]


def _setbench_prepare():
    """Main thread: build a few things with settings in a throwaway scene, read what settings
    they (and the scene) have, and delete them again. Returns plain data for the background
    job: {catalogs, cases}."""
    import bmesh
    kinds = ("objects", "meshes", "lights", "cameras", "materials", "node_groups")
    before = {k: set(getattr(bpy.data, k)) for k in kinds}
    sc = bpy.data.scenes.new("V12 Settings Benchmark")
    out = {"catalogs": {}, "cases": [], "skipped": []}
    try:
        def mesh(name, grid=False):
            me = bpy.data.meshes.new(name)
            bm = bmesh.new()
            if grid:
                bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=1.0)
            else:
                bmesh.ops.create_cube(bm, size=1.0)
            bm.to_mesh(me)
            bm.free()
            o = bpy.data.objects.new(name, me)
            sc.collection.objects.link(o)
            return o
        obj = {}
        t = obj["table"] = mesh("Bench Table")
        for name, kind in (("Bevel", 'BEVEL'), ("Subdivision", 'SUBSURF'), ("Array", 'ARRAY'),
                           ("Solidify", 'SOLIDIFY')):
            t.modifiers.new(name, kind)
        mat = bpy.data.materials.new("Bench Oak")
        try:
            mat.use_nodes = True
        except Exception:
            pass
        t.data.materials.append(mat)
        v = obj["vase"] = mesh("Bench Vase")
        v.constraints.new('TRACK_TO').name = "Track To"
        f = obj["flag"] = mesh("Bench Flag", grid=True)
        f.modifiers.new("Cloth", 'CLOTH')
        for key, name, kind in (("key", "Bench Key Light", 'AREA'), ("spot", "Bench Spot", 'SPOT')):
            lo = obj[key] = bpy.data.objects.new(name, bpy.data.lights.new(name, kind))
            sc.collection.objects.link(lo)
        co = obj["cam"] = bpy.data.objects.new("Bench Camera", bpy.data.cameras.new("Bench Camera"))
        sc.collection.objects.link(co)
        g = obj["ground"] = mesh("Bench Ground", grid=True)
        try:
            ng = bpy.data.node_groups.new("Bench Scatter", "GeometryNodeTree")
            new = ng.interface.new_socket
            new("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
            new("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
            new("Density", in_out='INPUT', socket_type='NodeSocketFloat').default_value = 5.0
            new("Seed", in_out='INPUT', socket_type='NodeSocketInt')
            new("Rock Scale", in_out='INPUT', socket_type='NodeSocketFloat').default_value = 1.0
            new("Rock", in_out='INPUT', socket_type='NodeSocketObject')
            n_in, n_out = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
            pts = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
            inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
            info = ng.nodes.new("GeometryNodeObjectInfo")
            join = ng.nodes.new("GeometryNodeJoinGeometry")
            link = ng.links.new
            link(n_in.outputs["Geometry"], pts.inputs["Mesh"])
            link(n_in.outputs["Density"], pts.inputs["Density"])
            link(n_in.outputs["Seed"], pts.inputs["Seed"])
            link(pts.outputs["Points"], inst.inputs["Points"])
            link(n_in.outputs["Rock Scale"], inst.inputs["Scale"])
            link(n_in.outputs["Rock"], info.inputs["Object"])
            link(info.outputs["Geometry"], inst.inputs["Instance"])
            link(n_in.outputs["Geometry"], join.inputs[0])
            link(inst.outputs["Instances"], join.inputs[0])
            link(join.outputs[0], n_out.inputs["Geometry"])
            g.modifiers.new("Scatter", 'NODES').node_group = ng
            inputs = {it.name: it.identifier for it in ng.interface.items_tree
                      if it.item_type == 'SOCKET' and it.in_out == 'INPUT'}
        except Exception:
            traceback.print_exc()
            inputs = {}
        names = {k: o.name for k, o in obj.items()}
        _SETTINGS_SCENE[0] = sc  # render and colour settings: the throwaway scene's, so the
        #                          benchmark is the same in every file and reads nothing of yours
        for k in list(names) + [""]:
            out["catalogs"][names.get(k, "")] = _settings_catalog(names.get(k, ""))
        first = len(SETTING_CASES)
        for i, (key, of, setting, value, step, want) in enumerate(SETTING_CASES +
                                                                  SETTING_CASES_NEW):
            oname = names.get(key, "")
            have = {(o["key"], s["id"]) for o in out["catalogs"][oname] for s in o["settings"]}
            expected = []
            for owner, sid in want or []:
                if sid.startswith("input:"):
                    sid = "input:" + inputs.get(sid[6:], "?")
                pair = (f"{oname}|{owner}", sid)
                if pair in have:
                    expected.append(list(pair))
            case = {"object": oname, "of": of, "setting": setting,
                    "value": value.format(**names), "step": step.format(**names),
                    "expected": expected, "none": want is None, "new": i >= first}
            # a setting this Blender version names differently: don't count the step
            (out["cases"] if expected or want is None else out["skipped"]).append(case)
    finally:
        _SETTINGS_SCENE[0] = None
        for k in kinds:
            coll = getattr(bpy.data, k)
            for block in set(coll) - before[k]:
                try:
                    coll.remove(block)
                except Exception:
                    pass
        bpy.data.scenes.remove(sc)
    return out


def run_setting_benchmark(cfg, prep, report):
    """Background: for every step, shortlist by words, let Jev choose, settle it the way
    planning does, and score each stage."""
    usage = {"jev_calls": 0, "jev_tokens": 0}
    rows, errors = [], 0
    auto_at = cfg.get("auto", 0.9)
    for i, c in enumerate(prep["cases"]):
        report(f"Settings benchmark: step {i + 1}/{len(prep['cases'])}…")
        ranked = _rank_settings(prep["catalogs"][c["object"]], c["of"], c["setting"])
        ids = [[o["key"], s["id"]] for _, o, s in ranked]
        rank = next((k + 1 for k, x in enumerate(ids) if x in c["expected"]), 0)

        def label(o, s):
            return f"{o['label'].split(' (')[0].split(': ')[0]} > {s['name']}"
        row = {"step": c["step"], "words": f"{c['setting']}" + (f" of {c['of']}" if c["of"] else ""),
               "value": c["value"], "new": bool(c.get("new")),
               "expected": [e[1] for e in c["expected"]] or ["none"],
               "shortlisted": bool(rank) or c["none"], "rank": rank, "candidates": len(ranked)}
        got, how, conf = None, "none", 1.0
        if not ranked:
            row.update(chosen="none", jev="none", how="none", conf=1.0, top=[])
        else:
            try:
                choice, conf, top, keys, probs = _ask_which_setting(
                    cfg, c["step"], c["step"], c["object"], c["of"], c["setting"], ranked,
                    usage, c["value"])
            except ServiceError as e:
                errors += 1
                row.update(chosen="error", jev="error", how="error", conf=0.0, top=[],
                           right=False, auto=False, note=str(e)[:160])
                rows.append(row)
                if errors > 4:
                    raise ServiceError(f"Benchmark stopped after repeated Jev errors: {e}")
                continue
            # (a link to an object can't be checked here: the test objects are gone)
            pick, how, share = _settle_setting(cfg, choice, conf, probs, keys, c["value"],
                                               check_links=False)
            if pick is not None:
                got = [keys[pick][0]["key"], keys[pick][1]["id"]]
                ps = keys[pick][1]
                try:   # what V12 would set (a link to an object can't be checked here)
                    _, shown, vnotes = _parse_setting_value(ps, c["value"])
                    row.update(was=_show_value(ps), becomes=shown)
                    if "limited to what Blender allows" in vnotes:
                        row["value_cut"] = True
                except ValueError as e:
                    if ps["kind"] not in _ID_KINDS.values():
                        row["value_note"] = str(e)[:160]
                if ps.get("off_by"):
                    row["off_by"] = ps["off_by"]
            row.update(chosen=label(*keys[pick]) if pick else "none",
                       jev=label(*keys[choice]) if choice in keys else "none",
                       how=how, conf=round(conf, 3), share=round(share, 3),
                       top=[[label(*keys[k]) if k in keys else k, round(p, 2)] for k, p in top],
                       # [setting, kind, Jev's share, can take the value, could be proposed]
                       cands=[[label(o, s), s["kind"], round(probs.get(k, 0.0), 3),
                               _can_take(s, c["value"], False),
                               _can_take(s, c["value"], False, strict=True)]
                              for k, (o, s) in keys.items()],
                       p_none=round(probs.get("none", 0.0), 3))
            if how == "value":
                row["jev_right"] = [keys[choice][0]["key"], keys[choice][1]["id"]] in c["expected"]
                try:
                    _parse_setting_value(keys[choice][1], c["value"])
                except ValueError as e:
                    row["value_note"] = str(e)[:160]
        # right: the right setting, AND a value that does what the step asks — not cut down by
        # Blender's limits (how 0.19.2 set an 85 mm lens to 1 mm). A setting whose switch is
        # off is not wrong by itself (focusing a camera whose depth of field is off): planning
        # says so and waits for approval, so it doesn't count as running unasked.
        row["right"] = (got is None) if c["none"] else (
            got in c["expected"] and not row.get("value_cut") and not row.get("value_note"))
        row["auto"] = bool(how == "chosen" and conf >= auto_at and not row.get("off_by"))
        rows.append(row)
    return {"rows": rows, "usage": usage, "skipped": [c["step"] for c in prep["skipped"]],
            "auto_threshold": auto_at, "closest_share": SETTING_CLOSEST_SHARE,
            "closest_lead": SETTING_CLOSEST_LEAD,
            "version": ".".join(str(x) for x in bl_info["version"])}


# The real runs, scored as this benchmark scores now (the right setting AND a value that does
# what the step asks). Before 0.19.3 only the setting was scored; the numbers it gave then are
# in brackets.
SETTING_FIRST_RUN = ("0.19.1, 16 Nov 2026: 33 of 45 (reported then: 36); one wrong would have "
                     "run without asking: 85 mm set as 1 mm")
SETTING_LAST_RUN = ("0.19.2, 17 Nov 2026: 60 of 63 (reported then: 63); two wrong would have "
                    "run without asking: 85 mm and 36 mm set as 1 mm")


def _setting_report(result):
    rows = [r for r in result["rows"] if r["chosen"] != "error"]
    right = [r for r in rows if r["right"]]
    have = [r for r in rows if r["expected"] != ["none"]]   # steps that have a right setting
    nones = [r for r in rows if r["expected"] == ["none"]]
    listed = sum(1 for r in have if r["shortlisted"])
    first = sum(1 for r in have if r["rank"] == 1)
    auto = [r for r in rows if r["auto"]]
    auto_bad = [r for r in auto if not r["right"]]
    closest = [r for r in rows if r.get("how") == "closest"]
    closest_bad = [r for r in closest if not r["right"]]
    chosen_ok = [r for r in right if r.get("how") == "chosen"]
    u = result["usage"]

    def part(new):
        rs = [r for r in rows if bool(r.get("new")) == new]
        return sum(1 for r in rs if r["right"]), len(rs)
    old_r, old_n = part(False)
    new_r, new_n = part(True)
    lines = ["V12 SETTINGS BENCHMARK — does V12 find the setting a step means?",
             f"V12 {result.get('version', '?')}; {len(rows)} steps on throwaway objects in a "
             "throwaway scene. Nothing of yours was read or changed.", "",
             f"Right: {len(right)} of {len(rows)} ({len(right) / max(1, len(rows)):.0%})",
             f"  the steps of the first run: {old_r} of {old_n}   (first run: "
             f"{SETTING_FIRST_RUN})",
             f"  (last run: {SETTING_LAST_RUN})"]
    if new_n:
        lines.append(f"  steps added in 0.19.2: {new_r} of {new_n}")
    lines += ["How the right ones were reached:",
              f"  Jev chose the setting: {len(chosen_ok)} "
              f"({sum(1 for r in chosen_ok if r['auto'])} would have run without asking)",
              f"  V12 proposed the closest setting that can take the value (it waits for "
              f"approval): {len(closest) - len(closest_bad)}",
              f"  rightly turned down, there is no such setting: "
              f"{sum(1 for r in nones if r['right'])} of {len(nones)}",
              f"Stage 1, V12's word matching: the right setting was among the "
              f"{SETTING_CANDIDATES} shown to Jev in {listed} of the {len(have)} steps that "
              f"have one (first on the list in {first})",
              f"Would have run without asking (confidence ≥ "
              f"{result.get('auto_threshold', 0.9):.0%}): {len(auto)}, of which wrong: "
              f"{len(auto_bad)}",
              f"Proposed as the closest, waiting for approval: {len(closest)}, of which wrong: "
              f"{len(closest_bad)}",
              f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
              f"≈${u.get('jev_cost', 0.0):.4f}"]
    wrong = [r for r in rows if not r["right"]]
    if wrong:
        lines += ["", "Not right:"]
        for r in wrong:
            how = r.get("how", "")
            got = (f"proposed {r['chosen']} ({r.get('share', 0):.0%}; it would wait for "
                   "approval)" if how == "closest" else
                   f"chose {r['chosen']} ({r['conf']:.0%})" if how == "chosen" else
                   "turned the step down")
            if r["expected"] == ["none"]:
                why = f"there is no such setting, and V12 {got}"
            elif not r["shortlisted"]:
                why = (f"the right setting ({' or '.join(r['expected'])}) was NOT on the list "
                       f"Jev saw (V12's word matching); V12 {got}")
            elif how == "value":
                why = ("Jev chose " + ("the right setting" if r.get("jev_right") else r["jev"])
                       + f", but the value '{r.get('value', '')}' wasn't understood: "
                       f"{r.get('value_note', '')}")
            elif r.get("value_cut"):
                why = (f"the right setting, but '{r.get('value', '')}' would be cut down to "
                       f"{r.get('becomes', '?')} by Blender's limits (was {r.get('was', '?')})")
            elif r.get("off_by"):
                why = (f"V12 {got}, which does nothing while '{r['off_by']}' is off; expected "
                       f"{' or '.join(r['expected'])} (place {r['rank']} on the list)")
            elif r.get("value_note") and how in ("chosen", "closest"):
                why = (f"the right setting, but the value '{r.get('value', '')}' wasn't "
                       f"understood: {r['value_note']}")
            else:
                why = (f"expected {' or '.join(r['expected'])} (place {r['rank']} on the "
                       f"list); V12 {got}")
            lines.append(f"  \"{r['step']}\" [{r['words']}]: {why}"
                         + ("  — WOULD HAVE RUN WITHOUT ASKING" if r["auto"] else ""))
            if r.get("top"):
                lines.append("      Jev: " + ", ".join(f"{n} {p:.0%}" for n, p in r["top"]))
    else:
        lines += ["", "Every step found its setting."]
    if closest:
        lines += ["", "Proposed as the closest (Jev didn't commit; each waits for approval):"]
        lines += [f"  {'right' if r['right'] else 'WRONG'}: \"{r['step']}\" → {r['chosen']} "
                  f"({r.get('share', 0):.0%}; 'none' {r.get('p_none', 0):.0%})" for r in closest]
    off = [r for r in rows if r.get("off_by")]
    if off:
        lines += ["", "Settings that do nothing until a switch is on (V12 says so and waits for "
                      "approval): " + "; ".join(f"\"{r['step']}\" ({r['off_by']} is off)"
                                                for r in off)]
    asks = [r for r in chosen_ok if not r["auto"]]
    if asks:
        lines += ["", f"Right, but would ask first ({len(asks)}): "
                  + "; ".join(f"\"{r['step']}\" {r['conf']:.0%}" for r in asks)]
    if result.get("skipped"):
        lines += ["", f"Not asked ({len(result['skipped'])}): this Blender version names the "
                      "setting differently: " + "; ".join(result["skipped"])]
    errs = [r for r in result["rows"] if r["chosen"] == "error"]
    if errs:
        lines += ["", f"{len(errs)} steps could not be asked (Jev errors)."]
    return "\n".join(lines), {"right": len(right), "of": len(rows), "shortlisted": listed,
                              "auto": len(auto), "auto_wrong": len(auto_bad),
                              "closest": len(closest), "closest_wrong": len(closest_bad)}


class V12_OT_setting_benchmark(bpy.types.Operator):
    bl_idname = "v12.setting_benchmark"
    bl_label = "Run settings benchmark"
    bl_description = ("Measure whether V12 finds the setting a step means: 63 steps on "
                      "throwaway objects in a throwaway scene (modifiers, geometry-nodes inputs, "
                      "a material, lights, a camera, cloth, a constraint, render and colour "
                      "settings), seven of which ask for a setting that doesn't exist. About 62 "
                      "Jev calls (well under a cent). Nothing of yours is read or changed; the "
                      "report goes to the Text Editor ('V12 Settings Benchmark')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        ui = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}
        prep = _setbench_prepare()

        def done(result):
            text, summ = _setting_report(result)
            txt = bpy.data.texts.get(SETTING_BENCH_TEXT) or bpy.data.texts.new(SETTING_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "setting_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            ui.status = (f"Settings benchmark: {summ['right']}/{summ['of']} steps right; "
                         f"{summ['auto_wrong']} wrong ones would have run without asking; "
                         f"{summ['closest_wrong']} of {summ['closest']} proposals of the "
                         f"closest setting were wrong. Full report: Text Editor › "
                         f"'{SETTING_BENCH_TEXT}'; setting_benchmark.json is in the views "
                         "folder.")
            log("BENCHMARK " + ui.status)
        _start_job(run_setting_benchmark, (cfg, prep), done,
                   on_error=lambda m: f"Settings benchmark failed: {m}")
        return {'FINISHED'}
