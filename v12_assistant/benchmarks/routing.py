"""Routing benchmark: does Jev send each kind of step to the right tool?"""

import json
import os

import bpy

from .. import bl_info
from ..core.errors import ServiceError, StepBlocked
from ..core.logs import log
from ..core.blender import _views_dir
from ..core.config import cfg_from_prefs
from ..core.registry import TOOLS
from ..planning.router import jev_route
from ..ui.jobs import _start_job


# One step for every tool, worded the way the planner words steps, plus the borders between
# tools that are easy to mix up (ADD a bevel / make the bevel WIDER / REMOVE the bevel), a few
# steps two tools could both do, and a few nothing should take. Only the routing questions
# are asked: nothing is planned or run, and no Blender data is read or changed.
ROUTE_BENCH_TEXT = "V12 Routing Benchmark"
ROUTE_SCENE = {
    "objects": [{"name": n, "type": t, **({"parts": k} if k else {})} for n, t, k in (
        ("Table", "mesh", 0), ("Crate", "mesh", 0), ("Vase", "mesh", 0), ("Ground", "mesh", 0),
        ("Ball", "mesh", 0), ("Flag", "mesh", 0), ("Tank", "mesh", 0), ("Figure", "mesh", 0),
        ("Armature", "armature", 0), ("Key Light", "light", 0), ("Shot Camera", "camera", 0),
        ("Car", "empty", 14), ("Car Rig", "armature", 0))],
    "vehicle_rigs": [{"rig": "Car Rig", "vehicle": "Car",
                      "wheels": ["Wheel FL", "Wheel FR", "Wheel RL", "Wheel RR"]}],
}
ROUTE_CASES = [
    ("Add a cube named Crate", "add_primitive"),
    ("Move Crate 2 m up", "move_object"),
    ("Rotate Crate 45 degrees around Z", "rotate_object"),
    ("Scale Crate to twice its size", "scale_object"),
    ("Make Crate exactly 1 m wide, 2 m long and 0.5 m tall", "set_dimensions"),
    ("Add a bevel to the edges of Crate", "add_bevel"),
    ("Smooth Vase with a subdivision surface", "add_subdivision"),
    ("Make Table symmetric with a mirror modifier", "add_mirror"),
    ("Repeat Crate 5 times in a row", "add_array"),
    ("Give Ground a thickness of 0.1 m", "add_solidify"),
    ("Shade Vase smooth", "set_shading"),
    ("Place Vase on top of Table", "place_relative"),
    ("Duplicate Crate as Crate Copy", "duplicate_object"),
    ("Parent Vase to Table", "parent_object"),
    ("Join Crate into Table", "join_objects"),
    ("Cut a hole through Table with Crate", "boolean_cut"),
    ("Press Ball into Ground, leaving a soft dent", "press_into"),
    ("Settle Ball into Ground so it rests in a soft groove", "press_into"),
    ("Build a red toy car from parts named Toy Car", "build_assembly"),
    ("Paint Vase glossy red", "set_material"),
    ("Give Table a procedural wood grain pattern", "set_procedural_material"),
    ("Add black twin racing stripes to Car", "add_stripes"),
    ("Restore the original materials of Car", "restore_materials"),
    ("Put the image C:/textures/label.png on Crate", "apply_image_texture"),
    ("Cover Ground with a realistic cobblestone texture", "apply_library_texture"),
    ("UV-unwrap Vase", "uv_unwrap"),
    ("Add a chain of 4 bones fitted to Figure", "add_bone_chain"),
    ("Bind Figure to Armature with automatic weights", "bind_to_armature"),
    ("Rig Car as a vehicle", "rig_vehicle"),
    ("Keyframe Crate at position 0, 0, 2 on frame 24", "keyframe_transform"),
    ("Set the frame range to 1-120", "set_frame_range"),
    ("Animate Car Rig steering left, then right, holding each turn 1 second",
     "animate_steering"),
    ("Drive Car Rig 10 m forward over 4 seconds", "animate_drive"),
    ("Reset all animation and transforms of Car Rig", "reset_object"),
    ("Make Ball a rigid body that falls", "add_rigid_body"),
    ("Make Flag simulate as cloth", "add_cloth"),
    # (0.19.0 asked "Make Ground a collision obstacle" and expected add_collision; Jev chose a
    # passive rigid body at 56%. Both are collision obstacles: the step didn't say for what.)
    ("Make Ground a collision obstacle for the cloth", "add_collision"),
    ("Make Ground a static floor that the falling crates land on", "add_rigid_body"),
    ("Make Tank a fluid domain for liquid", "fluid_domain"),
    ("Make Ball a fluid source that emits water", "fluid_flow"),
    ("Make Crate an obstacle the fluid flows around", "fluid_effector"),
    ("Add a sun light named Sun", "add_light"),
    ("Add a camera named Wide Camera with a 24 mm lens", "add_camera"),
    ("Frame Shot Camera on Crate from the front", "frame_camera"),
    ("Arrange all cameras around Crate", "arrange_cameras"),
    ("Arrange the lights around Crate", "light_around"),
    ("Set the render to Cycles at high quality, 1920x1080", "render_settings"),
    ("Render the current frame", "render"),
    ("Delete Crate", "delete_object"),
    ("Export the scene to scene.glb", "export_gltf"),
    ("Find a free model of a wooden chair named Chair", "import_asset"),
    # changing what is already there (the 'adjust' area, 0.19)
    ("Set the width of the Bevel modifier of Table to 0.05 m", "change_setting"),
    ("Make the bevel of Table twice as wide", "change_setting"),
    ("Set the levels of the Subdivision modifier of Vase to 3", "change_setting"),
    ("Set the Density input of the geometry nodes of Ground to 12", "change_setting"),
    ("Set the strength of Key Light to 500", "change_setting"),
    ("Change the colour of Key Light to warm white", "change_setting"),
    ("Set the focal length of Shot Camera to 85 mm", "change_setting"),
    ("Turn on depth of field on Shot Camera", "change_setting"),
    ("Set the roughness of the material of Vase to 0.2", "change_setting"),
    ("Turn on transparent background in the render settings", "change_setting"),
    ("Set the output file format to JPEG", "change_setting"),
    ("Turn on motion blur in the render settings", "change_setting"),
    ("Set the mass of Ball to 10 kg", "change_setting"),
    ("Hide Crate in renders", "change_setting"),
    ("Set the world background strength to 2", "change_setting"),
    ("Remove the Subdivision modifier from Vase", "remove_modifier"),
    ("Apply the Mirror modifier of Table", "apply_modifier"),
    ("Move the Bevel modifier of Table to the top of the stack", "move_modifier"),
    ("Check and repair the geometry nodes of Ground", "repair_geometry_nodes"),
    # two tools can do these: either is right
    ("Make Vase a bit glossier", ("change_setting", "set_material")),
    ("Set the scene to 30 fps", ("set_frame_range", "change_setting")),
    ("Use 256 render samples", ("render_settings", "change_setting")),
    ("Set the Cycles device to GPU Compute", "change_setting"),
    ("Enable GPU Compute as the Cycles render device", "change_setting"),
    ("Set the render quality to maximum for the final image", "render_settings"),
    # 0.22.0: Blender's own mesh and UV operations
    ("Extrude the top of Box 20 cm upward", "mesh_operation"),
    ("Inset the top face of Box by 1 cm", "mesh_operation"),
    ("Fill the holes in Bowl", "mesh_operation"),
    ("Merge the points of Ball that are closer than 1 mm", "mesh_operation"),
    ("Flip the normals of Ball", "mesh_operation"),
    ("Pack the UV islands of Ball", "uv_operation"),
    ("Make the UV islands of Box all the same scale", "uv_operation"),
    ("Give Box rounded edges", ("add_bevel", "mesh_operation")),
    # nothing should take these
    ("Sculpt wrinkles into the forehead of Figure", "unsupported"),
    ("Add a glow to the render in the compositor", "unsupported"),
    ("Paint vertex weights on the arm of Figure", "unsupported"),
    ("Write a short poem about Crate", "unsupported"),
]


def run_route_benchmark(cfg, report):
    """Background thread. Asks Jev to route every case; returns rows + usage."""
    usage = {"jev_calls": 0, "jev_tokens": 0}
    rows, errors = [], 0
    for i, (step, want) in enumerate(ROUTE_CASES):
        report(f"Routing benchmark: step {i + 1}/{len(ROUTE_CASES)}…")
        wants = [want] if isinstance(want, str) else list(want)
        row = {"step": step, "expected": wants}
        try:
            tname, conf, route = jev_route(cfg, step, step, ROUTE_SCENE, usage)
            row.update(got=tname, conf=round(conf, 3), route=route)
        except StepBlocked as e:
            row.update(got="unsupported", conf=1.0, route=[str(e)])
        except ServiceError as e:
            errors += 1
            row.update(got="error", conf=0.0, route=[str(e)[:160]])
            if errors > 4:
                raise ServiceError(f"Benchmark stopped after repeated Jev errors: {e}")
        row["right"] = row["got"] in wants
        row["auto"] = bool(row["got"] not in ("unsupported", "error")
                           and row["conf"] >= cfg.get("auto", 0.9))
        rows.append(row)
    return {"rows": rows, "usage": usage, "auto_threshold": cfg.get("auto", 0.9),
            "version": ".".join(str(x) for x in bl_info["version"])}


def _route_report(result):
    rows = result["rows"]
    done = [r for r in rows if r["got"] != "error"]
    right = sum(1 for r in done if r["right"])
    auto = [r for r in done if r["auto"]]
    auto_bad = [r for r in auto if not r["right"]]
    u = result["usage"]
    lines = ["V12 ROUTING BENCHMARK — does Jev send each kind of step to the right tool?",
             f"V12 {result.get('version', '?')}; {len(rows)} steps, one or more for every tool, "
             "worded the way the planner words them. Nothing was planned or run.", "",
             f"Right tool: {right} of {len(done)} ({right / max(1, len(done)):.0%})",
             f"Would have run without asking (confidence ≥ "
             f"{result.get('auto_threshold', 0.9):.0%}): {len(auto)}, of which wrong: "
             f"{len(auto_bad)}",
             f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
             f"≈${u.get('jev_cost', 0.0):.4f}", "", "By area (of the expected tool):"]
    areas = {}
    for r in done:
        want = r["expected"][0]
        area = TOOLS[want]["subsystem"] if want in TOOLS else "not supported"
        a = areas.setdefault(area, [0, 0])
        a[0] += 1
        a[1] += r["right"]
    for area, (n, ok) in areas.items():
        lines.append(f"  {area:<14} {ok}/{n}")
    wrong = [r for r in done if not r["right"]]
    if wrong:
        lines += ["", "Not right — expected, what Jev chose, and its answers at each level:"]
        for r in wrong:
            lines.append(f"  \"{r['step']}\": expected {' or '.join(r['expected'])}, got "
                         f"{r['got']} ({r['conf']:.0%})"
                         + ("  — WOULD HAVE RUN WITHOUT ASKING" if r["auto"] else ""))
            lines += [f"      {ln}" for ln in r["route"][:5]]
    else:
        lines += ["", "Every step went to the right tool."]
    errs = [r for r in rows if r["got"] == "error"]
    if errs:
        lines += ["", f"{len(errs)} steps could not be asked (Jev errors)."]
    return "\n".join(lines), {"right": right, "of": len(done), "auto": len(auto),
                              "auto_wrong": len(auto_bad)}


class V12_OT_route_benchmark(bpy.types.Operator):
    bl_idname = "v12.route_benchmark"
    bl_label = "Run routing benchmark"
    bl_description = (f"Measure whether Jev sends each kind of step to the right tool: "
                      f"{len(ROUTE_CASES)} steps "
                      "covering every tool, the borders between similar tools, and steps "
                      f"nothing should take. About {3 * len(ROUTE_CASES)} Jev calls (two or three "
                      "cents). Nothing is "
                      "planned or run and your scene isn't read; the report goes to the Text "
                      "Editor ('V12 Routing Benchmark')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        ui = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}

        def done(result):
            text, summ = _route_report(result)
            txt = bpy.data.texts.get(ROUTE_BENCH_TEXT) or bpy.data.texts.new(ROUTE_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "route_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            ui.status = (f"Routing benchmark: {summ['right']}/{summ['of']} steps went to the "
                         f"right tool; {summ['auto_wrong']} wrong ones would have run without "
                         f"asking. Full report: Text Editor › '{ROUTE_BENCH_TEXT}'; "
                         "route_benchmark.json is in the views folder.")
            log("BENCHMARK " + ui.status)
        _start_job(run_route_benchmark, (cfg,), done,
                   on_error=lambda m: f"Routing benchmark failed: {m}")
        return {'FINISHED'}
