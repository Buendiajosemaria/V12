"""The panel's buttons: Go, Run, remove a step, Clear, Check result, Plan fix,
pick a library model, open the check's pictures, update a vehicle's path, and
Test connections.
"""

import json
import os

import bpy

from ..core.logs import log
from ..core.blender import ensure_object_mode
from ..core.config import cfg_from_prefs
from ..core.registry import TOOLS
from ..services.libraries import _ASSET_KEYS
from ..tools.vehicles import _update_vehicle, _vehicle_rigs_animated
from ..planning.scene_view import scene_snapshot
from ..planning.connections import test_connections
from ..planning.router import build_plan
from .state import _step_candidates
from .jobs import begin_visual_check, _do_run, _LAST_CAPTURE, _on_plan_done, start_fix, _start_job


class V12_OT_plan(bpy.types.Operator):
    bl_idname = "v12.plan"
    bl_label = "Go"
    bl_description = "Plan the request with the local model and Jev (runs automatically if "
    "every step is confident)"

    def execute(self, context):
        ui = context.window_manager.v12
        prompt = ui.prompt.strip()
        if ui.busy:
            self.report({'WARNING'}, "Already working")
            return {'CANCELLED'}
        if not prompt:
            self.report({'WARNING'}, "Type a request first")
            return {'CANCELLED'}
        cfg = cfg_from_prefs()
        planner = (f"{cfg['planner_model']}, thinking {cfg['planner_effort'].lower()}"
                   if cfg["planner"] == "OPENROUTER" else cfg["ollama_model"])
        log(f"REQUEST {prompt!r} (planner {planner}, Jev {cfg['jev_model']})")
        ui.steps.clear()
        ui.checks.clear()
        ui.last_request, ui.verify_round, ui.failed_json = prompt, 0, "[]"
        ui.status = "Starting…"
        _start_job(build_plan, (cfg, prompt, scene_snapshot()), _on_plan_done)
        return {'FINISHED'}


class V12_OT_run(bpy.types.Operator):
    bl_idname = "v12.run"
    bl_label = "Run"
    bl_description = "Execute the planned steps (one Ctrl+Z undoes all of them)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        ui = context.window_manager.v12
        if ui.busy:
            return {'CANCELLED'}
        return {'FINISHED'} if _do_run(ui) else {'CANCELLED'}


class V12_OT_remove_step(bpy.types.Operator):
    bl_idname = "v12.remove_step"
    bl_label = "Remove step"
    bl_description = "Drop this step from the plan"
    index: bpy.props.IntProperty()

    def execute(self, context):
        ui = context.window_manager.v12
        if 0 <= self.index < len(ui.steps):
            ui.steps.remove(self.index)
        return {'FINISHED'}


class V12_OT_clear(bpy.types.Operator):
    bl_idname = "v12.clear"
    bl_label = "Clear"
    bl_description = "Clear the plan"

    def execute(self, context):
        ui = context.window_manager.v12
        ui.steps.clear()
        ui.checks.clear()
        ui.verify_round, ui.failed_json, ui.plan_label = 0, "[]", "Plan"
        _LAST_CAPTURE.clear()
        ui.status = "Ready"
        return {'FINISHED'}


class V12_OT_check(bpy.types.Operator):
    bl_idname = "v12.check"
    bl_label = "Check result"
    bl_description = ("Render views of the scene and let Jev check them against the request "
                      "(selected objects are the focus; fixes are planned for what fails)")

    def execute(self, context):
        ui = context.window_manager.v12
        if ui.busy:
            return {'CANCELLED'}
        request = ui.prompt.strip() or ui.last_request
        if not request:
            self.report({'WARNING'}, "Type the request to check against first")
            return {'CANCELLED'}
        same = request == ui.last_request and len(ui.checks) > 0  # keep checks + ignores
        if not same:
            ui.checks.clear()
            ui.failed_json = "[]"
        ui.last_request, ui.verify_round = request, 0
        focus = [o for o in context.view_layer.objects if o.select_get()]
        ok = begin_visual_check(ui, focus, 0, keep_checks=same)
        return {'FINISHED'} if ok else {'CANCELLED'}


class V12_OT_fix(bpy.types.Operator):
    bl_idname = "v12.fix"
    bl_label = "Plan fix"
    bl_description = ("Plan steps that fix the ticked failed checks. The plan is shown for you "
                      "to review; nothing changes until you press Run")

    @classmethod
    def poll(cls, context):
        ui = context.window_manager.v12
        return not ui.busy and any(not c.passed and c.use for c in ui.checks)

    def execute(self, context):
        return {'FINISHED'} if start_fix(context.window_manager.v12) else {'CANCELLED'}


class V12_OT_pick_asset(bpy.types.Operator):
    bl_idname = "v12.pick_asset"
    bl_label = "Use this"
    bl_description = ("Use this model or texture for the step. You still approve the download "
                      "(OK) and press Run; nothing is downloaded before that")
    step: bpy.props.IntProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        ui = context.window_manager.v12
        if ui.busy or not 0 <= self.step < len(ui.steps):
            return {'CANCELLED'}
        s = ui.steps[self.step]
        cands, _ = _step_candidates(s)
        if not 0 <= self.index < len(cands):
            return {'CANCELLED'}
        c = cands[self.index]
        args = json.loads(s.args_json or "{}")
        args["asset"] = json.dumps({k: c.get(k) for k in _ASSET_KEYS})
        s.args_json = json.dumps(args)
        lic = c.get("license_label") or c.get("license")
        s.reason = (f"Downloads '{c['title']}' by {c['author']} from {c['source_label']} — "
                    f"{lic}; your pick; {TOOLS[s.tool]['confirm']}")
        s.status, s.approved = "confirm", False
        waiting = f"waits for step {self.step + 1}, which makes"
        for later in list(ui.steps)[self.step + 1:]:
            if waiting in later.reason:  # that step is no longer blocked
                later.reason = "; ".join(
                    (f"uses the model from step {self.step + 1}" if part.startswith(waiting)
                     else part) for part in later.reason.split("; "))
        log(f"PICKED {c['title']} ({c['source_label']}) for step {self.step + 1}")
        ui.status = f"Using '{c['title']}'. Tick OK on step {self.step + 1}, then press Run."
        return {'FINISHED'}


class V12_OT_open_views(bpy.types.Operator):
    bl_idname = "v12.open_views"
    bl_label = "Open views"
    bl_description = ("Open the folder with the images the checks were judged on. They are "
                      "also in the Image Editor as 'V12 View 1-4'")

    def execute(self, context):
        folder = context.window_manager.v12.views_dir
        if not folder or not os.path.isdir(folder):
            self.report({'WARNING'}, "No views captured yet")
            return {'CANCELLED'}
        bpy.ops.wm.path_open(filepath=folder)
        return {'FINISHED'}


class V12_OT_update_vehicle(bpy.types.Operator):
    bl_idname = "v12.update_vehicle"
    bl_label = "Update vehicle path"
    bl_description = ("After editing a vehicle's 'steer' or 'distance' curves by hand, "
                      "recompute where the body goes when it turns. Straight driving and the "
                      "wheels already follow your edits live")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        rigs = _vehicle_rigs_animated()
        if not rigs:
            self.report({'WARNING'}, "No animated vehicle rig in the scene")
            return {'CANCELLED'}
        ensure_object_mode()
        msgs = []
        for arm in rigs:
            r = _update_vehicle(arm)
            msgs.append(f"{arm.name}: " + ("straight, live" if r["mode"] == "straight" else
                                           f"turns {r['heading']:+.0f}°, {r['keys']} path keys"))
        context.window_manager.v12.status = "Vehicle path updated — " + "; ".join(msgs)
        context.scene.frame_set(context.scene.frame_current)
        return {'FINISHED'}


class V12_OT_test(bpy.types.Operator):
    bl_idname = "v12.test"
    bl_label = "Test connections"
    bl_description = "Check that Ollama is running with your model and that Jev accepts your key"

    def execute(self, context):
        ui = context.window_manager.v12
        if ui.busy:
            return {'CANCELLED'}
        ui.test_result = ""

        def done(result):
            st2 = bpy.context.window_manager.v12
            st2.test_result = json.dumps(result["lines"])
            ok = all(k in ("OK", "INFO") for k, _ in result["lines"])
            st2.status = "Connections OK" if ok else "Connection problem — see below"

        _start_job(test_connections, (cfg_from_prefs(),), done)
        return {'FINISHED'}
