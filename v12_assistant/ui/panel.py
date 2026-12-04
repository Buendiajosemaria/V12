"""The V12 panel in the 3D Viewport's sidebar (V12_PT_panel), and the thumbnails of
library models to choose from.
"""

import json
import os

import bpy

from ..core.config import get_prefs
from ..core.registry import TOOLS
from ..tools.vehicles import _vehicle_rigs_animated
from .state import _step_candidates, _ui_scale, _wrap


_PREVIEWS = {"coll": None}


def _thumb_icon(path):
    """icon_id of a thumbnail file (loaded once into a preview collection), or 0."""
    pc = _PREVIEWS["coll"]
    if pc is None or not path or not os.path.isfile(path):
        return 0
    if path not in pc:
        try:
            pc.load(path, path, 'IMAGE')
        except Exception:
            return 0
    return pc[path].icon_id


_SHORT_LICENSE = {"cc0": "CC0", "by": "CC BY", "by-sa": "CC BY-SA", "by-nc": "CC BY-NC",
                  "by-nc-sa": "CC BY-NC-SA"}


def _draw_candidates(layout, step_index, s, width):
    cands, chosen = _step_candidates(s)
    if not cands or s.status == "done":
        return
    box = layout.box()
    noun = "Textures" if s.tool == "apply_library_texture" else "Models"
    box.label(text=f"{noun} found — Use one, or open its page", icon='IMAGE_DATA')
    sc = _ui_scale()
    cols = 2 if width >= 260 * sc else 1
    chars = max(10, int((width / cols - 30 * sc) / (7.0 * sc)))
    grid = box.grid_flow(row_major=True, columns=cols, even_columns=True, even_rows=False,
                         align=False)
    for j, c in enumerate(cands):
        cell = grid.box().column(align=True)
        icon = _thumb_icon(c.get("thumb_path", ""))
        if icon:
            cell.template_icon(icon_value=icon, scale=5.0 if cols == 2 else 7.0)
        else:
            cell.label(text="no preview", icon='IMAGE')
        title = c.get("title") or "?"
        cell.label(text=title if len(title) <= chars else title[:chars - 1] + "…")
        info = f"{c.get('source_label', '')} · {_SHORT_LICENSE.get(c.get('license'), '?')}"
        if c.get("jev") is not None:
            info += f" · Jev {c['jev']:.0%}"
        cell.label(text=info)
        is_chosen = chosen.get("id") == c.get("id") and chosen.get("source") == c.get("source")
        row = cell.row(align=True)
        row.enabled = s.status != "done"
        op = row.operator("v12.pick_asset", text="Chosen" if is_chosen else "Use",
                          icon='CHECKMARK' if is_chosen else 'NONE', depress=is_chosen)
        op.step, op.index = step_index, j
        if c.get("page"):
            row.operator("wm.url_open", text="", icon='URL').url = c["page"]


_ICONS = {"ready": 'CHECKMARK', "confirm": 'ERROR', "blocked": 'CANCEL', "done": 'CHECKBOX_HLT',
          "failed": 'X', "not_run": 'REMOVE'}


class V12_PT_panel(bpy.types.Panel):
    bl_label = "V12 Assistant"
    bl_idname = "V12_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "V12"

    def draw(self, context):
        ui = context.window_manager.v12
        width = context.region.width
        layout = self.layout

        col = layout.column(align=True)
        col.prop(ui, "prompt", text="")
        row = col.row(align=True)
        row.enabled = not ui.busy
        row.scale_y = 1.3
        row.operator("v12.plan", icon='PLAY')

        box = layout.box()
        _wrap(box, ui.status, width, icon='TIME' if ui.busy else 'INFO')

        if len(ui.steps):
            plan = layout.box()
            head = plan.row()
            head.label(text=ui.plan_label or "Plan", icon='SEQUENCE')
            head.prop(ui, "show_details", text="", icon='ZOOM_IN')
            for i, s in enumerate(ui.steps):
                sb = plan.box()
                r = sb.row()
                r.label(text=f"{i + 1}. {s.tool or 'no tool'}", icon=_ICONS.get(s.status, 'DOT'))
                if s.status == "confirm":
                    r.prop(s, "approved", text="OK")
                if s.status not in ("done",):
                    op = r.operator("v12.remove_step", text="", icon='PANEL_CLOSE', emboss=False)
                    op.index = i
                _wrap(sb, s.instruction, width - 20)
                if s.reason and s.status in ("confirm", "blocked"):
                    _wrap(sb, s.reason, width - 20, icon='QUESTION')
                if s.result:
                    _wrap(sb, s.result, width - 20, icon='FORWARD')
                if TOOLS.get(s.tool, {}).get("downloads"):
                    _draw_candidates(sb, i, s, width - 20)
                if ui.show_details:
                    if s.args_json and s.args_json != "{}":
                        _wrap(sb, "args " + s.args_json, width - 20)
                    if s.route:
                        _wrap(sb, "route " + s.route, width - 20)
            row = plan.row(align=True)
            row.enabled = not ui.busy
            sub = row.row(align=True)
            pending = any(s.status != "done" for s in ui.steps)
            sub.enabled = pending
            sub.operator("v12.run", icon='PLAY',
                         text="Run" if pending else "Applied")
            row.operator("v12.clear", icon='TRASH')

        vb = layout.box()
        head = vb.row()
        rnd = f" · after fix {ui.verify_round}" if ui.verify_round else ""
        head.label(text=f"Visual check{rnd}", icon='HIDE_OFF')
        for c in ui.checks:
            if c.passed:
                _wrap(vb, f"{c.prob:.0%}  {c.question}", width - 20, icon='CHECKMARK')
                continue
            r = vb.row()
            r.label(text=f"{c.prob:.0%}  {'failed' if c.use else 'ignored'}",
                    icon='X' if c.use else 'REMOVE')
            r.prop(c, "use", text="Fix")
            _wrap(vb, c.question, width - 20, icon='BLANK1')
        row = vb.row(align=True)
        row.enabled = not ui.busy
        row.operator("v12.check", icon='VIEWZOOM')
        row.operator("v12.fix", icon='MODIFIER')
        sub = row.row(align=True)
        sub.enabled = bool(ui.views_dir)
        sub.operator("v12.open_views", text="", icon='FILE_FOLDER')

        if _vehicle_rigs_animated():
            ab = layout.box()
            ab.label(text="Vehicle animation", icon='AUTO')
            _wrap(ab, "Edit the 'steer' and 'distance' curves on the Root bone (Graph Editor). "
                      "Wheels and straight driving follow live; press this after changing "
                      "timing on a turning drive.", width - 20)
            ab.operator("v12.update_vehicle", icon='FILE_REFRESH')

        tb = layout.box()
        row = tb.row(align=True)
        row.operator("v12.test", icon='LINKED')
        if getattr(get_prefs(), "show_benchmarks", False):
            row = tb.row(align=True)
            row.operator("v12.part_benchmark", text="Part benchmark", icon='EXPERIMENTAL')
            row.operator("v12.planner_benchmark", text="Planner benchmark", icon='TIME')
            row = tb.row(align=True)
            row.operator("v12.route_benchmark", text="Routing benchmark", icon='TRACKING')
            row.operator("v12.setting_benchmark", text="Settings benchmark",
                         icon='PREFERENCES')
            row = tb.row(align=True)
            row.operator("v12.op_benchmark", text="Operator benchmark", icon='MESH_DATA')
        if ui.test_result:
            for kind, msg in json.loads(ui.test_result):
                _wrap(tb, msg, width - 20, icon={"OK": 'CHECKMARK', "INFO": 'INFO'}.get(
                    kind, 'ERROR'))
