"""What the panel stores between redraws: the plan's steps, the check's questions,
the request and status (V12State, on the window manager as .v12); and small
text helpers for the panel.
"""

import json
import textwrap

import bpy


class V12Step(bpy.types.PropertyGroup):
    instruction: bpy.props.StringProperty()
    tool: bpy.props.StringProperty()
    args_json: bpy.props.StringProperty()
    status: bpy.props.StringProperty(default="ready")
    reason: bpy.props.StringProperty()
    route: bpy.props.StringProperty()
    confidence: bpy.props.FloatProperty()
    approved: bpy.props.BoolProperty(name="Approve", default=False)
    result: bpy.props.StringProperty()


class V12Check(bpy.types.PropertyGroup):
    question: bpy.props.StringProperty()
    prob: bpy.props.FloatProperty()
    passed: bpy.props.BoolProperty()
    use: bpy.props.BoolProperty(
        name="Fix", default=True,
        description="Include this failed check in the fix. Untick it if the check is wrong: it "
                    "is then ignored")


class V12State(bpy.types.PropertyGroup):
    prompt: bpy.props.StringProperty(
        name="Request", default="",
        description="What should happen in the scene? e.g. 'add a crate, bevel it and make "
                    "it brushed metal'")
    status: bpy.props.StringProperty(default="Ready")
    busy: bpy.props.BoolProperty(default=False)
    steps: bpy.props.CollectionProperty(type=V12Step)
    show_details: bpy.props.BoolProperty(name="Show routing details", default=False)
    test_result: bpy.props.StringProperty(default="")
    last_request: bpy.props.StringProperty(default="")
    checks: bpy.props.CollectionProperty(type=V12Check)
    verify_round: bpy.props.IntProperty(default=0)
    failed_json: bpy.props.StringProperty(default="[]")
    views_dir: bpy.props.StringProperty(default="")
    plan_label: bpy.props.StringProperty(default="Plan")
    auto_ran: bpy.props.BoolProperty(default=False)


def _step_candidates(s):
    try:
        args = json.loads(s.args_json or "{}")
        cands = json.loads(args.get("candidates") or "[]")
        chosen = json.loads(args.get("asset") or "{}") if args.get("asset") else {}
    except (ValueError, TypeError):
        return [], {}
    return cands, chosen


def _ui_scale():
    try:
        return max(0.5, bpy.context.preferences.system.ui_scale)
    except Exception:
        return 1.0


def _wrap(layout, text, width, icon='NONE'):
    sc = _ui_scale()  # region width is in pixels; characters get wider as the UI scales up
    chars = max(16, int((width - 40 * sc) / (7.4 * sc)))
    for i, line in enumerate(textwrap.wrap(text, chars) or [""]):
        layout.label(text=line, icon=icon if i == 0 else 'BLANK1')
