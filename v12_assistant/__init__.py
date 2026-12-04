"""V12 Assistant: a Blender add-on for the V12 project.
Author: José Ortega

    The LLM thinks. Jev decides. Blender executes. Nothing is generated that cannot be edited.

How a request flows (everything happens inside Blender; network calls run on a background
thread so the interface never freezes):

  1. Local LLM (Ollama)  splits the request into small steps          -> planning/router.py
  2. Jev (TypeSafe)      routes each step: area -> category -> tool    -> planning/router.py
                         picks discrete options (shape, finish, light type, quality)
                         checks destructive steps were explicitly asked for
  3. Local LLM           fills numeric/name arguments for the chosen tool (JSON schema)
  4. Python              validates and clamps every argument           -> planning/prompts.py
  5. Blender             runs typed, hand-written tools on the main thread -> executor.py

The model never writes Python that gets executed. Every tool is ordinary, reviewable code in
tools/ that produces normal, editable Blender data.

Where things are (ARCHITECTURE.md in the repository has the full map):
  core/       the base every other file builds on: errors, parameter types, the tool registry,
              Blender helpers, units, threads, preferences, logging
  parts/      finding the part of a model a step means ("the wheels", "the top")
  tools/      the 56 tools, one file per kind of work
  services/   network calls: the planner, Jev, the model libraries
  planning/   from a request to a checked plan: prompts, the scene as text, routing
  check.py    the visual check after a plan runs, and fix plans
  executor.py runs a plan's steps and reports what changed
  ui/         preferences, the panel, its buttons and background jobs
  benchmarks/ the five built-in benchmarks
This file holds the add-on's metadata and registers its classes with Blender.
"""

__author__ = "José Ortega"

bl_info = {
    "name": "V12 Assistant (Local LLM + Jev)",
    "author": "José Ortega",
    "version": (0, 23, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > V12",
    "description": "Local LLM plans, Jev routes and gates, Blender executes typed tools",
    "category": "3D View",
}

import bpy

# Every tool module registers its tools in TOOLS when it is imported.
from . import tools  # noqa: F401,E402

from .ui.prefs import V12Preferences
from .ui.state import V12Check, V12State, V12Step
from .ui.jobs import _JOBS
from .benchmarks.operators import V12_OT_op_benchmark
from .benchmarks.parts import V12_OT_part_benchmark
from .benchmarks.planner import V12_OT_planner_benchmark
from .benchmarks.routing import V12_OT_route_benchmark
from .benchmarks.settings import V12_OT_setting_benchmark
from .ui.operators import (
    V12_OT_check, V12_OT_clear, V12_OT_fix, V12_OT_open_views, V12_OT_pick_asset, V12_OT_plan,
    V12_OT_remove_step, V12_OT_run, V12_OT_test, V12_OT_update_vehicle,
)
from .ui.panel import _PREVIEWS, V12_PT_panel


classes = (V12Preferences, V12Step, V12Check, V12State, V12_OT_plan, V12_OT_run,
           V12_OT_remove_step, V12_OT_clear, V12_OT_check, V12_OT_fix, V12_OT_pick_asset,
           V12_OT_open_views, V12_OT_update_vehicle, V12_OT_part_benchmark,
           V12_OT_planner_benchmark, V12_OT_route_benchmark, V12_OT_setting_benchmark,
           V12_OT_op_benchmark,
           V12_OT_test,
           V12_PT_panel)


def register():
    import bpy.utils.previews
    _PREVIEWS["coll"] = bpy.utils.previews.new()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.v12 = bpy.props.PointerProperty(type=V12State)


def unregister():
    for poll in list(_JOBS.values()):
        if bpy.app.timers.is_registered(poll):
            bpy.app.timers.unregister(poll)
    _JOBS.clear()
    if _PREVIEWS["coll"] is not None:
        from bpy.utils import previews
        previews.remove(_PREVIEWS["coll"])
        _PREVIEWS["coll"] = None
    del bpy.types.WindowManager.v12
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
