# How V12 is built

V12 is a Blender add-on in one Python package, `v12_assistant/`: 57 files, about 17,700 lines. Until version 0.22.0 it was one file of 16,971 lines. Version 0.23.0 split it into files by job, without changing what it does (see [How the split was checked](#how-the-split-was-checked)).

**The planner thinks. Jev decides. Blender executes. Nothing is generated that cannot be edited.**

- The **planner** is a language model, run on the same computer by Ollama (`qwen3.8:27b` by default) or in the cloud through OpenRouter. It splits a request into steps and fills in numbers and names.
- **Jev** makes every choice that has a fixed set of answers: which tool, which part of a model, which option. Its confidence decides whether a step may run by itself.
- **Blender** does the work, through 56 hand-written tools. No model ever writes code that runs.

## The layers

Each folder is a layer, and a file only imports from the layers below it. That rule is what keeps the files from depending on each other in loops, and it means any file can be read knowing only what lies beneath it.

```
  ui/                     the panel, its buttons, preferences, background jobs
  benchmarks/             the five built-in benchmarks
     │
  planning/   check.py   executor.py      from a request to a plan; checking the result; running it
     │
  tools/                  the 56 tools (tools/paint.py is shared painting code under the rest)
     │
  parts/                  finding the part of a model a step means
  services/               network: the planner, Jev, the model libraries
     │
  core/                   errors, parameter types, the tool registry, Blender helpers, units,
                          threads, preferences as a dict, words, the log
```

`__init__.py` at the top holds the add-on's metadata (`bl_info`) and registers its classes with Blender. Importing `tools/` loads every tool module, and each module adds its tools to the registry as it loads.

## Where everything is

Line counts are for version 0.23.0.

### `core/`: the base

| File | Lines | What it holds |
|---|---:|---|
| `errors.py` | 28 | The exceptions: `ToolError` (a tool can't do what was asked; shown as the result), `ServiceError` (a network call failed), `StepBlocked` (a step can't be planned), `_NoFit` (the chosen tool turns a step down, so it is routed again) |
| `params.py` | 57 | Parameter types a tool declares: `P_num`, `P_int`, `P_vec`, `P_color`, `P_str`, `P_bool`, `P_obj`, `P_parts`, `P_internal`, `P_choice` |
| `registry.py` | 203 | The routing tree Jev reads: `SUBSYSTEMS` (9 areas) and `CATEGORIES` (36); the `@tool` decorator and the `TOOLS` registry; `_tools_in` |
| `blender.py` | 216 | Helpers for Blender data: scene and collection, selecting, object mode, bounding boxes, aiming cameras and lights, geometry-nodes inputs, finding objects by name, which vehicle rig an object belongs to, the folder for rendered pictures |
| `units.py` | 94 | Real sizes: the scene's unit, an object's own scale, converting a tool's lengths from metres before it runs |
| `threads.py` | 54 | `_call_on_main` (background code asks the main thread to do Blender work) and `_note` (live progress) |
| `config.py` | 164 | `cfg_from_prefs`: the preferences as a plain dictionary; the planner presets, the Jev providers, `ADDON_ID` |
| `describe.py` | 327 | Objects and materials in words and measures: colour names, what a material looks like, gaps between boxes, what a camera sees |
| `words.py` | 21 | `_tokens`: text split into comparable words |
| `logs.py` | 15 | `log`: the "V12 log" text block in the .blend file |

### `services/`: network calls

| File | Lines | What it holds |
|---|---:|---|
| `llm.py` | 837 | **`llm_json`**, the one door to the planner (Ollama or OpenRouter, always answering JSON that fits a schema), and **`jev_ask`**, the one door to Jev. Also the graphics-card check and model suggestions |
| `libraries.py` | 993 | Poly Haven, Sketchfab, Poly Pizza and Icosa Gallery: search, licence checks, Jev choosing a model from thumbnails, downloads; Poly Haven textures |

### `parts/`: finding the part a step means

| File | Lines | What it holds |
|---|---:|---|
| `geometry.py` | 60 | Mesh facts cached per mesh: vertices that share a spot, normals pointing out or in |
| `skin.py` | 244 | Which faces are the outside of an object, worked out by casting rays |
| `finder.py` | 1,472 | Meshes split into pieces and regions; `render_part_marks` draws each candidate part in its own colour; `resolve_part` and `resolve_part_deep` ask Jev which one the words mean; the areas of an object (top, front, …); `P_part` |

### `tools/`: the 56 tools

| File | Lines | Tools |
|---|---:|---|
| `modeling.py` | 1,215 | `add_primitive`, `move_object`, `rotate_object`, `scale_object`, `set_dimensions`, `place_relative`, `duplicate_object`, `parent_object`, `join_objects`, `add_bevel`, `add_subdivision`, `add_mirror`, `add_array`, `add_solidify`, `set_shading`, `boolean_cut`, `press_into` |
| `paint.py` | 408 | No tools: shared painting code. Finishes, making and assigning materials, painting one found part, building and removing stripes |
| `materials.py` | 177 | `set_material`, `set_procedural_material` |
| `stripes.py` | 245 | `add_stripes` |
| `texturing.py` | 325 | `restore_materials`, `apply_image_texture`, `apply_library_texture` |
| `uv.py` | 290 | `uv_unwrap` |
| `blender_ops.py` | 675 | `mesh_operation`, `uv_operation`: Blender's own commands, read from its live list |
| `rigging.py` | 67 | `add_bone_chain`, `bind_to_armature` |
| `animation.py` | 60 | `keyframe_transform`, `set_frame_range` |
| `simulation.py` | 199 | `add_rigid_body`, `add_cloth`, `add_collision`, `fluid_domain`, `fluid_flow`, `fluid_effector` |
| `rendering.py` | 437 | `add_light`, `add_camera`, `frame_camera`, `arrange_cameras`, `light_around`, `render_settings`, `render` |
| `scene.py` | 39 | `delete_object`, `export_gltf` |
| `assembly.py` | 193 | `build_assembly` |
| `library.py` | 196 | `import_asset` |
| `vehicles.py` | 845 | `rig_vehicle`, `animate_steering`, `animate_drive`, `reset_object` |
| `settings.py` | 1,264 | `change_setting`: the settings layer, which can change any value Blender itself lists |
| `modifier_stack.py` | 152 | `remove_modifier`, `apply_modifier`, `move_modifier` |
| `geometry_nodes.py` | 347 | `repair_geometry_nodes` |

`tools/__init__.py` imports them all and then fixes the order of `TOOLS`, which is the order Jev is offered tools in: by file in the order above, then by position in the file.

### Planning, checking, running

| File | Lines | What it holds |
|---|---:|---|
| `planning/prompts.py` | 223 | The planner's instructions (`DECOMPOSE_SYSTEM`, `FILL_SYSTEM`), their JSON schemas, and `coerce_args`, which checks and clamps every value |
| `planning/scene_view.py` | 521 | `scene_snapshot`: the scene as text; detailed summaries of the objects a request names; a rendered picture of them for the planner |
| `planning/router.py` | 544 | `build_plan`, `check_steps`, `route_steps`, `jev_route` (see below) |
| `planning/connections.py` | 226 | Test connections |
| `check.py` | 656 | The visual check: `scene_facts`, `capture_views`, `write_checks`, `judge_checks`; and `plan_fix` |
| `executor.py` | 276 | `run_step` and `execute_plan` |

### `ui/` and `benchmarks/`

| File | Lines | What it holds |
|---|---:|---|
| `ui/prefs.py` | 280 | `V12Preferences`: every setting and how the preferences panel draws it |
| `ui/state.py` | 74 | `V12State` (stored on the window manager as `.v12`), `V12Step`, `V12Check` |
| `ui/jobs.py` | 413 | `_start_job` and the chain plan → run → check → fix |
| `ui/operators.py` | 223 | The buttons: Go, Run, remove step, Clear, Check result, Plan fix, pick model, open views, update vehicle path, Test connections |
| `ui/panel.py` | 177 | `V12_PT_panel`, the sidebar panel |
| `benchmarks/` | 2,036 | `parts.py`, `routing.py`, `operators.py`, `settings.py`, `planner.py`: each a benchmark with its button |

## How a request flows

1. **Go.** `V12_OT_plan.execute` (`ui/operators.py`) reads the preferences (`cfg_from_prefs`), takes `scene_snapshot()` on the main thread, and calls `_start_job(build_plan, …)` (`ui/jobs.py`), which runs it on a background thread.
2. **Split.** `build_plan` (`planning/router.py`) has the planner split the request into at most 12 steps (`llm_json` with `DECOMPOSE_SYSTEM`). `check_steps` asks Jev whether a step combines several actions or a part of the request has no step; if so, the planner tries once more, and anything still missing is added in the request's own words.
3. **Route.** `route_steps` handles each step:
   - `jev_route` picks area → category → tool; "no tool fits" is always one of the options;
   - the planner fills the numbers and names (`FILL_SYSTEM`); Jev picks the `P_choice` options;
   - `coerce_args` checks every value, and the tool's `prepare` hook runs if it has one (library search, the setting a step means, the Blender command); `_NoFit` sends the step back to be routed again;
   - `_resolve_parts` finds the part the step names (`parts/finder.py`);
   - a destructive step is checked against the request's own words;
   - the step is marked **ready**, **waits for approval** (below 90%, or a tool that always asks), or **blocked** (below 50%).
4. **Show.** A Blender timer on the main thread picks up the result (`_poll_queue`, `_on_plan_done`, `_load_plan` in `ui/jobs.py`) and the panel draws the plan.
5. **Run.** `V12_OT_run` calls `_do_run`, which downloads any library models first, then calls `execute_plan` (`executor.py`). For each step, `run_step`:
   - turns names into objects and converts lengths to scene units;
   - records the scene, calls the tool (`TOOLS[name]["fn"]`), and says "Nothing changed" if the scene is the same afterwards.
   - The whole plan is one Ctrl+Z.
6. **Check.** `begin_visual_check` (`ui/jobs.py`) measures the scene (`scene_facts`) and renders labelled pictures (`capture_views`) on the main thread. In the background, `verify_job` (`check.py`) has the planner write yes/no questions and Jev answer them from the pictures.
7. **Fix.** Plan fix → `start_fix` → `fix_job` → `plan_fix`, which writes new steps and sends them through the same `route_steps`.

## The rules that hold it together

**Every tool is declared the same way.** A `@tool(...)` decorator (`core/registry.py`) gives the tool's name, area, category, the description Jev reads, and its parameters. The function under it is named `t_<name>`. It receives `a` (the checked arguments) and `st` (the run state), and returns `(message, object)`. Searching for `@tool("add_bevel"` finds any tool and everything about it.

**The parameter type decides who fills the value.**

| Type | Filled in by |
|---|---|
| `P_choice` | Jev |
| `P_internal` | V12's own code, while planning |
| everything else | the planner, then checked by `coerce_args` |

**Two doors to the models.** Every planner call goes through `llm_json` and every Jev call through `jev_ask`, both in `services/llm.py`.

**Two threads, one rule.** Slow work (model calls, downloads) runs on a background thread and never touches Blender data. `_start_job` starts it and checks on it with a timer. When background code needs Blender, it asks the main thread through `_call_on_main`.

**Names that recur.**

| Name | Meaning |
|---|---|
| `cfg` | The preferences as a dictionary (`cfg_from_prefs`): models, keys, `cfg["auto"]` (0.90) and `cfg["reject"]` (0.50) |
| `scene` | The text snapshot of the scene; background code reads this, never Blender |
| `usage` | Counts of model calls and tokens, for the plan summary |
| `report` | A callback that updates the status line |
| `st` | In tools and `executor.py`: the run state (last object made, objects created and changed) |
| `ui` | In `ui/` and `benchmarks/`: the panel's stored state, `context.window_manager.v12` |

## Adding things

- **A tool.** Write it in the `tools/` file for its kind of work, with `@tool`, a category that exists in `CATEGORIES`, and `P_*` parameters. A length given in metres is converted to scene units automatically once the parameter is listed under the tool's name in `LENGTH_PARAMS` (`core/units.py`). Then add a case to `tests/cases.py`. A new tool file must also be added to `tools/__init__.py`.
- **A routing category.** Add it to `CATEGORIES` in `core/registry.py`, with a description that says what it covers and how it differs from its neighbours; that description is what Jev reads.
- **A helper several files need.** Put it in the lowest layer that has what it needs, usually `core/`. A helper that sits higher than one of its users brings back the loops the layers prevent.

## What changed in 0.23.0

The code that runs is the same as in 0.22.0, apart from four edits and one fix:

- **One file became 57.** Every function, class and constant was moved word for word into a file named after its job.
- **Helpers moved down to the layer every user can reach.** Unit conversion had sat with the executor, the main-thread bridge inside texturing, the routing core under the settings heading, and the panel under the planner benchmark. Breaking these loops took moving a few small helpers into `core/` and `parts/geometry.py`.
- **The tool order is set on purpose.** Tool files import each other, so the order they load in no longer matched the order tools were written in. `tools/__init__.py` now sorts `TOOLS` so Jev sees its options in the same order as before.
- **`st` now means one thing.** In `ui/` and `benchmarks/` the panel state is called `ui`.
- **Dead code removed.** `_tokens` was defined twice, and the second definition had replaced the first for every caller. The first is gone, along with the word list only it used.
- **The add-on finds its preferences by its own module name** (`ADDON_ID`), whichever name Blender installs it under.
- **Fix: disabling the add-on while a job runs.** `unregister()` imported `bpy.utils.previews` inside the function, which made `bpy` a local variable for the whole function, so it failed with `UnboundLocalError` whenever a background job was still running.
- **Cached BVH trees are released when Python shuts down**, before Blender checks for unfreed memory. This was only visible when V12 runs as a library, as in the tests.

## How the split was checked

- Every top-level statement of 0.22.0 was compared with its counterpart in the package by syntax tree, ignoring line numbers: 724 identical, 4 changed by the edits listed above, none missing.
- The linter reports no names that aren't defined.
- Loaded side by side in Blender 5.2: the same 56 tools in the same order, with the same parameters and descriptions; registering and unregistering work.
- All 73 rule cases (`tests/run_all.py`) give the same results as 0.22.0, case by case. The two planning probes give the same output.
- The install zip installs and enables through Blender's own add-on installer, and the preferences connect.
- `unregister()` with a job running fails on 0.22.0 and succeeds on 0.23.0.

## Installing

Blender installs the package from a zip. `python3 build_zip.py` writes `dist/v12_assistant-<version>.zip`. In Blender: Edit › Preferences › Add-ons › Install from Disk, then choose the zip.
