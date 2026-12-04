# V12 tests

These scripts test the add-on, the `v12_assistant` package one folder up, without opening Blender's window. They run Blender as a Python library, the `bpy` package, so each tool can be tried on a scene built in code.

## What each file does

**Loading the add-on**

| File | What it does |
|---|---|
| `addon.py` | Loads V12 for the other scripts, whichever shape it has: the package (0.23.0 and later) or a single `.py` file (0.22.0 and earlier, for comparing versions). `patch()` swaps a function such as `jev_ask` in every file of the package that imported it, which is how the planning checks put scripted answers in place of Jev and the planner. |

**Rule tests** (since version 0.21.0)

| File | What it does |
|---|---|
| `cases.py` | The test cases: one call per tool, the setup each needs, and for some cases which values must go up, down or stay the same. Sizes are in metres. |
| `rules_run.py` | Runs one case through the seven rules. It builds a small test scene (a ground plane, a box, a ball, a cutter, studs and a car with four wheels) in five ways that are the same in metres, and compares the results. |
| `run_all.py` | Runs every case, each in its own Blender process, writes `results_<tag>.json` and prints a summary. |

The seven rules are: real sizes, stays local, undo restores, stays editable, says when nothing happened, same result, and goes the way asked. The site's [Testing page](../docs/testing.html) explains each one in plain words.

**Checks of planning, with a stand-in for Jev and the planner**

| File | What it does |
|---|---|
| `route_probe.py` | Replays the routing of "Enable GPU Compute as the Cycles render device" with Jev's recorded answers, to check that a close "nothing fits" answer sends the step on to the settings tool. |
| `plan_probe.py` | Plans and runs "Extrude the top of Box 20 cm upward" from start to finish (routing, the area, the choice of Blender command, the values, the approval gate, the run), with scripted answers in place of Jev and the planner. |

**The census of Blender's commands** (phase 0 of the operator plan)

| File | What it does |
|---|---|
| `ops_census.py` | Lists every command Blender describes and sorts them by rule into those never to be offered, the mesh and UV ones, and later groups. Writes a JSON file. |
| `ops_try.py` | Tries one mesh or UV command on a test shape in edit mode and reports what it did. |
| `run_trials.py` | Runs `ops_try.py` on every mesh and UV command from the census, each in its own process, so one crash can't stop the rest. Expects the census as `census.json` in this folder. |

## Running them

1. Make a Python environment with Blender's `bpy` package. It needs the Python version that the `bpy` release on PyPI is built for (Python 3.13 for Blender 5.x):

   ```
   python3.13 -m venv bvenv
   bvenv/bin/pip install bpy
   ```

2. From the repository's top folder, run every rule case and name the run:

   ```
   V12_BPY=bvenv/bin/python bvenv/bin/python tests/run_all.py mytag
   ```

   Add a module name and a comma-separated list of case names to run only some cases:

   ```
   V12_BPY=bvenv/bin/python bvenv/bin/python tests/run_all.py mytag v12_assistant "add_bevel,mesh_operation extrude top"
   ```

3. The two planning checks take the add-on's folder (or an old version's `.py` file):

   ```
   bvenv/bin/python tests/route_probe.py v12_assistant
   bvenv/bin/python tests/plan_probe.py v12_assistant
   ```

4. To compare with an earlier single-file version, copy it into the top folder under another name (for example `v12_022.py`, from the commit for 0.22.0) and give that name to `run_all.py`:

   ```
   V12_BPY=bvenv/bin/python bvenv/bin/python tests/run_all.py old022 v12_022
   ```

`V12_BPY` is the Python that has `bpy`. Without it, the scripts use the Python that runs them.

## Expected results for 0.22.0 and 0.23.0

The same for both: 0.23.0 split the add-on into files without changing what it does, and every case gives the same result on both versions. 73 cases. Real sizes: 60 pass, 13 fail, all 13 on the unevenly scaled scene, where Blender can't keep one width right in every direction; V12 says so in its result. Every other rule passes wherever it applies.
