"""Planner benchmark: which local model plans best on this computer, on
fixed requests taken from real failures.
"""

import json
import math
import os
import re
import time

import bpy

from ..core.errors import ServiceError
from ..core.logs import log
from ..core.blender import _views_dir
from ..core.config import cfg_from_prefs
from ..core.registry import TOOLS
from ..services.llm import _ConnFail, _gpu_memory, _http_json, _HTTPFail, llm_json, LOCAL_LADDER
from ..planning.prompts import _capabilities_text, coerce_args, DECOMPOSE_SYSTEM, FILL_SYSTEM
from ..planning.connections import _ollama_fit
from ..planning.router import (
    _COLOR_WORDS, _decompose_user, _fill_schema, _fill_user, _STEPS_SCHEMA,
)
from ..ui.state import _wrap
from ..ui.jobs import _start_job


# Fixed requests taken from real failures (a left-out rig step, steering and driving merged,
# an invented glass tint, stripes, multi-part scenes), given to each model exactly as V12
# gives them, and scored by fixed rules. Only the planner is asked — no Jev calls, no cost —
# and the user's scene isn't touched (the scenes are written out as text).


def _pb_scene(objs, rigs=None):
    """A scene snapshot as the planner sees it. objs: (name, type, location, part names)."""
    objects = []
    for name, typ, loc, parts in objs:
        e = {"name": name, "type": typ, "location": [float(x) for x in loc]}
        if parts:
            e["parts"], e["part_examples"] = len(parts), list(parts[:6])
        objects.append(e)
    sc = {"active_object": None, "selected": [], "objects": objects,
          "object_count": len(objects) + sum(len(p or []) for *_, p in objs),
          "frame_range": [1, 250], "fps": 24.0, "render_engine": "BLENDER_EEVEE",
          "_all_names": [o[0] for o in objs] + [p for *_, ps in objs for p in (ps or [])],
          "_parts": {}, "_top_of": {}}
    if rigs:
        sc["vehicle_rigs"] = rigs
    return sc


_PB_CAR_PARTS = ["Body", "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR", "Windshield",
                 "Headlight_L", "Headlight_R", "Bumper_F", "Bumper_R", "Mirror_L", "Mirror_R"]
_PB_CAM_LIGHT = [("Camera", "camera", (7.4, -6.9, 5), None), ("Light", "light", (4, 1, 6), None)]
_PB_SCENES = {
    "car": _pb_scene([("Car", "empty", (0, 0, 0), _PB_CAR_PARTS)] + _PB_CAM_LIGHT),
    "car_mesh": _pb_scene([("Car", "mesh", (3, -1, 0), None)] + _PB_CAM_LIGHT),
    "car_rig": _pb_scene([("Car Rig", "armature", (0, 0, 0), None),
                          ("Car", "empty", (0, 0, 0), _PB_CAR_PARTS)] + _PB_CAM_LIGHT,
                         rigs=[{"rig": "Car Rig", "vehicle": "Car",
                                "wheels": ["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"],
                                "steering_bones": True, "animated": "not yet",
                                "how_to_animate": "one step per motion, e.g. 'Animate Car Rig "
                                                  "steering left, then right' or 'Drive Car "
                                                  "Rig 10 m forward'"}]),
    "bottle": _pb_scene([("Perfume Bottle", "mesh", (0, 0, 0), None)] + _PB_CAM_LIGHT),
    "empty": _pb_scene(_PB_CAM_LIGHT),
    "two": _pb_scene([("Cube", "mesh", (-2, 0, 1), None), ("Sphere", "mesh", (2, 0, 1), None)]
                     + _PB_CAM_LIGHT),
    "table": _pb_scene([("Table", "mesh", (0, 0, 0.4), None)] + _PB_CAM_LIGHT),
}


def _rx(pattern):
    r = re.compile(pattern, re.IGNORECASE)
    return lambda text: bool(r.search(text or ""))


def _first(steps, test):
    return next((i for i, x in enumerate(steps) if test(x)), None)


def _any(test):
    return lambda steps: _first(steps, test) is not None


def _before(a, b):
    def f(steps):
        i, j = _first(steps, a), _first(steps, b)
        return i is not None and j is not None and i < j
    return f


def _separate(*tests):
    """No step does two of these things at once."""
    return lambda steps: not any(sum(1 for t in tests if t(x)) > 1 for x in steps)


def _count(lo, hi):
    return lambda steps: lo <= len(steps) <= hi


_RIG, _DRIVE = _rx(r"\brig"), _rx(r"\bdriv|\bforward")
_STEER = _rx(r"steer|\bturn\w* (to the )?(left|right)")
_WOOD, _GLASS = _rx(r"wood|grain"), _rx(r"glass")
_CUBE, _BEVEL, _RENDER = _rx(r"\bcube"), _rx(r"bevel"), _rx(r"\brender")
_TABLE, _VASE = _rx(r"\btable"), _rx(r"\bvase")
_MOVE = _rx(r"\bmove|\braise|\blift|upward|translat")

PB_SPLIT_CASES = [
    {"id": "rig, then drive and steer", "scene": "car",
     "prompt": "Rig the car, then drive it 10 metres forward while steering left and then right.",
     "checks": [("has a rigging step", _any(_RIG)), ("has a driving step", _any(_DRIVE)),
                ("has a steering step", _any(_STEER)),
                ("steering and driving are separate steps",
                 lambda s: not any(_DRIVE(x) and _STEER(x) for x in s)),
                ("rigging is its own step", _any(lambda x: _RIG(x) and not _DRIVE(x)
                                                 and not _STEER(x))),
                ("rigging comes before driving", _before(_RIG, _DRIVE)),
                ("2-5 steps", _count(2, 5))]},
    {"id": "wood cap, glass body", "scene": "bottle",
     "prompt": "Give the bottle cap a wooden texture with detailed grain, and the body of the "
               "bottle a high-quality glass material.",
     "checks": [("the cap gets the wood", _any(lambda x: _WOOD(x) and _rx(r"\bcap")(x))),
                ("the body gets the glass", _any(lambda x: _GLASS(x) and _rx(r"\bbody")(x))),
                ("wood and glass are separate steps",
                 lambda s: not any(_WOOD(x) and _GLASS(x) for x in s)),
                ("no tint invented for the glass",
                 lambda s: not any(_GLASS(x) and _COLOR_WORDS.search(x) for x in s)),
                ("2-4 steps", _count(2, 4))]},
    {"id": "glass, paint + stripe, wheels", "scene": "car",
     "prompt": "Change the windows' materials so that they're intact, high-quality glass. Give "
               "the car's paint a white and black, glossy, high-end finish with a racing stripe "
               "running down the middle of the chassis. Restore the car's wheels so that "
               "they're new, with white rims and high-end rubber.",
     "checks": [("the windows get glass", _any(lambda x: _GLASS(x) and
                                               _rx(r"window|windshield")(x))),
                ("white paint in a step of its own",
                 _any(lambda x: _rx(r"white")(x) and not _rx(r"stripe|rim|wheel|tyre|tire")(x))),
                ("a black stripe in a step of its own",
                 _any(lambda x: _rx(r"stripe")(x) and _rx(r"black")(x)
                      and not _rx(r"rim|tyre|tire|glass")(x))),
                ("white rims", _any(lambda x: _rx(r"\brims?\b")(x) and _rx(r"white")(x))),
                ("rubber tyres", _any(_rx(r"rubber|tyre|tire"))),
                ("rims and tyres are separate steps",
                 _separate(_rx(r"\brims?\b"), _rx(r"rubber|tyres?\b|tires?\b"))),
                ("no photo texture for paint, glass or rubber",
                 lambda s: not any(_rx(r"textur")(x) for x in s)),
                ("5-7 steps", _count(5, 7))]},
    {"id": "undo the material changes", "scene": "car",
     "prompt": "Reset all material and texturing changes.",
     "checks": [("exactly 1 step", _count(1, 1)),
                ("restores the original materials",
                 _any(lambda x: _rx(r"restor|original|revert|reset")(x) and
                      _rx(r"material|textur")(x))),
                ("deletes nothing", lambda s: not any(_rx(r"delet")(x) for x in s)),
                ("doesn't repaint with new materials",
                 lambda s: not any(_rx(r"plain|solid|plastic|gr[ae]y")(x) for x in s))]},
    {"id": "race stripes", "scene": "car_mesh",
     "prompt": "Add black race stripes running down the middle of the car",
     "checks": [("mentions stripes", _any(_rx(r"stripe"))), ("keeps them black",
                                                             _any(_rx(r"black"))),
                ("deletes nothing", lambda s: not any(_rx(r"delet|remov")(x) for x in s)),
                ("1-2 steps", _count(1, 2))]},
    {"id": "cube, bevel, render", "scene": "empty",
     "prompt": "Add a red cube, bevel its edges, then render an image of it.",
     "checks": [("adds a cube", _any(_CUBE)), ("makes it red", _any(_rx(r"\bred\b"))),
                ("bevels", _any(_BEVEL)), ("renders", _any(_RENDER)),
                ("cube, bevel and render are separate steps",
                 _separate(_rx(r"\b(add|create|insert)\s+(?:(?!bevel)\w+\s+){0,3}cube\b"),
                           _BEVEL, _RENDER)),
                ("cube before bevel before render",
                 lambda s: _before(_CUBE, _BEVEL)(s) and _before(_BEVEL, _RENDER)(s)),
                ("3-4 steps", _count(3, 4))]},
    {"id": "table scene, five parts", "scene": "empty",
     "prompt": "Make a low wooden table with four legs, put a vase on top of it, give the vase "
               "a blue ceramic material, then add a sun light and a camera that looks at the "
               "table.",
     "checks": [("makes the table", _any(_TABLE)), ("adds the vase", _any(_VASE)),
                ("blue ceramic on the vase", _any(lambda x: _rx(r"blue")(x) and
                                                  _rx(r"ceramic")(x))),
                ("adds a sun light", _any(_rx(r"\bsun"))), ("adds a camera",
                                                            _any(_rx(r"camera"))),
                ("table, vase, light and camera are separate steps",
                 _separate(_rx(r"table.*\bleg|\blegs?\b"), _rx(r"\bput\b.*\bvase|\bvase\b.*\bon\b"),
                           _rx(r"\bsun"), _rx(r"camera"))),
                ("table before vase", _before(_TABLE, _VASE)), ("4-8 steps", _count(4, 8))]},
    {"id": "one object only", "scene": "two",
     "prompt": "Make the sphere metallic gold.",
     "checks": [("exactly 1 step", _count(1, 1)), ("names the sphere", _any(_rx(r"sphere"))),
                ("gold", _any(_rx(r"gold"))),
                ("leaves the cube alone", lambda s: not any(_CUBE(x) for x in s))]},
    {"id": "clear keys, then move", "scene": "car",
     "prompt": "Delete the car's keyframes and move it 2 metres up.",
     "checks": [("clears the keyframes", _any(_rx(r"key ?frame|animation"))),
                ("moves it up", _any(lambda x: _MOVE(x) or _rx(r"\bup\b")(x))),
                ("keyframes first", _before(_rx(r"key ?frame|animation"), _MOVE)),
                ("clearing and moving are separate steps",
                 _separate(_rx(r"key ?frame|animation"), _MOVE)),
                ("2-3 steps", _count(2, 3))]},
]


def _near(v, want, tol):
    try:
        return abs(float(v) - want) <= tol
    except (TypeError, ValueError):
        return False


def _legs(parts):
    n = {"none": 1, "left_right": 2, "front_back": 2, "four_corners": 4}
    return sum(n.get(p.get("mirror"), 1) for p in parts if _rx(r"\bleg")(p.get("name")))


PB_FILL_CASES = [
    {"id": "clear glass on the body", "scene": "bottle", "tool": "set_material",
     "prompt": "Give the bottle cap a wooden texture with detailed grain, and the body of the "
               "bottle a high-quality glass material.",
     "step": "Give the body of the Perfume Bottle a high-quality glass material",
     "checks": [("object: Perfume Bottle", lambda a: a.get("object") == "Perfume Bottle"),
                ("part: the body", lambda a: _rx(r"body")(a.get("part"))),
                ("no tint invented", lambda a: min(a.get("color") or [0]) >= 0.85)]},
    {"id": "black rubber tyres", "scene": "car_mesh", "tool": "set_material",
     "prompt": "Restore the car's wheels so that they're new, with white rims and high-end "
               "rubber.",
     "step": "Give the tyres of Car black rubber",
     "checks": [("object: Car", lambda a: a.get("object") == "Car"),
                ("part: the tyres", lambda a: _rx(r"tyre|tire")(a.get("part"))),
                ("black", lambda a: max(a.get("color") or [1]) <= 0.2)]},
    {"id": "cube size and height", "scene": "empty", "tool": "add_primitive",
     "prompt": "Add a red cube 3 metres wide, 4 metres above the ground",
     "step": "Add a cube 3 metres wide, 4 metres above the ground",
     "checks": [("size 3 m", lambda a: _near(a.get("size"), 3, 0.05)),
                ("4 m up (centre at 4-5.5 m)",
                 lambda a: 3.95 <= float((a.get("location") or [0, 0, 0])[2]) <= 5.55)]},
    {"id": "drive distance and time", "scene": "car_rig", "tool": "animate_drive",
     "prompt": "Drive the car 25 m forward over 6 seconds",
     "step": "Drive Car Rig 25 m forward over 6 seconds",
     "checks": [("rig: Car Rig", lambda a: a.get("rig") == "Car Rig"),
                ("25 m", lambda a: _near(a.get("distance"), 25, 0.01)),
                ("6 s", lambda a: _near(a.get("seconds"), 6, 0.01))]},
    {"id": "move up from where it is", "scene": "car_mesh", "tool": "move_object",
     "prompt": "Move the car 2 metres up", "step": "Move the car 2 metres up",
     "checks": [("object: Car", lambda a: a.get("object") == "Car"),
                ("ends at (3, -1, 2)", lambda a: all(_near(x, w, 0.05) for x, w in zip(
                    a.get("location") or [], [0, 0, 2] if a.get("relative") else [3, -1, 2])))]},
    {"id": "black stripes", "scene": "car_mesh", "tool": "add_stripes",
     "prompt": "Add black race stripes running down the middle of the car",
     "step": "Add black race stripes running down the middle of the car",
     "checks": [("object: Car", lambda a: a.get("object") == "Car"),
                ("black", lambda a: max(a.get("color") or [1]) <= 0.15),
                ("automatic or a plausible width",
                 lambda a: float(a.get("width") or 0) == 0 or 0.05 <= float(a["width"]) <= 0.8)]},
    {"id": "camera 5 m in front", "scene": "table", "tool": "add_camera",
     "prompt": "Add a camera that looks at the table from the front, 5 metres away",
     "step": "Add a camera that looks at the table from the front, 5 metres away",
     "checks": [("target: Table", lambda a: a.get("target") == "Table"),
                ("about 5 m away", lambda a: 3.5 <= math.dist(
                    a.get("location") or [0, 0, 0], (0, 0, 0.4)) <= 6.5),
                ("in front (negative Y)", lambda a: float((a.get("location") or [0, 0, 0])[1])
                 < -1)]},
    {"id": "low table from parts", "scene": "empty", "tool": "build_assembly",
     "prompt": "Make a low wooden table with four legs",
     "step": "Make a low wooden table with four legs",
     "checks": [("a table top", lambda a: any(_rx(r"top|surface")(p["name"])
                                              for p in a.get("parts") or [])),
                ("exactly 4 legs (after mirroring)", lambda a: _legs(a.get("parts") or []) == 4),
                ("low (legs at most 0.6 m)", lambda a: all(
                    p["dimensions"][2] <= 0.6 for p in a.get("parts") or []
                    if _rx(r"\bleg")(p["name"])) and _legs(a.get("parts") or []) > 0),
                ("wood-coloured top", lambda a: any(
                    _rx(r"top|surface")(p["name"]) and p["color"][0] > p["color"][1] >
                    p["color"][2] for p in a.get("parts") or []))]},
]


def _pb_run_case(cfg, case, kind, usage):
    scene = _PB_SCENES[case["scene"]]
    if kind == "split":
        dec = llm_json(cfg, DECOMPOSE_SYSTEM + _capabilities_text(),
                       _decompose_user(scene, case["prompt"]), _STEPS_SCHEMA, usage, hard=True)
        out = [str(x).strip() for x in (dec.get("steps") or []) if str(x).strip()][:12]
        return out, out
    tdef = TOOLS[case["tool"]]
    params = {k: s for k, s in tdef["params"].items() if s["kind"] not in ("choice", "internal")}
    raw = llm_json(cfg, FILL_SYSTEM, _fill_user(case["tool"], tdef, params, scene, [],
                                                case["prompt"], case["step"]),
                   _fill_schema(params), usage,
                   hard=any(s["kind"] == "parts" for s in params.values()))
    args, _ = coerce_args(tdef, raw)
    return args, {k: args.get(k) for k in params}


def _ollama_caps(cfg, model):
    try:
        return _http_json("POST", cfg["ollama_url"] + "/api/show", {"model": model},
                          timeout=10).get("capabilities") or []
    except (_ConnFail, _HTTPFail, ValueError, AttributeError):
        return []


def _ollama_unload(cfg, model):
    try:
        _http_json("POST", cfg["ollama_url"] + "/api/generate",
                   {"model": model, "keep_alive": 0}, timeout=30)
    except (_ConnFail, _HTTPFail, ValueError):
        pass


def run_planner_benchmark(cfg, models, compare_thinking, report):
    """Background: every case on every model (and thinking setting), scored by rules."""
    cases = [("split", c) for c in PB_SPLIT_CASES] + [("fill", c) for c in PB_FILL_CASES]
    runs = []
    for model in models:
        caps = _ollama_caps(cfg, model)
        thinks = ["OFF", "HARD"] if compare_thinking and "thinking" in caps else \
            [cfg.get("local_think", "HARD") if "thinking" in caps or not caps else "OFF"]
        for think in thinks:
            mcfg = dict(cfg, ollama_model=model, local_think=think, planner="OLLAMA")
            run = {"model": model, "think": think, "can_think": "thinking" in caps,
                   "vision": "vision" in caps, "cases": [], "missing": False}
            runs.append(run)
            for k, (kind, case) in enumerate(cases):
                report(f"Planner benchmark: {model}, thinking {think.lower()}, case "
                       f"{k + 1}/{len(cases)}…")
                u = {"llm_calls": 0}
                t0 = time.time()
                row = {"kind": kind, "id": case["id"]}
                try:
                    out, shown = _pb_run_case(mcfg, case, kind, u)
                    row["passed"] = [n for n, test in case["checks"] if _safe_check(test, out)]
                    row["failed"] = [n for n, test in case["checks"] if n not in row["passed"]]
                    row["output"] = shown
                except ServiceError as e:
                    if "doesn't have the model" in str(e):
                        run["missing"] = True
                        break
                    row["error"] = str(e)[:200]
                    row["passed"], row["failed"] = [], [n for n, _ in case["checks"]]
                row["score"] = len(row["passed"]) / max(1, len(case["checks"]))
                row["seconds"] = round(time.time() - t0 - u.get("llm_load_s", 0.0), 2)
                row["load_s"] = round(u.get("llm_load_s", 0.0), 1)
                row["tokens"], row["gen_s"] = u.get("llm_out_tokens", 0), u.get("llm_gen_s", 0)
                run["cases"].append(row)
            run["fit"] = _ollama_fit(mcfg, model)
            if run["missing"]:
                break
        _ollama_unload(cfg, model)  # make room for the next model
    return {"runs": runs, "gpu": _gpu_memory(), "when": time.strftime("%Y-%m-%d %H:%M")}


def _safe_check(test, out):
    try:
        return bool(test(out))
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        return False


_THINK_LABEL = {"OFF": "off", "HARD": "plan+fix", "ALL": "every call"}


def _pb_summary(run):
    def avg(kind):
        sc = [c["score"] for c in run["cases"] if c["kind"] == kind]
        return sum(sc) / len(sc) if sc else 0.0
    toks = sum(c["tokens"] for c in run["cases"])
    gen = sum(c["gen_s"] for c in run["cases"])
    secs = [c["seconds"] for c in run["cases"]]
    return {"split": avg("split"), "fill": avg("fill"),
            "overall": (avg("split") + avg("fill")) / 2,
            "s_per_call": sum(secs) / len(secs) if secs else 0.0,
            "tps": toks / gen if gen else 0.0,
            "errors": sum(1 for c in run["cases"] if "error" in c)}


def _pb_report(result):
    runs = [r for r in result["runs"] if not r["missing"]]
    gpu = result.get("gpu")
    lines = [f"V12 planner benchmark — {result['when']}"
             + (f" — GPU: {gpu['name']}, {gpu['gb']:.0f} GB" if gpu else ""),
             f"{len(PB_SPLIT_CASES)} requests to split into steps and {len(PB_FILL_CASES)} steps "
             "to fill arguments for, taken from earlier V12 failures and scored by fixed rules. "
             "Only the planner is asked (no Jev calls); your scene isn't touched.", ""]
    for r in result["runs"]:
        if r["missing"]:
            lines.append(f"(skipped {r['model']}: not downloaded — ollama pull {r['model']})")
    head = f"{'model':<22}{'thinking':<11}{'steps':>7}{'args':>7}{'overall':>9}" \
           f"{'s/call':>8}{'tok/s':>7}{'on GPU':>8}"
    lines += [head, "-" * len(head)]
    best = None
    for r in runs:
        s = _pb_summary(r)
        fit = f"{r['fit'][1]:.0%}" if r.get("fit") else "?"
        lines.append(f"{r['model'][:21]:<22}{_THINK_LABEL.get(r['think'], r['think']):<11}"
                     f"{s['split']:>7.0%}{s['fill']:>7.0%}{s['overall']:>9.0%}"
                     f"{s['s_per_call']:>8.1f}{s['tps']:>7.0f}{fit:>8}"
                     + (f"  ({s['errors']} errors)" if s["errors"] else ""))
        key = (round(s["overall"], 2), -s["s_per_call"])
        if best is None or key > best[0]:
            best = (key, r, s)
    if best:
        r, s = best[1], best[2]
        lines += ["", f"Best here: {r['model']} with thinking {_THINK_LABEL[r['think']]} "
                      f"({s['overall']:.0%}, {s['s_per_call']:.1f} s per call). To use it: "
                      f"Local model = {r['model']}, Thinking = "
                      + {"OFF": "Off", "HARD": "Planning and fixes",
                         "ALL": "Every call"}[r["think"]] + "."]
    lines += ["", "s/call excludes the time to load the model. 'on GPU' below 100% means part of "
                  "the model runs on the CPU, which is much slower.", ""]
    for r in runs:
        lines.append(f"== {r['model']} — thinking {_THINK_LABEL.get(r['think'], r['think'])}")
        for c in r["cases"]:
            mark = "✓" if c["score"] == 1 else "~" if c["score"] > 0 else "✗"
            lines.append(f"  {mark} {c['kind']:<5} {c['id']:<28} "
                         f"{len(c['passed'])}/{len(c['passed']) + len(c['failed'])}  "
                         f"{c['seconds']:.1f} s")
            if "error" in c:
                lines.append(f"        error: {c['error']}")
            for f_ in c["failed"]:
                lines.append(f"        missed: {f_}")
            if "output" in c and c["score"] < 1:
                o = c["output"]
                lines.append("        got: " + (" | ".join(f"{i + 1}. {x}" for i, x in
                                                         enumerate(o)) if isinstance(o, list)
                                              else json.dumps(o)[:300]))
        lines.append("")
    return "\n".join(lines), best


PLANNER_BENCH_TEXT = "V12 Planner Benchmark"


def _installed_ladder_models(cfg):
    """The configured local model plus every installed model from V12's list."""
    try:
        tags = _http_json("GET", cfg["ollama_url"] + "/api/tags", timeout=3)
        names = [m.get("name", "") for m in tags.get("models", [])]
    except (_ConnFail, _HTTPFail, ValueError, AttributeError):
        names = []
    have = {n[:-7] if n.endswith(":latest") else n for n in names}
    out = [cfg["ollama_model"]]
    out += [m["tag"] for m in LOCAL_LADDER if m["tag"] in have and m["tag"] not in out]
    return out


class V12_OT_planner_benchmark(bpy.types.Operator):
    bl_idname = "v12.planner_benchmark"
    bl_label = "Planner benchmark"
    bl_description = ("Compare local planner models on this computer: 17 fixed planning jobs "
                      "taken from earlier V12 failures, scored by rules, with speed and how much "
                      "of each model fits on the GPU. Free (no Jev calls); takes a few minutes "
                      "per model. Report: Text Editor › 'V12 Planner Benchmark'")

    models: bpy.props.StringProperty(
        name="Models", description="Ollama model names, separated by commas")
    compare_thinking: bpy.props.BoolProperty(
        name="Try with and without thinking", default=True,
        description="Run each model that can think twice: thinking off, and thinking on "
                    "planning and fixes. Doubles the time")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def invoke(self, context, event):
        cfg = cfg_from_prefs()
        if not self.models:
            self.models = ", ".join(_installed_ladder_models(cfg))
        return context.window_manager.invoke_props_dialog(self, width=460)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "models")
        col.prop(self, "compare_thinking")
        _wrap(col, "Add any model you've pulled. The list starts with your current model and "
                   "the installed models from V12's list (" + ", ".join(
                       m["tag"] for m in LOCAL_LADDER) + ").", 440)

    def execute(self, context):
        ui = context.window_manager.v12
        cfg = cfg_from_prefs()
        models = [m.strip() for m in self.models.split(",") if m.strip()] or \
            [cfg["ollama_model"]]
        ui.status = f"Planner benchmark: {len(models)} model(s)…"

        def done(result):
            text, best = _pb_report(result)
            txt = bpy.data.texts.get(PLANNER_BENCH_TEXT) or bpy.data.texts.new(PLANNER_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "planner_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1, default=str)
            except OSError:
                pass
            if best:
                r, s = best[1], best[2]
                ui.status = (f"Planner benchmark: best here is {r['model']} with thinking "
                             f"{_THINK_LABEL[r['think']]} ({s['overall']:.0%} of checks, "
                             f"{s['s_per_call']:.1f} s per call). Full report: Text Editor › "
                             f"'{PLANNER_BENCH_TEXT}'.")
            else:
                ui.status = ("Planner benchmark: none of the models could run — see Text "
                             f"Editor › '{PLANNER_BENCH_TEXT}'.")
            log("BENCHMARK " + ui.status)
        _start_job(run_planner_benchmark, (cfg, models, self.compare_thinking), done,
                   on_error=lambda m: f"Planner benchmark failed: {m}")
        return {'FINISHED'}
