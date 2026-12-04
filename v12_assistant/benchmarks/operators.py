"""Operator benchmark: does V12 find the Blender command a step means?"""

import json
import os

import bpy

from .. import bl_info
from ..core.errors import ServiceError
from ..core.logs import log
from ..core.blender import _views_dir
from ..core.config import cfg_from_prefs
from ..services.llm import _fmt_top
from ..tools.blender_ops import _choose_operation, OP_SHORTLIST
from ..ui.jobs import _start_job


# Two stages, as for settings: V12's own word matching shortlists 12 of Blender's live list,
# then Jev chooses. Nothing is planned or run and the scene isn't read.
OP_BENCH_TEXT = "V12 Operator Benchmark"
# (what the step asks, in a planner's words; 'mesh' or 'uv'; the operations that are right).
# () = none of Blender's operations should be chosen.
OP_CASES = [
    ("extrude the top 20 cm upward", "mesh",
     ("mesh.extrude_region_move", "mesh.extrude_context_move", "mesh.extrude_faces_move",
      "mesh.extrude_region", "mesh.extrude_context")),
    ("push the top face out 5 cm along its normal", "mesh",
     ("mesh.extrude_region_shrink_fatten", "mesh.extrude_region_move",
      "mesh.extrude_context_move", "mesh.extrude_faces_move")),
    ("inset the top face by 1 cm", "mesh", ("mesh.inset",)),
    ("bevel the edges by 5 mm with 3 segments", "mesh", ("mesh.bevel",)),
    ("fill the holes", "mesh", ("mesh.fill_holes", "mesh.fill")),
    ("fill the open end with a grid of faces", "mesh", ("mesh.fill_grid",)),
    ("merge points closer than 1 mm", "mesh", ("mesh.remove_doubles",)),
    ("flip the normals", "mesh", ("mesh.flip_normals",)),
    ("recalculate the normals so they point outward", "mesh", ("mesh.normals_make_consistent",)),
    ("triangulate the faces", "mesh", ("mesh.quads_convert_to_tris",)),
    ("turn the triangles back into quads", "mesh", ("mesh.tris_convert_to_quads",)),
    ("subdivide the faces twice", "mesh", ("mesh.subdivide",)),
    ("dissolve the top face", "mesh", ("mesh.dissolve_faces", "mesh.delete")),
    ("delete the bottom faces", "mesh", ("mesh.delete",)),
    ("mark seams on the edges", "mesh", ("mesh.mark_seam",)),
    ("mark the edges as sharp", "mesh", ("mesh.mark_sharp",)),
    ("make it symmetric from left to right", "mesh", ("mesh.symmetrize",)),
    ("turn the faces into a wireframe 1 cm thick", "mesh", ("mesh.wireframe",)),
    ("smooth out the bumps of the surface", "mesh",
     ("mesh.vertices_smooth", "mesh.vertices_smooth_laplacian")),
    ("poke a point into the middle of each face", "mesh", ("mesh.poke",)),
    ("bridge the two open edge loops", "mesh", ("mesh.bridge_edge_loops",)),
    ("split the top faces off into a separate object", "mesh", ("mesh.separate",)),
    ("simplify the flat areas by dissolving edges that aren't needed", "mesh",
     ("mesh.dissolve_limited", "mesh.decimate")),
    ("round the opening into a perfect circle", "mesh", ("mesh.circularize",)),
    ("give the faces a thickness of 2 cm", "mesh", ("mesh.solidify",)),
    ("shade the faces smooth", "mesh", ("mesh.faces_shade_smooth",)),
    ("pack the UV islands with a small margin", "uv", ("uv.pack_islands",)),
    ("make all the UV islands the same scale", "uv", ("uv.average_islands_scale",)),
    ("reset the UVs", "uv", ("uv.reset",)),
    ("weld the UVs that are close together", "uv", ("uv.weld", "uv.remove_doubles")),
    ("line the UVs up along U", "uv", ("uv.align",)),
    ("minimize the stretch of the UVs", "uv", ("uv.minimize_stretch",)),
    # nothing of Blender's mesh or UV operations should take these
    ("sculpt wrinkles into the forehead", "mesh", ()),
    ("paint the vertex weights for the arm bone", "mesh", ()),
    ("give it a red glossy material", "mesh", ()),
    ("export the UV layout to an image file", "uv", ()),
]


def run_op_benchmark(cfg, report):
    """Background thread. For every case: is a right operation on the shortlist, and which
    does Jev choose? Nothing is planned or run."""
    usage = {"jev_calls": 0, "jev_tokens": 0}
    rows, errors = [], 0
    for i, (words, fam, want) in enumerate(OP_CASES):
        report(f"Operator benchmark: step {i + 1}/{len(OP_CASES)}…")
        row = {"step": words, "family": fam, "expected": list(want)}
        try:
            e, conf, named, short, cat = _choose_operation(
                cfg, words, words, words, fam, "the object", usage)
            got = e["id"] if e else "none"
            if e and conf < cfg["reject"]:
                got = "unsure"
            row.update(got=got, conf=round(conf, 3), top=named[:3],
                       shortlist=[x["id"] for x in short], offered=len(cat),
                       on_list=bool(set(want) & {x["id"] for x in short}) if want else None)
        except ServiceError as ex:
            errors += 1
            row.update(got="error", conf=0.0)
            if errors > 4:
                raise ServiceError(f"Benchmark stopped after repeated Jev errors: {ex}")
        row["right"] = (row["got"] in want) if want else row["got"] in ("none", "unsure")
        rows.append(row)
    return {"rows": rows, "usage": usage,
            "version": ".".join(str(x) for x in bl_info["version"]),
            "blender": ".".join(str(x) for x in bpy.app.version)}


def _op_report(result):
    rows = result["rows"]
    done = [r for r in rows if r["got"] != "error"]
    real = [r for r in done if r["expected"]]
    none = [r for r in done if not r["expected"]]
    right = sum(1 for r in done if r["right"])
    listed = sum(1 for r in real if r["on_list"])
    u = result["usage"]
    lines = ["V12 OPERATOR BENCHMARK — does V12 find the Blender operation a step means?",
             f"V12 {result.get('version', '?')} in Blender {result.get('blender', '?')}; "
             f"{len(rows)} steps. Nothing was planned or run; every real step would wait for "
             "approval anyway.", "",
             f"Right: {right} of {len(done)}",
             f"  A right operation on V12's shortlist of {OP_SHORTLIST}: {listed} of {len(real)}",
             f"  Jev chose a right one: {sum(1 for r in real if r['right'])} of {len(real)}",
             f"  Steps no operation should take, turned down: "
             f"{sum(1 for r in none if r['right'])} of {len(none)}",
             f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
             f"≈${u.get('jev_cost', 0.0):.4f}"]
    wrong = [r for r in done if not r["right"]]
    if wrong:
        lines += ["", "Not right — expected, what Jev chose, its top answers, the shortlist:"]
        for r in wrong:
            lines.append(f"  \"{r['step']}\" ({r['family']}): expected "
                         f"{' or '.join(r['expected']) or 'none'}, got {r['got']} "
                         f"({r['conf']:.0%})")
            lines.append(f"      Jev: {_fmt_top(r.get('top') or [])}")
            lines.append(f"      shortlist: {', '.join(r.get('shortlist') or []) or '(empty)'}")
    else:
        lines += ["", "Every step was right."]
    return "\n".join(lines), {"right": right, "of": len(done), "listed": listed,
                               "real": len(real)}


class V12_OT_op_benchmark(bpy.types.Operator):
    bl_idname = "v12.op_benchmark"
    bl_label = "Run operator benchmark"
    bl_description = (f"Measure whether V12 finds the Blender mesh or UV operation a step "
                      f"means: {len(OP_CASES)} steps, about {len(OP_CASES)} Jev calls (a "
                      "fraction of a cent). Nothing is planned or run and your scene isn't "
                      f"read; the report goes to the Text Editor ('{OP_BENCH_TEXT}')")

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
            text, summ = _op_report(result)
            txt = bpy.data.texts.get(OP_BENCH_TEXT) or bpy.data.texts.new(OP_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "op_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            ui.status = (f"Operator benchmark: {summ['right']}/{summ['of']} right; a right "
                         f"operation was on the shortlist in {summ['listed']}/{summ['real']}. "
                         f"Full report: Text Editor › '{OP_BENCH_TEXT}'.")
            log("BENCHMARK " + ui.status)
        _start_job(run_op_benchmark, (cfg,), done,
                   on_error=lambda m: f"Operator benchmark failed: {m}")
        return {'FINISHED'}
