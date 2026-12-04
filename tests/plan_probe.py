"""End-to-end planning of an edit step with a scripted Jev and planner: routing -> part/area ->
operation choice -> values -> gate -> run."""
import bpy, os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import addon
m = addon.load(sys.argv[1])   # the add-on: its package folder, or a single .py file
m.register()
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.5)); bpy.context.object.name = "Box"
WANT_OP = sys.argv[2] if len(sys.argv) > 2 else "mesh.extrude_region_move"
def ans(k, choice, conf, probs): return {k: {"choice": choice, "confidence": conf, "probabilities": probs}}
def fake_jev(cfg, state, qs, usage):
    out = {}
    for k, q in qs.items():
        crit = q.get("criteria", {})
        ins = q.get("instructions", "")
        if q["type"] == "noul":
            out[k] = {"noul": 0.9}; continue
        if "Which area of Blender" in ins: c = "modeling"
        elif "Within modeling" in ins: c = "edit_mesh"
        elif "Which tool performs" in ins: c = "mesh_operation" if "mesh_operation" in crit else next(iter(crit))
        elif k == "area": c = "top"
        elif k == "which":
            c = next((kk for kk, v in crit.items() if f"({WANT_OP})" in v), "none")
        else: c = next(iter(crit))
        out.update(ans(k, c, 0.93, {c: 0.93}))
    return out
def fake_llm(cfg, system, user, schema, usage=None, images=None, hard=False):
    props = schema.get("properties", {})
    if "operation" in props:
        return {"object": "Box", "part": "", "operation": "extrude 20 cm upward"}
    if "TRANSFORM_OT_translate.value" in props:
        print("   planner saw:", [l for l in user.splitlines() if l.startswith("- ")][:3])
        return {"TRANSFORM_OT_translate.value": [0, 0, 0.2], "made_up": 3}
    return {}
m.patch("jev_ask", fake_jev)
m.patch("llm_json", fake_llm)
cfg = {"reject": 0.5, "auto": 0.9}
scene = m.scene_snapshot()
plan = m.route_steps(cfg, "Extrude the top of Box 20 cm upward", ["Extrude the top of Box 20 cm upward"], scene, lambda *_: None, {})
s = plan[0]
print("TOOL:", s["tool"], "| STATUS:", s["status"]); print("REASON:", s["reason"]); print("ARGS:", s["args"])
st = {"last": None, "created": {}, "touched": []}
print("RUN:", m.run_step(s["tool"], s["args"], st))
