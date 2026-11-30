"""Phase 0 worker: try ONE operator on a test part in edit mode, without a window.
Usage: python ops_try.py <family> <name>   -> prints one line 'RESULT {json}'."""
import sys, json, hashlib
import bpy, bmesh

args = [a for a in sys.argv[1:] if not a.startswith("--")]
fam, name = args[-2], args[-1]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2)
o = bpy.context.object
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.subdivide(number_cuts=3)
bpy.ops.uv.smart_project()
bpy.ops.mesh.select_all(action='DESELECT')
bm = bmesh.from_edit_mesh(o.data)
for f in bm.faces:          # "the part": the middle of the top
    c = f.calc_center_median()
    f.select = f.normal.z > 0.9 and abs(c.x) < 0.6 and abs(c.y) < 0.6
bm.select_flush_mode()
bmesh.update_edit_mesh(o.data)


def snap():
    bm = bmesh.from_edit_mesh(o.data)
    geo = hashlib.md5()
    geo.update(f"{len(bm.verts)} {len(bm.edges)} {len(bm.faces)}".encode())
    for v in bm.verts:
        geo.update(("%.5f %.5f %.5f" % tuple(v.co)).encode())
    for e in bm.edges:                       # seams, sharp edges, smoothing
        geo.update(b"%d%d%d" % (e.seam, e.smooth, e.is_valid))
    for f in bm.faces:
        geo.update(b"%d %d" % (f.smooth, f.material_index))
        geo.update(("%.4f %.4f %.4f" % tuple(f.normal)).encode())
    for lay in (bm.edges.layers.float.keys() + bm.verts.layers.float.keys()):
        geo.update(lay.encode())
    for name, lay in list(bm.edges.layers.float.items()):
        for e in bm.edges:
            geo.update(("%.4f" % e[lay]).encode())
    uv = hashlib.md5()
    lay = bm.loops.layers.uv.active
    if lay is not None:
        for f in bm.faces:
            for l in f.loops:
                uv.update(("%.5f %.5f" % tuple(l[lay].uv)).encode())
    sel = hashlib.md5()
    for v in bm.verts:
        sel.update(b"1" if v.select else b"0")
    return geo.hexdigest(), uv.hexdigest(), sel.hexdigest(), len(bm.faces)


op = getattr(getattr(bpy.ops, fam), name)
rna = op.get_rna_type()
props = [p for p in rna.properties if p.identifier != "rna_type"]
res = {"op": f"{fam}.{name}", "desc": (rna.description or "")[:160],
       "props": len(props),
       "filepath": any(p.identifier in ("filepath", "directory", "filename", "files") for p in props)}
try:
    res["options"] = sorted(op.bl_options)
except Exception:
    res["options"] = None
before = snap()
try:
    res["poll"] = bool(op.poll())
except Exception as e:
    res["poll"] = False
    res["poll_error"] = str(e)[:160]
if res["poll"]:
    kw = {}
    if "--nudge" in sys.argv:     # give zero-valued sizes a small value, as a planner would
        for p in props:
            if p.type == 'FLOAT' and not p.is_array and p.default == 0 and p.soft_max > 0 and not p.is_readonly:
                kw[p.identifier] = min(p.soft_max * 0.1, 0.1)
            elif p.type == 'INT' and not p.is_array and p.default in (0, 1) and p.soft_max > 2 and not p.is_readonly:
                kw[p.identifier] = 2
        res["nudged"] = sorted(kw)
    try:
        r = op('EXEC_DEFAULT', **kw)
        res["result"] = sorted(r)
    except Exception as e:
        res["result"] = ["ERROR"]
        res["error"] = str(e).strip().splitlines()[-1][:200] if str(e).strip() else type(e).__name__
    try:
        after = snap()
        res["geometry_changed"] = before[0] != after[0]
        res["uv_changed"] = before[1] != after[1]
        res["selection_changed"] = before[2] != after[2]
        res["faces_after"] = after[3]
    except Exception as e:
        res["after_error"] = str(e)[:120]
res["faces_before"] = before[3]
print("RESULT " + json.dumps(res), flush=True)
