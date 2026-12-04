"""Rule-based tests for V12's tools (phase 1). Runs ONE case through every rule and prints
'RESULT {json}'. Usage: python rules_run.py <case id> [module]

The rules, and how each is checked without knowing what the tool should do:
  real sizes       the same scene built five ways (plain; under a root scaled 0.01; under an
                   import-like root scaled 16.952 and turned -90 deg about X; under an unevenly
                   scaled root; in centimetre units with everything 100x larger in Blender units)
                   is the same scene in metres, so the tool's result, measured in metres in
                   the scene, must be the same in all five.
  stays local      objects the step wasn't given (and didn't create) don't change.
  undo restores    after Blender's undo the scene is as it was before the step.
  stays editable   no broken numbers, nothing made unselectable or linked from elsewhere.
  says when nothing happened   a step that changes nothing must say so.
  same result      the same step on the same scene twice gives the same result.
  goes the way asked   (0.21.1) a step asked to raise something never lowers it, and the
                   reverse; values it wasn't asked to touch stay as they were. Cases list what
                   to read and which way (cases.DIRECTION).
"""
import sys, os, re, json, math, traceback, importlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)   # the add-on sits one folder up
import bpy, bmesh
import numpy as np
from mathutils import Matrix, Quaternion, Vector

args_ = [a for a in sys.argv[1:]]
CASE_ID = args_[0]
MOD = args_[1] if len(args_) > 1 else "v12_assistant"
import addon
V = addon.load(MOD)   # the package, or a single-file version under another name
import cases as C
V.register()

if not os.path.exists(C.IMG):
    img = bpy.data.images.new("checker", 64, 64)
    img.generated_type = 'COLOR_GRID'
    img.filepath_raw = C.IMG
    img.file_format = 'PNG'
    img.save()
os.makedirs(os.path.dirname(C.EXPORT), exist_ok=True)

SCRAMBLES = {
    "root scaled 0.01": Matrix.Diagonal((0.01, 0.01, 0.01, 1.0)),
    "import 16.952x, turned": (Quaternion((0.7071068, -0.7071068, 0, 0)).to_matrix().to_4x4()
                               @ Matrix.Diagonal((16.952, 16.952, 16.952, 1.0))),
    "uneven root (1, 2, 0.5)": Matrix.Diagonal((1.0, 2.0, 0.5, 1.0)),
    "centimetre units": "cm",
}
NOCHANGE = re.compile(r"\b(already|nothing|no change|unchanged|didn'?t change|did not change|"
                      r"same as|no effect|changes nothing|left as|no known problem|no problem)\b", re.I)
OUTSIDE_SCENE = {"export_gltf", "render"}   # their effect is a file, not the scene


def _mk(name, op, **kw):
    op(**kw)
    o = bpy.context.object
    o.name = name
    o.data.name = name
    return o


def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    _mk("Ground", bpy.ops.mesh.primitive_plane_add, size=6, location=(0, 0, 0))
    _mk("Box", bpy.ops.mesh.primitive_cube_add, size=1, location=(0, 0, 0.5))
    _mk("Ball", bpy.ops.mesh.primitive_uv_sphere_add, radius=0.4, segments=16, ring_count=8,
        location=(2, 0, 0.4))
    _mk("Cutter", bpy.ops.mesh.primitive_cube_add, size=0.4, location=(0.45, 0.45, 1.0))
    st = _mk("Studs", bpy.ops.mesh.primitive_cube_add, size=0.1, location=(0, 0, 1.03))
    bm = bmesh.new(); bm.from_mesh(st.data); bm.clear()
    for dx in (-0.2, 0.2):
        for dy in (-0.2, 0.2):
            r = bmesh.ops.create_cube(bm, size=0.1)
            bmesh.ops.translate(bm, verts=r["verts"], vec=(dx, dy, 0))
    bm.to_mesh(st.data); bm.free()
    car = _mk("Car", bpy.ops.mesh.primitive_cube_add, size=1, location=(0, 6, 0.75))
    car.data.transform(Matrix.Diagonal((1.8, 4.0, 0.8, 1.0)))
    for nm, x, y in (("Wheel FL", -0.9, 4.7), ("Wheel FR", 0.9, 4.7), ("Wheel RL", -0.9, 7.3),
                     ("Wheel RR", 0.9, 7.3)):
        w = _mk(nm, bpy.ops.mesh.primitive_cylinder_add, radius=0.35, depth=0.25, vertices=16,
                location=(x, y, 0.35))
        w.data.transform(Matrix.Rotation(math.radians(90), 4, 'Y'))
        w.parent = car
        w.matrix_parent_inverse = car.matrix_world.inverted()
    bpy.context.view_layer.update()
    for o in bpy.data.objects:
        o.select_set(False)
    return sc


def depth(o):
    d = 0
    while o.parent is not None:
        o, d = o.parent, d + 1
    return d


def scramble(kind):
    """The same scene in metres, held differently in Blender (see the module text)."""
    if kind == "plain":
        return
    objs = sorted(bpy.data.objects, key=depth)
    world = {o.name: o.matrix_world.copy() for o in objs}
    if kind == "cm":
        bpy.context.scene.unit_settings.scale_length = 0.01
        S = Matrix.Scale(100.0, 4)
        for me in {o.data for o in objs if o.type == 'MESH'}:
            me.transform(S)
        for o in objs:
            target = Matrix.Translation(world[o.name].translation * 100.0)
            o.matrix_parent_inverse = Matrix.Identity(4)
            bpy.context.view_layer.update()
            pw = o.parent.matrix_world if o.parent else Matrix.Identity(4)
            o.matrix_basis = pw.inverted() @ target
            bpy.context.view_layer.update()
        return
    M = kind
    roots = {}
    for o in objs:          # each model under its own import root, as imports come
        if o.parent is None:
            r = bpy.data.objects.new(f"{o.name} import", None)
            bpy.context.scene.collection.objects.link(r)
            r.matrix_world = M
            roots[o.name] = r
    bpy.context.view_layer.update()
    for me in {o.data for o in objs if o.type == 'MESH'}:
        me.transform(M.inverted())
    for o in objs:
        target = Matrix.Translation(world[o.name].translation) @ M
        par = o.parent or roots[o.name]
        o.parent = par
        o.matrix_parent_inverse = Matrix.Identity(4)
        bpy.context.view_layer.update()
        o.matrix_basis = par.matrix_world.inverted() @ target
        bpy.context.view_layer.update()


def fingerprint():
    """Everything the rules compare, in metres in the scene."""
    sc = bpy.context.scene
    u = sc.unit_settings.scale_length or 1.0
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    canon = lambda n: n.replace(" import", "")
    for o in bpy.data.objects:
        if o.name.endswith(" import"):
            continue
        # an import root is its model's top: a child of 'Car import' belongs to Car
        # an import root stands for "the model's top": structure, not a size
        par = (None if o.parent is None or o.parent.name == f"{o.name} import"
               else "<root>" if o.parent.name.endswith(" import") else canon(o.parent.name))
        mats = sorted(s.material.name for s in o.material_slots if s.material) if hasattr(o, "material_slots") else []
        d = {"type": o.type, "parent": par, "mods": [m.type for m in o.modifiers], "mats": mats,
             "hide": [o.hide_viewport, o.hide_render, o.hide_select], "display": o.display_type,
             "origin": [round(x * u, 5) for x in o.matrix_world.translation]}
        if o.type in ('MESH', 'CURVE'):
            ev = o.evaluated_get(dg)
            try:
                me = ev.to_mesh()
                co = np.empty(len(me.vertices) * 3)
                me.vertices.foreach_get("co", co)
                ev.to_mesh_clear()
            except Exception:
                co = np.empty(0)
            co = co.reshape(-1, 3)
            mw = np.array(o.matrix_world)
            w = (co @ mw[:3, :3].T + mw[:3, 3]) * u
            if len(w) > 4000:
                w = w[:: len(w) // 4000 + 1]
            d["n"] = int(len(co))
            d["verts"] = w
        elif o.type == 'ARMATURE':
            mw = o.matrix_world
            d["bones"] = np.array([list((mw @ b.head_local) * u) + list((mw @ b.tail_local) * u)
                                   for b in o.data.bones]).reshape(-1, 6) if len(o.data.bones) else np.empty((0, 6))
        elif o.type == 'LIGHT':
            d["light"] = [o.data.type, round(o.data.energy, 3)]
        elif o.type == 'CAMERA':
            d["lens"] = round(o.data.lens, 3)
            d["looks"] = [round(x, 4) for x in (o.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()]
        nkeys = 0
        for idb in (o, o.data):
            ad = getattr(idb, "animation_data", None) if idb is not None else None
            act = ad.action if ad else None
            if act is not None:
                try:
                    fcs = list(act.fcurves)
                except AttributeError:
                    fcs = [fc for layer in act.layers for strip in layer.strips
                           for bag in strip.channelbags for fc in bag.fcurves]
                nkeys += sum(len(fc.keyframe_points) for fc in fcs)
        d["keys"] = nkeys
        if o.type == 'MESH':
            me = o.data
            d["smooth"] = int(sum(1 for p in me.polygons if p.use_smooth))
            d["seams"] = int(sum(1 for e in me.edges if e.use_seam))
            # which way the faces look: the share facing away from the mesh's middle (1.0 for
            # a closed mesh facing out, 0.0 when flipped); the same however it is held
            if len(me.polygons):
                mw3 = o.matrix_world.to_3x3()
                nmat = mw3.inverted_safe().transposed()
                mid = sum((o.matrix_world @ p.center for p in me.polygons), Vector()) / len(me.polygons)
                out_ = sum(1 for p in me.polygons
                           if (nmat @ p.normal).dot((o.matrix_world @ p.center) - mid) > 1e-9)
                d["facing_out"] = round(out_ / len(me.polygons), 3)
            if me.uv_layers.active is not None and len(me.loops):
                uvs2 = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uvs2)
                d["uvlayout"] = round(float(uvs2.sum() + (uvs2 * uvs2).sum() + (uvs2[0::2] * uvs2[1::2]).sum()), 3)
            d["uv"] = [l.name for l in me.uv_layers]
            if me.uv_layers.active is not None and len(me.loops):
                uvs = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uvs)
                d["uvsum"] = round(float(np.abs(uvs).sum()), 3)
        out[canon(o.name)] = d
    if any(o.animation_data and o.animation_data.action for o in bpy.data.objects):
        f0 = sc.frame_current
        track = {}
        for f in (1, 10, 25, 50):
            sc.frame_set(f)
            for o in bpy.data.objects:
                if not o.name.endswith(" import"):
                    track.setdefault(o.name.replace(" import", ""), []).append([round(x * u, 5) for x in o.matrix_world.translation])
        sc.frame_set(f0)
        for k, v in track.items():
            out[k]["track"] = v
    r = sc.render
    c = sc.cycles
    out["#scene"] = {"frames": [sc.frame_start, sc.frame_end, r.fps], "res": [r.resolution_x, r.resolution_y],
                     "render": [r.engine, r.resolution_percentage, r.film_transparent, c.samples,
                                round(c.adaptive_threshold, 6), c.use_adaptive_sampling, c.use_denoising,
                                c.device, sc.eevee.taa_render_samples, sc.view_settings.view_transform],
                     "rigid_world": sc.rigidbody_world is not None,
                     "materials": sorted(m.name for m in bpy.data.materials),
                     "node_groups": sorted(g.name for g in bpy.data.node_groups)}
    return out


def matprint():
    """Material shader values, for telling whether a step changed anything at all (not
    compared across the five scenes: a material isn't a size)."""
    out = {}
    for m in bpy.data.materials:
        vals = []
        if m.node_tree:
            for n in sorted(m.node_tree.nodes, key=lambda n: n.name):
                for i in n.inputs:
                    if i.is_linked or not hasattr(i, "default_value"):
                        continue
                    v = i.default_value
                    vals.append((n.name, i.identifier, tuple(round(x, 5) for x in v)
                                 if hasattr(v, "__len__") else round(v, 5) if isinstance(v, float) else v))
        out[m.name] = vals
    return out


def same(a, b, tol=2e-4):
    """-> list of differences, in plain words, between two fingerprints."""
    diffs = []
    for k in sorted(set(a) | set(b)):
        if k not in a:
            diffs.append(f"'{k}' only after"); continue
        if k not in b:
            diffs.append(f"'{k}' only before"); continue
        x, y = a[k], b[k]
        for f in sorted(set(x) | set(y)):
            p, q = x.get(f), y.get(f)
            if isinstance(p, np.ndarray) or isinstance(q, np.ndarray):
                p = np.asarray(p if p is not None else []); q = np.asarray(q if q is not None else [])
                if p.shape != q.shape:
                    diffs.append(f"'{k}' {f}: {p.shape[0]} vs {q.shape[0]}")
                elif p.size:
                    h = hausdorff(p, q)
                    if h > tol:
                        diffs.append(f"'{k}' {f}: off by up to {h * 1000:.1f} mm")
            elif f == "track" and (p is None or q is None):
                continue
            elif f == "light" and p and q:
                if p[0] != q[0] or abs(p[1] - q[1]) > 1e-4 * max(1.0, abs(p[1])):
                    diffs.append(f"'{k}' light: {p} vs {q}")
            elif f in ("origin", "track", "looks"):
                pa, qa = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
                if pa.shape != qa.shape:
                    diffs.append(f"'{k}' {f}: differs")
                elif pa.size and np.abs(pa - qa).max() > tol:
                    diffs.append(f"'{k}' {f}: off by up to {np.abs(pa - qa).max() * 1000:.1f} mm")
            elif f == "parent" and "<root>" in (p, q):
                continue
            elif p != q:
                diffs.append(f"'{k}' {f}: {p} vs {q}")
    return diffs


def hausdorff(p, q):
    """The largest distance from any point of one set to the nearest point of the other: the
    same shape counts as the same even if Blender numbers its points differently."""
    from mathutils.kdtree import KDTree
    p = p.reshape(-1, 3) if p.shape[-1] != 6 else p.reshape(-1, 3)
    q = q.reshape(-1, 3)
    if np.abs(p - q).max() <= 2e-4:
        return float(np.abs(p - q).max())
    worst = 0.0
    for a, b in ((p, q), (q, p)):
        t = KDTree(len(b))
        for i, v in enumerate(b):
            t.insert(v, i)
        t.balance()
        for v in a:
            worst = max(worst, t.find(v)[2])
    return worst


def resolve(args, st):
    return {k: (v(st) if callable(v) else v) for k, v in args.items()}


def run(tool, args, st):
    return V.run_step(tool, resolve(args, st), st)


def new_state():
    return {"last": None, "created": {}, "touched": []}


case = next(c for c in C.CASES if c[0] == CASE_ID)
cid, tool, args, setup = case
creates = V.TOOLS[tool]["creates"]
result = {"case": cid, "tool": tool, "rules": {}}


def setup_scene(kind="plain"):
    build()
    scramble(kind)
    st = new_state()
    for t, a in setup:
        run(t, a, st)
    return st


def rule(name, ok, detail=""):
    result["rules"][name] = {"ok": ok, "detail": detail}


try:
    # --- plain run, then the same step again
    st = setup_scene()
    fp0 = fingerprint()
    mp0 = matprint()
    before_names = set(fp0)
    given = {v for v in resolve(args, st).values() if isinstance(v, str) and v in before_names}
    allowed = set(given)
    for nm in list(given):
        o = bpy.data.objects.get(nm)
        if o is not None:
            allowed |= {c.name for c in o.children_recursive}
            p = o.parent
            while p is not None:     # a part's whole object is fair game (rigging, joining)
                allowed.add(p.name.replace(" import", "")); p = p.parent
    dirs = getattr(C, "DIRECTION", {}).get(cid, [])
    dir0 = [g() for _, g, _ in dirs]
    try:
        msg1 = run(tool, args, st)
        err1 = None
    except V.ToolError as e:
        msg1, err1 = str(e), "refused"
    fp1 = fingerprint()
    # goes the way asked
    if dirs:
        wrong = []
        for (what, g, way), b in zip(dirs, dir0):
            a = g()
            ok = (a >= b if way == "up" else a <= b if way == "down" else a == b)
            if not ok:
                wrong.append(f"{what} {b} -> {a} (asked: {way})")
        rule("goes the way asked", not wrong and not err1, "; ".join(wrong) or (msg1[:140] if err1 else ""))
    result["message"] = msg1[:300]
    if err1:
        result["refused"] = msg1[:300]
    changed = same(fp0, fp1) or (["materials' values"] if matprint() != mp0 else [])
    # says when nothing happened (first run), and never says so when something did (0.21.1)
    if not err1 and not changed and not NOCHANGE.search(msg1) and tool not in OUTSIDE_SCENE:
        rule("says when nothing happened", False, f"changed nothing but said: {msg1[:140]}")
    elif not err1 and changed and re.search(r"nothing changed", msg1, re.I):
        rule("says when nothing happened", False,
             f"said nothing changed, but it did ({changed[0]}): {msg1[:120]}")
    # stays local
    scope = C.SCOPE.get(tool, set())
    outside = []
    for nm in sorted(before_names - {"#scene"}):
        if nm in allowed:
            continue
        if nm in fp1 and fp0[nm]["type"] in scope:
            continue
        d = same({nm: fp0[nm]}, {nm: fp1[nm]} if nm in fp1 else {})
        if d:
            outside.append(d[0])
    rule("stays local", not outside, "; ".join(outside[:3]))
    # stays editable
    bad = []
    for nm, d in fp1.items():
        if nm == "#scene":
            continue
        for f in ("verts", "bones"):
            if f in d and np.asarray(d[f]).size and not np.isfinite(np.asarray(d[f])).all():
                bad.append(f"'{nm}' has broken coordinates")
        if d["hide"][2] and not (nm in fp0 and fp0[nm]["hide"][2]):
            bad.append(f"'{nm}' made unselectable")
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.node_groups):
        for idb in coll:
            if idb.library is not None:
                bad.append(f"'{idb.name}' is linked from another file")
    rule("stays editable", not bad, "; ".join(bad[:3]))
    # the same step again
    if not err1 and not creates and tool not in OUTSIDE_SCENE:
        try:
            mp1 = matprint()
            msg2 = run(tool, args, st)
            fp2 = fingerprint()
            result["again"] = msg2[:200]
            if not same(fp1, fp2) and matprint() == mp1:   # changed nothing the second time
                ok = bool(NOCHANGE.search(msg2))
                if "says when nothing happened" not in result["rules"]:
                    rule("says when nothing happened", ok,
                         "" if ok else f"run again, changed nothing, said: {msg2[:140]}")
            elif "says when nothing happened" not in result["rules"]:
                result["rules"]["says when nothing happened"] = {"ok": None, "detail": "a second run changes something again"}
        except V.ToolError as e:
            result["again"] = "refused: " + str(e)[:200]
            if "says when nothing happened" not in result["rules"]:
                rule("says when nothing happened", True)
        except Exception as e:
            rule("says when nothing happened", False, f"crashed when run again: {type(e).__name__}: {str(e)[:120]}")
    elif "says when nothing happened" not in result["rules"]:
        result["rules"]["says when nothing happened"] = {"ok": None, "detail": "makes something new each time" if creates else "refused"}

    # --- same result
    st = setup_scene()
    try:
        run(tool, args, st)
    except V.ToolError:
        pass
    # (Blender's own island packing turns islands differently from run to run; the UV layout
    # print is for telling whether UVs changed at all)
    d = [x for x in same(fp1, fingerprint(), tol=1e-6) if " uvlayout:" not in x]
    rule("same result", not d, "; ".join(d[:3]))

    # --- undo restores
    st = setup_scene()
    bpy.ops.ed.undo_push(message="before")
    fpa = fingerprint()
    try:
        run(tool, args, st)
    except V.ToolError:
        pass
    bpy.ops.ed.undo_push(message="after")
    bpy.ops.ed.undo()
    d = same(fpa, fingerprint())
    rule("undo restores", not d, "; ".join(d[:3]))

    # --- real sizes: the same scene in metres, held four other ways
    fails = []
    for kname, kind in SCRAMBLES.items():
        try:
            st = setup_scene(kind)
            try:
                m = run(tool, args, st)
                e = None
            except V.ToolError as ex:
                m, e = str(ex), "refused"
            if bool(e) != bool(err1):
                fails.append(f"{kname}: " + ("refused: " + m[:100] if e else "ran where plain refused"))
                continue
            d = [x for x in same(fp1, fingerprint()) if " uvsum:" not in x and " uvlayout:" not in x
                 and not (kind == "cm" and " light:" in x)]   # renderers take light power per Blender unit
            if d:
                fails.append(f"{kname}: " + "; ".join(d[:2]))
        except Exception as ex:
            fails.append(f"{kname}: crashed: {type(ex).__name__}: {str(ex)[:120]}")
    rule("real sizes", not fails, " | ".join(fails))
except Exception as ex:
    result["crash"] = f"{type(ex).__name__}: {str(ex)[:300]}"
    result["trace"] = traceback.format_exc()[-800:]

def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o
print("RESULT " + json.dumps(_clean(result)), flush=True)
