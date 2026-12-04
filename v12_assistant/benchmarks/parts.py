"""Part benchmark: does Jev find the part a user means? Ten small models
built three different ways, each asked about by name.
"""

import json
import math
import os
import time

import bpy
from mathutils import Matrix, Vector

from .. import bl_info
from ..core.errors import ServiceError
from ..core.logs import log
from ..core.blender import _views_dir
from ..core.config import cfg_from_prefs
from ..parts.finder import (
    _child_steps, _faces_of, _loose_pieces, MAX_PART_DEPTH, _part_candidates, render_part_marks,
    resolve_part_deep,
)
from ..ui.jobs import _start_job


# Ten small models built three different ways (separate objects; one mesh made of separate
# pieces; one mesh with several materials), every name meaningless, with questions whose
# answers are known. Each question is asked twice — text descriptions only, and with the
# colour-coded pictures — so the report shows what the pictures add.


def _bench_build(coll):
    """Make the models in `coll`. Returns [{model, top, questions: [(words, ids)]}]."""
    import bmesh
    n = [0]

    def new_mesh(build, mats=()):
        n[0] += 1
        bm = bmesh.new()
        build(bm)
        me = bpy.data.meshes.new(f"Mesh.{n[0]:03d}")
        bm.to_mesh(me)
        bm.free()
        for m in mats:
            me.materials.append(bpy.data.materials.new(m))
        o = bpy.data.objects.new(f"Mesh.{n[0]:03d}", me)
        coll.objects.link(o)
        return o

    def group(parts):
        n[0] += 1
        e = bpy.data.objects.new(f"Empty.{n[0]:03d}", None)
        coll.objects.link(e)
        for p in parts:
            p.parent = e
        return e

    def box(bm, sx, sy, sz, x, y, z):
        bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation((x, y, z)) @
                              Matrix.Diagonal((sx, sy, sz, 1)))

    def cyl(bm, r, h, x, y, z, axis="z", r2=None, seg=16, caps=True):
        rot = Matrix.Identity(4) if axis == "z" else \
            Matrix.Rotation(math.radians(90), 4, "Y" if axis == "x" else "X")
        bmesh.ops.create_cone(bm, cap_ends=caps, segments=seg, radius1=r,
                              radius2=r if r2 is None else r2, depth=h,
                              matrix=Matrix.Translation((x, y, z)) @ rot)

    def ball(bm, r, x, y, z):
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=r,
                                  matrix=Matrix.Translation((x, y, z)))

    def ring(bm, big, small, x, y, z, axis="x", seg=24, half=False):
        """A torus (a wheel or a handle) built vertex by vertex."""
        k = seg // 2 + 1 if half else seg
        rows = []
        for i in range(k):
            a = (math.pi if half else 2 * math.pi) * i / (seg // 2 if half else seg) - \
                (math.pi / 2 if half else 0)
            row = []
            for j in range(8):
                b = 2 * math.pi * j / 8
                d = big + small * math.cos(b)
                p = (d * math.cos(a), d * math.sin(a), small * math.sin(b))
                p = {"x": (p[2], p[0], p[1]), "y": (p[0], p[2], p[1]),
                     "z": p}[axis]
                row.append(bm.verts.new((x + p[0], y + p[1], z + p[2])))
            rows.append(row)
        for i in range(k if not half else k - 1):
            r1, r2 = rows[i], rows[(i + 1) % k]
            for j in range(8):
                bm.faces.new((r1[j], r1[(j + 1) % 8], r2[(j + 1) % 8], r2[j]))

    def piece_at(o, point):
        pcs = _loose_pieces(o)
        me = o.data
        best = min(range(len(pcs)), key=lambda k: (
            sum((me.polygons[f].center for f in pcs[k]), Vector()) / len(pcs[k]) -
            Vector(point)).length)
        return f"{o.name}#piece{best}"

    def part_at(o, parent, point):
        """The id of the sub-part of region `parent` of o whose centre is nearest to point."""
        steps = _child_steps(o, parent)
        me = o.data

        def mid(st_):
            fs = _faces_of(o, f"{parent}.{st_}" if parent else st_)
            return sum((me.polygons[f].center for f in fs), Vector()) / len(fs)
        best = min(steps, key=lambda st_: (mid(st_) - Vector(point)).length)
        return f"{o.name}#{parent + '.' if parent else ''}{best}"

    models = []
    # 1. chair: separate objects
    seat = new_mesh(lambda b: box(b, .45, .45, .05, 0, 0, .45))
    back = new_mesh(lambda b: box(b, .45, .05, .5, 0, .2, .72))
    legs = [new_mesh(lambda b, x=x, y=y: box(b, .04, .04, .43, x, y, .215))
            for x, y in ((-.2, -.2), (.2, -.2), (-.2, .2), (.2, .2))]
    models.append({"model": "chair (separate objects)", "top": group([seat, back, *legs]),
                   "questions": [("the seat", [seat.name]), ("the backrest", [back.name]),
                                 ("the legs", [x.name for x in legs]),
                                 ("the front-left leg", [legs[0].name])]})
    # 2. table: one mesh, separate pieces, one material
    def table(b):
        box(b, 1.2, .7, .04, 0, 0, .74)
        for x, y in ((-.55, -.3), (.55, -.3), (-.55, .3), (.55, .3)):
            box(b, .05, .05, .72, x, y, .36)
    t = new_mesh(table, ["Material.010"])
    models.append({"model": "table (one mesh, separate pieces)", "top": t, "questions": [
        ("the tabletop", [piece_at(t, (0, 0, .74))]),
        ("the table legs", [piece_at(t, (x, y, .36)) for x, y in
                            ((-.55, -.3), (.55, -.3), (-.55, .3), (.55, .3))]),
        ("the back-right table leg", [piece_at(t, (.55, .3, .36))])]})
    # 3. mug: one mesh, open cup + ring handle
    def mug(b):
        cyl(b, .04, .1, 0, 0, .05)
        top = max(b.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.delete(b, geom=[top], context='FACES')
        ring(b, .028, .007, .043, 0, .05, axis="y", half=True)
    m = new_mesh(mug, ["Material.011"])
    models.append({"model": "mug (one mesh, separate pieces)", "top": m, "questions": [
        ("the handle", [piece_at(m, (.06, 0, .05))]), ("the cup", [piece_at(m, (0, 0, .05))])]})
    # 4. lamp: separate objects
    base = new_mesh(lambda b: cyl(b, .12, .03, 0, 0, .015))
    pole = new_mesh(lambda b: cyl(b, .012, .5, 0, 0, .28))
    shade = new_mesh(lambda b: cyl(b, .18, .2, 0, 0, .58, r2=.08, seg=24, caps=False))
    models.append({"model": "lamp (separate objects)", "top": group([base, pole, shade]),
                   "questions": [("the lampshade", [shade.name]), ("the pole", [pole.name]),
                                 ("the base", [base.name])]})
    # 5. perfume bottle: one mesh, body + cap
    def bottle(b):
        cyl(b, .03, .1, 0, 0, .05, seg=8)
        box(b, .04, .04, .03, 0, 0, .115)
    pb = new_mesh(bottle, ["Material.012"])
    models.append({"model": "perfume bottle (one mesh, separate pieces)", "top": pb,
                   "questions": [("the cap", [piece_at(pb, (0, 0, .115))]),
                                 ("the body of the bottle", [piece_at(pb, (0, 0, .05))])]})
    # 6. toy car: separate objects
    body = new_mesh(lambda b: box(b, 1.8, 4.0, .6, 0, 0, .55))
    cabin = new_mesh(lambda b: box(b, 1.5, 2.0, .5, 0, .3, 1.1))
    wheels = [new_mesh(lambda b, x=x, y=y: cyl(b, .35, .25, x, y, .35, axis="x"))
              for x, y in ((-.95, -1.3), (.95, -1.3), (-.95, 1.3), (.95, 1.3))]
    lights = [new_mesh(lambda b, x=x: ball(b, .1, x, -2.0, .6)) for x in (-.6, .6)]
    models.append({"model": "toy car (separate objects)",
                   "top": group([body, cabin, *wheels, *lights]), "questions": [
                       ("the wheels", [w.name for w in wheels]),
                       ("the front wheels", [wheels[0].name, wheels[1].name]),
                       ("the rear-left wheel", [wheels[2].name]),
                       ("the headlights", [x.name for x in lights]),
                       ("the cabin", [cabin.name]), ("the car body", [body.name])]})
    # 7. bookshelf: one mesh, three materials
    def shelf(b):
        for x in (-.4, .4):
            box(b, .03, .3, 1.6, x, 0, .8)
        for z in (.015, 1.585):
            box(b, .83, .3, .03, 0, 0, z)
        for z in (.42, .8, 1.18):
            box(b, .77, .28, .025, 0, -.01, z)
        box(b, .83, .01, 1.6, 0, .155, .8)
    bs = new_mesh(shelf, ["Material.013", "Material.014", "Material.015"])
    # One material per board, by the order the boards were made (6 faces each): 4 frame
    # boards, 3 shelves, the back. (Up to 0.18.0 this went by where a face's centre was,
    # which put two faces of the side boards with the shelves and split the back panel in
    # two — so two of the expected answers were themselves wrong.)
    for p in bs.data.polygons:
        p.material_index = 0 if p.index < 24 else 1 if p.index < 42 else 2
    # 'the middle shelf', not 'the top shelf': the frame's top board is a top shelf too
    models.append({"model": "bookshelf (one mesh, three materials)", "top": bs, "questions": [
        ("the shelves", [f"{bs.name}#slot1"]), ("the back panel", [f"{bs.name}#slot2"]),
        ("the frame", [f"{bs.name}#slot0"]),
        ("the middle shelf", [part_at(bs, "slot1", (0, -.01, .8))])]})
    # 8. snowman: one mesh, separate pieces
    def snowman(b):
        ball(b, .5, 0, 0, .5)
        ball(b, .35, 0, 0, 1.25)
        ball(b, .25, 0, 0, 1.8)
        cyl(b, .18, .25, 0, 0, 2.15)
        cyl(b, .04, .2, 0, -.33, 1.82, axis="y", r2=.0, seg=8)
    sm = new_mesh(snowman, ["Material.016"])
    models.append({"model": "snowman (one mesh, separate pieces)", "top": sm, "questions": [
        ("the head", [piece_at(sm, (0, 0, 1.8))]), ("the hat", [piece_at(sm, (0, 0, 2.15))]),
        ("the carrot nose", [piece_at(sm, (0, -.33, 1.82))]),
        ("the bottom snowball", [piece_at(sm, (0, 0, .5))])]})
    # 9. bicycle: separate objects
    bw = [new_mesh(lambda b, y=y: ring(b, .33, .025, 0, y, .36, axis="x")) for y in (-.55, .55)]
    def frame(b):
        box(b, .03, 1.1, .03, 0, 0, .55)
        box(b, .03, .03, .5, 0, .2, .65)
        box(b, .03, .03, .55, 0, -.5, .65)
    fr = new_mesh(frame)
    saddle = new_mesh(lambda b: box(b, .12, .25, .04, 0, .22, .92))
    bar = new_mesh(lambda b: box(b, .55, .03, .03, 0, -.5, .95))
    models.append({"model": "bicycle (separate objects)",
                   "top": group([*bw, fr, saddle, bar]), "questions": [
                       ("the wheels", [w.name for w in bw]), ("the front wheel", [bw[0].name]),
                       ("the saddle", [saddle.name]),
                       ("the handlebars", [bar.name]), ("the frame", [fr.name])]})
    # 10. house: separate objects
    walls = new_mesh(lambda b: box(b, 4, 3, 2.5, 0, 0, 1.25))
    def roof(b):
        v = [b.verts.new(p) for p in ((-2.2, -1.7, 2.5), (2.2, -1.7, 2.5), (0, -1.7, 3.8),
                                      (-2.2, 1.7, 2.5), (2.2, 1.7, 2.5), (0, 1.7, 3.8))]
        for f in ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)):
            b.faces.new([v[i] for i in f])
    rf = new_mesh(roof)
    door = new_mesh(lambda b: box(b, .9, .05, 1.9, 0, -1.52, .95))
    wins = [new_mesh(lambda b, x=x: box(b, .7, .05, .7, x, -1.52, 1.5)) for x in (-1.3, 1.3)]
    chim = new_mesh(lambda b: box(b, .4, .4, 1.0, 1.2, .5, 3.4))
    models.append({"model": "house (separate objects)",
                   "top": group([walls, rf, door, *wins, chim]), "questions": [
                       ("the roof", [rf.name]), ("the door", [door.name]),
                       ("the windows", [w.name for w in wins]), ("the chimney", [chim.name]),
                       ("the left window", [wins[0].name])]})

    # --- harder constructions (0.18): the part is INSIDE a mesh, or the model is one skin ---
    # 11. car whose glass and tyres share one mesh (like many downloaded models)
    shell = new_mesh(lambda b: (box(b, 1.7, 4.6, .7, 0, 0, .75), box(b, 1.5, 2.2, .55, 0, .2, 1.375)))
    pane_at = [(0, -.92, 1.4), (0, 1.32, 1.4), (-.765, .2, 1.42), (.765, .2, 1.42)]
    tyre_at = [(x, y, .36) for x in (-.9, .9) for y in (-1.5, 1.5)]
    def glass_and_tyres(b):
        box(b, 1.3, .03, .4, *pane_at[0])
        box(b, 1.3, .03, .4, *pane_at[1])
        for q in pane_at[2:]:
            box(b, .03, 1.6, .35, *q)
        for q in tyre_at:
            cyl(b, .36, .22, *q, axis="x", seg=20)
    mixed = new_mesh(glass_and_tyres, ["Material.020"])
    under = new_mesh(lambda b: (box(b, 1.5, 4.2, .08, 0, 0, .44), box(b, .5, .5, .5, .4, 0, .7),
                                box(b, .5, .5, .5, -.4, 0, .7)))
    models.append({"model": "car, glass and tyres in ONE mesh (look inside a mesh)",
                   "top": group([shell, mixed, under]), "questions": [
                       ("the windows", [part_at(mixed, "", q) for q in pane_at]),
                       ("the tyres", [part_at(mixed, "", q) for q in tyre_at]),
                       ("the car body", [shell.name])]})

    # 12. table modelled as ONE connected surface: legs grown out of the top
    def one_skin_table(b):
        xs = [-.6, -.52, -.44, .44, .52, .6]
        ys = [-.35, -.27, -.19, .19, .27, .35]
        grid = {z: [[b.verts.new((x, y, z)) for y in ys] for x in xs] for z in (.72, .76)}
        low = {}
        for i in range(5):
            for j in range(5):
                for z in (.72, .76):
                    g = grid[z]
                    f = b.faces.new((g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1]))
                    if z == .72:
                        low[(i, j)] = f
        rim = [(i, 0) for i in range(6)] + [(5, j) for j in range(1, 6)] + \
              [(i, 5) for i in range(4, -1, -1)] + [(0, j) for j in range(4, 0, -1)]
        for k in range(len(rim)):
            (i, j), (i2, j2) = rim[k], rim[(k + 1) % len(rim)]
            b.faces.new((grid[.72][i][j], grid[.72][i2][j2], grid[.76][i2][j2], grid[.76][i][j]))
        for cell in ((1, 1), (1, 3), (3, 1), (3, 3)):
            got = bmesh.ops.extrude_discrete_faces(b, faces=[low[cell]])
            bmesh.ops.translate(b, verts=got["faces"][0].verts, vec=(0, 0, -.72))
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
    st1 = new_mesh(one_skin_table, ["Material.021"])
    models.append({"model": "table, ONE connected surface (cut at inward folds)", "top": st1,
                   "questions": [("the tabletop", [part_at(st1, "", (0, 0, .74))]),
                                 ("the table legs", [part_at(st1, "", (x, y, .36)) for x, y in
                                                     ((-.48, -.23), (-.48, .23), (.48, -.23),
                                                      (.48, .23))])]})

    # 13. flask turned on a lathe: body, neck and stopper are one connected surface
    def flask(b):
        prof = [(0, 0), (.05, 0), (.05, .12), (.015, .14), (.015, .19), (.028, .19),
                (.028, .225), (0, .225)]
        vs = [b.verts.new((r, 0, z)) for r, z in prof]
        es = [b.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
        bmesh.ops.spin(b, geom=vs + es, axis=(0, 0, 1), cent=(0, 0, 0), steps=24,
                       angle=2 * math.pi)
        bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=1e-6)
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
    fl = new_mesh(flask, ["Material.022"])
    models.append({"model": "flask, ONE connected surface (cut at inward folds)", "top": fl,
                   "questions": [("the stopper", [part_at(fl, "", (0, 0, .21))]),
                                 ("the body of the flask", [part_at(fl, "", (0, 0, .06))])]})

    # 14. a smooth figure with no creases at all: only its vertex groups say what is what
    def figure(b):
        bmesh.ops.create_uvsphere(b, u_segments=24, v_segments=24, radius=.3)
        bmesh.ops.scale(b, vec=(1, .6, 3.0), verts=b.verts)
        bmesh.ops.translate(b, verts=b.verts, vec=(0, 0, .9))
    fig = new_mesh(figure, ["Material.023"])
    grp = {nm: fig.vertex_groups.new(name=nm) for nm in ("DEF-spine.006", "DEF-spine.003",
                                                         "DEF-thigh.L", "DEF-thigh.R")}
    for v in fig.data.vertices:
        nm = "DEF-spine.006" if v.co.z > 1.4 else "DEF-spine.003" if v.co.z > .8 else \
            ("DEF-thigh.L" if v.co.x < 0 else "DEF-thigh.R")
        grp[nm].add([v.index], 1.0, 'REPLACE')
    gid = {nm: f"{fig.name}#group{g.index}" for nm, g in grp.items()}
    models.append({"model": "figure, one smooth skin (vertex groups, rig-style names)",
                   "top": fig, "questions": [
                       ("the head", [gid["DEF-spine.006"]]),
                       ("the legs", [gid["DEF-thigh.L"], gid["DEF-thigh.R"]]),
                       ("the torso", [gid["DEF-spine.003"]])]})

    # 15. a fence: nothing but matching posts in one mesh (which one is meant?)
    post_x = [-1.25, -.75, -.25, .25, .75, 1.25]
    fence = new_mesh(lambda b: [box(b, .08, .08, 1.0, x, 0, .5) for x in post_x],
                     ["Material.024"])
    models.append({"model": "fence, nothing but matching posts (which one?)", "top": fence,
                   "questions": [("the posts", [piece_at(fence, (x, 0, .5)) for x in post_x]),
                                 ("the leftmost post", [piece_at(fence, (post_x[0], 0, .5))])]})

    # 16. a desk with things on it, all in one mesh: nine different things in ONE question
    # (how many candidates can a single question hold?)
    leg_xy = ((-.74, -.29), (.74, -.29), (-.74, .29), (.74, .29))

    def desk(b):
        box(b, 1.6, .7, .05, 0, 0, .745)                 # top
        for x, y in leg_xy:
            box(b, .06, .06, .72, x, y, .36)             # legs
        box(b, .5, .6, .15, -.4, 0, .645)                # drawer under the top
        cyl(b, .1, .03, .6, .2, .785)                    # lamp: base,
        cyl(b, .02, .5, .6, .2, 1.05)                    # pole,
        cyl(b, .15, .2, .6, .2, 1.38, r2=.07)            # shade
        cyl(b, .045, .1, -.2, -.15, .82)                 # mug
        box(b, .2, .28, .04, .15, -.1, .79)              # book
        ball(b, .06, -.55, .1, .83)                      # ball
    dk = new_mesh(desk, ["Material.025"])
    models.append({"model": "desk with things on it, one mesh (nine things in one question)",
                   "top": dk, "questions": [
        ("the lampshade", [piece_at(dk, (.6, .2, 1.38))]),
        ("the mug", [piece_at(dk, (-.2, -.15, .82))]),
        ("the book", [piece_at(dk, (.15, -.1, .79))]),
        ("the drawer", [piece_at(dk, (-.4, 0, .645))]),
        ("the ball", [piece_at(dk, (-.55, .1, .83))]),
        ("the desk legs", [piece_at(dk, (x, y, .36)) for x, y in leg_xy])]})
    return models


def _bench_key(cands):
    return "|".join("+".join(c["ids"]) for c in cands)


def _bench_prepare(cfg):
    """Main thread: build the models in a throwaway scene, list the candidates, render the
    pictures, then delete everything again. Returns plain data for the background job."""
    sc = bpy.data.scenes.new("V12 Part Benchmark")
    before_mats = set(bpy.data.materials)
    items = []
    try:
        for m in _bench_build(sc.collection):
            top = m["top"]
            cands = _part_candidates(top)
            subs = {}   # what Jev is shown when it narrows a choice: looks inside a part
            marks = {}  # (or singles out one of several matching parts); pictures per level

            def level_of(level, scope, depth):
                marks[_bench_key(level)] = render_part_marks(top, level, 512, only=scope) \
                    if scope else render_part_marks(top, level, 512)
                if depth >= MAX_PART_DEPTH:
                    return
                for c in level:
                    if c.get("members"):
                        subs["+".join(c["ids"])] = {"cands": c["members"], "parent": c["color"],
                                                    "group": list(c["ids"])}
                        level_of(c["members"], scope, depth + 1)
                    elif c.get("inner") and len(c["ids"]) == 1:
                        inner = _part_candidates(top, c["ids"][0])
                        if inner:
                            subs[c["ids"][0]] = {"cands": inner, "parent": c["color"]}
                            level_of(inner, c["ids"][0], depth + 1)
            level_of(cands, "", 0)
            items.append({"model": m["model"], "cands": cands, "views": marks[_bench_key(cands)],
                          "subs": subs, "marks": marks, "questions": m["questions"]})
    finally:
        for o in list(sc.collection.objects):
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)
        for mat in set(bpy.data.materials) - before_mats:
            bpy.data.materials.remove(mat)
        bpy.data.scenes.remove(sc)
    return items


def run_part_benchmark(cfg, items, report):
    """Background: ask Jev every question twice (text only / with pictures) and score it."""
    usage = {"jev_calls": 0, "jev_tokens": 0, "jev_cost": 0.0}
    rows, total = [], sum(len(it["questions"]) for it in items)
    k, errors = 0, 0
    for it in items:
        subs = it.get("subs") or {}
        pics = it.get("marks") or {}
        names = {}   # part id -> how it is shown: its marking colour, 'blue>red' = the red
        groups = []  # part found by narrowing the blue one; (ids of matching parts, colour)

        def walk(level, prefix):
            for c in level:
                label = prefix + c["color"]
                if len(c["ids"]) > 1:
                    groups.append((set(c["ids"]), label))
                    for i in c["ids"]:
                        names.setdefault(i, label)
                else:
                    names[c["ids"][0]] = label
                sub = subs.get("+".join(c["ids"]))
                if sub:
                    walk(sub["cands"], label + ">")
        walk(it["cands"], "")
        opened = {}  # a mesh that was opened up into several candidates: shown as all of them
        for c in it["cands"]:
            for parent in set((c.get("of") or {}).values()):
                opened.setdefault(parent, []).append(c["color"])
        for parent, cols in opened.items():
            names[parent] = "+".join(sorted(cols))

        def show(ids):
            ids, out = set(ids), []
            for g, label in sorted(groups, key=lambda x: -len(x[0])):
                if g <= ids:
                    out.append(label)
                    ids -= g
            return sorted(out + [names.get(i, i) for i in ids])
        for words, expected in it["questions"]:
            k += 1
            row = {"model": it["model"], "words": words, "expected": show(expected),
                   "expected_ids": expected}
            for mode in ("text", "pictures"):
                report(f"Part benchmark: question {k}/{total} ({mode})…")
                usage["_part_log"] = []  # Jev's raw answers, so a miss can be explained
                try:
                    ids, conf, _, how, unsure, trail = resolve_part_deep(
                        cfg, f"Paint {words} of the object red", f"Paint {words} red", words,
                        it["cands"], usage, it["views"] if mode == "pictures" else None,
                        sub=lambda rid: (subs.get(rid) or {}).get("cands", []),
                        marks=lambda cs, rid, mode=mode: (
                            pics.get(_bench_key(cs)) if mode == "pictures" else None))
                except ServiceError as e:
                    errors += 1
                    row[mode] = {"score": "error", "note": str(e)[:120]}
                    if errors > 4:
                        raise ServiceError(f"Benchmark stopped after repeated Jev errors: {e}")
                    continue
                got = set(ids) if ids else {i for c in it["cands"] for i in c["ids"]}
                want = set(expected)
                score = "right" if got == want else "partly" if got & want else "wrong"
                row[mode] = {"score": score, "conf": round(conf, 3), "how": how,
                             "unsure": unsure, "looked_inside": len(trail),
                             "answer": show(got),
                             "auto": bool(conf >= cfg.get("auto", 0.9) and not unsure),
                             "asked": usage["_part_log"]}
            rows.append(row)
    usage.pop("_part_log", None)
    return {"rows": rows, "usage": usage, "models": len(items),
            "version": ".".join(str(x) for x in bl_info["version"]),
            "auto_threshold": cfg.get("auto", 0.9)}


def _bench_report(result, cfg):
    rows, u = result["rows"], result["usage"]
    lines = [f"V12 part benchmark — {time.strftime('%Y-%m-%d %H:%M')}, Jev "
             f"{cfg.get('jev_model', '')} via {cfg.get('jev_provider_name', '')}",
             f"{len(rows)} questions on {result['models']} models built seven ways: separate "
             "objects / one mesh of separate pieces / one mesh with several materials / a part "
             "INSIDE one of several meshes / one connected surface / one smooth skin with "
             "vertex groups / nothing but matching parts. Some questions single out one of "
             "several matching parts ('the front-left leg'). Every object name is meaningless, "
             "so names give nothing away. "
             "'blue>red' = the red part found by narrowing the blue one: looking inside it, "
             "or singling out one of several matching parts.", ""]
    summary = {}
    for mode in ("text", "pictures"):
        sc = [r[mode]["score"] for r in rows if mode in r]
        summary[mode] = {s: sc.count(s) for s in ("right", "partly", "wrong", "error")}
    n = max(1, len(rows))
    lines.append(f"{'':16}{'text only':>16}{'with pictures':>18}")
    for s in ("right", "partly", "wrong", "error"):
        a, b = summary["text"][s], summary["pictures"][s]
        if s == "error" and not (a or b):
            continue
        lines.append(f"{s:16}{f'{a}/{n} ({a / n:.0%})':>16}{f'{b}/{n} ({b / n:.0%})':>18}")
    lines.append(f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
                 f"≈${u.get('jev_cost', 0.0):.4f}")
    # In real use a match below the auto-run confidence, or one Jev was unsure of, waits for
    # approval. So what matters most is what would have RUN UNASKED and been wrong.
    lines.append("")
    lines.append(f"What the approval gate would have done (auto-run at "
                 f"{result.get('auto_threshold', 0.9):.0%}):")
    for mode in ("text", "pictures"):
        done = [r[mode] for r in rows if mode in r and r[mode].get("score") != "error"]
        auto = [x for x in done if x.get("auto")]
        ask = [x for x in done if not x.get("auto")]
        bad = sum(1 for x in auto if x["score"] != "right")
        summary[mode]["auto"] = len(auto)
        summary[mode]["auto_not_right"] = bad
        lines.append(f"  {mode + ':':10} {len(auto)} would run without asking, {bad} of them "
                     f"not right; {len(ask)} would ask first "
                     f"({sum(1 for x in ask if x['score'] == 'right')} of those were right)")
    lines += ["", "Each answer is a marking colour from the pictures (expected → answer).", ""]
    mark = {"right": "✓", "partly": "~", "wrong": "✗", "error": "!"}
    last = None
    for r in rows:
        if r["model"] != last:
            lines.append(r["model"])
            last = r["model"]
        cells = []
        for mode in ("text", "pictures"):
            x = r.get(mode, {})
            if x.get("score") == "error":
                cells.append(f"! error")
            else:
                cells.append(f"{mark[x['score']]} {'+'.join(x['answer'])} {x['conf']:.0%}"
                             + (" (unsure)" if x.get("unsure") else ""))
        lines.append(f"  {r['words']:<24} expected {'+'.join(r['expected']):<14} "
                     f"text: {cells[0]:<26} pictures: {cells[1]}")
    missed = [r for r in rows if r.get("pictures", {}).get("score") in ("partly", "wrong")]
    if missed:
        lines += ["", "Not right with pictures — what Jev answered at each question "
                      "(its one choice, then yes/no per candidate):"]
        for r in missed:
            x = r["pictures"]
            lines.append(f"  {r['words']} ({r['model'].split(' (')[0]}): expected "
                         f"{'+'.join(r['expected'])}, got {'+'.join(x['answer'])}"
                         + ("  — RAN WITHOUT ASKING" if x.get("auto") else ""))
            for a in x.get("asked", []):
                yn = ", ".join(f"{c} {v:.2f}" for c, v in a["yes_no"].items())
                lines.append(f"      {a['question']}: chose {a['choice']} "
                             f"({a['choice_p']:.0%}); yes/no: {yn} -> {'+'.join(a['decided'])}")
    return "\n".join(lines), summary


BENCH_TEXT = "V12 Part Benchmark"


class V12_OT_part_benchmark(bpy.types.Operator):
    bl_idname = "v12.part_benchmark"
    bl_label = "Run part benchmark"
    bl_description = ("Measure how well Jev finds the part a request means: 56 questions on 16 "
                      "test models (also parts inside a mesh, single-surface models, a "
                      "rigged-style skin and one of several matching parts), each asked with "
                      "and without the colour-coded pictures. About 140 Jev calls (about a cent). Your scene isn't touched; the "
                      "report goes to the Text Editor ('V12 Part Benchmark')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        ui = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}
        ui.status = "Part benchmark: building the test models and their pictures…"
        items = _bench_prepare(cfg)
        ui.views_dir = os.path.join(_views_dir(), "parts")

        def done(result):
            text, summ = _bench_report(result, cfg)
            txt = bpy.data.texts.get(BENCH_TEXT) or bpy.data.texts.new(BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "part_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            n = max(1, len(result["rows"]))
            ui.status = (f"Part benchmark: {summ['text']['right']}/{n} right from text alone, "
                         f"{summ['pictures']['right']}/{n} with pictures. Full report: Text "
                         f"Editor › '{BENCH_TEXT}'; pictures: the folder button.")
            log("BENCHMARK " + ui.status)
        _start_job(run_part_benchmark, (cfg, items), done,
                   on_error=lambda m: f"Part benchmark failed: {m}")
        return {'FINISHED'}
