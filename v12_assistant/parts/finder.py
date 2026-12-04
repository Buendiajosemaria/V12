"""Finding the part of a model a step means ("the wheels", "the glazing").

Meshes are split into pieces and regions; render_part_marks draws each
candidate in its own colour; resolve_part and resolve_part_deep ask Jev
which candidate the words mean. Also the areas of an object (top, front,
left, ...) and P_part, the parameter type for a part.
"""

import base64
import json
import math
import os
import re
import traceback

import bpy
from mathutils import Matrix, Vector

from ..core.errors import ServiceError, ToolError
from ..core.logs import log
from ..core.threads import _call_on_main
from ..core.blender import (
    _dir_vector, _override, _place_and_aim, _rig_info, _vehicle_rig, _views_dir, _world_bbox,
)
from ..core.config import cfg_from_prefs
from ..core.describe import _material_desc, _top_level
from ..services.llm import _choice_result, jev_ask
from ..services.libraries import _safe_name
from .geometry import _geo_cached, _out_sign, _weld_ids
from .skin import (
    _inside_faces, SKIN_END, SKIN_MAX_FACES, _skin_shares, SKIN_SIDE, _skin_survey, SKIN_TOP,
    _skin_total_top, SKIN_UNDER, _skin_words,
)


def P_part(desc):
    """Which part of the step's object, in the user's words ('cap', 'body'); Jev maps it to a
    real piece of the model while planning (see resolve_part)."""
    return {"kind": "string", "default": "", "part_of": "object",
            "desc": desc + ". Keep every word that says WHICH one of several alike: "
                           "'front-left leg', 'top shelf', 'rear wheels', not 'leg', 'shelf', "
                           "'wheels'"}


# --- parts: which piece of an object a texturing step means --------------------------------


PIECE_MAX_FACES = 150000
MAX_REGIONS = 24      # above this many parts, matching ones are kept as families
MAX_FAMILIES = 16
CREASE_ANGLE = math.radians(30)   # a surface folding inward more sharply than this is a seam


_PIECES_CACHE = {}


def _loose_pieces(obj):
    """The disconnected pieces of a mesh as face-index lists, sorted bottom-up in the mesh's
    own coordinates (so the numbering survives moving the object). Vertices at the same spot
    count as joined: exported models often split them at hard edges."""
    me = obj.data
    if not len(me.polygons) or len(me.polygons) > PIECE_MAX_FACES:
        return []
    v0, v1 = me.vertices[0].co, me.vertices[-1].co
    fp = (me.as_pointer(), len(me.vertices), len(me.polygons),
          tuple(round(x, 6) for x in (*v0, *v1)))
    if fp in _PIECES_CACHE:
        return [list(p) for p in _PIECES_CACHE[fp]]
    pieces = _loose_pieces_uncached(me)
    if len(_PIECES_CACHE) > 64:
        _PIECES_CACHE.clear()
    _PIECES_CACHE[fp] = [tuple(p) for p in pieces]
    return pieces


def _loose_pieces_uncached(me):
    parent = list(range(len(me.vertices)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    spot = {}
    for v in me.vertices:
        k = (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
        if k in spot:
            union(v.index, spot[k])
        else:
            spot[k] = v.index
    for p in me.polygons:
        vs = p.vertices
        for j in range(1, len(vs)):
            union(vs[0], vs[j])
    groups = {}
    for p in me.polygons:
        groups.setdefault(find(p.vertices[0]), []).append(p.index)

    def key(faces):
        c = sum((me.polygons[f].center for f in faces), Vector()) / len(faces)
        return (round(c.z, 4), round(c.x, 4), round(c.y, 4))
    return sorted(groups.values(), key=key)


def _slot_of_faces(me):
    """The material slot of every face as the model came: V12's own repainting moves faces to
    new slots, and a part must stay the same part after that."""
    n = len(me.polygons)
    idx = [0] * n
    attr = me.attributes.get(ORIG_ATTR)
    if attr is not None and attr.domain == 'FACE' and len(attr.data) == n:
        attr.data.foreach_get("value", idx)
    else:
        me.polygons.foreach_get("material_index", idx)
    return idx


def _sorted_bottom_up(me, groups):
    def key(faces):
        c = sum((me.polygons[f].center for f in faces), Vector()) / len(faces)
        return (round(c.z, 4), round(c.x, 4), round(c.y, 4))
    return sorted(groups, key=key)


def _pieces_in(o, faces):
    """The disconnected pieces among these faces of o, bottom-up (like _loose_pieces)."""
    me = o.data

    def make():
        weld = _weld_ids(me)
        parent = {}

        def find(i):
            while parent.setdefault(i, i) != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for f in faces:
            vs = me.polygons[f].vertices
            r0 = find(weld[vs[0]])
            for v in vs[1:]:
                r = find(weld[v])
                if r != r0:
                    parent[r] = r0
        groups = {}
        for f in faces:
            groups.setdefault(find(weld[me.polygons[f].vertices[0]]), []).append(f)
        return [tuple(g) for g in _sorted_bottom_up(me, groups.values())]
    return [list(g) for g in _geo_cached(me, ("pieces", hash(tuple(faces)), len(faces)), make)]


def _crease_parts(o, faces=None):
    """Parts of one connected surface, cut along its concave creases (see above). Face lists,
    bottom-up; [] if the surface doesn't split into at least two parts worth naming."""
    me = o.data
    if len(me.polygons) > PIECE_MAX_FACES:
        return []

    def make():
        weld = _weld_ids(me)
        fs = list(range(len(me.polygons))) if faces is None else list(faces)
        if len(fs) < 4:
            return []
        polys = me.polygons
        area = {f: polys[f].area for f in fs}
        total = sum(area.values())
        if total <= 1e-12:
            return []
        # Which way is 'out'? Exported models sometimes have every normal pointing inward.
        mid = sum((polys[f].center * area[f] for f in fs), Vector()) / total
        out = 1.0 if sum((polys[f].center - mid).dot(polys[f].normal) * area[f]
                         for f in fs) >= 0 else -1.0
        edges = {}
        for f in fs:
            vs = polys[f].vertices
            for i in range(len(vs)):
                a, b = weld[vs[i]], weld[vs[i - 1]]
                if a != b:
                    edges.setdefault((a, b) if a < b else (b, a), []).append((f, vs[i], vs[i - 1]))
        parent = {f: f for f in fs}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        cos_cut = math.cos(CREASE_ANGLE)
        border = {}  # (part a, part b) -> length of the crease between them, filled below
        seams = []
        for users in edges.values():
            if len(users) != 2:
                continue  # an open rim, or three surfaces meeting (parts glued together): a cut
            (f1, va, vb), (f2, _, _) = users
            if f1 == f2:
                continue
            n1, n2 = polys[f1].normal, polys[f2].normal
            length = (me.vertices[va].co - me.vertices[vb].co).length
            d = polys[f2].center - polys[f1].center
            concave = out * n1.dot(d) > 1e-7 * max(1.0, d.length) or \
                out * n2.dot(-d) > 1e-7 * max(1.0, d.length)
            if n1.dot(n2) < cos_cut and concave:
                seams.append((f1, f2, length))
            else:
                r1, r2 = find(f1), find(f2)
                if r1 != r2:
                    parent[r1] = r2
        groups = {}
        for f in fs:
            groups.setdefault(find(f), []).append(f)
        if len(groups) < 2:
            return []
        # Slivers (a bevel between two parts, a fillet) join the neighbour they touch most.
        for _ in range(400):
            sizes = {r: sum(area[f] for f in g) for r, g in groups.items()}
            small = [r for r, a_ in sizes.items() if a_ < 0.015 * total]
            if not small or len(groups) <= 2:
                break
            border = {}
            for f1, f2, length in seams:
                r1, r2 = find(f1), find(f2)
                if r1 != r2:
                    border[(r1, r2)] = border.get((r1, r2), 0.0) + length
                    border[(r2, r1)] = border.get((r2, r1), 0.0) + length
            moved = False
            for r in sorted(small, key=lambda x: sizes[x]):
                if r not in groups:
                    continue
                near = [(length, b) for (a_, b), length in border.items() if a_ == r and
                        b in groups]
                if not near:
                    continue
                into = max(near)[1]
                parent[r] = into
                groups[into] += groups.pop(r)
                moved = True
                break
            if not moved:
                break
        parts = list(groups.values())
        if len(parts) < 2 or max(sum(area[f] for f in g) for g in parts) > 0.97 * total:
            return []
        return [tuple(g) for g in _sorted_bottom_up(me, parts)]
    key = ("crease", None if faces is None else (hash(tuple(faces)), len(faces)))
    return [list(g) for g in _geo_cached(me, key, make)]


def _group_parts(o, faces=None):
    """{vertex group index: face indices}: each face goes to the group that weighs most on its
    corners. Rigged models carry this (one group per bone), usually with meaningful names
    ('Head', 'Arm.L') — the best clue there is on a connected skin that has no creases.
    {} unless at least two groups each hold a real share of the faces."""
    me = o.data
    if not o.vertex_groups or len(me.polygons) > PIECE_MAX_FACES:
        return {}

    def make():
        fs = range(len(me.polygons)) if faces is None else faces
        weights = [{g.group: g.weight for g in v.groups if g.weight > 1e-4}
                   for v in me.vertices]
        out, n = {}, 0
        for f in fs:
            tally = {}
            for vi in me.polygons[f].vertices:
                for g, w in weights[vi].items():
                    tally[g] = tally.get(g, 0.0) + w
            n += 1
            if tally:
                out.setdefault(max(tally, key=tally.get), []).append(f)
        covered = sum(len(v) for v in out.values())
        real = {g: v for g, v in out.items() if len(v) >= max(1, 0.01 * n)}
        if len(real) < 2 or covered < 0.6 * n:
            return {}
        return {g: tuple(v) for g, v in real.items()}
    key = ("groups", None if faces is None else (hash(tuple(faces)), len(faces)),
           tuple(g.name for g in o.vertex_groups))
    return {g: list(v) for g, v in _geo_cached(me, key, make).items()}


def _faces_of(o, rest):
    """The face indices of region `rest` inside mesh object o; None means the whole mesh."""
    if not rest:
        return None
    me = o.data
    faces = None
    for step in rest.split("."):
        kind = step.rstrip("0123456789")
        try:
            k = int(step[len(kind):])
        except ValueError:
            raise ToolError(f"Unknown part '{o.name}#{rest}'")
        if kind == "slot":
            slot = _slot_of_faces(me)
            faces = [f for f in (range(len(slot)) if faces is None else faces) if slot[f] == k]
        elif kind == "piece":
            got = _loose_pieces(o) if faces is None else _pieces_in(o, faces)
            if k >= len(got):
                raise ToolError(f"'{o.name}' has changed since planning; plan it again")
            faces = list(got[k])
        elif kind == "seg":
            got = _crease_parts(o, faces)
            if k >= len(got):
                raise ToolError(f"'{o.name}' has changed since planning; plan it again")
            faces = list(got[k])
        elif kind == "group":
            got = _group_parts(o, faces)
            if k not in got:
                raise ToolError(f"'{o.name}' has changed since planning; plan it again")
            faces = list(got[k])
        else:
            raise ToolError(f"Unknown part '{o.name}#{rest}'")
        if not faces:
            raise ToolError(f"'{o.name}' has changed since planning; plan it again")
    return faces


def _split_region(rid):
    """'Body#slot1.piece0' -> (mesh object or None, 'slot1.piece0')."""
    name, _, rest = rid.partition("#")
    o = bpy.data.objects.get(name)
    return (o if o is not None and o.type == 'MESH' else None), rest


def _child_steps(o, rest=""):
    """How a region splits further, by the first rule that gives at least two parts: material
    slots (whole meshes only), disconnected pieces, concave creases. [] = it is one part."""
    me = o.data
    if len(me.polygons) > PIECE_MAX_FACES:
        return []
    faces = _faces_of(o, rest)
    done = {st_.rstrip("0123456789") for st_ in rest.split(".")} if rest else set()
    if not rest:
        slot = _slot_of_faces(me)
        used = sorted(set(slot))
        if len(used) > 1:
            return [f"slot{n}" for n in used]
    if "piece" not in done and "seg" not in done and "group" not in done:
        n = len(_loose_pieces(o) if faces is None else _pieces_in(o, faces))
        if n >= 2:
            return [f"piece{k}" for k in range(n)]
    if "group" not in done and "seg" not in done:
        groups = _group_parts(o, faces)   # a rigged skin: the bones say what is what
        if len(groups) >= 2:
            return [f"group{g}" for g in sorted(groups)]
    if "seg" not in done and "group" not in done:
        n = len(_crease_parts(o, faces))
        if n >= 2:
            return [f"seg{k}" for k in range(n)]
    return []


def _majority_material(o, faces=None):
    """The material most of these faces show now."""
    me = o.data
    if not len(me.materials):
        return None
    if faces is None:
        if len(me.materials) == 1:
            return me.materials[0]
        faces = range(len(me.polygons))
    count = {}
    for f in faces:
        p = me.polygons[f]
        count[p.material_index] = count.get(p.material_index, 0.0) + p.area
    if not count:
        return o.active_material
    si = max(count, key=count.get)
    return me.materials[si] if si < len(me.materials) else None


def _material_names(mat):
    """The names a model's author left on a material: its own name and its colour image's.
    Often the only words in a file that say what a part is ('Glass', 'tyre_diffuse.png')."""
    if mat is None:
        return ""
    out = f", material named '{mat.name}'"
    try:
        b = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        sock = b.inputs["Base Color"] if b is not None else None
        seen = 0
        while sock is not None and sock.is_linked and seen < 6:
            node = sock.links[0].from_node
            if node.type == 'TEX_IMAGE' and node.image is not None:
                return out + f", image '{node.image.name}'"
            sock = next((i for i in node.inputs if i.is_linked), None)
            seen += 1
    except (AttributeError, KeyError, StopIteration):
        pass
    return out


def _faces_box(obj, faces):
    me, mw = obj.data, obj.matrix_world
    pts = [mw @ me.vertices[v].co for v in {v for f in faces for v in me.polygons[f].vertices}]
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))


def _mesh_points(me):
    """The mesh's vertex positions (local) as an array, cached while the mesh doesn't change."""
    def make():
        import numpy as np
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        return co.reshape(-1, 3).astype(np.float64)
    return _geo_cached(me, "points", make)


def _round_axis(o, faces=None):
    """Is this part ROUND, and about which way? 'x', 'y' or 'z' for a wheel, pole, can, cup
    or ring that turns about that world axis, with '-' or '+' added if it is clearly wider at
    its low or high end (a cone, a lampshade); 'ball' for round every way; '' otherwise.
    Measured, no names: seen along the axis, the outline must be as wide as it is high and
    its outermost points must go all the way round (a box only has four corners out there)."""
    import numpy as np
    me = o.data
    if len(me.polygons) > SKIN_MAX_FACES:
        return ""
    co = _mesh_points(me)
    if faces is not None:
        idx = np.unique(np.fromiter((v for f in faces for v in me.polygons[f].vertices),
                                    dtype=np.int64))
        co = co[idx]
    if len(co) < 16:  # too few points to be round (a box has 8; a 8-sided can has 16)
        return ""
    mw = np.array(o.matrix_world)
    pts = co @ mw[:3, :3].T + mw[:3, 3]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size, mid = hi - lo, (lo + hi) / 2
    found = []
    for a in range(3):
        u, v = [i for i in range(3) if i != a]
        if min(size[u], size[v]) < 1e-6 or \
                abs(size[u] - size[v]) > 0.08 * max(size[u], size[v]):
            continue
        du, dv = pts[:, u] - mid[u], pts[:, v] - mid[v]
        r = np.hypot(du, dv)
        out = r >= 0.9 * r.max()
        ang = np.sort(np.arctan2(dv[out], du[out]))
        if len(ang) < 8:
            continue
        gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
        if gaps.max() <= math.radians(50):  # an 8-sided wheel passes, a box never does
            t = (pts[:, a] - lo[a]) / max(size[a], 1e-9)
            low, high = r[t <= 0.15], r[t >= 0.85]
            r_lo = float(low.max()) if len(low) else 0.0
            r_hi = float(high.max()) if len(high) else 0.0
            taper = ""
            if min(r_lo, r_hi) < 0.6 * max(r_lo, r_hi):  # a cone, a lampshade, a funnel
                taper = "+" if r_hi > r_lo else "-"
            found.append("xyz"[a] + taper)
    if len(found) == 3:
        return "ball"
    return found[0] if len(found) == 1 else ""


def _region_record(o, rest, what):
    faces = _faces_of(o, rest)
    box = _world_bbox(o) if faces is None else _faces_box(o, faces)
    try:
        round_ = _round_axis(o, faces)
    except Exception:
        traceback.print_exc()
        round_ = ""
    return {"id": f"{o.name}#{rest}" if rest else o.name, "obj": o, "faces": faces,
            "box": box, "size": box[1] - box[0], "round": round_,
            "what": what, "mat": _majority_material(o, faces)}


def _region_shape(r):
    if "shape" not in r:
        r["shape"] = _shape_words(r["size"], _is_open(r["obj"], r["faces"]), r.get("round", ""))
    return r["shape"]


def _matching_groups(regions):
    """Parts that are the same thing several times over (4 legs, 2 wheels): same material,
    same shape words, same size within 6%. Returns [{sig, dims, members}]."""
    groups = []
    for r in regions:
        dims = sorted(r["size"])
        sig = (r["mat"].name if r["mat"] else None, _region_shape(r))
        for g in groups:
            if g["sig"] == sig and all(abs(x - y) <= max(0.06 * max(x, y), 0.002)
                                       for x, y in zip(dims, g["dims"])):
                g["members"].append(r)
                break
        else:
            groups.append({"sig": sig, "dims": dims, "members": [r]})
    return groups


_STEP_NAMES = {"slot": "faces", "piece": "piece", "seg": "section", "group": "section"}
FLAT_BUDGET = 9  # how many candidates the first question may have after opening parts up


def _kids(r):
    """What a part is made of, one level down ([] = one thing, or one shell plus a few
    screws, or too many pieces to list). Kept on the record: it is asked for twice."""
    if "_kids" not in r:
        r["_kids"] = []
        rest = r["id"].partition("#")[2]
        steps = [] if r.get("repeat") else _child_steps(r["obj"], rest)
        r["inner"] = len(steps)
        if 2 <= len(steps) <= 60:
            kids = [_region_record(r["obj"], f"{rest}.{st_}" if rest else st_,
                                   _STEP_NAMES[st_.rstrip("0123456789")]) for st_ in steps]
            areas = [_region_area(k) for k in kids]
            if max(areas) <= 0.97 * sum(areas):
                r["_kids"] = kids
    return r["_kids"]


def _scattered(kids, size):
    """Do these parts sit apart from each other (tyres at the four corners, panes up at the
    cabin) rather than forming one thing whose parts touch (the four boards of a frame, a car
    body and its cabin)? Judged by their boxes, grown a little."""
    pad = 0.02 * max(max(size), 1e-6)
    seen, todo = {0}, [0]
    while todo:
        a = kids[todo.pop()]["box"]
        for j, k in enumerate(kids):
            if j in seen:
                continue
            b = k["box"]
            if all(a[0][i] - pad <= b[1][i] and b[0][i] - pad <= a[1][i] for i in range(3)):
                seen.add(j)
                todo.append(j)
    return len(seen) < len(kids)


def _open_up(regions):
    """A first-level part that is a MIXED BAG is replaced by what it holds, so those things
    can be chosen directly, each with its own colour, in the first question: a mesh that
    holds the tyres AND the window panes; a wheels mesh holding tyres, rims and brake discs.
    Only where the things inside are of different kinds and sit apart, and only while the
    question stays small (FLAT_BUDGET). A part whose pieces touch (a frame of four boards, a
    body with its cabin) is one thing and stays one candidate; it can still be looked into.
    Measured on the Part benchmark (0.18.0, real Jev): one question got 93% right, a second
    question about the inside of a chosen part only 5 of 9."""
    groups = _matching_groups(regions)
    total = len(groups)
    options = []
    for g in groups:
        kids = [k for m in g["members"] for k in _kids(m)]
        if not kids or any(not _kids(m) for m in g["members"]):
            continue
        n = len(_matching_groups(kids))
        if n < 2 or not all(_scattered(_kids(m), m["size"]) for m in g["members"]):
            continue
        options.append((n, g, kids))
    for n, g, kids in sorted(options, key=lambda x: x[0]):
        if total - 1 + n > FLAT_BUDGET:
            continue
        gone = {id(m) for m in g["members"]}
        for m in g["members"]:
            for k in _kids(m):
                k["of"] = m["id"]
        regions = [r for r in regions if id(r) not in gone] + kids
        total += n - 1
    return regions


def _holds_words(r, where_of):
    """'4 matching upright round discs at the bottom; 2 flat upright panels at the top; …':
    what a part that is several things holds, so it can be found by what is in it."""
    kids = _kids(r)
    if not kids:
        return ""
    groups = sorted(_matching_groups(kids),
                    key=lambda g: -sum(_region_area(m) for m in g["members"]))
    bits = []
    for g in groups[:4]:
        ms = g["members"]
        places = []
        for m in ms:
            w = where_of(m["box"])
            if w and w not in places:
                places.append(w)
        s_ = ms[0]["size"]
        bits.append((f"{len(ms)} matching {_region_shape(ms[0])}s" if len(ms) > 1 else
                     f"a {_region_shape(ms[0])}") + f" ({s_.x:.2f} x {s_.y:.2f} x {s_.z:.2f} m"
                    + (" each" if len(ms) > 1 else "") + ")"
                    + (f" at the {'; '.join(places[:4])}" if places else ""))
    more = len(groups) - len(bits)
    return "it holds: " + "; ".join(bits) + (f"; and {more} more kinds" if more > 0 else "")


def _region_area(r):
    me = r["obj"].data
    sx, sy, sz = r["obj"].matrix_world.to_scale()
    k = abs(sx * sy * sz) ** (2 / 3)
    return k * sum(me.polygons[f].area for f in
                   (range(len(me.polygons)) if r["faces"] is None else r["faces"]))


def _part_meshes(top):
    return [o for o in [top, *top.children_recursive] if o.type == 'MESH' and
            not o.get("v12_base_piece") and len(o.data.polygons)]


def _part_regions(top, parent=""):
    """Every part a texturing step could mean, each with a plain description of where it is
    and what it looks like.

    parent='' lists the object's first level: its separate meshes; or, for a single mesh, its
    materials, else its disconnected pieces, else the parts its surface folds into.
    parent=<region id> lists what THAT region splits into, the same way (see _child_steps), so
    a part can be found inside a mesh that holds several things."""
    meshes = _part_meshes(top)
    regions = []
    names = _STEP_NAMES
    if parent:
        o, rest = _split_region(parent)
        if o is None or o not in meshes:
            return []
        steps = _child_steps(o, rest)
        regions = [_region_record(o, f"{rest}.{st_}" if rest else st_,
                                  names[st_.rstrip("0123456789")]) for st_ in steps]
    elif len(meshes) > 1:
        regions = [_region_record(o, "", f"'{o.name}'") for o in meshes]
    elif meshes:
        o = meshes[0]
        regions = [_region_record(o, st_, names[st_.rstrip("0123456789")])
                   for st_ in _child_steps(o)]
    if len(regions) < 2:
        return []
    if not parent and len(regions) <= MAX_REGIONS:
        try:
            regions = _open_up(regions)
        except Exception:
            traceback.print_exc()

    def vol(r):
        d = r["box"][1] - r["box"][0]
        return max(d.x, 1e-4) * max(d.y, 1e-4) * max(d.z, 1e-4)
    if len(regions) > MAX_REGIONS:
        # Too many to describe one by one. Keep whole families of matching pieces (40 bolts
        # are one thing to choose, like 4 tyres), the families with the most surface first:
        # a window pane is big but has almost no volume, so surface is the measure.
        fam = {}
        for r in regions:
            d = sorted(max(x, 1e-5) for x in (r["box"][1] - r["box"][0]))
            key = (r["mat"].name if r["mat"] else None,
                   tuple(round(math.log(x) / math.log(1.12)) for x in d))
            fam.setdefault(key, []).append(r)
        area = {id(r): _region_area(r) for r in regions}
        keep = []
        for members in sorted(fam.values(),
                              key=lambda ms: -sum(area[id(m)] for m in ms))[:MAX_FAMILIES]:
            members = sorted(members, key=lambda m: -area[id(m)])[:40]
            for m in members:
                m["repeat"] = len(members) > 1  # one of many: never looked into on its own
            keep += members
        kept = {id(r) for r in keep}
        regions = [r for r in regions if id(r) in kept]
    # Where a part is, is said relative to the whole object, also inside a sub-part.
    boxes = [_world_bbox(o) for o in meshes]
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes),
                 min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes),
                 max(b[1].z for b in boxes)))
    ext = hi - lo
    total = sum(vol(r) for r in regions)
    biggest = max(regions, key=vol)
    try:  # what is outer skin and what is hidden: the strongest clue to what a part IS
        survey = _skin_survey(meshes)
        total_top = _skin_total_top(survey) if survey else 0.0
    except Exception:
        traceback.print_exc()
        survey = None
    def where_of(box):
        c = (box[0] + box[1]) / 2

        def rel(v, a, b):
            return (v - a) / max(b - a, 1e-6)
        vz = rel(c.z, lo.z, hi.z)
        where = ["top" if vz > 0.75 else "upper" if vz > 0.55 else "middle" if vz > 0.42
                 else "lower" if vz > 0.22 else "bottom"]
        if ext.x > 0.2 * max(ext):
            vx = rel(c.x, lo.x, hi.x)
            where.insert(0, "left" if vx < 0.3 else "right" if vx > 0.7 else "")
        if ext.y > 0.2 * max(ext):
            vy = rel(c.y, lo.y, hi.y)
            where.insert(0, "front" if vy < 0.3 else "back" if vy > 0.7 else "")
        return " ".join(w for w in where if w)
    for r in regions:
        b0, b1 = r["box"]
        size = b1 - b0
        others = [x for x in regions if x is not r]
        facts = [f"{size.x:.2f} x {size.y:.2f} x {size.z:.2f} m",
                 f"{size.z / max(ext.z, 1e-6):.0%} of the height",
                 f"{vol(r) / max(total, 1e-12):.0%} of the volume"]
        tol = 0.03 * max(ext.z, 1e-6)
        if others and b0.z >= max(x["box"][1].z for x in others) - tol:
            facts.append("sits on top of all the other parts")
        elif others and b1.z <= min(x["box"][0].z for x in others) + tol:
            facts.append("under all the other parts")
        if r is biggest:
            facts.append("the biggest part")
        look = _material_desc(r["obj"], short=True, mat=r["mat"]) if r["mat"] else "no material"
        look += _material_names(r["mat"])
        last = r["id"].partition("#")[2].split(".")[-1]
        if last.startswith("group"):  # the name an artist or a rig gave these faces
            g = int(last[5:])
            if g < len(r["obj"].vertex_groups):
                facts.insert(0, f"vertex group '{r['obj'].vertex_groups[g].name}'")
        faces = r["faces"]
        r["skin"] = ""
        if survey and r["obj"].name in survey:
            share = _skin_shares(survey, {r["obj"].name: range(len(r["obj"].data.polygons))
                                          if faces is None else faces},
                                 total_top).get(r["obj"].name)
            if share:
                r["skin"] = _skin_words(*share)
                facts.append(r["skin"])
        inner = [] if r.get("repeat") else _child_steps(r["obj"], r["id"].partition("#")[2])
        if len(inner) >= 2:
            kind = {"slot": "materials", "piece": "separate pieces", "seg": "sections",
                    "group": "vertex groups"}[inner[0].rstrip("0123456789")]
            facts.append(f"made of {len(inner)} {kind}")
            try:
                holds = _holds_words(r, where_of)
            except Exception:
                traceback.print_exc()
                holds = ""
            if holds:
                facts.append(holds)
        r["inner"] = len(inner)
        r["where"] = where_of(r["box"])
        _region_shape(r)
        r["look"] = look
        r["size"] = size
        r["desc"] = (f"{r['where']} {r['shape']}"
                     f"{' ' + repr(r['obj'].name) if '#' not in r['id'] else ''}"
                     f"{' of ' + repr(r['obj'].name) if '#' in r['id'] else ''} "
                     f"({', '.join(facts)}); currently {look}")
    return regions


def _shape_words(size, open_shell=False, round_axis=""):
    """'upright thin rod', 'flat horizontal panel', 'open hollow shell', 'solid piece'; and
    for round parts (see _round_axis) 'ball', 'upright round disc' (stands like a wheel),
    'flat round disc' (lies like a lid), 'upright round rod', 'upright round cylinder',
    'upright round cone' (wider at the bottom), 'upside-down round cone' (wider at the top)."""
    if round_axis == "ball":
        return "ball"
    if round_axis:
        i = "xyz".index(round_axis[0])
        thick = size[i]
        across = sum(size[j] for j in range(3) if j != i) / 2
        up = round_axis[0] == "z"
        cone = bool(round_axis[1:]) and thick >= 0.25 * across  # clearly wider at one end
        if thick < 0.6 * across and not cone:
            return ("flat" if up else "upright") + " round disc"
        if cone:
            return ("open " if open_shell else "") + (
                "lying" if not up else "upright" if round_axis[1] == "-" else "upside-down"
            ) + " round cone"
        if thick > 2.5 * across:
            return ("upright" if up else "lying") + " round rod"
        return ("open " if open_shell else "") + ("upright" if up else "lying") + \
            " round cylinder"
    (a, ax_a), (b, ax_b), (c, ax_c) = sorted([(size.x, "x"), (size.y, "y"), (size.z, "z")])
    if c > 3.5 * max(b, 1e-6) and a >= 0.18 * max(b, 1e-6):
        return ("upright" if ax_c == "z" else "lying") + " thin rod"
    if a < 0.18 * max(b, 1e-6):  # also when it is long and narrow: a strip of glass is a panel
        return ("flat horizontal" if ax_a == "z" else "flat upright") + " panel"
    return "open hollow shell" if open_shell else "solid piece"


def _is_open(obj, faces=None):
    """Has the surface a rim (edges used by one face only)? Vertices at the same spot count as
    one, since exported models often split them."""
    me = obj.data
    if len(me.polygons) > PIECE_MAX_FACES:
        return False
    key = _weld_ids(me)  # points at the same spot share a number (cached per mesh)
    count = {}
    polys = me.polygons if faces is None else [me.polygons[f] for f in faces]
    for p in polys:
        for a, b in p.edge_keys:
            k = tuple(sorted((key[a], key[b])))
            count[k] = count.get(k, 0) + 1
    rim = sum(1 for n in count.values() if n == 1)
    return bool(count) and rim > 0.02 * len(count)


MARK_COLORS = [("red", (0.9, 0.05, 0.05)), ("blue", (0.08, 0.25, 0.95)),
               ("green", (0.05, 0.7, 0.1)), ("yellow", (0.98, 0.85, 0.02)),
               ("purple", (0.55, 0.1, 0.85)), ("orange", (1.0, 0.42, 0.0)),
               ("cyan", (0.0, 0.85, 0.9)), ("pink", (1.0, 0.45, 0.75)),
               ("brown", (0.4, 0.2, 0.05)), ("lime", (0.6, 1.0, 0.1)),
               ("navy", (0.03, 0.03, 0.35)), ("teal", (0.0, 0.42, 0.42))]


# Words that single out one (or some) of several matching parts: 'the front-left leg', 'the
# top shelf', 'the rear wheels', 'the third post'.
MEMBER_HINT = re.compile(
    r"\b(front|back|rear|left|right|top|bottom|upper|lower|middle|centre|center|central|"
    r"first|second|third|fourth|fifth|last|nearest|farthest|furthest|highest|lowest|"
    r"topmost|bottommost|leftmost|rightmost|frontmost|rearmost|outer|inner|corner|"
    r"driver'?s?|passenger'?s?|\d+(st|nd|rd|th))\b", re.IGNORECASE)


def _ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _member_cands(ms):
    """Matching parts as candidates of their own, told apart by where each is AMONG THE
    OTHERS: 'the front left one of 4', 'the 2nd of 5 from the bottom'. One marking colour
    each, so at most as many as there are colours."""
    ms = ms[:len(MARK_COLORS)]
    words = [[] for _ in ms]
    mids = [(m["box"][0] + m["box"][1]) / 2 for m in ms]
    for axis, (low, high) in ((1, ("front", "back")), (0, ("left", "right")),
                              (2, ("bottom", "top"))):
        cs = [c[axis] for c in mids]
        tol = max(0.5 * max(m["size"][axis] for m in ms), 0.04 * (max(cs) - min(cs)), 1e-4)
        rows, last = [], None  # rows of parts that sit at the same place along this axis
        for i in sorted(range(len(ms)), key=lambda i: cs[i]):
            if last is None or cs[i] - last > tol:
                rows.append([])
            rows[-1].append(i)
            last = cs[i]
        n = len(rows)
        if n < 2:
            continue
        for k, row in enumerate(rows):
            if n == 2:
                w = (low, high)[k] if axis != 2 else ("lower", "upper")[k]
            elif n == 3:
                w = (low, "middle", high)[k]
            else:
                w = f"{_ordinal(k + 1)} from the {low}"
            for i in row:
                words[i].append(w)
    def phrase(ws):
        plain = [w for w in ws if " from the " not in w]
        count = [w for w in ws if " from the " in w]
        if plain and count:
            return f"the {' '.join(plain)} one, {' and '.join(count)},"
        return f"the {' and '.join(count)}" if count else f"the {' '.join(plain)} one"
    out = []
    seen = {}
    for ws in words:
        seen[tuple(ws)] = seen.get(tuple(ws), 0) + 1
    centre = sum(mids, Vector()) / len(mids)
    for i, m in enumerate(ms):
        w = phrase(words[i]) if words[i] else "one"
        if not words[i] or seen[tuple(words[i])] > 1:  # e.g. parts in a ring: say it in metres
            d = mids[i] - centre
            w += (f" ({abs(d.x):.2f} m {'left' if d.x < 0 else 'right'}, {abs(d.y):.2f} m "
                  f"{'in front' if d.y < 0 else 'behind'}, {abs(d.z):.2f} m "
                  f"{'below' if d.z < 0 else 'above'} the middle of the group)")
        s_ = m["size"]
        out.append({"ids": [m["id"]], "color": MARK_COLORS[i][0], "member": True,
                    "inner": bool(m.get("inner", 0) >= 2 and not m.get("repeat")),
                    "desc": (f"{w} of the {len(ms)} matching {m['shape']}s "
                             f"({s_.x:.2f} x {s_.y:.2f} x {s_.z:.2f} m"
                             + (f", {m['skin']}" if m.get("skin") else "") +
                             f"); currently {m['look']}")})
    return out


def _group_desc(ms):
    """One part's description, or one line for several matching parts ('4 matching upright
    round discs, 0.22 x 0.72 x 0.72 m each, at: front left bottom; …')."""
    if len(ms) == 1:
        return ms[0]["desc"]
    s_ = ms[0]["size"]
    owners = sorted({m["obj"].name for m in ms if "#" in m["id"]})
    return (f"{len(ms)} matching {ms[0]['shape']}s"
            + (f" of {owners[0]!r}" if len(owners) == 1 else "") +
            f", {s_.x:.2f} x {s_.y:.2f} x {s_.z:.2f} m each, at: "
            + "; ".join(m["where"] or "centre" for m in ms) +
            (f"; each {ms[0]['skin']}" if ms[0].get("skin") else "") +
            f"; currently {ms[0]['look']}")


def _part_candidates(top, parent=""):
    """What Jev chooses from: the parts of `top` (or of the region `parent` inside it), with
    matching repeats (4 legs, 2 wheels) merged into one candidate, at most one per marking
    colour. Each: {ids, desc, color, inner}; inner = can be looked into further. A candidate
    that stands for several matching parts also carries them one by one ('members'), so
    'the front-left leg' can be singled out. If the parts are ALL alike (a row of posts),
    the candidates are those single parts themselves (each marked member=True)."""
    regions = _part_regions(top, parent)
    if not regions:
        return []
    if parent:
        # Looking inside a part only makes sense if it really is several things: not one
        # shell plus a few screws.
        areas = [_region_area(r) for r in regions]
        if max(areas) > 0.97 * sum(areas):
            return []
    groups = _matching_groups(regions)

    def vol(g):
        return sum(max(m["size"].x, 1e-4) * max(m["size"].y, 1e-4) * max(m["size"].z, 1e-4)
                   for m in g["members"])
    groups = sorted(groups, key=vol, reverse=True)[:len(MARK_COLORS)]
    cands = []
    for i, g in enumerate(groups):
        ms = g["members"]
        desc = _group_desc(ms)
        cands.append({"ids": [m["id"] for m in ms], "desc": desc, "color": MARK_COLORS[i][0],
                      "inner": len(ms) == 1 and ms[0].get("inner", 0) >= 2})
        if any(m.get("of") for m in ms):  # opened up from these parts (see _open_up)
            cands[-1]["of"] = {m["id"]: m["of"] for m in ms if m.get("of")}
        if 2 <= len(ms) <= len(MARK_COLORS):
            cands[-1]["members"] = _member_cands(ms)
    if len(cands) == 1 and cands[0].get("members"):
        return cands[0]["members"]  # nothing but matching parts: choose among them
    return cands if len(cands) >= 2 else []


def render_part_marks(top, cands, res=512, only=""):
    """Main thread. Pictures for Jev: the model alone in a throwaway scene, every candidate part
    painted one flat colour (cands[i]['color']), everything else light grey, seen from the
    front-left and back-right. The user's scene and data are not touched.

    only=<region id>: the candidates are parts INSIDE that region, so only it is drawn (the
    rest of the model would hide them); its other faces stay grey."""
    import bmesh
    color = {rid: dict(MARK_COLORS)[c["color"]] for c in cands for rid in c["ids"]}
    which = bool(cands) and all(c.get("member") for c in cands)
    meshes = _part_meshes(top)
    only_obj, only_rest = _split_region(only) if only else (None, "")
    if only_obj is not None:
        meshes = [o for o in meshes if o is only_obj]
    if not meshes:
        return []
    tmp = bpy.data.scenes.new("V12 Part Marks")
    made_o, made_m = [], []
    world = cam_data = None
    out = []
    try:
        for o in meshes:
            me = o.data
            buckets = {}  # colour -> face indices (None = all faces)
            if o.name in color:
                buckets[color[o.name]] = None
            else:
                for rid, col in color.items():
                    name, _, rest = rid.partition("#")
                    if name != o.name or not rest:
                        continue
                    try:
                        f = _faces_of(o, rest)
                    except ToolError:
                        f = []
                    buckets.setdefault(col, []).extend(f or [])
                used = {f for v in buckets.values() if v for f in v}
                scope = None
                if only_obj is o and only_rest:
                    scope = set(_faces_of(o, only_rest))
                rest_f = [p.index for p in me.polygons if p.index not in used and
                          (scope is None or p.index in scope)]
                if rest_f:
                    buckets[(0.72, 0.72, 0.72)] = rest_f
            for col, faces in buckets.items():
                bm = bmesh.new()
                bm.from_mesh(me)
                if faces is not None:
                    keep = set(faces)
                    bm.faces.ensure_lookup_table()
                    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in keep],
                                     context='FACES')
                bm.transform(o.matrix_world)
                m = bpy.data.meshes.new("V12 mark")
                bm.to_mesh(m)
                bm.free()
                ob = bpy.data.objects.new("V12 mark", m)
                ob.color = (*col, 1.0)
                tmp.collection.objects.link(ob)
                made_o.append(ob)
                made_m.append(m)
        pts = [ob.matrix_world @ Vector(c) for ob in made_o for c in ob.bound_box]
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.01)
        world = bpy.data.worlds.new("V12 Part Marks")
        world.color = (0.18, 0.18, 0.2)
        tmp.world = world
        tmp.render.engine = 'BLENDER_WORKBENCH'
        sh = tmp.display.shading
        sh.light, sh.color_type = 'STUDIO', 'OBJECT'
        sh.show_object_outline, sh.show_cavity = True, False
        tmp.render.resolution_x = tmp.render.resolution_y = int(res)
        tmp.render.resolution_percentage = 100
        tmp.render.film_transparent = False
        tmp.render.image_settings.file_format = 'PNG'
        tmp.render.image_settings.color_mode = 'RGB'
        cam_data = bpy.data.cameras.new("V12 Part Marks")
        cam = bpy.data.objects.new("V12 Part Marks", cam_data)
        tmp.collection.objects.link(cam)
        made_o.append(cam)
        tmp.camera = cam
        cam_data.lens = 50
        dist = radius / math.sin(0.85 * math.atan(cam_data.sensor_width / (2 * cam_data.lens)))
        cam_data.clip_start = max(0.001, (dist - radius * 1.5) * 0.5)
        cam_data.clip_end = dist + radius * 4
        folder = os.path.join(_views_dir(), "parts")
        os.makedirs(folder, exist_ok=True)
        for i, (az, el, label) in enumerate([
                (-40, 30, "from the front-left, above"), (140, 30, "from the back-right, above")]):
            _place_and_aim(cam, center + _dir_vector(az, el) * dist, center)
            path = os.path.join(folder, f"{_safe_name(top.name)}"
                                        f"{'_in_' + _safe_name(only) if only else ''}"
                                        f"{'_which' if which else ''}_{i + 1}.png")
            tmp.render.filepath = path
            with _override():
                bpy.ops.render.render(write_still=True, scene=tmp.name)
            with open(path, "rb") as f:
                out.append({"label": (f"The object {label}" if not only else
                                      f"ONE piece of the object, shown alone, {label}") +
                                     "; each candidate part is painted one "
                                     "flat colour, everything else is light grey",
                            "path": path, "b64": base64.b64encode(f.read()).decode("ascii")})
    finally:
        for ob in made_o:
            bpy.data.objects.remove(ob, do_unlink=True)
        for m in made_m:
            bpy.data.meshes.remove(m)
        if cam_data is not None:
            bpy.data.cameras.remove(cam_data)
        bpy.data.scenes.remove(tmp)
        if world is not None:
            bpy.data.worlds.remove(world)
    return out


def resolve_part(cfg, request, step, words, cands, usage, images=None, inside="", among=""):
    """Jev decides which candidate(s) the user's words mean ('the bottle cap', 'the legs').
    With pictures, each candidate is named by its marking colour. One choice question plus a
    yes/no per candidate, so plural words can select several parts. Returns
    (region ids — [] means the whole object; confidence; top options; 'pictures'/'text';
    unsure: bool).

    inside=<description of a piece>: the candidates are the parts that piece is made of, and
    the question becomes 'all of this piece, or only some of it?' ([] = all of it).
    among=<description of a group of matching parts>: the candidates are those parts one by
    one, and the question becomes 'all of them, or which?' ([] = all of them)."""
    keyed = {f"p{i + 1}": c for i, c in enumerate(cands)}

    def build(with_pics):
        name = (lambda c: f"the {c['color'].upper()} part") if with_pics else \
            (lambda c: "this part")
        crit = {k: (f"{name(c)} in the pictures: " if with_pics else "") + c["desc"]
                for k, c in keyed.items()}
        if among:
            crit["whole"] = ("All of them: the words mean every one of these matching parts, "
                             "or you can't tell which of them they mean.")
            ask = (f"The words '{words}' were matched to {among}. Do the words mean ALL of "
                   "them, or only one or some of them — and then which? Choose single ones "
                   "only if the words say where (front, back, left, right, top, bottom, first, "
                   "last…) and that fits them and not the others. Judge by ")
        elif inside:
            crit["whole"] = ("All of this piece: the words mean the whole piece, or you can't "
                             "tell that they mean only some of its parts.")
            ask = (f"The words '{words}' were matched to one piece of the object. That piece is "
                   "made of several parts. Do the words mean ALL of the piece, or only some of "
                   "its parts — and then which? Choose a part only if the words clearly mean "
                   "it and not the rest of the piece. Judge by ")
        else:
            crit["whole"] = "The whole object: the words mean all of it, not one part."
            ask = f"Which part of the object do the words '{words}' mean? Judge by "
        qs = [("part", {"type": "choice", "criteria": crit, "instructions":
                        ask + ("the pictures (each candidate has its own colour) and "
                               if with_pics else "") + "where each part is, its shape and "
                                                      "size."})]
        for k, c in keyed.items():
            qs.append((f"in_{k}", {"type": "noul", "instructions":
                                   f"Is {name(c) if with_pics else k} ({c['desc'][:90]}) one of "
                                   f"the things the user calls '{words}'?"}))
        head = (f"User request: {request}\nThis step: {step}\nThe words to match: '{words}'\n"
                + (f"What they were matched to: {among}\nThose parts, one by one:\n" if among
                   else f"The piece they were matched to: {inside}\nIts parts:\n" if inside
                   else "Candidate parts:\n") + "\n".join(f"{k}: {crit[k]}" for k in keyed))
        state = head
        if with_pics:
            state = [head + "\nTwo pictures follow."]
            for v in images:
                state += [v["label"], {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + v["b64"]}}]
        return state, qs

    with_pics = bool(images)
    answers = {}
    while True:
        state, qs = build(with_pics)
        try:
            for i in range(0, len(qs), 8):
                answers.update(jev_ask(cfg, state, dict(qs[i:i + 8]), usage))
            break
        except ServiceError as e:
            if not with_pics or getattr(e, "code", None) not in (400, 413, 415, 422):
                raise
            with_pics, answers = False, {}  # Jev refused the pictures: decide from the text
    choice, conf, top = _choice_result(answers.get("part", {}))
    noul = {k: float(answers.get(f"in_{k}", {}).get("noul", 0)) for k in keyed}
    ids, conf, unsure = _part_decision(choice, conf, noul, keyed)
    named = [(("+".join(keyed[k]["ids"]) if k in keyed else k), p) for k, p in top]
    if isinstance(usage.get("_part_maybe"), list) and ids:
        # what Jev was undecided about and V12 left out: shown with the plan, so a person
        # approving the step sees what else the words might mean (of the question that
        # settled the answer; a later 'all of it' leaves it standing)
        usage["_part_maybe"][:] = [
            (c, noul[k]) for k, c in sorted(keyed.items(), key=lambda kc: -noul[kc[0]])
            if 0.3 < noul[k] < 0.7 and not set(c["ids"]) & set(ids)]
    if isinstance(usage.get("_part_log"), list):  # the Part benchmark keeps Jev's raw answers
        usage["_part_log"].append({
            "question": "which of the matching parts" if among else
                        "all of the piece or part of it" if inside else "which part",
            "from": "pictures" if with_pics else "text",
            "choice": keyed[choice]["color"] if choice in keyed else choice,
            "choice_p": round(float(dict(top).get(choice, conf)), 3),
            "yes_no": {c["color"]: round(noul[k], 2) for k, c in keyed.items()},
            "decided": sorted(c["color"] for c in keyed.values() if set(c["ids"]) & set(ids))
                       or ["all"]})
    return ids, conf, named, ("pictures" if with_pics else "text"), unsure


def _part_decision(choice, conf, noul, keyed):
    """Jev's answers -> (region ids, confidence, unsure). [] = all of it.

    The choice question can name only ONE candidate. So when the words mean two of four
    ('the front wheels') or two kinds of pane ('the windows'), nothing it can choose is right
    and it falls back on 'all' — measured on the Part benchmark (0.18.0): both such questions
    came back 'all', at 91% and 98% confidence. The yes/no asked about every candidate CAN
    say 'these two, not those', so when it does so clearly, it decides."""
    member = [k for k in keyed if noul[k] >= 0.5]
    unsure = any(0.3 < v < 0.7 for v in noul.values())
    clear = all(v >= 0.7 or v <= 0.3 for v in noul.values())
    some = 0 < len(member) < len(keyed)
    if choice == "whole" and some and clear and len(member) >= 2:
        return ([i for k in member for i in keyed[k]["ids"]],
                min(max(v, 1 - v) for v in noul.values()), False)
    if choice == "whole" or (len(keyed) > 1 and len(member) == len(keyed)):
        # 'all', though the yes/no singles out one: they disagree, so a person should look
        return [], conf, unsure or (choice == "whole" and some and clear)
    if len(member) >= 2 and choice in member:
        # The part Jev chose, plus every other part its yes/no is CLEAR about. A second part
        # at 50-70% is a maybe, not a yes: on the Part benchmark (0.18.1, real Jev) the eight
        # parts that were added wrongly had scored 0.50-0.74, the second parts that belonged
        # 0.73-0.98 ('the head' came back as head + torso on a 0.54).
        keep = [k for k in member if k == choice or noul[k] >= 0.7]
        return [i for k in keep for i in keyed[k]["ids"]], conf, unsure
    if choice in keyed:
        return list(keyed[choice]["ids"]), conf, unsure or bool(member and choice not in member)
    return [], conf, unsure


def _whole_again(ids, cands):
    """If every part that was opened up from one mesh (see _open_up) was chosen, the answer is
    that mesh: all of it, also the faces too small to have been offered."""
    out = list(ids)
    parents = {}
    for c in cands:
        for i, parent in (c.get("of") or {}).items():
            parents.setdefault(parent, []).append(i)
    for parent, kids in parents.items():
        if all(i in out for i in kids):
            out = [i for i in out if i not in kids] + [parent]
    return out


MAX_PART_DEPTH = 3  # how many times a choice may be narrowed (looked into / singled out)


def _all_members(cands):
    return bool(cands) and all(c.get("member") for c in cands)


def resolve_part_deep(cfg, request, step, words, cands, usage, images, sub, marks,
                      report=None):
    """resolve_part, then narrow the choice while there is reason to:
    - look INSIDE the chosen part while it is made of several things (a mesh holding the
      windows and the tyres; a table whose top and legs are one surface);
    - single out ONE OR SOME of several matching parts, if the words say which ('the
      front-left leg', 'the top shelf', 'the rear wheels') — only asked when they do.

    sub(region id) -> the candidates inside that region ([] = it is one thing);
    marks(candidates, region id) -> their pictures ('' = of the whole object). Both may run
    on Blender's main thread. Returns resolve_part's tuple plus a trail:
    [(the candidate that was narrowed, the candidates chosen from it)]."""
    hint = bool(MEMBER_HINT.search(words or ""))
    if _all_members(cands):
        if not hint:  # nothing but matching parts, and no word says which: all of them
            return [], 1.0, [], "text", False, []
        ids, conf, top3, how, unsure = resolve_part(
            cfg, request, step, words, cands, usage, images,
            among=f"the object, which is {len(cands)} matching parts")
    else:
        ids, conf, top3, how, unsure = resolve_part(cfg, request, step, words, cands, usage,
                                                    images)
    ids = _whole_again(ids, cands)
    trail = []
    level, scope = cands, ""
    for _ in range(MAX_PART_DEPTH):
        chosen = next((c for c in level if c["ids"] == ids), None) if ids else None
        if chosen is None:
            break  # the whole object, or several different parts: nothing single to narrow
        if len(ids) >= 2:
            if not chosen.get("members") or not hint:
                break
            inner, where = chosen["members"], scope
            kw = {"among": chosen["desc"].split("; currently")[0]}
            say = f"Jev: all {len(ids)} of them, or which one is '{words}'…"
        else:
            if not chosen.get("inner"):
                break
            inner, where = sub(ids[0]), ids[0]
            if not inner or (_all_members(inner) and not hint):
                break
            kw = {"inside": chosen["desc"].split("; currently")[0]}
            say = f"Jev: is '{words}' all of that piece or only part of it…"
        if report:
            report(say)
        got, c2, _, how2, unsure2 = resolve_part(cfg, request, step, words, inner, usage,
                                                 marks(inner, where), **kw)
        if not got or set(got) == set(ids):
            # 'all of it' is an answer too: if Jev wasn't sure of it, the match isn't sure
            conf, unsure = min(conf, c2), unsure or unsure2
            break
        trail.append((chosen, [c for c in inner if set(c["ids"]) & set(got)]))
        ids, conf, unsure, level, scope = got, min(conf, c2), unsure or unsure2, inner, where
        how = how if how == how2 else "pictures and text"
    return ids, conf, top3, how, unsure, trail


def _region_string(ids):
    return "" if not ids else ids[0] if len(ids) == 1 else json.dumps(ids)


def _region_ids(region):
    region = (region or "").strip()
    if not region:
        return []
    if region.startswith("["):
        try:
            return [str(x) for x in json.loads(region)]
        except ValueError:
            return []
    return [region]


def _marks_for(cfg, top_name, cands, cache=None, only=""):
    """Pictures of the candidates (rendered on the main thread), or [] if pictures are off or
    can't be made — then Jev decides from the text alone."""
    if not cfg.get("part_views", True):
        return []
    key = (top_name, only, tuple(tuple(c["ids"]) for c in cands))
    if cache is not None and key in cache:
        return cache[key]
    res = int(min(640, max(320, cfg.get("view_res", 768))))

    def render():
        top = bpy.data.objects.get(top_name)
        if top is None:
            return []
        return render_part_marks(top, cands, res, only=only) if only else \
            render_part_marks(top, cands, res)
    try:
        views = _call_on_main(render)
    except Exception as e:
        log(f"PART PICTURES failed: {e}")
        views = []
    if cache is not None:
        cache[key] = views
    return views


def _region_for(obj, a):
    """The region a texturing step targets: decided while planning, or (if the object only
    appeared during this run) asked of Jev now, with pictures."""
    region = (a.get("region") or "").strip()
    words = (a.get("part") or "").strip()
    if region or not words:
        return region
    top = _top_level(obj)
    cands = _part_candidates(top)
    if not cands:
        return ""
    cfg = cfg_from_prefs()
    u = {"jev_calls": 0, "jev_tokens": 0}
    try:
        ids, *_ = resolve_part_deep(
            cfg, words, "", words, cands, u, _marks_for(cfg, top.name, cands),
            sub=lambda rid: _part_candidates(top, rid),
            marks=lambda cs, rid: _marks_for(cfg, top.name, cs, only=rid))
    except ServiceError as e:
        raise ToolError(f"Couldn't ask Jev which part is '{words}' ({e})")
    return _region_string(ids)


def _region_objects(obj, region):
    if region:
        objs = [bpy.data.objects.get(r.partition("#")[0]) for r in _region_ids(region)]
        return list(dict.fromkeys(o for o in objs if o is not None))
    return [obj] if obj.type == 'MESH' else [
        o for o in obj.children_recursive if o.type == 'MESH' and not o.get("v12_base_piece")]


def _part_label(obj, region, a):
    """A readable base name for a new material: 'Chair legs', 'node-0 piece1', 'Lamp'."""
    words = (a.get("part") or "").strip()
    if words:
        return f"{obj.name} {words}"[:50]
    ids = _region_ids(region)
    return (ids[0].replace("#", " ") if ids else obj.name)[:50]


ORIG_KEY, ORIG_ATTR = "v12_orig_mats", "v12_orig_slot"


def _region_face_map(obj, region):
    """{mesh object: its face indices, or None for all of it} for a region string
    ('' = the whole of obj). The one place where part ids become geometry."""
    ids = _region_ids(region)
    out = {}
    if not ids:
        for o in _region_objects(obj, ""):
            out[o] = None
        return out
    for rid in ids:
        o, rest = _split_region(rid)
        if o is None:
            raise ToolError(f"The part '{rid.partition('#')[0]}' isn't in the scene any more; "
                            "plan it again")
        faces = _faces_of(o, rest)
        if faces is None:
            out[o] = None
        elif o not in out:
            out[o] = list(faces)
        elif out[o] is not None:
            out[o] = out[o] + list(faces)
    return out


# --- which surfaces of a part: 'the top', 'the outside', 'the lower half' -------------------
AREAS = {
    "all": "The whole part. The usual case: the step names no particular side or area OF the "
           "part. Words that only name the part itself ('the table top', 'the back panel', "
           "'the front wheels', 'the upper shelf') mean all of that part.",
    "outside": "Only its outside: the surfaces seen from around it, not its inside ('the "
               "outside of the box', 'the exterior').",
    "inside": "Only its inside or hidden surfaces ('the inside of the bowl', 'the interior').",
    "top": "Only the surfaces facing up ('the top of the table', 'the upper face').",
    "bottom": "Only the surfaces facing down ('the underside', 'the bottom of the shelf').",
    "sides": "Only the upright surfaces all around, not the top or bottom ('the sides').",
    "front": "Only the surfaces facing the front.",
    "back": "Only the surfaces facing the back.",
    "left": "Only the surfaces facing left.",
    "right": "Only the surfaces facing right.",
    "upper_half": "Only the upper half of the part, by height.",
    "lower_half": "Only the lower half of the part, by height.",
}
AREA_WORDS = {"outside": "outside", "inside": "inside", "top": "top (faces looking up)",
              "bottom": "underside (faces looking down)", "sides": "sides", "front": "front",
              "back": "back", "left": "left side", "right": "right side",
              "upper_half": "upper half", "lower_half": "lower half"}
AREA_HINT = re.compile(r"\b(top|bottom|under(side|neath)?|sides?|front|back|rear|left|right|"
                       r"inside|inner|interior|outside|outer|exterior|upper|lower|half|facing|"
                       r"faces?)\b", re.IGNORECASE)


def _object_directions(top):
    """(front, left, up) in world space: a vehicle rig knows its front; otherwise V12's
    convention (front = -Y, left = -X, up = +Z), the one the scene facts state."""
    up = Vector((0, 0, 1))
    front = Vector((0, -1, 0))
    if top.type == 'ARMATURE' and top.get("v12_rig"):
        try:
            _, fwd = _rig_info(top)
            f = top.matrix_world.to_3x3() @ fwd
            f.z = 0
            if f.length > 1e-6:
                front = f.normalized()
        except Exception:
            pass
    return front, front.cross(up).normalized(), up


def _area_faces(obj, fmap, area):
    """Narrow {mesh: faces} to one area of the part (see AREAS). Returns (fmap, words)."""
    try:
        top = _vehicle_rig(obj)
    except ToolError:
        top = _top_level(obj)
    front, left, up = _object_directions(top)
    axes = Matrix((left * -1, front * -1, up)).transposed()  # columns: side, length, up
    survey = _skin_survey(_part_meshes(top), axes)
    zs = []
    for o, faces in fmap.items():
        mw, me = o.matrix_world, o.data
        zs += [(mw @ me.polygons[f].center).z
               for f in (range(len(me.polygons)) if faces is None else faces)]
    mid = (min(zs) + max(zs)) / 2 if zs else 0.0
    facing = {"front": (front, SKIN_END), "back": (-front, SKIN_END),
              "left": (left, SKIN_SIDE), "right": (-left, SKIN_SIDE)}
    out, n_kept = {}, 0
    for o, faces in fmap.items():
        me, mw = o.data, o.matrix_world
        nm = mw.to_3x3().inverted_safe().transposed()
        flags = survey[o.name]["flags"] if survey and o.name in survey and \
            len(survey[o.name]["flags"]) == len(me.polygons) else None
        sign = _out_sign(o)
        shut = _inside_faces(_part_meshes(top), o, faces) if area in ("outside", "inside") \
            else None
        if area in ("outside", "inside") and shut is None:
            raise ToolError("The model is too large to tell its inside from its outside")
        keep = []
        for f in (range(len(me.polygons)) if faces is None else faces):
            p = me.polygons[f]
            fl = flags[f] if flags is not None else 15
            if area in ("outside", "inside"):
                ok = (f in shut) == (area == "inside")
            elif area in ("upper_half", "lower_half"):
                ok = ((mw @ p.center).z >= mid) == (area == "upper_half")
            else:
                n = nm @ p.normal * sign
                if n.length_squared > 1e-20:
                    n.normalize()
                if area == "top":
                    ok = n.dot(up) > 0.5 and fl & SKIN_TOP
                elif area == "bottom":
                    ok = n.dot(up) < -0.5 and fl & SKIN_UNDER
                elif area == "sides":
                    ok = abs(n.dot(up)) <= 0.5 and fl & (SKIN_END | SKIN_SIDE)
                else:
                    d, bit = facing[area]
                    ok = n.dot(d) > 0.5 and fl & bit
            if ok:
                keep.append(f)
        if keep:
            out[o] = keep
            n_kept += len(keep)
    if not out:
        raise ToolError(f"No surface of that part is its {AREA_WORDS[area]}"
                        + ("" if survey else " (the model is too large to tell inside from "
                                             "outside)"))
    return out, f", only its {AREA_WORDS[area]} ({n_kept:,} face{'s' * (n_kept != 1)})"


def _region_words(rid, before=None):
    """How a step's result names one region: 'piece 2 of X', 'section 1 of piece 3 of X'."""
    name, _, rest = rid.partition("#")
    if not rest:
        return f"'{name}'"
    words = []
    for step in reversed(rest.split(".")):
        kind = step.rstrip("0123456789")
        k = int(step[len(kind):])
        if kind == "slot":
            words.append("the part" if len(rest.split(".")) == 1 else f"material {k + 1}")
        elif kind == "group":
            o = bpy.data.objects.get(name)
            g = o.vertex_groups[k].name if o is not None and k < len(o.vertex_groups) else k
            words.append(f"the faces of vertex group '{g}'")
        else:
            words.append(f"{'piece' if kind == 'piece' else 'section'} {k + 1}")
    out = " of ".join(words) + f" of '{name}'"
    if rest.startswith("slot") and "." not in rest:
        out += f" that was {before.name if before else 'unpainted'}"
    return out
