"""Which faces are the outside of an object: rays from every face decide what
can be seen from outside. Stripes go only there, and part descriptions say
what is outer surface and what is hidden.
"""

import atexit
import math

from mathutils import Matrix, Vector

from .geometry import _out_sign, _weld_ids


# --- which faces are the outside of an object ----------------------------------------------
# A model-agnostic fact about any object made of meshes: each face either can be seen from
# outside (from above, from an end or from a side) or is hidden underneath / inside. It is
# worked out by casting rays against all the object's own meshes, so it needs no names, no
# UVs and no guessing: the outer shell of a car, the lid of a box and the shade of a lamp all
# come out as 'outside', a chassis, an engine bay and an interior as 'hidden'.
OUTSIDE_ATTR = "v12_outside"          # face attribute written for the stripes' mask
SKIN_TOP, SKIN_END, SKIN_SIDE, SKIN_UNDER = 1, 2, 4, 8
SKIN_SEEN = SKIN_TOP | SKIN_END | SKIN_SIDE   # what counts as 'outside' for stripes and words
SKIN_MAX_FACES = 400_000
_SKIN_CACHE = {}


_BVH_CACHE = {}


def _object_bvh(meshes):
    """(ray-casting tree of these meshes in world space, a tiny offset, their bounding size),
    cached while nothing moves or changes."""
    from mathutils.bvhtree import BVHTree
    key = tuple((o.name, o.data.as_pointer(), len(o.data.polygons), len(o.data.vertices),
                 tuple(round(v, 4) for row in o.matrix_world for v in row)) for o in meshes)
    if key not in _BVH_CACHE:
        verts, polys = [], []
        for o in meshes:
            mw, base = o.matrix_world, len(verts)
            verts.extend(mw @ v.co for v in o.data.vertices)
            polys.extend([base + i for i in p.vertices] for p in o.data.polygons)
        lo = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
        hi = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
        if len(_BVH_CACHE) > 4:
            _BVH_CACHE.clear()
        _BVH_CACHE[key] = (BVHTree.FromPolygons(verts, polys), max(1e-5, 2e-4 * (hi - lo).length),
                           (hi - lo).length)
    return (key, *_BVH_CACHE[key])


def _hemisphere():
    """13 directions spread over a hemisphere around +Z (one straight out, the rest tilted)."""
    out = [(0.0, 0.0, 1.0)]
    for el, n, turn in ((58.0, 6, 0.0), (22.0, 6, 0.5)):
        e = math.radians(el)
        for i in range(n):
            az = 2 * math.pi * (i + turn) / n
            out.append((math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)))
    return out


_HEMI = _hemisphere()
_ENCLOSED_CACHE = {}


def _enclosed(meshes, o, faces=None):
    """{face index: how shut-in the face is, 0-1}: the share of the directions in front of it
    that run into the object itself. The inside of a bowl, a box or a cabin scores high
    (most ways out are blocked by its own walls); an outer surface scores near 0. This is what
    'the inside' and 'the outside' of a part mean, also for an open container whose inside
    can be seen from above. None if there's too much geometry."""
    meshes = [x for x in meshes if x.type == 'MESH' and len(x.data.polygons)]
    if o not in meshes or sum(len(x.data.polygons) for x in meshes) > SKIN_MAX_FACES:
        return None
    key, bvh, eps, _ = _object_bvh(meshes)
    ck = (key, o.name, None if faces is None else (hash(tuple(faces)), len(faces)))
    if ck in _ENCLOSED_CACHE:
        return _ENCLOSED_CACHE[ck]
    me, mw = o.data, o.matrix_world
    nm = mw.to_3x3().inverted_safe().transposed()
    fs = range(len(me.polygons)) if faces is None else faces
    # Which way is 'out'? Some exported meshes have every normal pointing inward.
    sign = _out_sign(o)
    out = {}
    for f in fs:
        p = me.polygons[f]
        n = nm @ p.normal * sign
        if n.length_squared < 1e-20:
            out[f] = 0.0
            continue
        n.normalize()
        t = n.orthogonal().normalized()
        b = n.cross(t)
        start = mw @ p.center + n * eps
        hit = sum(1 for x, y, z in _HEMI
                  if bvh.ray_cast(start, t * x + b * y + n * z)[0] is not None)
        out[f] = hit / len(_HEMI)
    if len(_ENCLOSED_CACHE) > 8:
        _ENCLOSED_CACHE.clear()
    _ENCLOSED_CACHE[ck] = out
    return out


def _inside_faces(meshes, o, faces=None):
    """The faces of o (or of these faces of it) that are its INSIDE: every face that is clearly
    shut in, plus the surface that continues from those and is still partly shut in. The
    spreading matters at an opening: the inner wall of a bowl just under its rim sees half
    the sky, yet it is one surface with the rest of the inside. None if too much geometry."""
    shut = _enclosed(meshes, o, faces)
    if shut is None:
        return None
    me = o.data
    weld = _weld_ids(me)
    fs = list(shut)
    inside = {f for f in fs if shut[f] >= 0.5}
    if not inside:
        return set()
    by_edge = {}
    for f in fs:
        if shut[f] < 0.15:
            continue
        vs = me.polygons[f].vertices
        for i in range(len(vs)):
            a, b = weld[vs[i]], weld[vs[i - 1]]
            by_edge.setdefault((a, b) if a < b else (b, a), []).append(f)
    near = {}
    for users in by_edge.values():
        for f in users:
            near.setdefault(f, set()).update(x for x in users if x != f)
    todo = list(inside)
    while todo:
        f = todo.pop()
        for g in near.get(f, ()):
            if g not in inside:
                inside.add(g)
                todo.append(g)
    return inside


def _skin_survey(meshes, axes=None):
    """{mesh name: {'flags': [...], 'area': [...], 'center': [...]}} per face, in world space.
    flags: SKIN_TOP = nothing above it, SKIN_END / SKIN_SIDE = nothing in front or behind /
    beside it (along the axes' length / width), SKIN_UNDER = nothing below it. No SKIN_SEEN
    bit = underneath or inside. `axes` is a 3x3
    whose columns are the object's side, length and up directions (default: world X, Y, Z).
    None if there's too much geometry to survey quickly."""
    meshes = [o for o in meshes if o.type == 'MESH' and len(o.data.polygons)]
    if not meshes or sum(len(o.data.polygons) for o in meshes) > SKIN_MAX_FACES:
        return None
    axes = axes or Matrix.Identity(3)
    side, along, up = (axes.col[i].normalized() for i in range(3))
    key = (tuple((o.name, o.data.as_pointer(), len(o.data.polygons), len(o.data.vertices),
                  tuple(round(v, 4) for row in o.matrix_world for v in row)) for o in meshes),
           tuple(round(v, 3) for v in (*side, *along, *up)))
    if key in _SKIN_CACHE:
        return _SKIN_CACHE[key]
    _, bvh, eps, diag = _object_bvh(meshes)
    big = (0.03 * diag) ** 2  # faces this large are probed at several points
    probes = ((SKIN_TOP, up), (SKIN_END, along), (SKIN_END, -along),
              (SKIN_SIDE, side), (SKIN_SIDE, -side), (SKIN_UNDER, -up))
    out = {}
    for o in meshes:
        mw = o.matrix_world
        nm = mw.to_3x3().inverted_safe().transposed()
        sx, sy, sz = mw.to_scale()
        k = abs(sx * sy * sz) ** (2 / 3)
        me = o.data
        flags, areas, centers = [], [], []
        for p in me.polygons:
            c = mw @ p.center
            n = nm @ p.normal
            if n.length_squared > 1e-20:
                n.normalize()
            area = p.area * k
            spots = None
            f = 0
            for bit, d in probes:
                if f & bit:
                    continue
                facing = n.dot(d)
                if abs(facing) < 0.15:      # edge-on to this direction: can't be seen from it
                    continue
                # Start just off the face on the side that looks along d (whichever way its
                # normal happens to point: exported models often have flipped normals).
                off = (n if facing > 0 else -n) * eps
                if bvh.ray_cast(c + off, d)[0] is None:
                    f |= bit
                elif area > big:
                    # A big face (a low-poly hood with the cabin sitting on its middle) can
                    # be covered at its centre and open elsewhere: try towards its corners
                    # and edges too. Seen from anywhere = outside.
                    if spots is None:
                        vs = [mw @ me.vertices[i].co for i in p.vertices]
                        spots = [c + (v - c) * 0.7 for v in vs] + \
                                [c + ((vs[i] + vs[i - 1]) / 2 - c) * 0.7 for i in range(len(vs))]
                    if any(bvh.ray_cast(q + off, d)[0] is None for q in spots):
                        f |= bit
            flags.append(f)
            areas.append(area)
            centers.append(c)
        out[o.name] = {"flags": flags, "area": areas, "center": centers}
    if len(_SKIN_CACHE) > 6:
        _SKIN_CACHE.clear()
    _SKIN_CACHE[key] = out
    return out


def _skin_words(share, top_cover=0.0):
    """Plain words for how much of a part is outer skin (for Jev, the planner and the checks)."""
    words = (f"outer surface ({share:.0%} of it can be seen from outside)" if share >= 0.6 else
             f"partly hidden ({share:.0%} of it can be seen from outside)" if share >= 0.2 else
             f"hidden inside or underneath ({share:.0%} of it can be seen from outside)")
    if top_cover >= 0.2:
        words += f", {top_cover:.0%} of what you see from above"
    return words


def _skin_total_top(survey):
    return sum(a for d in survey.values() for f, a in zip(d["flags"], d["area"])
               if f & SKIN_TOP)


def _skin_shares(survey, faces_by_mesh=None, total_top=None):
    """(share of the area that is outside, its top-visible area) for whole meshes or for the
    given {mesh name: face indices}; plus the whole object's top-visible area."""
    if total_top is None:
        total_top = _skin_total_top(survey)
    out = {}
    for name, d in survey.items():
        idx = range(len(d["flags"])) if faces_by_mesh is None else faces_by_mesh.get(name)
        if idx is None:
            continue
        area = sum(d["area"][i] for i in idx)
        seen = sum(d["area"][i] for i in idx if d["flags"][i] & SKIN_SEEN)
        top = sum(d["area"][i] for i in idx if d["flags"][i] & SKIN_TOP)
        out[name] = (seen / area if area > 1e-12 else 0.0,
                     top / total_top if total_top > 1e-12 else 0.0)
    return out


# Cached BVH trees hold memory that Blender counts. Release them when Python shuts down,
# before Blender checks for unfreed memory (seen when V12 runs as a library, as in the
# tests: 9 blocks reported at exit).
atexit.register(_BVH_CACHE.clear)
