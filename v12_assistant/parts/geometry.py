"""Mesh facts that are slow to compute and cached per mesh: which vertices
sit at the same spot, and whether a mesh's normals point outward.
"""

from mathutils import Vector


# --- inside a mesh: slots, loose pieces, crease parts ----------------------------------------
# A part of a model is a set of faces of one mesh. V12 finds such sets with three rules that
# need no knowledge of what the model is, each applied inside the result of the one before:
#   slotN    the faces that had material slot N (as the model came, before V12 changed it)
#   pieceK   the K-th disconnected piece (points at the same spot count as joined)
#   segK     the K-th part of a connected surface, cut where it folds INWARD: a handle meets
#            a cup, a leg meets a table top and a neck meets a bottle's shoulder along concave
#            creases, while the convex corners of a box don't split it
# A region id is the mesh object's name, then '#', then such steps joined by dots:
# 'Body', 'Body#slot1', 'Body#piece3', 'Body#slot1.piece0', 'Body#piece2.seg1'.
_GEO_CACHE = {}


def _mesh_fp(me):
    n = len(me.vertices)
    ends = (*me.vertices[0].co, *me.vertices[n - 1].co) if n else ()
    return (me.as_pointer(), n, len(me.polygons), tuple(round(x, 6) for x in ends))


def _geo_cached(me, key, make):
    k = (_mesh_fp(me), key)
    if k not in _GEO_CACHE:
        if len(_GEO_CACHE) > 256:
            _GEO_CACHE.clear()
        _GEO_CACHE[k] = make()
    return _GEO_CACHE[k]


def _weld_ids(me):
    """For every vertex, the number of the spot it sits at: vertices at the same place share
    one (exported models split them at hard edges and UV seams). Tolerance follows the size."""
    def make():
        lo = [min((v.co[i] for v in me.vertices), default=0.0) for i in range(3)]
        hi = [max((v.co[i] for v in me.vertices), default=0.0) for i in range(3)]
        tol = max(1e-7, 1e-5 * max(hi[i] - lo[i] for i in range(3)))
        spots, out = {}, []
        for v in me.vertices:
            k = (round(v.co.x / tol), round(v.co.y / tol), round(v.co.z / tol))
            out.append(spots.setdefault(k, len(spots)))
        return out
    return _geo_cached(me, "weld", make)


def _out_sign(o):
    """+1 if the mesh's normals point outward on the whole, -1 if the model came inside-out."""
    me = o.data

    def make():
        tot = sum(p.area for p in me.polygons) or 1.0
        mid = sum((p.center * p.area for p in me.polygons), Vector()) / tot
        return 1.0 if sum((p.center - mid).dot(p.normal) * p.area
                          for p in me.polygons) >= 0 else -1.0
    return _geo_cached(me, "outsign", make)
