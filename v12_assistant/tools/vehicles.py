"""Vehicle rigs and their animation: rig_vehicle finds the wheels and builds
the rig; animate_steering, animate_drive and reset_object work on it
through two hand-editable curves on the Root bone.
"""

import json
import math

import bpy
from mathutils import Vector

from ..core.errors import ToolError
from ..core.params import P_bool, P_choice, P_int, P_num, P_obj
from ..core.blender import (
    _collection, ensure_object_mode, _override, _rig_info, _scene, _select_only, _vehicle_rig,
    _view_layer,
)
from ..core.registry import tool
from ..core.units import _scene_unit
from ..core.describe import _alive, _renders
from .library import _split_base_pieces


RIG_VERT_LIMIT = 1_500_000


def _mesh_pieces(obj):
    """Connected pieces of a mesh in world space: (vertex index array, lo, hi) per piece."""
    import numpy as np
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return [], None
    co = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    world = co.reshape(n, 3) @ m[:3, :3].T + m[:3, 3]
    ed = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", ed)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in ed.reshape(-1, 2).tolist():
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    labels = np.fromiter((find(i) for i in range(n)), dtype=np.int64, count=n)
    uniq, inv = np.unique(labels, return_inverse=True)
    lo = np.full((len(uniq), 3), np.inf)
    hi = np.full((len(uniq), 3), -np.inf)
    np.minimum.at(lo, inv, world)
    np.maximum.at(hi, inv, world)
    order = np.argsort(inv, kind="stable")
    splits = np.cumsum(np.bincount(inv))[:-1]
    groups = np.split(order, splits)
    return [(g, Vector(lo[i]), Vector(hi[i])) for i, g in enumerate(groups)], world


@tool("rig_vehicle", "rigging", "vehicle",
      "Rig a model that has wheels: finds the wheels (separate parts or inside one mesh), "
      "adds an armature so each wheel spins on its axle, the front wheels steer and the body "
      "moves as one, then tests that every wheel turns around its own center.",
      params={
          "object": P_obj("the vehicle (its top object or its main mesh)"),
          "steering": P_bool("add steering bones for the front wheels", True),
          "front": P_choice("which end of the vehicle is the front", {
              "auto": "The usual convention: the front points to -Y (or -X if the vehicle is "
                      "long along X), like Blender's Front view.",
              "flip": "The front points the other way (+Y, or +X).",
          }, "auto"),
      })
def t_rig_vehicle(a, st):
    import numpy as np
    obj = a["object"]
    ensure_object_mode()
    if any(c.type == 'ARMATURE' for c in [obj, *obj.children_recursive]) or \
            (obj.parent is not None and obj.parent.type == 'ARMATURE'):
        raise ToolError(f"'{obj.name}' is already rigged")
    meshes = [o for o in [obj, *obj.children_recursive] if o.type == 'MESH' and _renders(o)]
    if not meshes:
        raise ToolError(f"'{obj.name}' has no visible mesh to rig")
    if sum(len(o.data.vertices) for o in meshes) > RIG_VERT_LIMIT:
        raise ToolError(f"'{obj.name}' has over {RIG_VERT_LIMIT:,} vertices; too heavy to "
                        "analyse here")
    _view_layer().update()
    parts, bases = _split_base_pieces(meshes)
    pieces = []  # (object, vertex indices, lo, hi)
    worlds = {}
    for o in parts:
        found, world = _mesh_pieces(o)
        worlds[o] = world
        pieces += [(o, idx, lo, hi) for idx, lo, hi in found]
    lo = Vector((min(p[2].x for p in pieces), min(p[2].y for p in pieces),
                 min(p[2].z for p in pieces)))
    hi = Vector((max(p[3].x for p in pieces), max(p[3].y for p in pieces),
                 max(p[3].z for p in pieces)))
    span, center = hi - lo, (lo + hi) / 2
    L = 0 if span.x > span.y else 1  # long axis
    W = 1 - L
    # 1) round pieces (in side view) in the lower half -> grouped per wheel
    cands = []
    for o, idx, plo, phi in pieces:
        sz = phi - plo
        d = max(sz[L], sz.z)
        if d >= 0.06 * span[L] and abs(sz[L] - sz.z) <= 0.15 * d and \
                (plo.z + phi.z) / 2 <= lo.z + 0.5 * span.z and sz[W] <= 0.5 * span[W]:
            cands.append(((plo + phi) / 2, d, plo, phi))
    cands.sort(key=lambda c: -c[1])
    wheels = []
    for c, d, plo, phi in cands:
        for w in wheels:
            m = max(d, w["d"])
            if abs(c[L] - w["c"][L]) <= 0.25 * m and abs(c.z - w["c"].z) <= 0.25 * m and \
                    abs(c[W] - w["c"][W]) <= max(m, 0.15 * span[W]):
                w["wlo"], w["whi"] = min(w["wlo"], plo[W]), max(w["whi"], phi[W])
                w["n"] += 1
                break
        else:
            wheels.append({"c": c, "d": d, "wlo": plo[W], "whi": phi[W], "n": 1})
    if wheels:
        biggest = max(w["d"] for w in wheels)
        wheels = [w for w in wheels if w["d"] >= 0.6 * biggest]
    if len(wheels) < 2:
        raise ToolError(f"Couldn't find wheels on '{obj.name}' (looked for round pieces in the "
                        "lower half of the model)")
    for w in wheels:
        w["r"] = w["d"] / 2
        w["c"] = w["c"].copy()
        w["c"][W] = (w["wlo"] + w["whi"]) / 2
    # 2) every piece inside a wheel's cylinder belongs to that wheel; the rest is body
    labels = []
    for o, idx, plo, phi in pieces:
        c, sz = (plo + phi) / 2, phi - plo
        lab = "Body"
        for i, w in enumerate(wheels):
            if math.hypot(c[L] - w["c"][L], c.z - w["c"].z) <= w["r"] * 1.02 and \
                    w["wlo"] - 0.1 * w["d"] <= c[W] <= w["whi"] + 0.1 * w["d"] and \
                    max(sz[L], sz.z) <= 2.05 * w["r"]:
                lab = i
                break
        labels.append(lab)
    # 3) names: axles front to back, sides from the vehicle's own point of view
    fwd = Vector((0, 0, 0))
    fwd[L] = -1.0 if a["front"] == "auto" else 1.0
    up = Vector((0, 0, 1))
    right = fwd.cross(up)
    order = sorted(range(len(wheels)), key=lambda i: -(wheels[i]["c"] - center).dot(fwd))
    axles, last = [], None
    for i in order:
        along = (wheels[i]["c"] - center).dot(fwd)
        if last is None or abs(along - last) > 0.5 * wheels[i]["d"]:
            axles.append([])
            last = along
        axles[-1].append(i)
    names = {}
    for ai, axle in enumerate(axles):
        tag = "F" if ai == 0 else "B" if ai == len(axles) - 1 else f"M{ai}"
        for i in axle:
            side = "R" if (wheels[i]["c"] - center).dot(right) > 0 else "L"
            nm = f"Wheel.{tag}.{side}"
            k = 2
            while nm in names.values():
                nm, k = f"Wheel.{tag}{k}.{side}", k + 1
            names[i] = nm
    # 4) armature in world space
    arm_data = bpy.data.armatures.new(f"{obj.name} Rig")
    arm = bpy.data.objects.new(f"{obj.name} Rig", arm_data)
    (obj.users_collection[0] if obj.users_collection else _collection()).objects.link(arm)
    arm.show_in_front = True
    _select_only(arm)
    with _override(active=arm, selected=[arm]):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            eb = arm_data.edit_bones
            ground = Vector((center.x, center.y, lo.z))
            root = eb.new("Root")
            root.head, root.tail = ground, ground + fwd * 0.3 * span[L]
            body = eb.new("Body")
            body.head, body.tail = center, center + up * 0.3 * span.z
            body.parent = root
            for i, w in enumerate(wheels):
                nm = names[i]
                side = nm.rsplit(".", 1)[1]
                axle_dir = right if side == "R" else -right
                b = eb.new(nm)
                b.head = w["c"]
                b.tail = w["c"] + axle_dir * max(w["whi"] - w["wlo"], 0.5 * w["r"])
                b.roll = 0.0
                if a["steering"] and nm.startswith("Wheel.F."):
                    sb = eb.new("Steer." + nm.split(".", 1)[1])
                    sb.head, sb.tail = w["c"], w["c"] + up * w["r"]
                    sb.parent = root
                    b.parent = sb
                else:
                    b.parent = root
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
    _view_layer().update()
    # 5) attach: whole objects follow one bone; mixed meshes get vertex groups + modifier
    by_obj = {}
    for (o, idx, plo, phi), lab in zip(pieces, labels):
        by_obj.setdefault(o, []).append((idx, lab))
    bone_of = lambda lab: "Body" if lab == "Body" else names[lab]
    whole = mixed = 0
    for o, items in by_obj.items():
        labs = {lab for _, lab in items}
        if len(labs) == 1:
            mw = o.matrix_world.copy()
            o.parent, o.parent_type, o.parent_bone = arm, 'BONE', bone_of(labs.pop())
            o.matrix_world = mw
            whole += 1
            continue
        if o.data.users > 1:
            o.data = o.data.copy()
        groups = {}
        for idx, lab in items:
            groups.setdefault(bone_of(lab), []).append(idx)
        for gname, idx_list in groups.items():
            vg = o.vertex_groups.get(gname) or o.vertex_groups.new(name=gname)
            vg.add(np.concatenate(idx_list).tolist(), 1.0, 'REPLACE')
        mod = o.modifiers.new("V12 Rig", 'ARMATURE')
        mod.object = arm
        o.modifiers.move(len(o.modifiers) - 1, 0)
        mixed += 1
    top = obj
    if _alive(top) and top.parent is None and top != arm and \
            not (top.parent_type == 'BONE' and top.parent == arm):
        mw = top.matrix_world.copy()
        top.parent = arm
        top.matrix_world = mw
    _view_layer().update()
    # 6) wobble test: spin each wheel's points 90° about its axle; a well-centered wheel keeps
    #    its outline
    warnings = []
    for i, w in enumerate(wheels):
        pts = [worlds[o][idx] for (o, idx, _, _), lab in zip(pieces, labels) if lab == i]
        if not pts:
            continue
        pts = np.concatenate(pts)[:: max(1, sum(len(p) for p in pts) // 20000)]
        rel = pts - np.array(w["c"])
        a2, b2 = rel[:, L], rel[:, 2]
        rot_l, rot_z = -b2, a2
        before = np.array([a2.min(), a2.max(), b2.min(), b2.max()])
        after = np.array([rot_l.min(), rot_l.max(), rot_z.min(), rot_z.max()])
        wobble = float(np.abs(before - after).max()) / w["r"]
        if wobble > 0.15:
            warnings.append(f"{names[i]} may wobble ({wobble:.0%} of its radius)")
    summary = {"vehicle": obj.name, "steering": bool(a["steering"]),
               "front": "-Y" if L == 1 and a["front"] == "auto" else
               "+Y" if L == 1 else "-X" if a["front"] == "auto" else "+X",
               "wheels": [{"bone": names[i], "radius": round(w["r"], 4),
                           "center": [round(x, 3) for x in w["c"]]} for i, w in enumerate(wheels)],
               "bases_left_out": [b.name for b in bases]}
    arm["v12_rig"] = json.dumps(summary)
    msg = (f"Rigged '{obj.name}' as '{arm.name}': {len(wheels)} wheels "
           f"({', '.join(names[i] for i in order)}), {len(arm_data.bones)} bones; rotate a "
           "Wheel bone around its Y axis to spin it"
           + ("; rotate a Steer bone to steer" if a["steering"] else "") +
           f". Front taken as {summary['front']}.")
    msg += " Wobble test: " + ("; ".join(warnings) if warnings else "every wheel turns true") + "."
    if bases:
        msg += " Left out of the rig: " + ", ".join(f"'{b.name}'" for b in bases) + "."
    return msg, arm


# Two sparse, hand-editable curves on the Root bone drive everything: "steer" (degrees,
# + = left: counter-clockwise from above) and "distance" (meters driven). Steer bones and
# wheels follow them through drivers (wheel spin = distance / radius). Straight driving is a
# driver too; only a drive that turns along the steering needs its path computed (bicycle
# model), which is stored as a few Bezier keys and refreshed by 'Update vehicle path'.


_STEER_PATTERNS = {
    "left": "Turn the front wheels to the left (and back to straight).",
    "right": "Turn the front wheels to the right (and back to straight).",
    "left_then_right": "Steer left first, then right.",
    "right_then_left": "Steer right first, then left.",
    "slalom": "Weave: left, right, left, right.",
    "straight": "Set the wheels straight (no turn) at the start frame.",
}
_STEER_SEQ = {"left": [1], "right": [-1], "left_then_right": [1, -1],
              "right_then_left": [-1, 1], "slalom": [1, -1, 1, -1], "straight": []}


def _all_fcurves(arm):
    ad = arm.animation_data
    act = ad.action if ad else None
    if act is None:
        return []
    try:
        return list(act.fcurves)
    except AttributeError:
        return [fc for layer in getattr(act, "layers", []) for strip in layer.strips
                for bag in getattr(strip, "channelbags", []) for fc in bag.fcurves]


def _steer_bones(arm):
    return [pb for pb in arm.pose.bones if pb.name.startswith("Steer.")]


# The two animator-facing controls live on the Root bone as custom properties, each one a
# single sparse F-curve: "steer" (degrees, + = left) and "distance" (meters driven). The
# steering bones and every wheel follow them through drivers, so editing either curve by
# hand (moving keys, changing easing) keeps wheels, steering and body consistent.
STEER_PATH = 'pose.bones["Root"]["steer"]'
DIST_PATH = 'pose.bones["Root"]["distance"]'
GROUP_STEER, GROUP_DRIVE, GROUP_PATH = "Steering", "Drive", "Drive path (generated)"
PATH_TOL_M, PATH_TOL_DEG = 0.01, 0.5


def _ensure_controls(arm):
    """Add the steer/distance controls and their drivers (idempotent), migrating animation
    made by V12 0.9.0-0.9.2 (keys on Steer bones, baked every-frame drive)."""
    root = arm.pose.bones.get("Root")
    if root is None:
        raise ToolError(f"'{arm.name}' has no Root bone; re-rig the vehicle")
    for prop, desc, lo, hi in (("steer", "Steering angle in degrees (+ = left, - = right)",
                                -60.0, 60.0),
                               ("distance", "Meters driven (an odometer): the body moves and "
                                            "the wheels roll with it", -1e6, 1e6)):
        if prop not in root.keys():
            root[prop] = 0.0
            try:
                root.id_properties_ui(prop).update(description=desc, min=lo, max=hi,
                                                   soft_min=lo, soft_max=hi)
            except Exception:
                pass
    info, fwd = _rig_info(arm)
    # migrate old per-bone steering keys -> the steer curve
    old = None
    for pb in _steer_bones(arm):
        fc = _fcurve(arm, f'pose.bones["{pb.name}"].rotation_euler', 1)
        if fc is not None and len(fc.keyframe_points) and old is None:
            old = [(kp.co.x, math.degrees(kp.co.y)) for kp in fc.keyframe_points]
    if old and _fcurve(arm, STEER_PATH, -1) is None:
        for f, v in old:
            root["steer"] = v
            root.keyframe_insert('["steer"]', frame=f, group=GROUP_STEER)
    _clear_curves(arm, [f'pose.bones["{pb.name}"].rotation_euler' for pb in _steer_bones(arm)])
    # migrate old drive segments -> the distance curve
    try:
        segs = json.loads(arm.get("v12_drive", "[]"))
    except ValueError:
        segs = []
    if segs and _fcurve(arm, DIST_PATH, -1) is None:
        total = 0.0
        for sg in sorted(segs, key=lambda sg: sg["start"]):
            _key_distance(arm, sg["start"], sg["frames"], sg["distance"], sg.get("ease", True))
    if "v12_drive" in arm.keys():
        del arm["v12_drive"]
    _clear_curves(arm, [f'pose.bones["{w["bone"]}"].rotation' for w in info["wheels"]])
    # drivers: steering bones follow "steer", wheels follow "distance"
    for pb in _steer_bones(arm):
        pb.rotation_mode = 'XYZ'
        _driver(arm, pb, "rotation_euler", 1, "steer", STEER_PATH, "steer * 0.0174532925")
    for w in info["wheels"]:
        pb = arm.pose.bones.get(w["bone"])
        if pb is not None:
            pb.rotation_mode = 'XYZ'
            k = (1.0 if w["bone"].endswith(".L") else -1.0) / max(1e-4, w["radius"])
            _driver(arm, pb, "rotation_euler", 1, "distance", DIST_PATH, f"distance * {k:.6f}")
    return root


def _fcurve(arm, path, index):
    """The F-curve for path[index] on the rig's action (index -1 = any index)."""
    for fc in _all_fcurves(arm):
        if fc.data_path == path and (index < 0 or fc.array_index == index):
            return fc
    return None


def _driver(arm, pb, prop, index, var_name, var_path, expression):
    ad = arm.animation_data or arm.animation_data_create()
    path = f'pose.bones["{pb.name}"].{prop}'
    fc = ad.drivers.find(path, index=index)
    if fc is None:
        fc = pb.driver_add(prop, index)
    d = fc.driver
    d.type = 'SCRIPTED'
    for v in list(d.variables):
        d.variables.remove(v)
    v = d.variables.new()
    v.name, v.type = var_name, 'SINGLE_PROP'
    v.targets[0].id_type = 'OBJECT'
    v.targets[0].id = arm
    v.targets[0].data_path = var_path
    d.expression = expression  # a "simple expression": runs without Python scripting
    return fc


def _remove_driver(arm, pb, prop, index):
    ad = arm.animation_data
    if ad and ad.drivers.find(f'pose.bones["{pb.name}"].{prop}', index=index) is not None:
        pb.driver_remove(prop, index)


def _steer_at(arm, frame):
    """Steering angle in radians at a frame (positive = left)."""
    fc = _fcurve(arm, STEER_PATH, -1)
    if fc is not None:
        return math.radians(fc.evaluate(frame))
    root = arm.pose.bones.get("Root")
    return math.radians(float(root.get("steer", 0.0))) if root is not None else 0.0


def _dist_at(arm, frame):
    fc = _fcurve(arm, DIST_PATH, -1)
    if fc is not None:
        return fc.evaluate(frame)
    root = arm.pose.bones.get("Root")
    return float(root.get("distance", 0.0)) if root is not None else 0.0


def _clear_curves(arm, prefixes):
    ad = arm.animation_data
    act = ad.action if ad else None
    if act is None:
        return
    for fc in _all_fcurves(arm):
        if any(fc.data_path.startswith(p) for p in prefixes):
            try:
                act.fcurves.remove(fc)
            except (AttributeError, RuntimeError):
                for layer in getattr(act, "layers", []):
                    for strip in layer.strips:
                        for bag in getattr(strip, "channelbags", []):
                            if fc in list(bag.fcurves):
                                bag.fcurves.remove(fc)


def _flatten(kp, gap_l, gap_r):
    """Flat handles: the value eases in and out of this key (a stop or a start)."""
    kp.handle_left_type = kp.handle_right_type = 'FREE'
    kp.handle_left = (kp.co.x - max(1.0, gap_l / 3), kp.co.y)
    kp.handle_right = (kp.co.x + max(1.0, gap_r / 3), kp.co.y)


def _key_distance(arm, start, frames, distance, ease):
    """Two keys on the distance curve: where the drive starts and where it ends. Later keys
    are replaced; earlier ones (and the user's edits to them) stay."""
    root = arm.pose.bones["Root"]
    fc = _fcurve(arm, DIST_PATH, -1)
    d0 = fc.evaluate(start) if fc is not None and len(fc.keyframe_points) else 0.0
    if fc is not None:
        for kp in reversed(list(fc.keyframe_points)):
            if kp.co.x >= start - 0.01:
                fc.keyframe_points.remove(kp)
    for f, v in ((start, d0), (start + frames, d0 + distance)):
        root["distance"] = v
        root.keyframe_insert('["distance"]', frame=f, group=GROUP_DRIVE)
    fc = _fcurve(arm, DIST_PATH, -1)
    pts = sorted(fc.keyframe_points, key=lambda kp: kp.co.x)
    for i, kp in enumerate(pts):
        if abs(kp.co.x - start) < 0.01 or abs(kp.co.x - (start + frames)) < 0.01:
            kp.interpolation = 'BEZIER' if ease else 'LINEAR'
            if ease:
                gl = kp.co.x - pts[i - 1].co.x if i else frames
                gr = pts[i + 1].co.x - kp.co.x if i + 1 < len(pts) else frames
                _flatten(kp, gl, gr)
    fc.update()
    return d0


def _fit_channel(arm, pb, prop, index, frames, values, tol, must, group):
    """Fewest Bezier keys (auto-clamped handles) that follow the sampled values within tol:
    start with the ends and the frames in `must`, then keep adding the worst-fit frame."""
    path = f'pose.bones["{pb.name}"].{prop}'
    f0 = frames[0]
    keys = sorted({frames[0], frames[-1], *[f for f in must if frames[0] <= f <= frames[-1]]})
    getattr(pb, prop)[index] = values[0]
    pb.keyframe_insert(prop, index=index, frame=f0, group=group)
    fc = _fcurve(arm, path, index)
    for _ in range(len(frames)):
        fc.keyframe_points.clear()
        for f in keys:
            kp = fc.keyframe_points.insert(f, values[f - f0], options={'FAST'})
            kp.interpolation = 'BEZIER'
            kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
        fc.update()
        err, worst = max((abs(fc.evaluate(f) - v), f) for f, v in zip(frames, values))
        if err <= tol or worst in keys:
            break
        keys = sorted(keys + [worst])
    return len(keys)


def _update_vehicle(arm):
    """Make the body follow the controls. Straight driving is fully live (a driver from the
    distance curve). If the vehicle turns while driving (steering keyed during a drive), the
    path needs integrating, so it is computed and stored as a few Bezier keys; run this again
    after editing the steer or distance curves by hand ('Update vehicle path' in the panel).
    Returns {mode, keys, distance, heading}."""
    root = _ensure_controls(arm)
    info, fwd = _rig_info(arm)
    up = Vector((0, 0, 1))
    left = up.cross(fwd)
    rest = root.bone.matrix_local.to_3x3()
    rest_inv = rest.inverted()
    fwd_l, up_l = rest_inv @ fwd, rest_inv @ up
    ax_f = max(range(3), key=lambda i: abs(fwd_l[i]))
    ax_u = max(range(3), key=lambda i: abs(up_l[i]))
    _clear_curves(arm, ['pose.bones["Root"].location', 'pose.bones["Root"].rotation'])
    for i in range(3):
        _remove_driver(arm, root, "location", i)
    root.location = (0, 0, 0)
    root.rotation_mode = 'XYZ'
    root.rotation_euler = (0, 0, 0)
    dfc, sfc = _fcurve(arm, DIST_PATH, -1), _fcurve(arm, STEER_PATH, -1)
    if dfc is None or not len(dfc.keyframe_points):
        return {"mode": "none", "keys": 0, "distance": 0.0, "heading": 0.0}
    d_keys = [kp.co.x for kp in dfc.keyframe_points]
    f_lo, f_hi = int(math.floor(min(d_keys))), int(math.ceil(max(d_keys)))
    if sfc is not None and len(sfc.keyframe_points):
        f_lo = min(f_lo, int(math.floor(sfc.keyframe_points[0].co.x)))
    turning = any(abs(_dist_at(arm, f + 1) - _dist_at(arm, f)) > 1e-6 and
                  abs(_steer_at(arm, f + 0.5)) > math.radians(0.1) for f in range(f_lo, f_hi))
    total = _dist_at(arm, f_hi) - _dist_at(arm, f_lo)
    if not turning:  # live: the body's forward position IS the distance
        sign = 1.0 if fwd_l[ax_f] > 0 else -1.0
        _driver(arm, root, "location", ax_f, "distance", DIST_PATH,
                "distance" if sign > 0 else "-distance")
        return {"mode": "straight", "keys": 0, "distance": total, "heading": 0.0}
    if f_hi - f_lo > 20000:
        raise ToolError("That drive is too long to compute (over 20,000 frames)")
    wheels = info["wheels"]
    centers = {w["bone"]: Vector(w["center"]) for w in wheels}
    front = [c for b, c in centers.items() if ".F." in b]
    rear = [c for b, c in centers.items() if ".B." in b] or \
        [min(centers.values(), key=lambda c: c.dot(fwd))]
    rear_c = sum(rear, Vector()) / len(rear)
    wheelbase = ((sum(front, Vector()) / len(front)) - rear_c).dot(fwd) if front else 0.0
    head = root.bone.head_local.copy()
    lead = (head - rear_c).dot(fwd)
    heading, pos = 0.0, rear_c.copy()
    frames, locs, heads = [], [], []
    prev = _dist_at(arm, f_lo)
    for f in range(f_lo, f_hi + 1):
        for sub in range(4):  # integrate in quarter frames
            t = f - 1 + (sub + 1) / 4 if f > f_lo else f
            if f == f_lo:
                break
            d = _dist_at(arm, t)
            ds, prev = d - prev, d
            delta = _steer_at(arm, t - 0.125)
            dh = ds * math.tan(max(-1.2, min(1.2, delta))) / wheelbase if wheelbase > 1e-4 \
                else 0.0
            mid = heading + dh / 2
            pos += (fwd * math.cos(mid) + left * math.sin(mid)) * ds
            heading += dh
        h_vec = fwd * math.cos(heading) + left * math.sin(heading)
        center = pos + h_vec * lead
        frames.append(f)
        locs.append(rest_inv @ Vector((center.x - head.x, center.y - head.y, 0.0)))
        heads.append(heading * (1.0 if up_l[ax_u] > 0 else -1.0))
    must = sorted({int(round(x)) for x in d_keys} |
                  {int(round(kp.co.x)) for kp in (sfc.keyframe_points if sfc else [])})
    n = 0
    for i in range(3):
        vals = [v[i] for v in locs]
        if max(vals) - min(vals) > 1e-5:
            n += _fit_channel(arm, root, "location", i, frames, vals, PATH_TOL_M, must,
                              GROUP_PATH)
    n += _fit_channel(arm, root, "rotation_euler", ax_u, frames, heads,
                      math.radians(PATH_TOL_DEG), must, GROUP_PATH)
    return {"mode": "path", "keys": n, "distance": total, "heading": math.degrees(heading)}


def _extend_scene_end(frame):
    sc = _scene()
    if frame > sc.frame_end:
        sc.frame_end = int(math.ceil(frame))
        return f"; scene end frame extended to {sc.frame_end}"
    return ""


def _fps():
    r = _scene().render
    return r.fps / (r.fps_base or 1.0)


@tool("animate_steering", "animation", "vehicle",
      "Turn (rotate) a rigged vehicle's front wheels to steer, as animation over time: left, "
      "right, left then right, a weave, or back to straight (0°), with how fast each turn is "
      "and how long it's held. Timing, waits and pauses are part of this one step. Use this "
      "for any 'set the rotation of the front wheels' on a vehicle that has a rig.",
      params={
          "rig": P_obj("the vehicle rig, or the vehicle itself"),
          "pattern": P_choice("the steering sequence", _STEER_PATTERNS, "left_then_right"),
          "angle": P_num("how far the wheels turn, in degrees (the direction comes from the "
                         "pattern, so the sign doesn't matter; 0 for straight)", 25, -45, 45),
          "start_frame": P_int("frame where the first turn starts; 0 = right after any "
                               "steering already animated (or frame 1)", 0, -100000, 100000),
          "turn_seconds": P_num("seconds each turn takes (straight to full lock)", 0.5, 0.05,
                                30),
          "hold_seconds": P_num("seconds each turn is held before the next move (a pause or "
                                "wait goes here)", 1.0, 0, 120),
          "return_straight": P_bool("straighten the wheels at the end", True),
      })
def t_animate_steering(a, st):
    arm = _vehicle_rig(a["rig"])
    if not _steer_bones(arm):
        raise ToolError(f"'{arm.name}' has no steering bones (it was rigged without steering)")
    root = _ensure_controls(arm)
    fps = _fps()
    ramp, hold = a["turn_seconds"] * fps, a["hold_seconds"] * fps
    ang = abs(a["angle"])
    seq = _STEER_SEQ[a["pattern"]]
    if seq and ang < 0.5:
        raise ToolError("The steering angle is 0°, so the wheels wouldn't turn")
    fc = _fcurve(arm, STEER_PATH, -1)
    start = a["start_frame"]
    if start == 0:  # chain onto earlier steering steps instead of replacing them
        start = int(round(fc.keyframe_points[-1].co.x)) if fc and len(fc.keyframe_points) \
            else 1
    start_val = math.degrees(_steer_at(arm, start)) if fc and len(fc.keyframe_points) else 0.0
    if fc is not None:  # keys from the start frame on are replaced; earlier ones stay
        for kp in reversed(list(fc.keyframe_points)):
            if kp.co.x >= start - 0.01:
                fc.keyframe_points.remove(kp)
    keys = [(start, start_val)]
    f = float(start)
    for sgn in seq:
        prev_val = keys[-1][1]
        f += ramp * (2 if prev_val and prev_val * sgn < 0 else 1)  # lock to lock is longer
        keys.append((f, sgn * ang))
        f += hold
        keys.append((f, sgn * ang))
    if seq and a["return_straight"]:
        f += ramp
        keys.append((f, 0.0))
    if not seq:  # 'straight': ease back to centre (if turned), then hold there
        if abs(start_val) > 1e-6:
            f += ramp
            keys.append((f, 0.0))
        if hold > 0:
            f += hold
            keys.append((f, 0.0))
    for frame, val in keys:
        root["steer"] = val
        root.keyframe_insert('["steer"]', frame=frame, group=GROUP_STEER)
    fc = _fcurve(arm, STEER_PATH, -1)
    for kp in fc.keyframe_points:
        kp.interpolation = 'BEZIER'
        kp.handle_left_type = kp.handle_right_type = 'AUTO_CLAMPED'
    fc.update()
    end = _extend_scene_end(keys[-1][0])
    res = _update_vehicle(arm)
    words = {1: "left", -1: "right"}
    msg = (f"Steering on '{arm.name}': " +
           (", then ".join(f"{words[s]} {ang:g}°" for s in seq) or "straight") +
           f", frames {keys[0][0]:.0f}–{keys[-1][0]:.0f} ({fps:g} fps; {len(keys)} keys on its "
           "'steer' curve)")
    if res["mode"] == "path":
        msg += (f"; the drive now follows it, turning {abs(res['heading']):.0f}° "
                f"{'left' if res['heading'] > 0 else 'right'} ({res['keys']} path keys)")
    return msg + end, arm


@tool("animate_drive", "animation", "vehicle",
      "Drive a rigged vehicle forward or backward over time: the body moves, every wheel "
      "rolls by the right amount, and the vehicle turns along any steering that is animated.",
      params={
          "rig": P_obj("the vehicle rig, or the vehicle itself"),
          "distance": P_num("meters to drive; negative = reverse", 10, -10000, 10000),
          "seconds": P_num("how long the drive takes", 4, 0.1, 3600),
          "start_frame": P_int("frame where the drive starts; 0 = right after any earlier "
                               "drive (or frame 1)", 0, -100000, 100000),
          "ease": P_bool("speed up at the start and slow down to a stop at the end", True),
          "replace": P_bool("replace earlier drives on this rig instead of adding after them",
                            False),
      })
def t_animate_drive(a, st):
    arm = _vehicle_rig(a["rig"])
    if abs(a["distance"]) < 1e-4:
        raise ToolError("The distance is zero")
    _ensure_controls(arm)
    fc = _fcurve(arm, DIST_PATH, -1)
    if a["replace"] and fc is not None:
        _clear_curves(arm, [DIST_PATH])
        arm.pose.bones["Root"]["distance"] = 0.0
        fc = None
    start = a["start_frame"]
    if start == 0:
        start = int(round(fc.keyframe_points[-1].co.x)) if fc and len(fc.keyframe_points) \
            else 1
    frames = max(1, round(a["seconds"] * _fps()))
    scale = arm.matrix_world.to_scale()
    _key_distance(arm, start, frames, a["distance"] / max(1e-6, (scale.x + scale.y) / 2),
                  bool(a["ease"]))
    res = _update_vehicle(arm)
    end = _extend_scene_end(start + frames)
    how = ("the body and wheels follow the 'distance' curve live" if res["mode"] == "straight"
           else f"following the steering, it turns {abs(res['heading']):.0f}° "
                f"{'left' if res['heading'] > 0 else 'right'} overall ({res['keys']} path keys)")
    return (f"'{arm.name}' drives {abs(a['distance']) * _scene_unit():g} m "
            f"{'forward' if a['distance'] > 0 else 'in reverse'} over {a['seconds']:g} s "
            f"(frames {start}–{start + frames}, 2 keys on its 'distance' curve"
            f"{', easing in and out' if a['ease'] else ', constant speed'}); {how}{end}"), arm


@tool("reset_object", "animation", "reset",
      "Reset an object or a rigged vehicle, or every object in the scene: delete its animation "
      "(keyframes, steering, driving) and/or put it back in place (rig in rest pose; position, "
      "rotation and scale cleared). For a vehicle, its rig, the vehicle and all its parts are "
      "covered. The model's own shape and the rig itself (bones, drivers) are kept.",
      params={
          "object": P_obj("the object, vehicle or rig to reset (empty = every object in the "
                          "scene, for deleting all animation)", optional=True),
          "what": P_choice("what to reset", {
              "animation": "Only the animation: delete keyframes (and a vehicle's steering and "
                           "driving), leaving where things stand as they are.",
              "transforms": "Only the placement: rig back to its rest pose and the object's "
                            "position, rotation and scale cleared; keyframes stay.",
              "everything": "Both: delete all animation AND reset placement.",
          }, "everything"),
      },
      destructive="delete animation or reset an object's position, rotation or scale")
def t_reset_object(a, st):
    obj, what = a["object"], a["what"]
    ensure_object_mode()
    sc = _scene()
    if obj is None:  # the whole scene
        if what != "animation":
            raise ToolError("Resetting the position of every object would stack them all at "
                            "the centre of the scene; name the object or vehicle to put back")
        top, group = None, list(sc.objects)
        rigs = [o for o in group if o.type == 'ARMATURE' and o.get("v12_rig")]
    else:
        try:
            arm = _vehicle_rig(obj)
        except ToolError:
            arm = obj if obj.type == 'ARMATURE' else None
        top = arm or obj
        group = [top, *top.children_recursive]
        rigs = [o for o in group if o.type == 'ARMATURE']
    done = []
    if what in ("animation", "everything"):
        if what == "animation":
            sc.frame_set(sc.frame_start)  # keep things where they stand at the first frame
        curves, objs = 0, 0
        for o in group:
            holders = [(o.animation_data, len(_all_fcurves(o)))]
            data = getattr(o, "data", None)
            if data is not None and getattr(data, "shape_keys", None) is not None:
                holders.append((data.shape_keys.animation_data, 1))
            hit = False
            for ad, n in holders:
                if ad is not None and ad.action is not None:
                    curves += n
                    ad.action = None  # drivers (rig wiring) are kept
                    hit = True
            objs += hit
        done.append(f"deleted {curves} animation curve(s) from {objs} object(s)"
                    if objs else "there was no animation to delete")
        for r in rigs:
            root = r.pose.bones.get("Root") if r.get("v12_rig") else None
            if root is not None:
                for prop in ("steer", "distance"):
                    if prop in root.keys():
                        root[prop] = 0.0
                if "v12_drive" in r.keys():
                    del r["v12_drive"]
        if any(r.get("v12_rig") for r in rigs):
            done.append("vehicle steering and distance back to 0")
    reset_pose = [r for r in rigs if what != "animation" or r.get("v12_rig")]
    for r in reset_pose:
        for pb in r.pose.bones:
            pb.location = (0, 0, 0)
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.rotation_euler = (0, 0, 0)
            pb.scale = (1, 1, 1)
    if reset_pose:
        done.append(f"{len(reset_pose)} rig(s) in their rest pose")
    if what in ("transforms", "everything"):
        before = top.matrix_world.translation.copy()
        moved = (top.location.length > 1e-6 or any(abs(x) > 1e-6 for x in top.rotation_euler)
                 or any(abs(x - 1) > 1e-6 for x in top.scale))
        top.location = (0, 0, 0)
        top.rotation_mode = 'XYZ'
        top.rotation_euler = (0, 0, 0)
        top.scale = (1, 1, 1)
        done.append(f"'{top.name}' moved from ({before.x:.2f}, {before.y:.2f}, {before.z:.2f}) "
                    "back to its default position, rotation and scale" if moved else
                    f"'{top.name}' was already at its default position")
    _view_layer().update()
    sc.frame_set(sc.frame_current)
    if top is None:
        return "Whole scene: " + "; ".join(done) + ". Ctrl+Z brings it back.", None
    parts = len(group) - 1
    who = f"'{top.name}'" + (f" and its {parts} part(s)" if parts else "")
    return f"Reset {who}: " + "; ".join(done) + ". Ctrl+Z brings it back.", top


def _vehicle_motion_text(arm):
    """Measured motion of a vehicle rig, for the visual check (one still image can't show it)."""
    out = []
    sfc, dfc = _fcurve(arm, STEER_PATH, -1), _fcurve(arm, DIST_PATH, -1)
    if sfc is not None and len(sfc.keyframe_points):
        f0, f1 = int(sfc.keyframe_points[0].co.x), int(math.ceil(sfc.keyframe_points[-1].co.x))
        phases, cur = [], None
        for f in range(f0, f1 + 1):
            d = sfc.evaluate(f)
            state = "left" if d > 2 else "right" if d < -2 else "straight"
            if cur is None or state != cur[0]:
                cur = [state, f, f, abs(d)]
                phases.append(cur)
            cur[2], cur[3] = f, max(cur[3], abs(d))
        out.append("steering over time: " + ", then ".join(
            f"{p[0]}" + (f" up to {p[3]:.0f}°" if p[0] != "straight" else "") +
            f" (frames {p[1]}–{p[2]})" for p in phases) + " (left/right from the driver's seat)")
    root = arm.pose.bones.get("Root")
    if dfc is not None and len(dfc.keyframe_points) > 1 and root is not None:
        pts = sorted((kp.co.x, kp.co.y) for kp in dfc.keyframe_points)
        legs = [(a, b) for a, b in zip(pts, pts[1:]) if abs(b[1] - a[1]) > 1e-4]
        if legs:
            f0, f1 = int(legs[0][0][0]), int(math.ceil(legs[-1][1][0]))
            sc = _scene()
            keep = sc.frame_current
            mats = []
            for f in (f0, f1):
                sc.frame_set(f)
                mats.append(arm.matrix_world @ root.matrix)
            sc.frame_set(keep)
            moved = (mats[1].translation - mats[0].translation).length
            info, fwd = _rig_info(arm)
            rinv = root.bone.matrix_local.to_3x3().inverted()
            h0, h1 = mats[0].to_3x3() @ (rinv @ fwd), mats[1].to_3x3() @ (rinv @ fwd)
            turn = math.degrees(math.atan2(h0.cross(h1).z, h0.dot(h1)))
            desc = ", then ".join(
                f"{abs(b[1] - a[1]):.1f} m {'forward' if b[1] > a[1] else 'in reverse'} "
                f"(frames {a[0]:.0f}–{b[0]:.0f})" for a, b in legs)
            out.append(f"driving: {desc}; the body ends {moved:.1f} m from where it started, "
                       f"heading turned {abs(turn):.0f}° {'left' if turn > 0 else 'right'}; "
                       "wheels roll with the motion")
    return "; ".join(out) if out else "not animated"


def _vehicle_rigs_animated():
    return [o for o in _scene().objects if o.type == 'ARMATURE' and o.get("v12_rig") and
            _fcurve(o, DIST_PATH, -1) is not None]
