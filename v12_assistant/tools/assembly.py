"""build_assembly: a whole object built from simple parts in one step, each
placed from the real sizes of the others.
"""

import bpy
from mathutils import Vector

from ..core.errors import ToolError
from ..core.params import P_choice, P_num, P_obj, P_parts, P_str
from ..core.blender import _hierarchy_bbox, _link, _select_only, _view_layer, _world_bbox
from ..core.registry import tool
from .paint import FINISHES
from .materials import t_set_material
from .modeling import (
    ANCHORS, _place_delta, SHAPES, t_add_primitive, t_duplicate, t_place_relative, t_rotate,
    t_set_dimensions,
)


PART_MIRRORS = {"none": "Only this part.",
                "left_right": "This part plus a mirrored copy on the other left/right side.",
                "front_back": "This part plus a mirrored copy on the other front/back side.",
                "four_corners": "Four copies, one per corner (describe the front-left one)."}

PARTS_GUIDE = """Rules for the parts list:
- 3 to 20 simple parts, main/biggest part FIRST. Use real-world sizes in meters.
- dimensions = [width left-right (X), length front-back (Y), height (Z)] AFTER rotation.
- Cylinders and cones stand upright. rotation_degrees [0, 90, 0] lays one along X (wheels, \\
axles); [90, 0, 0] lays it along Y.
- attach_to = the name of an EARLIER part ("" only for the first part). anchor = where it sits \\
on that part: on_top_of, under, in_front_of, behind, left_of, right_of, centered_on or a corner.
- Corner parts (wheels, legs): inset_front_back / inset_left_right move them inward in meters.
- offset = small final nudge [x, y, z]; negative values push parts into each other so they \\
overlap instead of touching only at an edge.
- For symmetric parts describe ONE and set mirror: four_corners for 4 wheels or legs (describe \\
the front-left one), left_right for pairs (describe the left one).
- color = [r, g, b] 0-1 and a finish for every part."""


def _coerce_parts(raw, notes):
    if not isinstance(raw, list) or not raw:
        raise ValueError
    out, seen = [], set()
    nums = lambda v, d: [float(x) for x in v][:3] if isinstance(v, list) and len(v) >= 3 else d
    for i, item in enumerate(raw[:30]):
        if not isinstance(item, dict):
            notes.append(f"part {i + 1} ignored (not an object)")
            continue
        name = str(item.get("name") or f"Part {i + 1}").strip() or f"Part {i + 1}"
        base, n = name, 2
        while name.lower() in seen:
            name, n = f"{base} {n}", n + 1
        seen.add(name.lower())
        dims = [min(1000.0, max(0.0, x)) for x in nums(item.get("dimensions"), [1, 1, 1])]
        color = nums(item.get("color"), [0.8, 0.8, 0.8])
        if max(color) > 1.0:
            color = [x / 255.0 for x in color]
        part = {
            "name": name,
            "shape": item.get("shape") if item.get("shape") in SHAPES else "cube",
            "dimensions": dims,
            "rotation_degrees": nums(item.get("rotation_degrees"), [0, 0, 0]),
            "attach_to": str(item.get("attach_to") or "").strip(),
            "anchor": item.get("anchor") if item.get("anchor") in ANCHORS else "on_top_of",
            "inset_front_back": float(item.get("inset_front_back") or 0.0),
            "inset_left_right": float(item.get("inset_left_right") or 0.0),
            "offset": nums(item.get("offset"), [0, 0, 0]),
            "mirror": item.get("mirror") if item.get("mirror") in PART_MIRRORS else "none",
            "color": [min(1.0, max(0.0, x)) for x in color],
            "finish": item.get("finish") if item.get("finish") in FINISHES else "matte",
        }
        if max(part["dimensions"]) <= 0:
            notes.append(f"part '{name}' had no size; using 1 m")
            part["dimensions"] = [1.0, 1.0, 1.0]
        out.append(part)
    if not out:
        raise ValueError
    return out


_SWAPS = {0: (("left", "right"), ("right", "left")),
          1: (("front", "rear"), ("rear", "front"), ("back", "front"))}


def _mirrored_name(name, axis):
    words = name.split(" ")
    for i, w in enumerate(words):
        for a_, b_ in _SWAPS[axis]:
            if w.lower() == a_:
                words[i] = b_.title() if w[:1].isupper() else b_
                return " ".join(words)
    return name + (".R" if axis == 0 else ".B")


def _group_bbox(objs):
    boxes = [_world_bbox(o) for o in objs]
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes), min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes), max(b[1].z for b in boxes)))
    return lo, hi


@tool("build_assembly", "modeling", "assembly",
      "Build a whole object (car, table, chair, house, robot...) from a list of simple parts in "
      "one step: real sizes, parts attached to each other, symmetric parts mirrored, all "
      "grouped under one parent and placed on the ground or relative to another object.",
      params={
          "name": P_str("name for the whole object", "Assembly"),
          "parts": P_parts("the object's parts"),
          "anchor": P_choice("where the finished object goes", ANCHORS, "on_ground"),
          "reference": P_obj("existing object to place it relative to (empty = on the ground)",
                             optional=True),
          "gap": P_num("space between the object and the reference in meters", 0.0,
                       -100.0, 100.0),
      }, creates=True)
def t_build_assembly(a, st):
    parts = a["parts"]
    if not parts:
        raise ToolError("The parts list is empty")
    name = a["name"].strip() or "Assembly"
    sub = {"last": None, "created": {}}
    by_name, built, notes = {}, [], []
    for i, p in enumerate(parts):
        try:
            _, obj = t_add_primitive({"shape": p["shape"], "name": p["name"], "size": 1.0,
                                      "location": [0, 0, 0]}, sub)
            if any(p["rotation_degrees"]):
                t_rotate({"object": obj, "rotation_degrees": p["rotation_degrees"],
                          "relative": False}, sub)
            lo, hi = _world_bbox(obj)
            dims = [0.0 if (hi - lo)[j] < 1e-6 else p["dimensions"][j] for j in range(3)]
            if any(dims):
                t_set_dimensions({"object": obj, "dimensions": dims,
                                  "keep_proportions": False}, sub)
            ref, anchor = None, p["anchor"]
            if p["attach_to"]:
                ref = by_name.get(p["attach_to"].lower())
                if ref is None:
                    ref = bpy.data.objects.get(p["attach_to"])
                if ref is None:
                    notes.append(f"{p['name']}: '{p['attach_to']}' unknown, attached to "
                                 f"{built[0].name if built else 'the ground'}")
            if ref is None and built and anchor != "on_ground":
                ref = built[0]
            if ref is None:
                anchor = "on_ground"
            t_place_relative({"object": obj, "reference": ref, "anchor": anchor,
                              "vertical": "centered", "gap": 0.0,
                              "inset_front_back": p["inset_front_back"],
                              "inset_left_right": p["inset_left_right"],
                              "offset": p["offset"]}, sub)
            t_set_material({"object": obj, "color": p["color"], "finish": p["finish"]}, sub)
            group = [obj]
            mref = ref if ref is not None else (built[0] if built else None)
            axes = {"left_right": ["left_right"], "front_back": ["front_back"],
                    "four_corners": ["left_right", "front_back"]}.get(p["mirror"], [])
            for axis in axes:
                ax = 0 if axis == "left_right" else 1
                for src in list(group):
                    _, cp = t_duplicate({"object": src, "name": _mirrored_name(src.name, ax),
                                         "mirror": axis, "reference": mref, "linked": False,
                                         "offset": [0, 0, 0]}, sub)
                    group.append(cp)
            for o in group:
                by_name[o.name.lower()] = o
            by_name.setdefault(p["name"].lower(), obj)
            built.extend(group)
        except ToolError as e:
            raise ToolError(f"Part '{p['name']}': {e}")

    root = bpy.data.objects.new(name, None)
    root.empty_display_type = 'PLAIN_AXES'
    _link(root)
    _view_layer().update()
    for o in built:
        mw = o.matrix_world.copy()
        o.parent = root
        o.matrix_world = mw
    ref = a["reference"]
    anchor = a["anchor"] if ref is not None else "on_ground"
    lo, hi = _group_bbox(built)
    root.location += _place_delta(lo, hi, anchor,
                                  _hierarchy_bbox(ref) if ref is not None else None,
                                  "same_floor", a["gap"])
    _view_layer().update()
    _select_only(root)
    lo, hi = _group_bbox(built)
    size = tuple(round(x, 2) for x in (hi - lo))
    where = "on the ground" if ref is None else f"{anchor.replace('_', ' ')} '{ref.name}'"
    msg = (f"Built '{root.name}' from {len(built)} parts ({size[0]} x {size[1]} x {size[2]} m), "
           f"{where}")
    if notes:
        msg += " — " + "; ".join(notes)
    return msg, root
