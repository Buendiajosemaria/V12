"""Running a plan: run_step turns names into objects, converts units, records the
scene, calls the tool, and says "Nothing changed" when the scene is the same
afterwards. execute_plan runs every step and stops at the first failure.
"""

import traceback

import bpy

from .core.errors import ToolError
from .core.blender import ensure_object_mode, _scene, _view_layer
from .core.registry import TOOLS
from .core.units import _OUTSIDE_SCENE, _scene_unit, _to_scene_units, _unit_words
from .tools.blender_ops import _op_mesh_stats


def _resolve_object(ref, st):
    if ref == "@last":
        obj = st["last"]
        if obj is None:
            raise ToolError("'@last' used, but no earlier step produced an object")
    elif ref == "@active":
        obj = _view_layer().objects.active
        if obj is None:
            raise ToolError("There is no active object")
    else:
        obj = st["created"].get(ref.lower()) or bpy.data.objects.get(ref)
        if obj is None:
            obj = next((o for o in bpy.data.objects if o.name.lower() == ref.lower()), None)
        if obj is None:
            raise ToolError(f"Object '{ref}' not found")
    try:
        obj.name  # raises ReferenceError if it was deleted
    except ReferenceError:
        raise ToolError(f"Object '{ref}' no longer exists")
    return obj


def _rna_print(struct, depth=1):
    """A comparable print of a struct's plain values (numbers, switches, options, names).
    Settings held in a struct of their own (a cloth modifier's 'settings', a fluid domain's)
    are printed too, `depth` levels down; a pointer to a data-block is printed by name."""
    out = []
    if struct is None:
        return ()
    try:
        props = struct.bl_rna.properties
    except Exception:
        return ()
    for p in props:
        ident = p.identifier
        if ident == "rna_type" or p.type == 'COLLECTION':
            continue
        try:
            v = getattr(struct, ident)
        except Exception:
            continue
        if p.type == 'POINTER':
            if v is None or isinstance(v, bpy.types.ID):
                v = getattr(v, "name", None) if v is not None else None
            elif depth > 0:
                v = _rna_print(v, depth - 1)
            else:
                v = type(v).__name__
        elif getattr(p, "is_array", False) or (hasattr(v, "__len__") and not isinstance(v, str)):
            try:
                v = tuple(round(x, 6) if isinstance(x, float) else x for x in v)
            except TypeError:
                v = repr(v)
        elif isinstance(v, float):
            v = round(v, 6)
        out.append((ident, v))
    return tuple(out)


def _keys_print(id_):
    ad = getattr(id_, "animation_data", None)
    act = ad.action if ad else None
    if act is None:
        return None
    try:
        fcs = list(act.fcurves)
    except AttributeError:
        fcs = [fc for layer in getattr(act, "layers", []) for strip in layer.strips
               for bag in getattr(strip, "channelbags", []) for fc in bag.fcurves]
    return tuple((fc.data_path, fc.array_index,
                  tuple((round(k.co[0], 4), round(k.co[1], 6)) for k in fc.keyframe_points))
                 for fc in fcs)


def _state_print(deep):
    """What a step could change, cheaply: every object's placement, modifiers, materials,
    constraints and keys; the full shape of the objects it was given; the scene's settings
    and how many of each kind of data there are."""
    import numpy as np
    sc = _scene()
    objs = []
    for o in sorted(sc.objects, key=lambda o: o.name):
        mods = []
        for m in o.modifiers:
            extra = ()
            if m.type == 'NODES':
                try:
                    extra = tuple(sorted((k, repr(m[k])) for k in m.keys()))
                except Exception:
                    pass
            mods.append((m.name, _rna_print(m), extra))
        p = [o.name, tuple(x for row in o.matrix_world for x in row),
             o.parent.name if o.parent else "", o.hide_viewport, o.hide_render, o.hide_select,
             o.display_type, tuple(sl.material.name if sl.material else "" for sl in o.material_slots),
             tuple(mods), tuple(_rna_print(c) for c in o.constraints), _keys_print(o),
             o.rigid_body.type if o.rigid_body else None]
        if o.name in deep and o.type == 'MESH':
            me = o.data
            co = np.empty(len(me.vertices) * 3)
            me.vertices.foreach_get("co", co)
            p += [len(me.vertices), round(float(np.abs(co).sum()), 5),
                  sum(1 for f in me.polygons if f.use_smooth), tuple(l.name for l in me.uv_layers),
                  tuple(g.name for g in o.vertex_groups)]
            if me.uv_layers.active is not None and len(me.loops):
                uv = np.empty(len(me.loops) * 2)
                me.uv_layers.active.data.foreach_get("uv", uv)
                p.append(round(float(np.abs(uv).sum()), 5))
            p.append(tuple(sorted(_op_mesh_stats(o).items())))  # seams, normals, UV layout
        if o.type in ('LIGHT', 'CAMERA') and o.data is not None:
            p.append(_rna_print(o.data))
            if getattr(o.data, "node_tree", None) is not None:
                p.append(_nodes_print(o.data.node_tree))
        if o.type == 'ARMATURE' and o.data is not None:
            p += [len(o.data.bones), _keys_print(o.data)]
        if o.rigid_body is not None:
            p.append(_rna_print(o.rigid_body, 0))
        objs.append(tuple(p))
    r = sc.render
    # 0.21.1: the scene's own settings in full. Before, only frames, fps, resolution and
    # engine were compared, so every render / colour / world change by change_setting was
    # reported as "Nothing changed: it was already like this".
    structs = [r, sc.view_settings, sc.display_settings, sc.unit_settings]
    for name in ("cycles", "eevee"):
        if hasattr(sc, name):
            structs.append(getattr(sc, name))
    settings = tuple(_rna_print(x) for x in structs)
    w = sc.world
    world = (_rna_print(w, 0), _nodes_print(w.node_tree) if w and w.node_tree else ()) if w \
        else ()
    mats, groups = {}, {}
    for o in sc.objects:
        for slot in getattr(o, "material_slots", ()):
            m = slot.material
            if m is not None and m.name not in mats:
                mats[m.name] = (_rna_print(m, 0),
                                _nodes_print(m.node_tree) if m.node_tree else ())
        for md in o.modifiers:
            ng = getattr(md, "node_group", None)
            if ng is not None and ng.name not in groups:
                groups[ng.name] = _nodes_print(ng)
    scene = (sc.frame_start, sc.frame_end, r.fps, r.resolution_x, r.resolution_y, r.engine,
             sc.unit_settings.scale_length, sc.world.name if sc.world else "",
             sc.camera.name if sc.camera else "", sc.rigidbody_world is not None,
             tuple(len(c) for c in (bpy.data.objects, bpy.data.meshes, bpy.data.materials,
                                    bpy.data.node_groups, bpy.data.images, bpy.data.actions,
                                    bpy.data.lights, bpy.data.cameras, bpy.data.armatures,
                                    bpy.data.collections, bpy.data.curves)),
             settings, world, tuple(sorted(mats.items())), tuple(sorted(groups.items())))
    return tuple(objs), scene


def _nodes_print(nt):
    """The values a person can set in a node tree: each node's own settings and the inputs
    that aren't wired to anything."""
    out = []
    for n in sorted(nt.nodes, key=lambda n: n.name):
        ins = []
        for s in n.inputs:
            if s.is_linked or not hasattr(s, "default_value"):
                continue
            v = s.default_value
            try:
                v = tuple(round(x, 6) for x in v) if hasattr(v, "__len__") and \
                    not isinstance(v, str) else (round(v, 6) if isinstance(v, float) else
                                                 getattr(v, "name", v))
            except TypeError:
                v = repr(v)
            ins.append((s.identifier, v))
        own = tuple(x for x in _rna_print(n, 0) if x[0] not in ("location", "width", "height",
                                                                  "dimensions", "select",
                                                                  "show_options", "hide"))
        out.append((n.name, n.bl_idname, own, tuple(ins)))
    out.append(tuple(sorted((l.from_node.name, l.from_socket.identifier, l.to_node.name,
                             l.to_socket.identifier) for l in nt.links)))
    return tuple(out)


def _same_print(a, b, tol=1e-5):
    """Two state prints equal, with numbers compared to a tolerance (float noise isn't change)."""
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same_print(x, y, tol) for x, y in zip(a, b))
    return a == b


def run_step(tool_name, args, st):
    tdef = TOOLS[tool_name]
    resolved = {}
    for k, spec in tdef["params"].items():
        v = args.get(k, spec["default"])
        if spec["kind"] == "object":
            if not v:
                if spec["optional"]:
                    resolved[k] = None
                    continue
                raise ToolError(f"No object given for '{k}'")
            resolved[k] = _resolve_object(v, st)
        else:
            resolved[k] = v
    converted = _to_scene_units(tool_name, resolved)
    deep = set()
    for v in resolved.values():
        if isinstance(v, bpy.types.Object):
            deep.add(v.name)
            deep.update(c.name for c in v.children_recursive)
    before = None
    if tool_name not in _OUTSIDE_SCENE:
        try:
            before = _state_print(deep)
        except Exception:
            before = None
    msg, obj = tdef["fn"](resolved, st)
    if before is not None:
        try:
            _view_layer().update()
            low = msg.lower()
            if _same_print(_state_print(deep), before) and "already" not in low and \
                    "nothing changed" not in low:
                msg = msg.rstrip(".") + ". Nothing changed: it was already like this."
        except Exception:
            pass
    if converted:
        msg += (f" (this scene's unit is {_unit_words(_scene_unit())}; sizes were converted "
                "from metres)")
    touched = st.setdefault("touched", [])
    for v in [obj, *(x for x in resolved.values() if isinstance(x, bpy.types.Object))]:
        if v is not None and v not in touched:
            touched.append(v)
    if obj is not None:
        st["last"] = obj
        if tdef["creates"] and args.get("name"):
            st["created"][args["name"].lower()] = obj
    return msg


def execute_plan(steps, touched=None):
    """steps: list of dicts with tool/args/status/approved. Returns list of (status, message).
    touched: optional list that receives every object the steps created or changed."""
    ensure_object_mode()
    st = {"last": None, "created": {}, "touched": touched if touched is not None else []}
    results, stopped = [], False
    for s in steps:
        if stopped:
            results.append(("not_run", "Not run (an earlier step failed)"))
            continue
        try:
            msg = run_step(s["tool"], s["args"], st)
            results.append(("done", msg))
        except ToolError as e:
            results.append(("failed", str(e)))
            stopped = True
        except Exception as e:
            traceback.print_exc()
            results.append(("failed", f"Unexpected error: {e}"))
            stopped = True
    return results
