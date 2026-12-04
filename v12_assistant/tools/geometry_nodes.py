"""repair_geometry_nodes: finding and fixing common geometry-nodes
problems, with a report of what the setup produces.
"""

import traceback

import bpy

from ..core.errors import ToolError
from ..core.params import P_obj
from ..core.blender import _view_layer
from ..core.registry import tool
from .settings import _gn_inputs, _ID_KINDS, _rna_settings, _show_value, _type_words


def _evaluated_summary(o):
    """What the object IS after all its modifiers, measured: mesh faces, loose points, curves,
    instances and what they are instances of, and whether the mesh ended up with materials
    and UVs. None if it can't be evaluated."""
    try:
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        ev = o.evaluated_get(dg)
    except Exception:
        return None
    out = {"faces": 0, "points": 0, "curves": 0, "instances": 0, "hollow": 0, "of": [],
           "bare_faces": False, "uv": True}
    gs = None
    try:
        gs = ev.evaluated_geometry()
    except Exception:
        pass
    mesh = gs.mesh if gs is not None else (ev.data if ev.type == 'MESH' else None)
    if mesh is not None:
        out["faces"] = len(mesh.polygons)
        out["verts"] = len(mesh.vertices)
        if out["faces"]:
            mats = list(mesh.materials)
            out["bare_faces"] = not any(m is not None for m in mats)
            out["uv"] = bool(len(mesh.uv_layers))
    if gs is not None:
        try:
            if gs.pointcloud is not None:
                out["points"] = len(gs.pointcloud.points)
            if gs.curves is not None:
                out["curves"] = len(gs.curves.curves)
            ip = gs.instances_pointcloud()
            if ip is not None:
                def hollow(r):  # an instance of nothing: e.g. an object input left empty
                    if not hasattr(r, "instances_pointcloud"):
                        return False  # a real object or collection
                    return (r.mesh is None or not len(r.mesh.vertices)) and \
                        r.pointcloud is None and r.curves is None and \
                        r.instances_pointcloud() is None
                refs = list(gs.instance_references())
                real = [r for r in refs if not hollow(r)]
                if real or not refs:
                    out["instances"] = len(ip.points)
                    out["of"] = [getattr(r, "name", "") or "unnamed geometry"
                                 for r in real][:4]
                else:
                    out["hollow"] = len(ip.points)
        except Exception:
            traceback.print_exc()
    else:
        try:
            out["instances"] = sum(1 for i in dg.object_instances
                                   if i.is_instance and i.parent is not None
                                   and i.parent.original == o)
        except Exception:
            pass
    return out


def _gn_output_link(ng):
    """(the Group Output node, the link into its geometry socket) — either may be None."""
    out = next((n for n in ng.nodes if n.type == 'GROUP_OUTPUT' and
                getattr(n, "is_active_output", True)), None)
    if out is None:
        return None, None
    for sock in out.inputs:
        if sock.type == 'GEOMETRY' and sock.is_linked:
            return out, sock.links[0]
    return out, None


def _gn_report(o, mod, summary=None):
    """One geometry-nodes modifier, read and measured: what it is, its inputs, what the
    object ends up as, facts worth knowing and PROBLEMS (each with whether V12 can repair it).
    Main thread."""
    ng = mod.node_group
    rep = {"modifier": mod.name, "group": ng.name if ng else "", "inputs": [], "facts": [],
           "problems": []}

    def problem(code, text, fix=False):
        rep["problems"].append({"code": code, "text": text, "fix": fix})
    if ng is None:
        problem("no_group", "it has no node group, so it does nothing")
        return rep
    rep["nodes"] = len(ng.nodes)
    rep["users"] = ng.users
    rep["inputs"] = _gn_inputs(mod, [])
    if not mod.show_viewport:
        rep["facts"].append("switched off in the viewport")
    if not mod.show_render:
        rep["facts"].append("switched off in renders")
    out_node, link = _gn_output_link(ng)
    if out_node is None:
        problem("no_output", "its node group has no Group Output node, so nothing comes out")
    elif link is None:
        problem("nothing_connected", "nothing is connected to the Group Output's geometry "
                                     "socket, so nothing comes out")
    for s in rep["inputs"]:
        if s["kind"] in _ID_KINDS.values() and not s["raw"] and s.get("used", True):
            problem(f"input_empty:{s['name']}",
                    f"its input '{s['name']}' ({s['kind']}) is empty")
    if any(n.bl_idname == 'NodeUndefined' or (n.type == 'GROUP' and n.node_tree is None)
           for n in ng.nodes):
        problem("missing_nodes", "it contains nodes Blender can't find (a missing node group or "
                                 "a node from another Blender version)")
    try:
        seen = []
        for w in mod.node_warnings:
            if w.message and w.message not in seen:
                seen.append(w.message)
        for msg in seen[:4]:
            problem("warning", f"Blender warns: {msg}")
    except Exception:
        pass
    setters = [n for n in ng.nodes if n.bl_idname == 'GeometryNodeSetMaterial' and not n.mute]
    if setters:
        names = [n.inputs["Material"].default_value.name for n in setters
                 if not n.inputs["Material"].is_linked and
                 n.inputs["Material"].default_value is not None]
        rep["facts"].append("it sets materials itself (" + (", ".join(
            f"'{x}'" for x in dict.fromkeys(names)) or "from an input") + "), which wins over "
            "materials assigned to the object")
    rep["sets_material"] = bool(setters)
    summary = summary if summary is not None else _evaluated_summary(o)
    rep["result"] = summary
    if summary and mod.show_viewport:
        later = [m for m in list(o.modifiers)[list(o.modifiers).index(mod) + 1:]
                 if m.show_viewport]
        nothing = not (summary["faces"] or summary["points"] or summary["curves"]
                       or summary["instances"])
        if nothing and o.type == 'MESH' and len(o.data.polygons) and \
                not any(p["code"] in ("no_output", "nothing_connected") for p in rep["problems"]):
            problem("empty_result", "the object ends up with no geometry at all")
        if summary.get("hollow") and not any(p["code"].startswith("input_empty")
                                              for p in rep["problems"]):
            problem("hollow_instances", f"it places {summary['hollow']:,} instances of nothing "
                                        "(whatever it should copy is empty), so they are "
                                        "invisible")
        if summary["instances"] and later:
            problem("instances_then_modifiers",
                    f"it outputs {summary['instances']:,} instances, and the modifier"
                    f"{'s' if len(later) > 1 else ''} after it ("
                    + ", ".join(m.name for m in later[:3]) + ") can't change instances, only "
                    "real mesh", fix=True)
        base_has_mat = o.type == 'MESH' and any(m is not None for m in o.data.materials)
        if summary["faces"] and summary["bare_faces"] and base_has_mat:
            problem("no_material", "the mesh it produces has lost the object's material (new "
                                   "geometry starts without one)", fix=True)
        if summary["instances"] > 500_000 or summary["faces"] > 5_000_000:
            problem("heavy", f"it produces {summary['instances']:,} instances and "
                             f"{summary['faces']:,} faces, which is heavy to display and render")
    return rep


def _gn_result_words(summary):
    if not summary:
        return ""
    bits = []
    if summary["instances"]:
        bits.append(f"{summary['instances']:,} instances" + (
            " of " + ", ".join(f"'{n}'" for n in summary["of"]) if summary["of"] else ""))
    if summary.get("hollow"):
        bits.append(f"{summary['hollow']:,} instances of nothing (invisible)")
    if summary["faces"]:
        bits.append(f"{summary['faces']:,} mesh face{'s' if summary['faces'] != 1 else ''}")
    if summary["points"]:
        bits.append(f"{summary['points']:,} points")
    if summary["curves"]:
        bits.append(f"{summary['curves']:,} curves")
    return " + ".join(bits) or "nothing"


# the values worth saying about the common modifiers even when they are Blender's defaults
_KEY_SETTINGS = {
    'BEVEL': ("width", "segments"), 'SUBSURF': ("levels", "render_levels"),
    'ARRAY': ("count",), 'SOLIDIFY': ("thickness",), 'BOOLEAN': ("operation", "object"),
    'DECIMATE': ("ratio",), 'DISPLACE': ("strength",), 'SCREW': ("angle", "steps"),
    'SIMPLE_DEFORM': ("deform_method", "angle"), 'WELD': ("merge_threshold",),
    'REMESH': ("mode", "voxel_size"), 'SHRINKWRAP': ("target",), 'ARMATURE': ("object",),
    'CURVE': ("object",), 'LATTICE': ("object",), 'MIRROR': ("mirror_object",),
    'WIREFRAME': ("thickness",), 'CAST': ("factor",), 'SMOOTH': ("factor", "iterations"),
}


def _modifier_words(o, m, summary=None):
    """One modifier in a sentence, for the planner: what it is and the values that matter."""
    if m.type == 'NODES':
        rep = _gn_report(o, m, summary)
        ins = "; ".join(f"{s['name']} = {_show_value(s)}"
                        + (" (unused)" if s.get("used") is False else "")
                        for s in rep["inputs"][:10])
        text = (f"Geometry Nodes '{m.name}' (node group '{rep['group'] or 'none'}'"
                + (f", {rep['nodes']} nodes" if rep.get("nodes") else "")
                + (f", shared by {rep['users']} users" if rep.get("users", 1) > 1 else "") + ")"
                + (f": inputs {ins}" if ins else ": no inputs on the modifier"))
        if rep["facts"]:
            text += "; " + "; ".join(rep["facts"])
        for p in rep["problems"]:
            text += f". PROBLEM: {p['text']}" + (" (V12 can repair this)" if p["fix"] else "")
        return text
    sets = _rna_settings(m, [])
    keys = _KEY_SETTINGS.get(m.type, ())
    shown = [f"{s['name']} {_show_value(s)}" for k in keys for s in sets if s["id"] == k]
    for s in sets:  # then whatever else was changed from Blender's defaults
        if "default" not in s or s["id"] in keys or s["id"] in ("show_viewport", "show_render"):
            continue
        d, v = s["default"], s["raw"]
        same = (abs(v - d) <= 1e-6 * max(1.0, abs(d)) if s["kind"] in ("number", "integer")
                and isinstance(d, (int, float)) else v == d)
        if not same:
            shown.append(f"{s['name']} {_show_value(s)}")
    off = [w for w, on in (("viewport", m.show_viewport), ("renders", m.show_render)) if not on]
    return (f"{_type_words(m).replace(' Modifier', '')} '{m.name}'"
            + (" (" + ", ".join(shown[:6]) + ")" if shown else "")
            + (f", switched off in {' and '.join(off)}" if off else ""))


def _modifier_lines(meshes):
    """Dossier lines: every modifier of these meshes, in stack order, with what it is set to;
    for geometry nodes also what the object ends up as."""
    lines = []
    for o in meshes[:5]:
        mods = list(o.modifiers)
        if not mods:
            continue
        summary = _evaluated_summary(o) if any(m.type == 'NODES' for m in mods) else None
        words = []
        for i, m in enumerate(mods[:6]):
            try:
                words.append(f"{i + 1}. " + _modifier_words(o, m, summary))
            except Exception:
                traceback.print_exc()
                words.append(f"{i + 1}. {m.type.lower()} '{m.name}'")
        line = f"  Modifiers of {o.name}, in order: " + " | ".join(words)
        if len(mods) > 6:
            line += f" | … {len(mods) - 6} more"
        if summary is not None:
            n = len(o.data.polygons)
            line += (f". After them the object is: {_gn_result_words(summary)} (its own mesh "
                     f"has {n:,} face{'s' if n != 1 else ''}; V12's part finding, painting of "
                     "parts and UV tools work on that mesh, not on what the nodes generate)")
        lines.append(line)
    return lines


def _gn_single_user(o, mod, done):
    """Before V12 edits a node group that other objects share: give this modifier its own
    copy, so only this object changes."""
    ng = mod.node_group
    if ng.users > 1:
        others = ng.users - 1
        mod.node_group = ng.copy()
        done.append(f"gave '{o.name}' its own copy of the node group ('{mod.node_group.name}'), "
                    f"because {others} other user{'s' if others != 1 else ''} share"
                    f"{'' if others != 1 else 's'} '{ng.name}'")
    return mod.node_group


def _gn_insert_before_output(ng, node_type):
    """Put one node between whatever feeds the Group Output's geometry and the Group Output."""
    out_node, link = _gn_output_link(ng)
    if out_node is None or link is None:
        return None
    src, dst = link.from_socket, link.to_socket
    node = ng.nodes.new(node_type)
    node.location = (out_node.location.x, out_node.location.y - 140)
    out_node.location.x += 220
    ng.links.remove(link)
    ng.links.new(src, next(s for s in node.inputs if s.type == 'GEOMETRY'))
    ng.links.new(next(s for s in node.outputs if s.type == 'GEOMETRY'), dst)
    return node


@tool("repair_geometry_nodes", "adjust", "geometry_nodes",
      "CHECK an object's geometry-nodes setup for known problems and REPAIR the ones that have "
      "a safe fix: nothing coming out, an empty object or collection input, instances that "
      "later modifiers can't affect (adds Realize Instances), generated mesh that lost its "
      "material (adds Set Material), missing nodes, Blender's own node warnings. Says what it "
      "found, what it changed and what is left for you. Not for building a new node tree.",
      params={"object": P_obj("the object whose geometry nodes to check and repair")})
def t_repair_geometry_nodes(a, st):
    top = a["object"]
    targets = [top] + [c for c in top.children_recursive if c.type == 'MESH'][:12]
    found, done, left = 0, [], []
    seen_any = False
    for o in targets:
        for mod in [m for m in o.modifiers if m.type == 'NODES']:
            seen_any = True
            rep = _gn_report(o, mod)
            found += len(rep["problems"])
            for p in rep["problems"]:
                if p["code"] == "instances_then_modifiers":
                    ng = _gn_single_user(o, mod, done)
                    if _gn_insert_before_output(ng, "GeometryNodeRealizeInstances"):
                        done.append(f"added Realize Instances at the end of '{ng.name}', so the "
                                    "modifiers after it work on real mesh")
                    else:
                        left.append(p["text"])
                elif p["code"] == "no_material":
                    mat = next((m for m in o.data.materials if m is not None), None)
                    ng = _gn_single_user(o, mod, done)
                    node = _gn_insert_before_output(ng, "GeometryNodeSetMaterial")
                    if node is not None and mat is not None:
                        node.inputs["Material"].default_value = mat
                        done.append(f"added Set Material ('{mat.name}') at the end of "
                                    f"'{ng.name}', so what it generates has the object's "
                                    "material")
                    else:
                        left.append(p["text"])
                else:
                    advice = ""
                    if p["code"].startswith("input_empty:"):
                        advice = (" — set it: \"Set the " + p["code"].split(":", 1)[1] +
                                  f" input of the geometry nodes of {o.name} to <name>\"")
                    elif p["code"] == "heavy":
                        advice = " — lower its density or count input"
                    left.append(f"'{mod.name}' on '{o.name}': {p['text']}{advice}")
    if not seen_any:
        raise ToolError(f"'{top.name}' has no geometry-nodes modifier")
    _view_layer().update()
    if not found:
        o = next(x for x in targets if any(m.type == 'NODES' for m in x.modifiers))
        return (f"Geometry nodes of '{top.name}': no known problem found. It ends up as "
                f"{_gn_result_words(_evaluated_summary(o))}"), top
    after = ""
    if done:
        o = next(x for x in targets if any(m.type == 'NODES' for m in x.modifiers))
        after = f" It now ends up as {_gn_result_words(_evaluated_summary(o))}."
    return (f"Geometry nodes of '{top.name}': {found} problem{'s' if found != 1 else ''} found. "
            + ("Repaired: " + "; ".join(done) + "." if done else "Nothing V12 could repair "
               "safely.") + after
            + (" Left for you: " + "; ".join(left) + "." if left else "")), top
