"""The settings layer: change any value Blender itself describes.

It reads Blender's own lists of settings (objects, modifiers, materials,
lights, cameras, the scene, geometry-nodes inputs), finds the one a step
means, reads the new value in words or numbers, and flags a value that
moves the opposite way to what the step asked. Tool: change_setting.
"""

import ast
import math
import re
import traceback

import bpy

from ..core.errors import _NoFit, ServiceError, StepBlocked, ToolError
from ..core.params import P_internal, P_obj, P_str
from ..core.threads import _call_on_main
from ..core.words import _tokens
from ..core.blender import _find_object, _gn_get, _gn_set, _view_layer
from ..core.registry import tool
from ..core.units import _own_scale, _scene_unit
from ..core.describe import _color_name
from ..services.llm import _choice_result, _fmt_top, jev_ask
from ..services.libraries import _PHRASES
from .rendering import _gpu_ready


# V12's other tools each do one prepared thing. This layer is the general one. Every modifier,
# constraint, light, camera, physics body, shader node, geometry-nodes input and render option
# describes itself to scripts: its name, what it does, its range, its options. So V12 lists
# what is there, Jev picks the one a step means, and Blender sets it. Nothing is generated:
# one value of something that already exists changes, and the result says what it was before.
#
# A catalog is a list of OWNERS (a modifier, the light itself, a material's shader nodes, the
# render settings…), each with its SETTINGS as plain data, so it can cross to the planning
# thread. Running a step looks the setting up again, live, by owner key and setting id.


SETTING_CANDIDATES = 12  # how many settings Jev chooses among

_RNA_SKIP = {
    "rna_type", "name", "show_expanded", "is_active", "is_override_data",
    "use_pin_to_last", "show_in_editmode", "show_on_cage", "persistent_uid", "execution_time",
    "is_valid", "is_proxy_local", "show_group_selector", "show_manage_panel", "bake_directory",
    "bake_target", "active", "select", "use_extra_user", "use_fake_user", "tag", "is_evaluated",
    "node_group", "node_warnings", "panels", "properties", "bakes",
}
_NESTED_SKIP = {"ffmpeg", "bake", "views", "stereo_views", "view_settings", "display_settings",
                "linear_colorspace_settings", "image_user", "color_mapping", "texture_mapping",
                "cycles", "eevee", "safe_areas", "animation_data", "override_library",
                "preview", "asset_data", "library_weak_reference", "stereo",
                "cycles_visibility", "lightgroup"}
_KIND_WORDS = {"modifier": "the modifier", "nodes": "the node group of modifier",
               "constraint": "the constraint", "data": "the light or camera itself",
               "object": "the object itself", "rigid_body": "the rigid-body physics",
               "material": "the material", "render": "the render settings",
               "cycles": "the Cycles settings", "eevee": "the EEVEE settings",
               "color": "the colour management", "world": "the world"}
_ID_KINDS = {"Object": "object", "Collection": "collection", "Material": "material",
             "Image": "image"}
_OBJECT_PROPS = {"hide_render", "hide_viewport", "hide_select", "display_type", "show_wire",
                 "show_in_front", "show_name", "show_bounds", "color", "pass_index",
                 "visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter", "visible_shadow", "is_shadow_catcher", "is_holdout"}


def _is_id_type(rna_type):
    b = rna_type
    while b is not None:
        if b.identifier == "ID":
            return True
        b = b.base
    return False


_NO_SUCH_OPTION = "__v12_no_such_option__"


def _enum_items(owner, p, now):
    """The options of an option list as they can be chosen NOW: [[identifier, name]].

    The list's own description is not enough. Blender fills some lists in while it runs (the
    render engines that are installed, the view transforms of the display, the looks of the
    view transform in use: their description holds one stub), and offers fewer options than
    described for others (a constraint's spaces on an object, a file format's colour depths).
    Asking for an option that cannot exist changes nothing and makes Blender name the ones
    that do."""
    described = [[e.identifier, e.name or e.identifier] for e in p.enum_items]
    live = []
    try:
        setattr(owner, p.identifier, _NO_SUCH_OPTION)
    except TypeError as e:
        m = re.search(r"not found in \((.*)\)\s*$", str(e), re.S)
        if m and m.group(1).strip():
            try:
                live = [str(x) for x in ast.literal_eval("(" + m.group(1) + ",)")]
            except (ValueError, SyntaxError):
                live = []
    except Exception:
        return described
    else:  # (never seen: an option list that takes any text) put it back
        try:
            setattr(owner, p.identifier, now)
        except Exception:
            pass
        return described
    if not live:
        return described
    names = dict(described)
    out = []
    for ident in live:
        name = names.get(ident)
        if not name:
            try:
                name = bpy.types.UILayout.enum_item_name(owner, p.identifier, ident)
            except Exception:
                name = ""
            name = name or (ident.replace("_", " ").title() if ident.isupper() else ident)
        out.append([ident, name])
    return out


def _rna_settings(owner, out, path="", label="", depth=0, only=None, skip=(), max_depth=2):
    """Append every setting of an RNA struct that can be changed: numbers, on/off switches,
    options, vectors, colours, text, and links to an object / collection / material / image.
    Goes into its sub-structures (a camera's depth of field, cloth settings)."""
    try:
        props = owner.bl_rna.properties
    except AttributeError:
        return out
    for p in props:
        ident = p.identifier
        if ident in _RNA_SKIP or ident in skip or p.is_hidden or \
                ident.startswith(("open_", "bl_", "ui_", "is_")):
            continue
        if only is not None and depth == 0 and ident not in only:
            continue
        try:
            val = getattr(owner, ident)
        except Exception:
            continue
        name = (label + " > " if label else "") + (p.name or ident.replace("_", " ").title())
        s = {"id": path + ident, "name": name, "desc": (p.description or "").strip(),
             "sub": getattr(p, "subtype", "NONE")}
        t = p.type
        if t == 'POINTER':
            ft = p.fixed_type
            if ft is not None and _is_id_type(ft):
                kind = _ID_KINDS.get(ft.identifier)
                if kind is None or p.is_readonly:
                    continue
                s.update(kind=kind, raw=val.name if val is not None else "")
            else:
                if val is not None and depth < max_depth and ident not in _NESTED_SKIP and \
                        "Curve" not in (ft.identifier if ft is not None else ""):
                    _rna_settings(val, out, path + ident + ".", name, depth + 1,
                                  max_depth=max_depth)
                continue
        elif p.is_readonly:
            continue
        elif t in ('FLOAT', 'INT'):
            n = getattr(p, "array_length", 0)
            if n:
                if n not in (2, 3, 4):
                    continue
                s.update(kind="color" if p.subtype in ('COLOR', 'COLOR_GAMMA') else "vector",
                         raw=[float(x) for x in val], len=n)
                default = [float(x) for x in p.default_array]
            else:
                s.update(kind="integer" if t == 'INT' else "number", raw=val)
                default = p.default
            s.update(min=float(p.hard_min), max=float(p.hard_max), default=default,
                     soft=[float(p.soft_min), float(p.soft_max)])
        elif t == 'BOOLEAN':
            if getattr(p, "array_length", 0):
                continue
            s.update(kind="bool", raw=bool(val), default=bool(p.default))
        elif t == 'ENUM':
            if p.is_enum_flag:
                continue
            items = _enum_items(owner, p, val)
            if not items:
                continue
            s.update(kind="enum", raw=val, items=items, default=p.default)
        elif t == 'STRING':
            s.update(kind="text", raw=val, default=p.default)
        else:
            continue
        out.append(s)
    return out


_SOCKET_KINDS = {"VALUE": "number", "INT": "integer", "BOOLEAN": "bool", "VECTOR": "vector",
                 "RGBA": "color", "STRING": "text", "OBJECT": "object",
                 "COLLECTION": "collection", "MATERIAL": "material", "IMAGE": "image",
                 "ROTATION": "vector", "MENU": "text"}
_NODE_BASE = set()


def _socket_setting(sock_type, value, s):
    """Fill kind/raw for a node socket or a geometry-nodes input of this type; False if V12
    doesn't change that kind of value."""
    kind = _SOCKET_KINDS.get(sock_type)
    if kind is None:
        return False
    if kind in ("vector", "color"):
        try:
            raw = [float(x) for x in value]
        except TypeError:
            return False
        s.update(kind=kind, raw=raw, len=len(raw))
        if sock_type == "ROTATION":
            s["sub"] = "EULER"
    elif kind in _ID_KINDS.values():
        s.update(kind=kind, raw=value.name if value is not None else "")
    elif kind == "bool":
        s.update(kind=kind, raw=bool(value))
    elif kind == "text":
        s.update(kind=kind, raw="" if value is None else str(value))
    else:
        s.update(kind=kind, raw=value)
    return True


def _node_settings(tree, out):
    """Every value inside a node tree that isn't driven by a link: the unconnected inputs of
    each node (a Principled shader's Roughness, a Noise texture's Scale, a scatter's Density)
    and each node's own options. Changing one never rewires anything."""
    if not _NODE_BASE:
        _NODE_BASE.update(bpy.types.Node.bl_rna.properties.keys())
    for node in tree.nodes:
        if node.mute or node.type in ('FRAME', 'REROUTE', 'GROUP_INPUT', 'GROUP_OUTPUT'):
            continue
        nlabel = node.label or node.name
        for sock in node.inputs:
            if sock.is_linked or not sock.enabled or sock.hide_value or \
                    not hasattr(sock, "default_value"):
                continue
            s = {"id": f"node:{node.name}|in:{sock.identifier}", "name": f"{nlabel} > {sock.name}",
                 "desc": (getattr(sock, "description", "") or "").strip(), "sub": "NONE"}
            if not _socket_setting(sock.type, sock.default_value, s):
                continue
            dv = sock.bl_rna.properties.get("default_value")
            if dv is not None and s["kind"] in ("number", "integer", "vector", "color"):
                s.update(min=float(dv.hard_min), max=float(dv.hard_max),
                         soft=[float(dv.soft_min), float(dv.soft_max)])
                if s.get("sub") == "NONE":
                    s["sub"] = dv.subtype
            out.append(s)
        own = _rna_settings(node, [], label=nlabel, skip=_NODE_BASE, max_depth=0)
        for s in own:
            s["id"] = f"node:{node.name}|prop:{s['id']}"
        out += own
    return out


# --- geometry-nodes inputs (the values shown on the modifier) -----------------------------------


def _gn_input_used(mod, ident):
    try:
        return bool(mod.is_input_used(ident))
    except Exception:
        return True


def _gn_inputs(mod, out):
    ng = mod.node_group
    if ng is None:
        return out
    for it in ng.interface.items_tree:
        if it.item_type != 'SOCKET' or it.in_out != 'INPUT' or \
                it.socket_type == 'NodeSocketGeometry' or getattr(it, "hide_in_modifier", False):
            continue
        st_ = it.socket_type[len("NodeSocket"):]
        sock_type = next((k for k, pre in (
            ("VALUE", "Float"), ("INT", "Int"), ("BOOLEAN", "Bool"), ("VECTOR", "Vector"),
            ("RGBA", "Color"), ("STRING", "String"), ("OBJECT", "Object"),
            ("COLLECTION", "Collection"), ("MATERIAL", "Material"), ("IMAGE", "Image"),
            ("ROTATION", "Rotation"), ("MENU", "Menu")) if st_.startswith(pre)), None)
        if sock_type is None:
            continue
        try:
            val = _gn_get(mod, it.identifier)
        except Exception:
            continue
        s = {"id": f"input:{it.identifier}", "name": it.name,
             "desc": (it.description or "").strip(), "sub": getattr(it, "subtype", "NONE"),
             "used": _gn_input_used(mod, it.identifier)}
        if not _socket_setting(sock_type, val, s):
            continue
        if s["kind"] in ("number", "integer"):
            s.update(min=float(getattr(it, "min_value", -1e38)),
                     max=float(getattr(it, "max_value", 1e38)),
                     default=getattr(it, "default_value", None))
        out.append(s)
    return out


# --- owners --------------------------------------------------------------------------------


_SETTINGS_SCENE = [None]  # the Settings benchmark reads its own throwaway scene, not the user's


def _owner_parts(key):
    """'Table|modifier:Bevel' -> ('Table', 'modifier', 'Bevel'); '|render' -> ('', 'render', '')."""
    obj_name, _, rest = key.partition("|")
    kind, _, name = rest.partition(":")
    return obj_name, kind, name


def _owner_target(key):
    """The live thing an owner key means: ('rna', struct) | ('gn', modifier) | ('tree', tree).
    Raises ToolError if it is gone."""
    obj_name, kind, name = _owner_parts(key)
    sc = _SETTINGS_SCENE[0] or bpy.context.scene
    if not obj_name:
        if kind == "render":
            return "rna", sc.render
        if kind == "cycles" and hasattr(sc, "cycles"):
            return "rna", sc.cycles
        if kind == "eevee":
            return "rna", sc.eevee
        if kind == "color":
            return "rna", sc.view_settings
        if kind == "world" and sc.world is not None and sc.world.node_tree is not None:
            return "tree", sc.world.node_tree
        raise ToolError(f"The scene has no '{kind}' settings")
    o = _find_object(obj_name)
    if o is None:
        raise ToolError(f"Object '{obj_name}' not found")
    if kind == "object":
        return "rna", o
    if kind == "data" and o.data is not None:
        return "rna", o.data
    if kind == "rigid_body" and o.rigid_body is not None:
        return "rna", o.rigid_body
    if kind in ("modifier", "nodes"):
        m = o.modifiers.get(name)
        if m is None:
            raise ToolError(f"'{o.name}' has no modifier named '{name}' (any more)")
        if kind == "nodes":
            if m.type != 'NODES' or m.node_group is None:
                raise ToolError(f"Modifier '{name}' of '{o.name}' has no node group")
            return "tree", m.node_group
        return ("gn" if m.type == 'NODES' else "rna"), m
    if kind == "constraint":
        c = o.constraints.get(name)
        if c is None:
            raise ToolError(f"'{o.name}' has no constraint named '{name}' (any more)")
        return "rna", c
    if kind == "material":
        mat = bpy.data.materials.get(name)
        if mat is None or mat.node_tree is None:
            raise ToolError(f"Material '{name}' has no shader nodes to change")
        return "tree", mat.node_tree
    raise ToolError(f"'{o.name}' has no {kind.replace('_', ' ')} settings")


def _mark_switched_off(sets):
    """Mark the settings that do nothing while the switch that turns them on is off:
    s['off_by'] = that switch's name. Blender names those switches 'use_…' after what they
    turn on: 'use_constant_offset' for 'constant_offset_displace', 'use_dof' for everything
    in 'dof.'. (Found in the second real Settings run: Jev doubled the array's Constant Offset,
    which is off on a new Array modifier, so nothing would have moved.) Only settings that
    take a value are marked: among on/off settings the names mislead too often."""
    groups = {}
    for s in sets:
        if s["id"].startswith(("input:", "node:")):
            continue
        st, _, leaf = s["id"].rpartition(".")
        groups.setdefault(st, []).append((leaf, s))
    for st, items in groups.items():
        whole = st.rpartition(".")[2]
        switches = [(leaf[4:], s) for leaf, s in items
                    if s["kind"] == "bool" and leaf.startswith("use_")]
        for leaf, s in items:
            if s["kind"] == "bool":
                continue
            for p, sw in switches:
                if (len(p) >= 4 and set(p.split("_")) <= set(leaf.split("_"))) or \
                        (whole and p == whole):
                    if not sw["raw"]:
                        s["off_by"] = sw["name"]
                    break
    return sets


def _owner_settings(key):
    how, target = _owner_target(key)
    _, kind, _ = _owner_parts(key)
    if how == "tree":
        return _node_settings(target, [])
    if how == "gn":
        return _gn_inputs(target, _rna_settings(target, [], only={"show_viewport", "show_render"}))
    if kind == "object":
        return _rna_settings(target, [], only=_OBJECT_PROPS, max_depth=0)
    if kind == "render":
        return _mark_switched_off(_rna_settings(target, [], max_depth=1))
    return _mark_switched_off(_rna_settings(target, []))


def _type_words(rna_struct):
    return (rna_struct.bl_rna.name or rna_struct.bl_rna.identifier).strip()


def _settings_catalog(obj_name=""):
    """Main thread. Everything on this object — or, with no object, on the scene — that has
    settings: [{key, label, settings, shared}]. A parent also offers what is on its mesh
    children, so 'the bevel of Car' works on an imported model. shared: a sentence, when
    changing this owner changes other objects too (a material or node group they also use)."""
    owners = []

    def add(key, label, short, shared=""):
        # label: with hints, for matching the step's words. short: what Jev and the plan are
        # shown, and it always says which object the thing is on.
        try:
            sets = _owner_settings(key)
        except ToolError:
            return
        except Exception:
            traceback.print_exc()
            return
        if sets:
            owners.append({"key": key, "label": label, "short": short, "settings": sets,
                           "shared": shared})
    if not obj_name:
        sc = _SETTINGS_SCENE[0] or bpy.context.scene
        add("|render", "the scene's render and output settings (resolution, frame rate, film, "
                       "file format)", "the scene's render and output settings")
        if sc.render.engine == 'CYCLES':
            add("|cycles", "the Cycles render engine's settings (samples, denoising, light "
                           "bounces)", "the Cycles render engine")
        elif sc.render.engine.startswith('BLENDER_EEVEE'):
            add("|eevee", "the EEVEE render engine's settings (samples, shadows, raytracing)",
                "the EEVEE render engine")
        add("|color", "the scene's colour management (view transform, look, exposure, gamma)",
            "the scene's colour management")
        add("|world", "the world's shader nodes (background colour and strength)",
            "the world background")
        return owners
    top = _find_object(obj_name)
    if top is None:
        return owners
    targets = [top] + [c for c in top.children_recursive if c.type == 'MESH'][:12]
    mats = {}
    for o in targets:
        of = "" if o is top else f" of its part '{o.name}'"
        on = f" of '{o.name}'" + ("" if o is top else f" (a part of '{top.name}')")
        for m in o.modifiers:
            if m.type == 'NODES':
                g = m.node_group.name if m.node_group else "none"
                add(f"{o.name}|modifier:{m.name}",
                    f"the Geometry Nodes modifier '{m.name}'{of} (node group '{g}'): the "
                    "inputs shown on the modifier",
                    f"the geometry-nodes modifier '{m.name}'{on}")
                if m.node_group is not None:
                    n = m.node_group.users
                    add(f"{o.name}|nodes:{m.name}",
                        f"INSIDE the geometry-nodes group '{g}' of modifier '{m.name}'{of}: "
                        "values on its nodes that aren't exposed as inputs",
                        f"the inside of the node group '{g}' (geometry-nodes modifier "
                        f"'{m.name}'{on})",
                        f"the node group '{g}' has {n} users; this changes it for all of them"
                        if n > 1 else "")
            else:
                kind = _type_words(m).replace(' Modifier', '')
                add(f"{o.name}|modifier:{m.name}", f"the {kind} modifier '{m.name}'{of}",
                    f"the {kind} modifier '{m.name}'{on}")
        for c in o.constraints:
            add(f"{o.name}|constraint:{c.name}", f"the {_type_words(c)} '{c.name}'{of}",
                f"the {_type_words(c)} '{c.name}'{on}")
        if o.type == 'LIGHT':
            add(f"{o.name}|data", f"the light '{o.name}' itself ({o.data.type.lower()} light: "
                                  "strength, colour, size, shadows)",
                f"the {o.data.type.lower()} light '{o.name}'")
        elif o.type == 'CAMERA':
            add(f"{o.name}|data", f"the camera '{o.name}' itself (lens, sensor, clipping, depth "
                                  "of field)", f"the camera '{o.name}'")
        if o.rigid_body is not None:
            add(f"{o.name}|rigid_body", f"the rigid-body physics of '{o.name}' (mass, friction, "
                                        "bounciness)", f"the rigid-body physics of '{o.name}'")
        add(f"{o.name}|object", f"the object '{o.name}' itself (visibility in viewport and "
                                "renders, display, what rays see it)",
            f"the object '{o.name}' itself")
        if o.type == 'MESH':
            for sl in o.material_slots:
                if sl.material is not None:
                    mats.setdefault(sl.material, on)
    for mat, on in list(mats.items())[:8]:
        if mat.node_tree is not None:
            add(f"{top.name}|material:{mat.name}",
                f"the shader nodes of the material '{mat.name}' (roughness, metallic, colours, "
                "texture scales…)", f"the material '{mat.name}'{on}",
                f"the material '{mat.name}' is used in {mat.users} places; this changes it in "
                "all of them" if mat.users > 1 else "")
    return owners


# --- showing and parsing values ----------------------------------------------------------------


def _show_value(s, raw=None):
    """A setting's value the way a person would say it (angles in degrees, on/off, names)."""
    v = s["raw"] if raw is None else raw
    k, sub = s["kind"], s.get("sub", "NONE")
    if k in ("number", "integer"):
        if sub == "ANGLE":
            return f"{math.degrees(v):.4g}°"
        if sub == "DISTANCE":
            return f"{v:.4g} m"
        if sub == "DISTANCE_CAMERA":
            return f"{v:.4g} mm"
        if sub == "PERCENTAGE":
            return f"{v:.4g}%"
        return f"{v:.4g}" if k == "number" else str(int(v))
    if k == "bool":
        return "on" if v else "off"
    if k == "enum":
        return next((n for i, n in s.get("items", []) if i == v), str(v))
    if k == "vector":
        vals = [math.degrees(x) for x in v] if sub in ("EULER", "ANGLE") else v
        return "(" + ", ".join(f"{x:.4g}" for x in vals) + ")" + \
            ("°" if sub in ("EULER", "ANGLE") else "")
    if k == "color":
        return f"{_color_name(v[:3])} ({', '.join(f'{x:.2f}' for x in v[:3])})"
    if k in _ID_KINDS.values():
        return f"'{v}'" if v else "(none)"
    return repr(v)


_NAMED_RGB = {"white": (1, 1, 1), "black": (0, 0, 0), "red": (0.8, 0.02, 0.02),
              "green": (0.05, 0.6, 0.08), "blue": (0.03, 0.12, 0.8), "yellow": (0.9, 0.8, 0.05),
              "orange": (0.9, 0.35, 0.03), "purple": (0.4, 0.05, 0.6), "pink": (0.9, 0.3, 0.5),
              "cyan": (0.05, 0.7, 0.8), "brown": (0.25, 0.12, 0.05), "grey": (0.4, 0.4, 0.4),
              "gray": (0.4, 0.4, 0.4), "warm white": (1.0, 0.85, 0.7),
              "cool white": (0.8, 0.9, 1.0)}
_NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_LENGTHS = {"mm": 0.001, "cm": 0.01, "m": 1.0, "km": 1000.0, "in": 0.0254, "inch": 0.0254,
            "inches": 0.0254, "ft": 0.3048, "feet": 0.3048}


def _relative_factor(text):
    """'x2', '2x', 'double', 'half', '+20%', '-5%' -> the factor to multiply by; else None."""
    t = str(text).strip().lower().replace("×", "x")
    word = {"double": 2.0, "twice": 2.0, "triple": 3.0, "half": 0.5, "halve": 0.5,
            "quarter": 0.25}.get(t)
    if word is not None:
        return word
    m = re.fullmatch(rf"(?:x|\*)\s*({_NUM})|({_NUM})\s*x", t)
    if m:
        return float(m.group(1) or m.group(2))
    m = re.fullmatch(rf"([-+])\s*({_NUM})\s*%", t)
    if m:
        return 1 + (1 if m.group(1) == "+" else -1) * float(m.group(2)) / 100
    return None


def _parse_number(s, text, cur):
    """'0.05', '5 cm', '45 deg', '50%', 'x2', '+10%', 'double', 'half' -> a number in Blender's
    own unit for this setting. Raises ValueError with a readable reason."""
    t = text.strip().lower().replace("×", "x")
    t = re.sub(r"^f\s*/?\s*(?=[\d.])", "", t)  # an f-stop: 'f/2.8'
    sub = s.get("sub", "NONE")
    f = _relative_factor(t)
    if f is not None:
        return cur * f
    m = re.fullmatch(rf"({_NUM})\s*([a-z°%]*)\.?", t)
    if not m:
        raise ValueError(f"'{text}' isn't a number")
    v, unit = float(m.group(1)), m.group(2)
    if unit in ("deg", "degree", "degrees", "°"):
        return math.radians(v) if sub in ("ANGLE", "EULER") else v
    if unit in ("rad", "radians"):
        return v if sub in ("ANGLE", "EULER") else math.degrees(v)
    if unit == "%":
        return v if sub == "PERCENTAGE" else v / 100.0
    if unit in _LENGTHS:
        # a camera's focal length and sensor size are kept in millimetres, not metres
        return v * (_LENGTHS[unit] * (1000.0 if sub == "DISTANCE_CAMERA" else 1.0))
    if unit in ("s", "sec", "secs", "second", "seconds") and sub == "TIME":
        # a setting kept in frames: '2 seconds' is 2 x the frame rate, not frame 2
        r = (_SETTINGS_SCENE[0] or bpy.context.scene).render
        return v * r.fps / (r.fps_base or 1.0)
    if unit and unit not in ("w", "watt", "watts", "px", "pixels", "frames", "fps", "samples",
                             "kg", "s", "sec", "secs", "second", "seconds", "k"):
        raise ValueError(f"'{text}': don't know the unit '{unit}'")
    if sub in ("ANGLE", "EULER"):
        return math.radians(v)  # people say angles in degrees
    return v


def _parse_setting_value(s, text):
    """The text of a value -> (the Python value Blender takes, how to say it, notes). Checked
    against what the setting is: its kind, range and options. Raises ValueError."""
    text = str(text).strip()
    k, notes = s["kind"], []
    if text == "":
        raise ValueError("no value given")
    low = text.lower()
    if k in ("number", "integer"):
        v = _parse_number(s, text, float(s["raw"]))
        lo, hi = s.get("min", -1e38), s.get("max", 1e38)
        if v < lo or v > hi:
            v = min(hi, max(lo, v))
            notes.append("limited to what Blender allows")
        slo, shi = s.get("soft") or (lo, hi)
        if (v < slo or v > shi) and shi > slo:
            # Blender's sliders stop here for a reason: 11 subdivision levels or a count of a
            # million is allowed, and freezes Blender. Counts and levels stay in that range.
            usual = f"{_show_value(s, slo)} to {_show_value(s, shi)}"
            if k == "integer":
                v = min(shi, max(slo, v))
                notes.append(f"kept within Blender's usual range ({usual}); go beyond it by hand")
            else:
                notes.append(f"beyond Blender's usual range ({usual})")
        v = int(round(v)) if k == "integer" else float(v)
        return v, _show_value(s, v), notes
    if k == "bool":
        if low in ("toggle", "switch", "flip", "invert"):
            v = not s["raw"]
        elif low in ("on", "true", "yes", "1", "enable", "enabled", "show", "shown"):
            v = True
        elif low in ("off", "false", "no", "0", "disable", "disabled", "hide", "hidden", "none"):
            v = False
        else:
            raise ValueError(f"'{text}' isn't on or off")
        return v, _show_value(s, v), notes
    if k == "enum":
        want = re.sub(r"[^a-z0-9]+", " ", low).strip()
        for ident, name in s["items"]:
            if want in (ident.lower(), re.sub(r"[^a-z0-9]+", " ", name.lower()).strip(),
                        ident.lower().replace("_", " ")):
                return ident, name, notes
        # 'high contrast' among 'AgX - High Contrast', 'AgX - Very High Contrast', 'AgX - Medium
        # High Contrast': the option that says those words and the fewest others
        wt = set(want.split())
        close = []
        for ident, name in s["items"]:
            ot = set(re.sub(r"[^a-z0-9]+", " ", f"{name} {ident}".lower()).split())
            if wt and wt <= ot:
                close.append((len(set(re.sub(r"[^a-z0-9]+", " ", name.lower()).split())),
                              ident, name))
        close.sort()
        if close and (len(close) == 1 or close[0][0] < close[1][0]):
            return close[0][1], close[0][2], notes
        # 'wireframe' for 'Wire', 'ortho' for 'Orthographic': one option's name begins the
        # word, or the word begins one option's name — and only one option does
        if len(want) >= 4:
            begins = [(ident, name) for ident, name in s["items"]
                      for n in [re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()]
                      if len(n) >= 4 and (want.startswith(n) or n.startswith(want))]
            if len(begins) == 1:
                return begins[0][0], begins[0][1], notes
        if len(s["items"]) == 1:
            raise ValueError(f"it has only one option here ({s['items'][0][1]})")
        raise ValueError(f"'{text}' isn't one of its options: " +
                         ", ".join(n for _, n in s["items"][:14]))
    if k in ("vector", "color"):
        n = s.get("len", 3)
        if k == "color":
            hexm = re.fullmatch(r"#?([0-9a-f]{6})", low)
            if hexm:
                vals = [int(hexm.group(1)[i:i + 2], 16) / 255 for i in (0, 2, 4)]
            elif low in _NAMED_RGB:
                vals = list(_NAMED_RGB[low])
            else:
                vals = [float(x) for x in re.findall(_NUM, text)]
                if len(vals) < 3:
                    raise ValueError(f"'{text}' isn't a colour (r, g, b from 0 to 1, a hex "
                                     "code or a plain colour name)")
                if max(vals[:3]) > 1.0 and max(vals[:3]) <= 255.0:
                    vals = [x / 255.0 for x in vals]
            vals = [min(1.0, max(0.0, x)) for x in vals[:3]]
            if n == 4:
                vals.append(float(s["raw"][3]) if len(s["raw"]) > 3 else 1.0)
        else:
            f = _relative_factor(text)
            if f is not None:   # 'twice as far apart': (1, 0, 0) -> (2, 0, 0), not (2, 2, 2)
                return ([float(x) * f for x in s["raw"]],
                        _show_value(s, [float(x) * f for x in s["raw"]]), notes)
            vals = [float(x) for x in re.findall(_NUM, text)]
            if len(vals) == 1:
                vals = vals * n
            if len(vals) != n:
                raise ValueError(f"'{text}' isn't {n} numbers")
            if s.get("sub") in ("EULER", "ANGLE"):
                vals = [math.radians(x) for x in vals]
            else:
                um = re.search(r"\b(mm|cm|km|m|inches|inch|in|feet|ft)\b", low)
                if um:
                    vals = [x * _LENGTHS[um.group(1)] for x in vals]
        return vals, _show_value(s, vals), notes
    if k in _ID_KINDS.values():
        if low in ("none", "nothing", "empty", "clear", "''", '""'):
            return None, "(none)", notes
        coll = {"object": bpy.data.objects, "collection": bpy.data.collections,
                "material": bpy.data.materials, "image": bpy.data.images}[k]
        name = text.strip("'\"")
        hit = coll.get(name) or next((x for x in coll if x.name.lower() == name.lower()), None)
        if hit is None:
            raise ValueError(f"there is no {k} named '{name}'")
        return hit, f"'{hit.name}'", notes
    return text, repr(text), notes


def _apply_setting(key, sid, value):
    """Set one setting, live. Returns nothing; raises ToolError."""
    how, target = _owner_target(key)
    try:
        if sid.startswith("input:"):
            _gn_set(target, sid[6:], value)
        elif sid.startswith("node:"):
            nname, _, rest = sid[5:].partition("|")
            node = target.nodes.get(nname)
            if node is None:
                raise ToolError(f"The node '{nname}' is gone")
            what, _, ident = rest.partition(":")
            if what == "in":
                sock = next((x for x in node.inputs if x.identifier == ident), None)
                if sock is None:
                    raise ToolError(f"The node '{nname}' has no input '{ident}' any more")
                sock.default_value = value
            else:
                setattr(node, ident, value)
        else:
            owner = target
            *walk, last = sid.split(".")
            for a in walk:
                owner = getattr(owner, a)
            setattr(owner, last, value)
    except (TypeError, ValueError, AttributeError, RuntimeError) as e:
        raise ToolError(f"Blender refused that value: {e}")
    idb = getattr(target, "id_data", None)
    if idb is not None:
        try:
            idb.update_tag()
        except Exception:
            pass
    _view_layer().update()


# --- which setting do the words mean? ------------------------------------------------------------


_SYN = {
    "strength": "energy power", "power": "energy strength", "energy": "power strength",
    "brightness": "strength energy power emission", "bright": "strength energy power",
    "brighter": "strength energy power", "dimmer": "strength energy power",
    "intensity": "strength energy power", "wattage": "energy power strength",
    "size": "scale radius size", "bigger": "scale radius size", "smaller": "scale radius size",
    "thick": "thickness width", "thicker": "thickness width", "thinner": "thickness width",
    "amount": "count density amount factor", "number": "count number levels segments",
    "copies": "count", "smooth": "levels segments subdivision", "smoother": "levels segments",
    "smoothness": "levels segments roughness", "round": "segments width", "rounder": "segments",
    "glossy": "roughness", "glossier": "roughness", "shiny": "roughness specular",
    "shinier": "roughness specular", "shininess": "roughness specular",
    "glossiness": "roughness specular", "gloss": "roughness specular",
    "roundness": "segments", "many": "count density", "stronger": "influence strength factor",
    "weaker": "influence strength factor", "strong": "influence strength factor",
    "stiff": "stiffness tension bending", "stiffer": "stiffness tension bending",
    "far": "clip end distance", "farther": "clip end distance", "wider": "width angle size",
    "narrow": "angle size spot", "narrower": "angle size spot", "contrasty": "look contrast",
    "matte": "roughness", "rough": "roughness",
    "rougher": "roughness", "metal": "metallic", "metallic": "metallic",
    "transparent": "transparent alpha transmission film", "transparency": "alpha transmission",
    "see": "alpha transmission", "blur": "blur dof depth field motion fstop aperture",
    "focus": "focus dof depth field distance", "zoom": "focal length lens",
    "lens": "focal length lens", "dense": "density", "denser": "density", "sparser": "density",
    "sparse": "density", "background": "film transparent world background",
    "quality": "samples", "noise": "samples denoise denoising noise", "grain": "samples",
    "hide": "hide viewport render visible disable show", "hidden": "hide viewport render",
    "visible": "hide viewport render visible show", "shadow": "shadow soft size",
    "shadows": "shadow soft size", "soft": "shadow soft size radius", "softer": "shadow soft size",
    "heavy": "mass", "heavier": "mass", "lighter": "mass", "weight": "mass",
    "bouncy": "restitution bounciness", "bouncier": "restitution bounciness",
    "slippery": "friction", "colour": "color", "tint": "color", "format": "file format",
    "resolution": "resolution", "fps": "fps", "rate": "fps", "framerate": "fps",
    "angle": "angle", "spread": "spot size",
    "exposure": "exposure", "contrast": "look", "look": "look", "glow": "emission strength",
    # (0.19.2, after 'the render width' missed 'Resolution X' on a step never tried before)
    "width": "x horizontal", "wide": "x horizontal", "height": "y vertical",
    "tall": "y vertical height", "taller": "y vertical height", "high": "y vertical height",
}


def _rank_settings(catalog, of_words, setting_words, k=SETTING_CANDIDATES):
    """The shortlist Jev chooses from: [(score, owner, setting)], best first.

    First the settings whose own names or descriptions fit the words (plain word matching
    against what Blender calls them; Jev does the judging). Then, while there is room, the
    other settings of the thing the step names ('the bevel', 'the light', 'the material'), in
    Blender's own order — so a step that describes an EFFECT ('rounder', 'shinier', 'three
    times as many') still puts the setting behind it in front of Jev, though no word of it
    matches."""
    words = " " + re.sub(r"[^a-z0-9]+", " ", (setting_words or "").lower()) + " "
    for phrase, means in _PHRASES.items():
        ph = " " + re.sub(r"[^a-z0-9]+", " ", phrase) + " "
        if ph in words:
            words = words.replace(ph, f" {means} ")
    q = list(dict.fromkeys(_tokens(words)))
    syn = [w for t in q for w in _tokens(_SYN.get(t, "")) if w not in q]
    q_of = _tokens(of_words)
    kinds = {"colour": "color", "color": "color", "object": "object", "material": "material",
             "collection": "collection", "image": "image"}
    scored, owners = [], []
    for owner in catalog:
        label_t = set(_tokens(owner["label"].split(": ")[0]))
        own = sum(1 for t in q_of if t in label_t)
        if own:
            owners.append((own, owner))
        for s in owner["settings"]:
            name_t, id_t = set(_tokens(s["name"])), set(_tokens(s["id"].replace("_", " ")))
            desc_t = set(_tokens(s["desc"]))

            def hit(t, w):
                return w * (3 if t in name_t else 2 if t in id_t else 1 if t in desc_t else 0)
            by_syn = sum(hit(t, 0.5) for t in syn)
            score = sum(hit(t, 1.0) for t in q) + by_syn
            if not q:  # the step put everything into what it belongs to
                score = sum(hit(t, 0.7) for t in q_of)
            if score <= 0:
                continue
            score += sum(0.7 for t in q_of if t in name_t)  # 'of' words that name the setting
            score += sum(1.0 for t in q if kinds.get(t) == s["kind"])  # 'the rock OBJECT'
            if q and set(q) == set(_tokens(s["name"].split(" > ")[-1])):
                score += 4  # the words ARE its name
            score = score * (1 + 0.6 * own) + 0.3 * own
            if s.get("used") is False:
                score *= 0.5
            scored.append([score, by_syn * (1 + 0.6 * own), owner, s, own])
    if owners:  # the step named the thing: the same word on OTHER things counts for much less
        for x in scored:
            if not x[4]:
                x[0] *= 0.4
                x[1] *= 0.4
    scored.sort(key=lambda x: -x[0])
    # A word that fits a dozen settings literally ('weight' on cloth: twelve 'Effector
    # Weights') must not push out the one it MEANS ('Mass'): a few places are kept for the
    # best matches by meaning.
    keep = max(1, k - 3)
    ranked = [(x[0], x[2], x[3]) for x in scored[:keep]]
    rest = sorted(scored[keep:], key=lambda x: -x[1])
    ranked += [(x[0], x[2], x[3]) for x in rest[:3] if x[1] > 0]
    ranked += [(x[0], x[2], x[3]) for x in scored[keep:] if x not in rest[:3] or x[1] <= 0][
        :max(0, k - len(ranked))]
    ranked.sort(key=lambda x: -x[0])
    have = {(o["key"], s["id"]) for _, o, s in ranked}
    for _, owner in sorted(owners, key=lambda x: -x[0]):
        # modifier inputs before the inside of their node group; switches last
        for s in sorted(owner["settings"],
                        key=lambda s: s["id"] in ("show_viewport", "show_render")):
            if len(ranked) >= k:
                break
            if (owner["key"], s["id"]) not in have:
                have.add((owner["key"], s["id"]))
                ranked.append((0.01, owner, s))
    return ranked


def _takes_words(s):
    """What kind of value a setting takes, in a few words: Jev can't tell that 'wireframe' is
    an option of 'Display As', or that 'warm white' can't be a temperature, unless it is told."""
    k, sub = s["kind"], s.get("sub", "NONE")
    if k in ("number", "integer"):
        what = ("an angle" if sub == "ANGLE" else "a length" if sub == "DISTANCE" else
                "a length in millimetres" if sub == "DISTANCE_CAMERA" else
                "a percentage" if sub == "PERCENTAGE" else
                "a whole number" if k == "integer" else "a number")
        lo, hi = s.get("soft") or (s.get("min", -1e38), s.get("max", 1e38))
        if lo < hi and abs(lo) < 1e5 and abs(hi) < 1e5:
            what += f", usually {_show_value(s, lo)} to {_show_value(s, hi)}"
        return what
    if k == "bool":
        return "on or off"
    if k == "enum":
        names = [n for _, n in s.get("items", [])]
        return "one of: " + ", ".join(names[:8]) + (f" and {len(names) - 8} more"
                                                    if len(names) > 8 else "")
    if k == "color":
        return "a colour"
    if k == "vector":
        return f"{s.get('len', 3)} numbers"
    if k in _ID_KINDS.values():
        return ("an " if k[0] in "aeiou" else "a ") + k
    return "text"


def _setting_line(owner, s):
    """One candidate, as Jev reads it: the setting's own name first (twelve lines that all
    begin with the same owner are hard to tell apart), then what it is on — always down to
    the object, so 'the material of Table' can be recognised in the material 'Oak' — then
    what it does, what it takes and its value now."""
    *under, leaf = s["name"].split(" > ")
    where = ""
    if under:
        where = (f" (on the node {under[-1]})" if s["id"].startswith("node:") else
                 f" (under {' > '.join(under)})")
    desc = s["desc"].rstrip(".")
    return (f"'{leaf}'{where} of {owner.get('short') or owner['label']}" +
            (f": {desc}" if desc else "") + f". Takes {_takes_words(s)}; now {_show_value(s)}" +
            (" (the node tree doesn't use it)" if s.get("used") is False else "") +
            (f" (does nothing now: '{s['off_by']}' is off)" if s.get("off_by") else ""))


def _value_words(value):
    """'x2' -> '2 times what it is now': the value as the step means it, for Jev."""
    t = str(value or "").strip()
    low = t.lower().replace("×", "x")
    m = re.fullmatch(rf"(?:x|\*)\s*({_NUM})|({_NUM})\s*x", low)
    if m:
        return f"{m.group(1) or m.group(2)} times what it is now"
    m = re.fullmatch(rf"([-+])\s*({_NUM})\s*%", low)
    if m:
        return f"{m.group(2)}% {'more' if m.group(1) == '+' else 'less'} than it is now"
    return t


def _ask_which_setting(cfg, request, step, obj, of, setting, ranked, usage, value=""):
    """Jev chooses among the shortlisted settings (or 'none'). Returns (choice key, confidence,
    the top choices, {key: (owner, setting)}, {key: probability})."""
    keys = {f"s{i + 1}": (o, s) for i, (_, o, s) in enumerate(ranked)}
    crit = {k: _setting_line(o, s) for k, (o, s) in keys.items()}
    crit["none"] = "No setting listed here could do what this step asks."
    state = {"user_request": request, "this_step": step, "on": obj or "the scene (no object)"}
    if str(value or "").strip():
        state["new_value"] = _value_words(value)
    ans = jev_ask(cfg, state,
                  {"setting": {"type": "choice", "instructions":
                               "Which ONE setting has to change to do what this step asks? The "
                               f"step calls it '{setting}'" + (f" of '{of}'" if of else "") +
                               ". Each choice gives a setting's name in Blender, what it is on, "
                               "what it does, what kind of value it takes and its value now. "
                               "The step may use everyday words where Blender has its own name, "
                               "or describe the effect it wants instead of naming the setting: "
                               "choose the setting that produces that effect and can take the "
                               "new value. Choose 'none' only if no setting listed could do "
                               "what the step asks.", "criteria": crit}}, usage)
    a = ans.get("setting", {})
    choice, conf, top = _choice_result(a)
    probs = {k: float(v) for k, v in (a.get("probabilities") or {}).items()}
    return choice, conf, top, keys, probs


def _named_top(top, keys):
    """Jev's leading answers with the settings' names in place of 's3'."""
    return [(keys[k][1]["name"].split(" > ")[-1] if k in keys else "none of them", v)
            for k, v in top]


def _can_take(s, value, check_links=True, strict=False):
    """Can this setting take the step's value? True / False, or None when that can't be told
    (no value given, or a link to an object that can't be looked up from here).
    strict: a number Blender would have to cut down to its limits doesn't fit (60 for a 0-1
    Influence). A setting Jev chose may still be limited that way; one V12 only proposes may
    not, because the value is then the best evidence it is the wrong setting."""
    if not str(value or "").strip():
        return None
    if s["kind"] in _ID_KINDS.values() and not check_links:
        return None
    try:
        _, _, notes = _parse_setting_value(s, value)
    except ValueError:
        return False
    return not (strict and "limited to what Blender allows" in notes)


# When Jev doesn't commit to a setting, V12 may still PROPOSE the real setting that leads its
# answer, and wait for approval. It must hold this share of the answer, and this many times the
# share of the next setting that could also take the value.
SETTING_CLOSEST_SHARE = 0.25
SETTING_CLOSEST_LEAD = 1.5


def _settle_setting(cfg, choice, conf, probs, keys, value, check_links=True):
    """What V12 does with Jev's answer -> (key or None, how, share).

    'chosen'   Jev chose a setting, sure enough, and it can take the value.
    'closest'  Jev didn't commit ('none' led, or it was too unsure, or the setting it chose
               can't take this value), but ONE setting that can take the value clearly leads
               the rest of its answer. First real run (0.19.1, 45 steps): Jev never chose a
               wrong setting, but it refused nine steps it should have taken, and in every one
               the leading real setting was the right one (or, for a colour, the leading one
               that could hold a colour). So V12 proposes it — and it always waits for
               approval, because Jev did not vouch for it.
    'value'    Jev chose a setting, it can't take the value, and nothing else stands out.
    'none'     no setting: the step is turned down."""
    committed = choice in keys and conf >= cfg["reject"]
    if committed and _can_take(keys[choice][1], value, check_links) is not False:
        return choice, "chosen", conf
    # (second real run, 0.19.2: of the steps that ask for a setting that doesn't exist, the
    # nearest to being proposed was "the wattage of the Track To constraint" -> Influence, 19%
    # against the 25% line; 60 only fits a 0-1 Influence by being cut down to 1)
    fits = {k: _can_take(s, value, check_links, strict=True) for k, (_, s) in keys.items()}
    real = sorted(((float(probs.get(k, 0.0)), k) for k in keys if fits[k] is not False),
                  key=lambda x: -x[0])
    if real and real[0][0] >= SETTING_CLOSEST_SHARE and \
            (len(real) == 1 or real[0][0] >= SETTING_CLOSEST_LEAD * real[1][0]):
        return real[0][1], "closest", real[0][0]
    return None, ("value" if committed else "none"), conf


# On/off settings whose name says the opposite of what people ask for: "make it visible" is
# 'Disable in Viewports' OFF. (0.19.3 on a real donut: a fix step "Make Object_8 visible (set
# its visibility to true)" switched 'Disable in Viewports' ON and hid the sprinkles.)
_NEG_SWITCH = {"disable", "disabled", "hide", "hidden", "exclude", "excluded", "holdout",
               "mute", "muted"}
_POS_WORDS = {"visible", "visibility", "show", "shown", "showing", "unhide", "selectable",
              "enable", "enabled", "renderable", "appear", "see", "seen"}
_NEG_WORDS = {"hide", "hidden", "invisible", "disable", "disabled", "unselectable", "exclude",
              "excluded", "unrenderable"}


def _words_flip_switch(s, words):
    """Planning didn't ask Jev (an object made earlier in the same plan): does the step say
    the opposite of the setting's name? 'visibility on' for 'Disable in Viewports'."""
    if s["kind"] != "bool":
        return False
    name = set(re.findall(r"[a-z]+", f"{s['name']} {s['id']}".lower()))
    said = set(re.findall(r"[a-z]+", str(words).lower()))
    negative_setting = bool(name & _NEG_SWITCH) or s["id"].startswith("hide_")
    return negative_setting and bool(said & _POS_WORDS) and not (said & _NEG_WORDS)


def _ask_on_or_off(cfg, request, step, owner, s, usage):
    """Jev: should this on/off setting be ON when the step is done? The planner's 'true' or
    'off' says what the STEP wants, in its own words; whether that means this setting on or
    off depends on how the setting is named."""
    leaf = s["name"].split(" > ")[-1]
    ans = jev_ask(cfg, {"user_request": request, "this_step": step,
                        "setting": _setting_line(owner, s)},
                  {"on": {"type": "noul", "instructions":
                          f"When this step is done, should '{leaf}' be ON? Judge by what the "
                          "step wants to achieve, not by its words for the value: if the step "
                          "wants something seen, shown or used, a setting that disables or "
                          "hides it must be OFF."}}, usage)
    return float(ans.get("on", {}).get("noul", 0.5))


_UP_WORDS = {"increase", "increased", "raise", "more", "higher", "maximize", "maximise",
             "maximum", "max", "boost", "brighter", "brighten", "stronger", "bigger", "larger",
             "double", "longer", "faster"}
_DOWN_WORDS = {"decrease", "decreased", "lower", "reduce", "reduced", "less", "fewer", "dim",
               "dimmer", "minimize", "minimise", "minimum", "min", "smaller", "weaker", "darker",
               "darken", "halve", "shorter", "slower", "soften", "softer"}


def _step_direction(text):
    """'up' / 'down' when the step's words point one way only, else ''."""
    w = set(re.findall(r"[a-z]+", (text or "").lower()))
    up, down = bool(w & _UP_WORDS), bool(w & _DOWN_WORDS)
    return "up" if up and not down else "down" if down and not up else ""


def _goes_against(cfg, request, step, owner, s, newv, shown, usage, report):
    """'Goes the way asked' (0.21.1): a number that moves against the step's own words
    ('maximum quality' taking samples from 4096 to 1024) is put to Jev, which knows that a
    lower noise threshold is MORE quality. Returns a note that makes the step wait, or ''."""
    old = s.get("raw")
    if s["kind"] not in ("number", "integer") or isinstance(old, bool) or \
            not isinstance(old, (int, float)) or not isinstance(newv, (int, float)) or \
            abs(newv - old) <= 1e-9 * max(1.0, abs(old)):
        return ""
    want = _step_direction(step)
    moved = "up" if newv > old else "down"
    if not want or want == moved:
        return ""
    report("Jev: does this go the way the step asks…")
    what = owner.get("short") or owner["label"].split(" (")[0]
    try:
        ans = jev_ask(cfg, {"user_request": request, "this_step": step},
                      {"way": {"type": "noul", "instructions":
                               f"Changing '{s['name']}' of {what} from {_show_value(s)} to "
                               f"{shown}: does that move the result the way this step asks "
                               f"(for example, a LOWER noise threshold means LESS noise and "
                               f"more quality; FEWER samples means more noise)?"}}, usage)
        p = float(ans.get("way", {}).get("noul", 0.0))
    except ServiceError:
        p = 0.0
    if p >= 0.5:
        return ""
    return (f"'{s['name']}' would go {moved} ({_show_value(s)} → {shown}), against what the "
            f"step asks (Jev {p:.0%} that it fits): this step waits for your approval")


def _prepare_setting(cfg, request, step, args, usage, report):
    """Planning: find the setting the step means (Jev chooses among the closest matches) and
    check the value against it, so the plan shows 'Width: 0.02 m -> 0.05 m' before it runs."""
    obj = (args.get("object") or "").strip()
    if obj in ("@last", "@active"):
        return args, ["which setting is meant will be decided when it runs"]
    catalog = _call_on_main(_settings_catalog, obj)
    where = f"'{obj}'" if obj else "the scene"
    if not catalog:
        if obj and _call_on_main(_find_object, obj) is None:
            return args, ["which setting is meant will be decided when it runs"]
        raise _NoFit(f"{where} has nothing with settings to change")
    words, value = args.get("setting", ""), args.get("value", "")
    ranked = _rank_settings(catalog, args.get("of", ""), words)
    if not ranked:
        raise _NoFit(f"nothing on {where} has a setting like '{words}'")
    report("Jev: which setting is meant…")
    choice, conf, top, keys, probs = _ask_which_setting(
        cfg, request, step, obj, args.get("of", ""), words, ranked, usage, value)
    # (on the main thread: a value that names an object is looked up in Blender's data)
    pick, how, share = _call_on_main(_settle_setting, cfg, choice, conf, probs, keys, value)
    if pick is None:
        if how == "value":
            s = keys[choice][1]
            try:
                _parse_setting_value(s, value)
                why = "it can't take that value"
            except ValueError as e:
                why = str(e)
            raise StepBlocked(f"'{s['name']}' can't take that value: {why}", step_args=args)
        near = "; ".join(f"{s['name']}" for _, _, s in ranked[:4])
        raise StepBlocked(f"Couldn't tell which setting '{words}' is on {where} (closest: "
                          f"{near}). Name it as Blender does.", step_args=args)
    owner, s = keys[pick]
    switch = []
    if s["kind"] == "bool":
        report("Jev: on or off…")
        p_on = _ask_on_or_off(cfg, request, step, owner, s, usage)
        want = "on" if p_on >= 0.5 else "off"
        try:
            said = _parse_setting_value(s, value)[1]
        except ValueError:
            said = ""
        if said and said != want:
            switch.append(f"the step's '{words}' = '{value}' means '{s['name']}' {want.upper()} "
                          f"(Jev {max(p_on, 1 - p_on):.0%})")
        if 0.25 < p_on < 0.75:
            switch.append(f"Jev unsure whether '{s['name']}' should be on or off "
                          f"({p_on:.0%} on)")
        value = want
    try:
        newv, shown, vnotes = _parse_setting_value(s, value)
    except ValueError as e:
        raise StepBlocked(f"'{s['name']}' can't take that value: {e}", step_args=args)
    against = _goes_against(cfg, request, step, owner, s, newv, shown, usage, report)
    if against:
        vnotes = vnotes + [against]
    args = dict(args, owner=owner["key"], path=s["id"], value=value)
    notes = [f"'{words}' = {owner.get('short') or owner['label'].split(' (')[0]} > "
             f"{s['name']}: {_show_value(s)} → {shown} (Jev {share:.0%})"] + switch + vnotes
    if _show_value(s) == shown:
        notes.append(f"'{s['name']}' is already {shown}: this step changes nothing")
    if owner.get("shared"):
        notes.append(owner["shared"])
    if s.get("off_by"):
        notes.append(f"'{s['name']}' does nothing while '{s['off_by']}' is off, so you won't "
                     "see a change until that is on: this step waits for your approval")
    if how == "closest":
        notes.append("Jev is unsure this is the setting meant "
                     f"({_fmt_top(_named_top(top, keys))}): it is the closest one that can take "
                     "this value, so check it before approving")
    elif conf < cfg["auto"]:
        notes.append(f"Jev unsure which setting is meant ({_fmt_top(_named_top(top, keys))})")
    if any("beyond Blender's usual range" in n for n in vnotes):
        notes.append("V12 is unsure that value is meant: check it")
    return args, notes


def _safe_subdivision(target, sid, value, notes):
    """Subdivision levels multiply the faces by four each: keep the result under a few
    million faces, whatever was asked for."""
    if getattr(target, "type", "") not in ('SUBSURF', 'MULTIRES') or \
            sid not in ("levels", "render_levels"):
        return value
    o = target.id_data
    faces = len(o.data.polygons) if getattr(o, "type", "") == 'MESH' else 0
    safe = value
    while safe > 0 and faces * 4 ** safe > 4_000_000:
        safe -= 1
    if safe != value:
        notes.append(f"kept at {safe}: {value} levels would make "
                     f"{faces * 4 ** value:,} faces from this mesh's {faces:,}")
    return safe


@tool("change_setting", "adjust", "setting",
      "Change ONE value of something that ALREADY EXISTS, without adding anything: a "
      "modifier's setting (bevel width, array count, subdivision levels), an input of a "
      "geometry-nodes modifier or a value inside its node group, a light's or camera's own "
      "setting (strength, colour, size, focal length, depth of field), a value of an existing "
      "material's shader nodes (roughness, metallic, a texture's scale), a constraint, "
      "rigid-body physics (mass, friction), an object's visibility, or a render / output / "
      "colour-management / world-background setting. Not for adding a new modifier, light, "
      "camera or material, and not for moving, rotating or scaling.",
      params={
          "object": P_obj("the object the setting is on (its modifier, light, camera, "
                          "material…); \"\" for a scene-wide setting (render, output, colour "
                          "management, world background)", optional=True),
          "of": P_str("what the setting belongs to, in the user's words: 'bevel modifier', "
                      "'geometry nodes', 'the light', 'camera', 'material', 'render settings', "
                      "'world', 'rigid body'"),
          "setting": P_str("the setting's name in the user's words: 'width', 'segments', "
                           "'count', 'density', 'strength', 'focal length', 'roughness', "
                           "'transparent background', 'samples'"),
          "value": P_str("the new value as text: a number with its unit if it has one ('0.05', "
                         "'5 cm', '45 degrees', '3'), 'on' or 'off', an option's name, an "
                         "object's name, or a colour ('0.8, 0.1, 0.1' or 'red'). For a change "
                         "relative to now: 'x2', 'x0.5', '+20%', '-20%'"),
          "owner": P_internal("which thing the setting is on (found while planning)"),
          "path": P_internal("the setting's identifier (found while planning)"),
      },
      prepare=_prepare_setting)
def t_change_setting(a, st):
    obj = a["object"]
    key, sid = a.get("owner", ""), a.get("path", "")
    if not key or not sid:  # an object made earlier in this plan: go by the words alone
        catalog = _settings_catalog(obj.name if obj is not None else "")
        ranked = _rank_settings(catalog, a.get("of", ""), a.get("setting", ""))
        if not ranked:
            raise ToolError(f"Nothing here has a setting like '{a.get('setting', '')}'")
        if len(ranked) > 1 and ranked[1][0] > 0.8 * ranked[0][0]:
            raise ToolError(f"More than one setting fits '{a.get('setting', '')}' ("
                            + ", ".join(s["name"] for _, _, s in ranked[:3])
                            + "); name it as Blender does")
        key, sid = ranked[0][1]["key"], ranked[0][2]["id"]
    s = next((x for x in _owner_settings(key) if x["id"] == sid), None)
    if s is None:
        raise ToolError(f"That setting ('{sid}') isn't there any more")
    try:
        value, shown, notes = _parse_setting_value(s, a.get("value", ""))
    except ValueError as e:
        raise ToolError(f"'{s['name']}' can't take that value: {e}")
    guessed = not (a.get("owner") and a.get("path"))
    if guessed and _words_flip_switch(s, f"{a.get('setting', '')} {a.get('value', '')}"):
        value = not value   # 'visibility on' for 'Disable in Viewports'
        shown = _show_value(s, value)
        notes.append(f"'{a.get('setting', '')}' read as '{s['name']}' {shown}")
    obj_name0, kind0, _ = _owner_parts(key)
    if (kind0 in ("modifier", "nodes") and s.get("sub") == "DISTANCE" and isinstance(value, float)
            and _relative_factor(str(a.get("value", "")).strip().lower()) is None):
        # "5 mm" is 5 mm in the scene; the modifier keeps it in the object's own units
        # (0.20: on an import under a 17x root, "5 mm" became 85 mm)
        held0 = _find_object(obj_name0)
        k = (_own_scale(held0) if held0 is not None else 1.0) * _scene_unit()
        if abs(k - 1.0) > 1e-9:
            value = value / k
            notes.append(f"{shown} in the scene = {value:.6g} in '{obj_name0}''s own units")
    was = _show_value(s)
    how, target = _owner_target(key)
    if how == "rna" and s["kind"] == "integer":
        safe = _safe_subdivision(target, sid, value, notes)
        if safe != value:
            value, shown = safe, _show_value(s, safe)
    _apply_setting(key, sid, value)
    if s.get("off_by"):
        notes.append(f"it does nothing while '{s['off_by']}' is off")
    if key == "|cycles" and sid == "device" and value == 'GPU' and _gpu_ready() is False:
        notes.append("no GPU is set up in Blender's preferences > System > Cycles Render "
                     "Devices, so Cycles still renders on the CPU until one is")
    obj_name, kind, name = _owner_parts(key)
    what = _KIND_WORDS.get(kind, kind) + (f" '{name}'" if name else "")
    if kind == "data":
        held = _find_object(obj_name)
        if held is not None and held.type in ('LIGHT', 'CAMERA'):
            what = f"the {held.type.lower()}"
    return (f"'{s['name']}' of {what}" + (f" on '{obj_name}'" if obj_name else "")
            + f": {was} → {shown}" + (f" ({'; '.join(notes)})" if notes else "")), obj
