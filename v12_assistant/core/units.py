"""Real sizes in any scene: the scene's unit, an object's own scale, and
converting a tool's lengths from metres to scene units before it runs.
"""

from .blender import _scene


def _own_scale(obj):
    """The object's scale in the scene, parents included (uneven: the average). Sizes that a
    modifier measures in the object's own units are divided by this, so "2 cm" is 2 cm in the
    scene even on a model under a scaled root (an import scaled 17x)."""
    s = obj.matrix_world.to_scale()
    k = (abs(s.x) + abs(s.y) + abs(s.z)) / 3
    return k if k > 1e-9 else 1.0


# Sizes the planner gives in metres, per tool: "len" a length, "vec" a position or offset,
# "per" a density per metre, "loc" a vector that is a position only for the location channel,
# "box" a density per metre only for box mapping, "parts" build_assembly's parts list.
LENGTH_PARAMS = {
    "add_primitive": {"size": "len", "location": "vec"},
    "move_object": {"location": "vec"},
    "add_bevel": {"width": "len"},
    "add_solidify": {"thickness": "len"},
    "set_dimensions": {"dimensions": "vec"},
    "place_relative": {"gap": "len", "inset_front_back": "len", "inset_left_right": "len",
                       "offset": "vec"},
    "duplicate_object": {"offset": "vec"},
    "press_into": {"depth": "len", "softness": "len"},
    "set_procedural_material": {"scale": "per"},
    "add_stripes": {"width": "len", "gap": "len"},
    "apply_image_texture": {"scale": "box"},
    "apply_library_texture": {"size": "len"},
    "keyframe_transform": {"value": "loc"},
    "add_light": {"location": "vec"},
    "add_camera": {"location": "vec"},
    "build_assembly": {"gap": "len", "parts": "parts"},
    "import_asset": {"size": "len", "location": "vec"},
    "animate_drive": {"distance": "len"},
}
# Tools whose effect is a file, not the scene: "nothing changed" doesn't apply.
_OUTSIDE_SCENE = {"export_gltf", "render"}


def _scene_unit():
    """How many metres one Blender unit is in this scene (the scene's Unit Scale)."""
    try:
        u = float(_scene().unit_settings.scale_length)
    except Exception:
        u = 1.0
    return u if u > 1e-9 else 1.0


def _unit_words(u):
    for k, w in ((1.0, "1 m"), (0.01, "1 cm"), (0.001, "1 mm"), (0.1, "10 cm"), (1000.0, "1 km")):
        if abs(u - k) < 1e-9 * max(1.0, k):
            return w
    return f"{u:g} m"


def _to_scene_units(tool_name, resolved):
    """Metres -> Blender units, in place. -> True if this scene's units aren't metres. V12
    measures and builds in Blender units; only what the planner gives in metres is converted
    (0.20: a centimetre scene got every size 100 times too small)."""
    u = _scene_unit()
    spec = LENGTH_PARAMS.get(tool_name)
    if abs(u - 1.0) < 1e-12 or not spec:
        return False
    for k, how in spec.items():
        if k not in resolved or resolved[k] is None:
            continue
        v = resolved[k]
        try:
            if how == "len":
                resolved[k] = float(v) / u
            elif how == "vec" or (how == "loc" and resolved.get("channel") == "location"):
                resolved[k] = [float(x) / u for x in v]
            elif how == "per" or (how == "box" and resolved.get("mapping", "box") == "box"):
                resolved[k] = float(v) * u
            elif how == "parts":
                out = []
                for p in v:
                    q = dict(p)
                    for f in ("dimensions", "offset"):
                        if isinstance(q.get(f), (list, tuple)):
                            q[f] = [float(x) / u for x in q[f]]
                    for f in ("inset_front_back", "inset_left_right"):
                        if q.get(f) is not None:
                            q[f] = float(q[f]) / u
                    out.append(q)
                resolved[k] = out
        except (TypeError, ValueError):
            pass
    return True
