"""Material tools: set_material (finishes, glass, on a whole object or one
part) and set_procedural_material (patterns made of nodes).
"""

from ..core.errors import ToolError
from ..core.params import P_choice, P_color, P_internal, P_num, P_obj
from ..core.blender import _scene
from ..core.registry import tool
from ..core.describe import _color_name
from ..parts.finder import AREA_HINT, AREAS, P_part, _part_label, _region_for, _region_objects
from .paint import (
    _apply_finish, _assign_part, FINISHES, _new_material, _set_input, _set_viewport_color,
)


def _per_world_meter(objs):
    """Mapping scale factor so a pattern sized in meters stays that size on a scaled object
    (Object texture coordinates are in the object's own, unscaled units)."""
    scales = sorted(sum(abs(x) for x in o.matrix_world.to_scale()) / 3 for o in objs) or [1.0]
    return scales[len(scales) // 2] or 1.0


def _glass_settings(mat):
    """EEVEE needs these to refract instead of showing a flat see-through surface."""
    for attr, val in (("use_raytrace_refraction", True), ("use_screen_refraction", True),
                      ("surface_render_method", 'DITHERED'), ("blend_method", 'HASHED')):
        if hasattr(mat, attr):
            try:
                setattr(mat, attr, val)
            except (TypeError, AttributeError):
                pass
    eevee = _scene().eevee
    for attr in ("use_raytracing", "use_ssr", "use_ssr_refraction"):
        if hasattr(eevee, attr) and not getattr(eevee, attr):
            try:
                setattr(eevee, attr, True)
                return " (turned on EEVEE ray tracing so the glass refracts)"
            except (TypeError, AttributeError):
                pass
    return ""


@tool("set_material", "texturing", "materials",
      "Give an object, or one part of it, a single solid color with a surface finish: paint "
      "or car paint, metal, chrome, glass (windows), plastic, rubber (tyres), glowing. Not a "
      "pattern or texture.",
      params={
          "object": P_obj("object to color (for one part, name the whole object here and the "
                          "part below)"),
          "part": P_part("which part of the object, in the user's words, e.g. 'cap', 'body', "
                         "'handle' (empty = the whole object)"),
          "color": P_color("base color [r, g, b], each 0-1. Glass: this is its tint — use "
                           "[1, 1, 1] (clear) unless the user names a color for it",
                           (0.8, 0.8, 0.8)),
          "finish": P_choice("which surface finish best matches the request", FINISHES, "matte"),
          "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                           "all", when=AREA_HINT),
          "region": P_internal("the part of the object chosen while planning"),
      })
def t_set_material(a, st):
    obj = a["object"]
    region = _region_for(obj, a)
    mat, bsdf = _new_material(f"{_part_label(obj, region, a)}_{a['finish']}")
    _apply_finish(bsdf, a["finish"], a["color"])
    _set_viewport_color(mat, a["color"], a["finish"])
    extra = _glass_settings(mat) if a["finish"] == "glass" else ""
    where = _assign_part(obj, a, region, mat)
    return f"Material '{mat.name}' on {where}{extra}", obj


PATTERNS = {
    "wood": "Wood grain: growth rings and fine fibres with a slight bump (planks, furniture, "
            "wooden caps, handles, bowls).",
    "noise": "Cloudy organic variation: stone, dirt, rust, marble-like blotches, terrain.",
    "voronoi": "Cells and scales: lizard skin, cracked mud, cobblestones, foam.",
    "wave": "Repeating bands all over: zebra-like stripes, sand ripples (not wood: use wood).",
    "checker": "A checkerboard of alternating squares.",
    "bricks": "Rows of offset bricks or tiles with mortar.",
}
_PATTERN_NODES = {
    "noise": ("ShaderNodeTexNoise", "Fac"),
    "voronoi": ("ShaderNodeTexVoronoi", "Distance"),
    "wave": ("ShaderNodeTexWave", "Fac"),
    "checker": ("ShaderNodeTexChecker", "Fac"),
    "bricks": ("ShaderNodeTexBrick", "Fac"),
    "wood": ("ShaderNodeTexWave", "Fac"),
}
_BUMPY = {"wood": 0.25, "noise": 0.1, "voronoi": 0.1, "bricks": 0.15}


def _mapping_chain(nt, x, y, coords="Object", scale=1.0, obj=None):
    """Texture Coordinate -> Mapping: the editable 'where and how big' of a texture."""
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (x - 400, y)
    if obj is not None:
        tc.object = obj
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (x - 200, y)
    mp.inputs["Scale"].default_value = scale if isinstance(scale, tuple) else (scale,) * 3
    nt.links.new(tc.outputs[coords], mp.inputs["Vector"])
    return mp


@tool("set_procedural_material", "texturing", "materials",
      "REPLACE the material of an object, or one part of it, with a procedural pattern built "
      "from shader nodes: wood grain, stone, cells, bricks, checker. Editable, works offline. "
      "Not for stripes on top of existing paint, and not a single solid color.",
      params={
          "object": P_obj("object to texture (for one part, name the whole object here and the "
                          "part below)"),
          "part": P_part("which part of the object, in the user's words, e.g. 'cap', 'body' "
                         "(empty = the whole object)"),
          "pattern": P_choice("which pattern best matches the request", PATTERNS, "noise"),
          "color_a": P_color("first (darker) pattern color [r, g, b], 0-1; for wood the grain",
                             (0.15, 0.08, 0.04)),
          "color_b": P_color("second (lighter) pattern color [r, g, b], 0-1 (must differ from "
                             "the first); for wood the wood between the grain",
                             (0.55, 0.33, 0.16)),
          "scale": P_num("pattern density: how many features per meter (e.g. 2 = 50 cm "
                         "bricks/cells, 10 = fine grain)", 4.0, 0.01, 1000.0),
          "finish": P_choice("which surface finish best matches the request", FINISHES, "matte"),
          "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                           "all", when=AREA_HINT),
          "region": P_internal("the part of the object chosen while planning"),
      })
def t_procedural(a, st):
    obj = a["object"]
    if all(abs(x - y) < 0.02 for x, y in zip(a["color_a"], a["color_b"])):
        raise ToolError("The two pattern colors are the same, so the pattern wouldn't show")
    region = _region_for(obj, a)
    targets = _region_objects(obj, region)
    pat = a["pattern"]
    mat, bsdf = _new_material(f"{_part_label(obj, region, a)}_{pat}")
    _apply_finish(bsdf, a["finish"], a["color_a"])
    nt = mat.node_tree
    node_type, out_name = _PATTERN_NODES[pat]
    tex = nt.nodes.new(node_type)
    tex.location = (bsdf.location.x - 600, bsdf.location.y)
    # meters, not the bounding box, and corrected for the object's own scale
    k = a["scale"] * _per_world_meter(targets)
    scale = (k, k, k * 0.25) if pat == "wood" else k  # wood: fibres run lengthwise
    mp = _mapping_chain(nt, tex.location.x, tex.location.y, "Object", scale)
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    _set_input(tex, ["Scale"], 1.0)
    if pat == "wood":
        tex.wave_type = 'RINGS'
        tex.rings_direction = 'Z'
        _set_input(tex, ["Distortion"], 6.0)
        _set_input(tex, ["Detail"], 4.0)
        _set_input(tex, ["Detail Scale"], 2.5)
        _set_input(tex, ["Detail Roughness"], 0.7)
        if a["finish"] == "matte":
            _set_input(bsdf, ["Roughness"], 0.55)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (bsdf.location.x - 320, bsdf.location.y)
    ramp.color_ramp.elements[0].color = (*a["color_a"], 1.0)
    ramp.color_ramp.elements[1].color = (*a["color_b"], 1.0)
    if pat == "wood":  # thin dark grain lines on lighter wood
        ramp.color_ramp.elements[0].position = 0.08
        ramp.color_ramp.elements[1].position = 0.45
    nt.links.new(tex.outputs[out_name], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    if pat in _BUMPY:  # the grain / mortar / pores can be felt, not just seen
        bump = nt.nodes.new("ShaderNodeBump")
        bump.location = (bsdf.location.x - 320, bsdf.location.y - 260)
        bump.inputs["Strength"].default_value = _BUMPY[pat]
        bump.inputs["Distance"].default_value = 0.002
        nt.links.new(tex.outputs[out_name], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    _set_viewport_color(mat, [(x + y) / 2 for x, y in zip(a["color_a"], a["color_b"])],
                        a["finish"])
    mat["v12_pattern"] = (f"{'wood-grain' if pat == 'wood' else pat} pattern of "
                          f"{_color_name(a['color_a'])} and {_color_name(a['color_b'])}, about "
                          f"{a['scale']:g} per meter")
    where = _assign_part(obj, a, region, mat)
    return (f"Procedural {pat} material '{mat.name}' on {where} ({a['scale']:g} per meter; "
            "size it with the Mapping node's Scale)"), obj
