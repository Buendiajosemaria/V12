"""Objects and materials in words and measures: alive, top-level, has
geometry, boxes and gaps, colour names, what a material looks like, what a
camera sees. Used by the visual check, the planner's view of the scene, the
part finder and several tools.
"""

import colorsys
import json
import math
import traceback

from mathutils import Vector

from .blender import _GEOMETRY_TYPES, _scene


_STRIPE_TAG = "V12Stripes"


def _alive(obj):
    try:
        obj.name
        return True
    except (ReferenceError, AttributeError):
        return False


def _top_level(obj):
    while obj.parent is not None:
        obj = obj.parent
    return obj


def _has_geometry(obj):
    return obj.type in _GEOMETRY_TYPES or any(c.type in _GEOMETRY_TYPES
                                              for c in obj.children_recursive)


def _renders(obj):
    try:
        return obj.visible_get() and not obj.hide_render
    except Exception:
        return not obj.hide_render


def _box_overlap(a, b):
    """Overlap depth per axis; negative means separated by that much."""
    (alo, ahi), (blo, bhi) = a, b
    return [min(ahi[i], bhi[i]) - max(alo[i], blo[i]) for i in range(3)]


def _box_gap(a, b):
    return math.sqrt(sum(max(0.0, -d) ** 2 for d in _box_overlap(a, b)))


def _color_name(rgb_linear):
    srgb = [max(0.0, min(1.0, c)) ** (1 / 2.2) for c in rgb_linear[:3]]
    h, sat, v = colorsys.rgb_to_hsv(*srgb)
    if v < 0.25:
        return "black"
    if sat < 0.2:
        return "white" if v > 0.96 else "light grey" if v > 0.7 else "grey" if v > 0.4 \
            else "dark grey"
    hue = h * 360
    for limit, name in ((15, "red"), (40, "orange"), (70, "yellow"), (165, "green"),
                        (200, "cyan"), (255, "blue"), (290, "purple"), (345, "pink"),
                        (361, "red")):
        if hue < limit:
            if name == "orange" and (v < 0.6 or sat < 0.5):
                return "brown"
            return name


_IMG_AVG = {}


def _image_average(img):
    """Average color of an image texture (linear RGB), or None if it's too big to read."""
    key = (img.name, tuple(img.size))
    if key in _IMG_AVG:
        return _IMG_AVG[key]
    w, h = img.size
    avg = None
    if 0 < w * h <= 2048 * 2048:
        try:
            import numpy as np
            px = np.empty(w * h * img.channels, dtype=np.float32)
            img.pixels.foreach_get(px)
            rgb = px.reshape(-1, img.channels)[:, :3].mean(axis=0)
            if not img.is_float and img.colorspace_settings.name.lower().startswith("srgb"):
                rgb = rgb ** 2.2  # stored as sRGB; _color_name expects linear
            avg = [float(x) for x in rgb]
        except Exception:
            avg = None
    _IMG_AVG[key] = avg
    return avg


def _linked_image(socket):
    """First image texture feeding a socket (looks a few nodes upstream)."""
    stack, seen = [l.from_node for l in socket.links], 0
    while stack and seen < 8:
        n = stack.pop()
        seen += 1
        if n.type == 'TEX_IMAGE' and n.image is not None:
            return n.image
        for inp in n.inputs:
            stack += [l.from_node for l in inp.links]
    return None


def _lend_true_colors(mats):
    """Workbench (what V12's own pictures are drawn with) shows a material's image through
    its ACTIVE image node and everything else in its VIEWPORT colour — which stays grey when
    the real colour was set in the shader nodes, and importers often leave a normal map
    active. For a picture of ours, lend each material its shader colour and its base-colour
    image; returns what _return_colors needs to put everything back exactly."""
    saved = []
    for m in mats:
        nt = getattr(m, "node_tree", None) if m is not None else None
        if nt is None:
            continue
        try:
            node = _base_color_node(m)
            if node is not None:
                if nt.nodes.active != node:
                    saved.append((m, "active", nt.nodes.active))
                    nt.nodes.active = node
                continue
            bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf is None or bsdf.inputs["Base Color"].is_linked:
                continue
            rgb = tuple(bsdf.inputs["Base Color"].default_value[:3])
            if any(abs(a - b) > 0.01 for a, b in zip(rgb, m.diffuse_color[:3])):
                saved.append((m, "color", tuple(m.diffuse_color)))
                m.diffuse_color = (*rgb, m.diffuse_color[3])
        except Exception:
            traceback.print_exc()
    return saved


def _return_colors(saved):
    for m, what, value in saved:
        try:
            if what == "active":
                m.node_tree.nodes.active = value
            else:
                m.diffuse_color = value
        except Exception:
            pass


def _base_color_node(mat):
    """The image-texture node that drives a material's base color, if any."""
    try:
        bsdf = next(n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    except (StopIteration, AttributeError):
        return None
    stack, seen = [l.from_node for l in bsdf.inputs["Base Color"].links], 0
    while stack and seen < 8:
        n = stack.pop()
        seen += 1
        if n.type == 'TEX_IMAGE' and n.image is not None:
            return n
        for inp in n.inputs:
            stack += [l.from_node for l in inp.links]
    return None


def _show_textures_in_solid_view(mat):
    """Workbench/Solid view shows the ACTIVE image node and the viewport color; importers
    often leave an emission or normal map active and the viewport color grey."""
    node = _base_color_node(mat)
    if node is None:
        return False
    mat.node_tree.nodes.active = node
    avg = _image_average(node.image)
    if avg is not None:
        mat.diffuse_color = (*avg, mat.diffuse_color[3])
    return True


def _has_shader_pattern(mat):
    """True if the material's look comes from shader nodes Workbench can't show: patterns,
    box-projected images, glass."""
    if mat is None or mat.node_tree is None:
        return False
    b = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    for name in ("Transmission Weight", "Transmission"):
        if b is not None and name in b.inputs and b.inputs[name].default_value > 0.5:
            return True
    if any(n.bl_idname == "ShaderNodeTexImage" and n.projection == 'BOX'
           for n in mat.node_tree.nodes):
        return True
    return mat.get("v12_stripes") is not None or any(
        n.bl_idname.startswith("ShaderNodeTex") and n.bl_idname not in
        ("ShaderNodeTexImage", "ShaderNodeTexEnvironment", "ShaderNodeTexCoord")
        for n in mat.node_tree.nodes)


def _material_desc(obj, short=False, mat=None):
    """e.g. 'glossy metallic light grey (metallic 1.00, roughness 0.08)'; short=True leaves
    out the numbers (but keeps stripes and patterns). mat: describe this one instead of the
    object's first material."""
    mats = [mat] if mat is not None else \
        [sl.material for sl in getattr(obj, "material_slots", []) if sl.material]
    if not mats:
        return "no material"
    m = mats[0]
    rgb, metal, rough = list(m.diffuse_color[:3]), m.metallic, m.roughness
    patterned, transm, emit = False, 0.0, 0.0
    extra = ""
    try:
        bsdf = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        base = bsdf.inputs["Base Color"]
        stripes = m.get("v12_stripes")
        mix = m.node_tree.nodes.get(f"{_STRIPE_TAG} Mix") if stripes else None
        if mix is not None:  # describe the paint under the stripes, then the stripes
            base = next(s_ for s_ in mix.inputs if s_.identifier == "A_Color")
            info = json.loads(stripes)
            c = info["color"]
            kind = {"twin": f"{c} twin racing stripes", "center": f"a {c} centre stripe",
                    "band": f"a {c} band across the middle"}.get(info["layout"],
                                                                  f"{c} stripes")
            extra = (f", with {kind} "
                     + (f"(each {info['width']:.2f} m wide, {info['gap']:.2f} m apart) "
                        if info["layout"] == "twin" else f"({info['width']:.2f} m wide) ")
                     + ("running front to back along the centre line" if info["layout"] !=
                        "band" else "around the middle")
                     + ((f", painted only on outside surfaces seen from above and from the "
                         f"{'sides' if info['layout'] == 'band' else 'ends'}"
                         + (f" (between z {info['z'][0]:.2f} and {info['z'][1]:.2f} m, "
                            f"{info['length']:.2f} m long)" if info.get("z") else "")
                         + ", nothing underneath or inside") if info.get("outside") else
                        ", painted straight THROUGH the object (underside and inside too)"))
        elif m.get("v12_pattern"):
            extra = f", a {m['v12_pattern']}"
        elif m.get("v12_texture"):
            extra = f", {m['v12_texture']}"
        patterned = base.is_linked
        if not patterned:
            rgb = list(base.default_value[:3])
        else:
            img = _linked_image(base)
            avg = _image_average(img) if img is not None else None
            if avg is not None:
                rgb, patterned = avg, "textured"
        metal = bsdf.inputs["Metallic"].default_value
        rough = bsdf.inputs["Roughness"].default_value
        for n in ("Transmission Weight", "Transmission"):
            if n in bsdf.inputs:
                transm = bsdf.inputs[n].default_value
                break
        if "Emission Strength" in bsdf.inputs:
            col = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
            lit = False
            if col is not None and col.is_linked:
                img = _linked_image(col)  # an emission map that is (almost) black doesn't glow
                avg = _image_average(img) if img is not None else None
                lit = avg is None or max(avg) > 0.02
            elif col is not None:
                lit = max(col.default_value[:3]) > 0.02
            emit = bsdf.inputs["Emission Strength"].default_value if lit else 0.0
    except Exception:
        pass
    finish = "glossy" if rough < 0.25 else "satin" if rough < 0.6 else "matte"
    color = _color_name(rgb)
    if transm > 0.5:  # say what it is, not only how it measures: 'clear glass'
        color = "clear glass" if min(rgb) >= 0.85 else f"{color}-tinted glass"
    words = [finish] + (["see-through"] if transm > 0.5 else []) + \
        (["glowing"] if emit > 0.5 else []) + (["metallic"] if metal > 0.5 else []) + \
        ([patterned if isinstance(patterned, str) else "patterned"] if patterned else []) + \
        [color]
    if m.get("v12_part"):  # the user's own word for this part, from the step that painted it
        extra += f"; this is the '{m['v12_part']}'"
    values = f"metallic {metal:.2f}, roughness {rough:.2f}"
    if transm > 0.01:
        values += f", transmission {transm:.2f}"
    if emit > 0.01:
        values += f", emission {emit:.1f}"
    if short:
        return f"{' '.join(words)}{extra}"
    return f"{' '.join(words)} ({values}){extra}"


def _camera_view_of(cam, box):
    """How a camera sees a world box: (status, fraction of the frame it spans)."""
    from bpy_extras.object_utils import world_to_camera_view
    lo, hi = box
    pts = [world_to_camera_view(_scene(), cam, Vector((x, y, z)))
           for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    front = [p for p in pts if p.z > 0]
    if not front:
        return "behind the camera", 0.0
    xs, ys = [p.x for p in front], [p.y for p in front]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    if len(front) == 8 and all(0 <= p.x <= 1 and 0 <= p.y <= 1 for p in pts):
        return "fully in frame", span
    if max(xs) < 0 or min(xs) > 1 or max(ys) < 0 or min(ys) > 1:
        return "not in frame", span
    return "partly in frame (cut off at the edge)", span


def _is_ground_like(box):
    size = box[1] - box[0]
    return size.z < 0.02 * max(size.x, size.y, 1e-6) and max(size.x, size.y) > 4.0


def _support_text(obj, box, others):
    lo, hi = box
    tol = max(0.01, 0.02 * max(hi.z - lo.z, 0.1))
    below = None
    for other, (blo, bhi) in others:
        ov = _box_overlap(box, (blo, bhi))
        if ov[0] <= 0 or ov[1] <= 0:
            continue  # not above/below each other
        if abs(bhi.z - lo.z) <= tol:
            return f"rests on {other.name}"
        if bhi.z < lo.z and (below is None or bhi.z > below[1]):
            below = (other, bhi.z)
    if below is not None:
        return f"FLOATS {lo.z - below[1]:.2f} m above {below[0].name}"
    if abs(lo.z) <= tol:
        return "rests on the ground (z = 0)"
    if lo.z < 0:
        return f"extends {-lo.z:.2f} m below the ground"
    return f"FLOATS {lo.z:.2f} m above the ground"
