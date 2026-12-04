"""Lights, cameras (including spreading cameras around an object by lens),
three-point lighting, render settings and rendering.
"""

import math

import bpy

from ..core.errors import ToolError
from ..core.params import P_bool, P_choice, P_color, P_int, P_num, P_obj, P_str, P_vec
from ..core.blender import (
    _aim_at, _dir_vector, _hierarchy_bbox, _link, _override, _place_and_aim,
    _require_saved_for_relative, _scene, _select_only, _track_to, _view_layer,
)
from ..core.registry import tool


_LIGHTS = {"sun": ('SUN', 3.0), "point": ('POINT', 1000.0),
           "area": ('AREA', 500.0), "spot": ('SPOT', 1000.0)}


@tool("add_light", "rendering", "lighting",
      "Add ONE NEW light (sun, point bulb, area softbox or spotlight). Not arranging or "
      "moving existing lights.",
      params={
          "light_type": P_choice("which kind of light", {
              "sun": "Daylight: distant parallel light, direction matters, position doesn't.",
              "point": "A bare bulb or candle radiating in all directions.",
              "area": "Soft studio panel or softbox; soft shadows.",
              "spot": "A cone of light: stage spotlight, flashlight, desk lamp.",
          }, "area"),
          "name": P_str("name for the light", "Light"),
          "location": P_vec("position [x, y, z] in meters", (4, -4, 5)),
          "energy": P_num("power in watts (sun: strength); -1 = sensible default",
                          -1.0, -1.0, 1000000.0),
          "color": P_color("light color [r, g, b], 0-1", (1, 1, 1)),
          "target": P_obj("object to aim at (optional)", optional=True),
      }, creates=True)
def t_light(a, st):
    ltype, default_energy = _LIGHTS[a["light_type"]]
    name = a["name"].strip() or "Light"
    data = bpy.data.lights.new(name, ltype)
    data.energy = default_energy if a["energy"] < 0 else a["energy"]
    data.color = a["color"]
    obj = bpy.data.objects.new(name, data)
    _link(obj)
    obj.location = a["location"]
    if a["target"] is not None:
        _track_to(obj, a["target"])
    else:
        _aim_at(obj, (0, 0, 0))
    _select_only(obj)
    power = f"strength {data.energy:g}" if ltype == 'SUN' else f"{data.energy:g} W"
    return f"{a['light_type'].title()} light '{obj.name}' ({power})", obj


@tool("add_camera", "rendering", "camera",
      "Add ONE NEW camera with a lens (focal length). Not moving, aiming or framing an "
      "existing camera.",
      params={
          "name": P_str("name for the camera", "Camera"),
          "location": P_vec("position [x, y, z] in meters", (7, -7, 5)),
          "target": P_obj("object to aim at and follow (optional)", optional=True),
          "focal_length": P_num("lens in mm (24 wide, 50 normal, 85+ telephoto)",
                                50.0, 5.0, 500.0),
          "make_active": P_bool("use this camera for rendering", True),
      }, creates=True)
def t_camera(a, st):
    name = a["name"].strip() or "Camera"
    data = bpy.data.cameras.new(name)
    data.lens = a["focal_length"]
    obj = bpy.data.objects.new(name, data)
    _link(obj)
    obj.location = a["location"]
    if a["target"] is not None:
        _track_to(obj, a["target"])
    else:
        _aim_at(obj, (0, 0, 0))
    if a["make_active"]:
        _scene().camera = obj
    _select_only(obj)
    return f"Camera '{obj.name}' ({a['focal_length']:g} mm)", obj


def _set_engine(sc, kind):
    candidates = ["CYCLES"] if kind == "cycles" else ["BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"]
    for c in candidates:
        try:
            sc.render.engine = c
            return c
        except TypeError:
            continue
    raise ToolError(f"Render engine {kind} not available")


# --- RENDERING: framing and lighting around an object --------------------------------


DIRECTIONS = {
    "front": "From the front (the -Y side, like Blender's Front view).",
    "front_left": "From the front-left, a classic three-quarter view.",
    "left": "From the left side (-X).",
    "back_left": "From behind, on the left.",
    "back": "From behind (+Y).",
    "back_right": "From behind, on the right.",
    "right": "From the right side (+X).",
    "front_right": "From the front-right, a classic three-quarter view.",
    "above": "From directly above, looking down.",
}
_AZIMUTH = {"front": 0, "front_right": 45, "right": 90, "back_right": 135, "back": 180,
            "back_left": -135, "left": -90, "front_left": -45, "above": 0}


def _side_name(azimuth_deg):
    a = (azimuth_deg + 180) % 360 - 180
    return min(_AZIMUTH, key=lambda k: 999 if k == "above" else
               abs((_AZIMUTH[k] - a + 180) % 360 - 180)).replace("_", "-")


def _bounding_sphere(obj):
    lo, hi = _hierarchy_bbox(obj)
    return (lo + hi) / 2, max((hi - lo).length / 2, 0.05)


def _camera_half_fov(cam):
    """Half of the narrower field of view of a perspective camera, in radians."""
    d = cam.data
    if d.type != 'PERSP':
        raise ToolError(f"'{cam.name}' isn't a perspective camera")
    sc = _scene()
    rx = sc.render.resolution_x * sc.render.pixel_aspect_x
    ry = sc.render.resolution_y * sc.render.pixel_aspect_y
    sensor = d.sensor_height if d.sensor_fit == 'VERTICAL' else d.sensor_width
    base = 2 * math.atan(sensor / (2 * d.lens))
    fit = d.sensor_fit if d.sensor_fit != 'AUTO' else ('HORIZONTAL' if rx >= ry else 'VERTICAL')
    if fit == 'HORIZONTAL':
        h, v = base, 2 * math.atan(math.tan(base / 2) * ry / rx)
    else:
        v, h = base, 2 * math.atan(math.tan(base / 2) * rx / ry)
    return min(h, v) / 2


def _frame(cam, target, azimuth_deg, elevation_deg, fill):
    """Place cam so target's bounding sphere fills `fill` of the narrower view."""
    if cam.type != 'CAMERA':
        raise ToolError(f"'{cam.name}' is not a camera")
    center, radius = _bounding_sphere(target)
    angle = min(max(fill, 0.05) * _camera_half_fov(cam), 1.45)
    dist = max(radius / math.sin(angle), radius * 1.1)
    pos = center + _dir_vector(azimuth_deg, elevation_deg) * dist
    _place_and_aim(cam, pos, center)
    cam.data.clip_end = max(cam.data.clip_end, (dist + radius) * 1.5)
    cam.data.clip_start = min(cam.data.clip_start, max(dist - radius, 0.01) * 0.5)
    _view_layer().update()
    return dist


@tool("frame_camera", "rendering", "camera",
      "Move and aim an EXISTING camera so an object fills its view from a chosen direction. "
      "The distance is computed from the camera's lens: telephoto ends up far, wide angle "
      "close.",
      params={
          "camera": P_obj("existing camera to move"),
          "target": P_obj("object to frame"),
          "direction": P_choice("side the camera looks from", DIRECTIONS, "front_left"),
          "elevation_degrees": P_num("height angle above the target (0 = eye level, 30 = "
                                     "looking down a bit)", 20.0, -30.0, 89.0),
          "fill": P_num("how much of the frame the target fills: 0.3 = lots of space, 0.6 = "
                        "comfortable, 1.0 = edge to edge, 1.5+ = close-up on a detail",
                        0.6, 0.05, 3.0),
      })
def t_frame_camera(a, st):
    cam, target = a["camera"], a["target"]
    el = 89.0 if a["direction"] == "above" else a["elevation_degrees"]
    d = _frame(cam, target, _AZIMUTH[a["direction"]], el, a["fill"])
    return (f"'{cam.name}' ({cam.data.lens:g} mm) frames '{target.name}' from the "
            f"{a['direction'].replace('_', '-')}, {d:.1f} m away"), cam


_CLOSEUP_WORDS = ("close", "detail", "macro")


@tool("arrange_cameras", "rendering", "camera",
      "Spread ALL cameras in the scene evenly around an object, each at the distance that "
      "suits its lens, all aimed at it. Cameras named close-up/detail/macro go in tighter.",
      params={
          "target": P_obj("object the cameras surround"),
          "elevation_degrees": P_num("height angle above the target", 20.0, -30.0, 80.0),
          "fill": P_num("how much of each frame the target fills (0.6 = comfortable)",
                        0.6, 0.05, 3.0),
      })
def t_arrange_cameras(a, st):
    target = a["target"]
    cams = sorted((o for o in _scene().objects if o.type == 'CAMERA'),
                  key=lambda o: (o.data.lens, o.name))
    if not cams:
        raise ToolError("There are no cameras in the scene to arrange")
    report = []
    for i, cam in enumerate(cams):
        az = -45.0 + i * 360.0 / len(cams)
        fill, el = a["fill"], a["elevation_degrees"]
        if any(w in cam.name.lower() for w in _CLOSEUP_WORDS):
            fill, el = max(fill * 2.2, 1.3), el * 0.5
        d = _frame(cam, target, az, el, fill)
        report.append(f"{cam.name} {cam.data.lens:g}mm {_side_name(az)} {d:.1f}m")
    return f"Arranged {len(cams)} cameras around '{target.name}': " + "; ".join(report), target


_MOODS = {"soft": (0.6, 0.6), "neutral": (0.35, 0.8), "dramatic": (0.12, 1.2)}


@tool("light_around", "rendering", "lighting",
      "Arrange key, fill and rim lights around an object relative to the camera, aimed at "
      "it. Reuses lights already in the scene and adds area lights if fewer than three.",
      params={
          "target": P_obj("object to light"),
          "camera": P_obj("camera to light for (empty = the active camera)", optional=True),
          "mood": P_choice("lighting style", {
              "soft": "Even, gentle light with soft shadows: products, friendly scenes.",
              "neutral": "Balanced studio look: clear shape, moderate shadows.",
              "dramatic": "High contrast, deep shadows, strong rim: moody, cinematic.",
          }, "neutral"),
          "reuse_existing": P_bool("move lights already in the scene instead of adding new "
                                   "ones", True),
      })
def t_light_around(a, st):
    target = a["target"]
    center, radius = _bounding_sphere(target)
    cam = a["camera"] or _scene().camera
    if cam is not None:
        v = cam.matrix_world.translation - center
        az_cam = math.degrees(math.atan2(v.x, -v.y))
    else:
        az_cam = 0.0
    fill_ratio, rim_ratio = _MOODS[a["mood"]]
    dist = max(radius * 3.5, 1.5)
    roles = [("Key", az_cam - 45, 40, 1.0), ("Fill", az_cam + 60, 15, fill_ratio),
             ("Rim", az_cam + 180, 50, rim_ratio)]
    lights = sorted((o for o in _scene().objects if o.type == 'LIGHT'), key=lambda o: o.name) \
        if a["reuse_existing"] else []
    used, made = [], 0
    for idx, (role, az, el, mult) in enumerate(roles):
        if idx < len(lights):
            light = lights[idx]
        else:
            data = bpy.data.lights.new(f"{target.name} {role} Light", 'AREA')
            light = bpy.data.objects.new(f"{target.name} {role} Light", data)
            _link(light)
            made += 1
        _place_and_aim(light, center + _dir_vector(az, el) * dist, center)
        if light.data.type == 'SUN':
            light.data.energy = 4.0 * mult
        else:
            light.data.energy = 35.0 * dist * dist * mult
        if light.data.type == 'AREA':
            light.data.size = max(radius, 0.5)
        used.append(f"{light.name} = {role.lower()}")
    _view_layer().update()
    extra = len(lights) - 3
    note = f"; {extra} other light(s) left as they were" if extra > 0 else ""
    added = f", added {made}" if made else ""
    return (f"{a['mood'].title()} lighting on '{target.name}' ({', '.join(used)}{added}"
            f"{note})"), target


def _gpu_ready():
    """True / False: whether Blender's preferences have a GPU set up for Cycles; None if that
    can't be read (no Cycles add-on, no window)."""
    try:
        return bool(bpy.context.preferences.addons["cycles"].preferences.has_active_device())
    except Exception:
        return None


def _engine_words(engine):
    return {"CYCLES": "Cycles", "BLENDER_WORKBENCH": "Workbench"}.get(
        engine, "EEVEE" if engine.startswith("BLENDER_EEVEE") else engine.title())


def _render_words(sc=None):
    """The render settings in one line, as the planner and the checks see them (0.21.1: the
    planner saw only the engine, so 'maximum quality' had nothing to compare against)."""
    sc = sc or _scene()
    r = sc.render
    eng = _engine_words(r.engine)
    parts = []
    if r.engine == 'CYCLES':
        c = sc.cycles
        gpu = _gpu_ready()
        dev = "GPU Compute" if c.device == 'GPU' else "CPU"
        dev += ("" if gpu is None else
                " (a GPU is set up in Blender's preferences)" if gpu else
                ", but no GPU is set up in Blender's preferences, so it renders on the CPU"
                if c.device == 'GPU' else " (no GPU is set up in Blender's preferences)")
        parts.append(f"Cycles on {dev}")
        if c.use_adaptive_sampling:
            thr = "automatic" if c.adaptive_threshold <= 0 else f"{c.adaptive_threshold:g}"
            parts.append(f"render samples up to {c.samples} (noise threshold {thr}: each pixel "
                         f"stops once it is that clean)")
        else:
            parts.append(f"render samples {c.samples} (fixed)")
        parts.append(f"render denoising {'on' if c.use_denoising else 'off'}")
        parts.append(f"viewport samples {c.preview_samples}")
        try:
            parts.append(f"light bounces up to {c.max_bounces}")
        except AttributeError:
            pass
    else:
        parts.append(eng)
        try:
            parts.append(f"render samples {sc.eevee.taa_render_samples}")
        except AttributeError:
            pass
    parts.append(f"resolution {r.resolution_x}x{r.resolution_y} at "
                 f"{r.resolution_percentage}%")
    if r.film_transparent:
        parts.append("transparent background")
    return "; ".join(parts)


def _set_if(changes, owner, attr, new, label, show=str):
    """Set a value and note it as 'label old → new' (nothing noted when it already was)."""
    old = getattr(owner, attr)
    same = abs(old - new) < 1e-9 if isinstance(old, float) else old == new
    if not same:
        setattr(owner, attr, new)
        changes.append(f"{label} {show(old)} → {show(new)}")


@tool("render_settings", "rendering", "settings",
      "Set up rendering from a quality preset: the render engine, samples, noise threshold "
      "and denoising, and Cycles on the GPU when one is set up. 'final' only ever raises "
      "quality: a value that is already better is kept. Resolution changes only when given.",
      params={
          "quality": P_choice("what the render is for", {
              "preview": "Quick look / test / draft: fast real-time EEVEE at half resolution.",
              "work_in_progress": "Reviewing lighting and materials: Cycles at 128 samples "
                                  "with denoising (fewer samples than now if more were set: "
                                  "it is meant to be quick).",
              "final": "Final, high-quality, maximum-quality, production or portfolio output: "
                       "Cycles with at least 1024 samples, a noise threshold of 0.01 or finer "
                       "and denoising; values already better are kept.",
          }, "work_in_progress"),
          "resolution_x": P_int("width in pixels; 0 keeps the current width (give a size only "
                                "when the user asks for one)", 0, 0, 16384),
          "resolution_y": P_int("height in pixels; 0 keeps the current height", 0, 0, 16384),
      })
def t_render_settings(a, st):
    sc, q = _scene(), a["quality"]
    r, ch, kept = sc.render, [], []
    if a.get("resolution_x"):
        _set_if(ch, r, "resolution_x", int(a["resolution_x"]), "width")
    if a.get("resolution_y"):
        _set_if(ch, r, "resolution_y", int(a["resolution_y"]), "height")
    old_engine = r.engine
    if q == "preview":
        engine = _set_engine(sc, "eevee")
        try:
            _set_if(ch, sc.eevee, "taa_render_samples", 16, "EEVEE samples")
        except Exception:
            pass
        _set_if(ch, r, "resolution_percentage", 50, "resolution scale", lambda v: f"{v}%")
    else:
        engine = _set_engine(sc, "cycles")
        c = sc.cycles
        if q == "work_in_progress":
            _set_if(ch, c, "samples", 128, "render samples")
            _set_if(ch, c, "use_adaptive_sampling", True, "noise threshold", lambda v: "on" if v else "off")
            _set_if(ch, c, "adaptive_threshold", 0.05, "noise threshold", lambda v: f"{v:g}")
            _set_if(ch, r, "resolution_percentage", 100, "resolution scale", lambda v: f"{v}%")
        else:  # final: raise, never lower (0.21.1: 'maximum' took 4096 samples down to 1024)
            if c.samples >= 1024:
                kept.append(f"render samples {c.samples}")
            else:
                _set_if(ch, c, "samples", 1024, "render samples")
            if c.use_adaptive_sampling and 0 < c.adaptive_threshold <= 0.01:
                kept.append(f"noise threshold {c.adaptive_threshold:g}")
            else:
                if not c.use_adaptive_sampling:
                    _set_if(ch, c, "use_adaptive_sampling", True, "noise threshold",
                            lambda v: "on" if v else "off")
                _set_if(ch, c, "adaptive_threshold", 0.01, "noise threshold",
                        lambda v: "automatic" if v <= 0 else f"{v:g}")
            if r.resolution_percentage >= 100:
                kept.append(f"resolution scale {r.resolution_percentage}%")
            else:
                _set_if(ch, r, "resolution_percentage", 100, "resolution scale",
                        lambda v: f"{v}%")
        _set_if(ch, c, "use_denoising", True, "render denoising", lambda v: "on" if v else "off")
        gpu = _gpu_ready()
        if gpu:
            _set_if(ch, c, "device", 'GPU', "device",
                    lambda v: "GPU Compute" if v == 'GPU' else "CPU")
        elif c.device != 'GPU':
            ch.append("device stays CPU (" + ("no GPU is set up in Blender's preferences > "
                                              "System" if gpu is False else
                                              "couldn't check for a GPU") + ")")
    if old_engine != engine:
        ch.insert(0, f"engine {_engine_words(old_engine)} → {_engine_words(engine)}")
    msg = f"{q.replace('_', ' ').capitalize()} preset: " + ("; ".join(ch) if ch else
                                                            "every value was already set")
    if kept:
        msg += f" (kept, already better than the preset: {', '.join(kept)})"
    msg += f". Now: {r.resolution_x}x{r.resolution_y} at {r.resolution_percentage}%"
    return msg, None


@tool("render", "rendering", "output",
      "Render the current frame or the whole animation to image files on disk.",
      params={
          "frames": P_choice("what to render", {
              "current_frame": "A single still image of the current frame.",
              "animation": "Every frame from start to end as an image sequence.",
          }, "current_frame"),
          "output_folder": P_str("folder for the images ('//' = next to the .blend file)",
                                 "//render/"),
          "file_format": P_choice("image format", {
              "png": "Standard images for viewing, sharing and editing.",
              "openexr": "High dynamic range for compositing / color grading.",
          }, "png"),
      }, confirm="Rendering can take a long time and writes files to disk")
def t_render(a, st):
    sc = _scene()
    folder = a["output_folder"].strip() or "//render/"
    _require_saved_for_relative(folder)
    if sc.camera is None:
        raise ToolError("The scene has no active camera — add one first")
    sc.render.filepath = folder.rstrip("/\\") + "/frame_"
    sc.render.image_settings.file_format = 'PNG' if a["file_format"] == "png" else 'OPEN_EXR'
    anim = a["frames"] == "animation"
    if bpy.app.background:
        bpy.ops.render.render(animation=anim, write_still=not anim)
    else:
        with _override():
            bpy.ops.render.render('INVOKE_DEFAULT', animation=anim, write_still=not anim)
    what = f"frames {sc.frame_start}-{sc.frame_end}" if anim else f"frame {sc.frame_current}"
    return f"Rendering {what} to {sc.render.filepath}", None
