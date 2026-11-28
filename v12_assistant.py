"""
V12 Assistant — a Blender add-on for the V12 project.
Author: José Ortega

    The LLM thinks. Jev decides. Blender executes. Nothing is generated that cannot be edited.

How a request flows (everything happens inside Blender; network calls run on a
background thread so the UI never freezes):

  1. Local LLM (Ollama)  splits the request into small steps          -> "System Two"
  2. Jev (TypeSafe)      routes each step: subsystem -> category -> tool -> "System One"
                         picks discrete options (shape, finish, light type, quality)
                         checks destructive steps were explicitly asked for
  3. Local LLM           fills numeric/name arguments for the chosen tool (JSON schema)
  4. Python              validates and clamps every argument
  5. Blender             runs typed, hand-written tool functions on the main thread

The model never writes Python that gets executed. Every tool below is ordinary,
reviewable code that produces normal, editable Blender data.
"""

__author__ = "José Ortega"

bl_info = {
    "name": "V12 Assistant (Local LLM + Jev)",
    "author": "José Ortega",
    "version": (0, 22, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > Sidebar (N) > V12",
    "description": "Local LLM plans, Jev routes and gates, Blender executes typed tools",
    "category": "3D View",
}

import ast
import base64
import colorsys
import hashlib
import http.client
import io
import json
import math
import os
import queue
import re
import socket
import ssl
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


# =============================================================================
# 1. Parameter specs
# =============================================================================
# kind "choice" parameters are decided by Jev (discrete options).
# Every other kind is filled by the local LLM, then validated in Python.

def P_obj(desc, optional=False):
    return {"kind": "object", "desc": desc, "optional": optional, "default": ""}


def P_num(desc, default, lo, hi):
    return {"kind": "number", "desc": desc, "default": default, "min": lo, "max": hi}


def P_int(desc, default, lo, hi):
    return {"kind": "integer", "desc": desc, "default": default, "min": lo, "max": hi}


def P_vec(desc, default):
    return {"kind": "vector", "desc": desc, "default": list(default)}


def P_color(desc, default):
    return {"kind": "color", "desc": desc, "default": list(default)}


def P_str(desc, default=""):
    return {"kind": "string", "desc": desc, "default": default}


def P_bool(desc, default):
    return {"kind": "boolean", "desc": desc, "default": default}


def P_parts(desc):
    """A structured parts list for build_assembly (filled by the local model, then validated)."""
    return {"kind": "parts", "desc": desc, "default": []}


def P_internal(desc):
    """Filled by code during planning (e.g. the chosen library model), never by a model."""
    return {"kind": "internal", "desc": desc, "default": ""}


def P_choice(desc, options, default, when=None):
    """options: {label: description}. Decided by a Jev Choice question. when=<regex>: only
    asked if the step's own words match it; otherwise the default is used without asking."""
    spec = {"kind": "choice", "desc": desc, "options": options, "default": default}
    if when is not None:
        spec["when"] = when
    return spec


# =============================================================================
# 2. The router tree: subsystems -> categories -> tools
# =============================================================================
# These descriptions are what Jev reads. They carry most of the routing accuracy,
# so each one says what it covers AND how it differs from its neighbours.

UNSUPPORTED = (
    "None of the other options fit: the step needs something this assistant has no tool "
    "for, or it is not about Blender at all."
)

SUBSYSTEMS = {
    "modeling": "Creating or changing geometry and where parts go: adding basic shapes, "
                "moving/rotating/resizing objects, placing objects relative to each other, "
                "duplicating or mirroring parts, parenting or joining parts, modifiers (bevel, "
                "subdivision, mirror, array, thickness, boolean cuts), smooth or flat "
                "shading, and editing the mesh itself with Blender's own mesh operations "
                "(extrude, inset, fill holes, dissolve, merge, flip normals, mark seams, "
                "triangulate...). Not colors or materials, and never cameras or lights — even moving "
                "or arranging cameras and lights belongs to rendering.",
    "texturing": "Surface appearance: materials, colors, paint, metal/glass/plastic/rubber "
                 "finishes, procedural patterns (wood, stone, bricks, checker), photo textures, "
                 "stripes, UV unwrapping, and undoing those changes (restoring an object's "
                 "original materials or textures). Not lights.",
    "rigging": "Skeletons and rigs: creating armatures/bones, binding a mesh to bones with "
               "automatic weights, and rigging vehicles so their wheels spin and steer.",
    "animation": "Motion over time: keyframes on position, rotation or scale at a frame, "
                 "removing or resetting animation and transforms (not materials), "
                 "animating a rigged vehicle (steering its wheels, driving it), and the scene's "
                 "start/end frame and frame rate. Not physics simulations.",
    "simulation": "Physics: objects that fall and collide (rigid body), cloth, collision objects, "
                  "and fluid (liquid or smoke) domains, sources and obstacles.",
    "rendering": "Everything about cameras and lights — adding, moving, aiming, framing, "
                 "spreading or arranging them around objects — plus render engine, quality, "
                 "resolution, and rendering an image or animation to disk.",
    "scene": "Managing the scene as a whole: deleting objects and exporting to a file.",
    "assets": "Getting a READY-MADE 3D model (vehicle, furniture, prop, plant, character...) from "
              "a free online model library and importing it, instead of building it from "
              "basic shapes.",
    "adjust": "Changing something that ALREADY EXISTS, without making anything new: ONE value "
              "of an existing modifier (a wider bevel, more array copies, a geometry-nodes "
              "input), of an existing light or camera (brighter, another colour, focal length, "
              "depth of field), of an existing material's or the world's shader values (a bit "
              "glossier, a texture's scale, background strength), of a constraint or physics "
              "(mass, friction), an object's visibility, or another render, output or "
              "colour-management option (denoising, transparent background, motion blur, file "
              "format); removing, applying or reordering modifiers; and checking and repairing "
              "a geometry-nodes setup. Not adding a new modifier, light, camera or material "
              "(modeling / rendering / texturing do that), and not moving, rotating or scaling.",
}

CATEGORIES = {
    "modeling": {
        "primitives": "Adding a brand-new object with a basic shape (cube, sphere, cylinder, "
                      "cone, plane, monkey).",
        "transform": "Moving, rotating or resizing an object using explicit numbers: "
                     "coordinates, degrees, scale factors, or exact real-world dimensions in "
                     "meters. Not positioning it relative to another object.",
        "placement": "Positioning an object relative to another object without coordinates: on "
                     "top of, under, beside, in front of, behind, at a corner of, centered on, "
                     "or resting on the ground.",
        "duplicate": "Making a separate copy of an object, including a mirrored copy on the "
                     "opposite side (the other wheel, the other headlight, the other leg).",
        "assembly": "Building a whole object (vehicle, furniture, building, robot...) from "
                    "simple parts in one go, parenting one object to another so they move "
                    "together, or merging two objects into a single mesh.",
        "modifiers": "Non-destructive geometry modifiers on one object: rounded/bevelled edges, "
                     "smoothing subdivision, making the mesh itself symmetric, repeating copies "
                     "in a row, adding thickness, cutting a hole with another object (boolean), "
                     "pressing another object softly into its surface (soft dents or grooves "
                     "where it rests).",
        "shading": "Making an object's surface look smooth or faceted (smooth/flat shading). "
                   "Not color or material.",
        "edit_mesh": "Editing the mesh itself, on the whole object or one part of it, with "
                     "one of Blender's own mesh operations: extrude or pull out faces, inset, "
                     "bevel edges into the mesh, bridge, fill holes, subdivide or triangulate "
                     "faces, dissolve or delete faces, merge points by distance, flip or "
                     "recalculate normals, mark seams or sharp edges, split, symmetrize, "
                     "make a wireframe. Changes the geometry for good (not a modifier).",
    },
    "texturing": {
        "materials": "Giving an object or one of its parts a NEW material made in Blender: a "
                     "solid color with a finish (paint, car paint, metal, chrome, glass, "
                     "plastic, rubber such as tyres, glowing), or a procedural pattern from "
                     "shader nodes (wood grain, stone, cells, bricks, checker).",
        "surfaces": "Covering an object or one of its parts with a realistic photo-scanned "
                    "texture of a natural or built surface, downloaded from a free texture "
                    "library: wood with real grain, stone, brick, concrete, rusty or worn "
                    "metal, fabric, leather, marble, tiles, ground. NOT for paint, car paint, "
                    "glass, chrome, plastic or rubber tyres: those are 'materials'.",
        "restore": "UNDOING material and texture changes: putting back the ORIGINAL materials "
                   "and textures an object had before V12 changed them (reset / revert / "
                   "restore the materials, textures, paint or look).",
        "markings": "Painting stripes or bands ONTO an object's existing paint, keeping the "
                    "paint underneath: racing stripes, a centre stripe, a band around it, or "
                    "removing such stripes.",
        "images": "Putting an image FILE the user names (a path to a .png / .jpg) on an "
                  "object. Not for textures the user didn't supply a file for.",
        "uv": "UV unwrapping: flattening the surface into texture coordinates so image "
              "textures map correctly (smart, cube, cylinder, sphere, lightmap).",
        "uv_edit": "Working on UVs that already exist, with one of Blender's own UV "
                   "operations: pack the islands, average their scale, align, weld, rotate or "
                   "reset UVs, mark seams from islands, minimize stretch.",
    },
    "rigging": {
        "armature": "Creating a new armature / skeleton / chain of bones.",
        "skinning": "Binding (parenting) a mesh to an existing armature with automatic weights "
                    "so bones deform it.",
        "vehicle": "Rigging a model that has wheels (car, truck, cart, toy car): bones so the "
                   "wheels spin, the front wheels steer and the body moves as one.",
    },
    "animation": {
        "keyframes": "ADDING keyframes: recording an object's position, rotation or scale at a "
                     "specific frame. Deleting, clearing or removing keyframes is 'reset'; "
                     "steering or driving a rigged vehicle is 'vehicle'.",
        "reset": "Undoing animation and placement: deleting, removing or clearing keyframes "
                 "and animation (of one object or the whole scene), putting a rig back in its "
                 "rest pose, or resetting an object's position, rotation and scale to the "
                 "defaults.",
        "vehicle": "Animating a vehicle that has a rig (wheel and steering bones): turning or "
                   "rotating its front wheels left, right or back to straight over time, or "
                   "driving it forward or backward with the wheels rolling.",
        "timeline": "Setting the scene's start frame, end frame or frames per second.",
    },
    "simulation": {
        "rigid_body": "Solid objects that fall under gravity, bounce, stack and collide, or "
                      "static ground/obstacles for them.",
        "cloth": "Fabric that drapes, hangs or blows: cloth, flags, curtains, tablecloths.",
        "collision": "Making an object a collision obstacle that cloth or particles bump into.",
        "fluid": "Liquid or smoke/fire simulation (Mantaflow): the container domain, the "
                 "source that emits fluid, and obstacles inside the fluid.",
    },
    "rendering": {
        "lighting": "Adding a new light, or arranging lights around an object (key, fill and "
                    "rim lighting) so it is lit well.",
        "camera": "Adding a new camera, framing an existing camera on an object from a "
                  "direction, or spreading all cameras around an object at distances that "
                  "suit their lenses.",
        "settings": "A render quality preset (preview / work in progress / final): engine, "
                    "samples, noise threshold, denoising and resolution together. A single "
                    "named render setting (the device, one sample count, transparent "
                    "background) is 'adjust > setting'.",
        "output": "Actually rendering: the current frame or the whole animation to image files.",
    },
    "scene": {
        "delete": "Deleting / removing an object from the scene.",
        "export": "Exporting the scene or an object to a glTF/GLB file for other software.",
    },
    "assets": {
        "library": "Finding a free ready-made model that matches a description (e.g. 'a red "
                   "car', 'a wooden chair') and importing it into the scene.",
    },
    "adjust": {
        "setting": "Setting ONE value of something that already exists to a new value: a "
                   "modifier's setting, a geometry-nodes input, a light's or camera's own "
                   "setting, a value in an existing material's shader nodes, physics, "
                   "visibility, or a render / output / colour / world option.",
        "modifier_stack": "Removing a modifier (or constraint) from an object, applying a "
                          "modifier so it becomes permanent mesh, or changing the order of an "
                          "object's modifiers. Not changing a modifier's values.",
        "geometry_nodes": "Checking an object's geometry-nodes setup for problems and "
                          "repairing them (nothing shows, instances ignore later modifiers, "
                          "generated mesh lost its material). Not changing one of its inputs: "
                          "that is 'setting'.",
    },
}

TOOLS = {}


def tool(name, subsystem, category, description, params=None, destructive=None,
         confirm=None, creates=False, prepare=None):
    """Register a typed tool.

    destructive: phrase for a Jev Noul check ("delete an object"); the step is blocked
                 unless the request clearly asked for it, and always needs approval.
    confirm:     reason the step always needs approval (e.g. writes files, long render).
    creates:     the tool creates a new object (its `name` arg can be referenced later).
    prepare:     optional background hook run while planning: (cfg, request, step, args,
                 usage, report) -> (args, notes); may raise StepBlocked.
    """
    assert category in CATEGORIES[subsystem], (subsystem, category)

    def deco(fn):
        TOOLS[name] = {
            "name": name, "subsystem": subsystem, "category": category,
            "description": description, "params": params or {}, "fn": fn,
            "destructive": destructive, "confirm": confirm, "creates": creates,
            "prepare": prepare,
        }
        return fn
    return deco


class ToolError(Exception):
    """Raised by tools for expected, user-readable failures."""


# =============================================================================
# 3. bpy helpers (main thread only)
# =============================================================================

def _scene():
    return bpy.context.scene


def _view_layer():
    return bpy.context.view_layer


def _collection():
    try:
        return bpy.context.view_layer.active_layer_collection.collection
    except Exception:
        return bpy.context.scene.collection


def _link(obj):
    _collection().objects.link(obj)


def _select_only(*objs, active=None):
    vl = _view_layer()
    for o in vl.objects:
        try:
            o.select_set(False)
        except (RuntimeError, AttributeError):  # an object removed a moment ago
            pass
    for o in objs:
        try:
            o.select_set(True)
        except RuntimeError:
            pass
    vl.objects.active = active or (objs[0] if objs else None)


def _override(active=None, selected=None):
    """Context override so operators work from timers and background mode."""
    kw = {}
    wm = bpy.context.window_manager
    win = bpy.context.window or (wm.windows[0] if wm and len(wm.windows) else None)
    if win is not None:
        kw["window"] = win
        area = next((a for a in win.screen.areas if a.type == 'VIEW_3D'), None)
        if area is not None:
            kw["area"] = area
            region = next((r for r in area.regions if r.type == 'WINDOW'), None)
            if region is not None:
                kw["region"] = region
    if active is not None:
        kw["active_object"] = active
        kw["object"] = active
    if selected is not None:
        kw["selected_objects"] = list(selected)
        kw["selected_editable_objects"] = list(selected)
    return bpy.context.temp_override(**kw)


def ensure_object_mode():
    """Data-API edits are lost in Edit/Sculpt/Pose mode, so always start in Object mode."""
    if bpy.context.mode == 'OBJECT':
        return
    obj = _view_layer().objects.active
    if obj is not None:
        with _override(active=obj, selected=[obj]):
            bpy.ops.object.mode_set(mode='OBJECT')


def _require_mesh(obj):
    if obj.type != 'MESH':
        raise ToolError(f"'{obj.name}' is a {obj.type.lower()}, not a mesh")


def _world_bbox(obj):
    _view_layer().update()  # matrix_world is stale right after setting location
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


_GEOMETRY_TYPES = {'MESH', 'CURVE', 'CURVES', 'SURFACE', 'META', 'FONT', 'POINTCLOUD', 'VOLUME',
                   'GREASEPENCIL', 'GPENCIL'}


def _hierarchy_bbox(obj):
    """World bbox of an object plus everything parented under it (an empty that groups parts
    measures as the whole group)."""
    _view_layer().update()
    geo = [o for o in [obj, *obj.children_recursive] if o.type in _GEOMETRY_TYPES and
           (o is obj or not o.get("v12_base_piece"))]
    if not geo or (len(geo) == 1 and geo[0] == obj):
        return _world_bbox(obj)
    boxes = [_world_bbox(o) for o in geo]
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes),
                 min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes),
                 max(b[1].z for b in boxes)))
    return lo, hi


def _aim_at(obj, target_point):
    direction = Vector(target_point) - obj.location
    if direction.length > 1e-6:
        obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


def _track_to(obj, target):
    con = obj.constraints.new('TRACK_TO')
    con.target = target
    con.track_axis = 'TRACK_NEGATIVE_Z'
    con.up_axis = 'UP_Y'


def _require_saved_for_relative(path):
    if path.startswith("//") and not bpy.data.is_saved:
        raise ToolError("Save the .blend file first (this path is relative to it), "
                        "or give a full folder path")


# =============================================================================
# 4. Tools — MODELING
# =============================================================================

SHAPES = {
    "cube": "A box with six square faces: crates, boxes, buildings, dice.",
    "uv_sphere": "A smooth round ball built from rings: balls, planets, eyes.",
    "ico_sphere": "A round ball made of even triangles: rocks, low-poly spheres, geodesic domes.",
    "cylinder": "A tube with flat round caps: cans, pillars, wheels, pipes.",
    "cone": "A round base narrowing to a point: cones, spikes, roofs, funnels.",
    "plane": "A single flat square: floor, ground, wall, table top, sheet of cloth.",
    "monkey": "Suzanne, Blender's monkey head test model.",
}


@tool("add_primitive", "modeling", "primitives",
      "Create a new basic mesh shape as editable geometry with UVs.",
      params={
          "shape": P_choice("which basic shape to create", SHAPES, "cube"),
          "name": P_str("name for the new object (empty = use the shape name)"),
          "size": P_num("overall size in meters (edge length or diameter)", 2.0, 0.001, 1000.0),
          "location": P_vec("position [x, y, z] in meters", (0, 0, 0)),
      }, creates=True)
def t_add_primitive(a, st):
    shape, s = a["shape"], a["size"]
    name = a["name"].strip() or shape.replace("_", " ").title().replace(" ", "")
    bm = bmesh.new()
    try:
        bm.loops.layers.uv.new("UVMap")
        if shape == "cube":
            bmesh.ops.create_cube(bm, size=s, calc_uvs=True)
        elif shape == "uv_sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=32, v_segments=16, radius=s / 2, calc_uvs=True)
        elif shape == "ico_sphere":
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=s / 2, calc_uvs=True)
        elif shape in ("cylinder", "cone"):
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=32,
                                  radius1=s / 2, radius2=s / 2 if shape == "cylinder" else 0.0,
                                  depth=s, calc_uvs=True)
        elif shape == "plane":
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=s / 2, calc_uvs=True)
        elif shape == "monkey":
            bmesh.ops.create_monkey(bm, matrix=Matrix.Scale(s / 2, 4), calc_uvs=True)
        else:
            raise ToolError(f"Unknown shape '{shape}'")
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, me)
    _link(obj)
    obj.location = a["location"]
    _select_only(obj)
    return f"Created {shape.replace('_', ' ')} '{obj.name}' ({s * _scene_unit():g} m)", obj


def _set_world_location(obj, loc):
    """Place an object's origin at a point in the scene, whatever it hangs from (0.20 set the
    position in its parent's space: on an import under a scaled root it landed far away)."""
    mw = obj.matrix_world.copy()
    mw.translation = Vector(loc)
    obj.matrix_world = mw
    _view_layer().update()


@tool("move_object", "modeling", "transform",
      "Move an existing object to a position, or by an offset. Not rotation or scale.",
      params={
          "object": P_obj("object to move"),
          "location": P_vec("target position, or offset if relative, in meters", (0, 0, 0)),
          "relative": P_bool("true = move BY this offset, false = move TO this position", False),
      })
def t_move(a, st):
    obj = a["object"]
    v = Vector(a["location"])
    _set_world_location(obj, obj.matrix_world.translation + v if a["relative"] else v)
    w = obj.matrix_world.translation
    return f"Moved '{obj.name}' to {tuple(round(x, 3) for x in w)}", obj


@tool("rotate_object", "modeling", "transform",
      "Rotate an existing object (degrees around X, Y, Z). Not moving or scaling.",
      params={
          "object": P_obj("object to rotate"),
          "rotation_degrees": P_vec("rotation [x, y, z] in degrees", (0, 0, 0)),
          "relative": P_bool("true = rotate BY this amount, false = set this rotation", True),
      })
def t_rotate(a, st):
    """About the scene's own X, Y and Z, around the object's origin (0.20 turned the object about
    its parent's axes, which an import's root has turned)."""
    obj = a["object"]
    R = Euler([math.radians(d) for d in a["rotation_degrees"]], 'XYZ').to_matrix().to_4x4()
    mw = obj.matrix_world.copy()
    t = mw.translation.copy()
    if a["relative"]:
        new = Matrix.Translation(t) @ R @ Matrix.Translation(-t) @ mw
    else:
        loc, _, sca = mw.decompose()
        new = Matrix.LocRotScale(loc, R.to_quaternion(), sca)
    obj.matrix_world = new
    _view_layer().update()
    deg = tuple(round(math.degrees(x), 1) for x in obj.matrix_world.to_euler('XYZ'))
    note = ""
    if obj.parent is not None and _uneven(obj.parent):
        note = (f" (approximate: '{obj.parent.name}' is scaled unevenly, and a turn under it "
                "would need a slant Blender's objects can't hold)")
    return f"Rotated '{obj.name}' to {deg} degrees{note}", obj


@tool("scale_object", "modeling", "transform",
      "Scale an existing object by factors on X, Y, Z (2 = twice as big). Not exact sizes "
      "in meters, not moving or rotating.",
      params={
          "object": P_obj("object to scale"),
          "scale": P_vec("scale factors [x, y, z]; [2,2,2] doubles the size", (1, 1, 1)),
          "relative": P_bool("true = multiply current scale, false = set scale exactly", True),
      })
def t_scale(a, st):
    obj = a["object"]
    f = Vector([max(1e-4, x) for x in a["scale"]])
    obj.scale = Vector(x * y for x, y in zip(obj.scale, f)) if a["relative"] else f
    return f"Scaled '{obj.name}' to {tuple(round(x, 3) for x in obj.scale)}", obj


def _own_scale(obj):
    """The object's scale in the scene, parents included (uneven: the average). Sizes that a
    modifier measures in the object's own units are divided by this, so "2 cm" is 2 cm in the
    scene even on a model under a scaled root (an import scaled 17x)."""
    s = obj.matrix_world.to_scale()
    k = (abs(s.x) + abs(s.y) + abs(s.z)) / 3
    return k if k > 1e-9 else 1.0


def _uneven(obj):
    sc = [abs(x) for x in obj.matrix_world.to_scale()]
    return max(sc) > 1.02 * min(sc)


def _scale_note(obj):
    k = _own_scale(obj)
    if _uneven(obj):
        return (f"; '{obj.name}' is scaled unevenly in the scene, so the size is only right on "
                "average: Blender's modifier keeps one size in the object's own units")
    return "" if abs(k - 1) < 1e-3 else f"; '{obj.name}' is scaled {k:.4g}x in the scene, " \
                                        "so its modifier holds that size divided by it"


@tool("add_bevel", "modeling", "modifiers",
      "Round off / chamfer the sharp edges of a mesh (Bevel modifier). Not smoothing the "
      "whole surface.",
      params={
          "object": P_obj("mesh to bevel"),
          "width": P_num("bevel width in meters", 0.02, 0.0001, 10.0),
          "segments": P_int("number of segments (1 = flat chamfer, 3+ = rounded)", 3, 1, 32),
      })
def t_bevel(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Bevel", 'BEVEL')
    m.width = a["width"] / _own_scale(obj)
    m.segments = a["segments"]
    m.limit_method = 'ANGLE'
    return (f"Bevel on '{obj.name}' (width {a['width'] * _scene_unit():g} m, {a['segments']} segments"
            f"{_scale_note(obj)})"), obj


@tool("add_subdivision", "modeling", "modifiers",
      "Smooth the whole shape by subdividing it into more, rounder faces (Subdivision "
      "Surface). Not edge-only rounding.",
      params={
          "object": P_obj("mesh to subdivide"),
          "levels": P_int("subdivision levels (each level x4 faces)", 2, 1, 5),
      })
def t_subsurf(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Subdivision", 'SUBSURF')
    m.levels = a["levels"]
    m.render_levels = a["levels"]
    return f"Subdivision level {a['levels']} on '{obj.name}'", obj


@tool("add_mirror", "modeling", "modifiers",
      "Make one mesh symmetric by mirroring its own geometry across its axis (Mirror "
      "modifier). Not a separate copied object.",
      params={
          "object": P_obj("mesh to mirror"),
          "axis": P_choice("axis to mirror across", {
              "x": "Left/right symmetry (across the X axis).",
              "y": "Front/back symmetry (across the Y axis).",
              "z": "Top/bottom symmetry (across the Z axis).",
          }, "x"),
      })
def t_mirror(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Mirror", 'MIRROR')
    m.use_axis = [a["axis"] == ax for ax in "xyz"]
    return f"Mirror across {a['axis'].upper()} on '{obj.name}'", obj


@tool("add_array", "modeling", "modifiers",
      "Repeat the object as a row or grid of copies (Array modifier): fences, stairs, chains.",
      params={
          "object": P_obj("mesh to repeat"),
          "count": P_int("number of copies including the original", 3, 2, 1000),
          "relative_offset": P_vec("offset between copies as multiples of object size, "
                                   "e.g. [1,0,0] = side by side along X", (1, 0, 0)),
      })
def t_array(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Array", 'ARRAY')
    m.count = a["count"]
    m.use_relative_offset = True
    m.relative_offset_displace = a["relative_offset"]
    return f"Array of {a['count']} on '{obj.name}'", obj


@tool("add_solidify", "modeling", "modifiers",
      "Give a thin surface real thickness (Solidify modifier): walls, sheets, shells.",
      params={
          "object": P_obj("mesh to thicken"),
          "thickness": P_num("thickness in meters", 0.05, 0.0001, 100.0),
      })
def t_solidify(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = obj.modifiers.new("Solidify", 'SOLIDIFY')
    m.thickness = a["thickness"] / _own_scale(obj)
    return f"Solidify {a['thickness'] * _scene_unit():g} m on '{obj.name}'{_scale_note(obj)}", obj


@tool("set_shading", "modeling", "shading",
      "Make a mesh's faces render smooth (soft) or flat (faceted). Does not change geometry.",
      params={
          "object": P_obj("mesh to shade"),
          "smooth": P_bool("true = smooth shading, false = flat shading", True),
      })
def t_shading(a, st):
    obj = a["object"]
    _require_mesh(obj)
    me = obj.data
    if a["smooth"] and hasattr(me, "shade_smooth"):
        me.shade_smooth()
    elif not a["smooth"] and hasattr(me, "shade_flat"):
        me.shade_flat()
    else:
        me.polygons.foreach_set("use_smooth", [a["smooth"]] * len(me.polygons))
        me.update()
    return f"{'Smooth' if a['smooth'] else 'Flat'} shading on '{obj.name}'", obj


# --- MODELING: real-world size -------------------------------------------------

@tool("set_dimensions", "modeling", "transform",
      "Resize an object to exact real-world dimensions in meters (e.g. a sedan is about "
      "1.8 wide, 4.7 long, 1.45 high). Not a scale factor.",
      params={
          "object": P_obj("object to resize"),
          "dimensions": P_vec("size [x = left-right width, y = front-back length, "
                              "z = height] in meters; 0 = keep that axis", (0, 0, 0)),
          "keep_proportions": P_bool("if only one axis is given, scale the others by the same "
                                     "factor", True),
      })
def t_set_dimensions(a, st):
    obj = a["object"]
    _view_layer().update()
    if obj.type != 'MESH':
        raise ToolError(f"'{obj.name}' is a {obj.type.lower()}; only meshes can be sized")
    # obj.dimensions is measured along the object's own axes. Map them to world axes so
    # "x = left-right width" stays true after a rotation (exact for 90-degree turns).
    rot = obj.matrix_world.to_3x3().normalized()
    to_world = [max(range(3), key=lambda j: abs(rot.col[i][j])) for i in range(3)]
    if sorted(to_world) != [0, 1, 2]:
        to_world = [0, 1, 2]  # odd angle: fall back to the object's own axes
    # its size in the scene along each of its own axes, parents' scale included (0.20 read
    # obj.dimensions, which leaves out the parents: an import's root made sizes 17x off)
    mw3 = obj.matrix_world.to_3x3()
    bb = [Vector(c) for c in obj.bound_box]
    local = Vector([(max(c[i] for c in bb) - min(c[i] for c in bb)) * mw3.col[i].length
                    for i in range(3)])
    cur = [0.0, 0.0, 0.0]
    for i in range(3):
        cur[to_world[i]] = local[i]
    want = [max(0.0, x) for x in a["dimensions"]]
    given = [i for i in range(3) if want[i] > 0]
    if not given:
        raise ToolError("No dimensions given")
    new = list(cur)
    if len(given) == 1 and a["keep_proportions"]:
        i = given[0]
        if cur[i] <= 0:
            raise ToolError("That axis has zero size, so it can't be scaled proportionally")
        f = want[i] / cur[i]
        new = [c * f for c in cur]
    else:
        for i in given:
            if cur[i] <= 0:
                raise ToolError(f"'{obj.name}' is flat along {'XYZ'[i]}, so it can't be "
                                "given a size there — use add_solidify for thickness")
            new[i] = want[i]
    for i in range(3):
        if local[i] > 1e-12:
            obj.scale[i] = obj.scale[i] * new[to_world[i]] / local[i]
    _view_layer().update()
    lo, hi = _world_bbox(obj)
    d = tuple(round(x * _scene_unit(), 3) for x in (hi - lo))
    return f"'{obj.name}' is now {d[0]} x {d[1]} x {d[2]} m (width x length x height)", obj


# --- MODELING: relative placement ------------------------------------------------

ANCHORS = {
    "on_top_of": "Resting on top of the reference: its bottom touches the reference's top, "
                 "centered on it.",
    "under": "Directly below the reference: its top touches the reference's bottom.",
    "in_front_of": "In front of the reference (the -Y side, toward the Front view).",
    "behind": "Behind the reference (the +Y side).",
    "left_of": "To the left of the reference (the -X side).",
    "right_of": "To the right of the reference (the +X side).",
    "centered_on": "At the same center as the reference (inside it, or overlapping it).",
    "front_left_corner": "Centered on the reference's bottom front-left corner: wheels, legs.",
    "front_right_corner": "Centered on the reference's bottom front-right corner: wheels, legs.",
    "back_left_corner": "Centered on the reference's bottom back-left corner: wheels, legs.",
    "back_right_corner": "Centered on the reference's bottom back-right corner: wheels, legs.",
    "on_ground": "Resting on the ground (its bottom at height 0), no reference needed.",
}
_SIDE_ANCHORS = {"in_front_of", "behind", "left_of", "right_of"}


def _place_delta(lo, hi, anchor, ref_box, vertical="same_floor", gap=0.0, inset_fb=0.0,
                 inset_lr=0.0, offset=(0, 0, 0)):
    """How far to move something with world bbox (lo, hi) so it sits at `anchor` of ref_box."""
    size, c_o = hi - lo, (lo + hi) / 2
    t = Vector(c_o)
    if ref_box is not None:
        rlo, rhi = ref_box
        c_r = (rlo + rhi) / 2
    if anchor == "on_ground":
        t.z = size.z / 2
    elif anchor == "on_top_of":
        t = Vector((c_r.x, c_r.y, rhi.z + gap + size.z / 2))
    elif anchor == "under":
        t = Vector((c_r.x, c_r.y, rlo.z - gap - size.z / 2))
    elif anchor == "centered_on":
        t = Vector(c_r)
    elif anchor in _SIDE_ANCHORS:
        t = Vector(c_r)
        if anchor == "in_front_of":
            t.y = rlo.y - gap - size.y / 2
        elif anchor == "behind":
            t.y = rhi.y + gap + size.y / 2
        elif anchor == "left_of":
            t.x = rlo.x - gap - size.x / 2
        else:
            t.x = rhi.x + gap + size.x / 2
        t.z = rlo.z + size.z / 2 if vertical == "same_floor" else c_r.z
    else:  # corners
        front, left = anchor.startswith("front"), "_left_" in anchor
        x = rlo.x if left else rhi.x
        y = rlo.y if front else rhi.y
        x += inset_lr if left else -inset_lr
        y += inset_fb if front else -inset_fb
        t = Vector((x, y, rlo.z))
    t += Vector(offset)
    return t - c_o


def _top_of(o):
    while o.parent is not None:
        o = o.parent
    return o


def _place_check(obj_name, ref_name, anchor, vertical, gap, inset_fb, inset_lr, offset):
    """Main thread, while planning: moving one part of a model relative to another part of
    the same model takes it out of place (0.19.3: a fix step put a donut's sprinkles 'on top
    of' its glaze, which lifted them off it)."""
    o, r = _find_object(obj_name), _find_object(ref_name)
    if o is None or r is None or o == r or _top_of(o) != _top_of(r) or _top_of(o) in (o, r):
        return []
    lo, hi = _hierarchy_bbox(o)
    d = _place_delta(lo, hi, anchor, _hierarchy_bbox(r), vertical, gap, inset_fb, inset_lr,
                     offset)
    if d.length < 1e-4:
        return []
    return [f"'{o.name}' and '{r.name}' are both parts of '{_top_of(o).name}': this moves "
            f"'{o.name}' {d.length:.3g} m out of its place in the model, so this step waits "
            "for your approval"]


def _prepare_place(cfg, request, step, args, usage, report):
    return args, _call_on_main(_place_check, args.get("object", ""), args.get("reference", ""),
                               args.get("anchor", "on_top_of"), args.get("vertical",
                                                                         "same_floor"),
                               float(args.get("gap") or 0.0),
                               float(args.get("inset_front_back") or 0.0),
                               float(args.get("inset_left_right") or 0.0),
                               tuple(args.get("offset") or (0, 0, 0)))


@tool("place_relative", "modeling", "placement",
      "Place an object relative to another object (on top, under, beside, in front, behind, "
      "at a corner, centered) or on the ground. Positions come from the real sizes of both "
      "objects when the step runs.",
      params={
          "object": P_obj("object to place"),
          "anchor": P_choice("where the object goes relative to the reference", ANCHORS,
                             "on_top_of"),
          "reference": P_obj("object to place it relative to (empty only for on_ground)",
                             optional=True),
          "vertical": P_choice("for side placements, how it lines up vertically", {
              "same_floor": "Both stand on the same floor (bottoms aligned): furniture, "
                            "objects standing next to each other.",
              "centered": "Attached at mid-height (centers aligned): handles, lights, mirrors, "
                          "signs on the side of something.",
          }, "same_floor"),
          "gap": P_num("space between the two objects in meters (negative = overlap/embed)",
                       0.0, -100.0, 100.0),
          "inset_front_back": P_num("for corners: move this far (m) toward the reference's "
                                    "center along front-back", 0.0, -100.0, 100.0),
          "inset_left_right": P_num("for corners: move this far (m) toward the reference's "
                                    "center along left-right", 0.0, -100.0, 100.0),
          "offset": P_vec("final nudge [x, y, z] in meters (+X right, -Y front, +Z up)",
                          (0, 0, 0)),
      }, prepare=_prepare_place)
def t_place_relative(a, st):
    obj, ref, anchor = a["object"], a["reference"], a["anchor"]
    if ref is None and anchor != "on_ground":
        raise ToolError(f"'{anchor.replace('_', ' ')}' needs a reference object")
    if ref is not None and ref == obj:
        raise ToolError("An object can't be placed relative to itself")
    lo, hi = _hierarchy_bbox(obj)
    delta = _place_delta(lo, hi, anchor, _hierarchy_bbox(ref) if ref is not None else None,
                         a["vertical"], a["gap"], a["inset_front_back"],
                         a["inset_left_right"], a["offset"])
    obj.matrix_world.translation += delta
    _view_layer().update()
    where = anchor.replace("_", " ") + (f" '{ref.name}'" if ref is not None else "")
    return f"Placed '{obj.name}' {where}", obj


# --- MODELING: duplicates ----------------------------------------------------------

MIRRORS = {
    "none": "A plain copy in the same place (move it afterwards).",
    "left_right": "Mirrored to the opposite left/right side (across X): the right wheel from "
                  "the left wheel, the other headlight.",
    "front_back": "Mirrored to the opposite front/back side (across Y): rear wheels from front "
                  "wheels.",
    "up_down": "Mirrored to the opposite top/bottom side (across Z).",
}


@tool("duplicate_object", "modeling", "duplicate",
      "Make a separate copy of an object, optionally mirrored to the opposite side of a "
      "reference object. Not a modifier: the copy is its own object.",
      params={
          "object": P_obj("object to copy"),
          "name": P_str("name for the copy"),
          "mirror": P_choice("where the copy goes", MIRRORS, "none"),
          "reference": P_obj("object whose center the mirror goes through (empty = world "
                             "center)", optional=True),
          "linked": P_bool("true = copy shares the original's mesh (edit one, both change)",
                           False),
          "offset": P_vec("extra move [x, y, z] in meters for the copy", (0, 0, 0)),
      }, creates=True)
def t_duplicate(a, st):
    obj = a["object"]
    _view_layer().update()
    new = obj.copy()
    if obj.data is not None and not a["linked"]:
        new.data = obj.data.copy()
    new.name = a["name"].strip() or f"{obj.name}.copy"
    for coll in obj.users_collection:
        coll.objects.link(new)
    if a["mirror"] != "none":
        axis = {"left_right": 0, "front_back": 1, "up_down": 2}[a["mirror"]]
        if a["reference"] is not None:
            rlo, rhi = _hierarchy_bbox(a["reference"])
            c = (rlo + rhi) / 2
        else:
            c = Vector((0, 0, 0))
        n = Vector((0, 0, 0))
        n[axis] = 1.0
        refl = Matrix.Scale(-1.0, 4, n)
        world = Matrix.Translation(c) @ refl @ Matrix.Translation(-c)
        # reflect in world, then reflect locally so the copy keeps positive scale
        new.matrix_world = world @ obj.matrix_world @ refl
    if any(a["offset"]):
        new.matrix_world.translation += Vector(a["offset"])
    _select_only(new)
    side = "" if a["mirror"] == "none" else f", mirrored {a['mirror'].replace('_', '/')}"
    return f"Copied '{obj.name}' to '{new.name}'{side}", new


# --- MODELING: assembly ------------------------------------------------------------

@tool("parent_object", "modeling", "assembly",
      "Make one object the child of another so it follows it when moved, keeping where it "
      "is now.",
      params={
          "object": P_obj("child object (the one that follows)"),
          "parent": P_obj("parent object (the one that leads)"),
      })
def t_parent(a, st):
    child, parent = a["object"], a["parent"]
    if child == parent:
        raise ToolError("An object can't be its own parent")
    p = parent
    while p is not None:
        if p == child:
            raise ToolError(f"'{parent.name}' is already under '{child.name}'")
        p = p.parent
    _view_layer().update()
    mw = child.matrix_world.copy()
    child.parent = parent
    child.matrix_world = mw
    return f"'{child.name}' now follows '{parent.name}'", child


@tool("join_objects", "modeling", "assembly",
      "Merge one mesh object into another so they become a single object.",
      params={
          "object": P_obj("object that gets merged in (it stops existing on its own)"),
          "target": P_obj("object that remains and receives the geometry"),
      }, destructive="merge or join objects together into one object")
def t_join(a, st):
    src, dst = a["object"], a["target"]
    if src == dst:
        raise ToolError("Choose two different objects to join")
    for o in (src, dst):
        _require_mesh(o)
    name = src.name
    _select_only(src, dst, active=dst)
    with _override(active=dst, selected=[src, dst]):
        bpy.ops.object.join()
    return f"Joined '{name}' into '{dst.name}'", dst


BOOLEAN_FACE_LIMIT = 150_000   # combined evaluated faces; above this a live cut can freeze
EXACT_FACE_LIMIT = 20_000      # the precise solver is only used on small open meshes
_HEAVY_MODIFIERS = {'SUBSURF', 'MULTIRES', 'BEVEL'}


def _evaluated_mesh_info(obj):
    """(face count, is closed/manifold) of the object as it currently displays."""
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    me = ev.to_mesh()
    try:
        faces = len(me.polygons)
        closed = True
        if faces and faces <= BOOLEAN_FACE_LIMIT:
            bm = bmesh.new()
            try:
                bm.from_mesh(me)
                closed = all(e.is_manifold for e in bm.edges) and \
                    not any(e.is_boundary for e in bm.edges)
            finally:
                bm.free()
        return faces, closed
    finally:
        ev.to_mesh_clear()


def _boolean_cutter_check(obj_name, cutter_name, hide):
    """Main thread: a cutter with its own material looks like a real part of a model (a
    donut's sprinkles), not a throwaway shape; hiding it is then probably not what is meant."""
    c = _find_object(cutter_name)
    if not hide or c is None or c.type != 'MESH':
        return []
    if any(sl.material is not None for sl in c.material_slots):
        return [f"'{c.name}' has its own material, so it looks like a real part, but the cut "
                "shows it as a wireframe and leaves it out of renders. If it should stay "
                "visible (sprinkles sitting in grooves, a peg in its hole), pressing it in is "
                "the better step: this step waits for your approval"]
    return []


def _prepare_boolean(cfg, request, step, args, usage, report):
    return args, _call_on_main(_boolean_cutter_check, args.get("object", ""),
                               args.get("cutter", ""), bool(args.get("hide_cutter", True)))


@tool("boolean_cut", "modeling", "modifiers",
      "Cut the shape of one object out of another (Boolean difference): holes, windows, "
      "wheel arches — sharp-edged, and the cutter is usually just a shape that is hidden. The "
      "cutter stays editable. For soft dents or grooves where one object rests in another, "
      "use pressing in instead.",
      params={
          "object": P_obj("object to cut into"),
          "cutter": P_obj("object whose shape is removed"),
          "hide_cutter": P_bool("true when the cutter is only a shape for the hole (shown as "
                                "a wireframe, left out of renders); false when it is a real "
                                "part that stays visible", True),
      }, prepare=_prepare_boolean)
def t_boolean(a, st):
    obj, cutter = a["object"], a["cutter"]
    if obj == cutter:
        raise ToolError("An object can't cut itself")
    _require_mesh(obj)
    _require_mesh(cutter)
    # The cut is recalculated live on every change, so size it before adding it. Measure the
    # object WITHOUT its smoothing modifiers, because the cut is inserted before them.
    heavy = [m for m in obj.modifiers if m.type in _HEAVY_MODIFIERS and m.show_viewport]
    for m in heavy:
        m.show_viewport = False
    try:
        obj_faces, obj_closed = _evaluated_mesh_info(obj)
    finally:
        for m in heavy:
            m.show_viewport = True
    cut_faces, cut_closed = _evaluated_mesh_info(cutter)
    total = obj_faces + cut_faces
    if total > BOOLEAN_FACE_LIMIT:
        raise ToolError(f"Refused: the cut would work on {total:,} faces (limit "
                        f"{BOOLEAN_FACE_LIMIT:,}) and could freeze Blender. Lower the "
                        f"subdivision of '{obj.name}' or '{cutter.name}' first")
    if obj_closed and cut_closed:
        solver, why = 'MANIFOLD', "fast solver, both meshes are closed"
    elif total <= EXACT_FACE_LIMIT:
        solver, why = 'EXACT', "precise solver, small open mesh"
    else:
        solver, why = 'FLOAT', "fast solver; the mesh is open, so check the result"
    m = obj.modifiers.new("Cut", 'BOOLEAN')
    m.operation = 'DIFFERENCE'
    m.object = cutter
    try:
        m.solver = solver
    except TypeError:
        solver, why = m.solver, "default solver"
    m.show_in_editmode = False
    # Cut first, smooth after: cheaper, and the smoothing then rounds the cut's edges.
    first_heavy = next((i for i, x in enumerate(obj.modifiers)
                        if x.type in _HEAVY_MODIFIERS and x != m), None)
    if first_heavy is not None:
        obj.modifiers.move(len(obj.modifiers) - 1, first_heavy)
    if a["hide_cutter"]:
        cutter.display_type = 'WIRE'
        cutter.hide_render = True
    order = " (placed before smoothing)" if first_heavy is not None else ""
    return (f"'{cutter.name}' cuts into '{obj.name}' — {solver.lower()} solver ({why}), "
            f"{total:,} faces{order}"), obj


# --- MODELING: pressing one object softly into another ------------------------------------
# Sprinkles settled into icing, pebbles pressed into sand, a ball resting in a cushion: soft
# dents in the surface wherever the other object touches or nearly touches it. Done with a
# Geometry Nodes modifier on the surface (Depth, Softness, Detail stay editable inputs), and
# each piece of the pressing object lowered into its dent once, as plain mesh edits, so the
# two objects never depend on each other's result (that would be a dependency cycle).
PRESS_FACE_LIMIT = 2_000_000
PRESS_GROUP = "V12 Press In"
# 2 (0.20.1): Depth and Softness are scene metres, converted inside the group to the surface's
# own units. Version 1 used them as the surface's own units, so a model under a scaled root
# (an import scaled 17x) got dents 17x too deep and too wide.
PRESS_GROUP_VERSION = 2
# The soft edge reaches this share of a piece's thickness beyond it (0.20.0: all of it, which
# made each dent about three times as wide as its sprinkle).
PRESS_SOFT_SHARE = 0.3


def _is_press_group(ng):
    return ng is not None and (ng.get("v12_press") or 0) >= 1


def _press_group():
    ng = next((g for g in bpy.data.node_groups
               if g.get("v12_press") == PRESS_GROUP_VERSION), None)
    if ng is not None:
        return ng
    ng = bpy.data.node_groups.new(PRESS_GROUP, "GeometryNodeTree")
    ng["v12_press"] = PRESS_GROUP_VERSION
    try:
        ng.is_modifier = True
    except AttributeError:
        pass
    it = ng.interface
    it.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    it.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    s = it.new_socket("Presser", in_out='INPUT', socket_type='NodeSocketObject')
    s.description = "The object pressed into this surface"
    s = it.new_socket("Depth", in_out='INPUT', socket_type='NodeSocketFloat')
    s.subtype, s.default_value, s.min_value = 'DISTANCE', 0.005, 0.0
    s.description = "How deep the dents are"
    s = it.new_socket("Softness", in_out='INPUT', socket_type='NodeSocketFloat')
    s.subtype, s.default_value, s.min_value = 'DISTANCE', 0.01, 0.0
    s.description = "How far the dents' soft edges reach beyond the pressing object"
    s = it.new_socket("Detail", in_out='INPUT', socket_type='NodeSocketInt')
    s.default_value, s.min_value, s.max_value = 2, 0, 6
    s.description = "Smooth subdivision levels of the surface, so small dents have the points " \
                    "to show (each level makes four times the faces)"
    N, L = ng.nodes.new, ng.links.new
    gi, go = N("NodeGroupInput"), N("NodeGroupOutput")
    sub = N("GeometryNodeSubdivisionSurface")
    info = N("GeometryNodeObjectInfo")
    info.transform_space = 'RELATIVE'
    real = N("GeometryNodeRealizeInstances")
    prox = N("GeometryNodeProximity")
    prox.target_element = 'FACES'
    # a point INSIDE the pressing object counts as touching it (distance 0): otherwise the
    # floor of a groove is shallower in its middle, where the nearest side is farther away
    side = N("GeometryNodeSampleNearestSurface")
    try:
        side.data_type = 'FLOAT_VECTOR'
    except (AttributeError, TypeError):
        pass
    side_n = N("GeometryNodeInputNormal")
    pos = N("GeometryNodeInputPosition")
    away = N("ShaderNodeVectorMath")
    away.operation = 'SUBTRACT'
    signed = N("ShaderNodeVectorMath")
    signed.operation = 'DOT_PRODUCT'
    behind = N("ShaderNodeMath")      # the point is behind the side it is nearest to...
    behind.operation = 'LESS_THAN'
    behind.inputs[1].default_value = -1e-7
    close = N("ShaderNodeMath")       # ...and close to it: a point inside a piece can't be
    close.operation = 'LESS_THAN'     # farther from its side than the soft edge reaches
    inside = N("ShaderNodeMath")      # (pieces that overlap each other confuse the first test
    inside.operation = 'MULTIPLY'     # alone, far from either)
    outside = N("ShaderNodeMath")
    outside.operation = 'SUBTRACT'
    outside.inputs[0].default_value = 1.0
    eff = N("ShaderNodeMath")
    eff.operation = 'MULTIPLY'
    fall = N("ShaderNodeMapRange")
    fall.interpolation_type, fall.clamp = 'SMOOTHSTEP', True
    fall.inputs["From Min"].default_value = 0.0
    fall.inputs["To Min"].default_value = 1.0
    fall.inputs["To Max"].default_value = 0.0
    deep = N("ShaderNodeMath")
    deep.operation = 'MULTIPLY'
    inward = N("ShaderNodeMath")
    inward.operation = 'MULTIPLY'
    inward.inputs[1].default_value = -1.0
    normal = N("GeometryNodeInputNormal")
    scale = N("ShaderNodeVectorMath")
    scale.operation = 'SCALE'
    setp = N("GeometryNodeSetPosition")
    # Distances below are measured in the surface's own units (the pressing object comes in
    # relative to it); Depth and Softness are scene metres. Convert with the surface's scale in
    # the scene, parents included (uneven scales: their average).
    me_obj = N("GeometryNodeSelfObject")
    me_info = N("GeometryNodeObjectInfo")
    me_info.transform_space = 'ORIGINAL'
    me_abs = N("ShaderNodeVectorMath")
    me_abs.operation = 'ABSOLUTE'
    me_avg = N("ShaderNodeVectorMath")
    me_avg.operation = 'DOT_PRODUCT'
    me_avg.inputs[1].default_value = (1 / 3, 1 / 3, 1 / 3)
    depth_own = N("ShaderNodeMath")
    depth_own.operation = 'DIVIDE'
    soft_own = N("ShaderNodeMath")
    soft_own.operation = 'DIVIDE'
    L(me_obj.outputs[0], me_info.inputs["Object"])
    L(me_info.outputs["Scale"], me_abs.inputs[0])
    L(me_abs.outputs["Vector"], me_avg.inputs[0])
    L(gi.outputs["Depth"], depth_own.inputs[0])
    L(me_avg.outputs["Value"], depth_own.inputs[1])
    L(gi.outputs["Softness"], soft_own.inputs[0])
    L(me_avg.outputs["Value"], soft_own.inputs[1])
    L(gi.outputs["Geometry"], sub.inputs[0])
    L(gi.outputs["Detail"], sub.inputs["Level"])
    L(gi.outputs["Presser"], info.inputs["Object"])
    L(info.outputs["Geometry"], real.inputs[0])
    L(real.outputs[0], prox.inputs[0])
    vec_in = next((i for i in side.inputs if i.name == "Value" and i.type == 'VECTOR'), None)
    vec_out = next((o for o in side.outputs if o.type == 'VECTOR'), None)
    if vec_in is not None and vec_out is not None:
        L(real.outputs[0], side.inputs[0])
        L(side_n.outputs["Normal"], vec_in)
        # the side's direction AT the nearest point the distance came from, so a point about
        # as far from two pieces can't take one's distance and the other's direction
        L(prox.outputs["Position"], side.inputs["Sample Position"])
        L(pos.outputs["Position"], away.inputs[0])
        L(prox.outputs["Position"], away.inputs[1])
        L(away.outputs["Vector"], signed.inputs[0])
        L(vec_out, signed.inputs[1])
        L(signed.outputs["Value"], behind.inputs[0])
        L(prox.outputs["Distance"], close.inputs[0])
        L(soft_own.outputs[0], close.inputs[1])
        L(behind.outputs[0], inside.inputs[0])
        L(close.outputs[0], inside.inputs[1])
        L(inside.outputs[0], outside.inputs[1])
        L(outside.outputs[0], eff.inputs[0])
        L(prox.outputs["Distance"], eff.inputs[1])
        L(eff.outputs[0], fall.inputs["Value"])
    else:   # a Blender whose sampling node can't give a vector: plain distance
        for n in (side, side_n, pos, away, signed, behind, close, inside, outside, eff):
            ng.nodes.remove(n)
        side = side_n = pos = away = signed = behind = close = inside = outside = eff = None
        L(prox.outputs["Distance"], fall.inputs["Value"])
    L(soft_own.outputs[0], fall.inputs["From Max"])
    L(fall.outputs["Result"], deep.inputs[0])
    L(depth_own.outputs[0], deep.inputs[1])
    L(deep.outputs[0], inward.inputs[0])
    L(normal.outputs["Normal"], scale.inputs["Vector"])
    L(inward.outputs[0], scale.inputs["Scale"])
    L(sub.outputs[0], setp.inputs["Geometry"])
    L(scale.outputs["Vector"], setp.inputs["Offset"])
    L(setp.outputs["Geometry"], go.inputs["Geometry"])
    for i, n in enumerate(n for n in (gi, sub, info, real, prox, side, side_n, pos, away,
                                      signed, behind, close, inside, outside, eff, fall, deep,
                                      inward, normal, scale, setp, go) if n is not None):
        n.location = (220 * i, 0)
    for i, n in enumerate((me_obj, me_info, me_abs, me_avg, depth_own, soft_own)):
        n.location = (220 * i, -420)
    return ng


def _press_input_ids(ng):
    return {it.name: it.identifier for it in ng.interface.items_tree
            if getattr(it, "item_type", "") == 'SOCKET' and it.in_out == 'INPUT'}


def _world_coords(o, me=None):
    import numpy as np
    me = me or o.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(o.matrix_world)
    return co @ m[:3, :3].T + m[:3, 3]


def _press_earlier(obj, presser):
    """V12 press-ins already on `obj` by this same presser: running the step again replaces
    them instead of stacking a second set of dents (and lowering the pieces twice)."""
    out = []
    for m in obj.modifiers:
        if m.type != 'NODES' or not _is_press_group(m.node_group):
            continue
        try:
            if _gn_get(m, _press_input_ids(m.node_group)["Presser"]) == presser:
                out.append(m)
        except Exception:
            pass
    return out


def _press_sunk(obj, mod):
    """How far an earlier press-in lowered the pieces. Recorded on the surface object from
    0.20.1; before that (0.20.0) the pieces were lowered by exactly the Depth it was given."""
    rec = obj.get("v12_press_sunk")
    if rec is not None and mod.name in rec.keys():
        return float(rec[mod.name]), True
    try:
        return float(_gn_get(mod, _press_input_ids(mod.node_group)["Depth"])), False
    except Exception:
        return 0.0, False


def _press_record(obj, mod_name, sunk):
    rec = obj.get("v12_press_sunk")
    if rec is None:
        obj["v12_press_sunk"] = {}
        rec = obj["v12_press_sunk"]
    rec[mod_name] = float(sunk)


def _press_forget(obj, mod_name):
    rec = obj.get("v12_press_sunk")
    if rec is not None and mod_name in rec.keys():
        del rec[mod_name]


def _press_move_pieces(obj, presser, pieces, amount, reach, outward):
    """Move each piece of `presser` that rests on `obj` by `amount` along the surface's normal
    where it is nearest: inward to lower it into its dent, outward to lift it back out.
    The surface as it is evaluated now. -> how many pieces moved."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    tree = BVHTree.FromObject(obj, dg)
    mw, mw_inv = obj.matrix_world, obj.matrix_world.inverted()
    nmat = mw_inv.transposed().to_3x3()
    world = _world_coords(presser)
    local = np.empty(len(presser.data.vertices) * 3)
    presser.data.vertices.foreach_get("co", local)
    local = local.reshape(-1, 3)
    to_local = np.array(presser.matrix_world.inverted().to_3x3())
    sign = 1.0 if outward else -1.0
    moved = 0
    for vs in pieces:
        c = world[vs].mean(axis=0)
        loc, n, _, _ = tree.find_nearest(mw_inv @ Vector(c))
        if loc is None:
            continue
        if ((mw @ loc) - Vector(c)).length > reach + float(np.ptp(world[vs], axis=0).max()) / 2:
            continue   # not resting on this surface
        nw = (nmat @ n).normalized()
        local[vs] += to_local @ (sign * np.array(nw) * amount)
        moved += 1
    presser.data.vertices.foreach_set("co", local.ravel())
    presser.data.update()
    return moved


def _press_measure(obj, presser, replacing=()):
    """Main thread. Sizes that decide the automatic depth, softness and detail:
    thickness of the presser's pieces (median of each piece's smallest side), the surface's
    median edge length and face count, and the room beneath it, with every earlier press-in
    turned off. Earlier press-ins in `replacing` don't count towards the detail already
    added (they are about to be removed)."""
    import numpy as np
    pieces = _loose_pieces(presser) or [list(range(len(presser.data.polygons)))]
    world = _world_coords(presser)
    me = presser.data
    polys_v = [p.vertices for p in me.polygons]
    piece_verts, thick = [], []
    for faces in pieces:
        vs = np.unique(np.fromiter((v for f in faces for v in polys_v[f]), dtype=np.int64))
        if not len(vs):
            continue
        piece_verts.append(vs)
        pts = world[vs] - world[vs].mean(axis=0)
        if len(vs) < 4:
            thick.append(float(np.ptp(pts, axis=0).max()))
            continue
        # the piece's own axes, so a sprinkle lying at an angle is as thick as it really is
        _, axes = np.linalg.eigh(pts.T @ pts)
        thick.append(float(np.ptp(pts @ axes, axis=0).min()))
    t = float(np.median(thick)) if thick else 0.0
    if t <= 1e-6:   # flat pieces (decals, planes): go by their size instead
        sizes = [float(np.ptp(world[vs], axis=0).max()) for vs in piece_verts]
        t = 0.2 * float(np.median(sizes)) if sizes else 0.01
    off = [m for m in obj.modifiers if m.type == 'NODES' and _is_press_group(m.node_group)
           and m.show_viewport]
    prior = 0   # the detail earlier press-ins already add: the levels of each one multiply
    for m in off:
        if m not in replacing:
            try:
                prior += int(_gn_get(m, _press_input_ids(m.node_group)["Detail"]))
            except Exception:
                pass
        m.show_viewport = False
    try:
        _view_layer().update()
        dg = bpy.context.evaluated_depsgraph_get()
        ev = obj.evaluated_get(dg)
        mesh = ev.to_mesh()
        try:
            faces = len(mesh.polygons)
            co = _world_coords(obj, mesh)
            ed = np.empty(len(mesh.edges) * 2, dtype=np.int64)
            mesh.edges.foreach_get("vertices", ed)
            ed = ed.reshape(-1, 2)
            edge = float(np.median(np.linalg.norm(co[ed[:, 0]] - co[ed[:, 1]], axis=1))) \
                if len(ed) else 0.0
        finally:
            ev.to_mesh_clear()
        # the room beneath the surface as it was before any dent (0.20.0 measured it with
        # earlier dents on, which made a second press-in's room look smaller than it is)
        gap, under = _press_room(obj, presser, piece_verts, world, t)
    finally:
        for m in off:
            m.show_viewport = True
        _view_layer().update()
    return {"pieces": piece_verts, "thickness": t, "faces": faces, "edge": edge,
            "prior": prior, "gap": gap, "under": under}


def _press_room(obj, presser, piece_verts, world, t):
    """How far the surface can go in before it reaches what is beneath it: another object
    (the donut under its icing) or its own other side (a thick shell). Measured straight in
    from the surface under each piece; the 10th percentile, so few dents can go through.
    -> (gap in meters or None when nothing is beneath within reach, the name of what is)."""
    import numpy as np
    from mathutils.bvhtree import BVHTree
    dg = bpy.context.evaluated_depsgraph_get()
    mine = BVHTree.FromObject(obj, dg)
    mw, mw_inv = obj.matrix_world, obj.matrix_world.inverted()
    nmat = mw_inv.transposed().to_3x3()
    lo, hi = _hierarchy_bbox(obj)
    others = []
    for o in bpy.context.view_layer.objects:
        if o in (obj, presser) or o.type != 'MESH' or not o.visible_get():
            continue
        olo, ohi = _hierarchy_bbox(o)
        if all(olo[i] <= hi[i] and ohi[i] >= lo[i] for i in range(3)):
            others.append((o, BVHTree.FromObject(o, dg), o.matrix_world.inverted()))
    reach = max(10 * t, 1e-4)
    hits, names = [], {}
    step = max(1, len(piece_verts) // 400)
    for vs in piece_verts[::step]:
        c = world[vs].mean(axis=0)
        loc, n, _, _ = mine.find_nearest(mw_inv @ Vector(c))
        if loc is None:
            continue
        p = mw @ loc
        nw = (nmat @ n).normalized()
        start = p - nw * (1e-4 * max(1.0, reach))
        best, who = None, None
        hit = mine.ray_cast(mw_inv @ start, (mw_inv.to_3x3() @ -nw).normalized(), reach)
        if hit[0] is not None:
            best, who = ((mw @ hit[0]) - p).length, obj.name
        for o, tree, inv in others:
            h = tree.ray_cast(inv @ start, (inv.to_3x3() @ -nw).normalized(), reach)
            if h[0] is not None:
                d = ((o.matrix_world @ h[0]) - p).length
                if best is None or d < best:
                    best, who = d, o.name
        if best is not None:
            hits.append(best)
            names[who] = names.get(who, 0) + 1
    if len(hits) < max(3, len(piece_verts[::step]) // 4):
        return None, ""
    return float(np.percentile(hits, 10)), max(names, key=names.get)


def _press_settings(meas, depth=0.0, softness=0.0):
    """Automatic values: dents 40% of a piece's thickness deep, soft edges reaching
    PRESS_SOFT_SHARE of its thickness beyond it, and enough smooth subdivision that a piece
    spans four of the surface's edges and its soft edge two (fewer makes a groove's outline
    jagged) — within PRESS_FACE_LIMIT faces."""
    t = meas["thickness"]
    gap = meas.get("gap")
    notes = []
    if not depth:
        depth = 0.4 * t
        if gap is not None and depth > 0.6 * gap:   # leave room above what is beneath
            depth = 0.6 * gap
            notes.append(f"dents kept to {depth * _scene_unit() * 1000:.3g} mm so they don't reach "
                         f"'{meas.get('under', '')}' beneath ({gap * _scene_unit() * 1000:.3g} mm in)")
    elif gap is not None and depth > 0.8 * gap:
        notes.append(f"dents {depth * _scene_unit() * 1000:.3g} mm deep reach '{meas.get('under', '')}' beneath "
                     f"({gap * _scene_unit() * 1000:.3g} mm in), so it may show through")
    softness = softness or PRESS_SOFT_SHARE * t
    want_edge = max(1e-6, min(t / 4, softness / 2))
    prior = meas.get("prior", 0)   # an earlier press-in on this surface already subdivides
    level = 0
    while level < 6 and meas["edge"] / (2 ** (prior + level)) > want_edge:
        level += 1
    while level and meas["faces"] * 4 ** (prior + level) > PRESS_FACE_LIMIT:
        level -= 1
    got = meas["edge"] / (2 ** (prior + level))
    if got > 1.5 * want_edge:   # a little short of the aim doesn't show; this much does
        notes.append(f"the surface can't be made fine enough for these dents within "
                     f"{PRESS_FACE_LIMIT:,} faces (its edges {got * _scene_unit() * 1000:.3g} mm, against "
                     f"{want_edge * _scene_unit() * 1000:.3g} mm wanted), so they will look coarse")
    return depth, softness, level, notes


def _press_check(obj_name, presser_name, depth, softness):
    """Main thread, while planning: what pressing in will do, in numbers."""
    o, pr = _find_object(obj_name), _find_object(presser_name)
    if o is None or pr is None:
        return []
    u = _scene_unit()           # the planner's metres, in this scene's units (as run_step does)
    depth, softness = (depth or 0.0) / u, (softness or 0.0) / u
    if o.type != 'MESH' or pr.type != 'MESH':
        return []
    earlier = _press_earlier(o, pr)
    meas = _press_measure(o, pr, replacing=earlier)
    d, s, level, notes = _press_settings(meas, depth, softness)
    total = meas["faces"] * 4 ** (meas["prior"] + level)
    out = [f"{len(meas['pieces'])} piece(s) of '{pr.name}', about {meas['thickness'] * 1000:.3g} "
           f"mm thick: dents {d * _scene_unit() * 1000:.3g} mm deep with soft edges {s * _scene_unit() * 1000:.3g} mm wide; "
           f"'{o.name}' smoothly subdivided {level}x more ({total:,} faces)"]
    for m in earlier:
        sunk, recorded = _press_sunk(o, m)
        if recorded:
            out.append(f"replaces the earlier press-in '{m.name}' by '{pr.name}': its dents are "
                       f"removed and the pieces lifted back {sunk * _scene_unit() * 1000:.3g} mm first")
        else:
            out.append(f"replaces the earlier press-in '{m.name}' by '{pr.name}' (made by V12 "
                       f"0.20.0, which got the dents' size wrong on scaled models): its dents are "
                       f"removed and the pieces lifted back by its Depth, {sunk * _scene_unit() * 1000:.3g} mm, "
                       "before pressing in again. Unsure if that Depth was edited by hand since: "
                       "waits for your approval (Ctrl+Z on that earlier run is the exact undo)")
    sc = o.matrix_world.to_scale()
    if max(abs(x) for x in sc) > 1.02 * min(abs(x) for x in sc):
        out.append(f"'{o.name}' is scaled unevenly in the scene ({sc.x:.3g}, {sc.y:.3g}, "
                   f"{sc.z:.3g}): the dents' sizes are only approximate")
    for m in o.modifiers:
        if m.type == 'BOOLEAN' and getattr(m, "object", None) == pr:
            out.append(f"'{o.name}' still has the boolean cut '{m.name}' by '{pr.name}': remove "
                       "it if the grooves should be soft (this step leaves it)")
    if pr.display_type in ('WIRE', 'BOUNDS') or pr.hide_render:
        out.append(f"'{pr.name}' is shown as a wireframe or left out of renders (an earlier "
                   "cut does that): it will be shown normally again")
    return out + notes


def _prepare_press(cfg, request, step, args, usage, report):
    return args, _call_on_main(_press_check, args.get("object", ""), args.get("presser", ""),
                               float(args.get("depth") or 0.0),
                               float(args.get("softness") or 0.0))


@tool("press_into", "modeling", "modifiers",
      "Press one object softly into another's surface: soft dents or grooves wherever it "
      "touches or nearly touches it, and each of its pieces lowered into its dent — "
      "sprinkles settled into icing or glaze, pebbles pressed into sand, a ball resting in a "
      "cushion, studs sunk into leather. Both objects stay visible. The dents are an "
      "editable Geometry Nodes modifier (depth, softness, detail). Not a hole: for that, a "
      "boolean cut.",
      params={
          "object": P_obj("the soft surface that gets the dents (icing, glaze, sand, cushion)"),
          "presser": P_obj("the object pressed into it (sprinkles, pebbles, a ball)"),
          "depth": P_num("how deep the dents are, in meters (0 = automatic: 40% of the "
                         "thickness of the presser's pieces)", 0.0, 0.0, 10.0),
          "softness": P_num("how far the dents' soft edges reach beyond the presser, in "
                            "meters (0 = automatic)", 0.0, 0.0, 10.0),
          "sink": P_bool("also lower each piece of the presser into its dent so it rests in "
                         "it", True),
      }, prepare=_prepare_press)
def t_press_into(a, st):
    import numpy as np
    from mathutils.bvhtree import BVHTree
    obj, pr = a["object"], a["presser"]
    if obj == pr:
        raise ToolError("An object can't be pressed into itself")
    _require_mesh(obj)
    _require_mesh(pr)
    can_move = pr.data.users == 1 and pr.data.shape_keys is None
    notes = []
    # 0. an earlier press-in by the same presser is replaced, not stacked: its dents go and
    #    its pieces are lifted back out first, so they aren't lowered twice
    earlier = _press_earlier(obj, pr)
    if earlier:
        lift = 0.0
        names = []
        for m in earlier:
            sunk_m, _ = _press_sunk(obj, m)
            lift += sunk_m
            names.append(m.name)
            # flat again but still subdivided: the very surface the pieces were lowered along,
            # so lifting them retraces the same normals
            try:
                _gn_set(m, _press_input_ids(m.node_group)["Depth"], 0.0)
            except Exception:
                pass
        _view_layer().update()
        back = 0
        if lift > 0 and can_move:
            pre = _press_measure(obj, pr)
            back = _press_move_pieces(obj, pr, pre["pieces"], lift,
                                      2 * pre["thickness"] + lift, outward=True)
        for m in earlier:
            _press_forget(obj, m.name)
            obj.modifiers.remove(m)
        _view_layer().update()
        notes.append(f"replaced the earlier press-in {', '.join(repr(n) for n in names)}"
                     + (f": {back} pieces lifted back {lift * _scene_unit() * 1000:.3g} mm first" if back else ""))
    meas = _press_measure(obj, pr)
    depth, soft, level, more = _press_settings(meas, a["depth"], a["softness"])
    notes += more
    total = meas["faces"] * 4 ** (meas["prior"] + level)
    if total > PRESS_FACE_LIMIT:
        raise ToolError(f"Refused: '{obj.name}' already has {meas['faces']:,} faces; pressing "
                        f"in needs it under {PRESS_FACE_LIMIT:,}")
    # 1. the modifier, still flat (Depth 0): the surface as it will be once subdivided
    ng = _press_group()
    mod = obj.modifiers.new("Press In", 'NODES')
    mod.node_group = ng
    ids = _press_input_ids(ng)
    _gn_set(mod, ids["Presser"], pr)
    _gn_set(mod, ids["Depth"], 0.0)
    _gn_set(mod, ids["Softness"], float(soft))
    _gn_set(mod, ids["Detail"], int(level))
    _view_layer().update()
    world = _world_coords(pr)
    if not a["depth"]:
        # smooth subdivision draws a coarse surface in a little: measure the room again on
        # the subdivided surface, so the dents can't go through what is beneath
        gap, under = _press_room(obj, pr, meas["pieces"], world, meas["thickness"])
        if gap is not None and depth > 0.6 * gap:
            depth = 0.6 * gap
            notes = [n for n in notes if not n.startswith("dents kept to")]
            notes.append(f"dents kept to {depth * _scene_unit() * 1000:.3g} mm so they don't reach '{under}' "
                         f"beneath ({gap * _scene_unit() * 1000:.3g} mm in)")
    # 2. lower each piece into the surface, along the surface's normal where it is nearest
    sunk = 0
    if a["sink"]:
        if pr.data.users > 1:
            notes.append(f"pieces not lowered: '{pr.name}' shares its mesh with other objects")
        elif pr.data.shape_keys is not None:
            notes.append(f"pieces not lowered: '{pr.name}' has shape keys")
        else:
            sunk = _press_move_pieces(obj, pr, meas["pieces"], depth,
                                      2 * meas["thickness"] + soft, outward=False)
    # remembered, so running the step again can lift them back out before pressing anew
    _press_record(obj, mod.name, depth if sunk else 0.0)
    # 3. the dents
    _gn_set(mod, ids["Depth"], float(depth))
    shown = ""
    if pr.display_type in ('WIRE', 'BOUNDS') or pr.hide_render:
        pr.display_type, pr.hide_render = 'TEXTURED', False
        shown = f"; '{pr.name}' shown normally again"
    _view_layer().update()
    left = [m.name for m in obj.modifiers if m.type == 'BOOLEAN' and
            getattr(m, "object", None) == pr]
    if left:
        notes.append(f"the boolean cut '{left[0]}' by '{pr.name}' is still on '{obj.name}'")
    msg = (f"'{pr.name}' pressed into '{obj.name}': dents {depth * _scene_unit() * 1000:.3g} mm deep, soft "
           f"edges {soft * _scene_unit() * 1000:.3g} mm, detail {level} ({total:,} faces)"
           + (f"; {sunk} of {len(meas['pieces'])} pieces lowered into them" if a["sink"] else "")
           + shown + ". Depth, Softness and Detail are on its 'Press In' modifier")
    return msg + (f" ({'; '.join(notes)})" if notes else ""), obj



# =============================================================================
# 5. Tools — TEXTURING
# =============================================================================

FINISHES = {
    "matte": "Non-shiny, diffuse surface: chalk, unpolished paint, clay, paper, concrete.",
    "glossy": "Shiny non-metal: glossy plastic, lacquer, ceramic glaze, new car paint, painted "
              "wheel rims.",
    "polished_metal": "Mirror-like metal: chrome, polished steel, gold or silver jewelry.",
    "brushed_metal": "Satin/brushed or worn metal: brushed aluminium, steel, iron, copper.",
    "glass": "Transparent and refractive: glass, water, ice, clear plastic.",
    "rubber": "Very rough soft surface: rubber, tyres, felt, foam, fabric.",
    "emissive": "Glows and emits light: neon tube, lamp shade, screen, lava.",
}

_FINISH_VALUES = {
    "matte": dict(metallic=0.0, roughness=0.8),
    "glossy": dict(metallic=0.0, roughness=0.15),
    "polished_metal": dict(metallic=1.0, roughness=0.08),
    "brushed_metal": dict(metallic=1.0, roughness=0.35),
    "glass": dict(metallic=0.0, roughness=0.0, transmission=1.0, ior=1.5),
    "rubber": dict(metallic=0.0, roughness=0.95),
    "emissive": dict(metallic=0.0, roughness=0.5, emission=5.0),
}


def _set_input(node, names, value):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = value
            return True
    return False


def _new_material(name):
    mat = bpy.data.materials.new(name)
    mat["v12_made"] = True  # so 'restore original materials' can clean up after itself
    try:
        if not mat.use_nodes:
            mat.use_nodes = True
    except Exception:
        pass  # Blender 5+: node materials are always on
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        raise ToolError("Could not find a Principled BSDF node in the new material")
    return mat, bsdf


def _set_viewport_color(mat, rgb, finish="matte"):
    """Solid-view and Workbench colors come from these, not from the shader nodes."""
    v = _FINISH_VALUES.get(finish, _FINISH_VALUES["matte"])
    mat.diffuse_color = (*rgb, 0.35 if finish == "glass" else 1.0)
    mat.metallic = v["metallic"]
    mat.roughness = v["roughness"]


def _apply_finish(bsdf, finish, rgb):
    v = _FINISH_VALUES[finish]
    _set_input(bsdf, ["Base Color"], (*rgb, 1.0))
    _set_input(bsdf, ["Metallic"], v["metallic"])
    _set_input(bsdf, ["Roughness"], v["roughness"])
    if "transmission" in v:
        _set_input(bsdf, ["Transmission Weight", "Transmission"], v["transmission"])
        _set_input(bsdf, ["IOR"], v["ior"])
    if "emission" in v:
        _set_input(bsdf, ["Emission Color", "Emission"], (*rgb, 1.0))
        _set_input(bsdf, ["Emission Strength"], v["emission"])


def _assign_material(obj, mat):
    if not hasattr(obj.data, "materials"):
        raise ToolError(f"'{obj.name}' ({obj.type.lower()}) can't hold materials")
    if len(obj.data.materials):
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def P_part(desc):
    """Which part of the step's object, in the user's words ('cap', 'body'); Jev maps it to a
    real piece of the model while planning (see resolve_part)."""
    return {"kind": "string", "default": "", "part_of": "object",
            "desc": desc + ". Keep every word that says WHICH one of several alike: "
                           "'front-left leg', 'top shelf', 'rear wheels', not 'leg', 'shelf', "
                           "'wheels'"}


# --- parts: which piece of an object a texturing step means --------------------------------

PIECE_MAX_FACES = 150000
MAX_REGIONS = 24      # above this many parts, matching ones are kept as families
MAX_FAMILIES = 16
CREASE_ANGLE = math.radians(30)   # a surface folding inward more sharply than this is a seam


_PIECES_CACHE = {}


def _loose_pieces(obj):
    """The disconnected pieces of a mesh as face-index lists, sorted bottom-up in the mesh's
    own coordinates (so the numbering survives moving the object). Vertices at the same spot
    count as joined: exported models often split them at hard edges."""
    me = obj.data
    if not len(me.polygons) or len(me.polygons) > PIECE_MAX_FACES:
        return []
    v0, v1 = me.vertices[0].co, me.vertices[-1].co
    fp = (me.as_pointer(), len(me.vertices), len(me.polygons),
          tuple(round(x, 6) for x in (*v0, *v1)))
    if fp in _PIECES_CACHE:
        return [list(p) for p in _PIECES_CACHE[fp]]
    pieces = _loose_pieces_uncached(me)
    if len(_PIECES_CACHE) > 64:
        _PIECES_CACHE.clear()
    _PIECES_CACHE[fp] = [tuple(p) for p in pieces]
    return pieces


def _loose_pieces_uncached(me):
    parent = list(range(len(me.vertices)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    spot = {}
    for v in me.vertices:
        k = (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
        if k in spot:
            union(v.index, spot[k])
        else:
            spot[k] = v.index
    for p in me.polygons:
        vs = p.vertices
        for j in range(1, len(vs)):
            union(vs[0], vs[j])
    groups = {}
    for p in me.polygons:
        groups.setdefault(find(p.vertices[0]), []).append(p.index)

    def key(faces):
        c = sum((me.polygons[f].center for f in faces), Vector()) / len(faces)
        return (round(c.z, 4), round(c.x, 4), round(c.y, 4))
    return sorted(groups.values(), key=key)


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


def _slot_of_faces(me):
    """The material slot of every face as the model came: V12's own repainting moves faces to
    new slots, and a part must stay the same part after that."""
    n = len(me.polygons)
    idx = [0] * n
    attr = me.attributes.get(ORIG_ATTR)
    if attr is not None and attr.domain == 'FACE' and len(attr.data) == n:
        attr.data.foreach_get("value", idx)
    else:
        me.polygons.foreach_get("material_index", idx)
    return idx


def _sorted_bottom_up(me, groups):
    def key(faces):
        c = sum((me.polygons[f].center for f in faces), Vector()) / len(faces)
        return (round(c.z, 4), round(c.x, 4), round(c.y, 4))
    return sorted(groups, key=key)


def _pieces_in(o, faces):
    """The disconnected pieces among these faces of o, bottom-up (like _loose_pieces)."""
    me = o.data

    def make():
        weld = _weld_ids(me)
        parent = {}

        def find(i):
            while parent.setdefault(i, i) != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for f in faces:
            vs = me.polygons[f].vertices
            r0 = find(weld[vs[0]])
            for v in vs[1:]:
                r = find(weld[v])
                if r != r0:
                    parent[r] = r0
        groups = {}
        for f in faces:
            groups.setdefault(find(weld[me.polygons[f].vertices[0]]), []).append(f)
        return [tuple(g) for g in _sorted_bottom_up(me, groups.values())]
    return [list(g) for g in _geo_cached(me, ("pieces", hash(tuple(faces)), len(faces)), make)]


def _crease_parts(o, faces=None):
    """Parts of one connected surface, cut along its concave creases (see above). Face lists,
    bottom-up; [] if the surface doesn't split into at least two parts worth naming."""
    me = o.data
    if len(me.polygons) > PIECE_MAX_FACES:
        return []

    def make():
        weld = _weld_ids(me)
        fs = list(range(len(me.polygons))) if faces is None else list(faces)
        if len(fs) < 4:
            return []
        polys = me.polygons
        area = {f: polys[f].area for f in fs}
        total = sum(area.values())
        if total <= 1e-12:
            return []
        # Which way is 'out'? Exported models sometimes have every normal pointing inward.
        mid = sum((polys[f].center * area[f] for f in fs), Vector()) / total
        out = 1.0 if sum((polys[f].center - mid).dot(polys[f].normal) * area[f]
                         for f in fs) >= 0 else -1.0
        edges = {}
        for f in fs:
            vs = polys[f].vertices
            for i in range(len(vs)):
                a, b = weld[vs[i]], weld[vs[i - 1]]
                if a != b:
                    edges.setdefault((a, b) if a < b else (b, a), []).append((f, vs[i], vs[i - 1]))
        parent = {f: f for f in fs}

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        cos_cut = math.cos(CREASE_ANGLE)
        border = {}  # (part a, part b) -> length of the crease between them, filled below
        seams = []
        for users in edges.values():
            if len(users) != 2:
                continue  # an open rim, or three surfaces meeting (parts glued together): a cut
            (f1, va, vb), (f2, _, _) = users
            if f1 == f2:
                continue
            n1, n2 = polys[f1].normal, polys[f2].normal
            length = (me.vertices[va].co - me.vertices[vb].co).length
            d = polys[f2].center - polys[f1].center
            concave = out * n1.dot(d) > 1e-7 * max(1.0, d.length) or \
                out * n2.dot(-d) > 1e-7 * max(1.0, d.length)
            if n1.dot(n2) < cos_cut and concave:
                seams.append((f1, f2, length))
            else:
                r1, r2 = find(f1), find(f2)
                if r1 != r2:
                    parent[r1] = r2
        groups = {}
        for f in fs:
            groups.setdefault(find(f), []).append(f)
        if len(groups) < 2:
            return []
        # Slivers (a bevel between two parts, a fillet) join the neighbour they touch most.
        for _ in range(400):
            sizes = {r: sum(area[f] for f in g) for r, g in groups.items()}
            small = [r for r, a_ in sizes.items() if a_ < 0.015 * total]
            if not small or len(groups) <= 2:
                break
            border = {}
            for f1, f2, length in seams:
                r1, r2 = find(f1), find(f2)
                if r1 != r2:
                    border[(r1, r2)] = border.get((r1, r2), 0.0) + length
                    border[(r2, r1)] = border.get((r2, r1), 0.0) + length
            moved = False
            for r in sorted(small, key=lambda x: sizes[x]):
                if r not in groups:
                    continue
                near = [(length, b) for (a_, b), length in border.items() if a_ == r and
                        b in groups]
                if not near:
                    continue
                into = max(near)[1]
                parent[r] = into
                groups[into] += groups.pop(r)
                moved = True
                break
            if not moved:
                break
        parts = list(groups.values())
        if len(parts) < 2 or max(sum(area[f] for f in g) for g in parts) > 0.97 * total:
            return []
        return [tuple(g) for g in _sorted_bottom_up(me, parts)]
    key = ("crease", None if faces is None else (hash(tuple(faces)), len(faces)))
    return [list(g) for g in _geo_cached(me, key, make)]


def _group_parts(o, faces=None):
    """{vertex group index: face indices}: each face goes to the group that weighs most on its
    corners. Rigged models carry this (one group per bone), usually with meaningful names
    ('Head', 'Arm.L') — the best clue there is on a connected skin that has no creases.
    {} unless at least two groups each hold a real share of the faces."""
    me = o.data
    if not o.vertex_groups or len(me.polygons) > PIECE_MAX_FACES:
        return {}

    def make():
        fs = range(len(me.polygons)) if faces is None else faces
        weights = [{g.group: g.weight for g in v.groups if g.weight > 1e-4}
                   for v in me.vertices]
        out, n = {}, 0
        for f in fs:
            tally = {}
            for vi in me.polygons[f].vertices:
                for g, w in weights[vi].items():
                    tally[g] = tally.get(g, 0.0) + w
            n += 1
            if tally:
                out.setdefault(max(tally, key=tally.get), []).append(f)
        covered = sum(len(v) for v in out.values())
        real = {g: v for g, v in out.items() if len(v) >= max(1, 0.01 * n)}
        if len(real) < 2 or covered < 0.6 * n:
            return {}
        return {g: tuple(v) for g, v in real.items()}
    key = ("groups", None if faces is None else (hash(tuple(faces)), len(faces)),
           tuple(g.name for g in o.vertex_groups))
    return {g: list(v) for g, v in _geo_cached(me, key, make).items()}


def _faces_of(o, rest):
    """The face indices of region `rest` inside mesh object o; None means the whole mesh."""
    if not rest:
        return None
    me = o.data
    faces = None
    for step in rest.split("."):
        kind = step.rstrip("0123456789")
        try:
            k = int(step[len(kind):])
        except ValueError:
            raise ToolError(f"Unknown part '{o.name}#{rest}'")
        if kind == "slot":
            slot = _slot_of_faces(me)
            faces = [f for f in (range(len(slot)) if faces is None else faces) if slot[f] == k]
        elif kind == "piece":
            got = _loose_pieces(o) if faces is None else _pieces_in(o, faces)
            if k >= len(got):
                raise ToolError(f"'{o.name}' has changed since planning; plan it again")
            faces = list(got[k])
        elif kind == "seg":
            got = _crease_parts(o, faces)
            if k >= len(got):
                raise ToolError(f"'{o.name}' has changed since planning; plan it again")
            faces = list(got[k])
        elif kind == "group":
            got = _group_parts(o, faces)
            if k not in got:
                raise ToolError(f"'{o.name}' has changed since planning; plan it again")
            faces = list(got[k])
        else:
            raise ToolError(f"Unknown part '{o.name}#{rest}'")
        if not faces:
            raise ToolError(f"'{o.name}' has changed since planning; plan it again")
    return faces


def _split_region(rid):
    """'Body#slot1.piece0' -> (mesh object or None, 'slot1.piece0')."""
    name, _, rest = rid.partition("#")
    o = bpy.data.objects.get(name)
    return (o if o is not None and o.type == 'MESH' else None), rest


def _child_steps(o, rest=""):
    """How a region splits further, by the first rule that gives at least two parts: material
    slots (whole meshes only), disconnected pieces, concave creases. [] = it is one part."""
    me = o.data
    if len(me.polygons) > PIECE_MAX_FACES:
        return []
    faces = _faces_of(o, rest)
    done = {st_.rstrip("0123456789") for st_ in rest.split(".")} if rest else set()
    if not rest:
        slot = _slot_of_faces(me)
        used = sorted(set(slot))
        if len(used) > 1:
            return [f"slot{n}" for n in used]
    if "piece" not in done and "seg" not in done and "group" not in done:
        n = len(_loose_pieces(o) if faces is None else _pieces_in(o, faces))
        if n >= 2:
            return [f"piece{k}" for k in range(n)]
    if "group" not in done and "seg" not in done:
        groups = _group_parts(o, faces)   # a rigged skin: the bones say what is what
        if len(groups) >= 2:
            return [f"group{g}" for g in sorted(groups)]
    if "seg" not in done and "group" not in done:
        n = len(_crease_parts(o, faces))
        if n >= 2:
            return [f"seg{k}" for k in range(n)]
    return []


def _majority_material(o, faces=None):
    """The material most of these faces show now."""
    me = o.data
    if not len(me.materials):
        return None
    if faces is None:
        if len(me.materials) == 1:
            return me.materials[0]
        faces = range(len(me.polygons))
    count = {}
    for f in faces:
        p = me.polygons[f]
        count[p.material_index] = count.get(p.material_index, 0.0) + p.area
    if not count:
        return o.active_material
    si = max(count, key=count.get)
    return me.materials[si] if si < len(me.materials) else None


def _material_names(mat):
    """The names a model's author left on a material: its own name and its colour image's.
    Often the only words in a file that say what a part is ('Glass', 'tyre_diffuse.png')."""
    if mat is None:
        return ""
    out = f", material named '{mat.name}'"
    try:
        b = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        sock = b.inputs["Base Color"] if b is not None else None
        seen = 0
        while sock is not None and sock.is_linked and seen < 6:
            node = sock.links[0].from_node
            if node.type == 'TEX_IMAGE' and node.image is not None:
                return out + f", image '{node.image.name}'"
            sock = next((i for i in node.inputs if i.is_linked), None)
            seen += 1
    except (AttributeError, KeyError, StopIteration):
        pass
    return out


def _out_sign(o):
    """+1 if the mesh's normals point outward on the whole, -1 if the model came inside-out."""
    me = o.data

    def make():
        tot = sum(p.area for p in me.polygons) or 1.0
        mid = sum((p.center * p.area for p in me.polygons), Vector()) / tot
        return 1.0 if sum((p.center - mid).dot(p.normal) * p.area
                          for p in me.polygons) >= 0 else -1.0
    return _geo_cached(me, "outsign", make)


def _faces_box(obj, faces):
    me, mw = obj.data, obj.matrix_world
    pts = [mw @ me.vertices[v].co for v in {v for f in faces for v in me.polygons[f].vertices}]
    return (Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))))


def _mesh_points(me):
    """The mesh's vertex positions (local) as an array, cached while the mesh doesn't change."""
    def make():
        import numpy as np
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        return co.reshape(-1, 3).astype(np.float64)
    return _geo_cached(me, "points", make)


def _round_axis(o, faces=None):
    """Is this part ROUND, and about which way? 'x', 'y' or 'z' for a wheel, pole, can, cup
    or ring that turns about that world axis, with '-' or '+' added if it is clearly wider at
    its low or high end (a cone, a lampshade); 'ball' for round every way; '' otherwise.
    Measured, no names: seen along the axis, the outline must be as wide as it is high and
    its outermost points must go all the way round (a box only has four corners out there)."""
    import numpy as np
    me = o.data
    if len(me.polygons) > SKIN_MAX_FACES:
        return ""
    co = _mesh_points(me)
    if faces is not None:
        idx = np.unique(np.fromiter((v for f in faces for v in me.polygons[f].vertices),
                                    dtype=np.int64))
        co = co[idx]
    if len(co) < 16:  # too few points to be round (a box has 8; a 8-sided can has 16)
        return ""
    mw = np.array(o.matrix_world)
    pts = co @ mw[:3, :3].T + mw[:3, 3]
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size, mid = hi - lo, (lo + hi) / 2
    found = []
    for a in range(3):
        u, v = [i for i in range(3) if i != a]
        if min(size[u], size[v]) < 1e-6 or \
                abs(size[u] - size[v]) > 0.08 * max(size[u], size[v]):
            continue
        du, dv = pts[:, u] - mid[u], pts[:, v] - mid[v]
        r = np.hypot(du, dv)
        out = r >= 0.9 * r.max()
        ang = np.sort(np.arctan2(dv[out], du[out]))
        if len(ang) < 8:
            continue
        gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
        if gaps.max() <= math.radians(50):  # an 8-sided wheel passes, a box never does
            t = (pts[:, a] - lo[a]) / max(size[a], 1e-9)
            low, high = r[t <= 0.15], r[t >= 0.85]
            r_lo = float(low.max()) if len(low) else 0.0
            r_hi = float(high.max()) if len(high) else 0.0
            taper = ""
            if min(r_lo, r_hi) < 0.6 * max(r_lo, r_hi):  # a cone, a lampshade, a funnel
                taper = "+" if r_hi > r_lo else "-"
            found.append("xyz"[a] + taper)
    if len(found) == 3:
        return "ball"
    return found[0] if len(found) == 1 else ""


def _region_record(o, rest, what):
    faces = _faces_of(o, rest)
    box = _world_bbox(o) if faces is None else _faces_box(o, faces)
    try:
        round_ = _round_axis(o, faces)
    except Exception:
        traceback.print_exc()
        round_ = ""
    return {"id": f"{o.name}#{rest}" if rest else o.name, "obj": o, "faces": faces,
            "box": box, "size": box[1] - box[0], "round": round_,
            "what": what, "mat": _majority_material(o, faces)}


def _region_shape(r):
    if "shape" not in r:
        r["shape"] = _shape_words(r["size"], _is_open(r["obj"], r["faces"]), r.get("round", ""))
    return r["shape"]


def _matching_groups(regions):
    """Parts that are the same thing several times over (4 legs, 2 wheels): same material,
    same shape words, same size within 6%. Returns [{sig, dims, members}]."""
    groups = []
    for r in regions:
        dims = sorted(r["size"])
        sig = (r["mat"].name if r["mat"] else None, _region_shape(r))
        for g in groups:
            if g["sig"] == sig and all(abs(x - y) <= max(0.06 * max(x, y), 0.002)
                                       for x, y in zip(dims, g["dims"])):
                g["members"].append(r)
                break
        else:
            groups.append({"sig": sig, "dims": dims, "members": [r]})
    return groups


_STEP_NAMES = {"slot": "faces", "piece": "piece", "seg": "section", "group": "section"}
FLAT_BUDGET = 9  # how many candidates the first question may have after opening parts up


def _kids(r):
    """What a part is made of, one level down ([] = one thing, or one shell plus a few
    screws, or too many pieces to list). Kept on the record: it is asked for twice."""
    if "_kids" not in r:
        r["_kids"] = []
        rest = r["id"].partition("#")[2]
        steps = [] if r.get("repeat") else _child_steps(r["obj"], rest)
        r["inner"] = len(steps)
        if 2 <= len(steps) <= 60:
            kids = [_region_record(r["obj"], f"{rest}.{st_}" if rest else st_,
                                   _STEP_NAMES[st_.rstrip("0123456789")]) for st_ in steps]
            areas = [_region_area(k) for k in kids]
            if max(areas) <= 0.97 * sum(areas):
                r["_kids"] = kids
    return r["_kids"]


def _scattered(kids, size):
    """Do these parts sit apart from each other (tyres at the four corners, panes up at the
    cabin) rather than forming one thing whose parts touch (the four boards of a frame, a car
    body and its cabin)? Judged by their boxes, grown a little."""
    pad = 0.02 * max(max(size), 1e-6)
    seen, todo = {0}, [0]
    while todo:
        a = kids[todo.pop()]["box"]
        for j, k in enumerate(kids):
            if j in seen:
                continue
            b = k["box"]
            if all(a[0][i] - pad <= b[1][i] and b[0][i] - pad <= a[1][i] for i in range(3)):
                seen.add(j)
                todo.append(j)
    return len(seen) < len(kids)


def _open_up(regions):
    """A first-level part that is a MIXED BAG is replaced by what it holds, so those things
    can be chosen directly, each with its own colour, in the first question: a mesh that
    holds the tyres AND the window panes; a wheels mesh holding tyres, rims and brake discs.
    Only where the things inside are of different kinds and sit apart, and only while the
    question stays small (FLAT_BUDGET). A part whose pieces touch (a frame of four boards, a
    body with its cabin) is one thing and stays one candidate; it can still be looked into.
    Measured on the Part benchmark (0.18.0, real Jev): one question got 93% right, a second
    question about the inside of a chosen part only 5 of 9."""
    groups = _matching_groups(regions)
    total = len(groups)
    options = []
    for g in groups:
        kids = [k for m in g["members"] for k in _kids(m)]
        if not kids or any(not _kids(m) for m in g["members"]):
            continue
        n = len(_matching_groups(kids))
        if n < 2 or not all(_scattered(_kids(m), m["size"]) for m in g["members"]):
            continue
        options.append((n, g, kids))
    for n, g, kids in sorted(options, key=lambda x: x[0]):
        if total - 1 + n > FLAT_BUDGET:
            continue
        gone = {id(m) for m in g["members"]}
        for m in g["members"]:
            for k in _kids(m):
                k["of"] = m["id"]
        regions = [r for r in regions if id(r) not in gone] + kids
        total += n - 1
    return regions


def _holds_words(r, where_of):
    """'4 matching upright round discs at the bottom; 2 flat upright panels at the top; …':
    what a part that is several things holds, so it can be found by what is in it."""
    kids = _kids(r)
    if not kids:
        return ""
    groups = sorted(_matching_groups(kids),
                    key=lambda g: -sum(_region_area(m) for m in g["members"]))
    bits = []
    for g in groups[:4]:
        ms = g["members"]
        places = []
        for m in ms:
            w = where_of(m["box"])
            if w and w not in places:
                places.append(w)
        s_ = ms[0]["size"]
        bits.append((f"{len(ms)} matching {_region_shape(ms[0])}s" if len(ms) > 1 else
                     f"a {_region_shape(ms[0])}") + f" ({s_.x:.2f} x {s_.y:.2f} x {s_.z:.2f} m"
                    + (" each" if len(ms) > 1 else "") + ")"
                    + (f" at the {'; '.join(places[:4])}" if places else ""))
    more = len(groups) - len(bits)
    return "it holds: " + "; ".join(bits) + (f"; and {more} more kinds" if more > 0 else "")


def _region_area(r):
    me = r["obj"].data
    sx, sy, sz = r["obj"].matrix_world.to_scale()
    k = abs(sx * sy * sz) ** (2 / 3)
    return k * sum(me.polygons[f].area for f in
                   (range(len(me.polygons)) if r["faces"] is None else r["faces"]))


def _part_meshes(top):
    return [o for o in [top, *top.children_recursive] if o.type == 'MESH' and
            not o.get("v12_base_piece") and len(o.data.polygons)]


def _part_regions(top, parent=""):
    """Every part a texturing step could mean, each with a plain description of where it is
    and what it looks like.

    parent='' lists the object's first level: its separate meshes; or, for a single mesh, its
    materials, else its disconnected pieces, else the parts its surface folds into.
    parent=<region id> lists what THAT region splits into, the same way (see _child_steps), so
    a part can be found inside a mesh that holds several things."""
    meshes = _part_meshes(top)
    regions = []
    names = _STEP_NAMES
    if parent:
        o, rest = _split_region(parent)
        if o is None or o not in meshes:
            return []
        steps = _child_steps(o, rest)
        regions = [_region_record(o, f"{rest}.{st_}" if rest else st_,
                                  names[st_.rstrip("0123456789")]) for st_ in steps]
    elif len(meshes) > 1:
        regions = [_region_record(o, "", f"'{o.name}'") for o in meshes]
    elif meshes:
        o = meshes[0]
        regions = [_region_record(o, st_, names[st_.rstrip("0123456789")])
                   for st_ in _child_steps(o)]
    if len(regions) < 2:
        return []
    if not parent and len(regions) <= MAX_REGIONS:
        try:
            regions = _open_up(regions)
        except Exception:
            traceback.print_exc()

    def vol(r):
        d = r["box"][1] - r["box"][0]
        return max(d.x, 1e-4) * max(d.y, 1e-4) * max(d.z, 1e-4)
    if len(regions) > MAX_REGIONS:
        # Too many to describe one by one. Keep whole families of matching pieces (40 bolts
        # are one thing to choose, like 4 tyres), the families with the most surface first:
        # a window pane is big but has almost no volume, so surface is the measure.
        fam = {}
        for r in regions:
            d = sorted(max(x, 1e-5) for x in (r["box"][1] - r["box"][0]))
            key = (r["mat"].name if r["mat"] else None,
                   tuple(round(math.log(x) / math.log(1.12)) for x in d))
            fam.setdefault(key, []).append(r)
        area = {id(r): _region_area(r) for r in regions}
        keep = []
        for members in sorted(fam.values(),
                              key=lambda ms: -sum(area[id(m)] for m in ms))[:MAX_FAMILIES]:
            members = sorted(members, key=lambda m: -area[id(m)])[:40]
            for m in members:
                m["repeat"] = len(members) > 1  # one of many: never looked into on its own
            keep += members
        kept = {id(r) for r in keep}
        regions = [r for r in regions if id(r) in kept]
    # Where a part is, is said relative to the whole object, also inside a sub-part.
    boxes = [_world_bbox(o) for o in meshes]
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes),
                 min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes),
                 max(b[1].z for b in boxes)))
    ext = hi - lo
    total = sum(vol(r) for r in regions)
    biggest = max(regions, key=vol)
    try:  # what is outer skin and what is hidden: the strongest clue to what a part IS
        survey = _skin_survey(meshes)
        total_top = _skin_total_top(survey) if survey else 0.0
    except Exception:
        traceback.print_exc()
        survey = None
    def where_of(box):
        c = (box[0] + box[1]) / 2

        def rel(v, a, b):
            return (v - a) / max(b - a, 1e-6)
        vz = rel(c.z, lo.z, hi.z)
        where = ["top" if vz > 0.75 else "upper" if vz > 0.55 else "middle" if vz > 0.42
                 else "lower" if vz > 0.22 else "bottom"]
        if ext.x > 0.2 * max(ext):
            vx = rel(c.x, lo.x, hi.x)
            where.insert(0, "left" if vx < 0.3 else "right" if vx > 0.7 else "")
        if ext.y > 0.2 * max(ext):
            vy = rel(c.y, lo.y, hi.y)
            where.insert(0, "front" if vy < 0.3 else "back" if vy > 0.7 else "")
        return " ".join(w for w in where if w)
    for r in regions:
        b0, b1 = r["box"]
        size = b1 - b0
        others = [x for x in regions if x is not r]
        facts = [f"{size.x:.2f} x {size.y:.2f} x {size.z:.2f} m",
                 f"{size.z / max(ext.z, 1e-6):.0%} of the height",
                 f"{vol(r) / max(total, 1e-12):.0%} of the volume"]
        tol = 0.03 * max(ext.z, 1e-6)
        if others and b0.z >= max(x["box"][1].z for x in others) - tol:
            facts.append("sits on top of all the other parts")
        elif others and b1.z <= min(x["box"][0].z for x in others) + tol:
            facts.append("under all the other parts")
        if r is biggest:
            facts.append("the biggest part")
        look = _material_desc(r["obj"], short=True, mat=r["mat"]) if r["mat"] else "no material"
        look += _material_names(r["mat"])
        last = r["id"].partition("#")[2].split(".")[-1]
        if last.startswith("group"):  # the name an artist or a rig gave these faces
            g = int(last[5:])
            if g < len(r["obj"].vertex_groups):
                facts.insert(0, f"vertex group '{r['obj'].vertex_groups[g].name}'")
        faces = r["faces"]
        r["skin"] = ""
        if survey and r["obj"].name in survey:
            share = _skin_shares(survey, {r["obj"].name: range(len(r["obj"].data.polygons))
                                          if faces is None else faces},
                                 total_top).get(r["obj"].name)
            if share:
                r["skin"] = _skin_words(*share)
                facts.append(r["skin"])
        inner = [] if r.get("repeat") else _child_steps(r["obj"], r["id"].partition("#")[2])
        if len(inner) >= 2:
            kind = {"slot": "materials", "piece": "separate pieces", "seg": "sections",
                    "group": "vertex groups"}[inner[0].rstrip("0123456789")]
            facts.append(f"made of {len(inner)} {kind}")
            try:
                holds = _holds_words(r, where_of)
            except Exception:
                traceback.print_exc()
                holds = ""
            if holds:
                facts.append(holds)
        r["inner"] = len(inner)
        r["where"] = where_of(r["box"])
        _region_shape(r)
        r["look"] = look
        r["size"] = size
        r["desc"] = (f"{r['where']} {r['shape']}"
                     f"{' ' + repr(r['obj'].name) if '#' not in r['id'] else ''}"
                     f"{' of ' + repr(r['obj'].name) if '#' in r['id'] else ''} "
                     f"({', '.join(facts)}); currently {look}")
    return regions


def _shape_words(size, open_shell=False, round_axis=""):
    """'upright thin rod', 'flat horizontal panel', 'open hollow shell', 'solid piece'; and
    for round parts (see _round_axis) 'ball', 'upright round disc' (stands like a wheel),
    'flat round disc' (lies like a lid), 'upright round rod', 'upright round cylinder',
    'upright round cone' (wider at the bottom), 'upside-down round cone' (wider at the top)."""
    if round_axis == "ball":
        return "ball"
    if round_axis:
        i = "xyz".index(round_axis[0])
        thick = size[i]
        across = sum(size[j] for j in range(3) if j != i) / 2
        up = round_axis[0] == "z"
        cone = bool(round_axis[1:]) and thick >= 0.25 * across  # clearly wider at one end
        if thick < 0.6 * across and not cone:
            return ("flat" if up else "upright") + " round disc"
        if cone:
            return ("open " if open_shell else "") + (
                "lying" if not up else "upright" if round_axis[1] == "-" else "upside-down"
            ) + " round cone"
        if thick > 2.5 * across:
            return ("upright" if up else "lying") + " round rod"
        return ("open " if open_shell else "") + ("upright" if up else "lying") + \
            " round cylinder"
    (a, ax_a), (b, ax_b), (c, ax_c) = sorted([(size.x, "x"), (size.y, "y"), (size.z, "z")])
    if c > 3.5 * max(b, 1e-6) and a >= 0.18 * max(b, 1e-6):
        return ("upright" if ax_c == "z" else "lying") + " thin rod"
    if a < 0.18 * max(b, 1e-6):  # also when it is long and narrow: a strip of glass is a panel
        return ("flat horizontal" if ax_a == "z" else "flat upright") + " panel"
    return "open hollow shell" if open_shell else "solid piece"


def _is_open(obj, faces=None):
    """Has the surface a rim (edges used by one face only)? Vertices at the same spot count as
    one, since exported models often split them."""
    me = obj.data
    if len(me.polygons) > PIECE_MAX_FACES:
        return False
    key = _weld_ids(me)  # points at the same spot share a number (cached per mesh)
    count = {}
    polys = me.polygons if faces is None else [me.polygons[f] for f in faces]
    for p in polys:
        for a, b in p.edge_keys:
            k = tuple(sorted((key[a], key[b])))
            count[k] = count.get(k, 0) + 1
    rim = sum(1 for n in count.values() if n == 1)
    return bool(count) and rim > 0.02 * len(count)


MARK_COLORS = [("red", (0.9, 0.05, 0.05)), ("blue", (0.08, 0.25, 0.95)),
               ("green", (0.05, 0.7, 0.1)), ("yellow", (0.98, 0.85, 0.02)),
               ("purple", (0.55, 0.1, 0.85)), ("orange", (1.0, 0.42, 0.0)),
               ("cyan", (0.0, 0.85, 0.9)), ("pink", (1.0, 0.45, 0.75)),
               ("brown", (0.4, 0.2, 0.05)), ("lime", (0.6, 1.0, 0.1)),
               ("navy", (0.03, 0.03, 0.35)), ("teal", (0.0, 0.42, 0.42))]


# Words that single out one (or some) of several matching parts: 'the front-left leg', 'the
# top shelf', 'the rear wheels', 'the third post'.
MEMBER_HINT = re.compile(
    r"\b(front|back|rear|left|right|top|bottom|upper|lower|middle|centre|center|central|"
    r"first|second|third|fourth|fifth|last|nearest|farthest|furthest|highest|lowest|"
    r"topmost|bottommost|leftmost|rightmost|frontmost|rearmost|outer|inner|corner|"
    r"driver'?s?|passenger'?s?|\d+(st|nd|rd|th))\b", re.IGNORECASE)


def _ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def _member_cands(ms):
    """Matching parts as candidates of their own, told apart by where each is AMONG THE
    OTHERS: 'the front left one of 4', 'the 2nd of 5 from the bottom'. One marking colour
    each, so at most as many as there are colours."""
    ms = ms[:len(MARK_COLORS)]
    words = [[] for _ in ms]
    mids = [(m["box"][0] + m["box"][1]) / 2 for m in ms]
    for axis, (low, high) in ((1, ("front", "back")), (0, ("left", "right")),
                              (2, ("bottom", "top"))):
        cs = [c[axis] for c in mids]
        tol = max(0.5 * max(m["size"][axis] for m in ms), 0.04 * (max(cs) - min(cs)), 1e-4)
        rows, last = [], None  # rows of parts that sit at the same place along this axis
        for i in sorted(range(len(ms)), key=lambda i: cs[i]):
            if last is None or cs[i] - last > tol:
                rows.append([])
            rows[-1].append(i)
            last = cs[i]
        n = len(rows)
        if n < 2:
            continue
        for k, row in enumerate(rows):
            if n == 2:
                w = (low, high)[k] if axis != 2 else ("lower", "upper")[k]
            elif n == 3:
                w = (low, "middle", high)[k]
            else:
                w = f"{_ordinal(k + 1)} from the {low}"
            for i in row:
                words[i].append(w)
    def phrase(ws):
        plain = [w for w in ws if " from the " not in w]
        count = [w for w in ws if " from the " in w]
        if plain and count:
            return f"the {' '.join(plain)} one, {' and '.join(count)},"
        return f"the {' and '.join(count)}" if count else f"the {' '.join(plain)} one"
    out = []
    seen = {}
    for ws in words:
        seen[tuple(ws)] = seen.get(tuple(ws), 0) + 1
    centre = sum(mids, Vector()) / len(mids)
    for i, m in enumerate(ms):
        w = phrase(words[i]) if words[i] else "one"
        if not words[i] or seen[tuple(words[i])] > 1:  # e.g. parts in a ring: say it in metres
            d = mids[i] - centre
            w += (f" ({abs(d.x):.2f} m {'left' if d.x < 0 else 'right'}, {abs(d.y):.2f} m "
                  f"{'in front' if d.y < 0 else 'behind'}, {abs(d.z):.2f} m "
                  f"{'below' if d.z < 0 else 'above'} the middle of the group)")
        s_ = m["size"]
        out.append({"ids": [m["id"]], "color": MARK_COLORS[i][0], "member": True,
                    "inner": bool(m.get("inner", 0) >= 2 and not m.get("repeat")),
                    "desc": (f"{w} of the {len(ms)} matching {m['shape']}s "
                             f"({s_.x:.2f} x {s_.y:.2f} x {s_.z:.2f} m"
                             + (f", {m['skin']}" if m.get("skin") else "") +
                             f"); currently {m['look']}")})
    return out


def _group_desc(ms):
    """One part's description, or one line for several matching parts ('4 matching upright
    round discs, 0.22 x 0.72 x 0.72 m each, at: front left bottom; …')."""
    if len(ms) == 1:
        return ms[0]["desc"]
    s_ = ms[0]["size"]
    owners = sorted({m["obj"].name for m in ms if "#" in m["id"]})
    return (f"{len(ms)} matching {ms[0]['shape']}s"
            + (f" of {owners[0]!r}" if len(owners) == 1 else "") +
            f", {s_.x:.2f} x {s_.y:.2f} x {s_.z:.2f} m each, at: "
            + "; ".join(m["where"] or "centre" for m in ms) +
            (f"; each {ms[0]['skin']}" if ms[0].get("skin") else "") +
            f"; currently {ms[0]['look']}")


def _part_candidates(top, parent=""):
    """What Jev chooses from: the parts of `top` (or of the region `parent` inside it), with
    matching repeats (4 legs, 2 wheels) merged into one candidate, at most one per marking
    colour. Each: {ids, desc, color, inner}; inner = can be looked into further. A candidate
    that stands for several matching parts also carries them one by one ('members'), so
    'the front-left leg' can be singled out. If the parts are ALL alike (a row of posts),
    the candidates are those single parts themselves (each marked member=True)."""
    regions = _part_regions(top, parent)
    if not regions:
        return []
    if parent:
        # Looking inside a part only makes sense if it really is several things: not one
        # shell plus a few screws.
        areas = [_region_area(r) for r in regions]
        if max(areas) > 0.97 * sum(areas):
            return []
    groups = _matching_groups(regions)

    def vol(g):
        return sum(max(m["size"].x, 1e-4) * max(m["size"].y, 1e-4) * max(m["size"].z, 1e-4)
                   for m in g["members"])
    groups = sorted(groups, key=vol, reverse=True)[:len(MARK_COLORS)]
    cands = []
    for i, g in enumerate(groups):
        ms = g["members"]
        desc = _group_desc(ms)
        cands.append({"ids": [m["id"] for m in ms], "desc": desc, "color": MARK_COLORS[i][0],
                      "inner": len(ms) == 1 and ms[0].get("inner", 0) >= 2})
        if any(m.get("of") for m in ms):  # opened up from these parts (see _open_up)
            cands[-1]["of"] = {m["id"]: m["of"] for m in ms if m.get("of")}
        if 2 <= len(ms) <= len(MARK_COLORS):
            cands[-1]["members"] = _member_cands(ms)
    if len(cands) == 1 and cands[0].get("members"):
        return cands[0]["members"]  # nothing but matching parts: choose among them
    return cands if len(cands) >= 2 else []


def render_part_marks(top, cands, res=512, only=""):
    """Main thread. Pictures for Jev: the model alone in a throwaway scene, every candidate part
    painted one flat colour (cands[i]['color']), everything else light grey, seen from the
    front-left and back-right. The user's scene and data are not touched.

    only=<region id>: the candidates are parts INSIDE that region, so only it is drawn (the
    rest of the model would hide them); its other faces stay grey."""
    import bmesh
    color = {rid: dict(MARK_COLORS)[c["color"]] for c in cands for rid in c["ids"]}
    which = bool(cands) and all(c.get("member") for c in cands)
    meshes = _part_meshes(top)
    only_obj, only_rest = _split_region(only) if only else (None, "")
    if only_obj is not None:
        meshes = [o for o in meshes if o is only_obj]
    if not meshes:
        return []
    tmp = bpy.data.scenes.new("V12 Part Marks")
    made_o, made_m = [], []
    world = cam_data = None
    out = []
    try:
        for o in meshes:
            me = o.data
            buckets = {}  # colour -> face indices (None = all faces)
            if o.name in color:
                buckets[color[o.name]] = None
            else:
                for rid, col in color.items():
                    name, _, rest = rid.partition("#")
                    if name != o.name or not rest:
                        continue
                    try:
                        f = _faces_of(o, rest)
                    except ToolError:
                        f = []
                    buckets.setdefault(col, []).extend(f or [])
                used = {f for v in buckets.values() if v for f in v}
                scope = None
                if only_obj is o and only_rest:
                    scope = set(_faces_of(o, only_rest))
                rest_f = [p.index for p in me.polygons if p.index not in used and
                          (scope is None or p.index in scope)]
                if rest_f:
                    buckets[(0.72, 0.72, 0.72)] = rest_f
            for col, faces in buckets.items():
                bm = bmesh.new()
                bm.from_mesh(me)
                if faces is not None:
                    keep = set(faces)
                    bm.faces.ensure_lookup_table()
                    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.index not in keep],
                                     context='FACES')
                bm.transform(o.matrix_world)
                m = bpy.data.meshes.new("V12 mark")
                bm.to_mesh(m)
                bm.free()
                ob = bpy.data.objects.new("V12 mark", m)
                ob.color = (*col, 1.0)
                tmp.collection.objects.link(ob)
                made_o.append(ob)
                made_m.append(m)
        pts = [ob.matrix_world @ Vector(c) for ob in made_o for c in ob.bound_box]
        lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.01)
        world = bpy.data.worlds.new("V12 Part Marks")
        world.color = (0.18, 0.18, 0.2)
        tmp.world = world
        tmp.render.engine = 'BLENDER_WORKBENCH'
        sh = tmp.display.shading
        sh.light, sh.color_type = 'STUDIO', 'OBJECT'
        sh.show_object_outline, sh.show_cavity = True, False
        tmp.render.resolution_x = tmp.render.resolution_y = int(res)
        tmp.render.resolution_percentage = 100
        tmp.render.film_transparent = False
        tmp.render.image_settings.file_format = 'PNG'
        tmp.render.image_settings.color_mode = 'RGB'
        cam_data = bpy.data.cameras.new("V12 Part Marks")
        cam = bpy.data.objects.new("V12 Part Marks", cam_data)
        tmp.collection.objects.link(cam)
        made_o.append(cam)
        tmp.camera = cam
        cam_data.lens = 50
        dist = radius / math.sin(0.85 * math.atan(cam_data.sensor_width / (2 * cam_data.lens)))
        cam_data.clip_start = max(0.001, (dist - radius * 1.5) * 0.5)
        cam_data.clip_end = dist + radius * 4
        folder = os.path.join(_views_dir(), "parts")
        os.makedirs(folder, exist_ok=True)
        for i, (az, el, label) in enumerate([
                (-40, 30, "from the front-left, above"), (140, 30, "from the back-right, above")]):
            _place_and_aim(cam, center + _dir_vector(az, el) * dist, center)
            path = os.path.join(folder, f"{_safe_name(top.name)}"
                                        f"{'_in_' + _safe_name(only) if only else ''}"
                                        f"{'_which' if which else ''}_{i + 1}.png")
            tmp.render.filepath = path
            with _override():
                bpy.ops.render.render(write_still=True, scene=tmp.name)
            with open(path, "rb") as f:
                out.append({"label": (f"The object {label}" if not only else
                                      f"ONE piece of the object, shown alone, {label}") +
                                     "; each candidate part is painted one "
                                     "flat colour, everything else is light grey",
                            "path": path, "b64": base64.b64encode(f.read()).decode("ascii")})
    finally:
        for ob in made_o:
            bpy.data.objects.remove(ob, do_unlink=True)
        for m in made_m:
            bpy.data.meshes.remove(m)
        if cam_data is not None:
            bpy.data.cameras.remove(cam_data)
        bpy.data.scenes.remove(tmp)
        if world is not None:
            bpy.data.worlds.remove(world)
    return out


_MAIN_CALLS = queue.Queue()


def _call_on_main(fn, *args, timeout=180):
    """Run fn on Blender's main thread (rendering must) and wait for it. From the main thread
    itself (tests, timers) it simply calls fn."""
    if threading.current_thread() is threading.main_thread():
        return fn(*args)
    box, ev = {}, threading.Event()
    _MAIN_CALLS.put((fn, args, box, ev))
    if not ev.wait(timeout):
        raise ServiceError("Blender's main thread didn't answer in time")
    if "error" in box:
        raise box["error"]
    return box["value"]


def _drain_main_calls():
    while True:
        try:
            fn, args, box, ev = _MAIN_CALLS.get_nowait()
        except queue.Empty:
            return
        try:
            box["value"] = fn(*args)
        except Exception as e:  # handed back to the waiting thread
            box["error"] = e
        finally:
            ev.set()


def resolve_part(cfg, request, step, words, cands, usage, images=None, inside="", among=""):
    """Jev decides which candidate(s) the user's words mean ('the bottle cap', 'the legs').
    With pictures, each candidate is named by its marking colour. One choice question plus a
    yes/no per candidate, so plural words can select several parts. Returns
    (region ids — [] means the whole object; confidence; top options; 'pictures'/'text';
    unsure: bool).

    inside=<description of a piece>: the candidates are the parts that piece is made of, and
    the question becomes 'all of this piece, or only some of it?' ([] = all of it).
    among=<description of a group of matching parts>: the candidates are those parts one by
    one, and the question becomes 'all of them, or which?' ([] = all of them)."""
    keyed = {f"p{i + 1}": c for i, c in enumerate(cands)}

    def build(with_pics):
        name = (lambda c: f"the {c['color'].upper()} part") if with_pics else \
            (lambda c: "this part")
        crit = {k: (f"{name(c)} in the pictures: " if with_pics else "") + c["desc"]
                for k, c in keyed.items()}
        if among:
            crit["whole"] = ("All of them: the words mean every one of these matching parts, "
                             "or you can't tell which of them they mean.")
            ask = (f"The words '{words}' were matched to {among}. Do the words mean ALL of "
                   "them, or only one or some of them — and then which? Choose single ones "
                   "only if the words say where (front, back, left, right, top, bottom, first, "
                   "last…) and that fits them and not the others. Judge by ")
        elif inside:
            crit["whole"] = ("All of this piece: the words mean the whole piece, or you can't "
                             "tell that they mean only some of its parts.")
            ask = (f"The words '{words}' were matched to one piece of the object. That piece is "
                   "made of several parts. Do the words mean ALL of the piece, or only some of "
                   "its parts — and then which? Choose a part only if the words clearly mean "
                   "it and not the rest of the piece. Judge by ")
        else:
            crit["whole"] = "The whole object: the words mean all of it, not one part."
            ask = f"Which part of the object do the words '{words}' mean? Judge by "
        qs = [("part", {"type": "choice", "criteria": crit, "instructions":
                        ask + ("the pictures (each candidate has its own colour) and "
                               if with_pics else "") + "where each part is, its shape and "
                                                      "size."})]
        for k, c in keyed.items():
            qs.append((f"in_{k}", {"type": "noul", "instructions":
                                   f"Is {name(c) if with_pics else k} ({c['desc'][:90]}) one of "
                                   f"the things the user calls '{words}'?"}))
        head = (f"User request: {request}\nThis step: {step}\nThe words to match: '{words}'\n"
                + (f"What they were matched to: {among}\nThose parts, one by one:\n" if among
                   else f"The piece they were matched to: {inside}\nIts parts:\n" if inside
                   else "Candidate parts:\n") + "\n".join(f"{k}: {crit[k]}" for k in keyed))
        state = head
        if with_pics:
            state = [head + "\nTwo pictures follow."]
            for v in images:
                state += [v["label"], {"type": "image_url", "image_url": {
                    "url": "data:image/png;base64," + v["b64"]}}]
        return state, qs

    with_pics = bool(images)
    answers = {}
    while True:
        state, qs = build(with_pics)
        try:
            for i in range(0, len(qs), 8):
                answers.update(jev_ask(cfg, state, dict(qs[i:i + 8]), usage))
            break
        except ServiceError as e:
            if not with_pics or getattr(e, "code", None) not in (400, 413, 415, 422):
                raise
            with_pics, answers = False, {}  # Jev refused the pictures: decide from the text
    choice, conf, top = _choice_result(answers.get("part", {}))
    noul = {k: float(answers.get(f"in_{k}", {}).get("noul", 0)) for k in keyed}
    ids, conf, unsure = _part_decision(choice, conf, noul, keyed)
    named = [(("+".join(keyed[k]["ids"]) if k in keyed else k), p) for k, p in top]
    if isinstance(usage.get("_part_maybe"), list) and ids:
        # what Jev was undecided about and V12 left out: shown with the plan, so a person
        # approving the step sees what else the words might mean (of the question that
        # settled the answer; a later 'all of it' leaves it standing)
        usage["_part_maybe"][:] = [
            (c, noul[k]) for k, c in sorted(keyed.items(), key=lambda kc: -noul[kc[0]])
            if 0.3 < noul[k] < 0.7 and not set(c["ids"]) & set(ids)]
    if isinstance(usage.get("_part_log"), list):  # the Part benchmark keeps Jev's raw answers
        usage["_part_log"].append({
            "question": "which of the matching parts" if among else
                        "all of the piece or part of it" if inside else "which part",
            "from": "pictures" if with_pics else "text",
            "choice": keyed[choice]["color"] if choice in keyed else choice,
            "choice_p": round(float(dict(top).get(choice, conf)), 3),
            "yes_no": {c["color"]: round(noul[k], 2) for k, c in keyed.items()},
            "decided": sorted(c["color"] for c in keyed.values() if set(c["ids"]) & set(ids))
                       or ["all"]})
    return ids, conf, named, ("pictures" if with_pics else "text"), unsure


def _part_decision(choice, conf, noul, keyed):
    """Jev's answers -> (region ids, confidence, unsure). [] = all of it.

    The choice question can name only ONE candidate. So when the words mean two of four
    ('the front wheels') or two kinds of pane ('the windows'), nothing it can choose is right
    and it falls back on 'all' — measured on the Part benchmark (0.18.0): both such questions
    came back 'all', at 91% and 98% confidence. The yes/no asked about every candidate CAN
    say 'these two, not those', so when it does so clearly, it decides."""
    member = [k for k in keyed if noul[k] >= 0.5]
    unsure = any(0.3 < v < 0.7 for v in noul.values())
    clear = all(v >= 0.7 or v <= 0.3 for v in noul.values())
    some = 0 < len(member) < len(keyed)
    if choice == "whole" and some and clear and len(member) >= 2:
        return ([i for k in member for i in keyed[k]["ids"]],
                min(max(v, 1 - v) for v in noul.values()), False)
    if choice == "whole" or (len(keyed) > 1 and len(member) == len(keyed)):
        # 'all', though the yes/no singles out one: they disagree, so a person should look
        return [], conf, unsure or (choice == "whole" and some and clear)
    if len(member) >= 2 and choice in member:
        # The part Jev chose, plus every other part its yes/no is CLEAR about. A second part
        # at 50-70% is a maybe, not a yes: on the Part benchmark (0.18.1, real Jev) the eight
        # parts that were added wrongly had scored 0.50-0.74, the second parts that belonged
        # 0.73-0.98 ('the head' came back as head + torso on a 0.54).
        keep = [k for k in member if k == choice or noul[k] >= 0.7]
        return [i for k in keep for i in keyed[k]["ids"]], conf, unsure
    if choice in keyed:
        return list(keyed[choice]["ids"]), conf, unsure or bool(member and choice not in member)
    return [], conf, unsure


def _whole_again(ids, cands):
    """If every part that was opened up from one mesh (see _open_up) was chosen, the answer is
    that mesh: all of it, also the faces too small to have been offered."""
    out = list(ids)
    parents = {}
    for c in cands:
        for i, parent in (c.get("of") or {}).items():
            parents.setdefault(parent, []).append(i)
    for parent, kids in parents.items():
        if all(i in out for i in kids):
            out = [i for i in out if i not in kids] + [parent]
    return out


MAX_PART_DEPTH = 3  # how many times a choice may be narrowed (looked into / singled out)


def _all_members(cands):
    return bool(cands) and all(c.get("member") for c in cands)


def resolve_part_deep(cfg, request, step, words, cands, usage, images, sub, marks,
                      report=None):
    """resolve_part, then narrow the choice while there is reason to:
    - look INSIDE the chosen part while it is made of several things (a mesh holding the
      windows and the tyres; a table whose top and legs are one surface);
    - single out ONE OR SOME of several matching parts, if the words say which ('the
      front-left leg', 'the top shelf', 'the rear wheels') — only asked when they do.

    sub(region id) -> the candidates inside that region ([] = it is one thing);
    marks(candidates, region id) -> their pictures ('' = of the whole object). Both may run
    on Blender's main thread. Returns resolve_part's tuple plus a trail:
    [(the candidate that was narrowed, the candidates chosen from it)]."""
    hint = bool(MEMBER_HINT.search(words or ""))
    if _all_members(cands):
        if not hint:  # nothing but matching parts, and no word says which: all of them
            return [], 1.0, [], "text", False, []
        ids, conf, top3, how, unsure = resolve_part(
            cfg, request, step, words, cands, usage, images,
            among=f"the object, which is {len(cands)} matching parts")
    else:
        ids, conf, top3, how, unsure = resolve_part(cfg, request, step, words, cands, usage,
                                                    images)
    ids = _whole_again(ids, cands)
    trail = []
    level, scope = cands, ""
    for _ in range(MAX_PART_DEPTH):
        chosen = next((c for c in level if c["ids"] == ids), None) if ids else None
        if chosen is None:
            break  # the whole object, or several different parts: nothing single to narrow
        if len(ids) >= 2:
            if not chosen.get("members") or not hint:
                break
            inner, where = chosen["members"], scope
            kw = {"among": chosen["desc"].split("; currently")[0]}
            say = f"Jev: all {len(ids)} of them, or which one is '{words}'…"
        else:
            if not chosen.get("inner"):
                break
            inner, where = sub(ids[0]), ids[0]
            if not inner or (_all_members(inner) and not hint):
                break
            kw = {"inside": chosen["desc"].split("; currently")[0]}
            say = f"Jev: is '{words}' all of that piece or only part of it…"
        if report:
            report(say)
        got, c2, _, how2, unsure2 = resolve_part(cfg, request, step, words, inner, usage,
                                                 marks(inner, where), **kw)
        if not got or set(got) == set(ids):
            # 'all of it' is an answer too: if Jev wasn't sure of it, the match isn't sure
            conf, unsure = min(conf, c2), unsure or unsure2
            break
        trail.append((chosen, [c for c in inner if set(c["ids"]) & set(got)]))
        ids, conf, unsure, level, scope = got, min(conf, c2), unsure or unsure2, inner, where
        how = how if how == how2 else "pictures and text"
    return ids, conf, top3, how, unsure, trail


def _region_string(ids):
    return "" if not ids else ids[0] if len(ids) == 1 else json.dumps(ids)


def _region_ids(region):
    region = (region or "").strip()
    if not region:
        return []
    if region.startswith("["):
        try:
            return [str(x) for x in json.loads(region)]
        except ValueError:
            return []
    return [region]


def _marks_for(cfg, top_name, cands, cache=None, only=""):
    """Pictures of the candidates (rendered on the main thread), or [] if pictures are off or
    can't be made — then Jev decides from the text alone."""
    if not cfg.get("part_views", True):
        return []
    key = (top_name, only, tuple(tuple(c["ids"]) for c in cands))
    if cache is not None and key in cache:
        return cache[key]
    res = int(min(640, max(320, cfg.get("view_res", 768))))

    def render():
        top = bpy.data.objects.get(top_name)
        if top is None:
            return []
        return render_part_marks(top, cands, res, only=only) if only else \
            render_part_marks(top, cands, res)
    try:
        views = _call_on_main(render)
    except Exception as e:
        log(f"PART PICTURES failed: {e}")
        views = []
    if cache is not None:
        cache[key] = views
    return views


def _set_all_slots(o, mat):
    me = o.data
    if not len(me.materials):
        me.materials.append(mat)
    for i in range(len(me.materials)):
        me.materials[i] = mat


def _region_for(obj, a):
    """The region a texturing step targets: decided while planning, or (if the object only
    appeared during this run) asked of Jev now, with pictures."""
    region = (a.get("region") or "").strip()
    words = (a.get("part") or "").strip()
    if region or not words:
        return region
    top = _top_level(obj)
    cands = _part_candidates(top)
    if not cands:
        return ""
    cfg = cfg_from_prefs()
    u = {"jev_calls": 0, "jev_tokens": 0}
    try:
        ids, *_ = resolve_part_deep(
            cfg, words, "", words, cands, u, _marks_for(cfg, top.name, cands),
            sub=lambda rid: _part_candidates(top, rid),
            marks=lambda cs, rid: _marks_for(cfg, top.name, cs, only=rid))
    except ServiceError as e:
        raise ToolError(f"Couldn't ask Jev which part is '{words}' ({e})")
    return _region_string(ids)


def _region_material(obj, region):
    """The material that region shows now (to copy its finish)."""
    ids = _region_ids(region)
    if len(ids) > 1:
        region = ids[0]
    if not region:
        o = obj if obj.type == 'MESH' else next(
            (x for x in obj.children_recursive if x.type == 'MESH'), None)
        return o.active_material if o is not None else None
    o, rest = _split_region(region)
    if o is None:
        return None
    try:
        return _majority_material(o, _faces_of(o, rest)) if rest else o.active_material
    except ToolError:
        return o.active_material


def _region_objects(obj, region):
    if region:
        objs = [bpy.data.objects.get(r.partition("#")[0]) for r in _region_ids(region)]
        return list(dict.fromkeys(o for o in objs if o is not None))
    return [obj] if obj.type == 'MESH' else [
        o for o in obj.children_recursive if o.type == 'MESH' and not o.get("v12_base_piece")]


def _part_label(obj, region, a):
    """A readable base name for a new material: 'Chair legs', 'node-0 piece1', 'Lamp'."""
    words = (a.get("part") or "").strip()
    if words:
        return f"{obj.name} {words}"[:50]
    ids = _region_ids(region)
    return (ids[0].replace("#", " ") if ids else obj.name)[:50]


ORIG_KEY, ORIG_ATTR = "v12_orig_mats", "v12_orig_slot"


def _remember_materials(meshes):
    """Before V12 first changes a mesh's materials, note what it had: the material in every
    slot (kept alive with a fake user) and which slot each face used. That record is what
    'restore original materials' puts back. Stored in the .blend, on the object and mesh."""
    for o in meshes:
        if o is None or o.type != 'MESH' or ORIG_KEY in o.keys():
            continue
        me = o.data
        mats = list(me.materials)
        o[ORIG_KEY] = json.dumps({"mats": [m.name if m else None for m in mats],
                                  "fake": [bool(m.use_fake_user) if m else False for m in mats]})
        for m in mats:
            if m is not None:
                m.use_fake_user = True
        if len(me.polygons) and ORIG_ATTR not in me.attributes:
            try:
                attr = me.attributes.new(ORIG_ATTR, 'INT', 'FACE')
                idx = [0] * len(me.polygons)
                me.polygons.foreach_get("material_index", idx)
                attr.data.foreach_set("value", idx)
            except (RuntimeError, TypeError, AttributeError):
                pass


def _region_face_map(obj, region):
    """{mesh object: its face indices, or None for all of it} for a region string
    ('' = the whole of obj). The one place where part ids become geometry."""
    ids = _region_ids(region)
    out = {}
    if not ids:
        for o in _region_objects(obj, ""):
            out[o] = None
        return out
    for rid in ids:
        o, rest = _split_region(rid)
        if o is None:
            raise ToolError(f"The part '{rid.partition('#')[0]}' isn't in the scene any more; "
                            "plan it again")
        faces = _faces_of(o, rest)
        if faces is None:
            out[o] = None
        elif o not in out:
            out[o] = list(faces)
        elif out[o] is not None:
            out[o] = out[o] + list(faces)
    return out


def _region_materials(obj, region):
    """Every material the region shows now (the ones an assignment would replace)."""
    mats = []
    try:
        for o, faces in _region_face_map(obj, region).items():
            me = o.data
            if faces is None:
                mats += list(me.materials)
            else:
                used = {me.polygons[f].material_index for f in faces}
                mats += [me.materials[i] for i in sorted(used) if i < len(me.materials)]
    except ToolError:
        pass
    return list(dict.fromkeys(m for m in mats if m is not None))


# --- which surfaces of a part: 'the top', 'the outside', 'the lower half' -------------------
AREAS = {
    "all": "The whole part. The usual case: the step names no particular side or area OF the "
           "part. Words that only name the part itself ('the table top', 'the back panel', "
           "'the front wheels', 'the upper shelf') mean all of that part.",
    "outside": "Only its outside: the surfaces seen from around it, not its inside ('the "
               "outside of the box', 'the exterior').",
    "inside": "Only its inside or hidden surfaces ('the inside of the bowl', 'the interior').",
    "top": "Only the surfaces facing up ('the top of the table', 'the upper face').",
    "bottom": "Only the surfaces facing down ('the underside', 'the bottom of the shelf').",
    "sides": "Only the upright surfaces all around, not the top or bottom ('the sides').",
    "front": "Only the surfaces facing the front.",
    "back": "Only the surfaces facing the back.",
    "left": "Only the surfaces facing left.",
    "right": "Only the surfaces facing right.",
    "upper_half": "Only the upper half of the part, by height.",
    "lower_half": "Only the lower half of the part, by height.",
}
AREA_WORDS = {"outside": "outside", "inside": "inside", "top": "top (faces looking up)",
              "bottom": "underside (faces looking down)", "sides": "sides", "front": "front",
              "back": "back", "left": "left side", "right": "right side",
              "upper_half": "upper half", "lower_half": "lower half"}
AREA_HINT = re.compile(r"\b(top|bottom|under(side|neath)?|sides?|front|back|rear|left|right|"
                       r"inside|inner|interior|outside|outer|exterior|upper|lower|half|facing|"
                       r"faces?)\b", re.IGNORECASE)


def _object_directions(top):
    """(front, left, up) in world space: a vehicle rig knows its front; otherwise V12's
    convention (front = -Y, left = -X, up = +Z), the one the scene facts state."""
    up = Vector((0, 0, 1))
    front = Vector((0, -1, 0))
    if top.type == 'ARMATURE' and top.get("v12_rig"):
        try:
            _, fwd = _rig_info(top)
            f = top.matrix_world.to_3x3() @ fwd
            f.z = 0
            if f.length > 1e-6:
                front = f.normalized()
        except Exception:
            pass
    return front, front.cross(up).normalized(), up


def _area_faces(obj, fmap, area):
    """Narrow {mesh: faces} to one area of the part (see AREAS). Returns (fmap, words)."""
    try:
        top = _vehicle_rig(obj)
    except ToolError:
        top = _top_level(obj)
    front, left, up = _object_directions(top)
    axes = Matrix((left * -1, front * -1, up)).transposed()  # columns: side, length, up
    survey = _skin_survey(_part_meshes(top), axes)
    zs = []
    for o, faces in fmap.items():
        mw, me = o.matrix_world, o.data
        zs += [(mw @ me.polygons[f].center).z
               for f in (range(len(me.polygons)) if faces is None else faces)]
    mid = (min(zs) + max(zs)) / 2 if zs else 0.0
    facing = {"front": (front, SKIN_END), "back": (-front, SKIN_END),
              "left": (left, SKIN_SIDE), "right": (-left, SKIN_SIDE)}
    out, n_kept = {}, 0
    for o, faces in fmap.items():
        me, mw = o.data, o.matrix_world
        nm = mw.to_3x3().inverted_safe().transposed()
        flags = survey[o.name]["flags"] if survey and o.name in survey and \
            len(survey[o.name]["flags"]) == len(me.polygons) else None
        sign = _out_sign(o)
        shut = _inside_faces(_part_meshes(top), o, faces) if area in ("outside", "inside") \
            else None
        if area in ("outside", "inside") and shut is None:
            raise ToolError("The model is too large to tell its inside from its outside")
        keep = []
        for f in (range(len(me.polygons)) if faces is None else faces):
            p = me.polygons[f]
            fl = flags[f] if flags is not None else 15
            if area in ("outside", "inside"):
                ok = (f in shut) == (area == "inside")
            elif area in ("upper_half", "lower_half"):
                ok = ((mw @ p.center).z >= mid) == (area == "upper_half")
            else:
                n = nm @ p.normal * sign
                if n.length_squared > 1e-20:
                    n.normalize()
                if area == "top":
                    ok = n.dot(up) > 0.5 and fl & SKIN_TOP
                elif area == "bottom":
                    ok = n.dot(up) < -0.5 and fl & SKIN_UNDER
                elif area == "sides":
                    ok = abs(n.dot(up)) <= 0.5 and fl & (SKIN_END | SKIN_SIDE)
                else:
                    d, bit = facing[area]
                    ok = n.dot(d) > 0.5 and fl & bit
            if ok:
                keep.append(f)
        if keep:
            out[o] = keep
            n_kept += len(keep)
    if not out:
        raise ToolError(f"No surface of that part is its {AREA_WORDS[area]}"
                        + ("" if survey else " (the model is too large to tell inside from "
                                             "outside)"))
    return out, f", only its {AREA_WORDS[area]} ({n_kept:,} face{'s' * (n_kept != 1)})"


def _assign_faces(o, faces, mat):
    """Put mat on exactly these faces of mesh o. If they already have a material slot to
    themselves, that slot is reused; otherwise they get a new one (the mesh is never cut)."""
    me = o.data
    n = len(me.polygons)
    fs = set(faces)
    if len(fs) >= n:
        _set_all_slots(o, mat)
        return
    cur = [0] * n
    me.polygons.foreach_get("material_index", cur)
    idx = {cur[f] for f in fs}
    if len(idx) == 1:
        si = next(iter(idx))
        if si < len(me.materials) and sum(1 for x in cur if x == si) == len(fs):
            me.materials[si] = mat
            me.update()
            return
    if not len(me.materials):
        me.materials.append(None)
    me.materials.append(mat)
    si = len(me.materials) - 1
    for f in fs:
        cur[f] = si
    me.polygons.foreach_set("material_index", cur)
    me.update()


def _region_words(rid, before=None):
    """How a step's result names one region: 'piece 2 of X', 'section 1 of piece 3 of X'."""
    name, _, rest = rid.partition("#")
    if not rest:
        return f"'{name}'"
    words = []
    for step in reversed(rest.split(".")):
        kind = step.rstrip("0123456789")
        k = int(step[len(kind):])
        if kind == "slot":
            words.append("the part" if len(rest.split(".")) == 1 else f"material {k + 1}")
        elif kind == "group":
            o = bpy.data.objects.get(name)
            g = o.vertex_groups[k].name if o is not None and k < len(o.vertex_groups) else k
            words.append(f"the faces of vertex group '{g}'")
        else:
            words.append(f"{'piece' if kind == 'piece' else 'section'} {k + 1}")
    out = " of ".join(words) + f" of '{name}'"
    if rest.startswith("slot") and "." not in rest:
        out += f" that was {before.name if before else 'unpainted'}"
    return out


def _assign_part(obj, a, region, mat):
    """_assign_region, worded with the user's own name for the part. Remembers the original
    materials first, and keeps V12 stripes that were on the paint being replaced."""
    spec = next((sp for sp in (_stripe_spec(m) for m in _region_materials(obj, region)
                               if m is not mat) if sp), None)
    _remember_materials(_region_objects(obj, region))
    where = _assign_region(obj, region, mat, a.get("area") or "all")
    words = (a.get("part") or "").strip()
    if words:
        mat["v12_part"] = words[:60]
    out = f"the {words} ({where})" if words and region else where
    if spec and not _see_through(mat):
        _build_stripes(mat, spec["frame"], spec["layout"], spec["color"], spec["width"],
                       spec["gap"], outside=spec["outside"], extent=spec["extent"])
        out += f"; the {_color_name(spec['color'])} stripes were kept on top"
    return out


def _assign_region(obj, region, mat, area="all"):
    """Put mat on the region (optionally only one area of it); returns words for the message.
    Only those faces change."""
    ids = _region_ids(region)
    fmap = _region_face_map(obj, region)
    if not fmap:
        raise ToolError(f"'{obj.name}' ({obj.type.lower()}) has no surfaces to texture")
    before = {rid: _region_material(obj, rid) for rid in ids}
    note = ""
    if area and area != "all":
        fmap, note = _area_faces(obj, fmap, area)
    for o, faces in fmap.items():
        if faces is None:
            _set_all_slots(o, mat)
        else:
            _assign_faces(o, faces, mat)
    if not ids:
        if obj.type == 'MESH':
            return f"'{obj.name}'" + note
        return f"all {len(fmap)} part(s) of '{obj.name}'" + note
    if len(ids) == 1:
        return _region_words(ids[0], before[ids[0]]) + note
    whole = [f"'{r}'" for r in ids if "#" not in r]
    inside = {}
    for r in ids:
        if "#" in r:
            inside[r.partition("#")[0]] = inside.get(r.partition("#")[0], 0) + 1
    done = whole + [f"{k} pieces of '{name}'" for name, k in inside.items()]
    return f"{len(ids)} parts (" + ", ".join(done) + ")" + note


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


# --- stripes and markings ON existing paint ------------------------------------------------

STRIPE_LAYOUTS = {
    "twin": "Two parallel racing stripes with a small gap, running front to back down the "
            "middle (classic muscle-car / rally stripes).",
    "center": "One single stripe running front to back down the middle.",
    "band": "One band going across / around the middle, perpendicular to the length.",
    "remove": "Remove stripes added earlier, restoring the paint underneath.",
}
_STRIPE_TAG = "V12Stripes"


# --- which faces are the outside of an object ----------------------------------------------
# A model-agnostic fact about any object made of meshes: each face either can be seen from
# outside (from above, from an end or from a side) or is hidden underneath / inside. It is
# worked out by casting rays against all the object's own meshes, so it needs no names, no
# UVs and no guessing: the outer shell of a car, the lid of a box and the shade of a lamp all
# come out as 'outside', a chassis, an engine bay and an interior as 'hidden'.
OUTSIDE_ATTR = "v12_outside"          # face attribute written for the stripes' mask
SKIN_TOP, SKIN_END, SKIN_SIDE, SKIN_UNDER = 1, 2, 4, 8
SKIN_SEEN = SKIN_TOP | SKIN_END | SKIN_SIDE   # what counts as 'outside' for stripes and words
SKIN_MAX_FACES = 400_000
_SKIN_CACHE = {}


_BVH_CACHE = {}


def _object_bvh(meshes):
    """(ray-casting tree of these meshes in world space, a tiny offset, their bounding size),
    cached while nothing moves or changes."""
    from mathutils.bvhtree import BVHTree
    key = tuple((o.name, o.data.as_pointer(), len(o.data.polygons), len(o.data.vertices),
                 tuple(round(v, 4) for row in o.matrix_world for v in row)) for o in meshes)
    if key not in _BVH_CACHE:
        verts, polys = [], []
        for o in meshes:
            mw, base = o.matrix_world, len(verts)
            verts.extend(mw @ v.co for v in o.data.vertices)
            polys.extend([base + i for i in p.vertices] for p in o.data.polygons)
        lo = Vector((min(v.x for v in verts), min(v.y for v in verts), min(v.z for v in verts)))
        hi = Vector((max(v.x for v in verts), max(v.y for v in verts), max(v.z for v in verts)))
        if len(_BVH_CACHE) > 4:
            _BVH_CACHE.clear()
        _BVH_CACHE[key] = (BVHTree.FromPolygons(verts, polys), max(1e-5, 2e-4 * (hi - lo).length),
                           (hi - lo).length)
    return (key, *_BVH_CACHE[key])


def _hemisphere():
    """13 directions spread over a hemisphere around +Z (one straight out, the rest tilted)."""
    out = [(0.0, 0.0, 1.0)]
    for el, n, turn in ((58.0, 6, 0.0), (22.0, 6, 0.5)):
        e = math.radians(el)
        for i in range(n):
            az = 2 * math.pi * (i + turn) / n
            out.append((math.cos(e) * math.cos(az), math.cos(e) * math.sin(az), math.sin(e)))
    return out


_HEMI = _hemisphere()
_ENCLOSED_CACHE = {}


def _enclosed(meshes, o, faces=None):
    """{face index: how shut-in the face is, 0-1}: the share of the directions in front of it
    that run into the object itself. The inside of a bowl, a box or a cabin scores high
    (most ways out are blocked by its own walls); an outer surface scores near 0. This is what
    'the inside' and 'the outside' of a part mean, also for an open container whose inside
    can be seen from above. None if there's too much geometry."""
    meshes = [x for x in meshes if x.type == 'MESH' and len(x.data.polygons)]
    if o not in meshes or sum(len(x.data.polygons) for x in meshes) > SKIN_MAX_FACES:
        return None
    key, bvh, eps, _ = _object_bvh(meshes)
    ck = (key, o.name, None if faces is None else (hash(tuple(faces)), len(faces)))
    if ck in _ENCLOSED_CACHE:
        return _ENCLOSED_CACHE[ck]
    me, mw = o.data, o.matrix_world
    nm = mw.to_3x3().inverted_safe().transposed()
    fs = range(len(me.polygons)) if faces is None else faces
    # Which way is 'out'? Some exported meshes have every normal pointing inward.
    sign = _out_sign(o)
    out = {}
    for f in fs:
        p = me.polygons[f]
        n = nm @ p.normal * sign
        if n.length_squared < 1e-20:
            out[f] = 0.0
            continue
        n.normalize()
        t = n.orthogonal().normalized()
        b = n.cross(t)
        start = mw @ p.center + n * eps
        hit = sum(1 for x, y, z in _HEMI
                  if bvh.ray_cast(start, t * x + b * y + n * z)[0] is not None)
        out[f] = hit / len(_HEMI)
    if len(_ENCLOSED_CACHE) > 8:
        _ENCLOSED_CACHE.clear()
    _ENCLOSED_CACHE[ck] = out
    return out


def _inside_faces(meshes, o, faces=None):
    """The faces of o (or of these faces of it) that are its INSIDE: every face that is clearly
    shut in, plus the surface that continues from those and is still partly shut in. The
    spreading matters at an opening: the inner wall of a bowl just under its rim sees half
    the sky, yet it is one surface with the rest of the inside. None if too much geometry."""
    shut = _enclosed(meshes, o, faces)
    if shut is None:
        return None
    me = o.data
    weld = _weld_ids(me)
    fs = list(shut)
    inside = {f for f in fs if shut[f] >= 0.5}
    if not inside:
        return set()
    by_edge = {}
    for f in fs:
        if shut[f] < 0.15:
            continue
        vs = me.polygons[f].vertices
        for i in range(len(vs)):
            a, b = weld[vs[i]], weld[vs[i - 1]]
            by_edge.setdefault((a, b) if a < b else (b, a), []).append(f)
    near = {}
    for users in by_edge.values():
        for f in users:
            near.setdefault(f, set()).update(x for x in users if x != f)
    todo = list(inside)
    while todo:
        f = todo.pop()
        for g in near.get(f, ()):
            if g not in inside:
                inside.add(g)
                todo.append(g)
    return inside


def _skin_survey(meshes, axes=None):
    """{mesh name: {'flags': [...], 'area': [...], 'center': [...]}} per face, in world space.
    flags: SKIN_TOP = nothing above it, SKIN_END / SKIN_SIDE = nothing in front or behind /
    beside it (along the axes' length / width), SKIN_UNDER = nothing below it. No SKIN_SEEN
    bit = underneath or inside. `axes` is a 3x3
    whose columns are the object's side, length and up directions (default: world X, Y, Z).
    None if there's too much geometry to survey quickly."""
    meshes = [o for o in meshes if o.type == 'MESH' and len(o.data.polygons)]
    if not meshes or sum(len(o.data.polygons) for o in meshes) > SKIN_MAX_FACES:
        return None
    axes = axes or Matrix.Identity(3)
    side, along, up = (axes.col[i].normalized() for i in range(3))
    key = (tuple((o.name, o.data.as_pointer(), len(o.data.polygons), len(o.data.vertices),
                  tuple(round(v, 4) for row in o.matrix_world for v in row)) for o in meshes),
           tuple(round(v, 3) for v in (*side, *along, *up)))
    if key in _SKIN_CACHE:
        return _SKIN_CACHE[key]
    _, bvh, eps, diag = _object_bvh(meshes)
    big = (0.03 * diag) ** 2  # faces this large are probed at several points
    probes = ((SKIN_TOP, up), (SKIN_END, along), (SKIN_END, -along),
              (SKIN_SIDE, side), (SKIN_SIDE, -side), (SKIN_UNDER, -up))
    out = {}
    for o in meshes:
        mw = o.matrix_world
        nm = mw.to_3x3().inverted_safe().transposed()
        sx, sy, sz = mw.to_scale()
        k = abs(sx * sy * sz) ** (2 / 3)
        me = o.data
        flags, areas, centers = [], [], []
        for p in me.polygons:
            c = mw @ p.center
            n = nm @ p.normal
            if n.length_squared > 1e-20:
                n.normalize()
            area = p.area * k
            spots = None
            f = 0
            for bit, d in probes:
                if f & bit:
                    continue
                facing = n.dot(d)
                if abs(facing) < 0.15:      # edge-on to this direction: can't be seen from it
                    continue
                # Start just off the face on the side that looks along d (whichever way its
                # normal happens to point: exported models often have flipped normals).
                off = (n if facing > 0 else -n) * eps
                if bvh.ray_cast(c + off, d)[0] is None:
                    f |= bit
                elif area > big:
                    # A big face (a low-poly hood with the cabin sitting on its middle) can
                    # be covered at its centre and open elsewhere: try towards its corners
                    # and edges too. Seen from anywhere = outside.
                    if spots is None:
                        vs = [mw @ me.vertices[i].co for i in p.vertices]
                        spots = [c + (v - c) * 0.7 for v in vs] + \
                                [c + ((vs[i] + vs[i - 1]) / 2 - c) * 0.7 for i in range(len(vs))]
                    if any(bvh.ray_cast(q + off, d)[0] is None for q in spots):
                        f |= bit
            flags.append(f)
            areas.append(area)
            centers.append(c)
        out[o.name] = {"flags": flags, "area": areas, "center": centers}
    if len(_SKIN_CACHE) > 6:
        _SKIN_CACHE.clear()
    _SKIN_CACHE[key] = out
    return out


def _skin_words(share, top_cover=0.0):
    """Plain words for how much of a part is outer skin (for Jev, the planner and the checks)."""
    words = (f"outer surface ({share:.0%} of it can be seen from outside)" if share >= 0.6 else
             f"partly hidden ({share:.0%} of it can be seen from outside)" if share >= 0.2 else
             f"hidden inside or underneath ({share:.0%} of it can be seen from outside)")
    if top_cover >= 0.2:
        words += f", {top_cover:.0%} of what you see from above"
    return words


def _skin_total_top(survey):
    return sum(a for d in survey.values() for f, a in zip(d["flags"], d["area"])
               if f & SKIN_TOP)


def _skin_shares(survey, faces_by_mesh=None, total_top=None):
    """(share of the area that is outside, its top-visible area) for whole meshes or for the
    given {mesh name: face indices}; plus the whole object's top-visible area."""
    if total_top is None:
        total_top = _skin_total_top(survey)
    out = {}
    for name, d in survey.items():
        idx = range(len(d["flags"])) if faces_by_mesh is None else faces_by_mesh.get(name)
        if idx is None:
            continue
        area = sum(d["area"][i] for i in idx)
        seen = sum(d["area"][i] for i in idx if d["flags"][i] & SKIN_SEEN)
        top = sum(d["area"][i] for i in idx if d["flags"][i] & SKIN_TOP)
        out[name] = (seen / area if area > 1e-12 else 0.0,
                     top / total_top if total_top > 1e-12 else 0.0)
    return out


def _paintable(m):
    """Has a Principled BSDF and isn't see-through (glass is never striped)."""
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) \
        if m is not None and m.node_tree else None
    return b is not None and not _see_through(m)


def _paint_rgb(m):
    """The plain paint colour of a material, looking under any V12 stripes; None if its colour
    comes from a texture or other nodes."""
    b = next((n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    sock = b.inputs["Base Color"]
    if sock.is_linked and sock.links[0].from_node.name == f"{_STRIPE_TAG} Mix":
        sock = next(x for x in sock.links[0].from_node.inputs if x.identifier == "A_Color")
    return None if sock.is_linked else tuple(sock.default_value[:3])


def _stripe_scope(obj):
    """(top object or rig, every mesh of it, the meshes that may be painted)."""
    try:
        top = _vehicle_rig(obj)
    except ToolError:
        top = _top_level(obj)
    meshes = [o for o in [top, *top.children_recursive] if o.type == 'MESH' and
              not o.get("v12_base_piece") and len(o.data.polygons)]
    return top, meshes, ([obj] if obj.type == 'MESH' else meshes)


def _paint_target(obj):
    """(meshes of the whole object/vehicle, top object or rig, the paint material) by sheer
    area. Only the fallback now: stripes choose their paint from the outer skin."""
    top, meshes, pool = _stripe_scope(obj)
    area = {}
    for o in pool:
        me = o.data
        sx, sy, sz = o.matrix_world.to_scale()
        k = abs(sx * sy * sz) ** (2 / 3)
        for poly in me.polygons:
            if poly.material_index < len(me.materials):
                m = me.materials[poly.material_index]
                if m is not None:
                    area[m] = area.get(m, 0.0) + poly.area * k
    ranked = sorted((m for m in area if _paintable(m)), key=lambda m: -area[m])
    if not ranked:
        raise ToolError(f"'{obj.name}' has no paint material to put stripes on; give it a "
                        "color first")
    return meshes, top, ranked[0]


def _stripe_paints(pool, survey, frame, lay, half):
    """Which materials the stripes belong on: whatever covers the OUTSIDE of the object where
    the stripes will run (seen from above or from the ends; from the sides for a band).
    Returns ([materials, the main one first], {material: striped area}, (zmin, zmax, length)).

    This replaces 'the material covering the most surface', which on a detailed model is the
    chassis and interior, not the paint."""
    inv = frame.matrix_world.inverted_safe()
    want = SKIN_TOP | (SKIN_SIDE if lay == "band" else SKIN_END)
    ax, run = (1, 0) if lay == "band" else (0, 1)   # across the stripes / along them
    score, span = {}, {}
    for o in pool:
        d = survey.get(o.name)
        if d is None:
            continue
        mats = o.data.materials
        ok = [m is not None and _paintable(m) for m in mats]
        local = inv @ o.matrix_world
        pts = None
        for p, f, area, c in zip(o.data.polygons, d["flags"], d["area"], d["center"]):
            if not f & want or p.material_index >= len(mats) or not ok[p.material_index]:
                continue
            if pts is None:  # this mesh's vertices in the stripes' own space, once
                pts = [local @ v.co for v in o.data.vertices]
            # How much of the face lies under the stripes: by its extent across them, not
            # by its centre (a low-poly hood is one face much wider than a stripe).
            across = [pts[i][ax] for i in p.vertices]
            a0, a1 = min(across), max(across)
            cover = min(a1, half) - max(a0, -half)
            if cover <= 0:
                continue
            m = mats[p.material_index]
            score[m] = score.get(m, 0.0) + area * (cover / (a1 - a0) if a1 - a0 > 1e-9 else 1.0)
            along = [pts[i][run] for i in p.vertices]
            sp = span.setdefault(m, [c.z, c.z, min(along), max(along)])
            sp[0], sp[1] = min(sp[0], c.z), max(sp[1], c.z)
            sp[2], sp[3] = min(sp[2], *along), max(sp[3], *along)
    if not score:
        return [], {}, None
    best = max(score, key=score.get)
    mine = [m for m in score if m.get("v12_made") and score[m] >= 0.25 * score[best]]
    if mine:  # the paint V12 itself just put on (the step before 'add a stripe')
        best = max(mine, key=score.get)
    rgb = _paint_rgb(best)
    chosen = [best]
    for m in sorted(score, key=score.get, reverse=True):
        other = _paint_rgb(m) if m is not best else None
        if m is not best and score[m] >= 0.1 * score[best] and rgb and other and \
                sum((x - y) ** 2 for x, y in zip(rgb, other)) ** 0.5 < 0.12:
            chosen.append(m)  # the same paint under another name (hood and roof, say)
    sp = [span[m] for m in chosen]
    return chosen, score, (min(x[0] for x in sp), max(x[1] for x in sp),
                           max(x[3] for x in sp) - min(x[2] for x in sp))


def _stripe_frame(top, meshes, name):
    """An empty on the object's centre line, local Y along its length, Z up: the stripes'
    coordinate system. Moving / rotating / scaling it moves the stripes."""
    lo, hi = _hierarchy_bbox(top)
    center = (lo + hi) / 2
    up = Vector((0, 0, 1))
    if top.type == 'ARMATURE' and top.get("v12_rig"):
        _, fwd = _rig_info(top)
        along = (top.matrix_world.to_3x3() @ fwd).normalized()
        along.z = 0
        along.normalize()
    else:
        along = Vector((1, 0, 0)) if (hi.x - lo.x) >= (hi.y - lo.y) else Vector((0, 1, 0))
    side = along.cross(up)  # local X = Y x Z
    width = abs((hi - lo).dot(side))
    length = abs((hi - lo).dot(along))
    emp = bpy.data.objects.get(name)
    if emp is None or emp.type != 'EMPTY':
        emp = bpy.data.objects.new(name, None)
        (top.users_collection[0] if top.users_collection else _scene().collection
         ).objects.link(emp)
    emp.empty_display_type = 'ARROWS'
    emp.empty_display_size = max(0.2, width * 0.3)
    emp.hide_render = True
    mw = Matrix((side, along, up)).transposed().to_4x4()
    mw.translation = center
    emp.parent = None
    emp.matrix_world = mw
    if top.type == 'ARMATURE' and top.pose.bones.get("Body"):  # follow the car when it drives
        emp.parent, emp.parent_type, emp.parent_bone = top, 'BONE', "Body"
    else:
        emp.parent = top
    emp.matrix_world = mw
    emp["v12_stripe_frame"] = True
    return emp, width, length


def _drop_stripe_frames(top):
    """Delete the stripes' guide empties of this object (V12 made them)."""
    n = 0
    for o in list(bpy.data.objects):
        if o.get("v12_stripe_frame") and (o.parent == top or o.name == f"{top.name} Stripes"):
            bpy.data.objects.remove(o, do_unlink=True)
            n += 1
    return n


def _remove_stripes(mat):
    nt = mat.node_tree
    mix = nt.nodes.get(f"{_STRIPE_TAG} Mix")
    if mix is None:
        return False
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    a_in = next(s for s in mix.inputs if s.identifier == "A_Color")
    if bsdf is not None:
        if a_in.is_linked:
            nt.links.new(a_in.links[0].from_socket, bsdf.inputs["Base Color"])
        else:
            for l in list(bsdf.inputs["Base Color"].links):
                nt.links.remove(l)
            bsdf.inputs["Base Color"].default_value = a_in.default_value
    for n in [n for n in nt.nodes if n.name.startswith(_STRIPE_TAG)]:
        nt.nodes.remove(n)
    if "v12_stripes" in mat.keys():
        del mat["v12_stripes"]
    return True


@tool("add_stripes", "texturing", "markings",
      "Paint stripes ONTO an object's existing paint, keeping the paint underneath: racing "
      "stripes or a centre stripe running front to back down the middle, or a band across. "
      "Lined up with the object's (or vehicle's) length and centre line, and painted only on "
      "its OUTSIDE (top, front and back as seen from outside; never the underside or the "
      "interior); works on whole cars made of many parts without needing UVs. Adding stripes "
      "again REPLACES the old ones, so this is also how to fix, recolor, widen or redo "
      "stripes.",
      params={
          "object": P_obj("the object or vehicle to stripe (for a vehicle: its rig, body or "
                          "any part)"),
          "layout": P_choice("which stripes", STRIPE_LAYOUTS, "twin"),
          "color": P_color("stripe color [r, g, b], 0-1", (0.02, 0.02, 0.02)),
          "width": P_num("width of each stripe in meters (0 = automatic, in proportion to "
                         "the object)", 0, 0, 20),
          "gap": P_num("gap between the two twin stripes in meters (0 = automatic)", 0, 0, 20),
      })
def t_add_stripes(a, st):
    obj = a["object"]
    top, meshes, pool = _stripe_scope(obj)
    if not meshes:
        raise ToolError(f"'{obj.name}' has no mesh to put stripes on")
    every = {m for o in meshes for m in o.data.materials if m is not None and m.node_tree}
    if a["layout"] == "remove":
        n = sum(bool(_remove_stripes(m)) for m in every)
        if not n:
            raise ToolError(f"There are no V12 stripes on '{top.name}' to remove")
        _drop_stripe_frames(top)
        _drop_outside_marks(meshes)
        return f"Removed the stripes from {n} material(s) of '{top.name}'", top
    _remember_materials(meshes)
    frame, width, length = _stripe_frame(top, meshes, f"{top.name} Stripes")
    lay = a["layout"]
    w = a["width"] or (0.11 * width if lay == "twin" else 0.2 * width if lay == "center"
                       else 0.1 * length)
    gap = (a["gap"] or 0.05 * width) if lay == "twin" else 0.0
    if lay != "band" and (gap + 2 * w if lay == "twin" else w) > width * 0.95:
        raise ToolError(f"Stripes {w:.2f} m wide won't fit on '{top.name}' "
                        f"({width:.2f} m across)")
    half = gap / 2 + w if lay == "twin" else w / 2
    axes = frame.matrix_world.to_3x3()
    survey = _skin_survey(meshes, axes)
    paints, score, extent = _stripe_paints(pool, survey, frame, lay, half) if survey else \
        ([], {}, None)
    outside = bool(paints)
    if not paints:  # nothing found on the outside (or too much geometry): the biggest paint
        paints = [_paint_target(obj)[2]]
    older = [m.name for m in every if m not in paints and _remove_stripes(m)]
    if outside:
        _mark_outside(meshes, survey)
    for m in paints:
        _build_stripes(m, frame, lay, a["color"], w, gap, outside=outside, extent=extent)
    c = _color_name(a["color"])
    words = {"twin": f"{c} twin racing stripes", "center": f"a {c} centre stripe",
             "band": f"a {c} band"}[lay]
    size = (f"each {w:.2f} m wide, {gap:.2f} m apart" if lay == "twin" else f"{w:.2f} m wide")
    run = "across the middle" if lay == "band" else "front to back along the centre line"
    users = [o.name for o in meshes if any(m in paints for m in o.data.materials)]
    on = ", ".join(f"'{m.name}'" for m in paints)
    msg = (f"Painted {words} ({size}) {run} onto {on}, the paint of "
           f"{', '.join(users[:3])}{' and more' if len(users) > 3 else ''}")
    if outside:
        msg += (f": only on the outside of '{top.name}' as seen from above and from "
                f"{'the sides' if lay == 'band' else 'the ends'} "
                f"({sum(score[m] for m in paints):.2f} m² between z {extent[0]:.2f} and "
                f"{extent[1]:.2f} m, {extent[2]:.2f} m long); nothing underneath or inside is "
                "painted")
    else:
        msg += (" (V12 couldn't tell this object's outside from its inside, so the stripes go "
                "right through it)")
    if older:
        msg += f". Removed the earlier stripes from {', '.join(repr(n) for n in older[:3])}"
    return (msg + f". The paint underneath is kept, and the stripes stay if you repaint it. "
                  f"To nudge them, move, rotate or scale the empty '{frame.name}'; to change "
                  "what they cover, add the stripes again"), top


def _mark_outside(meshes, survey):
    """Write the survey onto the meshes as a face attribute the stripe shader reads:
    1 = outside (seen from above, an end or a side), 0 = underneath or inside. It's ordinary
    mesh data: visible in the Spreadsheet, editable, saved with the file."""
    for o in meshes:
        d = survey.get(o.name)
        me = o.data
        if d is None or len(d["flags"]) != len(me.polygons):
            continue
        attr = me.attributes.get(OUTSIDE_ATTR)
        if attr is not None and (attr.domain != 'FACE' or attr.data_type != 'FLOAT'):
            me.attributes.remove(attr)
            attr = None
        if attr is None:
            attr = me.attributes.new(OUTSIDE_ATTR, 'FLOAT', 'FACE')
        attr.data.foreach_set("value", [1.0 if f & SKIN_SEEN else 0.0 for f in d["flags"]])
        me.update()


def _drop_outside_marks(meshes):
    for o in meshes:
        attr = o.data.attributes.get(OUTSIDE_ATTR) if o.type == 'MESH' else None
        if attr is not None:
            o.data.attributes.remove(attr)


def _build_stripes(mat, frame, lay, color, w, gap, outside=False, extent=None):
    """The stripe node group on one material: a mask measured in the frame empty's space,
    mixed over whatever feeds Base Color. Replaces earlier V12 stripes on that material.
    outside=True multiplies the mask by the meshes' 'v12_outside' face attribute, so only
    faces that can be seen from outside are painted."""
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        raise ToolError(f"The material '{mat.name}' has no Principled BSDF to put stripes on")
    _remove_stripes(mat)
    x0, y0 = bsdf.location.x - 300, bsdf.location.y + 420
    nodes = []

    def node(kind, label, dx, dy, **props):
        n = nt.nodes.new(kind)
        n.name = f"{_STRIPE_TAG} {label}"
        n.label = label
        n.location = (x0 + dx, y0 + dy)
        for k, v in props.items():
            setattr(n, k, v)
        nodes.append(n)
        return n

    def math(label, op, dx, dy, *ins):
        n = node("ShaderNodeMath", label, dx, dy, operation=op)
        for i, v in enumerate(ins):
            if isinstance(v, (int, float)):
                n.inputs[i].default_value = v
            else:
                nt.links.new(v, n.inputs[i])
        return n.outputs[0]

    tc = node("ShaderNodeTexCoord", "Stripe space", -1500, 0, object=frame)
    sep = node("ShaderNodeSeparateXYZ", "Split", -1320, 0)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    wv = node("ShaderNodeValue", "Stripe width (m)", -1320, -200)
    wv.outputs[0].default_value = w
    gv = node("ShaderNodeValue", "Gap between stripes (m)", -1320, -320)
    gv.outputs[0].default_value = gap
    coord = sep.outputs["Y" if lay == "band" else "X"]
    half = math("Half width", 'MULTIPLY', -1120, -220, wv.outputs[0], 0.5)
    dist = math("Distance from centre line", 'ABSOLUTE', -1120, 0, coord)
    if lay == "twin":
        centre = math("Stripe centres", 'MULTIPLY_ADD', -940, -220, gv.outputs[0], 0.5, half)
        dist = math("Distance from a stripe", 'ABSOLUTE', -760, 0,
                    math("Offset", 'SUBTRACT', -940, 0, dist, centre))
    edge = 0.002  # 2 mm soft edge: crisp, without jaggies
    lo_ = math("Inner edge", 'SUBTRACT', -760, -220, half, edge)
    hi_ = math("Outer edge", 'ADD', -760, -340, half, edge)
    mr = node("ShaderNodeMapRange", "Stripe mask", -560, 0, interpolation_type='SMOOTHSTEP')
    mr.clamp = True
    nt.links.new(dist, mr.inputs["Value"])
    nt.links.new(lo_, mr.inputs["From Min"])
    nt.links.new(hi_, mr.inputs["From Max"])
    mr.inputs["To Min"].default_value, mr.inputs["To Max"].default_value = 1.0, 0.0
    mask = mr.outputs["Result"]
    if outside:
        at = node("ShaderNodeAttribute", "Outside faces only", -560, -300,
                  attribute_type='GEOMETRY', attribute_name=OUTSIDE_ATTR)
        mask = math("Only on the outside (mute to paint through)", 'MULTIPLY', -380, -160,
                    mask, at.outputs["Fac"])
    mix = node("ShaderNodeMix", "Mix", -300 + (140 if outside else 0), 0, data_type='RGBA',
               blend_type='MIX')
    mix.name = f"{_STRIPE_TAG} Mix"
    sock = {s.identifier: s for s in mix.inputs}
    nt.links.new(mask, sock["Factor_Float"])
    base = bsdf.inputs["Base Color"]
    if base.is_linked:  # keep the paint, textured or not, underneath
        nt.links.new(base.links[0].from_socket, sock["A_Color"])
    else:
        sock["A_Color"].default_value = base.default_value
    sock["B_Color"].default_value = (*color, 1.0)
    nt.links.new(mix.outputs["Result"], base)
    fr = nt.nodes.new("NodeFrame")
    fr.name = fr.label = f"{_STRIPE_TAG}: edit 'Stripe width' and 'Gap' here; move the " \
                         f"'{frame.name}' empty to shift them"
    for n in nodes:
        n.parent = fr
    info = {"layout": lay, "color": _color_name(color), "width": round(w, 3),
            "gap": round(gap, 3), "frame": frame.name, "outside": bool(outside)}
    if extent:
        info["z"] = [round(extent[0], 2), round(extent[1], 2)]
        info["length"] = round(extent[2], 2)
    mat["v12_stripes"] = json.dumps(info)


def _stripe_spec(mat):
    """The stripes on a material as they are NOW (the user may have edited the nodes), or
    None: what's needed to paint the same stripes on another material."""
    if mat is None or mat.node_tree is None or not mat.get("v12_stripes"):
        return None
    nt = mat.node_tree
    mix = nt.nodes.get(f"{_STRIPE_TAG} Mix")
    if mix is None:
        return None
    try:
        info = json.loads(mat["v12_stripes"])
        frame = bpy.data.objects.get(info["frame"])
        if frame is None:
            return None
        rgb = list(next(s for s in mix.inputs if s.identifier == "B_Color").default_value[:3])
        wv = nt.nodes.get(f"{_STRIPE_TAG} Stripe width (m)")
        gv = nt.nodes.get(f"{_STRIPE_TAG} Gap between stripes (m)")
        return {"layout": info["layout"], "color": rgb, "frame": frame,
                "width": wv.outputs[0].default_value if wv else info["width"],
                "gap": gv.outputs[0].default_value if gv else info["gap"],
                "outside": nt.nodes.get(f"{_STRIPE_TAG} Outside faces only") is not None,
                "extent": (*info["z"], info["length"]) if info.get("z") else None}
    except (ValueError, KeyError, StopIteration, TypeError):
        return None


def _see_through(mat):
    b = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None) \
        if mat is not None and mat.node_tree else None
    return b is not None and any(n in b.inputs and b.inputs[n].default_value > 0.5
                                 for n in ("Transmission Weight", "Transmission"))


# --- putting the original look back --------------------------------------------------------

@tool("restore_materials", "texturing", "restore",
      "UNDO V12's material and texture changes: put back the ORIGINAL materials and textures "
      "an object (or every object) had before V12 recolored, textured or striped it, and "
      "remove V12's stripes. For 'reset / revert / restore the materials (or textures, paint, "
      "look)'. Does not touch position or animation.",
      params={
          "object": P_obj("the object or vehicle to restore (empty = every object V12 changed)",
                          optional=True),
      },
      confirm="Puts back the materials from before V12 changed them; the materials V12 made "
              "for this object are removed")
def t_restore_materials(a, st):
    obj = a["object"]
    ensure_object_mode()
    if obj is None:
        top, group = None, list(_scene().objects)
    else:
        try:
            top = _vehicle_rig(obj)
        except ToolError:
            top = _top_level(obj)
        group = [top, *top.children_recursive]
    meshes = [o for o in group if o.type == 'MESH']
    restored, missing = 0, []
    for o in meshes:
        if ORIG_KEY not in o.keys():
            continue
        try:
            rec = json.loads(o[ORIG_KEY])
        except (ValueError, TypeError):
            rec = {"mats": [], "fake": []}
        me = o.data
        me.materials.clear()
        for name, fake in zip(rec.get("mats", []), rec.get("fake", [])):
            m = bpy.data.materials.get(name) if name else None
            if name and m is None:
                missing.append(name)
            me.materials.append(m)
            if m is not None and not fake:
                m.use_fake_user = False
        attr = me.attributes.get(ORIG_ATTR)
        if attr is not None:
            if len(attr.data) == len(me.polygons):
                idx = [0] * len(me.polygons)
                attr.data.foreach_get("value", idx)
                me.polygons.foreach_set("material_index", idx)
            me.attributes.remove(attr)
        me.update()
        del o[ORIG_KEY]
        restored += 1
    stripes = 0
    for m in {m for o in meshes for m in o.data.materials if m is not None}:
        if m.node_tree is not None:
            stripes += bool(_remove_stripes(m))
    frames = sum(_drop_stripe_frames(t) for t in ([top] if top is not None else
                                                  [o for o in group if o.parent is None]))
    if stripes or frames:
        _drop_outside_marks(meshes)
    name = f"'{top.name}'" if top is not None else "the scene"
    if not restored and not stripes and not frames:
        raise ToolError(
            f"V12 has no record of the original materials of {name}. It notes them the first "
            "time it changes an object, from version 0.16 on — for changes made before that, "
            "use Edit › Undo History (each Run is one undo step) or import the model again")
    gone = 0
    for m in list(bpy.data.materials):
        if m.get("v12_made") and m.users == 0:
            bpy.data.materials.remove(m)
            gone += 1
    bits = []
    if restored:
        bits.append(f"put back the original materials of {restored} part(s)")
    if stripes or frames:
        bits.append("removed the stripes")
    if not restored:
        bits.append("the materials themselves were left as they are, because V12 has no "
                    "record of the originals (it notes them from version 0.16 on; for older "
                    "changes use Edit › Undo History or import the model again)")
    if gone:
        bits.append(f"deleted {gone} unused V12 material(s)")
    if missing:
        bits.append("could NOT find " + ", ".join(sorted(set(missing))[:4]) +
                    " (deleted from the file since), so those slots are empty")
    return f"Restored {name}: " + "; ".join(bits), top or (meshes[0] if meshes else None)


# --- images ------------------------------------------------------------------------------

@tool("apply_image_texture", "texturing", "images",
      "Put an image FILE THE USER NAMED (a path to a .png / .jpg on this computer) on an "
      "object or one part of it, mapped with its UVs or projected from all sides. Only when "
      "the user gives a file; for 'a wood texture' etc. without a file, use a library texture "
      "or a procedural pattern.",
      params={
          "object": P_obj("object to put the image on (for one part, name the whole object "
                          "here and the part below)"),
          "part": P_part("which part of the object, in the user's words (empty = the whole "
                         "object)"),
          "image_path": P_str("the full path of the image file exactly as the user wrote it "
                              "(empty if the user named no file)", ""),
          "mapping": P_choice("how the image is placed", {
              "uv": "Follow the object's UV map (unwrapped automatically if it has none): "
                    "best for models made for textures, labels, characters.",
              "box": "Project from the six sides, repeating by size: best for crates, walls, "
                     "floors, rocks, anything boxy, or models without good UVs.",
          }, "box"),
          "scale": P_num("for box: how many times the image repeats per meter; for uv: how "
                         "many times it repeats across the UV map", 1.0, 0.001, 1000),
          "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                           "all", when=AREA_HINT),
          "region": P_internal("the part of the object chosen while planning"),
      })
def t_apply_image(a, st):
    obj = a["object"]
    path = bpy.path.abspath(a["image_path"].strip().strip('"'))
    if not path or not os.path.isfile(path):
        raise ToolError(f"Image file not found: '{a['image_path']}'. Give the full path of a "
                        "file on this computer, e.g. C:\\Users\\<you>\\Pictures\\my_image.jpg")
    try:
        img = bpy.data.images.load(path, check_existing=True)
    except RuntimeError as e:
        raise ToolError(f"Blender couldn't read that image ({e})")
    region = _region_for(obj, a)
    targets = _region_objects(obj, region)
    old = _region_material(obj, region)
    if old is not None and old.node_tree is not None and any(
            n.type == 'BSDF_PRINCIPLED' for n in old.node_tree.nodes):
        mat = old.copy()  # keep its finish; the original stays untouched for other parts
        mat.name = f"{old.name}_image"
        mat["v12_made"] = True
    else:
        mat, b = _new_material(f"{_part_label(obj, region, a)}_image")
        _apply_finish(b, "matte", (0.8, 0.8, 0.8))
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    note = ""
    if a["mapping"] == "uv":
        for o in targets:
            if not o.data.uv_layers:
                t_uv_unwrap({"object": o, "method": "smart", "island_margin": 0,
                             "keep_existing": True}, st)
                note = "; it had no UVs, so it was unwrapped automatically first"
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.name = tex.label = "V12 Image"
    tex.image = img
    tex.location = (bsdf.location.x - 330, bsdf.location.y)
    if a["mapping"] == "box":
        tex.projection, tex.projection_blend = 'BOX', 0.15
    k = a["scale"] * (_per_world_meter(targets) if a["mapping"] == "box" else 1.0)
    mp = _mapping_chain(nt, tex.location.x, tex.location.y,
                        "Object" if a["mapping"] == "box" else "UV", k)
    nt.links.new(mp.outputs["Vector"], tex.inputs["Vector"])
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.nodes.active = tex
    where = _assign_part(obj, a, region, mat)
    w, h = img.size
    return (f"Image '{os.path.basename(path)}' ({w}×{h}) on {where} "
            f"({'box projection' if a['mapping'] == 'box' else 'UV mapped'}, repeating "
            f"{a['scale']:g}×{' per meter' if a['mapping'] == 'box' else ''}){note}; adjust "
            "placement with the Mapping node"), obj


def prepare_image_texture(cfg, request, step, args, usage, report):
    """No file named: this isn't the right tool for the step (route it elsewhere)."""
    path = (args.get("image_path") or "").strip().strip('"')
    if not path or not re.search(r"\.(png|jpe?g|tiff?|bmp|exr|hdr|webp|tga)$", path, re.I):
        raise _NoFit("the request names no image file")
    return args, []


# --- library textures (Poly Haven, CC0) -----------------------------------------------------

@tool("apply_library_texture", "texturing", "surfaces",
      "Cover an object, or one part of it, with a realistic photo-scanned surface from a free "
      "texture library (Poly Haven, CC0): wood with real grain, stone, brick, concrete, rusty "
      "or worn metal, fabric, leather, marble, plaster, tiles, ground. Color, roughness and "
      "bumps at real-world scale; needs no image file and no UVs. Not for paint, glass, "
      "chrome, plastic or tyres (the library's 'rubber' is floor tiles): those are plain "
      "materials.",
      params={
          "object": P_obj("object to texture (for one part, name the whole object here and the "
                          "part below)"),
          "part": P_part("which part of the object, in the user's words, e.g. 'cap', 'body', "
                         "'table top' (empty = the whole object)"),
          "query": P_str("the surface to search for, in a few words (e.g. 'oak wood', 'red "
                         "brick', 'brushed metal')"),
          "size": P_num("size of one repeat of the texture in meters (0 = its real-world "
                        "size)", 0.0, 0.0, 1000.0),
          "mapping": P_choice("how the texture is placed", {
              "box": "Projected from the six sides at real-world size: works on any model, "
                     "no UVs needed.",
              "uv": "Follow the object's UV map: for models whose UVs were made for "
                    "texturing.",
          }, "box"),
          "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                           "all", when=AREA_HINT),
          "region": P_internal("the part of the object chosen while planning"),
          "asset": P_internal("the library texture chosen while planning"),
          "candidates": P_internal("every texture found, for the thumbnail picker"),
      },
      confirm="Downloads a texture from the internet (Poly Haven, CC0) — check the pick before "
              "you run it")
def t_library_texture(a, st):
    cfg = cfg_from_prefs()
    try:
        asset = json.loads(a["asset"])
        asset["title"]
    except (ValueError, KeyError, TypeError):
        raise ToolError("No library texture was chosen for this step; plan it again")
    main = asset_ready(cfg, asset)
    if not main:
        raise ToolError(f"'{asset['title']}' isn't downloaded yet; press Run again")
    folder = os.path.dirname(main)
    try:
        with open(os.path.join(folder, "v12_ready.json"), encoding="utf-8") as f:
            maps = json.load(f).get("maps") or {"diffuse": os.path.basename(main)}
    except (OSError, ValueError):
        maps = {"diffuse": os.path.basename(main)}
    obj = a["object"]
    region = _region_for(obj, a)
    targets = _region_objects(obj, region)
    note = ""
    if a["mapping"] == "uv":
        for o in targets:
            if not o.data.uv_layers:
                t_uv_unwrap({"object": o, "method": "smart", "island_margin": 0,
                             "keep_existing": True}, st)
                note = "; it had no UVs, so it was unwrapped automatically first"
    size = a["size"] or float(asset.get("size_m") or 0) or 1.0
    mat = _pbr_material(asset["title"], {k: os.path.join(folder, v) for k, v in maps.items()},
                        a["mapping"], (1.0 / size) * _per_world_meter(targets)
                        if a["mapping"] == "box" else 1.0)
    mat["v12_texture"] = f"photo texture '{asset['title']}' from Poly Haven"
    where = _assign_part(obj, a, region, mat)
    _add_credit(f"Texture \"{asset['title']}\" by {asset['author']} — {asset['page']} — "
                f"CC0 (no credit required). Powered by Poly Haven.")
    have = ", ".join(k for k in ("color", "roughness", "bumps", "metal") if
                     {"color": "diffuse", "roughness": "rough", "bumps": "normal",
                      "metal": "metal"}[k] in maps)
    return (f"'{asset['title']}' (Poly Haven, CC0) on {where}: {have}; one repeat = "
            f"{size:g} m ({'box projection' if a['mapping'] == 'box' else 'UV mapped'}){note}. "
            "Resize it with the Mapping node's Scale"), obj


def _pbr_material(name, maps, mapping, scale):
    """Image maps -> one Principled material: color (sRGB), roughness / metal / normal
    (non-color), all sharing one editable Mapping node."""
    mat, bsdf = _new_material(name)
    nt = mat.node_tree
    x, y = bsdf.location.x - 420, bsdf.location.y
    mp = _mapping_chain(nt, x - 300, y, "Object" if mapping == "box" else "UV", scale)
    nodes = {}
    for i, key in enumerate(("diffuse", "rough", "metal", "normal")):
        if key not in maps or not os.path.isfile(maps[key]):
            continue
        img = bpy.data.images.load(maps[key], check_existing=True)
        if key != "diffuse":
            try:
                img.colorspace_settings.name = 'Non-Color'
            except TypeError:
                pass
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image, t.label = img, key
        t.location = (x, y - 280 * i)
        if mapping == "box":
            t.projection, t.projection_blend = 'BOX', 0.2
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
        nodes[key] = t
    if "diffuse" not in nodes:
        raise ToolError(f"The texture '{name}' has no color image")
    nt.links.new(nodes["diffuse"].outputs["Color"], bsdf.inputs["Base Color"])
    if "rough" in nodes:
        nt.links.new(nodes["rough"].outputs["Color"], bsdf.inputs["Roughness"])
    if "metal" in nodes:
        nt.links.new(nodes["metal"].outputs["Color"], bsdf.inputs["Metallic"])
    if "normal" in nodes:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (x + 220, y - 840)
        nt.links.new(nodes["normal"].outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    nt.nodes.active = nodes["diffuse"]  # what Workbench shows
    avg = _image_average(nodes["diffuse"].image)
    _set_viewport_color(mat, avg or (0.6, 0.6, 0.6),
                        "matte" if "rough" in nodes else "glossy")
    return mat


# --- UV unwrapping -----------------------------------------------------------------------

UV_METHODS = {
    "smart": "Automatic islands split at sharp angles: good for most models, props, "
             "hard-surface objects.",
    "cube": "Box projection from six sides: boxy objects, crates, buildings, walls, floors.",
    "cylinder": "Wrapped around the object's up axis: bottles, cans, pipes, tree trunks, "
                "columns.",
    "sphere": "Wrapped like a globe: balls, planets, eyes, domes.",
    "lightmap": "Every face its own spot with no overlaps: for baking lighting or textures.",
}
V12_UV_NAME = "V12 UVs"


def _uv_stats(obj, faces=None):
    """Islands, share of the 0-1 texture space used, stretch and out-of-bounds faces: of the
    whole mesh, or of only these faces of it."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv = bm.loops.layers.uv.active
    if uv is None:
        bm.free()
        return None
    bm.faces.ensure_lookup_table()
    only = None if faces is None else set(faces)
    parent = list(range(len(bm.faces)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def same(l1, l2):
        return (l1[uv].uv - l2[uv].uv).length_squared < 1e-10

    # Two faces belong to one island if they meet along an edge and agree on its UVs there.
    # Edges are matched by where they are, not by shared points: exported models give every
    # face its own copies of its corner points.
    def spot(v):
        return (round(v.co.x, 5), round(v.co.y, 5), round(v.co.z, 5))
    sides = {}
    for f in bm.faces:
        if only is not None and f.index not in only:
            continue
        for l in f.loops:
            k = tuple(sorted((spot(l.vert), spot(l.link_loop_next.vert))))
            sides.setdefault(k, []).append(l)
    for ls in sides.values():
        if len(ls) != 2:
            continue
        a, b = ls
        # the two faces run along a shared edge in opposite directions (or the same, if one
        # of them is flipped)
        if (same(a, b.link_loop_next) and same(a.link_loop_next, b)) or \
                (same(a, b) and same(a.link_loop_next, b.link_loop_next)):
            ra, rb = find(a.face.index), find(b.face.index)
            if ra != rb:
                parent[ra] = rb
    islands = len({find(i) for i in (range(len(bm.faces)) if only is None else only)})
    uv_area, ratios, outside = 0.0, [], 0
    for f in bm.faces:
        if only is not None and f.index not in only:
            continue
        pts = [l[uv].uv for l in f.loops]
        # the outline's own area (a fan of triangles counts too much on an inward-bent face)
        ar = abs(sum(pts[i].x * pts[i - 1].y - pts[i - 1].x * pts[i].y
                     for i in range(len(pts)))) / 2
        uv_area += ar
        if f.calc_area() > 1e-12:
            ratios.append(ar / f.calc_area())
        if any(p.x < -1e-4 or p.x > 1.0001 or p.y < -1e-4 or p.y > 1.0001 for p in pts):
            outside += 1
    bm.free()
    stretch = "n/a"
    if ratios:
        import statistics
        mean = statistics.fmean(ratios)
        cv = statistics.pstdev(ratios) / mean if mean > 0 else 0.0
        stretch = "low" if cv < 0.35 else "medium" if cv < 0.8 else "high"
    return {"islands": islands, "used": min(1.0, uv_area), "stretch": stretch,
            "outside": outside, "faces": len(ratios)}


def _uv_summary(obj, faces=None):
    s = _uv_stats(obj, faces)
    if s is None:
        return "no UVs"
    out = (f"{s['islands']} island(s), {s['used']:.0%} of the texture space used, "
           f"{s['stretch']} stretch")
    if s["outside"]:
        out += f", {s['outside']} face(s) outside the 0-1 square (they repeat the texture)"
    return out


@tool("uv_unwrap", "texturing", "uv",
      "UV-unwrap an object, or one part of it (flatten it into texture coordinates) so image "
      "textures map onto it: smart islands, cube, cylinder or sphere projection, or a "
      "lightmap layout for baking. Keeps a model's existing UV map (its textures use it) by "
      "adding a new one. For an object made of several meshes, each one is unwrapped.",
      params={
          "object": P_obj("object to unwrap (for one part, name the whole object here and the "
                          "part below)"),
          "part": P_part("which part of the object, in the user's words, e.g. 'cap', 'body' "
                         "(empty = the whole object)"),
          "method": P_choice("how to unwrap it", UV_METHODS, "smart"),
          "island_margin": P_num("gap between UV islands (0-0.5; 0 = automatic, smaller "
                                 "for dense meshes)", 0, 0.0, 0.5),
          "keep_existing": P_bool("keep an existing UV map and add a new one (true), or "
                                  "replace it (false)", True),
          "region": P_internal("the part of the object chosen while planning"),
      })
def t_uv_unwrap(a, st):
    obj = a["object"]
    region = _region_for(obj, a)
    fmap = _region_face_map(obj, region)
    if not fmap:
        raise ToolError(f"'{obj.name}' ({obj.type.lower()}) has no mesh to unwrap")
    if len(fmap) > 40:
        raise ToolError(f"'{obj.name}' is made of {len(fmap)} meshes; name the part to unwrap")
    words = (a.get("part") or "").strip()
    done = []
    for o, faces in fmap.items():
        if faces is not None and len(faces) >= len(o.data.polygons):
            faces = None
        done.append(_unwrap_one(o, faces, a, words if region else ""))
    m = a["method"]
    return f"{m.capitalize()} UV unwrap of " + "; ".join(done), obj


def _unwrap_one(obj, faces, a, words=""):
    """Unwrap one mesh object, or only these faces of it. Returns the words for the result."""
    me = obj.data
    had = len(me.uv_layers)
    note = ""
    if had and a["keep_existing"]:
        layer = me.uv_layers.get(V12_UV_NAME) or me.uv_layers.new(name=V12_UV_NAME)
        if layer is None:
            raise ToolError(f"'{obj.name}' already has the maximum number of UV maps")
        me.uv_layers.active = layer  # unwrap into the new map; textures keep the old one
        note = (f"; into a new UV map '{V12_UV_NAME}' — the model's own UV map stays the one "
                "its textures use")
    elif not had:
        me.uv_layers.new(name="UVMap")
    m = a["method"]
    nf = len(me.polygons) if faces is None else len(faces)
    margin = a["island_margin"] or (0.02 if nf < 2000 else 0.005 if nf < 20000 else 0.001)
    a = dict(a, island_margin=margin)
    # Exported models (glTF, FBX) usually give every face its own copies of its corner
    # points. Blender's unwrap follows shared points, so on such a mesh each face becomes its
    # own island and almost none of the texture is used. Unwrap a welded copy instead and
    # carry the result back corner by corner; the model's own mesh is not changed.
    welded = _welded_twin(obj) if m in ("smart", "lightmap") else None
    if welded is not None:
        try:
            _unwrap_ops(welded, m, a, faces)
            n = _copy_uvs_back(welded, obj)
            note += f"; the mesh's split corner points were treated as joined ({n:,} corners)"
        finally:
            tmp = welded.data
            bpy.data.objects.remove(welded, do_unlink=True)
            bpy.data.meshes.remove(tmp)
            _view_layer().update()
            _select_only(obj)
    else:
        _unwrap_ops(obj, m, a, faces)
    part = "" if faces is None else \
        (f"the {words} of " if words else "part of ") 
    count = "" if faces is None else f" ({len(faces):,} of its {len(me.polygons):,} faces)"
    return f"{part}'{obj.name}'{count}: {_uv_summary(obj, faces)}{note}"


def _unwrap_ops(obj, m, a, faces=None):
    """Run Blender's unwrap operator `m` on obj's faces (all, or only these face numbers of
    the ORIGINAL mesh), into its active UV map. Faces left out keep the UVs they had."""
    import bmesh
    _select_only(obj)
    with _override(active=obj, selected=[obj]):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            if faces is None:
                bpy.ops.mesh.select_all(action='SELECT')
            else:
                want = set(faces)
                bpy.ops.mesh.select_mode(type='FACE')
                bpy.ops.mesh.select_all(action='DESELECT')
                bm = bmesh.from_edit_mesh(obj.data)
                lay = bm.faces.layers.int.get(_UV_FACE)  # a welded copy remembers the numbers
                for f in bm.faces:
                    f.select_set((f[lay] if lay is not None else f.index) in want)
                bm.select_flush_mode()
                bmesh.update_edit_mesh(obj.data)
            if m == "smart":
                bpy.ops.uv.smart_project(angle_limit=math.radians(66),
                                         island_margin=a["island_margin"])
            elif m == "cube":
                bpy.ops.uv.cube_project(scale_to_bounds=True)
            elif m == "cylinder":
                bpy.ops.uv.cylinder_project(direction='ALIGN_TO_OBJECT', align='POLAR_ZX',
                                            scale_to_bounds=True)
            elif m == "sphere":
                bpy.ops.uv.sphere_project(direction='ALIGN_TO_OBJECT', align='POLAR_ZX',
                                          scale_to_bounds=True)
            else:
                bpy.ops.uv.lightmap_pack(PREF_CONTEXT='ALL_FACES',
                                         PREF_MARGIN_DIV=max(0.01, a["island_margin"] * 10))
        except (RuntimeError, TypeError) as e:
            raise ToolError(f"Blender couldn't {m}-unwrap '{obj.name}' ({e})")
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')


_UV_CORNER = "v12_corner"
_UV_FACE = "v12_face"


def _welded_twin(obj):
    """A throwaway copy of the mesh with points at the same spot merged, each face corner
    remembering which corner of the original it is. None if the mesh isn't split (or merging
    would change its faces)."""
    import bmesh
    me = obj.data
    bm = bmesh.new()
    bm.from_mesh(me)
    lay = bm.loops.layers.int.new(_UV_CORNER)
    flay = bm.faces.layers.int.new(_UV_FACE)
    i = 0
    for k, f in enumerate(bm.faces):  # same order as the mesh's own faces and corners
        f[flay] = k
        for l in f.loops:
            l[lay] = i
            i += 1
    n_verts, n_faces = len(bm.verts), len(bm.faces)
    lo = Vector((min((v.co.x for v in bm.verts), default=0), min((v.co.y for v in bm.verts),
                 default=0), min((v.co.z for v in bm.verts), default=0)))
    hi = Vector((max((v.co.x for v in bm.verts), default=0), max((v.co.y for v in bm.verts),
                 default=0), max((v.co.z for v in bm.verts), default=0)))
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=max(1e-7, 1e-5 * (hi - lo).length))
    if len(bm.verts) > 0.9 * n_verts or len(bm.faces) < 0.98 * n_faces:
        bm.free()  # hardly anything was split, or welding would eat faces: unwrap as it is
        return None
    tmp = bpy.data.meshes.new(f"{me.name} (V12 unwrap copy)")
    bm.to_mesh(tmp)
    bm.free()
    if not tmp.uv_layers:
        tmp.uv_layers.new(name="UVMap")
    want = me.uv_layers.active.name if me.uv_layers.active else None
    if want and want in tmp.uv_layers:
        tmp.uv_layers.active = tmp.uv_layers[want]
    twin = bpy.data.objects.new(f"{obj.name} (V12 unwrap copy)", tmp)
    (obj.users_collection[0] if obj.users_collection else _scene().collection).objects.link(twin)
    twin.matrix_world = obj.matrix_world
    _view_layer().update()
    return twin


def _copy_uvs_back(twin, obj):
    """Give each corner of obj's active UV map the UV its twin's matching corner got."""
    src, dst = twin.data, obj.data
    corner = src.attributes.get(_UV_CORNER)
    if corner is None or src.uv_layers.active is None:
        raise ToolError(f"Couldn't carry the unwrap of '{obj.name}' back onto its mesh")
    n = len(src.loops)
    idx = [0] * n
    corner.data.foreach_get("value", idx)
    got = [0.0] * (2 * n)
    src.uv_layers.active.data.foreach_get("uv", got)
    out = [0.0] * (2 * len(dst.loops))
    dst.uv_layers.active.data.foreach_get("uv", out)
    moved = 0
    for i, j in enumerate(idx):
        if 0 <= j < len(dst.loops):
            out[2 * j], out[2 * j + 1] = got[2 * i], got[2 * i + 1]
            moved += 1
    dst.uv_layers.active.data.foreach_set("uv", out)
    dst.update()
    return moved


# =============================================================================
# 8c. Blender's own mesh and UV operations (0.22.0, phase 2 of the operator plan)
# =============================================================================
# Instead of one hand-written tool per kind of edit, V12 reads Blender's own list of mesh and
# UV operations while it runs, keeps the ones that are safe to offer, lets Jev choose the one
# a step means from a shortlist, has the planner fill in only the values the step decides (in
# metres and degrees), and runs it on the part the step names, in edit mode, putting the mode
# and the selection back afterwards. Every such step waits for approval.

# What V12's phase 0 trial saw each operation do on a test part (the middle of a subdivided
# cube's top), without Blender's window, in Blender 5.2.3 (28 Nov 2026):
#   C changed the part          V changed it once given a value   S changed only the selection
#   N ran, nothing to do there   R refused, saying what it needs   X cancelled (needs the mouse)
#   W needs Blender's window or an editor                         ! crashed Blender
OP_TRIED_CODES = {
    "C": ("mesh.bridge_edge_loops mesh.circularize mesh.convex_hull mesh.delete "
           "mesh.delete_edgeloop mesh.dissolve_edges mesh.dissolve_faces mesh.dissolve_limited "
           "mesh.dissolve_mode mesh.dissolve_verts mesh.duplicate_move mesh.edge_collapse "
           "mesh.edge_face_add mesh.edge_rotate mesh.edge_split mesh.extrude_context "
           "mesh.extrude_context_move mesh.extrude_edges_indiv mesh.extrude_edges_move "
           "mesh.extrude_faces_indiv mesh.extrude_faces_move mesh.extrude_manifold "
           "mesh.extrude_region mesh.extrude_region_move mesh.extrude_region_shrink_fatten "
           "mesh.extrude_repeat mesh.extrude_vertices_move mesh.extrude_verts_indiv "
           "mesh.faces_shade_smooth mesh.fill mesh.fill_grid mesh.flip_normals "
           "mesh.flip_quad_tessellation mesh.inset mesh.intersect mesh.mark_seam mesh.mark_sharp "
           "mesh.merge mesh.merge_normals mesh.offset_edge_loops_slide mesh.poke "
           "mesh.primitive_circle_add mesh.primitive_cone_add mesh.primitive_cube_add "
           "mesh.primitive_cylinder_add mesh.primitive_grid_add mesh.primitive_ico_sphere_add "
           "mesh.primitive_monkey_add mesh.primitive_plane_add mesh.primitive_torus_add "
           "mesh.primitive_uv_sphere_add mesh.quads_convert_to_tris mesh.separate mesh.solidify "
           "mesh.split mesh.split_normals mesh.subdivide mesh.symmetrize mesh.unsubdivide "
           "mesh.uv_texture_remove mesh.uvs_reverse mesh.uvs_rotate mesh.wireframe uv.align "
           "uv.cube_project uv.cylinder_project uv.lightmap_pack uv.mark_seam uv.pack_islands "
           "uv.reset uv.smart_project uv.sphere_project uv.unwrap uv.weld "),
    "V": ("mesh.bevel uv.randomize_uv_transform "),
    "S": ("mesh.bisect mesh.delete_loose mesh.edges_select_sharp mesh.faces_select_linked_flat "
           "mesh.hide mesh.mod_weighted_strength mesh.select_all mesh.select_by_pole_count "
           "mesh.select_edge_loop_multi mesh.select_edge_ring_multi mesh.select_face_by_sides "
           "mesh.select_less mesh.select_linked mesh.select_loose mesh.select_mirror "
           "mesh.select_more mesh.select_nth mesh.select_random mesh.select_similar "
           "mesh.shortest_path_select uv.hide uv.select uv.select_all uv.select_by_winding "
           "uv.select_edge_ring uv.select_linked uv.select_linked_pick uv.select_loop "
           "uv.select_overlap uv.select_tile "),
    "N": ("mesh.average_normals mesh.beautify_fill mesh.colors_reverse mesh.colors_rotate "
           "mesh.customdata_custom_splitnormals_add mesh.customdata_skin_add mesh.decimate "
           "mesh.dissolve_degenerate mesh.face_make_planar mesh.face_split_by_edges "
           "mesh.faces_shade_flat mesh.fill_holes mesh.flatten mesh.intersect_boolean "
           "mesh.loop_to_region mesh.mark_freestyle_edge mesh.mark_freestyle_face "
           "mesh.normals_make_consistent mesh.point_normals mesh.region_to_loop mesh.remove_doubles "
           "mesh.reorder_vertices_spatial mesh.reveal mesh.select_interior_faces "
           "mesh.select_next_item mesh.select_non_manifold mesh.select_prev_item "
           "mesh.select_similar_region mesh.set_normals_from_faces mesh.set_sharpness_by_angle "
           "mesh.smooth_normals mesh.space_edge_loops_evenly mesh.subdivide_edgering "
           "mesh.symmetry_snap mesh.tris_convert_to_quads mesh.uv_texture_add mesh.vert_connect "
           "mesh.vert_connect_concave mesh.vert_connect_nonplanar mesh.vertices_smooth "
           "mesh.vertices_smooth_laplacian uv.align_rotation uv.arrange_islands "
           "uv.average_islands_scale uv.copy uv.copy_mirrored_faces uv.minimize_stretch uv.paste "
           "uv.pin uv.remove_doubles uv.reveal uv.rip uv.rip_move uv.select_pinned uv.select_split "),
    "R": ("mesh.blend_from_shape mesh.normals_tools mesh.screw mesh.select_boundary_loop_multi "
           "mesh.shape_propagate_to_all mesh.sort_elements mesh.spin mesh.vert_connect_path "
           "uv.follow_active_quads "),
    "X": ("mesh.customdata_custom_splitnormals_clear mesh.loopcut mesh.loopcut_slide "
           "mesh.select_axis mesh.select_linked_pick mesh.select_mode uv.seams_from_islands "),
    "W": ("mesh.attribute_set mesh.customdata_face_sets_clear mesh.customdata_mask_clear "
           "mesh.customdata_skin_clear mesh.dupli_extrude_cursor mesh.edgering_select "
           "mesh.knife_project mesh.knife_tool mesh.loop_select mesh.polybuild_delete_at_cursor "
           "mesh.polybuild_dissolve_at_cursor mesh.polybuild_extrude_at_cursor_move "
           "mesh.polybuild_face_at_cursor mesh.polybuild_face_at_cursor_move "
           "mesh.polybuild_split_at_cursor mesh.polybuild_split_at_cursor_move "
           "mesh.polybuild_transform_at_cursor mesh.polybuild_transform_at_cursor_move "
           "mesh.primitive_cube_add_gizmo mesh.rip mesh.rip_edge mesh.rip_edge_move mesh.rip_move "
           "mesh.select_by_attribute mesh.select_ungrouped mesh.shortest_path_pick "
           "uv.custom_region_set uv.move_on_axis uv.project_from_view uv.select_box uv.select_circle "
           "uv.select_lasso uv.select_less uv.select_mode uv.select_more uv.select_similar "
           "uv.shortest_path_pick uv.shortest_path_select uv.snap_cursor uv.snap_selected "),
    "!": ("uv.stitch "),
}
OP_TRIED = {op: c for c, names in OP_TRIED_CODES.items() for op in names.split()}
OP_TRIED_WORDS = {
    "C": "it changed a test part in V12's tests",
    "V": "it changed a test part in V12's tests once given a value",
    "S": "on V12's test part it only changed the selection",
    "N": "it ran in V12's tests, with nothing to change on that test part",
    "R": "on V12's test part it refused, saying what it needs",
    "X": "it was cancelled on V12's test part",
    "W": "V12's tests couldn't try it: it needs Blender's window or an editor, and may refuse",
    "": "V12's tests haven't tried it (it is new in this Blender)",
}
OP_DENY = {"uv.stitch": "it crashed Blender in V12's tests"}
# Never offered: selecting and hiding (they change nothing a person keeps), and operations
# that follow the mouse or the 3D cursor, or add a new primitive (add_primitive does that).
_OP_SKIP = re.compile(r"select|^hide|^reveal|cursor|_pick|polybuild|gizmo|^loopcut|knife_tool|"
                      r"^rip|^primitive_|^dupli_extrude")
_OP_FILE_PROPS = {"filepath", "directory", "filename", "files"}
OP_SHORTLIST = 12
OP_MAX_MESHES = 8
OP_CONFIRM = ("Runs one of Blender's own operations, chosen from Blender's live list: always "
              "shown for your OK first")
# Everyday words -> words in Blender's names and descriptions (for the shortlist only; Jev
# makes the choice).
_OP_WORDS = {
    "hole": "fill holes", "gap": "fill bridge", "close": "fill", "cap": "fill",
    "thicken": "solidify thickness", "thick": "solidify thickness",
    "triangulate": "triangulate tris", "triangle": "tris", "quad": "quads tris",
    "double": "merge distance doubles", "overlapping": "merge distance doubles",
    "weld": "merge", "join": "merge bridge", "connect": "bridge connect",
    "round": "bevel circularize", "chamfer": "bevel", "circle": "circularize",
    "pull": "extrude", "push": "extrude", "raise": "extrude", "grow": "extrude",
    "outline": "wireframe", "mirror": "symmetrize", "symmetric": "symmetrize",
    "normal": "normals", "inside": "flip normals", "outward": "recalculate consistent normals",
    "recalculate": "consistent normals", "seam": "seam", "pack": "pack islands",
    "straighten": "align", "spread": "pack", "remove": "delete dissolve", "erase": "delete",
    "simplify": "dissolve limited decimate unsubdivide", "decimate": "decimate",
    "cut": "subdivide bisect", "smooth": "smooth", "flatten": "flatten",
}


def _op_family(oid):
    fam, _, name = oid.partition(".")
    return getattr(getattr(bpy.ops, fam), name)


_OP_CATALOG = {}


def _op_catalogue(family):
    """Main thread: the operations of one family ('mesh' or 'uv') V12 may offer, read from the
    running Blender: [{id, label, desc, tried}]. The rules come from the operator plan:
    registered and undoable, not internal, no file path, not selection or mouse-driven, not
    on the deny list; the ones that need a window only when Blender has one."""
    has_window = bool(bpy.context.window_manager and bpy.context.window_manager.windows)
    key = (family, has_window)
    if key in _OP_CATALOG:
        return _OP_CATALOG[key]
    out = []
    mod = getattr(bpy.ops, family)
    for name in sorted(dir(mod)):
        oid = f"{family}.{name}"
        if name.startswith("_") or _OP_SKIP.search(name) or oid in OP_DENY:
            continue
        tried = OP_TRIED.get(oid, "")
        if tried == "!" or (tried == "W" and not has_window):
            continue
        try:
            op = getattr(mod, name)
            rna = op.get_rna_type()
            opts = set(op.bl_options)
        except Exception:
            continue
        if "INTERNAL" in opts or "REGISTER" not in opts:
            continue
        # No undo step of its own: only when V12's tests saw it change a part (UV packing runs
        # as a job and makes its own). V12's plan is one undo step either way.
        if "UNDO" not in opts and tried not in ("C", "V"):
            continue
        if any(p.identifier in _OP_FILE_PROPS for p in rna.properties):
            continue
        out.append({"id": oid, "label": rna.name or name.replace("_", " ").title(),
                    "desc": " ".join((rna.description or "").split()), "tried": tried})
    _OP_CATALOG[key] = out
    return out


def _op_shortlist(cat, words, k=OP_SHORTLIST):
    """The operations whose name or description shares the step's words, best first."""
    q = set(_tokens(words))
    for w in list(q):
        q |= set(_tokens(_OP_WORDS.get(w, "")))
    scored = []
    for e in cat:
        name_t = set(_tokens(e["id"].partition(".")[2].replace("_", " ") + " " + e["label"]))
        desc_t = set(_tokens(e["desc"]))
        s = 3 * len(q & name_t) + len(q & desc_t)
        if s:
            scored.append((s, e))
    scored.sort(key=lambda x: (-x[0], x[1]["id"]))
    return [e for _, e in scored[:k]]


def _op_param(p, key=None, macro=None):
    d = {"key": key or p.identifier, "id": p.identifier, "name": p.name or p.identifier,
         "desc": " ".join((p.description or "").split()), "type": p.type,
         "subtype": getattr(p, "subtype", "NONE"), "unit": getattr(p, "unit", "NONE"),
         "macro": macro, "array": p.array_length if getattr(p, "is_array", False) else 0}
    if p.type in ('FLOAT', 'INT'):
        d.update(min=p.hard_min, max=p.hard_max, soft_min=p.soft_min, soft_max=p.soft_max,
                 default=list(p.default_array) if d["array"] else p.default)
    elif p.type == 'BOOLEAN':
        d["default"] = list(p.default_array) if d["array"] else p.default
    elif p.type == 'ENUM':
        d["items"] = [(i.identifier, i.name) for i in p.enum_items]
        d["flag"] = p.is_enum_flag
        d["default"] = sorted(p.default_flag) if p.is_enum_flag else p.default
    else:
        d["default"] = getattr(p, "default", "")
    # A move (an extrude's translate) is in the scene's units and directions; every other
    # length of an edit operation, a push along the normals included, is in the object's own
    # units (measured by the rule tests on scaled and turned roots).
    d["length"] = d["unit"] == 'LENGTH' or d["subtype"] in ('DISTANCE', 'TRANSLATION')
    d["world"] = bool(macro and macro.startswith("TRANSFORM_OT_")
                      and d["subtype"] == 'TRANSLATION')
    d["angle"] = d["unit"] == 'ROTATION' or d["subtype"] in ('ANGLE', 'EULER')
    return d


def _op_params(oid):
    """Main thread: the settings a person can give the operation (a macro's move is offered
    as '<part>.value')."""
    rna = _op_family(oid).get_rna_type()
    out = []
    for p in rna.properties:
        if p.identifier == "rna_type" or p.is_hidden:
            continue
        if p.type != 'POINTER' and p.is_readonly:
            continue
        if p.type == 'POINTER':
            ft = getattr(p, "fixed_type", None)
            if ft is not None and ft.identifier.startswith("TRANSFORM_OT_") and \
                    "value" in ft.properties:
                sub = ft.properties["value"]
                d = _op_param(sub, key=f"{p.identifier}.value", macro=p.identifier)
                d["name"] = {"TRANSFORM_OT_translate": "Move by",
                             "TRANSFORM_OT_shrink_fatten": "Push out by"}.get(
                                 p.identifier, f"{p.identifier[13:].replace('_', ' ')} amount")
                out.append(d)
            continue
        if p.type in ('COLLECTION', 'POINTER'):
            continue
        out.append(_op_param(p))
    return out


def _len_words(m):
    m = float(m)
    return f"{m * 1000:.4g} mm" if abs(m) < 0.01 else f"{m * 100:.4g} cm" if abs(m) < 1 \
        else f"{m:.4g} m"


def _op_param_line(p):
    if p["type"] == 'ENUM':
        opts = ", ".join(i for i, _ in p["items"][:12])
        kind = f"{'any of' if p.get('flag') else 'one of'}: {opts}"
    elif p["type"] == 'BOOLEAN':
        kind = "on/off"
    elif p["type"] in ('FLOAT', 'INT'):
        unit = (" in metres" + (" along the scene's X, Y, Z (up = +Z)" if p["array"] else "")
                if p["length"] else " in degrees" if p["angle"] else
                " (percent)" if p["subtype"] == 'PERCENTAGE' else "")
        num = "whole number" if p["type"] == 'INT' else "number"
        kind = (f"[x, y, z] {num}s" if p["array"] == 3 else
                f"{p['array']} {num}s" if p["array"] else num) + unit
    else:
        kind = "text"
    dflt = p.get("default")
    if p["length"] and isinstance(dflt, (int, float)):
        dflt = _len_words(dflt) + " (in the object's own units)" if not p["world"] else dflt
    return f"- {p['key']} ({p['name']}): {p['desc'] or '-'}; {kind}; default {dflt}"


def _op_schema(params):
    props = {}
    for p in params:
        if p["type"] == 'BOOLEAN' and not p["array"]:
            s = {"type": "boolean"}
        elif p["type"] == 'ENUM':
            ids = [i for i, _ in p["items"]]
            s = ({"type": "array", "items": {"type": "string", "enum": ids}} if p.get("flag")
                 else {"type": "string", "enum": ids})
        elif p["type"] in ('FLOAT', 'INT') and p["array"]:
            s = {"type": "array", "items": {"type": "number"}, "minItems": p["array"],
                 "maxItems": p["array"]}
        elif p["type"] == 'INT':
            s = {"type": "integer"}
        elif p["type"] == 'FLOAT':
            s = {"type": "number"}
        else:
            continue
        s["description"] = p["name"]
        props[p["key"]] = s
    return {"type": "object", "properties": props, "required": []}


OPVALUES_SYSTEM = """You fill in the settings of ONE of Blender's own mesh or UV operations \
for one step. Reply only with JSON that matches the schema.
Rules:
- Give ONLY the settings the step's own words decide: a size, a count, an angle, a direction, \
or an option the step names. Leave every other setting out, so Blender's default is used.
- Sizes in metres in the scene, angles in degrees. A direction is [x, y, z]: up = +Z, \
front = -Y, back = +Y, left = -X, right = +X.
- "20 cm up" is [0, 0, 0.2]; "5 mm" is 0.005."""


def _op_value(p, v, k_local, unit):
    """One setting from metres / degrees to what Blender's operation takes."""
    def num(x):
        x = float(x)
        if p["length"]:
            x = x / (unit if p["world"] else k_local)
        elif p["angle"]:
            x = math.radians(x)
        if p["type"] == 'INT':
            x = int(round(x))
        lo, hi = p.get("min"), p.get("max")
        if lo is not None and x < lo:
            x = lo
        if hi is not None and x > hi:
            x = hi
        return x
    if p["type"] == 'BOOLEAN':
        if isinstance(v, str):
            return v.strip().lower() in ("1", "true", "on", "yes")
        return bool(v)
    if p["type"] == 'ENUM':
        ids = {i.lower(): i for i, _ in p["items"]}
        names = {n.lower(): i for i, n in p["items"]}

        def one(x):
            x = str(x).strip().lower()
            if x in ids:
                return ids[x]
            if x in names:
                return names[x]
            raise ValueError(f"not one of {', '.join(i for i, _ in p['items'][:10])}")
        return {one(x) for x in (v if isinstance(v, (list, tuple)) else [v])} \
            if p.get("flag") else one(v)
    if p["type"] in ('FLOAT', 'INT'):
        if p["array"]:
            vals = list(v) if isinstance(v, (list, tuple)) else [v] * p["array"]
            if len(vals) != p["array"]:
                raise ValueError(f"needs {p['array']} numbers")
            return tuple(num(x) for x in vals)
        return num(v)
    return str(v)


def _op_show(p, v):
    if p["type"] in ('FLOAT', 'INT') and p["length"]:
        if isinstance(v, (list, tuple)):
            return "(" + ", ".join(_len_words(x) for x in v) + ")"
        return _len_words(v)
    if p["type"] in ('FLOAT', 'INT') and p["angle"]:
        return f"{v}°"
    if isinstance(v, bool):
        return "on" if v else "off"
    return str(v)


def _op_kwargs(oid, values, obj):
    """Main thread: the planner's settings (metres, degrees) as keyword arguments for the
    operation on obj. Lengths go into the object's own units (its scale in the scene and the
    scene's unit); a move is in the scene's own units and directions."""
    params = {p["key"]: p for p in _op_params(oid)}
    k_local = _own_scale(obj) * _scene_unit()
    kw, shown, notes = {}, [], []
    for key, v in (values or {}).items():
        p = params.get(key)
        if p is None:
            notes.append(f"'{key}' isn't a setting of {oid}, so it was left out")
            continue
        try:
            val = _op_value(p, v, k_local, _scene_unit())
        except (TypeError, ValueError) as e:
            raise ToolError(f"'{p['name']}' can't take {v!r}: {e}")
        if p["macro"]:
            kw.setdefault(p["macro"], {})[p["id"]] = val
        else:
            kw[key] = val
        shown.append(f"{p['name'].lower()} {_op_show(p, v)}")
        if p["length"] and not p["world"] and _uneven(obj):
            notes.append(f"'{obj.name}' is scaled unevenly in the scene, so "
                         f"{p['name'].lower()} is only right on average")
    return kw, shown, notes


def _op_mesh_stats(o):
    import numpy as np
    me = o.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    nrm = np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("normal", nrm)
    w = np.arange(1, len(nrm) + 1)
    uv = 0.0
    if me.uv_layers.active is not None and len(me.loops):
        u = np.empty(len(me.loops) * 2)
        me.uv_layers.active.data.foreach_get("uv", u)
        # the same whichever order a face lists its corners in (flipping a face isn't a UV edit)
        uv = round(float(u.sum() + (u * u).sum() + (u[0::2] * u[1::2]).sum()), 4)

    def count(attr):
        try:
            return sum(1 for e in me.edges if getattr(e, attr))
        except AttributeError:
            return 0
    return {"points": len(me.vertices), "edges": len(me.edges), "faces": len(me.polygons),
            "shape": round(float(np.abs(co).sum()), 5),
            "normals": round(float((nrm * w).sum()), 4) if len(nrm) else 0.0,
            "uv": uv, "seams": count("use_seam"), "sharp": count("use_edge_sharp"),
            "smooth": sum(1 for f in me.polygons if f.use_smooth)}


def _op_changes(b, a):
    out = []
    for k, word in (("faces", "faces"), ("points", "points"), ("edges", "edges"),
                    ("seams", "seam edges"), ("sharp", "sharp edges"),
                    ("smooth", "smooth-shaded faces")):
        if b[k] != a[k]:
            out.append(f"{word} {b[k]:,} → {a[k]:,}")
    if b["points"] == a["points"] and abs(b["shape"] - a["shape"]) > 1e-4 * max(1, b["shape"]):
        out.append("the shape changed")
    if b["faces"] == a["faces"] and abs(b["normals"] - a["normals"]) > 1e-3:
        out.append("face directions (normals) changed")
    if abs(b["uv"] - a["uv"]) > 1e-3:
        out.append("UVs changed")
    return out


def _run_op_on(o, faces, oid, label, kw):
    """Main thread: run the operation on these faces of o (None = all of it) in edit mode.
    The mode, the active and selected objects, and the mesh's own selection (when the mesh
    still has the same points) are put back. Returns (Blender's answer, before, after)."""
    import bmesh
    vl = _view_layer()
    prev_active = vl.objects.active
    prev_sel = [x for x in vl.objects if x.select_get()]
    me = o.data
    sel = ([v.select for v in me.vertices], [e.select for e in me.edges],
           [f.select for f in me.polygons])
    before = _op_mesh_stats(o)
    op = _op_family(oid)
    _select_only(o)
    try:
        with _override(active=o, selected=[o]):
            bpy.ops.object.mode_set(mode='EDIT')
            try:
                bpy.ops.mesh.select_mode(type='FACE')
                bpy.ops.mesh.select_all(action='DESELECT' if faces is not None else 'SELECT')
                if faces is not None:
                    want = set(faces)
                    bm = bmesh.from_edit_mesh(me)
                    bm.faces.ensure_lookup_table()
                    for f in bm.faces:
                        if f.index in want:
                            f.select_set(True)
                    bm.select_flush_mode()
                    bmesh.update_edit_mesh(me)
                try:
                    ok = op.poll()
                except Exception:
                    ok = False
                if not ok:
                    raise ToolError(f"Blender says '{label}' can't run here"
                                    + (" (it needs Blender's window or an editor open)"
                                       if OP_TRIED.get(oid) == "W" else
                                       " (it needs something this part doesn't have)"))
                try:
                    res = op('EXEC_DEFAULT', **kw)
                except (RuntimeError, TypeError) as e:
                    msg = (str(e).strip().splitlines() or [type(e).__name__])[-1]
                    raise ToolError(f"Blender refused '{label}': {msg.replace('Error: ', '')}")
            finally:
                bpy.ops.object.mode_set(mode='OBJECT')
    finally:
        if len(me.vertices) == len(sel[0]) and len(me.edges) == len(sel[1]) and \
                len(me.polygons) == len(sel[2]):
            me.vertices.foreach_set("select", sel[0])
            me.edges.foreach_set("select", sel[1])
            me.polygons.foreach_set("select", sel[2])
            me.update()
        live = [x for x in prev_sel if _alive(x)]
        _select_only(*live, active=prev_active if prev_active is not None and
                     _alive(prev_active) else None)
    return res, before, _op_mesh_stats(o)


def _choose_operation(cfg, request, step, words, family, where, usage):
    """Shortlist Blender's operations by the step's words, then Jev chooses one.
    Returns (entry or None for 'none of these', confidence, [(label, p)], shortlist, catalogue)."""
    noun = "mesh" if family == "mesh" else "UV"
    cat = _call_on_main(_op_catalogue, family)
    short = _op_shortlist(cat, f"{words} {step}")
    if not short:
        return None, 1.0, [], short, cat
    keys = {f"o{i + 1}": e for i, e in enumerate(short)}
    crit = {k: f"{e['label']} ({e['id']}): {e['desc'] or 'no description'}"
            for k, e in keys.items()}
    crit["none"] = "None of these does what this step asks."
    ans = jev_ask(cfg, {"user_request": request, "this_step": step, "on": where},
                  {"which": {"type": "choice", "instructions":
                             f"Which ONE of Blender's own {noun} operations does exactly what "
                             f"this step asks ('{words}'), applied to {where}? Judge by what "
                             "each one does, as its description says.", "criteria": crit}},
                  usage)
    choice, conf, top = _choice_result(ans.get("which", {}))
    named = [((keys[k]["label"] if k in keys else "none of them"), v) for k, v in top]
    return keys.get(choice), conf, named, short, cat


def _prepare_operation(family):
    noun = "mesh" if family == "mesh" else "UV"

    def prepare(cfg, request, step, args, usage, report):
        words = (args.get("operation") or "").strip() or step
        obj = (args.get("object") or "").strip()
        part = (args.get("part") or "").strip()
        where = (f"the {part} of {obj}" if part else obj) or "the object"
        report(f"Jev: which of Blender's {noun} operations is '{words}'…")
        e, conf, named, short, cat = _choose_operation(cfg, request, step, words, family,
                                                       where, usage)
        if not short:
            raise _NoFit(f"no {noun} operation of Blender's has a name or description like "
                         f"'{words}'")
        if e is None:
            raise _NoFit(f"none of Blender's {noun} operations fits ({_fmt_top(named)})")
        if conf < cfg["reject"]:
            raise StepBlocked(f"Couldn't tell which of Blender's {noun} operations '{words}' "
                              f"is ({_fmt_top(named)}). Name it as Blender does.",
                              step_args=args)
        notes = [f"'{words}' = Blender's '{e['label']}' ({e['id']}), chosen from "
                 f"{len(short)} of its {len(cat)} {noun} operations (Jev {conf:.0%}); "
                 f"{OP_TRIED_WORDS.get(e['tried'], OP_TRIED_WORDS[''])}"]
        if conf < cfg["auto"]:
            notes.append(f"Jev unsure which operation is meant ({_fmt_top(named)})")
        params = _call_on_main(_op_params, e["id"])
        values = {}
        if params:
            report(f"Planner: the settings of '{e['label']}'…")
            user = (f"User request: {request}\nThis step: {step}\nWhat to do: {words}\n"
                    f"Operation: {e['label']} ({e['id']}): {e['desc']}\n"
                    "Its settings (key (name): what it does; kind; Blender's default):\n"
                    + "\n".join(_op_param_line(p) for p in params[:40]))
            try:
                raw = llm_json(cfg, OPVALUES_SYSTEM, user, _op_schema(params[:40]), usage)
            except ServiceError as ex:
                raise StepBlocked(f"The planner couldn't fill in the settings of "
                                  f"'{e['label']}' ({ex})", step_args=args)
            known = {p["key"]: p for p in params}
            for k, v in (raw or {}).items():
                p = known.get(k)
                if p is None:
                    continue
                try:
                    _op_value(p, v, 1.0, 1.0)   # the value is checked now, converted when run
                except (TypeError, ValueError) as ex:
                    notes.append(f"'{p['name']}' = {v!r} left out ({ex})")
                    continue
                values[k] = v
            if values:
                notes.append("settings: " + "; ".join(
                    f"{known[k]['name'].lower()} {_op_show(known[k], v)}"
                    for k, v in values.items()) + "; everything else as Blender's defaults")
            else:
                notes.append("settings: Blender's defaults (the step gives no values)")
        return dict(args, op=e["id"], values=json.dumps(values)), notes
    return prepare


def _run_operation(family, a):
    obj = a["object"]
    oid = (a.get("op") or "").strip()
    if not oid:
        raise ToolError("Plan this step again: which of Blender's operations it means is "
                        "decided while planning")
    if oid in OP_DENY:
        raise ToolError(f"'{oid}' isn't run by V12: {OP_DENY[oid]}")
    try:
        op = _op_family(oid)
        label = op.get_rna_type().name or oid
    except (AttributeError, KeyError):
        raise ToolError(f"This Blender has no operation '{oid}'")
    try:
        values = json.loads(a.get("values") or "{}")
    except ValueError:
        values = {}
    region = _region_for(obj, a)
    fmap = _region_face_map(obj, region)
    fmap = {o: f for o, f in fmap.items() if o.type == 'MESH'}
    if not fmap:
        raise ToolError(f"'{obj.name}' has no mesh for '{label}' to work on")
    note = ""
    if a.get("area") and a["area"] != "all":
        fmap, note = _area_faces(obj, fmap, a["area"])
    if len(fmap) > OP_MAX_MESHES:
        raise ToolError(f"'{obj.name}' is made of {len(fmap)} meshes; name the part")
    ensure_object_mode()
    done, notes_all, settings = [], [], ""
    for o, faces in fmap.items():
        if faces is not None and not len(faces):
            continue
        kw, shown, notes = _op_kwargs(oid, values, o)
        notes_all += [n for n in notes if n not in notes_all]
        res, b, af = _run_op_on(o, faces, oid, label, kw)
        if 'CANCELLED' in res:
            raise ToolError(f"Blender cancelled '{label}' on '{o.name}' (it found nothing it "
                            "could do there, or it needs something this part doesn't have)")
        n = "all of it" if faces is None else f"{len(faces):,} face{'s' * (len(faces) != 1)}"
        ch = "; ".join(_op_changes(b, af)) or "no change"
        done.append(ch if len(fmap) == 1 else f"'{o.name}' ({n}): {ch}")
        settings = "; ".join(shown)
    _view_layer().update()
    words = (a.get("part") or "").strip()
    where = f"the {words} of '{obj.name}'" if words and region else f"'{obj.name}'"
    head = f"Blender's '{label}' ({oid}) on {where}{note}" + \
        (f", with {settings}" if done and settings else "")
    if not done or all(d.endswith("no change") for d in done):
        return (head + f". Nothing changed: Blender's '{label}' found nothing to do there"
                + (f" ({'; '.join(notes_all)})" if notes_all else "")), obj
    return (head + ". " + " | ".join(done)
            + (f" ({'; '.join(notes_all)})" if notes_all else "")), obj


def _op_tool_params(noun, examples):
    return {
        "object": P_obj(f"the object whose {noun} to work on (for one part, name the whole "
                        "object here and the part below)"),
        "part": P_part("which part of the object, in the user's words (empty = the whole "
                       "object)"),
        "operation": P_str(f"what to do, in the user's words, with any size, count, angle "
                           f"or direction they give: {examples}"),
        "area": P_choice("which surfaces of that part (or object) this step means", AREAS,
                         "all", when=AREA_HINT),
        "op": P_internal("Blender's operation, chosen while planning"),
        "values": P_internal("its settings in metres and degrees, found while planning"),
    }


@tool("mesh_operation", "modeling", "edit_mesh",
      "Edit the mesh itself, on the whole object or one part of it, with ONE of Blender's own "
      "mesh operations, chosen from Blender's live list: extrude or pull out faces, inset, "
      "bevel edges into the mesh, bridge edge loops, fill holes, subdivide or triangulate, "
      "dissolve or delete, merge points by distance, flip or recalculate normals, mark seams "
      "or sharp edges, split, symmetrize, make a wireframe, smooth points. Changes the "
      "geometry for good, not with a modifier.",
      params=_op_tool_params("mesh", "'extrude 20 cm upward', 'inset by 1 cm', 'fill the "
                                     "holes', 'merge points closer than 1 mm', 'flip the "
                                     "normals'"),
      confirm=OP_CONFIRM, prepare=_prepare_operation("mesh"))
def t_mesh_operation(a, st):
    return _run_operation("mesh", a)


@tool("uv_operation", "texturing", "uv_edit",
      "Work on the UVs an object already has, on the whole object or one part of it, with ONE "
      "of Blender's own UV operations, chosen from Blender's live list: pack the islands, "
      "average their scale, align, weld, rotate or reset UVs, minimize stretch, or a "
      "projection that isn't one of the unwrap tool's methods.",
      params=_op_tool_params("UVs", "'pack the islands with a 1% margin', 'average the "
                                    "island scale', 'reset the UVs'"),
      confirm=OP_CONFIRM, prepare=_prepare_operation("uv"))
def t_uv_operation(a, st):
    return _run_operation("uv", a)


@tool("add_bone_chain", "rigging", "armature",
      "Create a new armature with a vertical chain of connected bones, fitted to a mesh's "
      "height if one is given.",
      params={
          "object": P_obj("mesh to fit the bones to (optional)", optional=True),
          "bones": P_int("number of bones in the chain", 3, 1, 64),
          "name": P_str("name for the new armature", "Armature"),
      }, creates=True)
def t_bone_chain(a, st):
    target, n = a["object"], a["bones"]
    if target is not None:
        lo, hi = _world_bbox(target)
        cx, cy, z0, height = (lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z, max(hi.z - lo.z, 0.01)
    else:
        cx, cy, z0, height = 0.0, 0.0, 0.0, 2.0
    name = a["name"].strip() or "Armature"
    arm = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, arm)
    _link(obj)
    _select_only(obj)
    with _override(active=obj, selected=[obj]):
        bpy.ops.object.mode_set(mode='EDIT')
        try:
            prev, step = None, height / n
            for i in range(n):
                b = arm.edit_bones.new(f"Bone.{i:03d}")
                b.head = (cx, cy, z0 + i * step)
                b.tail = (cx, cy, z0 + (i + 1) * step)
                if prev is not None:
                    b.parent = prev
                    b.use_connect = True
                prev = b
        finally:
            bpy.ops.object.mode_set(mode='OBJECT')
    obj.show_in_front = True
    return f"Armature '{obj.name}' with {n} bones", obj


@tool("bind_to_armature", "rigging", "skinning",
      "Parent a mesh to an armature with automatic weights so the bones deform it.",
      params={
          "object": P_obj("mesh to bind"),
          "armature": P_obj("armature object to bind to"),
      })
def t_bind(a, st):
    mesh, arm = a["object"], a["armature"]
    _require_mesh(mesh)
    if arm.type != 'ARMATURE':
        raise ToolError(f"'{arm.name}' is not an armature")
    _select_only(mesh, arm, active=arm)
    with _override(active=arm, selected=[mesh, arm]):
        bpy.ops.object.parent_set(type='ARMATURE_AUTO', keep_transform=True)
    if mesh.parent != arm:
        raise ToolError("Blender could not bind the mesh (check the console)")
    groups = len(mesh.vertex_groups)
    note = "" if groups else " — warning: no weights were created (bone heat failed)"
    return f"Bound '{mesh.name}' to '{arm.name}' ({groups} vertex groups){note}", mesh


# =============================================================================
# 7. Tools — ANIMATION
# =============================================================================

@tool("keyframe_transform", "animation", "keyframes",
      "Set an object's position, rotation or scale at a frame and record a keyframe.",
      params={
          "object": P_obj("object to animate"),
          "frame": P_int("frame number", 1, -100000, 100000),
          "channel": P_choice("which property is being animated", {
              "location": "Position / moving the object.",
              "rotation": "Rotation / turning or spinning the object.",
              "scale": "Size / growing or shrinking the object.",
          }, "location"),
          "value": P_vec("value at that frame: meters for location, degrees for rotation, "
                         "factors for scale", (0, 0, 0)),
      })
def t_keyframe(a, st):
    obj, ch, v = a["object"], a["channel"], a["value"]
    if ch == "location":          # a position in the scene, whatever the object hangs from
        _set_world_location(obj, v)
        path = "location"
    elif ch == "rotation":        # a turn in the scene's own axes
        obj.rotation_mode = 'XYZ'
        loc, _, sca = obj.matrix_world.decompose()
        q = Euler([math.radians(x) for x in v], 'XYZ').to_quaternion()
        obj.matrix_world = Matrix.LocRotScale(loc, q, sca)
        _view_layer().update()
        path = "rotation_euler"
    else:
        obj.scale = [max(1e-4, x) for x in v]
        path = "scale"
    obj.keyframe_insert(data_path=path, frame=a["frame"])
    return f"Keyframed {ch} of '{obj.name}' at frame {a['frame']}", obj


@tool("set_frame_range", "animation", "timeline",
      "Set the scene's start frame, end frame and frames per second.",
      params={
          "start": P_int("first frame", 1, 0, 1000000),
          "end": P_int("last frame", 250, 1, 1000000),
          "fps": P_int("frames per second (0 = keep current)", 0, 0, 240),
      })
def t_frame_range(a, st):
    sc = _scene()
    if a["end"] < a["start"]:
        raise ToolError("End frame is before start frame")
    sc.frame_start, sc.frame_end = a["start"], a["end"]
    if a["fps"]:
        sc.render.fps = a["fps"]
    return f"Frames {a['start']}-{a['end']} at {sc.render.fps} fps", None


# =============================================================================
# 8. Tools — SIMULATION
# =============================================================================

@tool("add_rigid_body", "simulation", "rigid_body",
      "Make an object a rigid body: active objects fall and collide, passive objects are "
      "static floors or obstacles for them.",
      params={
          "object": P_obj("object to make physical"),
          "body_type": P_choice("does the object move or stay still", {
              "active": "Moves: falls under gravity, gets knocked around.",
              "passive": "Stays still: floor, ground, wall, table that others hit.",
          }, "active"),
          "shape": P_choice("collision shape that best fits the object", {
              "convex_hull": "General solid objects; fast and stable. Good default.",
              "box": "Boxy objects: crates, bricks, books.",
              "sphere": "Balls and round objects that should roll.",
              "mesh": "Exact shape incl. holes and concave parts: floors, bowls. Slower.",
          }, "convex_hull"),
          "mass": P_num("mass in kg (active bodies only)", 1.0, 0.001, 100000.0),
      })
def t_rigid(a, st):
    obj = a["object"]
    _require_mesh(obj)
    sc = _scene()
    if sc.rigidbody_world is None:
        with _override():
            bpy.ops.rigidbody.world_add()
    rb_type = a["body_type"].upper()
    if obj.rigid_body is None:
        _select_only(obj)
        with _override(active=obj, selected=[obj]):
            bpy.ops.rigidbody.object_add(type=rb_type)
    rb = obj.rigid_body
    if rb is None:
        raise ToolError("Blender could not add a rigid body")
    rb.type = rb_type
    rb.collision_shape = a["shape"].upper()
    rb.mass = a["mass"]
    return f"Rigid body ({a['body_type']}, {a['shape']}) on '{obj.name}'", obj


_CLOTH = {
    "cotton": dict(mass=0.3, tension=15, compression=15, shear=15, bending=0.5),
    "silk": dict(mass=0.15, tension=5, compression=5, shear=5, bending=0.05),
    "denim": dict(mass=1.0, tension=40, compression=40, shear=40, bending=10),
    "leather": dict(mass=0.4, tension=80, compression=80, shear=80, bending=150),
    "rubber": dict(mass=3.0, tension=15, compression=15, shear=15, bending=25),
}


@tool("add_cloth", "simulation", "cloth",
      "Make a mesh simulate as cloth that drapes and folds.",
      params={
          "object": P_obj("mesh to turn into cloth"),
          "fabric": P_choice("which fabric behaviour fits best", {
              "cotton": "Everyday fabric: t-shirts, sheets, tablecloths, flags.",
              "silk": "Very light, flowing, thin fabric: silk, chiffon, curtains.",
              "denim": "Heavy stiff fabric: jeans, canvas, heavy drapes.",
              "leather": "Thick, stiff material that resists bending.",
              "rubber": "Stretchy, heavy, bouncy material.",
          }, "cotton"),
          "quality": P_int("simulation quality steps (higher = more accurate, slower)", 5, 1, 80),
      })
def t_cloth(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = next((x for x in obj.modifiers if x.type == 'CLOTH'), None)
    again = m is not None            # Blender allows one cloth per object
    if m is None:
        m = obj.modifiers.new("Cloth", 'CLOTH')
    s, p = m.settings, _CLOTH[a["fabric"]]
    s.quality = a["quality"]
    s.mass = p["mass"]
    s.tension_stiffness = p["tension"]
    s.compression_stiffness = p["compression"]
    s.shear_stiffness = p["shear"]
    s.bending_stiffness = p["bending"]
    msg = (f"'{obj.name}' was already cloth; its settings are now {a['fabric']}" if again
           else f"Cloth ({a['fabric']}) on '{obj.name}'")
    has_subdiv = any(md.type in ('SUBSURF', 'MULTIRES') for md in obj.modifiers)
    if len(obj.data.vertices) < 100 and not has_subdiv:
        msg += " — tip: subdivide it first, cloth needs many vertices to fold"
    return msg, obj


@tool("add_collision", "simulation", "collision",
      "Make an object a collision obstacle for cloth and particles.",
      params={"object": P_obj("object that cloth should collide with")})
def t_collision(a, st):
    obj = a["object"]
    _require_mesh(obj)
    if not any(m.type == 'COLLISION' for m in obj.modifiers):
        obj.modifiers.new("Collision", 'COLLISION')
    return f"Collision on '{obj.name}'", obj


def _fluid_modifier(obj):
    """The object's fluid modifier, made if it has none (Blender allows one per object; 0.20
    crashed when a fluid step ran twice)."""
    m = next((x for x in obj.modifiers if x.type == 'FLUID'), None)
    return m if m is not None else obj.modifiers.new("Fluid", 'FLUID')


def _fluid_domains():
    return [o for o in _scene().objects
            if any(m.type == 'FLUID' and m.fluid_type == 'DOMAIN' for m in o.modifiers)]


@tool("fluid_domain", "simulation", "fluid",
      "Make an object (usually a big box) the container domain where a liquid or smoke "
      "simulation happens.",
      params={
          "object": P_obj("object that becomes the domain (usually a large box)"),
          "domain_type": P_choice("what the domain simulates", {
              "liquid": "Water, juice, honey, splashes, pouring.",
              "gas": "Smoke, fire, steam, mist.",
          }, "liquid"),
          "resolution": P_int("resolution divisions (32 preview, 64 default, 128+ final)",
                              64, 16, 512),
      })
def t_fluid_domain(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = _fluid_modifier(obj)
    m.fluid_type = 'DOMAIN'
    ds = m.domain_settings
    ds.domain_type = 'LIQUID' if a["domain_type"] == "liquid" else 'GAS'
    ds.resolution_max = a["resolution"]
    if a["domain_type"] == "liquid":
        ds.use_mesh = True
    obj.display_type = 'WIRE'
    return (f"Fluid domain ({a['domain_type']}, res {a['resolution']}) on '{obj.name}'. "
            "Bake it from Physics properties when ready."), obj


@tool("fluid_flow", "simulation", "fluid",
      "Make an object a fluid source that emits liquid, smoke or fire inside a domain "
      "(or a drain that removes it).",
      params={
          "object": P_obj("object that emits the fluid"),
          "flow_type": P_choice("what it emits", {
              "liquid": "Liquid: water, paint, juice.",
              "smoke": "Smoke only.",
              "fire": "Fire only.",
              "smoke_and_fire": "Both smoke and fire.",
          }, "liquid"),
          "behavior": P_choice("how it emits", {
              "inflow": "Keeps emitting every frame: tap, hose, fountain, chimney.",
              "geometry": "Its volume turns into fluid once at the start: a blob or "
                          "falling block of water.",
              "outflow": "Removes fluid: a drain or sink hole.",
          }, "inflow"),
      })
def t_fluid_flow(a, st):
    obj = a["object"]
    _require_mesh(obj)
    domains = _fluid_domains()
    if not domains:
        raise ToolError("No fluid domain in the scene yet — make a domain first "
                        "(e.g. 'make the big box a liquid domain')")
    m = _fluid_modifier(obj)
    m.fluid_type = 'FLOW'
    fs = m.flow_settings
    fs.flow_type = {"liquid": 'LIQUID', "smoke": 'SMOKE', "fire": 'FIRE',
                    "smoke_and_fire": 'BOTH'}[a["flow_type"]]
    fs.flow_behavior = a["behavior"].upper()
    fs.flow_source = 'MESH'
    lo, hi = _world_bbox(obj)
    inside = any(all(dlo[i] <= lo[i] and hi[i] <= dhi[i] for i in range(3))
                 for dlo, dhi in (_world_bbox(d) for d in domains))
    msg = f"Fluid {a['behavior']} ({a['flow_type']}) on '{obj.name}'"
    if not inside:
        msg += " — warning: it isn't fully inside a domain, so it may emit nothing"
    return msg, obj


@tool("fluid_effector", "simulation", "fluid",
      "Make an object an obstacle that fluid flows around (or a guide that pushes it).",
      params={
          "object": P_obj("obstacle object"),
          "effector": P_choice("effector kind", {
              "collision": "A solid obstacle the fluid hits and flows around.",
              "guide": "Invisibly pushes/steers the fluid with its motion.",
          }, "collision"),
      })
def t_fluid_effector(a, st):
    obj = a["object"]
    _require_mesh(obj)
    m = _fluid_modifier(obj)
    m.fluid_type = 'EFFECTOR'
    m.effector_settings.effector_type = a["effector"].upper()
    return f"Fluid {a['effector']} effector on '{obj.name}'", obj


# =============================================================================
# 9. Tools — RENDERING
# =============================================================================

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


def _dir_vector(azimuth_deg, elevation_deg):
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    return Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))


def _side_name(azimuth_deg):
    a = (azimuth_deg + 180) % 360 - 180
    return min(_AZIMUTH, key=lambda k: 999 if k == "above" else
               abs((_AZIMUTH[k] - a + 180) % 360 - 180)).replace("_", "-")


def _bounding_sphere(obj):
    lo, hi = _hierarchy_bbox(obj)
    return (lo + hi) / 2, max((hi - lo).length / 2, 0.05)


def _place_and_aim(obj, position, look_at):
    """Put obj at position looking at look_at (exact, no constraint)."""
    for con in [c for c in obj.constraints if c.type in ('TRACK_TO', 'DAMPED_TRACK',
                                                          'LOCKED_TRACK')]:
        obj.constraints.remove(con)
    direction = Vector(look_at) - Vector(position)
    if direction.length < 1e-6:
        direction = Vector((0, 1, 0))
    rot = direction.to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    scale = Matrix.Diagonal(Vector(obj.matrix_world.to_scale()).to_4d())
    obj.matrix_world = Matrix.Translation(position) @ rot @ scale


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


# =============================================================================
# 10. Tools — SCENE
# =============================================================================

@tool("delete_object", "scene", "delete",
      "Permanently remove an object from the scene.",
      params={"object": P_obj("object to delete")},
      destructive="delete or remove an object from the scene")
def t_delete(a, st):
    obj = a["object"]
    name = obj.name
    bpy.data.objects.remove(obj, do_unlink=True)
    return f"Deleted '{name}'", None


@tool("export_gltf", "scene", "export",
      "Export the scene, or one object, to a .glb file for game engines and the web.",
      params={
          "filepath": P_str("output file ('//' = next to the .blend file)", "//export.glb"),
          "object": P_obj("export only this object (optional; empty = whole scene)",
                          optional=True),
      }, confirm="Writes a file to disk")
def t_export(a, st):
    path = a["filepath"].strip() or "//export.glb"
    _require_saved_for_relative(path)
    if not path.lower().endswith(".glb"):
        path += ".glb"
    only = a["object"]
    if only is not None:
        _select_only(only)
    with _override(active=only, selected=[only] if only else None):
        bpy.ops.export_scene.gltf(filepath=bpy.path.abspath(path), export_format='GLB',
                                  use_selection=only is not None)
    return f"Exported {'object ' + repr(only.name) if only else 'scene'} to {path}", only


# =============================================================================
# 10b. Tools — WHOLE OBJECTS FROM PARTS
# =============================================================================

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


# =============================================================================
# 10c. Tools — LIBRARY MODELS and VEHICLE RIGS
# =============================================================================

CREDITS_NAME = "V12 Credits"


def _move_to_collection(obj, coll):
    for c in list(obj.users_collection):
        if c != coll:
            c.objects.unlink(obj)
    if coll not in obj.users_collection:
        coll.objects.link(obj)


def _split_base_pieces(geo):
    """Separate 'ground/display' pieces bundled with a model (a floor, plinth or cloth that is
    wider than everything else and sits under it) from the model itself."""
    if len(geo) < 2:
        return list(geo), []
    boxes = {o: _world_bbox(o) for o in geo}
    bases, rest = [], list(geo)
    for o in sorted(geo, key=lambda x: -((boxes[x][1] - boxes[x][0]).x *
                                         (boxes[x][1] - boxes[x][0]).y))[:2]:
        others = [x for x in rest if x is not o]
        if not others:
            break
        lo = Vector((min(boxes[x][0].x for x in others), min(boxes[x][0].y for x in others),
                     min(boxes[x][0].z for x in others)))
        hi = Vector((max(boxes[x][1].x for x in others), max(boxes[x][1].y for x in others),
                     max(boxes[x][1].z for x in others)))
        ob = boxes[o][1] - boxes[o][0]
        # wider than everything else AND entirely underneath it (a floor, plinth or cloth),
        # not a body that merely starts lower than the windows sitting on it
        if ob.x >= 1.15 * (hi.x - lo.x) and ob.y >= 1.15 * (hi.y - lo.y) and \
                boxes[o][1].z <= lo.z + 0.25 * (hi.z - lo.z):
            bases.append(o)
            rest = others
    return rest, bases


def _group_box(objs):
    boxes = [_world_bbox(o) for o in objs]
    return (Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes),
                    min(b[0].z for b in boxes))),
            Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes),
                    max(b[1].z for b in boxes))))


def _add_credit(line):
    txt = bpy.data.texts.get(CREDITS_NAME) or bpy.data.texts.new(CREDITS_NAME)
    if line not in txt.as_string():
        if not txt.as_string():
            txt.write("Credits for library models used in this file (written by V12 "
                      "Assistant). Keep these with any work that uses the models.\n\n")
        txt.write(line + "\n")


@tool("import_asset", "assets", "library",
      "Find a free ready-made model in an online library (Poly Haven, Icosa Gallery, Poly "
      "Pizza, Sketchfab) "
      "that matches "
      "a description, then import it scaled to real size and standing on the ground. Its "
      "author and license are recorded in the file.",
      params={
          "query": P_str("what to search for, in a few words (e.g. 'red sports car')"),
          "name": P_str("name for the imported model in the scene"),
          "size": P_num("real-world size of its LONGEST side in meters (0 = keep the file's "
                        "size)", 0.0, 0.0, 1000.0),
          "location": P_vec("where its bottom center goes [x, y, z] in meters", (0, 0, 0)),
          "asset": P_internal("the library model chosen while planning"),
          "candidates": P_internal("every model found, for the thumbnail picker"),
      }, creates=True,
      confirm="Downloads a model from the internet — check its license before you run it")
def t_import_asset(a, st):
    cfg = cfg_from_prefs()
    try:
        asset = json.loads(a["asset"])
        asset["title"]
    except (ValueError, KeyError, TypeError):
        raise ToolError("No library model was chosen for this step; plan it again")
    main = asset_ready(cfg, asset)
    if not main:
        raise ToolError(f"'{asset['title']}' isn't downloaded yet; press Run again")
    ensure_object_mode()
    before = set(bpy.data.objects)
    try:
        with _override():
            bpy.ops.import_scene.gltf(filepath=main)
    except RuntimeError as e:
        raise ToolError(f"Blender couldn't import '{asset['title']}': {e}")
    new = [o for o in bpy.data.objects if o not in before]
    dropped = 0
    if not cfg.get("keep_imported_cameras"):
        for o in [o for o in new if o.type in ('CAMERA', 'LIGHT')]:
            bpy.data.objects.remove(o, do_unlink=True)
            dropped += 1
        new = [o for o in new if _alive(o)]
    geo = [o for o in new if o.type in _GEOMETRY_TYPES]
    if not geo:
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
        raise ToolError(f"'{asset['title']}' contained no geometry")
    name = a["name"].strip() or asset["title"]
    coll = bpy.data.collections.new(name)
    _collection().children.link(coll)
    root = bpy.data.objects.new(name, None)
    root.empty_display_type = 'PLAIN_AXES'
    coll.objects.link(root)
    _view_layer().update()
    for o in new:
        _move_to_collection(o, coll)
        if o.parent is None or o.parent not in new:
            mw = o.matrix_world.copy()
            o.parent = root
            o.matrix_world = mw
    _view_layer().update()
    for m in {sl.material for o in geo for sl in getattr(o, "material_slots", []) if sl.material}:
        _show_textures_in_solid_view(m)
    subject, bases = _split_base_pieces(geo)
    for b in bases:
        b["v12_base_piece"] = True  # left out of size, placement and framing measurements
    lo, hi = _group_box(subject)
    longest = max(hi - lo)
    if a["size"] > 0 and longest > 1e-9:
        f = a["size"] / longest
        root.scale = (f, f, f)
        _view_layer().update()
        lo, hi = _group_box(subject)
    target = Vector(a["location"])
    root.location += target - Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
    _view_layer().update()
    lo, hi = _group_box(subject)
    meta = {k: asset.get(k) for k in _ASSET_KEYS}
    root["v12_asset"] = json.dumps(meta)
    credit = (f"{name}: \"{asset['title']}\" by {asset['author']}, from "
              f"{asset['source_label']} ({asset.get('page', '')}), license "
              f"{asset.get('license_label', asset.get('license'))} "
              f"{asset.get('license_url', '')}. Imported and resized with V12 Assistant.")
    if asset["source"] == "sketchfab":
        credit += " Model provided by Sketchfab."
    elif asset["source"] == "polypizza":
        credit += " Via poly.pizza."
    elif asset["source"] == "icosa":
        credit += " Via icosa.gallery."
    _add_credit(credit)
    if cfg.get("mark_as_asset", True):
        try:
            coll.asset_mark()
            ad = coll.asset_data
            ad.description = f"\"{asset['title']}\" by {asset['author']} ({asset['source_label']})"
            ad.author = str(asset["author"])[:60]
            ad.license = str(asset.get("license_label", ""))[:60]
            ad.copyright = str(asset.get("page", ""))[:60]
            for t in (asset.get("tags") or [])[:6]:
                ad.tags.new(str(t)[:60], skip_if_exists=True)
        except Exception:
            traceback.print_exc()
    faces = sum(len(o.data.polygons) for o in geo if o.type == 'MESH' and _alive(o))
    size = hi - lo
    notes = []
    if dropped:
        notes.append(f"left out {dropped} camera(s)/light(s) that came with it")
    if bases:
        notes.append("kept " + ", ".join(f"'{b.name}'" for b in bases) +
                     ", which looks like a ground or display piece; delete it if unwanted")
    msg = (f"Imported \"{asset['title']}\" by {asset['author']} ({asset['source_label']}, "
           f"{asset.get('license_label', '')}) as '{root.name}': {size.x:.2f} x {size.y:.2f} x "
           f"{size.z:.2f} m, {faces:,} faces")
    if notes:
        msg += "; " + "; ".join(notes)
    return msg, root


# --- vehicle rig ------------------------------------------------------------------------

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


# =============================================================================
# 10d. Tools — VEHICLE ANIMATION (works on rigs made by rig_vehicle)
# =============================================================================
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


def _vehicle_rig(obj):
    """The rig_vehicle armature for obj (the rig itself, the vehicle, or one of its parts)."""
    if obj.type == 'ARMATURE' and obj.get("v12_rig"):
        return obj
    for o in [obj, *_parents(obj)]:
        if o.type == 'ARMATURE' and o.get("v12_rig"):
            return o
    for a in bpy.data.objects:
        if a.type == 'ARMATURE' and a.get("v12_rig"):
            try:
                if json.loads(a["v12_rig"]).get("vehicle", "").lower() == obj.name.lower():
                    return a
            except ValueError:
                pass
    raise ToolError(f"'{obj.name}' has no vehicle rig yet; rig it as a vehicle first")


def _parents(o):
    out = []
    while o.parent is not None and o.parent not in out:
        o = o.parent
        out.append(o)
    return out


def _rig_info(arm):
    info = json.loads(arm["v12_rig"])
    f = info.get("front", "-Y")
    fwd = Vector((0, 0, 0))
    fwd["XY".index(f[1])] = -1.0 if f[0] == "-" else 1.0
    return info, fwd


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


# =============================================================================
# 11. Networking (background thread only — never touches bpy)
# =============================================================================

class ServiceError(Exception):
    """A user-readable problem talking to Ollama or Jev; aborts the whole plan."""

    def __init__(self, msg="", code=None):
        super().__init__(msg)
        self.code = code


class _HTTPFail(Exception):
    def __init__(self, code, detail):
        super().__init__(f"HTTP {code}: {detail}")
        self.code, self.detail = code, detail


class _ConnFail(Exception):
    pass


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _http_json(method, url, body=None, headers=None, timeout=30):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": ASSET_UA, **(headers or {})})
    ctx = _ssl_context() if url.lower().startswith("https") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise _HTTPFail(e.code, e.read().decode("utf-8", "replace")[:600])
    except urllib.error.URLError as e:
        raise _ConnFail(str(e.reason))
    except (socket.timeout, TimeoutError):
        raise _ConnFail("timed out")


OLLAMA_CTX_MAX = 65536


_NO_THINK_SWITCH = set()  # local models that refuse the think on/off switch

# Local planners worth running, strongest first. Tags and download sizes as listed on
# ollama.com (Nov 2026); 'need' = GB of graphics memory to hold the model plus a 16k-token
# context and a little for Blender's own viewport. Every one of them can see images.
LOCAL_LADDER = [
    {"tag": "qwen3.8:27b", "gb": 18, "need": 22,
     "note": "the strongest local planner; can think"},
    {"tag": "gemma4:26b", "gb": 18, "need": 21,
     "note": "mixture-of-experts (about 4B active), so quick for its size"},
    {"tag": "gemma4:12b", "gb": 7.7, "need": 11,
     "note": "the usual pick for 12-16 GB cards"},
    {"tag": "qwen3.5:9b", "gb": 6.6, "need": 8.5, "note": "can think"},
    {"tag": "qwen3.5:4b", "gb": 3.4, "need": 5, "note": "for 6-8 GB cards; can think"},
]


def _gpu_memory():
    """The graphics memory the local model can use: {'name', 'gb'} for the biggest NVIDIA card
    (via nvidia-smi) or a share of a Mac's unified memory; None if it can't be read."""
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW: no console flash
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=6, creationflags=flags).stdout
        best = None
        for line in out.splitlines():
            name, _, mb = line.rpartition(",")
            if name.strip() and mb.strip().replace(".", "", 1).isdigit():
                gb = float(mb) / 1024
                if best is None or gb > best["gb"]:
                    best = {"name": name.strip(), "gb": gb}
        if best:
            return best
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        try:
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                       text=True, timeout=6).stdout.strip()) / 2 ** 30
            return {"name": f"Apple unified memory ({total:.0f} GB)", "gb": total * 0.65}
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _recommend_local(gb):
    """The strongest ladder model that fits this much graphics memory."""
    for m in LOCAL_LADDER:
        if m["need"] <= gb + 0.3:
            return m
    return LOCAL_LADDER[-1]


def _ladder_text():
    return "; ".join(f"{m['need']:g}+ GB: {m['tag']}" for m in LOCAL_LADDER)


class _Stalled(Exception):
    """The local model produced nothing for too long ('first' token or mid-answer 'idle')."""

    def __init__(self, phase, seconds):
        super().__init__(f"{phase} {seconds}")
        self.phase, self.seconds = phase, seconds


class _ThinkLimit(Exception):
    """The model was still thinking when the thinking limit ran out."""

    def __init__(self, tokens, seconds):
        super().__init__(f"thinking {seconds:.0f} s")
        self.tokens, self.seconds = tokens, seconds


_TLS = threading.local()  # per-job hooks: .note(text) shows live progress under the status


def _note(text):
    fn = getattr(_TLS, "note", None)
    if fn:
        try:
            fn(text)
        except Exception:
            pass


def _ollama_stream(url, body, idle, think_limit=0, label="The model", first=None):
    """POST to Ollama and read its answer as it is written (one JSON object per line).

    Reading the stream is what makes slow models usable: the timeout only fires when nothing
    arrives for `idle` seconds (the first token gets longer — the model may be loading), the
    status line shows the thinking as it happens, and thinking that runs past `think_limit`
    seconds can be cut off by closing the connection (Ollama stops generating when the
    client goes away). Returns Ollama's final object, with the whole message put together."""
    u = urllib.parse.urlsplit(url)
    secure = u.scheme.lower() == "https"
    first = first or max(idle, 600)
    try:
        if secure:
            conn = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=15,
                                               context=_ssl_context())
        else:
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=15)
        conn.request("POST", u.path or "/", json.dumps(dict(body, stream=True)).encode("utf-8"),
                     {"Content-Type": "application/json", "User-Agent": ASSET_UA})
    except (OSError, http.client.HTTPException) as e:
        raise _ConnFail(str(e) or type(e).__name__)
    try:
        conn.sock.settimeout(first)
        try:
            resp = conn.getresponse()
        except (socket.timeout, TimeoutError):
            raise _Stalled("first", first)
        except (OSError, http.client.HTTPException) as e:
            raise _ConnFail(str(e) or type(e).__name__)
        if resp.status >= 400:
            raise _HTTPFail(resp.status, resp.read().decode("utf-8", "replace")[:600])
        conn.sock.settimeout(idle)
        content, thinking, final = [], [], {}
        t0, t_note = time.time(), 0.0  # the first piece of text is announced straight away
        while True:
            try:
                line = resp.readline()
            except (socket.timeout, TimeoutError):
                raise _Stalled("idle", idle)
            except (OSError, http.client.HTTPException) as e:
                raise _ConnFail(str(e) or type(e).__name__)
            if not line:
                break
            try:
                part = json.loads(line)
            except ValueError:
                continue
            if part.get("error"):
                raise _HTTPFail(500, str(part["error"])[:600])
            m = part.get("message") or {}
            if m.get("thinking"):
                thinking.append(m["thinking"])
            if m.get("content"):
                content.append(m["content"])
            now = time.time()
            if now - t_note >= 1.0:
                t_note = now
                _note(f"{label} is " + (f"writing its answer ({len(content)} tokens)"
                                         if content else
                                         f"thinking ({now - t0:.0f} s, {len(thinking)} tokens)"))
            if thinking and not content and think_limit and now - t0 > think_limit:
                raise _ThinkLimit(len(thinking), now - t0)
            if part.get("done"):
                final = part
                break
        final = dict(final)
        final["message"] = {"role": "assistant", "content": "".join(content),
                            "thinking": "".join(thinking)}
        final.setdefault("eval_count", len(content) + len(thinking))
        final.setdefault("eval_duration", int((time.time() - t0) * 1e9))
        return final
    finally:
        _note("")
        conn.close()


def _runner_crashed(detail):
    """Ollama says its model process died, for a reason a fresh process might not hit again."""
    d = (detail or "").lower()
    return ("process has terminated" in d or "runner process" in d) and \
        "ecc" not in d and "out of memory" not in d


def _gpu_fault(detail, model):
    """A plain explanation when Ollama's error comes from the graphics card or its driver
    rather than from the request; '' if it's some other error."""
    d = (detail or "").lower()
    if "cuda" not in d and "process has terminated" not in d and "out of memory" not in d \
            and "vulkan" not in d and "metal" not in d:
        return ""
    raw = " ".join((detail or "").split())[:160]
    if "out of memory" in d:
        return (f"'{model}' doesn't fit in this computer's graphics memory right now (the "
                "card ran out of memory while loading or running it). Close other programs "
                "that use the GPU, lower 'Context window' in the add-on preferences, or use a "
                f"smaller model — Test connections names one that fits. [{raw}]")
    if "ecc" in d:
        return (f"The graphics card reported a memory fault while running '{model}', and "
                "Ollama's model process crashed (CUDA: uncorrectable ECC error). This comes "
                "from the card or its driver, not from your request or from V12. What to do: "
                "1) restart the computer — this error normally stays until the card is "
                "reset; 2) if it comes back, remove any GPU overclock or undervolt, check the "
                "card isn't overheating, and update the NVIDIA driver; 3) try a smaller model "
                "(set Local model to qwen3.5:9b): if that runs and the big one doesn't, the "
                "card's memory is the likely cause, and a memory test of the card (e.g. "
                f"OCCT's VRAM test) will confirm it. [{raw}]")
    return (f"Ollama's model process crashed while running '{model}', twice in a row. This "
            "comes from Ollama, the graphics driver or the card, not from your request. "
            "Restart Ollama (or the computer), update Ollama and the graphics driver, and if "
            f"it keeps happening try a smaller model. [{raw}]")


def ollama_json(cfg, system, user, schema, images=None, usage=None, hard=False):
    """One structured-output call to the local model. Returns parsed JSON.
    images: list of base64 PNG strings (no data: prefix), for vision models.

    The context window is set explicitly: Ollama's default is small (often 4096 tokens), and
    when a prompt doesn't fit it silently cuts off the START of the prompt (the instructions)
    or stops the answer midway. Both are detected from Ollama's own counts and retried once
    with a bigger window.

    hard=True marks the calls that need real reasoning (splitting the request into steps,
    planning fixes, building an object from parts): with Thinking on 'Planning and fixes' the
    model thinks first on those, and answers straight away on the small ones."""
    url = cfg["ollama_url"] + "/api/chat"
    msg = {"role": "user", "content": user}
    if images:
        msg["images"] = list(images)
    ctx = int(cfg.get("ollama_ctx") or 16384)
    body = {
        "model": cfg["ollama_model"],
        "messages": [{"role": "system", "content": system}, msg],
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": ctx},
        "keep_alive": cfg["keep_alive"],
    }
    mode = cfg.get("local_think", "HARD")
    think = mode == "ALL" or (mode == "HARD" and hard)
    if cfg["ollama_model"] not in _NO_THINK_SWITCH:
        body["think"] = think
    if usage is not None and think:
        usage["llm_thought"] = usage.get("llm_thought", 0) + 1

    model = cfg["ollama_model"]
    timeout = cfg["llm_timeout"]

    def post():
        if cfg.get("ollama_stream"):
            return _ollama_stream(url, body, timeout,
                                  int(cfg.get("think_limit") or 0) if body.get("think") else 0,
                                  label=model)
        return _http_json("POST", url, body, timeout=timeout)

    def call():
        try:
            try:
                return post()
            except _HTTPFail as e:
                if e.code == 400 and "think" in e.detail.lower() and "think" in body:
                    body.pop("think")  # model doesn't support the think switch
                    _NO_THINK_SWITCH.add(model)
                    return post()
                if e.code == 500 and _runner_crashed(e.detail):
                    # Ollama's model process died. It starts a fresh one on the next request,
                    # so one more try often works — except after a GPU memory fault, which
                    # stays until the card is reset (see _gpu_fault).
                    _note(f"{model} crashed inside Ollama; trying once more")
                    time.sleep(1.0)
                    return post()
                if images and e.code in (400, 500) and e.code != 404 and "images" in msg:
                    msg.pop("images", None)  # model can't take images: continue text-only
                    return post()
                raise
            except _ThinkLimit as e:
                # Still thinking when the limit ran out: ask again for the answer itself.
                body["think"] = False
                if usage is not None:
                    usage["llm_out_tokens"] = usage.get("llm_out_tokens", 0) + e.tokens
                    usage["llm_gen_s"] = usage.get("llm_gen_s", 0.0) + e.seconds
                    usage["llm_fallbacks"] = sorted(set(usage.get("llm_fallbacks", [])) |
                                                    {"thinking cut short"})
                return post()
        except _HTTPFail as e:
            if e.code == 404:
                raise ServiceError(f"Ollama doesn't have the model '{model}'. "
                                   f"In PowerShell run:  ollama pull {model}")
            fault = _gpu_fault(e.detail, model)
            if fault:
                raise ServiceError(fault)
            raise ServiceError(f"Ollama error {e.code}: {e.detail}")
        except _Stalled as e:
            slow = ("Test connections shows how much of the model is on the GPU; if part of it "
                    "is on the CPU, a smaller model or a smaller context window will be much "
                    "faster.")
            if e.phase == "first":
                raise ServiceError(f"'{model}' didn't start answering within {e.seconds} s. "
                                   f"It may not fit this computer's memory. {slow}")
            raise ServiceError(f"'{model}' stopped producing text for {e.seconds} s in the "
                               f"middle of an answer. {slow}")
        except _ThinkLimit:
            raise ServiceError(f"'{model}' kept thinking past the thinking limit twice. Set "
                               "Thinking to 'Off' for this model.")
        except _ConnFail as e:
            if str(e) == "timed out":  # only without streaming: the whole answer has a deadline
                raise ServiceError(
                    f"'{model}' was still working when the planner timeout ({timeout} s) ran "
                    "out — Ollama is running, the model is just slow here. Turn on 'Stream "
                    "answers' in the add-on preferences (then only a stalled model times "
                    "out), or raise 'Planner timeout'.")
            raise ServiceError(f"Can't reach Ollama at {cfg['ollama_url']} ({e}). "
                               "Is Ollama running? Start it from the Start menu.")

    retried_ctx = False
    for attempt in range(3):
        r = call()
        n_in, n_out = int(r.get("prompt_eval_count") or 0), int(r.get("eval_count") or 0)
        stopped = r.get("done_reason") or ""
        content = (r.get("message") or {}).get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`").split("\n", 1)[-1]
        if usage is not None:
            usage["llm_prompt_max"] = max(usage.get("llm_prompt_max", 0), n_in)
            usage["llm_ctx"] = body["options"]["num_ctx"]
            usage["llm_out_tokens"] = usage.get("llm_out_tokens", 0) + n_out
            usage["llm_gen_s"] = usage.get("llm_gen_s", 0.0) + \
                float(r.get("eval_duration") or 0) / 1e9
            usage["llm_load_s"] = usage.get("llm_load_s", 0.0) + \
                float(r.get("load_duration") or 0) / 1e9
        cut_input = n_in >= body["options"]["num_ctx"] - 8
        cut_output = stopped == "length"
        try:
            data = json.loads(content)
        except ValueError:
            data = None
        if data is not None and not cut_input:
            return data
        if (cut_input or cut_output) and not retried_ctx and \
                body["options"]["num_ctx"] < OLLAMA_CTX_MAX:
            body["options"]["num_ctx"] = min(OLLAMA_CTX_MAX, body["options"]["num_ctx"] * 2)
            retried_ctx = True
            continue  # one retry with twice the room (Ollama reloads the model for this)
        if data is None and not (cut_input or cut_output) and body.get("think"):
            body["think"] = False  # thought, then answered in prose: ask again without thinking
            if usage is not None:
                usage["llm_fallbacks"] = sorted(set(usage.get("llm_fallbacks", [])) |
                                                {"no thinking"})
            continue
        if cut_input or cut_output:
            raise ServiceError(
                f"The local model ran out of room: its context window "
                f"({body['options']['num_ctx']:,} tokens) filled up with a {n_in:,}-token prompt "
                f"and {n_out:,} tokens of answer, so "
                + ("the start of V12's instructions was cut off" if cut_input else
                   "its answer was cut off midway") +
                ". Raise 'Context window' in the add-on preferences (if your GPU has room)"
                + (", or set Thinking to 'Off' — the thinking used up the room"
                   if body.get("think") else "") + ".")
        raise ServiceError(f"The local model returned something that isn't JSON "
                           f"({n_out} tokens, stopped: {stopped or 'unknown'}): {content[:200]}")


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# Cloud planner presets: (OpenRouter model id, label, tooltip, $ per million tokens in / out).
# Prices are the list prices when this version was written; Test connections reads the live
# ones from OpenRouter, and every run logs what it actually cost.
PLANNER_PRESETS = {
    "SONNET": ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5 (recommended)",
               "Strongest plans and fixes for the price; sees the check views. Roughly 5-10 US "
               "cents per request ($2 / $10 per million tokens)", 2.0, 10.0),
    "HAIKU": ("anthropic/claude-haiku-5.5", "Claude Haiku 5.5 (budget)",
              "Much stronger than a small local model, for well under a cent per request; sees "
              "the check views ($0.10 / $0.50 per million tokens)", 0.10, 0.50),
    "GEMINI_FLASH": ("google/gemini-3.8-flash", "Gemini 3.8 Flash",
                     "Fast, sees the check views. Roughly 2-4 cents per request ($0.75 / $3.75 "
                     "per million tokens)", 0.75, 3.75),
    "OPUS": ("anthropic/claude-opus-5.5", "Claude Opus 5.5 (maximum)",
             "Most careful planner, for hard multi-part requests. Roughly 10-20 cents per "
             "request ($4 / $20 per million tokens)", 4.0, 20.0),
    "CUSTOM": ("", "Other OpenRouter model…",
               "Type any OpenRouter model id below. It must support structured outputs; Test "
               "connections checks this", 0.0, 0.0),
}
DEFAULT_CLOUD_PLANNER = PLANNER_PRESETS["SONNET"][0]

# A typical request: the split into steps, arguments for ~3 steps, the checks and one fix
# plan with 4 views. Used only for the estimate shown by Test connections.
TYPICAL_TOKENS_IN, TYPICAL_TOKENS_OUT = 20_000, 3_000
THINKING_TOKENS = {"OFF": 0, "LOW": 2_000, "MEDIUM": 6_000, "HIGH": 15_000}
_MAX_TOKENS = {"OFF": 8_192, "LOW": 12_000, "MEDIUM": 20_000, "HIGH": 32_000}

# Schema keywords that some providers refuse in strict structured-output mode (Anthropic
# rejects length and range limits, for example). They're dropped for cloud models: every
# answer is validated and clamped by V12's own code afterwards anyway (coerce_args, slicing).
_UNPORTABLE = {"maxItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
               "minLength", "maxLength", "pattern", "format", "multipleOf", "minProperties",
               "maxProperties", "uniqueItems"}


def _portable_schema(schema):
    """A strict-mode schema every major provider accepts: objects closed and fully required,
    no length/range keywords, minItems only as 0 or 1."""
    if isinstance(schema, list):
        return [_portable_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k in _UNPORTABLE:
            continue
        if k == "minItems":
            out[k] = min(v, 1) if isinstance(v, int) else v
        elif k == "properties" and isinstance(v, dict):
            out[k] = {name: _portable_schema(sub) for name, sub in v.items()}
        elif k in ("enum", "required", "description", "type", "const"):
            out[k] = v
        else:
            out[k] = _portable_schema(v)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        out.setdefault("properties", {})
        out["required"] = list(out["properties"])
    return out


_strict_schema = _portable_schema  # older name, kept for tests and callers


def _extract_json(text):
    """The JSON object in a model's answer, even if it's wrapped in a code fence or a sentence
    (only happens in the last-resort mode without a schema)."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                elif c != "\\":
                    esc = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:i + 1])
                        if isinstance(data, dict):
                            return data
                    except ValueError:
                        pass
                    break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object")


def openrouter_json(cfg, system, user, schema, usage=None, images=None):
    """One structured-output call to a cloud planner model on OpenRouter.

    Tries the strongest form first and steps down only when OpenRouter or the provider says
    no: strict JSON schema -> non-strict schema -> plain JSON mode with the schema in the
    instructions. Separately, the images are dropped if no provider for the model takes
    them, and the thinking setting is dropped if the model won't accept it. An answer cut
    off by the token limit is retried once with twice the room."""
    if not cfg["planner_key"]:
        raise ServiceError("The planner is set to OpenRouter but there's no OpenRouter key. "
                           "Paste one in the add-on preferences (an sk-or- key used for Jev "
                           "works too).")
    model = cfg["planner_model"]
    effort = cfg.get("planner_effort", "LOW")
    st_ = {"images": bool(images), "reasoning": True, "mode": "strict",
           "max_tokens": _MAX_TOKENS.get(effort, 12_000)}

    def user_content():
        if not st_["images"]:
            return user
        return [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}
            for b in images]

    def build():
        sys_text = system
        body = {"model": model, "max_tokens": st_["max_tokens"],
                "provider": {"require_parameters": True}, "usage": {"include": True}}
        if st_["mode"] == "object":
            sys_text += ("\n\nAnswer with ONE JSON object and nothing else. It must match this "
                         "JSON schema exactly:\n" + json.dumps(schema))
            body["response_format"] = {"type": "json_object"}
        else:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "v12_plan", "strict": st_["mode"] == "strict",
                "schema": _portable_schema(schema)}}
        body["messages"] = [{"role": "system", "content": sys_text},
                            {"role": "user", "content": user_content()}]
        if st_["reasoning"]:
            if effort == "OFF":
                body["reasoning"] = {"enabled": False}
                body["temperature"] = 0
            else:
                # Thinking models need their default temperature, so none is sent.
                body["reasoning"] = {"effort": effort.lower(), "exclude": True}
        return body

    headers = {"Authorization": f"Bearer {cfg['planner_key']}", "X-Title": "V12 Assistant"}
    tried = []
    r = None
    for _ in range(8):
        body = build()
        try:
            r = _http_json("POST", OPENROUTER_CHAT_URL, body, headers=headers,
                           timeout=cfg["llm_timeout"])
        except _HTTPFail as e:
            d = (e.detail or "").lower()
            if e.code in (401, 403):
                raise ServiceError(f"OpenRouter rejected the planner key (HTTP {e.code}).")
            if e.code == 402:
                raise ServiceError("OpenRouter says the account is out of credit (HTTP 402).")
            if e.code == 429:
                raise ServiceError("OpenRouter rate limit reached — wait a moment and try "
                                   "again.")
            if "not a valid model" in d or "model not found" in d or "unknown model" in d:
                raise ServiceError(f"OpenRouter doesn't know the model '{model}'. Check the "
                                   "id on openrouter.ai/models (it looks like "
                                   "'anthropic/claude-sonnet-5.5').")
            if e.code not in (400, 404, 422):
                raise ServiceError(f"OpenRouter planner error {e.code}: {e.detail[:300]}")
            if st_["images"] and ("image" in d or "vision" in d or "modalit" in d
                                  or e.code == 404 and not tried):
                st_["images"] = False  # no provider takes images: continue text-only
                tried.append("text-only")
                if usage is not None:
                    usage["llm_images_dropped"] = True
                continue
            if st_["reasoning"] and any(w in d for w in ("reasoning", "thinking", "effort",
                                                         "temperature")):
                st_["reasoning"] = False  # model won't take this thinking setting
                tried.append("default thinking")
                continue
            if st_["mode"] != "object":
                st_["mode"] = "loose" if st_["mode"] == "strict" else "object"
                tried.append(st_["mode"])
                continue
            if st_["reasoning"]:
                st_["reasoning"] = False
                tried.append("default thinking")
                continue
            if e.code == 404:
                raise ServiceError(f"OpenRouter has no provider for '{model}' that supports "
                                   f"the JSON output V12 needs (HTTP 404): {e.detail[:200]}. "
                                   "Pick another cloud model in the add-on preferences.")
            raise ServiceError(f"OpenRouter planner error {e.code}: {e.detail[:300]}")
        except _ConnFail as e:
            raise ServiceError(f"Can't reach OpenRouter ({e}).")
        if usage is not None:
            u = r.get("usage") or {}
            usage["llm_cost"] = usage.get("llm_cost", 0.0) + float(u.get("cost") or 0.0)
            usage["llm_tokens"] = usage.get("llm_tokens", 0) + int(u.get("total_tokens") or 0)
            usage["llm_model"] = r.get("model") or model
            if tried:
                usage["llm_fallbacks"] = sorted(set(usage.get("llm_fallbacks", [])) | set(tried))
        try:
            choice = r["choices"][0]
            content = (choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError):
            raise ServiceError(f"Unexpected OpenRouter response: {str(r)[:200]}")
        if (choice.get("finish_reason") or choice.get("native_finish_reason") or "") in \
                ("length", "max_tokens") and st_["max_tokens"] < 64_000:
            st_["max_tokens"] *= 2  # thinking or a long parts list used up the room
            tried.append("more room")
            continue
        try:
            return _extract_json(content)
        except ValueError:
            if st_["mode"] == "object" or not content:
                raise ServiceError(f"The planner model returned something that isn't JSON: "
                                   f"{content[:200] or '(empty answer)'}")
            st_["mode"] = "object"
            tried.append("object")
    raise ServiceError(f"The cloud planner '{model}' kept refusing V12's requests "
                       f"(tried: {', '.join(tried)}). Pick another cloud model.")


def _openrouter_model_info(cfg, model):
    """What OpenRouter says about a model: input kinds, structured-output support and the
    cheapest price among the providers that support it. None if it can't be read."""
    url = f"{OPENROUTER_MODELS_URL}/{urllib.parse.quote(model, safe='/:.-_')}/endpoints"
    headers = {"Authorization": f"Bearer {cfg['planner_key']}"} if cfg.get("planner_key") else {}
    try:
        data = (_http_json("GET", url, headers=headers, timeout=15) or {}).get("data") or {}
    except _HTTPFail as e:
        if e.code == 404:
            return {"missing": True}
        return None
    except (_ConnFail, ValueError):
        return None
    eps = [e for e in data.get("endpoints") or [] if isinstance(e, dict)]
    arch = data.get("architecture") or {}
    mods = arch.get("input_modalities") or []
    if not mods and isinstance(arch.get("modality"), str):
        mods = arch["modality"].split("->")[0].split("+")
    def params(e):
        return set(e.get("supported_parameters") or [])
    schema_eps = [e for e in eps if "structured_outputs" in params(e)]
    json_eps = [e for e in eps if "response_format" in params(e)]
    use = schema_eps or json_eps or eps
    def price(e, k):
        try:
            return float((e.get("pricing") or {}).get(k)) * 1e6
        except (TypeError, ValueError):
            return None
    prices = [(price(e, "prompt"), price(e, "completion")) for e in use]
    prices = [p for p in prices if None not in p]
    return {"missing": False, "name": data.get("name") or model, "images": "image" in mods,
            "providers": len(eps), "schema_providers": len(schema_eps),
            "json_providers": len(json_eps),
            "reasoning": any("reasoning" in params(e) for e in eps),
            "price": min(prices) if prices else None}


def _tiny_png(rgb, n=64):
    """A small solid-colour PNG, built without Blender: lets Test connections check that the
    planner really sees images."""
    raw = b"".join(b"\x00" + bytes(rgb) * n for _ in range(n))
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _check_cloud_planner(cfg, report, lines):
    model = cfg["planner_model"]
    report(f"Checking the cloud planner ({model})…")
    info = _openrouter_model_info(cfg, model)
    if info and info.get("missing"):
        lines.append(("ERROR", f"OpenRouter doesn't know the model '{model}'. Check the id on "
                               "openrouter.ai/models, or pick a preset."))
        return
    if info:
        bits = []
        if info["schema_providers"]:
            bits.append(f"structured outputs on {info['schema_providers']} of "
                        f"{info['providers']} provider(s)")
        elif info["json_providers"]:
            bits.append("no strict structured outputs, only JSON mode (V12 will cope, but "
                        "plans may need retries)")
        else:
            bits.append("no JSON output support listed (V12 will try anyway)")
        bits.append("sees images" if info["images"] else "text only (won't see the views; Jev "
                                                          "still will)")
        if info["price"]:
            pin, pout = info["price"]
            think = THINKING_TOKENS.get(cfg.get("planner_effort", "LOW"), 0)
            est = (pin * TYPICAL_TOKENS_IN + pout * (TYPICAL_TOKENS_OUT + think)) / 1e6
            bits.append(f"${pin:.2f} / ${pout:.2f} per million tokens, so roughly "
                        f"${est:.3f} per typical request")
        lines.append(("OK" if info["schema_providers"] or info["json_providers"] else "ERROR",
                      f"Cloud planner {info['name']}: " + "; ".join(bits)))
    try:
        u = {"llm_calls": 0}
        if cfg.get("vision_planner", True) and (not info or info.get("images")):
            r = openrouter_json(
                cfg, "You look at pictures and answer in JSON.",
                "What colour fills this picture?",
                {"type": "object", "properties": {"colour": {
                    "type": "string", "enum": ["red", "green", "blue", "other"]}},
                 "required": ["colour"]}, u,
                images=[base64.b64encode(_tiny_png((220, 30, 30))).decode("ascii")])
            if u.get("llm_images_dropped"):
                seen = "answered, but without the picture (no provider took the image)"
            elif str(r.get("colour")).lower() == "red":
                seen = "answered and saw the test picture correctly"
            else:
                seen = f"answered, but misread the test picture ({r.get('colour')})"
        else:
            r = openrouter_json(cfg, "Reply with JSON.", "Is a cube a 3D shape?",
                                {"type": "object", "properties": {"answer": {"type": "boolean"}},
                                 "required": ["answer"]}, u)
            seen = f"answered {r.get('answer')}"
        how = f" (after: {', '.join(u['llm_fallbacks'])})" if u.get("llm_fallbacks") else ""
        lines.append(("OK", f"Planner: OpenRouter {u.get('llm_model', model)} {seen}{how} "
                            f"(≈${u.get('llm_cost', 0):.5f})"))
    except ServiceError as e:
        lines.append(("ERROR", str(e)))


def llm_json(cfg, system, user, schema, usage=None, images=None, hard=False):
    """The planner ("System Two"): local Ollama model or a cloud model on OpenRouter.
    images: optional base64 PNGs, sent only if the 'planner sees the views' option is on.
    hard: this call needs real reasoning (see ollama_json)."""
    if usage is not None:
        usage["llm_calls"] = usage.get("llm_calls", 0) + 1
    if images and not cfg.get("vision_planner", True):
        images = None
    extra = {"images": images} if images else {}
    if cfg.get("planner") == "OPENROUTER":
        return openrouter_json(cfg, system, user, schema, usage, **extra)
    return ollama_json(cfg, system, user, schema, usage=usage, hard=hard, **extra)


def jev_ask(cfg, state, questions, usage):
    """One TypeSafe System One call. Returns the `answers` map."""
    prov = cfg["jev_provider_name"]
    if not cfg["jev_key"]:
        raise ServiceError("No Jev API key. Paste your OpenRouter or TypeSafe key in Edit > "
                           "Preferences > Add-ons > V12 Assistant.")
    body = {"model": cfg["jev_model"], "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {cfg['jev_key']}"}
    if prov == "OpenRouter":
        headers["X-Title"] = "V12 Assistant"
    # OpenRouter serves Jev on two routes with the same format; if one has a server-side
    # failure (5xx / unreachable), try the other and remember whichever worked.
    urls = [cfg["jev_url"]]
    if prov == "OpenRouter" and not cfg.get("jev_url_overridden"):
        preferred = _JEV_ROUTE_CACHE.get("OpenRouter")
        urls = ([preferred] if preferred else []) + [u for u in OPENROUTER_JEV_ROUTES
                                                     if u != preferred]
    r, errors = None, []
    for url in urls:
        try:
            r = _http_json("POST", url, body, headers=headers,
                           timeout=90 if _has_images(state) else 30)
            if prov == "OpenRouter":
                _JEV_ROUTE_CACHE["OpenRouter"] = url
            break
        except _HTTPFail as e:
            route_problem = e.code >= 500 or e.code == 404
            if route_problem and url != urls[-1]:
                errors.append(f"{url} -> HTTP {e.code}")
                continue
            if e.code == 404 and errors and all("HTTP 404" in x for x in errors):
                _jev_http_error(prov, cfg, e, url)  # every route 404 -> wrong model name
            if route_problem and errors:
                raise ServiceError(f"{prov} is failing on every Jev route "
                                   f"({'; '.join(errors)}; {url} -> HTTP {e.code}: "
                                   f"{e.detail[:150]}). Try again later.")
            _jev_http_error(prov, cfg, e, url)
        except _ConnFail as e:
            if url != urls[-1]:
                errors.append(f"{url} -> {e}")
                continue
            raise ServiceError(f"Can't reach Jev at {url} ({e}).")
    return _jev_finish(r, usage)


def _has_images(state):
    return isinstance(state, list) and any(isinstance(x, dict) and x.get("type") == "image_url"
                                           for x in state)


OPENROUTER_JEV_ROUTES = ["https://openrouter.ai/api/alpha/decisions",
                         "https://openrouter.ai/api/v1/systemone"]
_JEV_ROUTE_CACHE = {}


def _jev_http_error(prov, cfg, e, url):
    if e.code in (401, 403):
        hint = ""
        if prov == "TypeSafe" and cfg["jev_key"].startswith("sk-or-"):
            hint = " This looks like an OpenRouter key — set Jev provider to OpenRouter or Auto."
        elif prov == "OpenRouter" and not cfg["jev_key"].startswith("sk-or-"):
            hint = " OpenRouter keys start with 'sk-or-' — is this a TypeSafe key?"
        raise ServiceError(f"{prov} rejected the API key (HTTP {e.code}).{hint}", e.code)
    if e.code == 402:
        raise ServiceError(f"{prov} says the account is out of credit (HTTP 402).", 402)
    if e.code == 404:
        raise ServiceError(f"{prov} doesn't know the model '{cfg['jev_model']}' or the "
                           f"endpoint {url} (HTTP 404): {e.detail[:200]}", 404)
    if e.code == 429:
        raise ServiceError(f"{prov} rate limit reached — wait a moment and try again.", 429)
    raise ServiceError(f"Jev error {e.code}: {e.detail}", e.code)


def _jev_finish(r, usage):
    usage["jev_calls"] += 1
    u = r.get("usage") or {}
    tokens = int(u.get("input_tokens", 0) or 0)
    usage["jev_tokens"] += tokens
    # OpenRouter reports the real cost; otherwise estimate at $0.042 per million input tokens
    usage["jev_cost"] = usage.get("jev_cost", 0.0) + float(
        u.get("cost") if u.get("cost") is not None else tokens * 0.042 / 1_000_000)
    answers = r.get("answers")
    if not isinstance(answers, dict):
        raise ServiceError(f"Unexpected Jev response: {str(r)[:200]}")
    return answers


def _choice_result(ans):
    probs = ans.get("probabilities") or {}
    conf = ans.get("confidence")
    if conf is None:
        conf = max(probs.values()) if probs else 0.0
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
    return ans.get("choice"), float(conf), [(k, float(v)) for k, v in top]


def _fmt_top(top):
    return ", ".join(f"{k} {v:.0%}" for k, v in top)


# =============================================================================
# 11b. Model libraries — search, licenses, download (background thread, no bpy)
# =============================================================================
# Sources: Poly Haven (CC0, no account), Icosa Gallery (the open-source home of Google Poly /
# Blocks / Open Brush models; CC0 / CC BY, no account), Poly Pizza (free key) and Sketchfab
# (free CC models; needs the user's own API token, and Epic is winding Sketchfab down in
# favour of Fab, so it may stop working).
# Only glTF is downloaded — never .blend files, which can carry scripts.

ASSET_UA = "V12-Assistant/0.8 (Blender add-on)"
POLYHAVEN_API = "https://api.polyhaven.com"
SKETCHFAB_API = "https://api.sketchfab.com/v3"
POLYPIZZA_API = "https://api.poly.pizza/v1"
ICOSA_API = "https://api.icosa.gallery/v1"

_LICENSES = {  # slug: (label, url)
    "cc0": ("CC0 public domain (no credit needed)",
            "https://creativecommons.org/publicdomain/zero/1.0/"),
    "by": ("CC BY 4.0 (credit the author)", "https://creativecommons.org/licenses/by/4.0/"),
    "by-sa": ("CC BY-SA 4.0 (credit; share changes under the same license)",
              "https://creativecommons.org/licenses/by-sa/4.0/"),
    "by-nc": ("CC BY-NC 4.0 (credit; non-commercial use only)",
              "https://creativecommons.org/licenses/by-nc/4.0/"),
    "by-nc-sa": ("CC BY-NC-SA 4.0 (credit; non-commercial; share alike)",
                 "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
}


def license_slug(text):
    """Normalise a license name or slug from any source to cc0 / by / by-sa / by-nc / ..."""
    t = " " + re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()) + " "
    squashed = t.replace(" ", "")
    if " cc0 " in t or "publicdomain" in squashed or " zero " in t:
        return "cc0"
    if " standard " in t or " editorial " in t or " st " in t or " ed " in t:
        return "standard"
    if " by " in t or "attribution" in squashed:
        slug = "by"
        if "noncommercial" in squashed or " nc " in t:
            slug += "-nc"
        if "noderiv" in squashed or " nd " in t:
            slug += "-nd"
        if "sharealike" in squashed or " sa " in t:
            slug += "-sa"
        return slug
    return "unknown"


def license_label_url(slug, text=""):
    label, url = _LICENSES.get(slug, (slug, ""))
    m = re.search(r"(\d)\.(\d)", str(text or ""))
    if m and slug != "cc0" and url.endswith("/4.0/") and m.group(0) != "4.0":
        url = url[:-4] + m.group(0) + "/"
        label = label.replace("4.0", m.group(0))
    return label, url


def license_allowed(slug, cfg):
    if slug in ("cc0", "by"):
        return True, ""
    if "nd" in slug.split("-"):
        return False, "no-derivatives license (can't be modified or rigged)"
    if slug in ("standard", "unknown"):
        return False, "not a Creative Commons license"
    if "nc" in slug.split("-") and not cfg.get("allow_nc"):
        return False, "non-commercial license (allow it in the preferences)"
    if "sa" in slug.split("-") and not cfg.get("allow_sa"):
        return False, "share-alike license (allow it in the preferences)"
    return True, ""


_STOPWORDS = {"a", "an", "the", "of", "free", "model", "models", "3d", "with", "and", "for",
              "find", "get", "some", "one", "that", "is", "in", "on"}


_PHRASES = {"how many": "count density number amount", "how much": "amount factor strength",
            "how big": "scale size radius", "how strong": "strength influence factor",
            "frame rate": "fps", "frames per second": "fps", "depth of field": "dof depth field",
            "f stop": "fstop aperture", "f-stop": "fstop aperture", "fstop": "fstop aperture",
            "focal length": "lens focal length", "field of view": "lens angle field view",
            "transparent background": "film transparent", "see through": "alpha transmission",
            "render time": "samples time limit", "light bounces": "bounces max"}


def _tokens(text):
    out = []
    for w in re.findall(r"[a-z0-9]+", str(text).lower()):
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        if w not in _STOPWORDS:
            out.append(w)
    return out


def _text_score(query, title, tags):
    q = set(_tokens(query))
    if not q:
        return 0.0
    tt, tg = set(_tokens(title)), set(_tokens(" ".join(tags)))
    return sum(1.0 if w in tt else 0.6 if w in tg else 0.0 for w in q) / len(q)


def _http_bytes(url, headers=None, timeout=60, max_bytes=None, progress=None):
    req = urllib.request.Request(url, headers={"User-Agent": ASSET_UA, **(headers or {})})
    ctx = _ssl_context() if url.lower().startswith("https") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            total = int(r.headers.get("Content-Length") or 0)
            if max_bytes and total > max_bytes:
                raise ServiceError(f"The download is {total / 1e6:.0f} MB, over your "
                                   f"{max_bytes / 1e6:.0f} MB limit.")
            buf, got = io.BytesIO(), 0
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                got += len(chunk)
                if max_bytes and got > max_bytes:
                    raise ServiceError(f"The download passed your {max_bytes / 1e6:.0f} MB "
                                       "limit and was stopped.")
                buf.write(chunk)
                if progress:
                    progress(got, total)
            return buf.getvalue()
    except urllib.error.HTTPError as e:
        raise _HTTPFail(e.code, e.read().decode("utf-8", "replace")[:300])
    except urllib.error.URLError as e:
        raise _ConnFail(str(e.reason))
    except (socket.timeout, TimeoutError):
        raise _ConnFail("timed out")


def _image_dims(data):
    """(mime, width, height) for PNG/JPEG bytes, else None."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        import struct
        w, h = struct.unpack(">II", data[16:24])
        return "image/png", w, h
    if data[:2] == b"\xff\xd8":
        import struct
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return "image/jpeg", w, h
            seg = struct.unpack(">H", data[i + 2:i + 4])[0]
            i += 2 + seg
    return None


def _fetch_thumb(url):
    """A thumbnail Jev can take (PNG/JPEG, 280-1568 px per side), as (mime, base64)."""
    if not url:
        return None
    try:
        data = _http_bytes(url, timeout=20, max_bytes=4_000_000)
    except (_HTTPFail, _ConnFail, ServiceError):
        return None
    info = _image_dims(data)
    if not info or not (280 <= min(info[1:]) and max(info[1:]) <= 1568):
        return None
    return info[0], base64.b64encode(data).decode("ascii")


_PH_CACHE = {}


def _ph_thumb(url):
    parts = urllib.parse.urlsplit(url)
    q = dict(urllib.parse.parse_qsl(parts.query))
    q.update(width="512", height="512", format="png")
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(q)))


def search_polyhaven(cfg, query):
    if "models" not in _PH_CACHE:
        _PH_CACHE["models"] = _http_json("GET", POLYHAVEN_API + "/assets?type=models",
                                         timeout=30)
    out = []
    for aid, a in (_PH_CACHE["models"] or {}).items():
        if not isinstance(a, dict):
            continue
        tags = [str(x) for x in (a.get("tags") or [])] + \
            [str(x) for x in (a.get("categories") or [])]
        if isinstance(a.get("category"), str):
            tags.append(a["category"])
        title = a.get("name") or aid
        score = _text_score(query, title, tags)
        if score <= 0:
            continue
        authors = a.get("authors") or {}
        out.append({
            "source": "polyhaven", "source_label": "Poly Haven", "id": aid, "title": title,
            "author": ", ".join(authors) if isinstance(authors, dict) and authors else
            "Poly Haven", "license": "cc0", "page": f"https://polyhaven.com/a/{aid}",
            "thumb": _ph_thumb(a.get("thumbnail_url") or
                               f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png"),
            "faces": None, "size_mb": None, "tags": tags[:12], "score": score})
    out.sort(key=lambda c: -c["score"])
    return out[:12]


def _sf_headers(cfg, scheme="Token"):
    tok = cfg.get("sketchfab_token", "")
    return {"Authorization": f"{scheme} {tok}"} if tok else {}


def search_sketchfab(cfg, query):
    params = urllib.parse.urlencode({"type": "models", "q": query, "downloadable": "true",
                                     "count": 24})
    r = _http_json("GET", f"{SKETCHFAB_API}/search?{params}", headers=_sf_headers(cfg),
                   timeout=30)
    out = []
    for i, m in enumerate(r.get("results") or []):
        if not isinstance(m, dict) or not m.get("uid"):
            continue
        lic = m.get("license")
        if isinstance(lic, dict):
            lic_text = lic.get("slug") or lic.get("label") or lic.get("fullName") or ""
        else:
            lic_text = lic or ""
        tags = [t.get("name", "") if isinstance(t, dict) else str(t)
                for t in (m.get("tags") or [])]
        imgs = [x for x in ((m.get("thumbnails") or {}).get("images") or [])
                if isinstance(x, dict) and x.get("url")]
        ok = [x for x in imgs if 280 <= min(x.get("width", 0), x.get("height", 0)) and
              max(x.get("width", 0), x.get("height", 0)) <= 1568]
        thumb = min(ok, key=lambda x: x["width"] * x["height"])["url"] if ok else ""
        user = m.get("user") or {}
        gl = (m.get("archives") or {}).get("gltf") or {}
        size = gl.get("size")
        out.append({
            "source": "sketchfab", "source_label": "Sketchfab", "id": m["uid"],
            "title": m.get("name") or m["uid"],
            "author": user.get("displayName") or user.get("username") or "unknown author",
            "author_url": user.get("profileUrl", ""),
            "license": license_slug(lic_text), "license_text": str(lic_text),
            "page": m.get("viewerUrl") or f"https://sketchfab.com/3d-models/{m['uid']}",
            "thumb": thumb, "faces": m.get("faceCount") or gl.get("faceCount"),
            "size_mb": (size / 1e6) if size else None, "tags": tags[:12],
            "score": _text_score(query, m.get("name", ""), tags) + max(0.0, 0.3 - 0.0125 * i)})
    return out


def search_polypizza(cfg, query):
    """Poly Pizza: ~10k free low-poly models (incl. Quaternius and Kenney packs), CC0/CC-BY."""
    url = f"{POLYPIZZA_API}/search/{urllib.parse.quote(query)}?limit=24"
    r = _http_json("GET", url, headers={"X-Auth-Token": cfg.get("polypizza_key", "")}, timeout=30)
    out = []
    for i, m in enumerate(r.get("results") or []):
        if not isinstance(m, dict) or not m.get("ID") or not m.get("Download"):
            continue
        creator = m.get("Creator") or {}
        tags = [str(t) for t in (m.get("Tags") or [])]
        out.append({
            "source": "polypizza", "source_label": "Poly Pizza", "id": str(m["ID"]),
            "title": m.get("Title") or str(m["ID"]),
            "author": creator.get("Username") or "unknown author",
            "author_url": creator.get("PURL", ""),
            "license": license_slug(m.get("Licence", "")), "license_text": m.get("Licence", ""),
            "page": f"https://poly.pizza/m/{m['ID']}", "thumb": m.get("Thumbnail", ""),
            "download": m["Download"], "faces": m.get("TriangleCount"), "size_mb": None,
            "tags": tags[:12],
            "score": _text_score(query, m.get("Title", ""), tags) + max(0.0, 0.3 - 0.0125 * i)})
    return out


def _icosa_license(lic, version):
    """Icosa license codes (CREATIVE_COMMONS_BY, CREATIVE_COMMONS_BY_ND_3_0,
    CREATIVE_COMMONS_0, ...) -> (slug, text with a dotted version for the label)."""
    code = str(lic or "").upper()
    ver = str(version or "")
    m = re.search(r"_(\d)_(\d)$", code)
    if m:
        ver = ver or f"{m.group(1)}.{m.group(2)}"
        code = code[:m.start()]
    if code in ("CREATIVE_COMMONS_0", "CC0", "CREATIVE_COMMONS_ZERO", "PUBLIC_DOMAIN"):
        return "cc0", "CC0 1.0"
    if not code.startswith("CREATIVE_COMMONS"):
        return "unknown", code  # e.g. all rights reserved
    return license_slug(code.replace("_", " ")), f"{code} {ver}".strip()


def _icosa_gltf2(m):
    """The asset's glTF 2.0 format entry (Blender can't import glTF 1.0), preferring the one
    marked for download; None if there isn't one."""
    fmts = [f for f in (m.get("formats") or []) if isinstance(f, dict) and
            str(f.get("formatType") or "").upper() in ("GLTF2", "GLB")]
    usable = [f for f in fmts if (f.get("root") or {}).get("url") or f.get("zip_archive_url")]
    if not usable:
        return None
    return sorted(usable, key=lambda f: not f.get("isPreferredForDownload"))[0]


def search_icosa(cfg, query):
    """Icosa Gallery: open-source successor of Google Poly (Blocks low-poly models, Open Brush
    paintings, uploads). Public API, no key. Only glTF 2.0, remixable licenses."""
    params = [("keywords", query), ("format", "GLTF2"), ("license", "REMIXABLE"),
              ("orderBy", "BEST"), ("pageSize", "24"),
              ("triangleCountMax", str(int(cfg.get("max_faces", 300_000))))]
    r = _http_json("GET", f"{ICOSA_API}/assets?{urllib.parse.urlencode(params)}", timeout=30)
    out = []
    for i, m in enumerate((r or {}).get("assets") or []):
        if not isinstance(m, dict) or not m.get("assetId"):
            continue
        fmt = _icosa_gltf2(m)
        if fmt is None:
            continue
        types = {str(f.get("formatType") or "").upper() for f in (m.get("formats") or [])
                 if isinstance(f, dict)}
        if "TILT" in types and not cfg.get("icosa_paintings"):
            continue  # Open Brush paintings: brush strokes, not solid meshes
        slug, lic_text = _icosa_license(m.get("license"), m.get("licenseVersion"))
        tags = [str(t) for t in (m.get("tags") or [])]
        title = m.get("displayName") or m.get("name") or m["assetId"]
        slug_url = str(m.get("url") or m["assetId"])
        page = slug_url if slug_url.startswith("https://") else \
            f"https://icosa.gallery/view/{urllib.parse.quote(slug_url)}"
        thumb = ((m.get("thumbnail") or {}).get("url")) or ""
        faces = m.get("triangleCount") or (fmt.get("formatComplexity") or {}).get("triangleCount")
        out.append({
            "source": "icosa", "source_label": "Icosa Gallery", "id": str(m["assetId"]),
            "title": title, "author": m.get("authorName") or "unknown author",
            "author_url": "", "license": slug, "license_text": lic_text, "page": page,
            "thumb": thumb, "download": json.dumps({
                "root": fmt.get("root"), "resources": fmt.get("resources") or [],
                "zip": fmt.get("zip_archive_url") or ""}),
            "faces": faces, "size_mb": None, "tags": tags[:12],
            "score": _text_score(query, title, tags + [str(m.get("description") or "")[:200]])
            + max(0.0, 0.3 - 0.0125 * i)})
    return out


def search_assets(cfg, query, report):
    """Candidates from every enabled source, filtered by license and size, best first."""
    sources = []
    if cfg.get("use_polyhaven", True):
        sources.append(("Poly Haven", search_polyhaven))
    if cfg.get("use_icosa", True):
        sources.append(("Icosa Gallery", search_icosa))
    if cfg.get("polypizza_key"):
        sources.append(("Poly Pizza", search_polypizza))
    if cfg.get("sketchfab_token"):
        sources.append(("Sketchfab", search_sketchfab))
    cands, skipped, errors = [], {}, []
    for label, fn in sources:
        report(f"Searching {label} for '{query}'…")
        try:
            found = fn(cfg, query)
        except (_HTTPFail, _ConnFail, ServiceError) as e:
            errors.append(f"{label}: {e}")
            continue
        for c in found:
            ok, why = license_allowed(c["license"], cfg)
            if not ok:
                skipped[why] = skipped.get(why, 0) + 1
            elif c.get("faces") and c["faces"] > cfg.get("max_faces", 300_000):
                skipped["too many faces"] = skipped.get("too many faces", 0) + 1
            elif c.get("size_mb") and c["size_mb"] > cfg.get("max_download_mb", 150):
                skipped["download too large"] = skipped.get("download too large", 0) + 1
            else:
                label_, url = license_label_url(c["license"], c.get("license_text", ""))
                c.update(license_label=label_, license_url=url)
                cands.append(c)
    return _mix_sources(cands, 8), skipped, errors, [x[0] for x in sources]


def _mix_sources(cands, n):
    """Best few from EVERY source first (so one site's weak matches can't crowd out another's
    good ones), then fill the rest by score."""
    by_src = {}
    for c in sorted(cands, key=lambda c: -c["score"]):
        by_src.setdefault(c["source"], []).append(c)
    per = max(1, n // max(1, len(by_src)))
    picked = [c for lst in by_src.values() for c in lst[:per]]
    rest = sorted((c for c in cands if c not in picked), key=lambda c: -c["score"])
    return sorted(picked, key=lambda c: -c["score"]) + rest[:max(0, n - len(picked))]


def _describe_candidate(c):
    bits = [f'"{c["title"]}" by {c["author"]}', c["source_label"], c["license_label"]]
    if c.get("faces"):
        bits.append(f"{c['faces']:,} faces")
    if c.get("size_m"):
        bits.append(f"{c['size_m']:g} m across in real life")
    if c.get("tags"):
        bits.append("tags: " + ", ".join(c["tags"][:8]))
    return "; ".join(bits)


def fetch_thumbnails(cfg, cands, report):
    """Download every candidate's thumbnail (4 at a time, cached on disk). Sets c['thumb_path']
    for the panel and returns {candidate index: (mime, base64)} for images Jev can take."""
    from concurrent.futures import ThreadPoolExecutor
    folder = os.path.join(cfg["asset_cache"], "thumbs")
    os.makedirs(folder, exist_ok=True)

    def one(c):
        if not c.get("thumb"):
            return "", None
        base = os.path.join(folder, _safe_name(f"{c['source']}_{c['id']}"))
        data, path = None, ""
        for ext in (".png", ".jpg", ".webp"):
            if os.path.isfile(base + ext):
                path = base + ext
                with open(path, "rb") as f:
                    data = f.read()
                break
        if data is None:
            try:
                data = _http_bytes(c["thumb"], timeout=15, max_bytes=4_000_000)
            except (_HTTPFail, _ConnFail, ServiceError):
                return "", None
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if data[:2] == b"\xff\xd8" \
                else ".webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else ""
            if not ext:
                return "", None
            path = base + ext
            with open(path, "wb") as f:
                f.write(data)
        info = _image_dims(data)
        ok = info and 280 <= min(info[1:]) and max(info[1:]) <= 1568
        return path, ((info[0], base64.b64encode(data).decode("ascii")) if ok else None)
    report(f"Fetching {len(cands)} thumbnails…")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(one, cands))
    jev = {}
    for i, (c, (path, img)) in enumerate(zip(cands, results)):
        c["thumb_path"] = path
        if img:
            jev[i] = img
    return jev


def pick_asset(cfg, request, step, query, cands, usage, report, jev_images=None,
               noun="model", where=""):
    """Jev chooses among the candidates (with up to 4 thumbnails) or answers 'none'.
    Returns (pick or None, confidence, top, thumbnails seen, {candidate index: probability})."""
    keyed = {f"m{i + 1}": c for i, c in enumerate(cands)}
    crit = {k: _describe_candidate(c) for k, c in keyed.items()}
    crit["none"] = "None of these is what the user asked for."
    if jev_images is None:
        jev_images = fetch_thumbnails(cfg, cands, report)
    thumbs = [(f"m{i + 1}", img) for i, img in sorted(jev_images.items())][:4]
    head = (f"User request: {request}\nThis step: {step}\nSearched for: {query}\n"
            + (f"The {noun} will cover: {where}\n" if where else "") +
            f"Candidate {noun}s:\n" + "\n".join(f"{k}: {v}" for k, v in crit.items()
                                             if k != "none"))
    state = [head + ("\nThumbnails follow, each after its label." if thumbs else "")]
    for k, (mime, b64) in thumbs:
        state += [f"Thumbnail of {k}", {"type": "image_url",
                                         "image_url": {"url": f"data:{mime};base64,{b64}"}}]
    q = {"pick": {"type": "choice", "criteria": crit, "instructions":
                  f"Which candidate {noun} best matches what the user asked for? Use the "
                  "thumbnails to check color and "
                  f"{'pattern' if noun == 'texture' else 'shape'}. Choose none if nothing "
                  "fits." + (" A texture only fits if it is the same kind of surface in real "
                             "life as the thing it will cover: floor tiles are not a tyre, a "
                             "brick wall is not car paint." if noun == "texture" else "")}}
    report(f"Jev: choosing a {noun}…")
    try:
        ans = jev_ask(cfg, state if thumbs else state[0], q, usage)
    except ServiceError as e:
        if not thumbs or e.code not in (400, 413, 415, 422):
            raise
        thumbs = []
        ans = jev_ask(cfg, state[0], q, usage)
    choice, conf, top = _choice_result(ans.get("pick", {}))
    probs = ans.get("pick", {}).get("probabilities") or {}
    per = {i: float(probs.get(f"m{i + 1}", 0.0)) for i in range(len(cands))}
    return keyed.get(choice), conf, top, len(thumbs), per


_ASSET_KEYS = ("source", "source_label", "id", "title", "author", "author_url", "license",
               "license_label", "license_url", "page", "faces", "size_mb", "tags", "download",
               "kind", "size_m")


def _query_variants(query, step):
    """The planner's query first, then broader ones: the object named in the step ('a car'),
    then the last word of the query ('red sports car' -> 'car')."""
    out = [query]
    m = re.search(r"model of (?:an? |the |some )?(.+?)(?: named | called | scaled | about | that"
                  r" |,|\.|$)", step, re.IGNORECASE)
    if m:
        out.append(m.group(1))
    toks = _tokens(query)
    if len(toks) > 1:
        out.append(toks[-1])
    seen, res = set(), []
    for q in out:
        q = " ".join(str(q).split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            res.append(q)
    return res


def _candidate_record(c, jev_prob=None):
    rec = {k: c.get(k) for k in _ASSET_KEYS}
    rec["thumb_path"] = c.get("thumb_path", "")
    rec["jev"] = jev_prob
    return rec


def prepare_import_asset(cfg, request, step, args, usage, report):
    """Planning hook for import_asset: search (broadening if needed), fetch thumbnails, let
    Jev pick, and keep every candidate so the user can choose differently in the panel."""
    tried, all_skipped, all_errors, sources = [], {}, [], []
    cands, ids = [], set()
    for q in _query_variants(args.get("query") or step, step):
        if len(cands) >= 6:  # enough to choose from; broader words only fill a thin result
            break
        tried.append(q)
        found, skipped, errors, sources = search_assets(cfg, q, report)
        for k, n in skipped.items():
            all_skipped[k] = all_skipped.get(k, 0) + n
        all_errors += [e for e in errors if e not in all_errors]
        for c in found:
            if (c["source"], c["id"]) not in ids:
                ids.add((c["source"], c["id"]))
                cands.append(c)
        if cands and "query" not in args.get("_found_by", ""):
            args.setdefault("_found_by", q)
    cands = cands[:8]
    if cands:
        args["query"] = args.pop("_found_by", tried[0])
    args.pop("_found_by", None)
    if not cands:
        why = []
        if not sources:
            why.append("no model library is enabled in the preferences")
        why += all_errors
        why += [f"{n} skipped: {k}" for k, n in all_skipped.items()]
        keys = [k for n, k in (("Poly Pizza", "a free Poly Pizza key"),
                               ("Sketchfab", "a free Sketchfab token")) if n not in sources]
        if keys:
            why.append("add " + " or ".join(keys) + " in the preferences to search far more "
                       "models")
        raise StepBlocked("No usable free model found for " +
                          " / ".join(f"'{q}'" for q in tried) +
                          (" (" + "; ".join(why) + ")" if why else "") + ".")
    jev_images = fetch_thumbnails(cfg, cands, report)
    pick, conf, top, n_thumbs, per = pick_asset(cfg, request, step, args["query"], cands, usage,
                                                report, jev_images)
    args["candidates"] = json.dumps([_candidate_record(c, per.get(i))
                                     for i, c in enumerate(cands)])
    if pick is None or conf < cfg["reject"]:
        args["asset"] = ""
        raise StepBlocked(f"Jev doesn't think any of the {len(cands)} free models found for "
                          f"'{args['query']}' fits ({_fmt_top(top)}). Pick one below if it "
                          "does, or remove this step.", step_args=args)
    args["asset"] = json.dumps({k: pick.get(k) for k in _ASSET_KEYS})
    size = f", about {pick['size_mb']:.0f} MB" if pick.get("size_mb") else ""
    faces = f", {pick['faces']:,} faces" if pick.get("faces") else ""
    notes = [f"Downloads '{pick['title']}' by {pick['author']} from {pick['source_label']}"
             f" — {pick['license_label']}{faces}{size}",
             f"Jev's pick of {len(cands)} candidates ({conf:.0%}); choose another below"]
    if conf < cfg["auto"]:
        notes.append(f"Jev unsure ({_fmt_top(top)})")
    return args, notes


def _safe_name(text, limit=80):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))[:limit] or "asset"


def asset_dir(cfg, a):
    return os.path.join(cfg["asset_cache"], _safe_name(a["source"]), _safe_name(a["id"]))


def asset_ready(cfg, a):
    """Path of the downloaded main file, or '' if it isn't downloaded yet."""
    d = asset_dir(cfg, a)
    try:
        with open(os.path.join(d, "v12_ready.json"), encoding="utf-8") as f:
            main = os.path.join(d, json.load(f)["main"])
        return main if os.path.isfile(main) else ""
    except (OSError, ValueError, KeyError):
        return ""


def _safe_join(base, rel):
    """Join a path from a download onto base, refusing anything that escapes it."""
    rel = str(rel).replace("\\", "/")
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or "\x00" in rel:
        raise ServiceError(f"Refused an unsafe file path in the download: {rel}")
    base = os.path.abspath(base)
    full = os.path.abspath(os.path.join(base, rel))
    if os.path.commonpath([base, full]) != base:
        raise ServiceError(f"Refused an unsafe file path in the download: {rel}")
    return full


def _finish_download(cfg, a, tmp, main_rel):
    with open(os.path.join(tmp, "v12_ready.json"), "w", encoding="utf-8") as f:
        json.dump({"main": main_rel, "asset": a, "downloaded": time.strftime("%Y-%m-%d")}, f)
    final = asset_dir(cfg, a)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return os.path.join(final, main_rel)


def _download_polyhaven(cfg, a, report):
    files = _http_json("GET", f"{POLYHAVEN_API}/files/{urllib.parse.quote(a['id'])}",
                       timeout=30)
    gl = files.get("gltf") or {}
    if not gl:
        raise ServiceError(f"Poly Haven has no glTF version of '{a['title']}'.")
    res = sorted(gl, key=lambda r: ({"1k": 0, "2k": 1, "4k": 2}.get(r, 3), r))[0]
    entry = (gl[res] or {}).get("gltf") or {}
    if not entry.get("url"):
        raise ServiceError(f"Poly Haven returned no glTF file for '{a['title']}'.")
    include = entry.get("include") or {}
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    total = int(entry.get("size") or 0) + sum(int(f.get("size") or 0) for f in include.values())
    if total > limit:
        raise ServiceError(f"'{a['title']}' is {total / 1e6:.0f} MB, over your "
                           f"{limit / 1e6:.0f} MB limit.")
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    main_rel = _safe_name(os.path.basename(urllib.parse.urlsplit(entry["url"]).path))
    if not main_rel.lower().endswith(".gltf"):
        main_rel += ".gltf"
    jobs = [(entry, main_rel)] + [(f, rel) for rel, f in include.items()]
    for i, (f, rel) in enumerate(jobs):
        report(f"Downloading '{a['title']}' from Poly Haven: file {i + 1} of {len(jobs)}…")
        data = _http_bytes(f["url"], timeout=120, max_bytes=limit)
        if f.get("md5") and hashlib.md5(data).hexdigest() != f["md5"]:
            raise ServiceError(f"A file of '{a['title']}' failed its checksum; try again.")
        path = _safe_join(tmp, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as out:
            out.write(data)
    return _finish_download(cfg, a, tmp, main_rel)


def _sketchfab_link(cfg, uid):
    last = None
    for scheme in ("Token", "Bearer"):  # personal API token, or an OAuth token
        try:
            return _http_json("GET", f"{SKETCHFAB_API}/models/{urllib.parse.quote(uid)}/download",
                              headers=_sf_headers(cfg, scheme), timeout=30)
        except _HTTPFail as e:
            last = e
            if e.code == 401 and scheme == "Token":
                continue
            break
    if last.code == 401:
        raise ServiceError("Sketchfab rejected your API token (check it in the preferences).", 401)
    if last.code == 403:
        raise ServiceError("Sketchfab won't let this model be downloaded (the author may have "
                           "turned downloads off).", 403)
    if last.code == 429:
        raise ServiceError("Sketchfab download limit reached — try again later.", 429)
    raise ServiceError(f"Sketchfab download error {last.code}: {last.detail[:200]}", last.code)


def _download_sketchfab(cfg, a, report):
    if not cfg.get("sketchfab_token"):
        raise ServiceError("Downloading from Sketchfab needs your free API token (preferences).")
    try:
        link = _sketchfab_link(cfg, a["id"])
    except _ConnFail as e:
        raise ServiceError(f"Can't reach Sketchfab ({e}).")
    gl = link.get("gltf") or {}
    if not gl.get("url"):
        raise ServiceError(f"Sketchfab offered no glTF download for '{a['title']}'.")
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    if gl.get("size") and gl["size"] > limit:
        raise ServiceError(f"'{a['title']}' is {gl['size'] / 1e6:.0f} MB, over your "
                           f"{limit / 1e6:.0f} MB limit.")

    def progress(got, total):
        if total:
            report(f"Downloading '{a['title']}' from Sketchfab: {got * 100 // total}%…")
    data = _http_bytes(gl["url"], timeout=300, max_bytes=limit, progress=progress)
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    return _finish_download(cfg, a, tmp, _unzip_model(data, tmp, limit, "Sketchfab"))


def _unzip_model(data, tmp, limit, label):
    """Unpack a model archive into tmp (zip-slip safe); returns the main glTF's path in it."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ServiceError(f"{label}'s download wasn't a valid zip archive.")
    members = [m for m in zf.infolist() if not m.is_dir()]
    if len(members) > 3000 or sum(m.file_size for m in members) > 4 * limit:
        raise ServiceError("The archive is suspiciously large once unpacked; refused.")
    for m in members:
        path = _safe_join(tmp, m.filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with zf.open(m) as src, open(path, "wb") as out:
            shutil.copyfileobj(src, out)
    mains = sorted((os.path.relpath(os.path.join(r, f), tmp) for r, _, fs in os.walk(tmp)
                    for f in fs if f.lower().endswith((".gltf", ".glb"))),
                   key=lambda x: (x.count(os.sep), not x.lower().startswith("scene"), x))
    if not mains:
        raise ServiceError("The archive contained no glTF model.")
    return mains[0]


def _download_polypizza(cfg, a, report):
    url = a.get("download")
    if not url or not str(url).lower().startswith("https://"):
        raise ServiceError(f"Poly Pizza gave no download link for '{a['title']}'.")
    limit = int(cfg.get("max_download_mb", 150) * 1e6)

    def progress(got, total):
        if total:
            report(f"Downloading '{a['title']}' from Poly Pizza: {got * 100 // total}%…")
    data = _http_bytes(url, timeout=180, max_bytes=limit, progress=progress)
    if data[:4] != b"glTF":
        raise ServiceError(f"Poly Pizza's file for '{a['title']}' isn't a GLB model; refused.")
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with open(os.path.join(tmp, "model.glb"), "wb") as f:
        f.write(data)
    return _finish_download(cfg, a, tmp, "model.glb")


def _check_gltf2(path, base, title):
    """Refuse anything that isn't a glTF 2.0 model whose external files are all present
    inside the download folder."""
    with open(path, "rb") as f:
        head = f.read(12)
    if head[:4] == b"glTF":
        if int.from_bytes(head[4:8], "little") != 2:
            raise ServiceError(f"'{title}' is an old glTF 1.0 file, which Blender can't import.")
        return
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (UnicodeDecodeError, ValueError):
        raise ServiceError(f"The file for '{title}' isn't a glTF model; refused.")
    if not str((doc.get("asset") or {}).get("version", "")).startswith("2"):
        raise ServiceError(f"'{title}' is an old glTF 1.0 file, which Blender can't import.")
    folder = os.path.dirname(path)
    for item in list(doc.get("buffers") or []) + list(doc.get("images") or []):
        uri = (item or {}).get("uri") if isinstance(item, dict) else None
        if not uri or uri.startswith("data:"):
            continue
        rel = urllib.parse.unquote(uri).replace("\\", "/")
        dep = os.path.abspath(os.path.join(folder, rel))
        if "://" in rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or \
                os.path.commonpath([os.path.abspath(base), dep]) != os.path.abspath(base):
            raise ServiceError(f"Refused an unsafe file path in the download: {uri}")
        if not os.path.isfile(dep):
            raise ServiceError(f"'{title}' is missing one of its files ({uri}).")


def _download_icosa(cfg, a, report):
    try:
        fmt = json.loads(a.get("download") or "{}")
    except ValueError:
        fmt = {}
    root, res, zip_url = fmt.get("root") or {}, fmt.get("resources") or [], fmt.get("zip")
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if root.get("url"):
        main_rel = root.get("relativePath") or \
            os.path.basename(urllib.parse.urlsplit(root["url"]).path) or "model.gltf"
        jobs = [(root["url"], main_rel)] + [
            (r["url"], r.get("relativePath") or
             os.path.basename(urllib.parse.urlsplit(r["url"]).path))
            for r in res if isinstance(r, dict) and r.get("url")]
        got = 0
        for i, (url, rel) in enumerate(jobs):
            if not str(url).lower().startswith("https://"):
                raise ServiceError(f"Icosa gave a non-HTTPS link for '{a['title']}'; refused.")
            report(f"Downloading '{a['title']}' from Icosa Gallery: file {i + 1} of "
                   f"{len(jobs)}…")
            data = _http_bytes(url, timeout=180, max_bytes=max(1, limit - got))
            got += len(data)
            path = _safe_join(tmp, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        main_rel = os.path.relpath(_safe_join(tmp, main_rel), tmp)
    elif zip_url and str(zip_url).lower().startswith("https://"):
        report(f"Downloading '{a['title']}' from Icosa Gallery…")
        data = _http_bytes(zip_url, timeout=300, max_bytes=limit)
        main_rel = _unzip_model(data, tmp, limit, "Icosa Gallery")
    else:
        raise ServiceError(f"Icosa Gallery has no glTF 2.0 download for '{a['title']}'.")
    _check_gltf2(os.path.join(tmp, main_rel), tmp, a["title"])
    return _finish_download(cfg, a, tmp, main_rel)


def download_assets(cfg, assets, report):
    """Background: fetch every chosen model that isn't cached yet."""
    done = []
    for a in assets:
        if asset_ready(cfg, a):
            done.append((a["title"], "cached"))
            continue
        try:
            if a["source"] == "polyhaven" and a.get("kind") == "texture":
                _download_polyhaven_texture(cfg, a, report)
            elif a["source"] == "polyhaven":
                _download_polyhaven(cfg, a, report)
            elif a["source"] == "sketchfab":
                _download_sketchfab(cfg, a, report)
            elif a["source"] == "polypizza":
                _download_polypizza(cfg, a, report)
            elif a["source"] == "icosa":
                _download_icosa(cfg, a, report)
            else:
                raise ServiceError(f"Unknown model source '{a['source']}'.")
        except (_HTTPFail, _ConnFail) as e:
            shutil.rmtree(asset_dir(cfg, a) + ".part", ignore_errors=True)
            raise ServiceError(f"Downloading '{a['title']}' failed: {e}")
        except ServiceError:
            shutil.rmtree(asset_dir(cfg, a) + ".part", ignore_errors=True)
            raise
        done.append((a["title"], "downloaded"))
    return {"done": done}


# --- library textures --------------------------------------------------------------------

def search_polyhaven_textures(cfg, query):
    """Poly Haven texture search (CC0). Each texture knows its real-world size."""
    if "textures" not in _PH_CACHE:
        _PH_CACHE["textures"] = _http_json("GET", POLYHAVEN_API + "/assets?type=textures",
                                           timeout=30)
    out = []
    for aid, a in (_PH_CACHE["textures"] or {}).items():
        if not isinstance(a, dict):
            continue
        tags = [str(x) for x in (a.get("tags") or [])] + \
            [str(x) for x in (a.get("categories") or [])]
        if isinstance(a.get("category"), str):
            tags += [w for w in re.split(r"[/&]", a["category"]) if w.strip()]
        attrs = a.get("attributes") or {}
        if (attrs.get("aerial")):  # drone shots: kilometre-scale, useless on an object
            continue
        title = a.get("name") or aid
        score = _text_score(query, title, tags)
        if score <= 0:
            continue
        dims = [d for d in (a.get("dimensions") or []) if isinstance(d, (int, float)) and d > 0]
        authors = a.get("authors") or {}
        label, url = license_label_url("cc0")
        out.append({
            "source": "polyhaven", "source_label": "Poly Haven", "kind": "texture", "id": aid,
            "title": title, "author": ", ".join(authors) if isinstance(authors, dict) and
            authors else "Poly Haven", "license": "cc0", "license_label": label,
            "license_url": url, "page": f"https://polyhaven.com/a/{aid}",
            "thumb": _ph_thumb(a.get("thumbnail_url") or
                               f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png"),
            "size_m": round(min(dims) / 1000.0, 3) if dims else None, "faces": None,
            "size_mb": None, "tags": tags[:12], "score": score})
    out.sort(key=lambda c: -c["score"])
    return out[:8]


def prepare_library_texture(cfg, request, step, args, usage, report):
    """Planning hook: search the texture library, Jev picks with the thumbnails."""
    if not cfg.get("use_polyhaven", True):
        raise StepBlocked("The texture library is switched off (tick 'Search Poly Haven' in "
                          "the preferences), or ask for a procedural pattern instead.")
    cands, ids, tried = [], set(), []
    for q in _query_variants(args.get("query") or step, step):
        if len(cands) >= 6:
            break
        tried.append(q)
        report(f"Searching Poly Haven textures for '{q}'…")
        try:
            found = search_polyhaven_textures(cfg, q)
        except _HTTPFail as e:
            raise StepBlocked(f"Poly Haven error {e.code}; try again, or ask for a procedural "
                              "pattern instead.")
        except _ConnFail as e:
            raise StepBlocked(f"Can't reach Poly Haven ({e}); ask for a procedural pattern "
                              "instead, which works offline.")
        for c in found:
            if c["id"] not in ids:
                ids.add(c["id"])
                cands.append(c)
    cands = cands[:8]
    if not cands:
        raise StepBlocked("No texture found for " + " / ".join(f"'{q}'" for q in tried) +
                          "; try other words (e.g. 'oak', 'walnut', 'pine'), or ask for a "
                          "procedural pattern.")
    jev_images = fetch_thumbnails(cfg, cands, report)
    part, target = (args.get("part") or "").strip(), str(args.get("object") or "").strip()
    pick, conf, top, n_thumbs, per = pick_asset(
        cfg, request, step, args.get("query") or step, cands, usage, report, jev_images,
        noun="texture", where=(f"the {part} of {target}" if part else target))
    args["candidates"] = json.dumps([_candidate_record(c, per.get(i))
                                     for i, c in enumerate(cands)])
    if pick is None and conf >= cfg["reject"]:
        # Jev is fairly sure none of them is the right kind of surface (rubber floor tiles for
        # a tyre): this step wants a plain material, not a photo texture. Route it again.
        raise _NoFit(f"none of the {len(cands)} library textures found for "
                     f"'{args.get('query') or step}' is the right kind of surface")
    if pick is None or conf < cfg["reject"]:
        args["asset"] = ""
        raise StepBlocked(f"Jev doesn't think any of the {len(cands)} textures found fits "
                          f"({_fmt_top(top)}). Pick one below if it does, or remove this step.",
                          step_args=args)
    args["asset"] = json.dumps({k: pick.get(k) for k in _ASSET_KEYS})
    size = f", {pick['size_m']:g} m across in real life" if pick.get("size_m") else ""
    notes = [f"Uses '{pick['title']}' by {pick['author']} (Poly Haven, CC0{size})",
             f"Jev's pick of {len(cands)} textures ({conf:.0%}); choose another below"]
    if conf < cfg["auto"]:
        notes.append(f"Jev unsure ({_fmt_top(top)})")
    return args, notes


_MAP_KEYS = {"diffuse": ("diffuse", "diff", "albedo", "color", "col", "basecolor",
                         "base_color"),
             "rough": ("rough", "roughness"), "normal": ("nor_gl", "normal_gl", "normal"),
             "metal": ("metal", "metallic", "metalness")}


def _download_polyhaven_texture(cfg, a, report):
    files = _http_json("GET", f"{POLYHAVEN_API}/files/{urllib.parse.quote(a['id'])}",
                       timeout=30)
    want = cfg.get("texture_res", "2k")
    order = [want] + [r for r in ("2k", "1k", "4k", "8k") if r != want]
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    lower = {str(k).lower(): v for k, v in (files or {}).items() if isinstance(v, dict)}
    jobs = {}
    for role, names in _MAP_KEYS.items():
        tree = next((lower[n] for n in names if n in lower), None)
        if not tree:
            continue
        res = next((r for r in order if isinstance(tree.get(r), dict)), None)
        if res is None:
            continue
        fmt = next((f for f in ("jpg", "png") if isinstance(tree[res].get(f), dict)), None)
        if fmt is None:
            continue
        jobs[role] = (tree[res][fmt], fmt)
    if "diffuse" not in jobs:
        raise ServiceError(f"Poly Haven has no color image for '{a['title']}'.")
    total = sum(int(f.get("size") or 0) for f, _ in jobs.values())
    if total > limit:
        raise ServiceError(f"'{a['title']}' is {total / 1e6:.0f} MB, over your "
                           f"{limit / 1e6:.0f} MB limit.")
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    maps, got = {}, 0
    for i, (role, (f, fmt)) in enumerate(jobs.items()):
        url = str(f.get("url") or "")
        if not url.lower().startswith("https://"):
            raise ServiceError(f"Poly Haven gave a non-HTTPS link for '{a['title']}'; refused.")
        report(f"Downloading '{a['title']}' from Poly Haven: {role} map ({i + 1} of "
               f"{len(jobs)})…")
        data = _http_bytes(url, timeout=120, max_bytes=max(1, limit - got))
        got += len(data)
        if f.get("md5") and hashlib.md5(data).hexdigest() != f["md5"]:
            raise ServiceError(f"The {role} map of '{a['title']}' arrived damaged (checksum).")
        if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
            raise ServiceError(f"The {role} map of '{a['title']}' isn't an image; refused.")
        rel = f"{role}.{fmt}"
        with open(os.path.join(tmp, rel), "wb") as fh:
            fh.write(data)
        maps[role] = rel
    with open(os.path.join(tmp, "maps.json"), "w", encoding="utf-8") as fh:
        json.dump(maps, fh)
    final = _finish_download(cfg, a, tmp, maps["diffuse"])
    ready = os.path.join(os.path.dirname(final), "v12_ready.json")
    with open(ready, encoding="utf-8") as fh:
        info = json.load(fh)
    info["maps"] = maps
    with open(ready, "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    return final


TOOLS["import_asset"]["prepare"] = prepare_import_asset
TOOLS["import_asset"]["downloads"] = True
TOOLS["apply_library_texture"]["prepare"] = prepare_library_texture
TOOLS["apply_library_texture"]["downloads"] = True
TOOLS["apply_image_texture"]["prepare"] = prepare_image_texture

# =============================================================================
# 12. Planner (background thread)
# =============================================================================

class StepBlocked(Exception):
    def __init__(self, msg="", step_args=None):
        super().__init__(msg)
        self.step_args = step_args


def _capabilities_text():
    """Plain-language list of every action, so steps are split along real tool boundaries.
    Only descriptions are shown; Jev still does all routing."""
    return "\n".join(f"- {t['description']}" for t in TOOLS.values())


DECOMPOSE_SYSTEM = """You are the planning layer of a Blender assistant. Split the user's request \
into an ordered list of steps. Each step must be exactly ONE of the actions listed at the end.
Rules:
- One action per step. Never combine creating, resizing, positioning or coloring in one step: \
"Add a cube named Crate" and "Give Crate a glossy metal material" are two steps.
- To make a whole object (car, table, chair, house, robot...), use ONE step: "Build a red car \
from parts on top of Crate". Do not split it into separate shapes.
- To use a READY-MADE model (the user says "find", "download", "get a free model", or wants a \
realistic object), use ONE step: "Find a free model of a red sports car named Red Car, about \
4.5 m long". Building from parts is for simple stylised objects.
- To rig something with wheels, use ONE step: "Rig Red Car as a vehicle". "Get a model of a \
car and rig it" is TWO steps: "Find a free model of a car named Car" and "Rig Car as a vehicle".
- Every action in the request needs its own step. Do not stop after the first one.
- To animate a rigged vehicle, use ONE step per motion, with the timing inside it: "Animate \
Car Rig steering left, then right, holding each turn 1 second", "Drive Car Rig 10 m forward \
over 4 seconds". Never write "wait" or "pause" steps: waiting is part of the timing.
- To clear, remove or reset animation and/or transforms, use ONE step per object: "Reset all \
animation and transforms of Car Rig". For a rigged vehicle, its rig covers all its parts. To \
delete every keyframe in the scene: "Delete all animation in the scene".
- Stripes or markings on something that already has paint go ON the paint, in ONE step: "Add \
black twin racing stripes to Car Rig". Don't replace its material with a pattern.
- To texture or color one PART of an object, name the object and the part in the user's \
words, one step per part: "Give the cap of Perfume Bottle a wood texture", "Make the body of \
Perfume Bottle clear glass". Don't invent part names; V12 works out which piece is meant.
- Paint, car paint, glass, chrome, plastic and rubber are plain materials: "Paint the body \
of Car glossy white", "Give the tyres of Car black rubber", "Make the windows of Car clear \
glass". Photo textures are only for natural or built surfaces (wood, stone, brick, fabric).
- A paint job with a stripe is TWO steps, the paint and then the stripe in its own color: \
"white and black paint with a racing stripe" -> "Paint the body of Car glossy white", "Add a \
black centre racing stripe to Car".
- "What the objects this is about are made of" lists an object's real parts and what each \
one is (outer surface or hidden, what it is made of, the names its author left). A step may \
name ANY part in plain words, whether or not it is an object of its own: "the legs of \
Table", "the windows of Car", "the cap of Bottle", "the head of Figure". V12 finds the faces.
- A step can single out one or some of several matching parts; keep the words that say \
which: "Paint the front-left leg of Table red", "Make the top shelf of Bookcase glass", \
"Give the rear wheels of Car chrome rims".
- A step can also mean one side or area of a part or object: "Paint the top of Table red", \
"Give the inside of Bowl a gold finish", "Make the lower half of Wall brick", "Paint the \
outside of Box blue". Say it in the step; never work around it with new objects.
- Texturing and UV steps take a part the same way: "UV-unwrap the cap of Bottle", "Cover the \
seat of Chair with a leather texture".
- To fix, move to the right surfaces, recolor or resize stripes, add them again in ONE \
step ("Add a blue centre racing stripe to Car"): that replaces the old ones, and stripes are \
only ever painted on the outside (top, front, back), never underneath. Never move the \
"... Stripes" guide object to fix stripes.
- To undo material, texture or stripe changes, use ONE step per object: "Restore the original \
materials of Car". Never rebuild the old look with new materials, and never delete helper \
objects to do it.
- To change a value of something that ALREADY EXISTS (a modifier, a geometry-nodes input, a \
light, a camera, an existing material's shader values, physics, visibility, or a render / \
output / colour / world setting), use ONE step per value, naming the thing, the setting and \
the new value: "Set the width of the Bevel modifier of Table to 0.05 m", "Set the Density \
input of the geometry nodes of Ground to 12", "Set the strength of Key Light to 500", "Turn \
on depth of field on Shot Camera", "Set the roughness of the material of Vase to 0.2", "Turn \
on transparent background in the render settings". For 'twice as…' or '20% less' say "x2" or \
"-20%". Never add a second modifier, light or material to change one that is there. "What \
the objects this is about are made of" lists each object's modifiers and their values.
- The scene's current render settings are listed under "render". Read them before changing \
any: a step that asks for more quality, less noise or a faster render must not move a value \
the other way, and a step that changes nothing ("turn on denoising" when it is already on) \
should be left out. To render on the graphics card, ONE step: "Set the Cycles device to GPU \
Compute".
- To press one object softly into another's surface (sprinkles settled into icing, \
pebbles pressed into sand, soft dents or grooves where they rest), ONE step: "Press \
Sprinkles into Icing, leaving soft grooves". A boolean cut is for sharp-edged holes made by a \
shape that is then hidden; it is not for parts that stay visible.
- To edit the mesh itself with one of Blender's own operations (extrude, inset, fill holes, \
dissolve, merge by distance, flip normals, mark seams, triangulate...), ONE step per \
operation, naming the object, the part or side, and every size or count: "Extrude the top of \
Box 20 cm upward", "Inset the top face of Box by 1 cm", "Fill the holes in Bowl", "Merge the \
points of Rock closer than 1 mm". UV work on existing UVs the same way: "Pack the UV islands \
of Crate".
- To show or hide something, say what should be seen: "Show Sprinkles in the viewport", \
"Hide Vase in renders", "Show Sprinkles as solid, not as a wireframe".
- To remove, apply or reorder a modifier, ONE step: "Remove the Subdivision modifier from \
Table", "Apply the Mirror modifier of Table", "Move the Bevel modifier of Table to the top".
- If geometry nodes on an object are broken or the dossier lists a PROBLEM with them, ONE \
step: "Check and repair the geometry nodes of Ground". An empty input is set with its own \
step: "Set the Rock input of the geometry nodes of Ground to Rock".
- To position or aim several existing cameras around something, use ONE step: "Arrange all \
cameras around Crate". To set up several lights around something, use ONE step: "Arrange the \
lights around Crate". To move or aim one existing camera, say "Frame <camera> on <object> from \
the <side>".
- Name each new object in the step that creates it ("Add a camera named Wide Camera with a 24 \
mm lens") and use that exact name later.
- Keep the user's values (sizes, colors, lens lengths, frame numbers) in the step text.
- Position things relative to other objects ("Place Lamp on top of Desk"), never with \
coordinates.
- Do not write code. Do not name tools.
- Never add steps the user did not ask for (no extra lights, cameras, renders or deletions).
- Directions: front = -Y, back = +Y, left = -X, right = +X, up = +Z.
Available actions (each step must match one):
"""

FILL_SYSTEM = """You fill in the arguments for ONE Blender tool call. Reply only with JSON that \
matches the schema.
Rules:
- Object fields: an exact object name from the scene, a name created by an earlier step of this \
plan, "@last" (the object created or changed by the previous step) or "@active" (the currently \
active object). For optional object fields use "" when none applies.
- Units: meters, degrees, frames. Colors: [r, g, b] with each value from 0 to 1.
- If the step does not specify a value, use the default shown.
- Directions: front = -Y, back = +Y, left = -X, right = +X, up = +Z. Vectors are [x, y, z].
- Use real-world sizes you know (a sedan is about 1.8 m wide, 4.7 m long, 1.45 m tall; a car \
wheel about 0.65 m across)."""


def _schema_for(spec):
    k = spec["kind"]
    d = spec["desc"]
    if k in ("object", "string"):
        return {"type": "string", "description": d}
    if k == "number":
        return {"type": "number", "description": d}
    if k == "integer":
        return {"type": "integer", "description": d}
    if k == "boolean":
        return {"type": "boolean", "description": d}
    if k in ("vector", "color"):
        return {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
                "description": d}
    if k == "parts":
        vec = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
        return {"type": "array", "minItems": 1, "maxItems": 30, "description": d, "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "shape": {"type": "string", "enum": list(SHAPES)},
                "dimensions": vec, "rotation_degrees": vec,
                "attach_to": {"type": "string"},
                "anchor": {"type": "string", "enum": list(ANCHORS)},
                "inset_front_back": {"type": "number"}, "inset_left_right": {"type": "number"},
                "offset": vec,
                "mirror": {"type": "string", "enum": list(PART_MIRRORS)},
                "color": vec,
                "finish": {"type": "string", "enum": list(FINISHES)},
            },
            "required": ["name", "shape", "dimensions", "rotation_degrees", "attach_to",
                         "anchor", "inset_front_back", "inset_left_right", "offset", "mirror",
                         "color", "finish"]}}
    raise ValueError(k)


def _param_doc(name, spec):
    k = spec["kind"]
    extra = ""
    if k in ("number", "integer"):
        extra = f", range {spec['min']:g}..{spec['max']:g}"
    if k == "object":
        extra = ", optional" if spec["optional"] else ", required"
    if k == "parts":
        return f"- {name} (list of parts): {spec['desc']}\n{PARTS_GUIDE}"
    return f"- {name} ({k}{extra}, default {json.dumps(spec['default'])}): {spec['desc']}"


def coerce_args(tool_def, raw):
    """Validate and clamp LLM/Jev output against the tool's spec. Never trusts input."""
    out, notes = {}, []
    for name, spec in tool_def["params"].items():
        k, v, d = spec["kind"], raw.get(name, spec["default"]), spec["default"]
        try:
            if k in ("number", "integer"):
                v = float(v)
                if math.isnan(v) or math.isinf(v):
                    raise ValueError
                clamped = min(spec["max"], max(spec["min"], v))
                if clamped != v:
                    notes.append(f"{name} clamped to {clamped:g}")
                v = int(round(clamped)) if k == "integer" else clamped
            elif k in ("vector", "color"):
                v = [float(x) for x in v][:3]
                if len(v) != 3 or any(math.isnan(x) or math.isinf(x) for x in v):
                    raise ValueError
                if k == "color":
                    if max(v) > 1.0 and max(v) <= 255.0:  # model used 0-255
                        v = [x / 255.0 for x in v]
                    v = [min(1.0, max(0.0, x)) for x in v]
            elif k == "boolean":
                v = v if isinstance(v, bool) else str(v).lower() in ("true", "1", "yes")
            elif k in ("string", "object", "internal"):
                v = "" if v is None else str(v).strip()
                if k == "object" and v.lower() in ("none", "null"):
                    v = ""
            elif k == "choice":
                if v not in spec["options"]:
                    raise ValueError
            elif k == "parts":
                v = _coerce_parts(v, notes)
        except (TypeError, ValueError):
            notes.append(f"{name}: invalid value, using default")
            v = d
        out[name] = v
    return out, notes


def _is_top(o):
    """A top-level thing the user thinks of as one object: no parent, or a vehicle hung on its
    rig object (not on a bone, which makes it one of the rig's parts)."""
    p = o.parent
    return p is None or (p.type == 'ARMATURE' and p.get("v12_rig") and o.parent_type == 'OBJECT')


# =============================================================================
# 12b. Settings: change any value Blender itself describes
# =============================================================================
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

def _gn_get(mod, ident):
    ins = getattr(getattr(mod, "properties", None), "inputs", None)
    if ins is not None:  # Blender 5: typed inputs
        return getattr(ins, ident).value
    return mod[ident]    # Blender 4: custom properties


def _gn_set(mod, ident, value):
    ins = getattr(getattr(mod, "properties", None), "inputs", None)
    if ins is not None:
        getattr(ins, ident).value = value
    else:
        mod[ident] = value
    mod.id_data.update_tag()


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

def _find_object(name):
    o = bpy.data.objects.get(name)
    if o is None and name:
        o = next((x for x in bpy.data.objects if x.name.lower() == name.lower()), None)
    return o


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

_STOP = {"the", "a", "an", "of", "to", "on", "in", "its", "it", "for", "and", "is", "be", "set",
         "make", "change", "setting", "settings", "value", "option", "input", "modifier", "s",
         "this", "that", "with", "at", "by", "from", "turn", "use", "more", "less"}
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


def _tokens(text):
    out = []
    for w in re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split():
        if w in _STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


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


# --- the modifier stack ----------------------------------------------------------------------

def _stack_owners(obj_name):
    """Main thread: the modifiers and constraints of an object (and of its mesh children)."""
    return [{"key": o["key"], "label": o["label"]} for o in _settings_catalog(obj_name)
            if _owner_parts(o["key"])[1] in ("modifier", "constraint")]


def _pick_stack_item(cfg, request, step, obj, words, usage, report):
    """Which modifier or constraint do the words mean? One there, or one whose name or kind
    fits: that one. Otherwise Jev chooses."""
    owners = _call_on_main(_stack_owners, obj)
    if not owners:
        if _call_on_main(_find_object, obj) is None:
            return "", ["which modifier is meant will be decided when it runs"]
        raise _NoFit(f"'{obj}' has no modifiers or constraints")
    q = set(_tokens(words))
    fits = [o for o in owners if q and q & set(_tokens(o["label"]))]
    if len(owners) == 1 and (not q or fits):
        return owners[0]["key"], [f"'{words}' = {owners[0]['label'].split(' (')[0]}"]
    if len(fits) == 1:
        return fits[0]["key"], [f"'{words}' = {fits[0]['label'].split(' (')[0]}"]
    keys = {f"m{i + 1}": o for i, o in enumerate(owners[:12])}
    crit = {k: o["label"] for k, o in keys.items()}
    crit["none"] = "None of these is what this step means."
    report("Jev: which modifier is meant…")
    ans = jev_ask(cfg, {"user_request": request, "this_step": step, "on": obj},
                  {"which": {"type": "choice", "instructions":
                             f"Which ONE of the object's modifiers or constraints does this "
                             f"step mean by '{words}'? They are listed in stack order.",
                             "criteria": crit}}, usage)
    choice, conf, top = _choice_result(ans.get("which", {}))
    if choice not in keys or conf < cfg["reject"]:
        raise StepBlocked(f"Couldn't tell which modifier '{words}' is on '{obj}' (it has: "
                          + ", ".join(o["label"].split(" (")[0] for o in owners[:6]) + ")")
    notes = [f"'{words}' = {keys[choice]['label'].split(' (')[0]} (Jev {conf:.0%})"]
    if conf < cfg["auto"]:
        named = [(keys[k]["label"].split(" (")[0] if k in keys else "none of them", v)
                 for k, v in top]
        notes.append(f"Jev unsure which modifier is meant ({_fmt_top(named)})")
    return keys[choice]["key"], notes


def _prepare_stack(cfg, request, step, args, usage, report):
    obj = (args.get("object") or "").strip()
    if obj in ("@last", "@active", ""):
        return args, []
    key, notes = _pick_stack_item(cfg, request, step, obj, args.get("modifier", ""), usage,
                                  report)
    return dict(args, owner=key), notes


def _stack_item(a):
    """(object, 'modifier' | 'constraint', the live modifier or constraint) for a stack tool."""
    key = a.get("owner", "")
    if not key:
        owners = _stack_owners(a["object"].name)
        q = set(_tokens(a.get("modifier", "")))
        fits = [o for o in owners if q & set(_tokens(o["label"]))] or \
            (owners if len(owners) == 1 else [])
        if len(fits) != 1:
            raise ToolError(f"Can't tell which modifier '{a.get('modifier', '')}' is on "
                            f"'{a['object'].name}'")
        key = fits[0]["key"]
    obj_name, kind, name = _owner_parts(key)
    _, target = _owner_target(key)
    return _find_object(obj_name), kind, target


_STACK_PARAMS = {
    "object": P_obj("the object the modifier is on"),
    "modifier": P_str("which modifier, in the user's words: its kind or its name ('bevel', "
                      "'the subdivision', 'geometry nodes', 'Mirror.001')"),
    "owner": P_internal("which modifier (found while planning)"),
}


@tool("remove_modifier", "adjust", "modifier_stack",
      "Remove ONE modifier (or constraint) from an object: take off the bevel, delete the "
      "subdivision, remove the geometry nodes. The mesh itself is not changed.",
      params=dict(_STACK_PARAMS), destructive="remove a modifier or constraint",
      prepare=_prepare_stack)
def t_remove_modifier(a, st):
    o, kind, item = _stack_item(a)
    name = item.name
    words = _type_words(item)
    (o.modifiers if kind == "modifier" else o.constraints).remove(item)
    _view_layer().update()
    return f"Removed the {words} '{name}' from '{o.name}'", a["object"]


@tool("apply_modifier", "adjust", "modifier_stack",
      "APPLY one modifier: make its effect a permanent part of the mesh and take the modifier "
      "off (bake in the bevel, apply the mirror, make the geometry-nodes result real mesh).",
      params=dict(_STACK_PARAMS),
      confirm="Applying a modifier is permanent: the mesh changes and the modifier is gone",
      prepare=_prepare_stack)
def t_apply_modifier(a, st):
    o, kind, item = _stack_item(a)
    if kind != "modifier":
        raise ToolError("Only modifiers can be applied, not constraints")
    name, words = item.name, _type_words(item)
    if o.data is not None and o.data.users > 1:
        raise ToolError(f"'{o.name}' shares its mesh with {o.data.users - 1} other object(s); "
                        "Blender can't apply a modifier to shared mesh data")
    ensure_object_mode()
    before = len(o.data.polygons) if o.type == 'MESH' else 0
    try:
        with _override(active=o, selected=[o]):
            bpy.ops.object.modifier_apply(modifier=name)
    except RuntimeError as e:
        raise ToolError(f"Blender couldn't apply '{name}': {str(e).strip().splitlines()[-1]}")
    after = len(o.data.polygons) if o.type == 'MESH' else 0
    return (f"Applied the {words} '{name}' to '{o.name}' ({before:,} → {after:,} faces); it is "
            "now part of the mesh"), a["object"]


@tool("move_modifier", "adjust", "modifier_stack",
      "Change the ORDER of an object's modifiers: move one to the top (first), to the bottom "
      "(last), or one place up or down. Order matters: each modifier works on the result of "
      "the ones above it.",
      params=dict(_STACK_PARAMS, where=P_choice(
          "where the modifier goes in the stack",
          {"first": "To the top: it works first, on the original mesh.",
           "last": "To the bottom: it works last, on the result of all the others.",
           "up": "One place up (earlier).", "down": "One place down (later)."}, "first")),
      prepare=_prepare_stack)
def t_move_modifier(a, st):
    o, kind, item = _stack_item(a)
    if kind != "modifier":
        raise ToolError("Only modifiers have an order to change")
    mods = list(o.modifiers)
    i = mods.index(item)
    j = {"first": 0, "last": len(mods) - 1, "up": max(0, i - 1),
         "down": min(len(mods) - 1, i + 1)}[a["where"]]
    if i != j:
        o.modifiers.move(i, j)
    _view_layer().update()
    return (f"'{item.name}' is now modifier {j + 1} of {len(mods)} on '{o.name}': "
            + " → ".join(m.name for m in o.modifiers)), a["object"]


# --- geometry nodes: what a setup is, what it produces, what is wrong with it -------------------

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



# --- what an object is made of: a dossier for the planner -------------------------------------
# The planner used to see one line per object (name, type, position). The dossier is what a
# person reads off Blender before texturing something: how big it is, which meshes it has,
# which of them are outer skin, what each is made of (materials, loose pieces, sections), the
# names its author left (materials, images, vertex groups), its UV maps, modifiers, rig and
# animation. All of it is computed from the file, nothing is guessed.
MAX_DOSSIERS = 12


def _uv_health(o):
    """The state of a mesh's active UV map in a few words ('' if there is none or it can't be
    read): how much of the texture square it fills, whether it is collapsed, overlapping or
    outside the square, and how evenly it is scaled. Measured, and fast enough (numpy, no
    bmesh) to be part of what the planner reads about every mesh."""
    me = o.data
    layer, n = me.uv_layers.active, len(me.polygons)
    if layer is None or not n or n > 400_000:
        return ""
    import numpy as np
    try:
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        layer.data.foreach_get("uv", uv)
        start = np.empty(n, dtype=np.int32)
        total = np.empty(n, dtype=np.int32)
        area3 = np.empty(n, dtype=np.float32)
        me.polygons.foreach_get("loop_start", start)
        me.polygons.foreach_get("loop_total", total)
        me.polygons.foreach_get("area", area3)
    except (RuntimeError, TypeError, ValueError):
        return ""
    if n > 1 and not bool(np.all(np.diff(start) > 0)):
        return ""
    uv = uv.reshape(-1, 2).astype(np.float64)
    nxt = np.arange(len(uv)) + 1
    nxt[start + total - 1] = start
    cross = uv[:, 0] * uv[nxt, 1] - uv[nxt, 0] * uv[:, 1]
    a = np.abs(np.add.reduceat(cross, start)) / 2
    surface = float(area3.sum())
    if surface <= 0:
        return ""
    flat = float(area3[a < 1e-10].sum()) / surface
    if flat > 0.5:
        return (f"UNUSABLE: {flat:.0%} of the surface is squeezed to a point or a line in it, "
                "so an image texture can't show there; it needs unwrapping")
    off = ((uv < -1e-4) | (uv > 1.0001)).any(axis=1).astype(np.int8)
    outside = float(area3[np.maximum.reduceat(off, start) > 0].sum()) / surface
    used = float(a.sum())
    ok = (area3 > 1e-12) & (a >= 1e-10)
    ratio = a[ok] / area3[ok]
    cv = float(ratio.std() / ratio.mean()) if len(ratio) and ratio.mean() > 0 else 0.0
    words = [f"fills {used:.0%} of the texture square" if used <= 1.05 else
             f"its faces add up to {used:.1f}x the texture square, so they overlap or repeat "
             "the texture"]
    if outside > 0.02:
        words.append(f"{outside:.0%} of the surface lies outside the 0-1 square")
    if flat > 0.02:
        words.append(f"{flat:.0%} of the surface has no area in it")
    words.append("evenly scaled" if cv < 0.35 else "unevenly scaled" if cv < 0.8 else
                 "very unevenly scaled (textures will look stretched)")
    return ", ".join(words)


def _mesh_data_line(o):
    """The mesh-data facts of one mesh that matter for texturing and UV work."""
    me = o.data
    bits = [f"{len(me.polygons):,} faces"]
    if me.uv_layers:
        try:
            health = _uv_health(o)
        except Exception:
            traceback.print_exc()
            health = ""
        active = me.uv_layers.active.name if me.uv_layers.active else ""
        bits.append("UV map" + ("s" if len(me.uv_layers) > 1 else "") + " " +
                    ", ".join(f"'{l.name}'" for l in me.uv_layers[:3]) +
                    (f" ({'the active one, ' + repr(active) + ', ' if len(me.uv_layers) > 1 else ''}"
                     f"{health})" if health else ""))
    else:
        bits.append("NO UV map")
    slots = [m.name for m in me.materials if m is not None]
    if len(slots) > 1:
        bits.append(f"{len(slots)} materials (" + ", ".join(f"'{n}'" for n in slots[:4]) +
                    ("…" if len(slots) > 4 else "") + ")")
    if o.vertex_groups:
        bits.append(f"{len(o.vertex_groups)} vertex groups (" +
                    ", ".join(f"'{g.name}'" for g in o.vertex_groups[:5]) +
                    ("…" if len(o.vertex_groups) > 5 else "") + ")")
    if o.modifiers:
        bits.append("modifiers: " + ", ".join(m.type.lower() for m in o.modifiers[:4]))
    if me.shape_keys is not None:
        bits.append(f"{len(me.shape_keys.key_blocks)} shape keys")
    if me.color_attributes:
        bits.append("has vertex colours")
    return f"{o.name}: " + "; ".join(bits)


def _object_dossier(top):
    """Plain-text description of one top-level object and what it is made of ('' if it has no
    mesh). Main thread."""
    meshes = _part_meshes(top)
    if not meshes:
        return ""
    lo, hi = _hierarchy_bbox(top)
    size = hi - lo
    nf = sum(len(o.data.polygons) for o in meshes)
    head = (f"{top.name}: {size.x:.2f} x {size.y:.2f} x {size.z:.2f} m, {nf:,} faces in "
            f"{len(meshes)} mesh{'es' if len(meshes) != 1 else ''}")
    notes = []
    if top.type == 'ARMATURE':
        notes.append("rigged as a vehicle" if top.get("v12_rig") else "has an armature")
    elif any(m.type == 'ARMATURE' for o in meshes for m in o.modifiers):
        notes.append("deformed by an armature")
    if any(getattr(o.animation_data, "action", None) is not None
           for o in [top, *top.children_recursive] if o.animation_data):
        notes.append("animated")
    if any(ORIG_KEY in o.keys() for o in meshes):
        notes.append("V12 has changed its materials (the originals can be restored)")
    if any(m is not None and m.get("v12_stripes") for o in meshes for m in o.data.materials):
        notes.append("has V12 stripes")
    lines = [head + (" (" + "; ".join(notes) + ")" if notes else "")]
    try:
        regions = _part_regions(top)
    except Exception:
        traceback.print_exc()
        regions = []
    if regions:
        kind = "parts" if any(r.get("of") for r in regions) else \
            "meshes" if len(meshes) > 1 else \
            {"slot": "materials", "piece": "separate pieces", "seg": "sections of one surface",
             "group": "vertex groups"}.get(
                regions[0]["id"].partition("#")[2].rstrip("0123456789"), "parts")
        # matching parts (4 tyres, 40 bolts) are one line, like the choices Jev gets
        groups = sorted(_matching_groups(regions),
                        key=lambda g: -sum(_region_area(m) for m in g["members"]))
        lines.append(f"  Its parts ({len(regions)} {kind}"
                     + (f", {len(groups)} kinds" if len(groups) != len(regions) else "") + "):")
        for g in groups[:8]:
            d = _group_desc(g["members"])
            if len(d) > 320:  # shorten the measurements, never what it currently looks like
                facts, sep, look = d.partition("; currently ")
                d = facts[:max(120, 318 - len(sep) - len(look))] + "…" + sep + look
            lines.append("  - " + d)
        if len(groups) > 8:
            lines.append(f"  - … and {len(groups) - 8} smaller kinds")
    else:
        o = meshes[0]
        m = _majority_material(o)
        look = (_material_desc(o, short=True, mat=m) + _material_names(m)) if m else \
            "no material"
        lines.append(f"  One piece that doesn't split into parts; currently {look}")
    lines.append("  Mesh data: " + " | ".join(_mesh_data_line(o) for o in meshes[:5])
                 + (f" | … {len(meshes) - 5} more" if len(meshes) > 5 else ""))
    try:
        lines += _modifier_lines(meshes)
    except Exception:
        traceback.print_exc()
    return "\n".join(lines)


def _focus_names(scene, text, limit=3):
    """Which objects a request or step is about: the ones it names; else the selected or
    active one; else the only one there is."""
    dossiers = scene.get("_dossier") or {}
    if not dossiers:
        return []
    low = " " + re.sub(r"[^a-z0-9]+", " ", (text or "").lower()) + " "
    hits = []
    for key, d in dossiers.items():
        name = re.sub(r"[^a-z0-9]+", " ", key).strip()
        words = [w for w in name.split() if len(w) >= 3 and not w.isdigit()]
        if f" {name} " in low:
            hits.append((0, key))
        elif words and all(f" {w}" in low for w in words):
            hits.append((1, key))
        elif any(f" {w} " in low or f" {w}s " in low for w in words):
            hits.append((2, key))
    if hits:
        return [k for _, k in sorted(hits)][:limit]
    top_of = scene.get("_top_of", {})
    chosen = [top_of.get(n.lower()) for n in
              ([scene.get("active_object")] if scene.get("active_object") else []) +
              list(scene.get("selected") or [])]
    chosen = list(dict.fromkeys(k for k in chosen if k in dossiers))
    if chosen:
        return chosen[:limit]
    return list(dossiers)[:1] if len(dossiers) == 1 else []


def _dossier_text(scene, text, limit=3):
    names = _focus_names(scene, text, limit)
    if not names:
        return ""
    return ("\n\nWhat the objects this is about are made of (measured from the file):\n" +
            "\n".join(scene["_dossier"][n] for n in names))


def render_object_look(top, res=512):
    """Main thread. One picture of the object ALONE as it looks now (its own materials and
    textures, evenly lit), from the front-left and above: so a model that can see gets to
    look at what it is planning for. The user's scene, view and data are not touched."""
    meshes = _part_meshes(top)
    if not meshes:
        return None
    tmp = bpy.data.scenes.new("V12 Look")
    world = cam_data = cam = None
    linked, lent = [], []
    try:
        for o in meshes:
            tmp.collection.objects.link(o)
            linked.append(o)
        lent = _lend_true_colors({sl.material for o in meshes for sl in o.material_slots
                                  if sl.material})
        lo, hi = _hierarchy_bbox(top)
        center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.01)
        world = bpy.data.worlds.new("V12 Look")
        world.color = (0.75, 0.75, 0.78)
        tmp.world = world
        tmp.render.engine = 'BLENDER_WORKBENCH'
        sh = tmp.display.shading
        sh.light, sh.color_type = 'STUDIO', 'TEXTURE'
        sh.show_object_outline, sh.show_cavity = False, True
        tmp.render.resolution_x = tmp.render.resolution_y = int(res)
        tmp.render.resolution_percentage = 100
        tmp.render.film_transparent = False
        tmp.render.image_settings.file_format = 'PNG'
        tmp.render.image_settings.color_mode = 'RGB'
        cam_data = bpy.data.cameras.new("V12 Look")
        cam = bpy.data.objects.new("V12 Look", cam_data)
        tmp.collection.objects.link(cam)
        tmp.camera = cam
        cam_data.lens = 50
        dist = radius / math.sin(0.85 * math.atan(cam_data.sensor_width / (2 * cam_data.lens)))
        cam_data.clip_start = max(0.001, (dist - radius * 1.5) * 0.5)
        cam_data.clip_end = dist + radius * 4
        _place_and_aim(cam, center + _dir_vector(-40, 30) * dist, center)
        folder = os.path.join(_views_dir(), "parts")
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, f"{_safe_name(top.name)}_look.png")
        tmp.render.filepath = path
        with _override():
            bpy.ops.render.render(write_still=True, scene=tmp.name)
        with open(path, "rb") as f:
            return {"label": f"'{top.name}' alone, as it looks now, from the front-left and "
                             "above", "path": path,
                    "b64": base64.b64encode(f.read()).decode("ascii")}
    finally:
        _return_colors(lent)
        for o in linked:
            try:
                tmp.collection.objects.unlink(o)
            except RuntimeError:
                pass
        if cam is not None:
            bpy.data.objects.remove(cam, do_unlink=True)
        if cam_data is not None:
            bpy.data.cameras.remove(cam_data)
        bpy.data.scenes.remove(tmp)
        if world is not None:
            bpy.data.worlds.remove(world)


def _planner_look(cfg, scene, prompt, report):
    """A picture of the object the request is about, for a planner that can see ([] if that
    is off, there is no clear object, or it can't be rendered)."""
    if not cfg.get("vision_planner", True) or not cfg.get("part_views", True):
        return [], ""
    names = _focus_names(scene, prompt, 1)
    if not names:
        return [], ""
    name = (scene.get("_parts", {}).get(names[0]) or {}).get("name") or \
        next((n for n in scene.get("_all_names", []) if n.lower() == names[0]), None)
    if not name:
        return [], ""
    res = int(min(640, max(320, cfg.get("view_res", 768))))

    def render():
        top = bpy.data.objects.get(name)
        return render_object_look(top, res) if top is not None else None
    try:
        if report:
            report(f"Rendering '{name}' for the planner to look at…")
        view = _call_on_main(render)
    except Exception as e:
        log(f"VIEW the look of '{name}' couldn't be rendered ({type(e).__name__}: {e})")
        return [], ""
    if not view:
        return [], ""
    return [view["b64"]], f"\n\nThe picture shows {view['label']}."


def _outliner_lines(sc, limit=14):
    """The collection tree as the Outliner shows it, one line per collection that holds
    anything: 'Props > Kitchen: 12 objects (hidden in renders)'. [] for a file that only has
    the default collection."""
    lines = []

    def walk(col, path, shut):
        for c in col.children:
            here = path + [c.name]
            off = shut or c.hide_render
            n = len(c.objects)
            if n and len(lines) < limit:
                lines.append(" > ".join(here) + f": {n} object{'s' if n != 1 else ''}"
                             + (" (hidden in renders)" if off else ""))
            walk(c, here, off)
    walk(sc.collection, [], False)
    if len(lines) == 1 and not sc.collection.objects and "hidden" not in lines[0]:
        return []  # everything in one collection: nothing to tell
    if sc.collection.objects and lines:
        n = len(sc.collection.objects)
        lines.insert(0, f"(not in any collection): {n} object{'s' if n != 1 else ''}")
    return lines


def _world_words(sc):
    """What lights the scene besides its lamps: the world's colour or sky picture."""
    w = sc.world
    if w is None:
        return "none (black background, no light from the surroundings)"
    nt = getattr(w, "node_tree", None)
    if nt is not None:
        for n in nt.nodes:
            if n.type == 'TEX_ENVIRONMENT' and n.image is not None and any(
                    o.is_linked for o in n.outputs):
                return f"sky picture '{n.image.name}'"
            if n.type == 'TEX_SKY' and any(o.is_linked for o in n.outputs):
                return "procedural sky"
        bg = next((n for n in nt.nodes if n.type == 'BACKGROUND'), None)
        if bg is not None and not bg.inputs["Color"].is_linked:
            c = bg.inputs["Color"].default_value
            return (f"plain {_color_name(c[:3])} background, strength "
                    f"{bg.inputs['Strength'].default_value:g}")
        return "custom world nodes"
    return f"plain {_color_name(tuple(w.color))} background"


def scene_snapshot():
    """Capture what the planner needs. Main thread only. Big imported models can have hundreds
    of parts, so rigs, cameras and lights always come first, each top-level object is listed
    once with a count of its parts, and only then are single parts added (up to a cap).
    '_all_names' is for code checks only and is never sent to a model."""
    sc, vl = _scene(), _view_layer()
    allo = list(sc.objects)

    def entry(o):
        e = {"name": o.name, "type": o.type.lower(),
             "location": [round(x, 2) for x in o.matrix_world.translation]}
        where = [c.name for c in o.users_collection if c != sc.collection]
        if where:
            e["collection"] = where[0]
        try:
            unseen = [w for w, off in (("viewport", o.hide_get() or o.hide_viewport),
                                       ("renders", o.hide_render)) if off]
        except RuntimeError:
            unseen = []
        if unseen:
            e["hidden"] = " and ".join(unseen)
        if o.type == 'LIGHT':
            e["detail"] = f"{o.data.type.lower()} light, strength {o.data.energy:g}"
        elif o.type == 'CAMERA':
            e["detail"] = f"{o.data.lens:g} mm" + (", the active camera" if sc.camera == o
                                                   else "")
        elif o.type == 'EMPTY' and o.instance_type == 'COLLECTION' and o.instance_collection:
            e["detail"] = f"an instance of the collection '{o.instance_collection.name}'"
        if o.get("v12_stripe_frame"):
            e["note"] = ("only a guide for nudging the stripes sideways or along; moving it "
                         "does NOT change which surfaces are striped. To fix stripes, add them "
                         "again")
        return e
    kind = {'ARMATURE': 0, 'CAMERA': 1, 'LIGHT': 2}
    tops = sorted((o for o in allo if _is_top(o) or o.type in kind),
                  key=lambda o: kind.get(o.type, 3))
    owner = {}  # each part belongs to its nearest top-level ancestor
    for o in allo:
        if _is_top(o) or o.type in kind:
            continue
        p = o.parent
        while p is not None and not _is_top(p):
            p = p.parent
        if p is not None:
            owner.setdefault(p.name, []).append(o)
    listed, objs = set(), []
    for o in tops:
        e = entry(o)
        parts = owner.get(o.name, [])
        if parts:
            e["parts"] = len(parts)
            e["part_examples"] = [c.name for c in parts[:6]]
            pm = [c for c in parts if c.type == 'MESH' and not c.get("v12_base_piece")
                  and len(c.data.polygons)]
            if 2 <= len(pm) <= 12:  # what each piece is, geometrically: outer shell or hidden
                try:
                    sv = _skin_survey(pm)
                    sh = _skin_shares(sv) if sv else {}
                    e["pieces"] = [f"{c.name} = {_skin_words(*sh[c.name])}" for c in pm
                                   if c.name in sh]
                except Exception:
                    traceback.print_exc()
        objs.append(e)
        listed.add(o.name)
    cap = max(80, len(objs))
    for o in allo:
        if len(objs) >= cap:
            break
        if o.name not in listed:
            objs.append(entry(o))
            listed.add(o.name)
    rigs = []
    for a in (o for o in allo if o.type == 'ARMATURE' and o.get("v12_rig")):
        try:
            info = json.loads(a["v12_rig"])
        except ValueError:
            continue
        keyed = [w for w, path in (("steering", STEER_PATH), ("driving", DIST_PATH))
                 if _fcurve(a, path, -1) is not None]
        rigs.append({"rig": a.name, "vehicle": info.get("vehicle"),
                     "wheels": [w["bone"] for w in info.get("wheels", [])],
                     "steering_bones": bool(info.get("steering")),
                     "animated": ", ".join(keyed) or "not yet",
                     "how_to_animate": f"one step per motion, e.g. 'Animate {a.name} steering "
                                       f"left, then right' or 'Drive {a.name} 10 m forward'"})
    active = vl.objects.active
    selected = [o.name for o in vl.objects if o.select_get()][:20]
    parts, top_of = {}, {}
    for o in allo:
        t = _top_level(o)
        top_of[o.name.lower()] = t.name.lower()
    for t in [o for o in allo if o.parent is None][:40]:
        try:
            cands = _part_candidates(t)
        except Exception:
            traceback.print_exc()
            cands = []
        if cands:
            parts[t.name.lower()] = {"name": t.name, "cands": cands}
    dossier = {}
    for t in [o for o in allo if o.parent is None][:40]:
        if len(dossier) >= MAX_DOSSIERS:
            break
        try:
            d = _object_dossier(t)
        except Exception:
            traceback.print_exc()
            d = ""
        if d:
            dossier[t.name.lower()] = d
    out = {"active_object": active.name if active else None, "selected": selected,
           "object_count": len(allo), "objects": objs, "_dossier": dossier,
           "outliner": _outliner_lines(sc), "world": _world_words(sc),
           "frame_range": [sc.frame_start, sc.frame_end], "fps": round(_fps(), 3),
           "render_engine": sc.render.engine, "render": _render_words(sc),
           "_all_names": [o.name for o in allo],
           "_parts": parts, "_top_of": top_of}
    if rigs:
        out["vehicle_rigs"] = rigs
    if len(objs) < len(allo):
        out["note"] = (f"{len(allo) - len(objs)} more objects are parts of the listed ones and "
                       "aren't shown")
    return out


def _llm_scene(scene, limit=40):
    """The snapshot as models see it: code-only keys removed and one short line per object
    (JSON with coordinate arrays costs the local model ~3x the tokens)."""
    out = {k: v for k, v in scene.items() if not k.startswith("_") and k not in
           ("objects", "note") and not (k == "outliner" and not v)
           and not (k == "render_engine" and scene.get("render"))}
    lines = []
    for o in scene["objects"][:limit]:
        line = f"{o['name']} ({o['type']}"
        if o.get("parts"):
            line += f", {o['parts']} parts, e.g. " + ", ".join(o.get("part_examples", [])[:3])
        if o.get("detail"):
            line += ", " + o["detail"]
        loc = ", ".join(f"{x:g}" for x in o["location"])
        lines.append(line + f") at ({loc})"
                     + (f", in collection '{o['collection']}'" if o.get("collection") and
                        scene.get("outliner") else "")
                     + (f", HIDDEN in {o['hidden']}" if o.get("hidden") else "")
                     + (f" [{o['note']}]" if o.get("note") else "")
                     + ("; its pieces: " + "; ".join(o["pieces"]) if o.get("pieces") else ""))
    out["objects"] = lines
    hidden = scene.get("object_count", len(scene["objects"])) - len(lines)
    if hidden > 0:
        out["note"] = (f"{hidden} more objects aren't listed (mostly parts of the listed "
                       "ones); any object name the user gives still exists")
    return out


def _tools_in(subsystem, category=None):
    return {n: t["description"] for n, t in TOOLS.items()
            if t["subsystem"] == subsystem and (category is None or t["category"] == category)}


class _NoFit(StepBlocked):
    """Jev found nothing that fits below the level it chose: try another branch."""


MAX_REROUTES = 2
_SCOPE = ("Route THIS STEP by its own words ('this_step'). The user's request is context only: "
          "other steps of the plan handle the rest of it. ")


def jev_route(cfg, prompt, instr, scene, usage, exclude=()):
    """Three-tier routing with backtracking. Returns (tool_name, min_confidence, route_lines).

    If Jev is torn between two areas or categories (both plausible, together likely), it
    chooses directly among the concrete tools of both instead of blocking the step. If the
    branch it chose turns out to have no tool for the step ('unsupported' one level down),
    Jev is told so and asked again without that branch, up to MAX_REROUTES times; a step that
    needed this is never run without the user's OK.
    """
    state = {"user_request": prompt, "this_step": instr,
             "scene_objects": [f"{o['name']} ({o['type']}"
                               + (f", {o['parts']} parts" if o.get("parts") else "") + ")"
                               for o in scene["objects"]][:40]}
    if scene.get("vehicle_rigs"):
        state["vehicle_rigs"] = [f"{r['rig']} rigs {r['vehicle']} (wheels "
                                 f"{', '.join(r['wheels'])})" for r in scene["vehicle_rigs"]]
    route, confs, rerouted = [], [], []

    def tools_in(sub, cat=None):  # minus tools that already turned this step down
        return {k: v for k, v in _tools_in(sub, cat).items() if k not in exclude}

    def ask(label, instructions, options, fallible):
        """Returns (choice, None) when confident, or (None, top-two options) when split.
        fallible: 'unsupported' here means the branch above was wrong (raise _NoFit)."""
        # Always ask, even with a single option: "unsupported" must stay on the table, or a
        # step like "move the camera" gets forced onto the only camera tool ("add camera").
        crit = dict(options)
        crit["unsupported"] = UNSUPPORTED
        ans = jev_ask(cfg, state, {"q": {"type": "choice", "instructions": _SCOPE + instructions,
                                         "criteria": crit}}, usage)
        choice, conf, top = _choice_result(ans.get("q", {}))
        route.append(f"{label}: {choice} {conf:.0%}  [{_fmt_top(top)}]")
        if choice == "unsupported" or choice not in options:
            raise (_NoFit if fallible else StepBlocked)(
                f"No tool covers this step yet ({label}: {_fmt_top(top)})")
        if conf >= cfg["reject"]:
            confs.append(conf)
            return choice, None
        # A close second 'unsupported' means this branch may be the wrong one: look elsewhere,
        # as a clear 'unsupported' does (0.21.1: 'set the device to GPU' stopped at the
        # render preset, 56% against 44%, and the setting tool was never asked).
        p_none = dict(top).get("unsupported", 0.0)
        if fallible and p_none >= 0.25 and "unsupported" in [k for k, _ in top[:2]]:
            raise _NoFit(f"Probably no tool here ({label}: {_fmt_top(top)})")
        pair = [k for k, _ in top[:2] if k in options]
        if len(pair) == 2 and sum(pv for _, pv in top[:2]) >= 0.85:
            return None, pair
        raise StepBlocked(f"Too unclear to route ({label}: {_fmt_top(top)}). "
                          "Rephrase this step more specifically.")

    def flat(pair_label, tools):
        tname, _ = ask(f"tool across {pair_label}", "Which tool performs exactly this step?",
                       tools, True)
        if tname is None:
            raise StepBlocked(f"Too unclear to route even among the tools of {pair_label}. "
                              "Rephrase this step more specifically.")
        return tname

    def tried_note(tried, what):
        return (f" (Already checked: {', '.join(repr(t) for t in tried)} has no tool for this "
                f"step, so pick another {what}, or 'unsupported'.)" if tried else "")

    def in_subsystem(sub):
        tried = []
        while True:
            cats = {k: v for k, v in CATEGORIES[sub].items() if k not in tried and
                    tools_in(sub, k)}
            if not cats:
                raise _NoFit(f"No kind of {sub} operation fits this step")
            cat, pair = ask("category", f"Within {sub}, which kind of operation is this step?"
                            + tried_note(tried, "kind"), cats, True)
            if pair:
                return flat(" + ".join(pair), {**tools_in(sub, pair[0]),
                                               **tools_in(sub, pair[1])})
            try:
                tname, pair = ask("tool", "Which tool performs exactly this step?",
                                  tools_in(sub, cat), True)
            except _NoFit:
                if len(rerouted) >= MAX_REROUTES:
                    raise
                rerouted.append(f"{sub}/{cat}")
                route.append(f"  ↳ '{sub}/{cat}' has no tool for this step; asking again")
                tried.append(cat)
                continue
            if pair:
                raise StepBlocked(f"Unsure between {pair[0]} and {pair[1]} for this step. "
                                  "Rephrase it more specifically.")
            return tname

    tried_subs = []
    while True:
        subs = {k: v for k, v in SUBSYSTEMS.items() if k not in tried_subs and tools_in(k)}
        sub, pair = ask("subsystem", "Which area of Blender handles this step of the request?"
                        + tried_note(tried_subs, "area"), subs, False)
        try:
            if pair:
                tname = flat(" + ".join(pair), {**tools_in(pair[0]), **tools_in(pair[1])})
            else:
                tname = in_subsystem(sub)
            break
        except _NoFit as e:
            if pair or len(rerouted) >= MAX_REROUTES:
                raise StepBlocked(str(e) + (f"; also tried {', '.join(rerouted)}"
                                            if rerouted else ""))
            rerouted.append(sub)
            route.append(f"  ↳ nothing in '{sub}' fits this step; asking again")
            tried_subs.append(sub)
    conf = min(confs) if confs else 1.0
    if rerouted:  # Jev's first branch was wrong: never auto-run on the second guess
        conf = min(conf, cfg["auto"] - 0.01)
        route.append(f"re-routed after: {', '.join(rerouted)}")
    return tname, conf, route


_PART_SPLIT = re.compile(r"\s*(?:[;.!?]+\s+|,\s*(?:and\s+|then\s+)?|\s+and\s+then\s+|"
                         r"\s+then\s+|\s+and\s+(?:also\s+)?)", re.IGNORECASE)


def request_parts(prompt):
    """The request cut at 'and', 'then', commas and full stops: 'Get a model of a car and rig
    it' -> ['Get a model of a car', 'rig it']. Cuts can fall inside a description ('red and
    blue'); Jev decides which parts are separate actions, so those are harmless."""
    parts = [" ".join(x.split()).strip(" ,.;") for x in _PART_SPLIT.split(prompt or "")]
    parts = [x for x in parts if len(x) > 1]
    return parts[:8] if len(parts) > 1 else []


def check_steps(cfg, prompt, steps, usage, parts=None):
    """Returns (indexes of steps that combine actions, P(steps cover the whole request),
    parts of the request that are separate actions no step carries out)."""
    parts = request_parts(prompt) if parts is None else parts
    qs = {f"multi_{i}": {"type": "noul", "instructions":
                         f"Does step {i + 1} ('{st}') ask for more than one separate action, "
                         "such as creating something AND also resizing, moving, coloring or "
                         "aiming it? Building a whole object from parts, or arranging a group "
                         "of cameras or lights, counts as ONE action."}
          for i, st in enumerate(steps)}
    qs["coverage"] = {"type": "noul", "instructions":
                      "Do these steps together do everything the request asks for, without "
                      "leaving any part of it out?"}
    for j, part in enumerate(parts):
        qs[f"done_{j}"] = {"type": "noul", "instructions":
                           f"The request contains the words '{part}'. Does one of the steps "
                           "actually carry this out? Finding or creating an object is NOT "
                           "the same as rigging, animating, coloring or moving it."}
        if j:  # the first piece always starts an action
            qs[f"act_{j}"] = {"type": "noul", "instructions":
                              f"The request was cut into pieces at 'and', commas and 'then'. "
                              f"Is the piece '{part}' an action of its own, with its own verb "
                              "(like 'rig it' or 'make it red'), rather than words that "
                              f"continue the piece before it, '{parts[j - 1]}' (like "
                              "'transforms from the vehicle' continuing 'reset all the "
                              "animations', or 'blue cube' continuing 'make a red')?"}
    state = {"request": prompt, "steps": [f"{i + 1}. {x}" for i, x in enumerate(steps)]}
    answers, items = {}, list(qs.items())
    for k in range(0, len(items), 8):  # keep each request small
        answers.update(jev_ask(cfg, state, dict(items[k:k + 8]), usage))

    def p(key, default):
        return float(answers.get(key, {}).get("noul", default))
    multi = [i for i in range(len(steps)) if p(f"multi_{i}", 0.0) >= 0.6]
    # glue pieces that only continue the one before back onto it ('reset the animations' +
    # 'transforms from the vehicle' -> one action), then report actions some step misses
    groups = []
    for j, part in enumerate(parts):
        if j and p(f"act_{j}", 0.0) < 0.5 and groups:
            groups[-1][0] += " and " + part
            groups[-1][1].append(j)
        else:
            groups.append([part, [j]])
    missing = [text for text, idx in groups if any(p(f"done_{j}", 1.0) < 0.5 for j in idx)]
    return multi, p("coverage", 1.0), missing


_WAIT = re.compile(r"^\s*(?:then\s+)?(?:wait|pause|hold(?:\s+(?:it|still|there|the\s+\w+))?|"
                   r"stay|keep\s+\w+)\b[^.]*?\b(\d+(?:\.\d+)?)\s*(?:s\b|secs?\b|seconds?\b|"
                   r"frames?\b)", re.IGNORECASE)


def _fold_waits(steps):
    """'Wait for 5 seconds' isn't an action: fold it into the step before it as timing
    ('…, then hold for 5 seconds'), or into the next one if it comes first."""
    out, pending = [], ""
    for st_ in steps:
        m = _WAIT.match(st_)
        if m and len(st_) < 80:
            what = st_.strip().rstrip(".")
            what = what[:1].lower() + what[1:]
            if out:
                out[-1] = out[-1].rstrip(".") + f", then {what}"
            else:
                pending = pending or f"{what[:1].upper() + what[1:]} first, then "
            continue
        out.append(pending + st_[:1].lower() + st_[1:] if pending else st_)
        pending = ""
    return out or steps


_STEPS_SCHEMA = {"type": "object", "properties": {"steps": {
    "type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 12}},
    "required": ["steps"]}


def _decompose_user(scene, prompt):
    return (f"Scene: {json.dumps(_llm_scene(scene))}{_dossier_text(scene, prompt)}"
            f"\n\nRequest: {prompt}")


def _fill_user(tname, tdef, llm_params, scene, earlier, prompt, instr):
    return (f"Tool: {tname} — {tdef['description']}\nArguments:\n" +
            "\n".join(_param_doc(k, s) for k, s in llm_params.items()) +
            f"\n\nScene: {json.dumps(_llm_scene(scene))}"
            f"{_dossier_text(scene, instr, 2)}\nEarlier steps in this plan:\n" +
            ("\n".join(earlier) or "(none)") +
            f"\n\nFull request: {prompt}\nThis step: {instr}")


def _fill_schema(llm_params):
    return {"type": "object", "properties": {k: _schema_for(s) for k, s in llm_params.items()},
            "required": list(llm_params)}


def build_plan(cfg, prompt, scene, report):
    usage = {"jev_calls": 0, "jev_tokens": 0, "llm_calls": 0, "llm_cost": 0.0}
    t0 = time.time()

    look, look_note = _planner_look(cfg, scene, prompt, report)
    report("Planner: splitting request into steps…")
    dec = llm_json(cfg, DECOMPOSE_SYSTEM + _capabilities_text(),
                   _decompose_user(scene, prompt) + look_note, _STEPS_SCHEMA, usage,
                   images=look or None, hard=True)
    steps = [str(s).strip() for s in (dec.get("steps") or []) if str(s).strip()][:12]
    if not steps:
        raise ServiceError("The planner returned no steps — try rephrasing.")

    # Jev checks the split: combined actions, and each part of the request left out.
    parts = request_parts(prompt)
    report("Jev: checking the steps…")
    multi, covered, missing = check_steps(cfg, prompt, steps, usage, parts)
    usage["checks"] = (f"combined: {[i + 1 for i in multi] or 'none'}, coverage {covered:.0%}"
                       + (f", missing: {missing}" if missing else ""))
    if multi or covered < 0.5 or missing:
        problems = []
        if multi:
            problems.append("These steps combine several actions and must each be split into "
                            "one action per step: " + "; ".join(f"step {i + 1} ('{steps[i]}')"
                                                                for i in multi))
        if missing:
            problems.append("No step does these parts of the request; add a step for each: " +
                            "; ".join(f"'{m}'" for m in missing))
        elif covered < 0.5:
            problems.append("The steps leave out part of the request. Add steps for everything "
                            "the request asks for.")
        report("Planner: fixing the steps…")
        dec = llm_json(cfg, DECOMPOSE_SYSTEM + _capabilities_text(),
                       _decompose_user(scene, prompt) + look_note + "\n\nYour previous steps:\n" +
                       "\n".join(f"{i + 1}. {x}" for i, x in enumerate(steps)) +
                       "\n\nProblems to fix:\n- " + "\n- ".join(problems), _STEPS_SCHEMA,
                       usage, images=look or None, hard=True)
        fixed = [str(x).strip() for x in (dec.get("steps") or []) if str(x).strip()][:12]
        if fixed:
            steps = fixed
            usage["checks"] += " -> replanned"
            if missing:
                report("Jev: checking the new steps…")
                _, _, missing = check_steps(cfg, prompt, steps, usage, missing)

    steps = _fold_waits(steps)

    # Still missing after the retry: add the user's own words as the step. Jev routes it
    # like any other step, and earlier steps tell the planner what 'it' refers to.
    added = {}
    for m in missing[:max(0, 12 - len(steps))]:
        added[len(steps)] = m
        steps.append(m[:1].upper() + m[1:])
    if added:
        usage["checks"] += f" -> added {len(added)} left-out part(s)"

    plan = route_steps(cfg, prompt, steps, scene, report, usage)
    for i, m in added.items():
        note = f"Added by V12: the planner left out '{m}' from your request"
        plan[i]["reason"] = note + ("; " + plan[i]["reason"] if plan[i]["reason"] else "")
        if plan[i]["status"] == "ready":
            plan[i]["status"] = "confirm"
    usage["seconds"] = round(time.time() - t0, 1)
    return {"plan": plan, "usage": usage}


_COLOR_WORDS = re.compile(
    r"\b(red|pink|rose|purple|violet|lilac|magenta|blue|navy|cyan|teal|turquoise|green|"
    r"emerald|lime|yellow|amber|gold(en)?|orange|brown|bronze|copper|black|white|grey|gray|"
    r"silver|beige|cream|smoky|smoked|tinted|tint|colou?red|frosted|"
    r"rojo|roja|rosa|rosado|morado|violeta|azul|celeste|verde|amarillo|ámbar|ambar|dorado|"
    r"naranja|marr[oó]n|caf[eé]|negro|negra|blanco|blanca|gris|plateado)\b", re.IGNORECASE)


def _guard_invented_tint(prompt, args, notes):
    """Glass takes its colour as a tint. If the user named no colour at all, a tint the
    planner filled in is invented (a 'perfume bottle' tempts it towards pink): make it clear."""
    if args.get("finish") == "glass" and isinstance(args.get("color"), list) and \
            not _COLOR_WORDS.search(prompt or ""):
        if any(abs(c - 1.0) > 0.03 for c in args["color"][:3]):
            notes.append("clear glass: your request names no tint, so the planner's "
                         f"{_color_name(args['color'])} tint was dropped")
        args["color"] = [1.0, 1.0, 1.0]


def _resolve_parts(cfg, prompt, instr, tdef, args, scene, usage, step, report, i):
    """Part words ('the bottle cap', 'the legs') -> real regions of the model, decided by Jev
    now, from colour-coded pictures of the candidates, so the plan shows what will change.
    Objects made earlier in this plan are resolved when the step runs instead."""
    notes = []
    for k, spec in tdef["params"].items():
        words = (args.get(k) or "").strip() if spec.get("part_of") else ""
        if not words:
            continue
        ref = (args.get(spec["part_of"]) or "").strip().lower()
        top = scene.get("_top_of", {}).get(ref, ref)
        entry = scene.get("_parts", {}).get(top)
        if not entry:
            if ref in scene.get("_top_of", {}):
                notes.append(f"'{args.get(spec['part_of'])}' is a single piece, so '{words}' "
                             "means all of it")
            else:
                notes.append(f"which part is '{words}' will be decided when it runs")
            continue
        cands = entry["cands"]
        if _all_members(cands) and not MEMBER_HINT.search(words):
            notes.append(f"'{entry['name']}' is {len(cands)} matching parts and '{words}' "
                         "doesn't single one out, so it means all of them")
            continue
        report(f"Rendering the parts of '{entry['name']}' for Jev (step {i + 1})…")
        cache = scene.setdefault("_marks", {})
        views = _marks_for(cfg, entry["name"], cands, cache)
        report(f"Jev: which part is '{words}' (step {i + 1})…")
        subs = scene.setdefault("_subparts", {})
        top_name = entry["name"]

        def sub(rid):
            if (top_name, rid) not in subs:
                def make():
                    t = bpy.data.objects.get(top_name)
                    return _part_candidates(t, rid) if t is not None else []
                subs[(top_name, rid)] = _call_on_main(make)
            return subs[(top_name, rid)]
        usage["_part_maybe"] = []
        try:
            ids, conf, top3, how, unsure, trail = resolve_part_deep(
                cfg, prompt, instr, words, cands, usage, views, sub,
                lambda cs, rid: _marks_for(cfg, top_name, cs, cache, only=rid), report)
        finally:
            maybe = usage.pop("_part_maybe", [])
        args["region"] = _region_string(ids)
        picked = trail[-1][1] if trail else [c for c in cands if set(c["ids"]) & set(ids)]
        desc = "; ".join(f"{c['color']}: {c['desc'].split('; currently')[0]}"
                         if how == "pictures" else c["desc"].split("; currently")[0]
                         for c in picked) or "the whole object"
        if trail:
            desc += " — " + ", then ".join(
                (f"singled out from {len(t[0]['ids'])} matching parts" if t[0].get("members")
                 else "found inside " + t[0]["desc"].split(" (")[0]) for t in trail)
        step["route"].append(f"part '{words}' ({how}): {args['region'] or 'whole'} {conf:.0%}"
                             f"  [{_fmt_top(top3)}]")
        notes.append(f"'{words}' = {desc} (Jev {conf:.0%}, from {how})")
        if conf < cfg["auto"] or unsure:
            also = "; ".join(
                (f"{c['color']}: " if how == "pictures" else "") +
                c["desc"].split("; currently")[0].split("; each ")[0].split(" (")[0]
                + f" (Jev {p:.0%})" for c, p in maybe[:2])
            notes.append(f"Jev unsure which part is '{words}'"
                         + (f" — it may also mean {also}; if so, name it in the request"
                            if also else ""))
    return notes


def route_steps(cfg, prompt, steps, scene, report, usage):
    """Route each step to a tool, fill its arguments, and gate it. `prompt` is always the
    user's own request, so safety checks (e.g. 'did they ask to delete?') use their words."""
    known = {n.lower() for n in scene.get("_all_names") or
             [o["name"] for o in scene["objects"]]}
    blocked_makers = {}  # name -> step number of a blocked step that would have created it
    plan = []
    for i, instr in enumerate(steps):
        step = {"instruction": instr, "tool": "", "args": {}, "status": "blocked",
                "reason": "", "confidence": 0.0, "route": []}
        plan.append(step)
        try:
            excluded, prior_route = [], []
            while True:
                report(f"Jev: routing step {i + 1}/{len(steps)}…")
                tname, conf, route = jev_route(cfg, prompt, instr, scene, usage, excluded)
                route = prior_route + route
                tdef = TOOLS[tname]
                step.update(tool=tname, confidence=conf, route=route)
                if excluded:
                    conf = min(conf, cfg["auto"] - 0.01)
                    step["confidence"] = conf
                notes = []
                back = next((ln for ln in route if ln.startswith("re-routed after: ")), None)
                if back:
                    notes.append(f"Jev's first choice ({back[17:]}) had no tool for this step, so "
                                 "it was routed again — check it")

                # Numeric / name arguments: local model, constrained by a JSON schema
                llm_params = {k: s for k, s in tdef["params"].items()
                              if s["kind"] not in ("choice", "internal")}
                raw = {}
                if llm_params:
                    report(f"Planner: arguments for step {i + 1}…")
                    earlier = [f"{j + 1}. {p['instruction']} -> {p['tool'] or 'blocked'} "
                               f"{json.dumps(p['args'])}" for j, p in enumerate(plan[:-1])]
                    user = _fill_user(tname, tdef, llm_params, scene, earlier, prompt, instr)
                    raw = llm_json(cfg, FILL_SYSTEM, user, _fill_schema(llm_params), usage,
                                   hard=any(s["kind"] == "parts" for s in llm_params.values()))

                # Discrete options: Jev, all in one batched request
                choice_params = {k: s for k, s in tdef["params"].items()
                                 if s["kind"] == "choice" and
                                 (s.get("when") is None or s["when"].search(instr))}
                if choice_params:
                    report(f"Jev: options for step {i + 1}…")
                    qs = {k: {"type": "choice", "instructions":
                              f"Decide for THIS step only ({s['desc']}). The other steps of the "
                              "plan already do the rest of the request, so pick what this step's "
                              "own words ask for.", "criteria": s["options"]}
                          for k, s in choice_params.items()}
                    others = [f"{j + 1}. {x}" for j, x in enumerate(steps) if j != i]
                    jstate = {"user_request": prompt, "this_step": instr}
                    if others:
                        jstate["other_steps_in_plan"] = others
                    answers = jev_ask(cfg, jstate, qs, usage)
                    for k, s in choice_params.items():
                        ch, c, top = _choice_result(answers.get(k, {}))
                        if ch in s["options"] and c >= cfg["reject"]:
                            raw[k] = ch
                            step["route"].append(f"{k}: {ch} {c:.0%}")
                            if c < cfg["auto"]:
                                notes.append(f"Jev unsure about {k} ({_fmt_top(top)})")
                        elif top and top[0][0] in s["options"]:
                            raw[k] = top[0][0]  # Jev's best guess beats a blind default
                            step["route"].append(f"{k}: {top[0][0]} {top[0][1]:.0%} (best guess)")
                            notes.append(f"Jev unsure about {k}; took its best guess "
                                         f"'{top[0][0]}' ({_fmt_top(top)})")
                        else:
                            raw[k] = s["default"]
                            notes.append(f"Jev unsure about {k}; using '{s['default']}'")

                args, cnotes = coerce_args(tdef, raw)
                _guard_invented_tint(prompt, args, cnotes)
                step["args"] = args
                if tdef.get("prepare"):  # e.g. search the model libraries; Jev picks the model
                    try:
                        args, pnotes = tdef["prepare"](cfg, prompt, instr, args, usage, report)
                    except _NoFit as e:  # this tool can't do the step after all: route again
                        if len(excluded) >= 2:
                            raise StepBlocked(f"No tool fits this step ({tname}: {e})")
                        excluded.append(tname)
                        prior_route = route + [f"  ↳ {tname} turned it down ({e}); "
                                               "routing again"]
                        continue
                    cnotes += pnotes
                cnotes += _resolve_parts(cfg, prompt, instr, tdef, args, scene, usage, step,
                                         report, i)
                notes += cnotes
                step["args"] = args
                break

            # Object references must exist now or be created earlier in this plan
            for k, s in tdef["params"].items():
                ref = args.get(k, "") if s["kind"] == "object" else None
                if ref and ref not in ("@last", "@active") and ref.lower() not in known:
                    if ref.lower() in blocked_makers:
                        notes.append(f"waits for step {blocked_makers[ref.lower()]}, which makes "
                                     f"'{ref}' but is blocked")
                    else:
                        notes.append(f"'{ref}' isn't in the scene")
            if tdef["creates"] and args.get("name"):
                known.add(args["name"].lower())

            # Destructive steps: Jev checks the user actually asked for it
            if tdef["destructive"]:
                report(f"Jev: checking destructive step {i + 1}…")
                ans = jev_ask(cfg, {"user_request": prompt},
                              {"asked": {"type": "noul", "instructions":
                                         f"Does the user's request explicitly ask to "
                                         f"{tdef['destructive']}?"}}, usage)
                p = float(ans.get("asked", {}).get("noul", 0.0))
                step["route"].append(f"explicitly requested: {p:.0%}")
                if p < 0.8:
                    raise StepBlocked(f"Destructive, and the request didn't clearly ask to "
                                      f"{tdef['destructive']} (Jev {p:.0%})")
                notes.append("Destructive — needs your approval")

            if tdef["confirm"]:
                notes.append(tdef["confirm"])
            needs_ok = (conf < cfg["auto"] or tdef["destructive"] or tdef["confirm"]
                        or any("isn't in the scene" in n or "unsure" in n or "waits for" in n
                               for n in notes))
            if conf < cfg["auto"]:
                notes.insert(0, f"Routing confidence {conf:.0%}")
            step["status"] = "confirm" if needs_ok else "ready"
            step["reason"] = "; ".join(notes)
        except StepBlocked as e:
            step["status"], step["reason"] = "blocked", str(e)
            if e.step_args is not None:
                step["args"] = e.step_args
            made = step["args"].get("name") if isinstance(step["args"], dict) else None
            if step["tool"] and TOOLS[step["tool"]]["creates"] and made:
                blocked_makers[made.lower()] = i + 1
    return plan


def test_connections(cfg, report):
    lines = []
    if cfg.get("planner") == "OPENROUTER":
        _check_cloud_planner(cfg, report, lines)
        return _check_jev(cfg, report, lines)
    report("Checking Ollama…")
    try:
        ver = _http_json("GET", cfg["ollama_url"] + "/api/version", timeout=5).get("version", "?")
        tags = _http_json("GET", cfg["ollama_url"] + "/api/tags", timeout=5)
        names = [m.get("name", "") for m in tags.get("models", [])]
        want = cfg["ollama_model"]
        if want in names or f"{want}:latest" in names:
            sight, room, caps = "", "", []
            try:
                show = _http_json("POST", cfg["ollama_url"] + "/api/show", {"model": want},
                                  timeout=5)
                caps = show.get("capabilities") or []
                if caps:
                    sight = " and can see images" if "vision" in caps else \
                        " (text only: it won't see the views; Jev still will)"
                most = max([int(v) for k, v in (show.get("model_info") or {}).items()
                            if k.endswith(".context_length") and str(v).isdigit()] or [0])
                ctx = int(cfg.get("ollama_ctx") or 16384)
                if most and ctx > most:
                    lines.append(("ERROR", f"Context window is set to {ctx:,} tokens, but "
                                           f"'{want}' only supports {most:,}; lower it in the "
                                           "preferences"))
                else:
                    room = f"; context window {ctx:,} tokens" + \
                        (f" (model supports up to {most:,})" if most else "")
            except (_ConnFail, _HTTPFail, ValueError, TypeError):
                pass
            lines.append(("OK", f"Ollama {ver}: model '{want}' is installed{sight}{room}"))
            _check_local_planner(cfg, report, lines, caps)
        else:
            have = ", ".join(names) or "none"
            lines.append(("ERROR", f"Ollama {ver} is running, but '{want}' isn't downloaded "
                                   f"(you have: {have}). In PowerShell: ollama pull {want}"))
        _suggest_local_model(cfg, lines, names)
    except (_ConnFail, _HTTPFail) as e:
        lines.append(("ERROR", f"Can't reach Ollama at {cfg['ollama_url']} ({e}). "
                               "Start Ollama from the Start menu."))
    return _check_jev(cfg, report, lines)


def _ollama_fit(cfg, model):
    """(GB the loaded model takes, share of it in graphics memory) from Ollama's /api/ps."""
    try:
        ps = _http_json("GET", cfg["ollama_url"] + "/api/ps", timeout=5) or {}
    except (_ConnFail, _HTTPFail, ValueError):
        return None
    for m in ps.get("models") or []:
        if model in (m.get("name"), m.get("model")) or \
                f"{model}:latest" in (m.get("name"), m.get("model")):
            size = float(m.get("size") or 0)
            if size > 0:
                return size / 2 ** 30, min(1.0, float(m.get("size_vram") or 0) / size)
    return None


def _check_local_planner(cfg, report, lines, caps):
    """Load the local model once with a real (tiny) planner call: does it answer in JSON, see
    a picture, think, and fit on the GPU — and how fast is it here."""
    want = cfg["ollama_model"]
    report(f"Loading {want} for a test answer (the first load can take a minute)…")
    u = {"llm_calls": 0}
    try:
        if "vision" in caps and cfg.get("vision_planner", True):
            r = ollama_json(cfg, "You look at pictures and answer in JSON.",
                            "What colour fills this picture?",
                            {"type": "object", "properties": {"colour": {
                                "type": "string", "enum": ["red", "green", "blue", "other"]}},
                             "required": ["colour"]},
                            images=[base64.b64encode(_tiny_png((220, 30, 30))).decode("ascii")],
                            usage=u)
            seen = ("saw the test picture correctly" if str(r.get("colour")).lower() == "red"
                    else f"misread the test picture ({r.get('colour')})")
        else:
            r = ollama_json(cfg, "Reply with JSON.", "Is a cube a 3D shape?",
                            {"type": "object", "properties": {"answer": {"type": "boolean"}},
                             "required": ["answer"]}, usage=u)
            seen = f"answered {r.get('answer')}"
    except ServiceError as e:
        lines.append(("ERROR", str(e)))
        return
    bits = [seen]
    if u.get("llm_gen_s"):
        bits.append(f"{u['llm_out_tokens'] / u['llm_gen_s']:.0f} tokens/s")
    if u.get("llm_load_s", 0) > 1:
        bits.append(f"loaded in {u['llm_load_s']:.0f} s")
    if "thinking" in caps:
        bits.append({"OFF": "thinking off", "HARD": "thinks on planning and fixes",
                     "ALL": "thinks on every call"}[cfg.get("local_think", "HARD")])
    elif caps:
        bits.append("can't think (the Thinking setting has no effect)")
    fit = _ollama_fit(cfg, want)
    ok = True
    if fit:
        gb, share = fit
        if share >= 0.99:
            bits.append(f"runs fully on the GPU ({gb:.1f} GB with its context)")
        else:
            ok = share >= 0.9
            bits.append(f"only {share:.0%} of its {gb:.1f} GB fits on the GPU; the rest runs on "
                        "the CPU, so plans will be slow. Lower the context window or pick a "
                        "smaller model")
    lines.append(("OK" if ok else "ERROR", f"Planner {want}: " + "; ".join(bits)))


def _suggest_local_model(cfg, lines, installed):
    want = cfg["ollama_model"]
    have = {n.split(":latest")[0] for n in installed} | set(installed)
    gpu = _gpu_memory()
    if not gpu:
        lines.append(("INFO", "Couldn't read your GPU's memory (needs an NVIDIA card or a Mac). "
                              "Strongest local planner by graphics memory: " + _ladder_text()))
        return
    rec = _recommend_local(gpu["gb"])
    head = f"GPU: {gpu['name']}, {gpu['gb']:.0f} GB usable. "
    rank = {m["tag"]: i for i, m in enumerate(LOCAL_LADDER)}
    if want == rec["tag"]:
        lines.append(("INFO", head + f"'{want}' is the strongest planner in V12's list that "
                                     "fits."))
        return
    if rank.get(want, 99) < rank[rec["tag"]]:
        need = LOCAL_LADDER[rank[want]]["need"]
        lines.append(("INFO", head + f"'{want}' wants about {need:g} GB, more than this card "
                                     f"comfortably holds. If the planner line above says it isn't "
                                     f"fully on the GPU, {rec['tag']} fits."))
        return
    how = ("it's installed: compare it with your current model using the Planner benchmark, "
           "then set it as Local model" if rec["tag"] in have else
           f"get it in PowerShell with  ollama pull {rec['tag']}  then compare it with your "
           "current model using the Planner benchmark")
    lines.append(("INFO", head + f"Strongest planner that fits: {rec['tag']} "
                                 f"({rec['gb']:g} GB download; {rec['note']}) — {how}."))


def _check_libraries(cfg, report, lines):
    if cfg.get("use_polyhaven", True):
        report("Checking Poly Haven…")
        try:
            _http_json("GET", POLYHAVEN_API + "/types", timeout=10)
            lines.append(("OK", "Poly Haven reachable: free CC0 models (mostly props, "
                                "furniture, plants)"))
        except (_HTTPFail, _ConnFail) as e:
            lines.append(("ERROR", f"Can't reach Poly Haven ({e})"))
    if cfg.get("use_icosa", True):
        report("Checking Icosa Gallery…")
        try:
            r = _http_json("GET", f"{ICOSA_API}/assets?keywords=car&format=GLTF2&pageSize=1",
                           timeout=10)
            lines.append(("OK", "Icosa Gallery reachable: free Google Poly / Blocks models "
                                "(CC0 / CC BY)" if "assets" in (r or {}) else
                                "Icosa Gallery answered, but not with search results"))
        except _HTTPFail as e:
            lines.append(("ERROR", f"Icosa Gallery error {e.code}"))
        except _ConnFail as e:
            lines.append(("ERROR", f"Can't reach Icosa Gallery ({e})"))
    if cfg.get("polypizza_key"):
        report("Checking Poly Pizza…")
        try:
            r = _http_json("GET", f"{POLYPIZZA_API}/search/car?limit=1",
                           headers={"X-Auth-Token": cfg["polypizza_key"]}, timeout=10)
            lines.append(("OK", "Poly Pizza key accepted: free low-poly models (CC0 / CC BY), "
                                "incl. Quaternius and Kenney vehicles" if "results" in r else
                                "Poly Pizza answered, but not with search results"))
        except _HTTPFail as e:
            lines.append(("ERROR", "Poly Pizza rejected the key" if e.code in (401, 403) else
                          f"Poly Pizza error {e.code}"))
        except _ConnFail as e:
            lines.append(("ERROR", f"Can't reach Poly Pizza ({e})"))
    else:
        lines.append(("INFO", "No Poly Pizza key: add a free one (poly.pizza/settings/api) for "
                              "~10,000 low-poly models, many vehicles"))
    if cfg.get("sketchfab_token"):
        report("Checking Sketchfab…")
        me, err = None, None
        for scheme in ("Token", "Bearer"):
            try:
                me = _http_json("GET", SKETCHFAB_API + "/me", headers=_sf_headers(cfg, scheme),
                                timeout=10)
                break
            except (_HTTPFail, _ConnFail) as e:
                err = e
        if me is not None:
            lines.append(("OK", f"Sketchfab: signed in as {me.get('username', '?')} "
                                "(models provided by Sketchfab)"))
        else:
            lines.append(("ERROR", f"Sketchfab token not accepted ({err})"))
    else:
        lines.append(("INFO", "No Sketchfab token: add a free one for the largest catalog of "
                              "realistic models"))


def _check_jev(cfg, report, lines):
    _check_libraries(cfg, report, lines)
    report("Checking Jev…")
    try:
        usage = {"jev_calls": 0, "jev_tokens": 0}
        ans = jev_ask(cfg, "Add a red cube to the scene.",
                      {"t": {"type": "choice", "instructions": "Which area?",
                             "criteria": {"modeling": None, "audio": None}}}, usage)
        ch, c, _ = _choice_result(ans.get("t", {}))
        route = _JEV_ROUTE_CACHE.get(cfg["jev_provider_name"], cfg["jev_url"])
        lines.append(("OK", f"Jev via {route.split('//')[1]} ({cfg['jev_model']}) "
                            f"answered '{ch}' at {c:.0%} ({usage['jev_tokens']} tokens)"))
    except ServiceError as e:
        lines.append(("ERROR", str(e)))
    return {"lines": lines}


# =============================================================================
# 12b. Visual check — capture + measure (main thread), judge + fix (background)
# =============================================================================
# After a plan runs: Blender renders a few labelled views; the scene is measured exactly
# (what rests on what, what floats, which parts are detached, what each camera sees). The
# planner writes yes/no acceptance checks once per request; Jev answers them from the images
# AND the measurements (Jev's image input is experimental, so the exact numbers carry the
# precise spatial questions). Failed checks become fix steps that go through the normal
# routing and safety gates. Rounds are capped and stop when a fix changes nothing.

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


def scene_facts(focus=()):
    """Exact, plain-text measurements of the scene for the checks. Main thread only."""
    _view_layer().update()
    sc = _scene()
    focus = [o for o in focus if o is not None and _alive(o)]
    focus_roots = {_top_level(o) for o in focus}
    roots = [o for o in sc.objects if o.parent is None and _has_geometry(o) and _renders(o)]
    boxes = {o: _hierarchy_bbox(o) for o in roots}
    # Changed objects first, then the nearest ones: in a big scene only 25 are listed.
    fb = [boxes[o] for o in roots if o in focus_roots]
    fc = sum(((b[0] + b[1]) / 2 for b in fb), Vector()) / len(fb) if fb else None
    roots.sort(key=lambda o: (o not in focus_roots,
                              ((boxes[o][0] + boxes[o][1]) / 2 - fc).length if fc else 0,
                              o.name))
    lines = ["Units: meters. Z is up; the ground is z = 0. Front = -Y, back = +Y, "
             "left = -X, right = +X. Size = width (X) x length (Y) x height (Z)."]
    lines.append("Objects:" if roots else "Objects: none that render.")
    for o in roots[:25]:
        lo, hi = boxes[o]
        size, c = hi - lo, (lo + hi) / 2
        parts = [x for x in o.children_recursive if x.type in _GEOMETRY_TYPES and _renders(x)]
        kind = f"group of {len(parts)} parts" if o.type == 'EMPTY' else \
            f"rig carrying {len(parts)} parts" if o.type == 'ARMATURE' else _material_desc(o)
        if o.type in ('EMPTY', 'ARMATURE'):
            body = [x for x in parts if x.type == 'MESH' and not x.get("v12_base_piece")]
            if body:  # the look of a group is the look of its biggest part
                def _volume(x):
                    d = _world_bbox(x)[1] - _world_bbox(x)[0]
                    return max(d.x, 1e-4) * max(d.y, 1e-4) * max(d.z, 1e-4)
                main = max(body, key=_volume)
                kind += f", mostly {_material_desc(main, short=True)}"
        holder = next((x for x in [o, *o.children_recursive] if x.get("v12_asset")), None)
        if holder is not None:
            try:
                am = json.loads(holder["v12_asset"])
                kind += f", library model \"{am['title']}\" by {am['author']}"
            except (ValueError, KeyError):
                pass
        tag = ", just changed" if o in focus_roots else ""
        others = [(x, boxes[x]) for x in roots if x is not o]
        rel = [_support_text(o, boxes[o], others)]
        for x, b in others:
            ov = _box_overlap(boxes[o], b)
            if min(ov) > 0.05 * max(min(size), 0.1) and not _is_ground_like(b) and \
                    not _is_ground_like(boxes[o]):
                rel.append(f"intersects {x.name}")
        lines.append(f"- {o.name} ({kind}{tag}): size {size.x:.2f} x {size.y:.2f} x "
                     f"{size.z:.2f}, center ({c.x:.2f}, {c.y:.2f}, {c.z:.2f}), bottom z "
                     f"{lo.z:.2f}, top z {hi.z:.2f}; {'; '.join(rel[:3])}.")
        based = [x for x in parts if x.get("v12_base_piece")]
        parts = [x for x in parts if not x.get("v12_base_piece")]
        if o in focus_roots and len([x for x in [o, *parts] if x.type == 'MESH']) == 1:
            try:  # one mesh holding several pieces / materials: describe each one
                for r in _part_regions(o)[:8]:
                    lines.append(f"  - {r['desc']}.")
            except Exception:
                pass
        for x in based:
            lines.append(f"  - {x.name}: a ground/display piece that came with the model (not "
                         "counted in its size).")
        if o in focus_roots and len(parts) > 1:
            skin = {}
            try:
                sv = _skin_survey([x for x in parts if x.type == 'MESH'])
                skin = _skin_shares(sv) if sv else {}
            except Exception:
                traceback.print_exc()
            pboxes = {x: _world_bbox(x) for x in parts[:16]}
            for x, b in pboxes.items():
                near = min(((y, _box_gap(b, bb)) for y, bb in pboxes.items() if y is not x),
                           key=lambda t: t[1])
                ps = b[1] - b[0]
                tol = max(0.005, 0.02 * max(ps))
                link = f"touches {near[0].name}" if near[1] <= tol else \
                    f"DETACHED: {near[1]:.2f} m from the nearest part ({near[0].name})"
                lines.append(f"  - part {x.name} ({_material_desc(x)}): size {ps.x:.2f} x "
                             f"{ps.y:.2f} x {ps.z:.2f}, bottom z {b[0].z:.2f}; "
                             + (f"{_skin_words(*skin[x.name])}; " if x.name in skin else "")
                             + f"{link}.")
    uvm = [o for o in focus if o.type == 'MESH' and o.data.uv_layers and
           len(o.data.polygons) <= 60000][:6]
    if uvm:
        lines.append("UV maps of the changed meshes (the active map):")
        for o in uvm:
            lines.append(f"- {o.name}, map '{o.data.uv_layers.active.name}': {_uv_summary(o)}.")
    cams = [o for o in sc.objects if o.type == 'CAMERA']
    if cams:
        lines.append("Cameras (what each one sees):")
        targets = [o for o in roots if not _is_ground_like(boxes[o])][:5]
        subject = targets[0] if targets else None
        azimuths = []
        for cam in cams[:6]:
            p = cam.matrix_world.translation
            seen = []
            where = ""
            if subject is not None:
                cc = (boxes[subject][0] + boxes[subject][1]) / 2
                v = p - cc
                az = math.degrees(math.atan2(v.x, -v.y))
                el = math.degrees(math.atan2(v.z, math.hypot(v.x, v.y)))
                azimuths.append(az)
                where = (f" looks at {subject.name} from the {_side_name(az)} "
                         f"({el:.0f}° {'above' if el >= 0 else 'below'}), {v.length:.1f} m away;")
            for t in targets:
                status, span = _camera_view_of(cam, boxes[t])
                extra = f", spans {min(span, 9.99):.0%} of the frame" if "in frame" in status \
                    and "not" not in status else ""
                seen.append(f"{t.name} {status}{extra}")
            active = ", active" if sc.camera == cam else ""
            lens = f"{cam.data.lens:g} mm" if cam.data.type == 'PERSP' else cam.data.type.lower()
            lines.append(f"- {cam.name} ({lens}{active}) at ({p.x:.1f}, {p.y:.1f}, {p.z:.1f}):"
                         f"{where} " + ("; ".join(seen) or "nothing to see") + ".")
        if len(azimuths) >= 2:
            a = sorted(x % 360 for x in azimuths)
            gaps = [(a[(i + 1) % len(a)] - a[i]) % 360 for i in range(len(a))]
            arc = 360 - max(gaps) if max(gaps) > 0 else 0
            sides = sorted({_side_name(x) for x in azimuths})
            note = "all from the SAME side" if arc < 20 else \
                "spread around it" if arc >= 180 else "within one part of the circle"
            lines.append(f"Camera spread around {subject.name}: their directions cover {arc:.0f}° "
                         f"of the circle ({note}; sides: {', '.join(sides)}).")
        lenses = [c.data.lens for c in cams[:6] if c.data.type == 'PERSP']
        if len(lenses) >= 2:
            diff = "all different" if len(set(round(x) for x in lenses)) == len(lenses) else \
                "some are the SAME"
            lines.append("Focal lengths: " + ", ".join(f"{x:g} mm" for x in lenses) +
                         f" ({diff}).")
    rigs = [o for o in sc.objects if o.type == 'ARMATURE' and o.get("v12_rig")]
    if rigs:
        lines.append("Rigs:")
        for r in rigs[:6]:
            try:
                info = json.loads(r["v12_rig"])
            except ValueError:
                continue
            wl = "; ".join(f"{w['bone']} (radius {w['radius']:.2f} m)" for w in info["wheels"])
            lines.append(f"- {r.name} rigs {info['vehicle']}: {len(r.data.bones)} bones; wheels "
                         f"{wl}; steering {'yes' if info['steering'] else 'no'}; front "
                         f"{info['front']}. Animation: {_vehicle_motion_text(r)}.")
    lights = [o for o in sc.objects if o.type == 'LIGHT']
    if lights:
        lines.append("Lights:")
        ref = next((o for o in roots if not _is_ground_like(boxes[o])), None)
        for li in lights[:8]:
            p = li.matrix_world.translation
            dist = ""
            if ref is not None:
                cc = (boxes[ref][0] + boxes[ref][1]) / 2
                dist = f", {(p - cc).length:.1f} m from {ref.name}"
            lines.append(f"- {li.name} ({li.data.type.lower()}, {li.data.energy:g} W) at "
                         f"({p.x:.1f}, {p.y:.1f}, {p.z:.1f}){dist}.")
    lines.append(f"Render settings (read from Blender): {_render_words(sc)}.")
    lines.append(f"World: {_world_words(sc)}.")
    return "\n".join(lines)


_VIEW_FOLDER = "v12_views"


def _views_dir():
    d = os.path.join(bpy.app.tempdir or tempfile.gettempdir(), _VIEW_FOLDER)
    os.makedirs(d, exist_ok=True)
    return d


def _jev_size(w, h):
    """Jev needs every side 280-1568 px; scale up or down keeping the aspect ratio."""
    f = 1.0
    if min(w, h) < 300:
        f = 300 / min(w, h)
    if max(w, h) * f > 1568:
        f = 1568 / max(w, h)
    return max(280, int(round(w * f))), max(280, int(round(h * f)))


def capture_views(focus, cfg):
    """Render up to 4 labelled views. Returns [{label, path, b64, size}]. Main thread only.
    All render settings are restored afterwards; the temporary camera is removed."""
    sc = _scene()
    _view_layer().update()
    res = int(min(1568, max(320, cfg.get("view_res", 768))))
    max_views = int(min(4, max(1, cfg.get("max_views", 4))))
    focus = [o for o in focus if o is not None and _alive(o)]
    cams_touched = [o for o in focus if o.type == 'CAMERA']
    lights_touched = any(o.type == 'LIGHT' for o in focus)
    shader_made = any(_has_shader_pattern(m) for f in focus for o in [f, *f.children_recursive]
                      for m in getattr(getattr(o, "data", None), "materials", []) or [])
    roots = sorted({_top_level(o) for o in focus if _has_geometry(_top_level(o))},
                   key=lambda o: o.name)
    if not roots:
        roots = [o for o in sc.objects if o.parent is None and _has_geometry(o) and _renders(o)]
    boxes = [_hierarchy_bbox(o) for o in roots]
    if len(boxes) > 1 and any(not _is_ground_like(b) for b in boxes):
        boxes = [b for b in boxes if not _is_ground_like(b)]
    if not boxes:
        raise ToolError("there is nothing in the scene to look at")
    lo = Vector((min(b[0].x for b in boxes), min(b[0].y for b in boxes), min(b[0].z for b in boxes)))
    hi = Vector((max(b[1].x for b in boxes), max(b[1].y for b in boxes), max(b[1].z for b in boxes)))
    center, radius = (lo + hi) / 2, max((hi - lo).length / 2, 0.1)

    views = []
    if cams_touched:
        for cam in cams_touched[:max_views]:
            views.append(("camera", cam, f"View through camera '{cam.name}' "
                          f"({cam.data.lens:g} mm), exactly as it will render"))
    else:
        cam = sc.camera
        if cam is not None and _alive(cam) and any(
                "in frame" in _camera_view_of(cam, b)[0] and
                "not" not in _camera_view_of(cam, b)[0] for b in boxes):
            views.append(("camera", cam, f"View through the active camera '{cam.name}' "
                          f"({cam.data.lens:g} mm), exactly as it will render"))
        orbit = [("persp", -45, 25, "3/4 view from the front-left, slightly above"),
                 ("ortho", 0, 0, "Front view, orthographic: the scene's right side is on the "
                                 "right of the image"),
                 ("ortho", 90, 0, "Side view from the right, orthographic: the scene's front "
                                  "is on the LEFT of the image"),
                 ("ortho", 0, 90, "Top view, orthographic: the scene's front is at the bottom "
                                  "of the image")]
        if views:  # with a camera view, skip the front view
            orbit = [orbit[0], orbit[2], orbit[3]]
        for v in orbit:
            if len(views) >= max_views:
                break
            views.append(("orbit", v, v[3]))

    shading = sc.display.shading
    saved = {
        "engine": sc.render.engine, "rx": sc.render.resolution_x,
        "ry": sc.render.resolution_y, "pct": sc.render.resolution_percentage,
        "path": sc.render.filepath, "fmt": sc.render.image_settings.file_format,
        "mode": sc.render.image_settings.color_mode, "camera": sc.camera,
        "transparent": sc.render.film_transparent,
        "shading": {k: getattr(shading, k) for k in ("light", "color_type",
                                                     "show_object_outline", "show_cavity")},
    }
    try:
        saved["eevee_samples"] = sc.eevee.taa_render_samples
    except Exception:
        pass
    aspect = (saved["ry"] * sc.render.pixel_aspect_y) / max(1, saved["rx"] *
                                                             sc.render.pixel_aspect_x)
    folder, out, temp_cam, saved_active = _views_dir(), [], None, []
    temp_light, saved_world = None, None
    try:
        if lights_touched or shader_made:
            # Workbench ignores scene lights and shader-built patterns (stripes, procedural
            # textures): those need EEVEE to be seen
            for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
                try:
                    sc.render.engine = eng
                    break
                except TypeError:
                    continue
            try:
                sc.eevee.taa_render_samples = 16
            except Exception:
                pass
            temp_light, saved_world = _temp_lighting(sc)
        else:
            sc.render.engine = 'BLENDER_WORKBENCH'
            shading.light = 'STUDIO'
            shading.color_type = 'TEXTURE'  # textures where they exist, material color elsewhere
            shading.show_object_outline = True
            shading.show_cavity = True
            saved_active = _lend_true_colors(bpy.data.materials)
        sc.render.resolution_percentage = 100
        sc.render.film_transparent = False
        sc.render.image_settings.file_format = 'PNG'
        sc.render.image_settings.color_mode = 'RGB'
        for i, (kind, what, label) in enumerate(views):
            if kind == "camera":
                sc.camera = what
                w, h = _jev_size(res, res * aspect)
            else:
                if temp_cam is None:
                    data = bpy.data.cameras.new("V12 Check Camera")
                    temp_cam = bpy.data.objects.new("V12 Check Camera", data)
                    sc.collection.objects.link(temp_cam)
                proj, az, el, _ = what
                d = temp_cam.data
                if proj == "ortho":
                    d.type, d.ortho_scale = 'ORTHO', radius * 2.3
                    dist = radius * 4 + 1
                else:
                    d.type, d.lens, d.sensor_fit = 'PERSP', 50, 'AUTO'
                    dist = radius / math.sin(0.85 * math.atan(d.sensor_width / (2 * d.lens)))
                d.clip_start = max(0.01, (dist - radius * 1.5) * 0.5)
                d.clip_end = dist + radius * 4
                if el >= 89:  # straight down, image up = +Y (back of the scene)
                    temp_cam.matrix_world = Matrix.Translation(center + Vector((0, 0, dist)))
                else:
                    _place_and_aim(temp_cam, center + _dir_vector(az, el) * dist, center)
                sc.camera = temp_cam
                w = h = res
            sc.render.resolution_x, sc.render.resolution_y = w, h
            path = os.path.join(folder, f"view_{i + 1}.png")
            sc.render.filepath = path
            with _override():
                bpy.ops.render.render(write_still=True)
            with open(path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode("ascii")
            name = f"V12 View {i + 1}"
            img = bpy.data.images.get(name)
            if img is not None and bpy.path.abspath(img.filepath) == path:
                img.reload()
            else:
                img = bpy.data.images.load(path)
                img.name = name
            out.append({"label": label, "path": path, "b64": b64, "size": [w, h]})
    finally:
        sc.render.engine = saved["engine"]
        sc.render.resolution_x, sc.render.resolution_y = saved["rx"], saved["ry"]
        sc.render.resolution_percentage = saved["pct"]
        sc.render.filepath = saved["path"]
        sc.render.image_settings.file_format = saved["fmt"]
        sc.render.image_settings.color_mode = saved["mode"]
        sc.render.film_transparent = saved["transparent"]
        sc.camera = saved["camera"] if saved["camera"] is None or _alive(saved["camera"]) \
            else None
        for k, v in saved["shading"].items():
            setattr(shading, k, v)
        _return_colors(saved_active)
        if "eevee_samples" in saved:
            try:
                sc.eevee.taa_render_samples = saved["eevee_samples"]
            except Exception:
                pass
        if temp_cam is not None:
            data = temp_cam.data
            bpy.data.objects.remove(temp_cam, do_unlink=True)
            bpy.data.cameras.remove(data)
        _undo_temp_lighting(sc, temp_light, saved_world)
    return out


def _temp_lighting(sc):
    """EEVEE shows only real lights: a scene with none (e.g. a library model whose lights
    were left out) renders black. For the snapshot only, add a soft sun and lift a dark
    world. Returns what _undo_temp_lighting needs."""
    if any(o.type == 'LIGHT' and _renders(o) for o in sc.objects):
        return None, None
    ld = bpy.data.lights.new("V12 temporary sun", 'SUN')
    ld.energy, ld.angle = 3.0, math.radians(30)
    light = bpy.data.objects.new("V12 temporary sun", ld)
    light.rotation_euler = (math.radians(45), 0, math.radians(-35))
    sc.collection.objects.link(light)
    saved = {"world": sc.world}
    w = sc.world
    bg = None
    if w is not None and w.node_tree is not None:
        bg = next((n for n in w.node_tree.nodes if n.type == 'BACKGROUND'), None)
    if w is None or (bg is not None and not bg.inputs["Color"].is_linked and
                     max(bg.inputs["Color"].default_value[:3]) *
                     bg.inputs["Strength"].default_value < 0.25):
        if w is None:
            w = bpy.data.worlds.new("V12 temporary world")
            sc.world = w
            saved["created"] = w
            bg = next((n for n in w.node_tree.nodes if n.type == 'BACKGROUND'), None) \
                if w.node_tree else None
        if bg is not None:
            saved["bg"] = (bg, tuple(bg.inputs["Color"].default_value),
                           bg.inputs["Strength"].default_value)
            bg.inputs["Color"].default_value = (0.4, 0.4, 0.4, 1.0)
            bg.inputs["Strength"].default_value = 1.0
        else:
            saved["color"] = tuple(w.color)
            w.color = (0.4, 0.4, 0.4)
    return light, saved


def _undo_temp_lighting(sc, light, saved):
    if light is not None:
        data = light.data
        bpy.data.objects.remove(light, do_unlink=True)
        bpy.data.lights.remove(data)
    if not saved:
        return
    if "bg" in saved:
        bg, col, strength = saved["bg"]
        try:
            bg.inputs["Color"].default_value = col
            bg.inputs["Strength"].default_value = strength
        except ReferenceError:
            pass
    if "color" in saved and sc.world is not None:
        sc.world.color = saved["color"]
    sc.world = saved["world"]
    if "created" in saved:
        bpy.data.worlds.remove(saved["created"])


CHECKS_SYSTEM = """You write acceptance checks for a Blender scene that an assistant just \
changed. Return 2 to 6 checks. Each check has:
- question: a yes/no question whose answer is YES when the request was carried out well.
- tests: the exact words of the user's request that the question checks, or "sanity" for a \
physical sanity check.
Rules:
- One fact per question. Never join two things with "or".
- Test the OUTCOME the user asked for, not the current numbers. Never copy coordinates, sizes \
or other values from the measurements into a question.
  Bad: "Is Camera1 at (-5.8, -5.8, 3.0) with a 50 mm lens?"
  Good: "Do the three cameras have different focal lengths?"
  Good: "Do the cameras look at the Crate from clearly different directions?"
- Never add details the request didn't give (colors, sizes, positions, counts).
  Bad (request said "glossy metallic"): "Is the Crate's material glossy and metallic grey?"
  Good: "Is the Crate's material glossy and metallic?"
- At most 2 sanity checks, only for objects involved: things rest on what they should, the \
parts of one object touch each other, subjects are fully in frame for cameras meant to show \
them.
- Name objects as they are named in the scene."""

CHECK_SCHEMA = {"type": "object", "properties": {"checks": {
    "type": "array", "minItems": 1, "maxItems": 6, "items": {
        "type": "object", "properties": {"question": {"type": "string"},
                                         "tests": {"type": "string"}},
        "required": ["question", "tests"]}}}, "required": ["checks"]}

_COORDS = re.compile(r"\(\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*,\s*-?\d+(?:\.\d+)?\s*\)")
_OR = re.compile(r"\bor\b", re.IGNORECASE)


def _check_issue(q):
    if _COORDS.search(q):
        return "copies coordinates from the measurements instead of testing the request"
    if _OR.search(q):
        return "asks two things joined by 'or'"
    return ""


def _parse_checks(out):
    items = []
    for it in out.get("checks") or []:
        if isinstance(it, str):
            q, t = it, ""
        elif isinstance(it, dict):
            q, t = str(it.get("question") or ""), str(it.get("tests") or "")
        else:
            continue
        q = " ".join(q.split())
        if q:
            items.append((q if q.endswith("?") else q + "?", t.strip()))
    return items


def _screen_checks(cfg, request, items, usage):
    """Drop checks that can't test the request. Code catches copied numbers and 'or'
    questions; Jev decides whether a check adds something the user never asked for."""
    kept, rejected, seen, sanity = [], [], set(), 0
    for q, t in items:
        if q.lower() in seen:
            continue
        seen.add(q.lower())
        issue = _check_issue(q)
        if issue:
            rejected.append((q, issue))
            continue
        is_sanity = t.lower().strip(" .\"'") == "sanity"
        if is_sanity:
            if sanity >= 2:
                rejected.append((q, "more than 2 sanity checks"))
                continue
            sanity += 1
        kept.append((q, is_sanity))
    asks = {f"r{i}": {"type": "noul", "instructions":
                      f'Does the question "{q}" test only something the user\'s request asks '
                      "for, without adding any detail the request doesn't mention (such as a "
                      "color, size, position or number the user never gave)?"}
            for i, (q, sane) in enumerate(kept) if not sane}
    answers, items_ = {}, list(asks.items())
    for k in range(0, len(items_), 8):
        answers.update(jev_ask(cfg, {"user_request": request}, dict(items_[k:k + 8]), usage))
    out = []
    for i, (q, sane) in enumerate(kept):
        p = float(answers.get(f"r{i}", {}).get("noul", 1.0)) if not sane else 1.0
        if p < 0.5:
            rejected.append((q, f"adds something the request didn't ask for (Jev {p:.0%})"))
        else:
            out.append(q)
    return out, rejected


FIX_SYSTEM = """You are the planning layer of a Blender assistant. It carried out the user's \
request, but some checks of the result FAILED. Write the steps that fix the failed checks.
Rules:
- Fix only what failed. Don't redo or undo what already works.
- A step that already ran with the same values won't change the result: if you repeat an \
action, change the value that caused the failure (e.g. a different color or finish).
- Change existing objects instead of creating new ones; use their exact names.
- One action per step, each matching one action from the list at the end. Position things \
relative to other objects ("Place Red Car on top of Crate"), never with coordinates.
- Never delete or merge objects unless the user's request asked for it.
- The measurements are exact; the images show what the result looks like.
- If no available action can fix a failure, leave it out. Return an empty list if nothing can \
be fixed.
- Directions: front = -Y, back = +Y, left = -X, right = +X, up = +Z.
Available actions (each step must match one):
"""

PASS_THRESHOLD = 0.5


def write_checks(cfg, request, facts, usage):
    """Planner proposes checks, screening removes bad ones, one retry if too few survive.
    Returns (checks, rejected [(question, why)])."""
    user = f"User request: {request}\n\nThe scene after the change (exact):\n{facts}"
    checks, rejected = _screen_checks(
        cfg, request, _parse_checks(llm_json(cfg, CHECKS_SYSTEM, user, CHECK_SCHEMA, usage)),
        usage)
    if len(checks) < 2:
        retry = user + "\n\nThese checks were rejected; write better ones:\n" + \
            "\n".join(f"- {q} ({why})" for q, why in rejected)
        if checks:
            retry += "\nAlready accepted (don't repeat): " + "; ".join(checks)
        more, rej2 = _screen_checks(
            cfg, request, _parse_checks(llm_json(cfg, CHECKS_SYSTEM, retry, CHECK_SCHEMA,
                                                 usage)), usage)
        have = {c.lower() for c in checks}
        checks += [q for q in more if q.lower() not in have]
        rejected += rej2
    # The user's own words are always checked, first: the planner's checks can be true but
    # beside the point ('is the car on the ground?' after 'add race stripes').
    parts = request_parts(request)
    sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", " ".join(request.split()))
                 if len(x.strip()) > 3]
    if 0 < len(parts) <= 2:
        own = [f"Has this part of the request been carried out: '{x}'?" for x in parts]
    elif 2 <= len(sentences) <= 5:
        # A long request: one check per sentence, so a failure says WHICH part went wrong
        # (one check for the lot only says 'something did', and the fix has to guess).
        own = [f"Has this part of the request been carried out: '{x.rstrip('.!?')}'?"
               for x in sentences]
    else:
        own = [f"Has this request been carried out: '{' '.join(request.split())}'?"]
    if not checks:
        rejected.append(("(fallback)", "the planner's checks were all rejected, so each part "
                                       "of your request is checked in your own words"))
    return (own + [c for c in checks if c not in own])[:6 if len(own) <= 2 else 8], rejected


def _check_state(request, facts, views, text_only):
    head = f"User request: {request}\n\nMeasured from the scene (exact):\n{facts}"
    if text_only or not views:
        return head + "\n\n(No images are attached; judge from the measurements.)"
    state = [head + f"\n\n{len(views)} rendered view(s) of the scene follow, each after its "
                    "label. Objects are shown in their material colors with dark outlines."]
    for i, v in enumerate(views):
        state.append(f"Image {i + 1}: {v['label']}")
        state.append({"type": "image_url",
                      "image_url": {"url": "data:image/png;base64," + v["b64"]}})
    return state


def judge_checks(cfg, request, facts, views, checks, usage):
    """Jev answers every check as a yes/no probability. Returns ([(question, p)], text_only)."""
    text_only = not views
    qs = {f"c{i}": {"type": "noul", "instructions": q + " Judge from the images and the "
                    "measurements; the measurements are exact."} for i, q in enumerate(checks)}

    def ask(state):
        answers, items = {}, list(qs.items())
        for k in range(0, len(items), 6):
            answers.update(jev_ask(cfg, state, dict(items[k:k + 6]), usage))
        return answers
    try:
        answers = ask(_check_state(request, facts, views, text_only))
    except ServiceError as e:
        if text_only or e.code not in (400, 413, 415, 422):
            raise
        text_only = True  # images rejected (format, size or model): judge from numbers only
        answers = ask(_check_state(request, facts, views, True))
    return [(q, float(answers.get(f"c{i}", {}).get("noul", 0.0)))
            for i, q in enumerate(checks)], text_only


def plan_fix(cfg, request, facts, views, failed, prev_steps, scene, report, usage,
             passed=None):
    user = (f"User request: {request}\n\nSteps already carried out:\n" +
            ("\n".join(f"- {x}" for x in prev_steps) or "(none)") +
            "\n\nChecks that FAILED (Jev's probability that the answer is yes):\n" +
            "\n".join(f"- {q} ({p:.0%})" for q, p in failed) +
            ("\n\nChecks that PASSED — these already work, so write NO step that redoes or "
             "changes what they cover:\n" + "\n".join(f"- {q} ({p:.0%})" for q, p in passed)
             if passed else "") +
            f"\n\nThe scene now (exact measurements):\n{facts}")
    if views and cfg.get("vision_planner", True):
        user += "\n\nAttached images, in order: " + "; ".join(
            f"{i + 1}) {v['label']}" for i, v in enumerate(views))
    dec = llm_json(cfg, FIX_SYSTEM + _capabilities_text(), user,
                   {"type": "object", "properties": {"steps": {
                       "type": "array", "items": {"type": "string"},
                       "minItems": 0, "maxItems": 8}}, "required": ["steps"]}, usage,
                   images=[v["b64"] for v in views] if views else None, hard=True)
    steps = [str(x).strip() for x in (dec.get("steps") or []) if str(x).strip()][:8]
    if not steps:
        return []
    return route_steps(cfg, request, steps, scene, report, usage)


def verify_job(cfg, request, checks, facts, views, round_no, report):
    """Background: (write checks) -> Jev judges. Never changes the scene. No bpy access."""
    usage = {"jev_calls": 0, "jev_tokens": 0, "llm_calls": 0, "llm_cost": 0.0}
    t0 = time.time()
    rejected = []
    if not checks:
        report("Planner: writing checks for the result…")
        checks, rejected = write_checks(cfg, request, facts, usage)
    report(f"Jev: looking at {len(views)} view(s)…" if views else "Jev: checking the result…")
    results, text_only = judge_checks(cfg, request, facts, views, checks, usage)
    usage["seconds"] = round(time.time() - t0, 1)
    return {"checks": results, "rejected": rejected, "usage": usage, "text_only": text_only,
            "round": round_no}


def fix_job(cfg, request, facts, views, failed, prev_steps, scene, passed=None, report=None):
    """Background: plan steps for the failed checks the user chose. Returns a plan to review."""
    usage = {"jev_calls": 0, "jev_tokens": 0, "llm_calls": 0, "llm_cost": 0.0}
    t0 = time.time()
    report = report or (lambda m: None)
    report("Planner: working out fixes…")
    plan = plan_fix(cfg, request, facts, views, failed, prev_steps, scene, report, usage,
                    passed=passed)
    usage["seconds"] = round(time.time() - t0, 1)
    return {"plan": plan, "usage": usage, "failed": failed}


# =============================================================================
# 13. Executor (main thread)
# =============================================================================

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


# =============================================================================
# 14. Log text block
# =============================================================================

LOG_NAME = "V12 Log"


def log(line):
    txt = bpy.data.texts.get(LOG_NAME) or bpy.data.texts.new(LOG_NAME)
    txt.write(f"[{time.strftime('%H:%M:%S')}] {line}\n")


# =============================================================================
# 15. Preferences
# =============================================================================

class V12Preferences(bpy.types.AddonPreferences):
    bl_idname = __name__

    planner: bpy.props.EnumProperty(
        name="Planner runs on",
        items=[("OLLAMA", "This computer (Ollama)", "Free, private, limited by your GPU"),
               ("OPENROUTER", "OpenRouter (cloud)", "Stronger models for fractions of a cent "
                                                    "per request, using your OpenRouter key")],
        default="OLLAMA")
    planner_or_preset: bpy.props.EnumProperty(
        name="Cloud model",
        items=[(k, v[1], v[2]) for k, v in PLANNER_PRESETS.items()],
        default="SONNET",
        description="Which model plans on OpenRouter. Test connections shows its live price "
                    "and checks it can see images")
    planner_or_model: bpy.props.StringProperty(
        name="Model id", default="",
        description="Any OpenRouter model id, e.g. 'anthropic/claude-sonnet-5.5'. It must "
                    "support structured outputs (Test connections checks this)")
    planner_effort: bpy.props.EnumProperty(
        name="Thinking",
        items=[("OFF", "Off", "Answer directly: fastest and cheapest, weakest on multi-part "
                              "requests"),
               ("LOW", "Low", "A short think before each answer. Good default: catches most "
                              "left-out and merged steps for little extra cost"),
               ("MEDIUM", "Medium", "Longer thinking: better on long requests and fix plans; "
                                    "slower, about twice the cost"),
               ("HIGH", "High", "Most thorough; slowest and most expensive")],
        default="LOW",
        description="How much the cloud planner thinks before answering. Thinking is billed as "
                    "output tokens")
    planner_or_key: bpy.props.StringProperty(
        name="OpenRouter key (optional)", subtype='PASSWORD', default="",
        description="Leave empty to reuse the Jev key when it is an OpenRouter key (sk-or-...)")

    ollama_url: bpy.props.StringProperty(name="Ollama URL", default="http://127.0.0.1:11434")
    ollama_model: bpy.props.StringProperty(
        name="Local model", default="qwen3.8:27b",
        description="Exact Ollama model name, as shown by 'ollama list'. The default, "
                    "qwen3.8:27b (an 18 GB download), is the strongest local planner and needs "
                    "about 22 GB of graphics memory; Test connections says whether it fits and "
                    "names a smaller model if it doesn't")
    keep_alive: bpy.props.StringProperty(
        name="Keep model loaded for", default="5m",
        description="How long Ollama keeps the model in GPU memory after a request "
                    "(e.g. 30s, 5m, 0). Lower = VRAM freed sooner for Cycles")
    no_think: bpy.props.BoolProperty(
        name="Skip model 'thinking' (faster)", default=True,
        description="Ask thinking models to answer directly. The model's job here is small")
    local_think: bpy.props.EnumProperty(
        name="Thinking",
        items=[("OFF", "Off", "Answer straight away: fastest, weakest on multi-part requests"),
               ("HARD", "Planning and fixes", "Think before splitting the request into steps, "
                "planning fixes and building objects from parts; answer the small calls "
                "(arguments, checks) straight away. Free locally: it only costs time"),
               ("ALL", "Every call", "Think before every answer: most careful, slowest")],
        default="HARD",
        description="Whether the local model thinks before answering. Models that can't think "
                    "ignore this. The Planner benchmark shows what it buys on your GPU")
    ollama_ctx: bpy.props.IntProperty(
        name="Context window (tokens)", default=16384, min=4096, max=OLLAMA_CTX_MAX,
        description="How much text the local model reads at once. Ollama's default (often "
                    "4096) is too small for V12's prompts: Ollama then silently cuts off the "
                    "instructions. 16384 suits most 8-12 GB GPUs; lower it if the model gets "
                    "slow or runs out of memory, raise it for very large scenes")
    llm_timeout: bpy.props.IntProperty(
        name="Planner timeout (s)", default=180, min=10, max=1800,
        description="How long the planner may go without producing anything before V12 gives "
                    "up. With 'Stream answers' on, a slow model that is still writing or "
                    "thinking never times out; only a stalled one does")
    ollama_stream: bpy.props.BoolProperty(
        name="Stream answers", default=True,
        description="Read the local model's answer as it is written: slow models no longer "
                    "time out mid-answer, the status line shows the model thinking, and the "
                    "thinking limit works. Turn off only if your Ollama sits behind a proxy "
                    "that can't stream")
    think_limit: bpy.props.IntProperty(
        name="Thinking limit (s)", default=120, min=0, max=3600,
        description="If the local model is still thinking after this long, stop it and ask for "
                    "the answer directly. Keeps slow models from thinking for minutes. 0 = no "
                    "limit. Needs 'Stream answers'")
    jev_provider: bpy.props.EnumProperty(
        name="Jev provider",
        items=[("AUTO", "Auto (from key)", "OpenRouter if the key starts with 'sk-or-', "
                                           "otherwise TypeSafe"),
               ("OPENROUTER", "OpenRouter", "openrouter.ai — uses an OpenRouter key"),
               ("TYPESAFE", "TypeSafe", "api.typesafe.ai — uses a TypeSafe key")],
        default="AUTO")
    jev_api_key: bpy.props.StringProperty(
        name="Jev API key", subtype='PASSWORD', default="",
        description="Your OpenRouter key (sk-or-...) or TypeSafe key. Stored in Blender's "
                    "preferences. Leave empty to use OPENROUTER_API_KEY / TYPESAFE_API_KEY")
    jev_model_override: bpy.props.StringProperty(
        name="Model (optional)", default="",
        description="Leave empty for the provider default. OpenRouter: typesafe/jev-1.14 or "
                    "~typesafe/jev-latest. TypeSafe: jev-latest or a pinned version")
    jev_url_override: bpy.props.StringProperty(
        name="Endpoint (optional)", default="",
        description="Leave empty for the provider default")
    verify_after_run: bpy.props.BoolProperty(
        name="Check the result after each run", default=True,
        description="Render a few views, let Jev answer yes/no checks about them, and plan "
                    "fixes for what fails")
    auto_fix: bpy.props.BoolProperty(
        name="Fix automatically", default=False,
        description="Plan AND run fixes for failed checks without asking. Off: failed checks "
                    "are reported, you choose which to fix, and fix plans wait for Run")
    max_fix_rounds: bpy.props.IntProperty(
        name="Automatic fix rounds", default=2, min=0, max=3,
        description="With 'Fix automatically' on: how many fix rounds may run in a row")
    view_res: bpy.props.IntProperty(
        name="View size (px)", default=768, min=320, max=1568,
        description="Size of each checked view. Jev accepts 280-1568 px per side")
    max_views: bpy.props.IntProperty(
        name="Views", default=4, min=1, max=4,
        description="How many views are rendered and sent per check")
    vision_planner: bpy.props.BoolProperty(
        name="Planner sees the views too", default=True,
        description="Also send the views to the planner when it plans fixes (needs a vision "
                    "model; it falls back to text automatically)")
    use_polyhaven: bpy.props.BoolProperty(
        name="Search Poly Haven", default=True,
        description="Free CC0 models, no account needed (mostly props, furniture, plants)")
    part_views: bpy.props.BoolProperty(
        name="Show Jev the parts", default=True,
        description="When a step names a part ('the cap', 'the legs'), render the model with "
                    "each candidate part in its own colour and let Jev look at it. Off: Jev "
                    "decides from the text descriptions only (faster, cheaper)")
    texture_res: bpy.props.EnumProperty(
        name="Texture resolution", default="2k",
        items=[("1k", "1K", "Fast downloads (~2-5 MB a texture); fine for small or distant "
                            "objects"),
               ("2k", "2K", "Good detail for most close-ups (~5-15 MB a texture)"),
               ("4k", "4K", "Very detailed, large downloads (~20-60 MB a texture)")],
        description="Size of the library textures V12 downloads (Poly Haven)")
    use_icosa: bpy.props.BoolProperty(
        name="Search Icosa Gallery", default=True,
        description="No account needed. The open-source home of the old Google Poly library: "
                    "thousands of low-poly Blocks models (vehicles, animals, props) under "
                    "CC0 / CC BY")
    icosa_paintings: bpy.props.BoolProperty(
        name="Include Open Brush paintings", default=False,
        description="Icosa also hosts 3D paintings made of brush strokes. They aren't solid "
                    "meshes and their brush materials import poorly, so they're skipped unless "
                    "you turn this on")
    polypizza_key: bpy.props.StringProperty(
        name="Poly Pizza API key", subtype='PASSWORD', default="",
        description="Free: poly.pizza/settings/api (needs an account). ~10,000 low-poly models "
                    "under CC0 / CC BY, including Quaternius and Kenney vehicle packs")
    sketchfab_token: bpy.props.StringProperty(
        name="Sketchfab API token", subtype='PASSWORD', default="",
        description="Free: sketchfab.com > Settings > Password & API. Enables searching and "
                    "downloading Sketchfab's free models. Sketchfab is being wound down by Epic "
                    "in favour of Fab, so this source may stop working")
    allow_sa: bpy.props.BoolProperty(
        name="Allow share-alike (CC BY-SA)", default=True,
        description="Changes you make must be shared under the same license")
    allow_nc: bpy.props.BoolProperty(
        name="Allow non-commercial (CC BY-NC)", default=False,
        description="Only for non-commercial work, e.g. coursework. 'No derivatives' licenses "
                    "are always excluded, because rigging or editing a model changes it")
    max_download_mb: bpy.props.IntProperty(name="Max download (MB)", default=150, min=5,
                                           max=2000)
    max_faces: bpy.props.IntProperty(
        name="Max faces", default=300_000, min=1000, max=5_000_000,
        description="Skip heavier models; very dense models can make Blender slow")
    asset_cache_dir: bpy.props.StringProperty(
        name="Download folder", subtype='DIR_PATH', default="",
        description="Where downloaded models are kept and reused. Empty = Blender's user "
                    "data folder")
    keep_imported_cameras: bpy.props.BoolProperty(
        name="Keep cameras/lights that come with models", default=False)
    mark_as_asset: bpy.props.BoolProperty(
        name="Show imports in the Asset Browser", default=True,
        description="Mark each imported model's collection as an asset, with author and "
                    "license filled in")
    auto_threshold: bpy.props.FloatProperty(
        name="Auto-run above", default=0.90, min=0.5, max=1.0, subtype='FACTOR',
        description="Steps routed with at least this confidence run without asking")
    reject_threshold: bpy.props.FloatProperty(
        name="Block below", default=0.50, min=0.0, max=0.9, subtype='FACTOR',
        description="Steps routed below this confidence are blocked")
    autorun: bpy.props.BoolProperty(
        name="Run immediately when every step is confident", default=True)
    show_benchmarks: bpy.props.BoolProperty(
        name="Show benchmarks in the V12 panel",
        description="The Part, Planner, Routing and Settings benchmarks measure V12 itself. "
                    "They are for developing V12, not for regular use",
        default=False)

    def draw(self, context):
        col = self.layout.column()
        box = col.box()
        box.label(text="Planner — splits requests into steps, fills numbers", icon='CONSOLE')
        box.prop(self, "planner")
        if self.planner == "OPENROUTER":
            box.prop(self, "planner_or_preset")
            if self.planner_or_preset == "CUSTOM":
                box.prop(self, "planner_or_model")
            else:
                for j, ln in enumerate(textwrap.wrap(PLANNER_PRESETS[self.planner_or_preset][2],
                                                     90)):
                    box.label(text=ln, icon='INFO' if j == 0 else 'BLANK1')
            box.prop(self, "planner_effort", expand=True)
            for p in ("planner_or_key", "llm_timeout"):
                box.prop(self, p)
        else:
            for p in ("ollama_url", "ollama_model", "ollama_ctx", "keep_alive"):
                box.prop(self, p)
            box.prop(self, "local_think", expand=True)
            row = box.row()
            row.enabled = self.local_think != "OFF" and self.ollama_stream
            row.prop(self, "think_limit")
            box.prop(self, "ollama_stream")
            box.prop(self, "llm_timeout")
            box.label(text="Test connections names the strongest model your GPU fits; the "
                           "Planner benchmark compares models", icon='INFO')
        box = col.box()
        box.label(text="Jev — routes, picks options, gates", icon='CHECKMARK')
        for p in ("jev_provider", "jev_api_key", "jev_model_override", "jev_url_override"):
            box.prop(self, p)
        prov, url, model = resolve_jev(self.jev_provider, self.jev_api_key,
                                       self.jev_model_override, self.jev_url_override)
        box.label(text=f"Using {prov}: {model}", icon='INFO')
        box = col.box()
        box.label(text="Visual check — renders views, Jev judges, planner fixes",
                  icon='HIDE_OFF')
        box.prop(self, "verify_after_run")
        row = box.row()
        row.prop(self, "auto_fix")
        sub = row.row()
        sub.enabled = self.auto_fix
        sub.prop(self, "max_fix_rounds")
        box.prop(self, "max_views")
        row = box.row()
        row.prop(self, "view_res")
        row.prop(self, "vision_planner")
        box = col.box()
        box.label(text="Model libraries — free models, license-checked", icon='ASSET_MANAGER')
        row = box.row()
        row.prop(self, "use_polyhaven")
        row.prop(self, "texture_res")
        box.prop(self, "part_views")
        row.prop(self, "keep_imported_cameras")
        row = box.row()
        row.prop(self, "use_icosa")
        sub = row.row()
        sub.enabled = self.use_icosa
        sub.prop(self, "icosa_paintings")
        box.prop(self, "polypizza_key")
        box.prop(self, "sketchfab_token")
        row = box.row()
        row.prop(self, "allow_sa")
        row.prop(self, "allow_nc")
        row = box.row()
        row.prop(self, "max_download_mb")
        row.prop(self, "max_faces")
        box.prop(self, "asset_cache_dir")
        box.prop(self, "mark_as_asset")
        box = col.box()
        box.label(text="Gating", icon='LOCKED')
        row = box.row()
        row.prop(self, "auto_threshold")
        row.prop(self, "reject_threshold")
        box.prop(self, "autorun")
        box = col.box()
        box.label(text="Development", icon='EXPERIMENTAL')
        box.prop(self, "show_benchmarks")


class _Defaults:
    """Used when the script is run from the Text Editor instead of installed."""
    ollama_url = "http://127.0.0.1:11434"
    ollama_model = "qwen3.8:27b"
    keep_alive = "5m"
    no_think = True
    llm_timeout = 180
    ollama_ctx = 16384
    planner = "OLLAMA"
    planner_or_preset = "SONNET"
    planner_or_model = ""
    planner_effort = "LOW"
    local_think = "HARD"
    ollama_stream = False  # scripts and tests without preferences: plain one-shot calls
    think_limit = 120
    planner_or_key = ""
    jev_provider = "AUTO"
    jev_api_key = ""
    jev_model_override = ""
    jev_url_override = ""
    verify_after_run = True
    auto_fix = False
    max_fix_rounds = 2
    view_res = 768
    max_views = 4
    vision_planner = True
    use_polyhaven = True
    texture_res = "2k"
    part_views = True
    use_icosa = True
    icosa_paintings = False
    sketchfab_token = ""
    polypizza_key = ""
    allow_sa = True
    allow_nc = False
    max_download_mb = 150
    max_faces = 300_000
    asset_cache_dir = ""
    keep_imported_cameras = False
    mark_as_asset = True
    auto_threshold = 0.90
    reject_threshold = 0.50
    autorun = True
    show_benchmarks = False


def get_prefs():
    try:
        return bpy.context.preferences.addons[__name__].preferences
    except Exception:
        return _Defaults


JEV_PROVIDERS = {
    "OPENROUTER": ("OpenRouter", "https://openrouter.ai/api/alpha/decisions", "typesafe/jev-1.14",
                   "OPENROUTER_API_KEY"),
    "TYPESAFE": ("TypeSafe", "https://api.typesafe.ai/v1/systemone", "jev-latest",
                 "TYPESAFE_API_KEY"),
}


def resolve_jev(provider, key, model_override="", url_override=""):
    """Returns (provider name, endpoint, model). Same request format on both providers."""
    key = (key or "").strip()
    if provider == "AUTO":
        if not key:
            provider = "OPENROUTER" if os.environ.get("OPENROUTER_API_KEY") else "TYPESAFE"
        else:
            provider = "OPENROUTER" if key.startswith("sk-or-") else "TYPESAFE"
    name, url, model, _ = JEV_PROVIDERS[provider]
    return name, (url_override.strip() or url), (model_override.strip() or model)


def _asset_cache_dir(p):
    d = bpy.path.abspath(p.asset_cache_dir.strip()) if p.asset_cache_dir.strip() else ""
    if not d:
        try:
            d = bpy.utils.user_resource('DATAFILES', path="v12_asset_cache", create=True)
        except Exception:
            d = os.path.join(tempfile.gettempdir(), "v12_asset_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _cloud_model(p):
    """The OpenRouter model id the preferences point at."""
    preset = getattr(p, "planner_or_preset", "SONNET")
    if preset == "CUSTOM" or preset not in PLANNER_PRESETS:
        return p.planner_or_model.strip() or DEFAULT_CLOUD_PLANNER
    return PLANNER_PRESETS[preset][0]


def cfg_from_prefs():
    p = get_prefs()
    key = p.jev_api_key.strip()
    if not key:
        key = (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("TYPESAFE_API_KEY", "")).strip()
    prov, jurl, jmodel = resolve_jev(p.jev_provider, key, p.jev_model_override,
                                     p.jev_url_override)
    overridden = bool(p.jev_url_override.strip())
    planner_key = p.planner_or_key.strip() or (key if key.startswith("sk-or-") else "") or \
        os.environ.get("OPENROUTER_API_KEY", "").strip()
    return {
        "planner": p.planner, "planner_model": _cloud_model(p),
        "planner_effort": getattr(p, "planner_effort", "LOW"), "planner_key": planner_key,
        "local_think": getattr(p, "local_think", "HARD"),
        "ollama_stream": bool(getattr(p, "ollama_stream", False)),
        "think_limit": int(getattr(p, "think_limit", 120)),
        "ollama_url": p.ollama_url.rstrip("/"), "ollama_model": p.ollama_model.strip(),
        "keep_alive": p.keep_alive.strip() or "5m", "no_think": p.no_think,
        "llm_timeout": p.llm_timeout, "ollama_ctx": p.ollama_ctx,
        "jev_key": key, "jev_provider_name": prov, "jev_url": jurl, "jev_model": jmodel,
        "jev_url_overridden": overridden,
        "auto": p.auto_threshold, "reject": p.reject_threshold, "autorun": p.autorun,
        "use_polyhaven": p.use_polyhaven, "sketchfab_token": p.sketchfab_token.strip(),
        "texture_res": p.texture_res, "part_views": p.part_views,
        "polypizza_key": p.polypizza_key.strip(),
        "use_icosa": p.use_icosa, "icosa_paintings": p.icosa_paintings,
        "allow_sa": p.allow_sa, "allow_nc": p.allow_nc,
        "max_download_mb": p.max_download_mb, "max_faces": p.max_faces,
        "asset_cache": _asset_cache_dir(p), "keep_imported_cameras": p.keep_imported_cameras,
        "mark_as_asset": p.mark_as_asset,
        "verify": p.verify_after_run, "auto_fix": p.auto_fix,
        "max_fix_rounds": p.max_fix_rounds,
        "view_res": p.view_res, "max_views": p.max_views, "vision_planner": p.vision_planner,
    }


# =============================================================================
# 16. UI state, background jobs, operators, panel
# =============================================================================

class V12Step(bpy.types.PropertyGroup):
    instruction: bpy.props.StringProperty()
    tool: bpy.props.StringProperty()
    args_json: bpy.props.StringProperty()
    status: bpy.props.StringProperty(default="ready")
    reason: bpy.props.StringProperty()
    route: bpy.props.StringProperty()
    confidence: bpy.props.FloatProperty()
    approved: bpy.props.BoolProperty(name="Approve", default=False)
    result: bpy.props.StringProperty()


class V12Check(bpy.types.PropertyGroup):
    question: bpy.props.StringProperty()
    prob: bpy.props.FloatProperty()
    passed: bpy.props.BoolProperty()
    use: bpy.props.BoolProperty(
        name="Fix", default=True,
        description="Include this failed check in the fix. Untick it if the check is wrong: it "
                    "is then ignored")


class V12State(bpy.types.PropertyGroup):
    prompt: bpy.props.StringProperty(
        name="Request", default="",
        description="What should happen in the scene? e.g. 'add a crate, bevel it and make "
                    "it brushed metal'")
    status: bpy.props.StringProperty(default="Ready")
    busy: bpy.props.BoolProperty(default=False)
    steps: bpy.props.CollectionProperty(type=V12Step)
    show_details: bpy.props.BoolProperty(name="Show routing details", default=False)
    test_result: bpy.props.StringProperty(default="")
    last_request: bpy.props.StringProperty(default="")
    checks: bpy.props.CollectionProperty(type=V12Check)
    verify_round: bpy.props.IntProperty(default=0)
    failed_json: bpy.props.StringProperty(default="[]")
    views_dir: bpy.props.StringProperty(default="")
    plan_label: bpy.props.StringProperty(default="Plan")
    auto_ran: bpy.props.BoolProperty(default=False)


_JOBS = {}  # id -> poll function; each background job polls its own queue


def _redraw():
    wm = bpy.context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _start_job(target, args, on_done, on_error=None):
    """Run target(*args, report=...) on a thread; on_done(result) runs on the main thread and
    may start another job (the visual check chains plan -> run -> check -> fix)."""
    q = queue.Queue()

    def run():
        _TLS.note = lambda m: q.put(("note", m))  # live progress from a slow local model
        try:
            q.put(("done", target(*args, report=lambda m: q.put(("status", m)))))
        except ServiceError as e:
            q.put(("error", str(e)))
        except Exception as e:
            traceback.print_exc()
            q.put(("error", f"Unexpected error: {e}"))

    key = id(q)

    def poll():
        return _poll_queue(key, q, on_done, on_error)

    _JOBS[key] = poll
    bpy.context.window_manager.v12.busy = True
    threading.Thread(target=run, daemon=True).start()
    bpy.app.timers.register(poll, first_interval=0.1)


def _poll_queue(key, q, on_done, on_error=None):
    _drain_main_calls()  # renders the planner asked for (pictures of parts)
    st = bpy.context.window_manager.v12
    finished = False
    while True:
        try:
            kind, payload = q.get_nowait()
        except queue.Empty:
            break
        if kind == "status":
            _JOB_STATUS[key] = payload
            st.status = payload
        elif kind == "note":
            base = _JOB_STATUS.get(key, st.status)
            _JOB_STATUS.setdefault(key, base)
            st.status = f"{base}  [{payload}]" if payload else base
        elif kind == "error":
            st.status = on_error(payload) if on_error else payload
            log(f"ERROR {payload}")
            finished = True
        elif kind == "done":
            finished = True
            _JOBS.pop(key, None)
            st.busy = bool(_JOBS)  # clear before on_done, which may run or start a job
            try:
                on_done(payload)
            except Exception as e:
                traceback.print_exc()
                st.status = f"Unexpected error: {e}"
    if finished:
        _JOBS.pop(key, None)
        _JOB_STATUS.pop(key, None)
        st.busy = bool(_JOBS)
        _redraw()
        return None
    _redraw()
    return 0.1


_JOB_STATUS = {}  # job key -> its last status line, so live notes can be appended to it


def _poll_job():
    """Pump every running job once (used by tests; Blender's timers do this normally)."""
    for poll in list(_JOBS.values()):
        poll()
    return 0.1 if _JOBS else None


_APPLIED = []  # (tool, args) applied for the current request, across fix rounds


def _step_key(tool, args):
    a = {k: v for k, v in (args or {}).items() if k not in ("candidates",)}
    return tool, json.dumps(a, sort_keys=True)


def _on_plan_done(result):
    _APPLIED.clear()  # a new request
    _load_plan(result["plan"], result["usage"], "Plan")


def _usage_summary(u):
    cost = u.get("jev_cost", 0.0)
    return (f"{u['jev_calls']} Jev calls, {u['jev_tokens']:,} tokens (≈${cost:.5f}), "
            f"{u['llm_calls']} planner calls"
            + (f" (≈${u['llm_cost']:.4f}, {u['llm_model'].split('/')[-1]})"
               if u.get("llm_model") else
               f" (≈${u['llm_cost']:.4f})" if u.get("llm_cost") else
               f" (local, {u['llm_out_tokens'] / u['llm_gen_s']:.0f} tokens/s"
               + (f", thought on {u['llm_thought']}" if u.get("llm_thought") else "") + ")"
               if u.get("llm_gen_s") else " (local)")
            + (f" [planner fell back to: {', '.join(u['llm_fallbacks'])}]"
               if u.get("llm_fallbacks") else "")
            + (f", largest prompt {u['llm_prompt_max']:,} of {u['llm_ctx']:,} tokens"
               if u.get("llm_prompt_max") and u.get("llm_ctx") else "")
            + f", {u.get('seconds', 0)} s")


def _load_plan(plan, usage, label, autorun=None):
    st = bpy.context.window_manager.v12
    cfg = cfg_from_prefs()
    st.plan_label = label
    st.steps.clear()
    for p in plan:
        item = st.steps.add()
        item.instruction = p["instruction"]
        item.tool = p["tool"]
        item.args_json = json.dumps(p["args"])
        item.status = p["status"]
        item.reason = p["reason"]
        item.route = " | ".join(p["route"])
        item.confidence = p["confidence"]
        log(f"STEP {item.instruction!r} -> {item.tool or '-'} [{item.status}] "
            f"{item.args_json} :: {item.route} :: {item.reason}")
    if usage.get("checks"):
        log(f"CHECKS {usage['checks']}")
    summary = _usage_summary(usage)
    log(f"{label.upper()} {summary}")
    all_ready = len(st.steps) > 0 and all(s.status == "ready" for s in st.steps)
    if autorun is None:
        autorun = cfg["autorun"]
    if all_ready and autorun:
        st.status = f"{label} ready ({summary}) — running it now, because Jev is confident " \
                    "about every step…"
        st.auto_ran = True
        _run_from_timer()
    else:
        st.auto_ran = False
        st.status = f"{label}: review the steps, then press Run. Nothing changes until you do. " \
                    f"({summary})"


def _run_from_timer():
    try:
        with _override():
            bpy.ops.v12.run('EXEC_DEFAULT')
    except Exception:
        traceback.print_exc()
        _do_run(bpy.context.window_manager.v12)


def _do_run(st):
    for i, s in enumerate(st.steps):
        if s.status == "blocked":
            st.status = f"Step {i + 1} is blocked — remove it (×) or rephrase the request."
            return False
        if s.status == "confirm" and not s.approved:
            st.status = f"Step {i + 1} needs your approval — tick its checkbox, then Run."
            return False
    todo = [s for s in st.steps if s.status not in ("done",)]
    if not todo:
        st.status = ("Nothing to run: every step is already applied. Plans run by themselves "
                     "when Jev is confident about every step; untick 'Run immediately when "
                     "every step is confident' in the preferences to always review first.")
        return False
    cfg_dl = cfg_from_prefs()
    pending = []
    for s in todo:
        if TOOLS.get(s.tool, {}).get("downloads"):
            try:
                a = json.loads(json.loads(s.args_json).get("asset") or "{}")
            except ValueError:
                a = {}
            if a and not asset_ready(cfg_dl, a):
                pending.append(a)
    if pending:  # fetch first (background), then run the whole plan
        st.status = f"Downloading {len(pending)} model(s) / texture(s)…"
        log("DOWNLOAD " + "; ".join(f"{a['title']} ({a['source_label']})" for a in pending))
        _start_job(download_assets, (cfg_dl, pending), _after_download,
                   on_error=lambda m: f"{m} Nothing in the scene was changed.")
        return True
    touched = []
    results = execute_plan([{"tool": s.tool, "args": json.loads(s.args_json)} for s in todo],
                           touched)
    for s, (status, msg) in zip(todo, results):
        s.status, s.result = status, msg
        log(f"RUN {s.tool}: {status} — {msg} | {s.args_json[:300]}")
        if status == "done":
            _APPLIED.append(_step_key(s.tool, json.loads(s.args_json or "{}")))
    failed = next((i for i, s in enumerate(st.steps) if s.status == "failed"), None)
    if failed is None:
        how = " automatically (Jev was confident about every step)" if st.auto_ran else ""
        st.auto_ran = False
        st.status = f"Done — {len(todo)} step(s) applied{how}. Ctrl+Z undoes the whole plan."
        cfg = cfg_from_prefs()
        if cfg["verify"] and todo:
            skip = _skip_check_reason([s.tool for s in todo])
            if skip:
                st.status += f" (Visual check skipped: {skip}.)"
            else:
                begin_visual_check(st, touched, st.verify_round, cfg, after_run=True,
                                   pictures=not _settings_only(todo))
    else:
        st.status = (f"Step {failed + 1} failed: {st.steps[failed].result}. Earlier steps were "
                     "applied (Ctrl+Z to undo them).")
    _redraw()
    return True


def _after_download(result):
    st = bpy.context.window_manager.v12
    for title, how in result["done"]:
        log(f"DOWNLOADED {title} ({how})")
    st.status = "Download finished — running the plan…"
    _run_from_timer()


def _skip_check_reason(tools):
    if any(t in ("render", "export_gltf") for t in tools):
        return "the plan rendered or exported"
    try:
        if bpy.app.is_job_running('RENDER'):
            return "a render is running"
    except Exception:
        pass
    return ""


_SETTINGS_TOOLS = {"render_settings", "set_frame_range"}


def _settings_only(steps):
    """True when every step only changed scene-wide settings (render, output, colour, world),
    which no picture of the objects shows (0.21.1)."""
    for s in steps:
        if s.tool in _SETTINGS_TOOLS:
            continue
        if s.tool == "change_setting":
            try:
                owner = json.loads(s.args_json or "{}").get("owner", "")
            except ValueError:
                owner = ""
            if owner.startswith("|"):
                continue
        return False
    return bool(steps)


def begin_visual_check(st, focus, round_no, cfg=None, keep_checks=None, after_run=False,
                       pictures=True):
    """Main thread: capture views + measurements, then judge/fix on a background job.
    pictures=False: a plan that only changed settings is judged from the settings as read
    back from Blender (they are in the facts), not from pictures that can't show them."""
    cfg = cfg or cfg_from_prefs()
    request = st.last_request or st.prompt.strip()
    if not request:
        st.status = "Type the request to check against first."
        return False
    if keep_checks is None:
        keep_checks = round_no > 0
    st.status = "Capturing views…"
    try:
        facts = scene_facts(focus)
        views = capture_views(focus, cfg) if pictures and cfg.get("max_views", 4) > 0 else []
    except ToolError as e:
        st.status = f"Visual check skipped: {e}."
        return False
    except Exception as e:
        traceback.print_exc()
        st.status = f"Couldn't capture views: {e}"
        return False
    st.views_dir = os.path.dirname(views[0]["path"]) if views else ""
    log(f"VIEWS {len(views)}: " + "; ".join(f"{v['label']} {v['size'][0]}x{v['size'][1]}"
                                            for v in views))
    log("FACTS\n" + facts)
    checks = [c.question for c in st.checks] if keep_checks else []
    light_views = [{"label": v["label"], "b64": v["b64"]} for v in views]
    _LAST_CAPTURE.update(request=request, facts=facts, views=light_views,
                         settings_only=not pictures)
    _start_job(verify_job, (cfg, request, checks, facts, light_views, round_no),
               _on_verify_done,
               on_error=lambda msg: ("Plan applied, but the visual check couldn't run: "
                                     if after_run else "The visual check couldn't run: ") + msg)
    return True


_LAST_CAPTURE = {}  # facts + views of the latest check, reused when the user asks for a fix


def _on_verify_done(result):
    st = bpy.context.window_manager.v12
    cfg = cfg_from_prefs()
    try:
        prev_failed = set(json.loads(st.failed_json or "[]"))
    except ValueError:
        prev_failed = set()
    ignored = {c.question for c in st.checks if not c.passed and not c.use}
    st.checks.clear()
    for q, p in result["checks"]:
        c = st.checks.add()
        c.question, c.prob, c.passed = q, p, p >= PASS_THRESHOLD
        c.use = q not in ignored
        log(f"CHECK {'PASS' if c.passed else 'FAIL'} {p:.0%} {q}")
    for q, why in result.get("rejected", []):
        log(f"CHECK REJECTED {q} — {why}")
    failed = [q for q, p in result["checks"] if p < PASS_THRESHOLD and q not in ignored]
    n_ignored = sum(1 for q, p in result["checks"] if p < PASS_THRESHOLD and q in ignored)
    st.failed_json = json.dumps(failed)
    n, k = len(result["checks"]), len(failed)
    u = result["usage"]
    cost = u.get("jev_cost", 0.0) + u.get("llm_cost", 0.0)
    mode = (" (judged from the settings as read back from Blender: pictures can't show them)"
            if _LAST_CAPTURE.get("settings_only") else
            " (judged from measurements only: Jev didn't accept the images)"
            if result["text_only"] else "")
    if any(q == "(fallback)" for q, _ in result.get("rejected", [])):
        mode += " (the planner's checks were unusable, so each part of your request was checked)"
    log(f"VERIFY round {result['round']}: {n - k}/{n} passed{mode} :: {_usage_summary(u)}")
    ign = f", {n_ignored} ignored" if n_ignored else ""
    if not failed:
        st.status = f"Visual check passed: {n - n_ignored} of {n}{ign}{mode}. (≈${cost:.5f})"
        return
    if result["round"] > 0 and set(failed) == prev_failed:
        st.status = (f"{k} of {n} checks still fail after the fix. Untick any you disagree with, "
                     "or press Plan fix to try again. Ctrl+Z undoes the fix.")
        return
    if cfg["auto_fix"] and result["round"] < cfg["max_fix_rounds"]:
        start_fix(st, cfg)
        return
    st.status = (f"{k} of {n} checks failed{ign}{mode}. Untick any check you think is wrong, "
                 "then press Plan fix. Nothing changes until you Run the fix.")


def start_fix(st, cfg=None):
    """Plan fixes for the failed checks the user kept ticked (background job)."""
    cfg = cfg or cfg_from_prefs()
    failed = [(c.question, c.prob) for c in st.checks if not c.passed and c.use]
    if not failed:
        st.status = "No failed checks are ticked for fixing."
        return False
    if _LAST_CAPTURE.get("request") != (st.last_request or st.prompt.strip()):
        st.status = "Press Check result first, so the fix is planned from the current scene."
        return False
    def used(s):
        try:
            a = {k: v for k, v in json.loads(s.args_json or "{}").items()
                 if k not in ("candidates", "asset", "region") and v not in ("", None)}
        except ValueError:
            a = {}
        return json.dumps(a)[:220]
    prev = [f"{s.instruction} -> {s.tool or 'no tool'} {used(s)} ({s.status})"
            for s in st.steps]
    passed = [(c.question, c.prob) for c in st.checks if c.passed]
    _start_job(fix_job, (cfg, _LAST_CAPTURE["request"], _LAST_CAPTURE["facts"],
                         _LAST_CAPTURE["views"], failed, prev, scene_snapshot(), passed),
               _on_fix_done)
    return True


def _on_fix_done(result):
    st = bpy.context.window_manager.v12
    cfg = cfg_from_prefs()
    if not result["plan"]:
        st.status = ("The planner found no fix with the available tools. The failed checks may "
                     "need a manual change, or may be wrong (untick them).")
        return
    st.verify_round += 1
    for q, p in result["failed"]:
        log(f"FIXING {p:.0%} {q}")
    for step in result["plan"]:
        if step.get("tool") and _step_key(step["tool"], step.get("args")) in _APPLIED:
            step["status"] = "confirm" if step["status"] != "blocked" else "blocked"
            step["reason"] = ("Exactly repeats a step that already ran and still failed the "
                              "check, so it would likely change nothing — edit the request or "
                              "untick the check" + ("; " + step["reason"] if step["reason"]
                                                    else ""))
    _load_plan(result["plan"], result["usage"], f"Proposed fix {st.verify_round}",
               autorun=cfg["auto_fix"] and cfg["autorun"])


class V12_OT_plan(bpy.types.Operator):
    bl_idname = "v12.plan"
    bl_label = "Go"
    bl_description = "Plan the request with the local model and Jev (runs automatically if "
    "every step is confident)"

    def execute(self, context):
        st = context.window_manager.v12
        prompt = st.prompt.strip()
        if st.busy:
            self.report({'WARNING'}, "Already working")
            return {'CANCELLED'}
        if not prompt:
            self.report({'WARNING'}, "Type a request first")
            return {'CANCELLED'}
        cfg = cfg_from_prefs()
        planner = (f"{cfg['planner_model']}, thinking {cfg['planner_effort'].lower()}"
                   if cfg["planner"] == "OPENROUTER" else cfg["ollama_model"])
        log(f"REQUEST {prompt!r} (planner {planner}, Jev {cfg['jev_model']})")
        st.steps.clear()
        st.checks.clear()
        st.last_request, st.verify_round, st.failed_json = prompt, 0, "[]"
        st.status = "Starting…"
        _start_job(build_plan, (cfg, prompt, scene_snapshot()), _on_plan_done)
        return {'FINISHED'}


class V12_OT_run(bpy.types.Operator):
    bl_idname = "v12.run"
    bl_label = "Run"
    bl_description = "Execute the planned steps (one Ctrl+Z undoes all of them)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        st = context.window_manager.v12
        if st.busy:
            return {'CANCELLED'}
        return {'FINISHED'} if _do_run(st) else {'CANCELLED'}


class V12_OT_remove_step(bpy.types.Operator):
    bl_idname = "v12.remove_step"
    bl_label = "Remove step"
    bl_description = "Drop this step from the plan"
    index: bpy.props.IntProperty()

    def execute(self, context):
        st = context.window_manager.v12
        if 0 <= self.index < len(st.steps):
            st.steps.remove(self.index)
        return {'FINISHED'}


class V12_OT_clear(bpy.types.Operator):
    bl_idname = "v12.clear"
    bl_label = "Clear"
    bl_description = "Clear the plan"

    def execute(self, context):
        st = context.window_manager.v12
        st.steps.clear()
        st.checks.clear()
        st.verify_round, st.failed_json, st.plan_label = 0, "[]", "Plan"
        _LAST_CAPTURE.clear()
        st.status = "Ready"
        return {'FINISHED'}


class V12_OT_check(bpy.types.Operator):
    bl_idname = "v12.check"
    bl_label = "Check result"
    bl_description = ("Render views of the scene and let Jev check them against the request "
                      "(selected objects are the focus; fixes are planned for what fails)")

    def execute(self, context):
        st = context.window_manager.v12
        if st.busy:
            return {'CANCELLED'}
        request = st.prompt.strip() or st.last_request
        if not request:
            self.report({'WARNING'}, "Type the request to check against first")
            return {'CANCELLED'}
        same = request == st.last_request and len(st.checks) > 0  # keep checks + ignores
        if not same:
            st.checks.clear()
            st.failed_json = "[]"
        st.last_request, st.verify_round = request, 0
        focus = [o for o in context.view_layer.objects if o.select_get()]
        ok = begin_visual_check(st, focus, 0, keep_checks=same)
        return {'FINISHED'} if ok else {'CANCELLED'}


class V12_OT_fix(bpy.types.Operator):
    bl_idname = "v12.fix"
    bl_label = "Plan fix"
    bl_description = ("Plan steps that fix the ticked failed checks. The plan is shown for you "
                      "to review; nothing changes until you press Run")

    @classmethod
    def poll(cls, context):
        st = context.window_manager.v12
        return not st.busy and any(not c.passed and c.use for c in st.checks)

    def execute(self, context):
        return {'FINISHED'} if start_fix(context.window_manager.v12) else {'CANCELLED'}


class V12_OT_pick_asset(bpy.types.Operator):
    bl_idname = "v12.pick_asset"
    bl_label = "Use this"
    bl_description = ("Use this model or texture for the step. You still approve the download "
                      "(OK) and press Run; nothing is downloaded before that")
    step: bpy.props.IntProperty()
    index: bpy.props.IntProperty()

    def execute(self, context):
        st = context.window_manager.v12
        if st.busy or not 0 <= self.step < len(st.steps):
            return {'CANCELLED'}
        s = st.steps[self.step]
        cands, _ = _step_candidates(s)
        if not 0 <= self.index < len(cands):
            return {'CANCELLED'}
        c = cands[self.index]
        args = json.loads(s.args_json or "{}")
        args["asset"] = json.dumps({k: c.get(k) for k in _ASSET_KEYS})
        s.args_json = json.dumps(args)
        lic = c.get("license_label") or c.get("license")
        s.reason = (f"Downloads '{c['title']}' by {c['author']} from {c['source_label']} — "
                    f"{lic}; your pick; {TOOLS[s.tool]['confirm']}")
        s.status, s.approved = "confirm", False
        waiting = f"waits for step {self.step + 1}, which makes"
        for later in list(st.steps)[self.step + 1:]:
            if waiting in later.reason:  # that step is no longer blocked
                later.reason = "; ".join(
                    (f"uses the model from step {self.step + 1}" if part.startswith(waiting)
                     else part) for part in later.reason.split("; "))
        log(f"PICKED {c['title']} ({c['source_label']}) for step {self.step + 1}")
        st.status = f"Using '{c['title']}'. Tick OK on step {self.step + 1}, then press Run."
        return {'FINISHED'}


class V12_OT_open_views(bpy.types.Operator):
    bl_idname = "v12.open_views"
    bl_label = "Open views"
    bl_description = ("Open the folder with the images the checks were judged on. They are "
                      "also in the Image Editor as 'V12 View 1-4'")

    def execute(self, context):
        folder = context.window_manager.v12.views_dir
        if not folder or not os.path.isdir(folder):
            self.report({'WARNING'}, "No views captured yet")
            return {'CANCELLED'}
        bpy.ops.wm.path_open(filepath=folder)
        return {'FINISHED'}


# =============================================================================
# 12d. Part benchmark: how well does Jev find the part a user means?
# =============================================================================
# Ten small models built three different ways (separate objects; one mesh made of separate
# pieces; one mesh with several materials), every name meaningless, with questions whose
# answers are known. Each question is asked twice — text descriptions only, and with the
# colour-coded pictures — so the report shows what the pictures add.

def _bench_build(coll):
    """Make the models in `coll`. Returns [{model, top, questions: [(words, ids)]}]."""
    import bmesh
    n = [0]

    def new_mesh(build, mats=()):
        n[0] += 1
        bm = bmesh.new()
        build(bm)
        me = bpy.data.meshes.new(f"Mesh.{n[0]:03d}")
        bm.to_mesh(me)
        bm.free()
        for m in mats:
            me.materials.append(bpy.data.materials.new(m))
        o = bpy.data.objects.new(f"Mesh.{n[0]:03d}", me)
        coll.objects.link(o)
        return o

    def group(parts):
        n[0] += 1
        e = bpy.data.objects.new(f"Empty.{n[0]:03d}", None)
        coll.objects.link(e)
        for p in parts:
            p.parent = e
        return e

    def box(bm, sx, sy, sz, x, y, z):
        bmesh.ops.create_cube(bm, size=1, matrix=Matrix.Translation((x, y, z)) @
                              Matrix.Diagonal((sx, sy, sz, 1)))

    def cyl(bm, r, h, x, y, z, axis="z", r2=None, seg=16, caps=True):
        rot = Matrix.Identity(4) if axis == "z" else \
            Matrix.Rotation(math.radians(90), 4, "Y" if axis == "x" else "X")
        bmesh.ops.create_cone(bm, cap_ends=caps, segments=seg, radius1=r,
                              radius2=r if r2 is None else r2, depth=h,
                              matrix=Matrix.Translation((x, y, z)) @ rot)

    def ball(bm, r, x, y, z):
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=r,
                                  matrix=Matrix.Translation((x, y, z)))

    def ring(bm, big, small, x, y, z, axis="x", seg=24, half=False):
        """A torus (a wheel or a handle) built vertex by vertex."""
        k = seg // 2 + 1 if half else seg
        rows = []
        for i in range(k):
            a = (math.pi if half else 2 * math.pi) * i / (seg // 2 if half else seg) - \
                (math.pi / 2 if half else 0)
            row = []
            for j in range(8):
                b = 2 * math.pi * j / 8
                d = big + small * math.cos(b)
                p = (d * math.cos(a), d * math.sin(a), small * math.sin(b))
                p = {"x": (p[2], p[0], p[1]), "y": (p[0], p[2], p[1]),
                     "z": p}[axis]
                row.append(bm.verts.new((x + p[0], y + p[1], z + p[2])))
            rows.append(row)
        for i in range(k if not half else k - 1):
            r1, r2 = rows[i], rows[(i + 1) % k]
            for j in range(8):
                bm.faces.new((r1[j], r1[(j + 1) % 8], r2[(j + 1) % 8], r2[j]))

    def piece_at(o, point):
        pcs = _loose_pieces(o)
        me = o.data
        best = min(range(len(pcs)), key=lambda k: (
            sum((me.polygons[f].center for f in pcs[k]), Vector()) / len(pcs[k]) -
            Vector(point)).length)
        return f"{o.name}#piece{best}"

    def part_at(o, parent, point):
        """The id of the sub-part of region `parent` of o whose centre is nearest to point."""
        steps = _child_steps(o, parent)
        me = o.data

        def mid(st_):
            fs = _faces_of(o, f"{parent}.{st_}" if parent else st_)
            return sum((me.polygons[f].center for f in fs), Vector()) / len(fs)
        best = min(steps, key=lambda st_: (mid(st_) - Vector(point)).length)
        return f"{o.name}#{parent + '.' if parent else ''}{best}"

    models = []
    # 1. chair: separate objects
    seat = new_mesh(lambda b: box(b, .45, .45, .05, 0, 0, .45))
    back = new_mesh(lambda b: box(b, .45, .05, .5, 0, .2, .72))
    legs = [new_mesh(lambda b, x=x, y=y: box(b, .04, .04, .43, x, y, .215))
            for x, y in ((-.2, -.2), (.2, -.2), (-.2, .2), (.2, .2))]
    models.append({"model": "chair (separate objects)", "top": group([seat, back, *legs]),
                   "questions": [("the seat", [seat.name]), ("the backrest", [back.name]),
                                 ("the legs", [x.name for x in legs]),
                                 ("the front-left leg", [legs[0].name])]})
    # 2. table: one mesh, separate pieces, one material
    def table(b):
        box(b, 1.2, .7, .04, 0, 0, .74)
        for x, y in ((-.55, -.3), (.55, -.3), (-.55, .3), (.55, .3)):
            box(b, .05, .05, .72, x, y, .36)
    t = new_mesh(table, ["Material.010"])
    models.append({"model": "table (one mesh, separate pieces)", "top": t, "questions": [
        ("the tabletop", [piece_at(t, (0, 0, .74))]),
        ("the table legs", [piece_at(t, (x, y, .36)) for x, y in
                            ((-.55, -.3), (.55, -.3), (-.55, .3), (.55, .3))]),
        ("the back-right table leg", [piece_at(t, (.55, .3, .36))])]})
    # 3. mug: one mesh, open cup + ring handle
    def mug(b):
        cyl(b, .04, .1, 0, 0, .05)
        top = max(b.faces, key=lambda f: f.calc_center_median().z)
        bmesh.ops.delete(b, geom=[top], context='FACES')
        ring(b, .028, .007, .043, 0, .05, axis="y", half=True)
    m = new_mesh(mug, ["Material.011"])
    models.append({"model": "mug (one mesh, separate pieces)", "top": m, "questions": [
        ("the handle", [piece_at(m, (.06, 0, .05))]), ("the cup", [piece_at(m, (0, 0, .05))])]})
    # 4. lamp: separate objects
    base = new_mesh(lambda b: cyl(b, .12, .03, 0, 0, .015))
    pole = new_mesh(lambda b: cyl(b, .012, .5, 0, 0, .28))
    shade = new_mesh(lambda b: cyl(b, .18, .2, 0, 0, .58, r2=.08, seg=24, caps=False))
    models.append({"model": "lamp (separate objects)", "top": group([base, pole, shade]),
                   "questions": [("the lampshade", [shade.name]), ("the pole", [pole.name]),
                                 ("the base", [base.name])]})
    # 5. perfume bottle: one mesh, body + cap
    def bottle(b):
        cyl(b, .03, .1, 0, 0, .05, seg=8)
        box(b, .04, .04, .03, 0, 0, .115)
    pb = new_mesh(bottle, ["Material.012"])
    models.append({"model": "perfume bottle (one mesh, separate pieces)", "top": pb,
                   "questions": [("the cap", [piece_at(pb, (0, 0, .115))]),
                                 ("the body of the bottle", [piece_at(pb, (0, 0, .05))])]})
    # 6. toy car: separate objects
    body = new_mesh(lambda b: box(b, 1.8, 4.0, .6, 0, 0, .55))
    cabin = new_mesh(lambda b: box(b, 1.5, 2.0, .5, 0, .3, 1.1))
    wheels = [new_mesh(lambda b, x=x, y=y: cyl(b, .35, .25, x, y, .35, axis="x"))
              for x, y in ((-.95, -1.3), (.95, -1.3), (-.95, 1.3), (.95, 1.3))]
    lights = [new_mesh(lambda b, x=x: ball(b, .1, x, -2.0, .6)) for x in (-.6, .6)]
    models.append({"model": "toy car (separate objects)",
                   "top": group([body, cabin, *wheels, *lights]), "questions": [
                       ("the wheels", [w.name for w in wheels]),
                       ("the front wheels", [wheels[0].name, wheels[1].name]),
                       ("the rear-left wheel", [wheels[2].name]),
                       ("the headlights", [x.name for x in lights]),
                       ("the cabin", [cabin.name]), ("the car body", [body.name])]})
    # 7. bookshelf: one mesh, three materials
    def shelf(b):
        for x in (-.4, .4):
            box(b, .03, .3, 1.6, x, 0, .8)
        for z in (.015, 1.585):
            box(b, .83, .3, .03, 0, 0, z)
        for z in (.42, .8, 1.18):
            box(b, .77, .28, .025, 0, -.01, z)
        box(b, .83, .01, 1.6, 0, .155, .8)
    bs = new_mesh(shelf, ["Material.013", "Material.014", "Material.015"])
    # One material per board, by the order the boards were made (6 faces each): 4 frame
    # boards, 3 shelves, the back. (Up to 0.18.0 this went by where a face's centre was,
    # which put two faces of the side boards with the shelves and split the back panel in
    # two — so two of the expected answers were themselves wrong.)
    for p in bs.data.polygons:
        p.material_index = 0 if p.index < 24 else 1 if p.index < 42 else 2
    # 'the middle shelf', not 'the top shelf': the frame's top board is a top shelf too
    models.append({"model": "bookshelf (one mesh, three materials)", "top": bs, "questions": [
        ("the shelves", [f"{bs.name}#slot1"]), ("the back panel", [f"{bs.name}#slot2"]),
        ("the frame", [f"{bs.name}#slot0"]),
        ("the middle shelf", [part_at(bs, "slot1", (0, -.01, .8))])]})
    # 8. snowman: one mesh, separate pieces
    def snowman(b):
        ball(b, .5, 0, 0, .5)
        ball(b, .35, 0, 0, 1.25)
        ball(b, .25, 0, 0, 1.8)
        cyl(b, .18, .25, 0, 0, 2.15)
        cyl(b, .04, .2, 0, -.33, 1.82, axis="y", r2=.0, seg=8)
    sm = new_mesh(snowman, ["Material.016"])
    models.append({"model": "snowman (one mesh, separate pieces)", "top": sm, "questions": [
        ("the head", [piece_at(sm, (0, 0, 1.8))]), ("the hat", [piece_at(sm, (0, 0, 2.15))]),
        ("the carrot nose", [piece_at(sm, (0, -.33, 1.82))]),
        ("the bottom snowball", [piece_at(sm, (0, 0, .5))])]})
    # 9. bicycle: separate objects
    bw = [new_mesh(lambda b, y=y: ring(b, .33, .025, 0, y, .36, axis="x")) for y in (-.55, .55)]
    def frame(b):
        box(b, .03, 1.1, .03, 0, 0, .55)
        box(b, .03, .03, .5, 0, .2, .65)
        box(b, .03, .03, .55, 0, -.5, .65)
    fr = new_mesh(frame)
    saddle = new_mesh(lambda b: box(b, .12, .25, .04, 0, .22, .92))
    bar = new_mesh(lambda b: box(b, .55, .03, .03, 0, -.5, .95))
    models.append({"model": "bicycle (separate objects)",
                   "top": group([*bw, fr, saddle, bar]), "questions": [
                       ("the wheels", [w.name for w in bw]), ("the front wheel", [bw[0].name]),
                       ("the saddle", [saddle.name]),
                       ("the handlebars", [bar.name]), ("the frame", [fr.name])]})
    # 10. house: separate objects
    walls = new_mesh(lambda b: box(b, 4, 3, 2.5, 0, 0, 1.25))
    def roof(b):
        v = [b.verts.new(p) for p in ((-2.2, -1.7, 2.5), (2.2, -1.7, 2.5), (0, -1.7, 3.8),
                                      (-2.2, 1.7, 2.5), (2.2, 1.7, 2.5), (0, 1.7, 3.8))]
        for f in ((0, 1, 2), (3, 5, 4), (0, 3, 4, 1), (1, 4, 5, 2), (2, 5, 3, 0)):
            b.faces.new([v[i] for i in f])
    rf = new_mesh(roof)
    door = new_mesh(lambda b: box(b, .9, .05, 1.9, 0, -1.52, .95))
    wins = [new_mesh(lambda b, x=x: box(b, .7, .05, .7, x, -1.52, 1.5)) for x in (-1.3, 1.3)]
    chim = new_mesh(lambda b: box(b, .4, .4, 1.0, 1.2, .5, 3.4))
    models.append({"model": "house (separate objects)",
                   "top": group([walls, rf, door, *wins, chim]), "questions": [
                       ("the roof", [rf.name]), ("the door", [door.name]),
                       ("the windows", [w.name for w in wins]), ("the chimney", [chim.name]),
                       ("the left window", [wins[0].name])]})

    # --- harder constructions (0.18): the part is INSIDE a mesh, or the model is one skin ---
    # 11. car whose glass and tyres share one mesh (like many downloaded models)
    shell = new_mesh(lambda b: (box(b, 1.7, 4.6, .7, 0, 0, .75), box(b, 1.5, 2.2, .55, 0, .2, 1.375)))
    pane_at = [(0, -.92, 1.4), (0, 1.32, 1.4), (-.765, .2, 1.42), (.765, .2, 1.42)]
    tyre_at = [(x, y, .36) for x in (-.9, .9) for y in (-1.5, 1.5)]
    def glass_and_tyres(b):
        box(b, 1.3, .03, .4, *pane_at[0])
        box(b, 1.3, .03, .4, *pane_at[1])
        for q in pane_at[2:]:
            box(b, .03, 1.6, .35, *q)
        for q in tyre_at:
            cyl(b, .36, .22, *q, axis="x", seg=20)
    mixed = new_mesh(glass_and_tyres, ["Material.020"])
    under = new_mesh(lambda b: (box(b, 1.5, 4.2, .08, 0, 0, .44), box(b, .5, .5, .5, .4, 0, .7),
                                box(b, .5, .5, .5, -.4, 0, .7)))
    models.append({"model": "car, glass and tyres in ONE mesh (look inside a mesh)",
                   "top": group([shell, mixed, under]), "questions": [
                       ("the windows", [part_at(mixed, "", q) for q in pane_at]),
                       ("the tyres", [part_at(mixed, "", q) for q in tyre_at]),
                       ("the car body", [shell.name])]})

    # 12. table modelled as ONE connected surface: legs grown out of the top
    def one_skin_table(b):
        xs = [-.6, -.52, -.44, .44, .52, .6]
        ys = [-.35, -.27, -.19, .19, .27, .35]
        grid = {z: [[b.verts.new((x, y, z)) for y in ys] for x in xs] for z in (.72, .76)}
        low = {}
        for i in range(5):
            for j in range(5):
                for z in (.72, .76):
                    g = grid[z]
                    f = b.faces.new((g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j + 1]))
                    if z == .72:
                        low[(i, j)] = f
        rim = [(i, 0) for i in range(6)] + [(5, j) for j in range(1, 6)] + \
              [(i, 5) for i in range(4, -1, -1)] + [(0, j) for j in range(4, 0, -1)]
        for k in range(len(rim)):
            (i, j), (i2, j2) = rim[k], rim[(k + 1) % len(rim)]
            b.faces.new((grid[.72][i][j], grid[.72][i2][j2], grid[.76][i2][j2], grid[.76][i][j]))
        for cell in ((1, 1), (1, 3), (3, 1), (3, 3)):
            got = bmesh.ops.extrude_discrete_faces(b, faces=[low[cell]])
            bmesh.ops.translate(b, verts=got["faces"][0].verts, vec=(0, 0, -.72))
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
    st1 = new_mesh(one_skin_table, ["Material.021"])
    models.append({"model": "table, ONE connected surface (cut at inward folds)", "top": st1,
                   "questions": [("the tabletop", [part_at(st1, "", (0, 0, .74))]),
                                 ("the table legs", [part_at(st1, "", (x, y, .36)) for x, y in
                                                     ((-.48, -.23), (-.48, .23), (.48, -.23),
                                                      (.48, .23))])]})

    # 13. flask turned on a lathe: body, neck and stopper are one connected surface
    def flask(b):
        prof = [(0, 0), (.05, 0), (.05, .12), (.015, .14), (.015, .19), (.028, .19),
                (.028, .225), (0, .225)]
        vs = [b.verts.new((r, 0, z)) for r, z in prof]
        es = [b.edges.new((vs[i], vs[i + 1])) for i in range(len(vs) - 1)]
        bmesh.ops.spin(b, geom=vs + es, axis=(0, 0, 1), cent=(0, 0, 0), steps=24,
                       angle=2 * math.pi)
        bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=1e-6)
        bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
    fl = new_mesh(flask, ["Material.022"])
    models.append({"model": "flask, ONE connected surface (cut at inward folds)", "top": fl,
                   "questions": [("the stopper", [part_at(fl, "", (0, 0, .21))]),
                                 ("the body of the flask", [part_at(fl, "", (0, 0, .06))])]})

    # 14. a smooth figure with no creases at all: only its vertex groups say what is what
    def figure(b):
        bmesh.ops.create_uvsphere(b, u_segments=24, v_segments=24, radius=.3)
        bmesh.ops.scale(b, vec=(1, .6, 3.0), verts=b.verts)
        bmesh.ops.translate(b, verts=b.verts, vec=(0, 0, .9))
    fig = new_mesh(figure, ["Material.023"])
    grp = {nm: fig.vertex_groups.new(name=nm) for nm in ("DEF-spine.006", "DEF-spine.003",
                                                         "DEF-thigh.L", "DEF-thigh.R")}
    for v in fig.data.vertices:
        nm = "DEF-spine.006" if v.co.z > 1.4 else "DEF-spine.003" if v.co.z > .8 else \
            ("DEF-thigh.L" if v.co.x < 0 else "DEF-thigh.R")
        grp[nm].add([v.index], 1.0, 'REPLACE')
    gid = {nm: f"{fig.name}#group{g.index}" for nm, g in grp.items()}
    models.append({"model": "figure, one smooth skin (vertex groups, rig-style names)",
                   "top": fig, "questions": [
                       ("the head", [gid["DEF-spine.006"]]),
                       ("the legs", [gid["DEF-thigh.L"], gid["DEF-thigh.R"]]),
                       ("the torso", [gid["DEF-spine.003"]])]})

    # 15. a fence: nothing but matching posts in one mesh (which one is meant?)
    post_x = [-1.25, -.75, -.25, .25, .75, 1.25]
    fence = new_mesh(lambda b: [box(b, .08, .08, 1.0, x, 0, .5) for x in post_x],
                     ["Material.024"])
    models.append({"model": "fence, nothing but matching posts (which one?)", "top": fence,
                   "questions": [("the posts", [piece_at(fence, (x, 0, .5)) for x in post_x]),
                                 ("the leftmost post", [piece_at(fence, (post_x[0], 0, .5))])]})

    # 16. a desk with things on it, all in one mesh: nine different things in ONE question
    # (how many candidates can a single question hold?)
    leg_xy = ((-.74, -.29), (.74, -.29), (-.74, .29), (.74, .29))

    def desk(b):
        box(b, 1.6, .7, .05, 0, 0, .745)                 # top
        for x, y in leg_xy:
            box(b, .06, .06, .72, x, y, .36)             # legs
        box(b, .5, .6, .15, -.4, 0, .645)                # drawer under the top
        cyl(b, .1, .03, .6, .2, .785)                    # lamp: base,
        cyl(b, .02, .5, .6, .2, 1.05)                    # pole,
        cyl(b, .15, .2, .6, .2, 1.38, r2=.07)            # shade
        cyl(b, .045, .1, -.2, -.15, .82)                 # mug
        box(b, .2, .28, .04, .15, -.1, .79)              # book
        ball(b, .06, -.55, .1, .83)                      # ball
    dk = new_mesh(desk, ["Material.025"])
    models.append({"model": "desk with things on it, one mesh (nine things in one question)",
                   "top": dk, "questions": [
        ("the lampshade", [piece_at(dk, (.6, .2, 1.38))]),
        ("the mug", [piece_at(dk, (-.2, -.15, .82))]),
        ("the book", [piece_at(dk, (.15, -.1, .79))]),
        ("the drawer", [piece_at(dk, (-.4, 0, .645))]),
        ("the ball", [piece_at(dk, (-.55, .1, .83))]),
        ("the desk legs", [piece_at(dk, (x, y, .36)) for x, y in leg_xy])]})
    return models


def _bench_key(cands):
    return "|".join("+".join(c["ids"]) for c in cands)


def _bench_prepare(cfg):
    """Main thread: build the models in a throwaway scene, list the candidates, render the
    pictures, then delete everything again. Returns plain data for the background job."""
    sc = bpy.data.scenes.new("V12 Part Benchmark")
    before_mats = set(bpy.data.materials)
    items = []
    try:
        for m in _bench_build(sc.collection):
            top = m["top"]
            cands = _part_candidates(top)
            subs = {}   # what Jev is shown when it narrows a choice: looks inside a part
            marks = {}  # (or singles out one of several matching parts); pictures per level

            def level_of(level, scope, depth):
                marks[_bench_key(level)] = render_part_marks(top, level, 512, only=scope) \
                    if scope else render_part_marks(top, level, 512)
                if depth >= MAX_PART_DEPTH:
                    return
                for c in level:
                    if c.get("members"):
                        subs["+".join(c["ids"])] = {"cands": c["members"], "parent": c["color"],
                                                    "group": list(c["ids"])}
                        level_of(c["members"], scope, depth + 1)
                    elif c.get("inner") and len(c["ids"]) == 1:
                        inner = _part_candidates(top, c["ids"][0])
                        if inner:
                            subs[c["ids"][0]] = {"cands": inner, "parent": c["color"]}
                            level_of(inner, c["ids"][0], depth + 1)
            level_of(cands, "", 0)
            items.append({"model": m["model"], "cands": cands, "views": marks[_bench_key(cands)],
                          "subs": subs, "marks": marks, "questions": m["questions"]})
    finally:
        for o in list(sc.collection.objects):
            data = o.data
            bpy.data.objects.remove(o, do_unlink=True)
            if data is not None and data.users == 0:
                bpy.data.meshes.remove(data)
        for mat in set(bpy.data.materials) - before_mats:
            bpy.data.materials.remove(mat)
        bpy.data.scenes.remove(sc)
    return items


def run_part_benchmark(cfg, items, report):
    """Background: ask Jev every question twice (text only / with pictures) and score it."""
    usage = {"jev_calls": 0, "jev_tokens": 0, "jev_cost": 0.0}
    rows, total = [], sum(len(it["questions"]) for it in items)
    k, errors = 0, 0
    for it in items:
        subs = it.get("subs") or {}
        pics = it.get("marks") or {}
        names = {}   # part id -> how it is shown: its marking colour, 'blue>red' = the red
        groups = []  # part found by narrowing the blue one; (ids of matching parts, colour)

        def walk(level, prefix):
            for c in level:
                label = prefix + c["color"]
                if len(c["ids"]) > 1:
                    groups.append((set(c["ids"]), label))
                    for i in c["ids"]:
                        names.setdefault(i, label)
                else:
                    names[c["ids"][0]] = label
                sub = subs.get("+".join(c["ids"]))
                if sub:
                    walk(sub["cands"], label + ">")
        walk(it["cands"], "")
        opened = {}  # a mesh that was opened up into several candidates: shown as all of them
        for c in it["cands"]:
            for parent in set((c.get("of") or {}).values()):
                opened.setdefault(parent, []).append(c["color"])
        for parent, cols in opened.items():
            names[parent] = "+".join(sorted(cols))

        def show(ids):
            ids, out = set(ids), []
            for g, label in sorted(groups, key=lambda x: -len(x[0])):
                if g <= ids:
                    out.append(label)
                    ids -= g
            return sorted(out + [names.get(i, i) for i in ids])
        for words, expected in it["questions"]:
            k += 1
            row = {"model": it["model"], "words": words, "expected": show(expected),
                   "expected_ids": expected}
            for mode in ("text", "pictures"):
                report(f"Part benchmark: question {k}/{total} ({mode})…")
                usage["_part_log"] = []  # Jev's raw answers, so a miss can be explained
                try:
                    ids, conf, _, how, unsure, trail = resolve_part_deep(
                        cfg, f"Paint {words} of the object red", f"Paint {words} red", words,
                        it["cands"], usage, it["views"] if mode == "pictures" else None,
                        sub=lambda rid: (subs.get(rid) or {}).get("cands", []),
                        marks=lambda cs, rid, mode=mode: (
                            pics.get(_bench_key(cs)) if mode == "pictures" else None))
                except ServiceError as e:
                    errors += 1
                    row[mode] = {"score": "error", "note": str(e)[:120]}
                    if errors > 4:
                        raise ServiceError(f"Benchmark stopped after repeated Jev errors: {e}")
                    continue
                got = set(ids) if ids else {i for c in it["cands"] for i in c["ids"]}
                want = set(expected)
                score = "right" if got == want else "partly" if got & want else "wrong"
                row[mode] = {"score": score, "conf": round(conf, 3), "how": how,
                             "unsure": unsure, "looked_inside": len(trail),
                             "answer": show(got),
                             "auto": bool(conf >= cfg.get("auto", 0.9) and not unsure),
                             "asked": usage["_part_log"]}
            rows.append(row)
    usage.pop("_part_log", None)
    return {"rows": rows, "usage": usage, "models": len(items),
            "version": ".".join(str(x) for x in bl_info["version"]),
            "auto_threshold": cfg.get("auto", 0.9)}


def _bench_report(result, cfg):
    rows, u = result["rows"], result["usage"]
    lines = [f"V12 part benchmark — {time.strftime('%Y-%m-%d %H:%M')}, Jev "
             f"{cfg.get('jev_model', '')} via {cfg.get('jev_provider_name', '')}",
             f"{len(rows)} questions on {result['models']} models built seven ways: separate "
             "objects / one mesh of separate pieces / one mesh with several materials / a part "
             "INSIDE one of several meshes / one connected surface / one smooth skin with "
             "vertex groups / nothing but matching parts. Some questions single out one of "
             "several matching parts ('the front-left leg'). Every object name is meaningless, "
             "so names give nothing away. "
             "'blue>red' = the red part found by narrowing the blue one: looking inside it, "
             "or singling out one of several matching parts.", ""]
    summary = {}
    for mode in ("text", "pictures"):
        sc = [r[mode]["score"] for r in rows if mode in r]
        summary[mode] = {s: sc.count(s) for s in ("right", "partly", "wrong", "error")}
    n = max(1, len(rows))
    lines.append(f"{'':16}{'text only':>16}{'with pictures':>18}")
    for s in ("right", "partly", "wrong", "error"):
        a, b = summary["text"][s], summary["pictures"][s]
        if s == "error" and not (a or b):
            continue
        lines.append(f"{s:16}{f'{a}/{n} ({a / n:.0%})':>16}{f'{b}/{n} ({b / n:.0%})':>18}")
    lines.append(f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
                 f"≈${u.get('jev_cost', 0.0):.4f}")
    # In real use a match below the auto-run confidence, or one Jev was unsure of, waits for
    # approval. So what matters most is what would have RUN UNASKED and been wrong.
    lines.append("")
    lines.append(f"What the approval gate would have done (auto-run at "
                 f"{result.get('auto_threshold', 0.9):.0%}):")
    for mode in ("text", "pictures"):
        done = [r[mode] for r in rows if mode in r and r[mode].get("score") != "error"]
        auto = [x for x in done if x.get("auto")]
        ask = [x for x in done if not x.get("auto")]
        bad = sum(1 for x in auto if x["score"] != "right")
        summary[mode]["auto"] = len(auto)
        summary[mode]["auto_not_right"] = bad
        lines.append(f"  {mode + ':':10} {len(auto)} would run without asking, {bad} of them "
                     f"not right; {len(ask)} would ask first "
                     f"({sum(1 for x in ask if x['score'] == 'right')} of those were right)")
    lines += ["", "Each answer is a marking colour from the pictures (expected → answer).", ""]
    mark = {"right": "✓", "partly": "~", "wrong": "✗", "error": "!"}
    last = None
    for r in rows:
        if r["model"] != last:
            lines.append(r["model"])
            last = r["model"]
        cells = []
        for mode in ("text", "pictures"):
            x = r.get(mode, {})
            if x.get("score") == "error":
                cells.append(f"! error")
            else:
                cells.append(f"{mark[x['score']]} {'+'.join(x['answer'])} {x['conf']:.0%}"
                             + (" (unsure)" if x.get("unsure") else ""))
        lines.append(f"  {r['words']:<24} expected {'+'.join(r['expected']):<14} "
                     f"text: {cells[0]:<26} pictures: {cells[1]}")
    missed = [r for r in rows if r.get("pictures", {}).get("score") in ("partly", "wrong")]
    if missed:
        lines += ["", "Not right with pictures — what Jev answered at each question "
                      "(its one choice, then yes/no per candidate):"]
        for r in missed:
            x = r["pictures"]
            lines.append(f"  {r['words']} ({r['model'].split(' (')[0]}): expected "
                         f"{'+'.join(r['expected'])}, got {'+'.join(x['answer'])}"
                         + ("  — RAN WITHOUT ASKING" if x.get("auto") else ""))
            for a in x.get("asked", []):
                yn = ", ".join(f"{c} {v:.2f}" for c, v in a["yes_no"].items())
                lines.append(f"      {a['question']}: chose {a['choice']} "
                             f"({a['choice_p']:.0%}); yes/no: {yn} -> {'+'.join(a['decided'])}")
    return "\n".join(lines), summary


BENCH_TEXT = "V12 Part Benchmark"


class V12_OT_part_benchmark(bpy.types.Operator):
    bl_idname = "v12.part_benchmark"
    bl_label = "Run part benchmark"
    bl_description = ("Measure how well Jev finds the part a request means: 56 questions on 16 "
                      "test models (also parts inside a mesh, single-surface models, a "
                      "rigged-style skin and one of several matching parts), each asked with "
                      "and without the colour-coded pictures. About 140 Jev calls (about a cent). Your scene isn't touched; the "
                      "report goes to the Text Editor ('V12 Part Benchmark')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        st = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}
        st.status = "Part benchmark: building the test models and their pictures…"
        items = _bench_prepare(cfg)
        st.views_dir = os.path.join(_views_dir(), "parts")

        def done(result):
            text, summ = _bench_report(result, cfg)
            txt = bpy.data.texts.get(BENCH_TEXT) or bpy.data.texts.new(BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "part_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            n = max(1, len(result["rows"]))
            st.status = (f"Part benchmark: {summ['text']['right']}/{n} right from text alone, "
                         f"{summ['pictures']['right']}/{n} with pictures. Full report: Text "
                         f"Editor › '{BENCH_TEXT}'; pictures: the folder button.")
            log("BENCHMARK " + st.status)
        _start_job(run_part_benchmark, (cfg, items), done,
                   on_error=lambda m: f"Part benchmark failed: {m}")
        return {'FINISHED'}


# -----------------------------------------------------------------------------
# Routing benchmark: does Jev send each kind of step to the right tool?
# -----------------------------------------------------------------------------
# One step for every tool, worded the way the planner words steps, plus the borders between
# tools that are easy to mix up (ADD a bevel / make the bevel WIDER / REMOVE the bevel), a few
# steps two tools could both do, and a few nothing should take. Only the routing questions
# are asked: nothing is planned or run, and no Blender data is read or changed.
ROUTE_BENCH_TEXT = "V12 Routing Benchmark"
ROUTE_SCENE = {
    "objects": [{"name": n, "type": t, **({"parts": k} if k else {})} for n, t, k in (
        ("Table", "mesh", 0), ("Crate", "mesh", 0), ("Vase", "mesh", 0), ("Ground", "mesh", 0),
        ("Ball", "mesh", 0), ("Flag", "mesh", 0), ("Tank", "mesh", 0), ("Figure", "mesh", 0),
        ("Armature", "armature", 0), ("Key Light", "light", 0), ("Shot Camera", "camera", 0),
        ("Car", "empty", 14), ("Car Rig", "armature", 0))],
    "vehicle_rigs": [{"rig": "Car Rig", "vehicle": "Car",
                      "wheels": ["Wheel FL", "Wheel FR", "Wheel RL", "Wheel RR"]}],
}
ROUTE_CASES = [
    ("Add a cube named Crate", "add_primitive"),
    ("Move Crate 2 m up", "move_object"),
    ("Rotate Crate 45 degrees around Z", "rotate_object"),
    ("Scale Crate to twice its size", "scale_object"),
    ("Make Crate exactly 1 m wide, 2 m long and 0.5 m tall", "set_dimensions"),
    ("Add a bevel to the edges of Crate", "add_bevel"),
    ("Smooth Vase with a subdivision surface", "add_subdivision"),
    ("Make Table symmetric with a mirror modifier", "add_mirror"),
    ("Repeat Crate 5 times in a row", "add_array"),
    ("Give Ground a thickness of 0.1 m", "add_solidify"),
    ("Shade Vase smooth", "set_shading"),
    ("Place Vase on top of Table", "place_relative"),
    ("Duplicate Crate as Crate Copy", "duplicate_object"),
    ("Parent Vase to Table", "parent_object"),
    ("Join Crate into Table", "join_objects"),
    ("Cut a hole through Table with Crate", "boolean_cut"),
    ("Press Ball into Ground, leaving a soft dent", "press_into"),
    ("Settle Ball into Ground so it rests in a soft groove", "press_into"),
    ("Build a red toy car from parts named Toy Car", "build_assembly"),
    ("Paint Vase glossy red", "set_material"),
    ("Give Table a procedural wood grain pattern", "set_procedural_material"),
    ("Add black twin racing stripes to Car", "add_stripes"),
    ("Restore the original materials of Car", "restore_materials"),
    ("Put the image C:/textures/label.png on Crate", "apply_image_texture"),
    ("Cover Ground with a realistic cobblestone texture", "apply_library_texture"),
    ("UV-unwrap Vase", "uv_unwrap"),
    ("Add a chain of 4 bones fitted to Figure", "add_bone_chain"),
    ("Bind Figure to Armature with automatic weights", "bind_to_armature"),
    ("Rig Car as a vehicle", "rig_vehicle"),
    ("Keyframe Crate at position 0, 0, 2 on frame 24", "keyframe_transform"),
    ("Set the frame range to 1-120", "set_frame_range"),
    ("Animate Car Rig steering left, then right, holding each turn 1 second",
     "animate_steering"),
    ("Drive Car Rig 10 m forward over 4 seconds", "animate_drive"),
    ("Reset all animation and transforms of Car Rig", "reset_object"),
    ("Make Ball a rigid body that falls", "add_rigid_body"),
    ("Make Flag simulate as cloth", "add_cloth"),
    # (0.19.0 asked "Make Ground a collision obstacle" and expected add_collision; Jev chose a
    # passive rigid body at 56%. Both are collision obstacles: the step didn't say for what.)
    ("Make Ground a collision obstacle for the cloth", "add_collision"),
    ("Make Ground a static floor that the falling crates land on", "add_rigid_body"),
    ("Make Tank a fluid domain for liquid", "fluid_domain"),
    ("Make Ball a fluid source that emits water", "fluid_flow"),
    ("Make Crate an obstacle the fluid flows around", "fluid_effector"),
    ("Add a sun light named Sun", "add_light"),
    ("Add a camera named Wide Camera with a 24 mm lens", "add_camera"),
    ("Frame Shot Camera on Crate from the front", "frame_camera"),
    ("Arrange all cameras around Crate", "arrange_cameras"),
    ("Arrange the lights around Crate", "light_around"),
    ("Set the render to Cycles at high quality, 1920x1080", "render_settings"),
    ("Render the current frame", "render"),
    ("Delete Crate", "delete_object"),
    ("Export the scene to scene.glb", "export_gltf"),
    ("Find a free model of a wooden chair named Chair", "import_asset"),
    # changing what is already there (the 'adjust' area, 0.19)
    ("Set the width of the Bevel modifier of Table to 0.05 m", "change_setting"),
    ("Make the bevel of Table twice as wide", "change_setting"),
    ("Set the levels of the Subdivision modifier of Vase to 3", "change_setting"),
    ("Set the Density input of the geometry nodes of Ground to 12", "change_setting"),
    ("Set the strength of Key Light to 500", "change_setting"),
    ("Change the colour of Key Light to warm white", "change_setting"),
    ("Set the focal length of Shot Camera to 85 mm", "change_setting"),
    ("Turn on depth of field on Shot Camera", "change_setting"),
    ("Set the roughness of the material of Vase to 0.2", "change_setting"),
    ("Turn on transparent background in the render settings", "change_setting"),
    ("Set the output file format to JPEG", "change_setting"),
    ("Turn on motion blur in the render settings", "change_setting"),
    ("Set the mass of Ball to 10 kg", "change_setting"),
    ("Hide Crate in renders", "change_setting"),
    ("Set the world background strength to 2", "change_setting"),
    ("Remove the Subdivision modifier from Vase", "remove_modifier"),
    ("Apply the Mirror modifier of Table", "apply_modifier"),
    ("Move the Bevel modifier of Table to the top of the stack", "move_modifier"),
    ("Check and repair the geometry nodes of Ground", "repair_geometry_nodes"),
    # two tools can do these: either is right
    ("Make Vase a bit glossier", ("change_setting", "set_material")),
    ("Set the scene to 30 fps", ("set_frame_range", "change_setting")),
    ("Use 256 render samples", ("render_settings", "change_setting")),
    ("Set the Cycles device to GPU Compute", "change_setting"),
    ("Enable GPU Compute as the Cycles render device", "change_setting"),
    ("Set the render quality to maximum for the final image", "render_settings"),
    # 0.22.0: Blender's own mesh and UV operations
    ("Extrude the top of Box 20 cm upward", "mesh_operation"),
    ("Inset the top face of Box by 1 cm", "mesh_operation"),
    ("Fill the holes in Bowl", "mesh_operation"),
    ("Merge the points of Ball that are closer than 1 mm", "mesh_operation"),
    ("Flip the normals of Ball", "mesh_operation"),
    ("Pack the UV islands of Ball", "uv_operation"),
    ("Make the UV islands of Box all the same scale", "uv_operation"),
    ("Give Box rounded edges", ("add_bevel", "mesh_operation")),
    # nothing should take these
    ("Sculpt wrinkles into the forehead of Figure", "unsupported"),
    ("Add a glow to the render in the compositor", "unsupported"),
    ("Paint vertex weights on the arm of Figure", "unsupported"),
    ("Write a short poem about Crate", "unsupported"),
]


def run_route_benchmark(cfg, report):
    """Background thread. Asks Jev to route every case; returns rows + usage."""
    usage = {"jev_calls": 0, "jev_tokens": 0}
    rows, errors = [], 0
    for i, (step, want) in enumerate(ROUTE_CASES):
        report(f"Routing benchmark: step {i + 1}/{len(ROUTE_CASES)}…")
        wants = [want] if isinstance(want, str) else list(want)
        row = {"step": step, "expected": wants}
        try:
            tname, conf, route = jev_route(cfg, step, step, ROUTE_SCENE, usage)
            row.update(got=tname, conf=round(conf, 3), route=route)
        except StepBlocked as e:
            row.update(got="unsupported", conf=1.0, route=[str(e)])
        except ServiceError as e:
            errors += 1
            row.update(got="error", conf=0.0, route=[str(e)[:160]])
            if errors > 4:
                raise ServiceError(f"Benchmark stopped after repeated Jev errors: {e}")
        row["right"] = row["got"] in wants
        row["auto"] = bool(row["got"] not in ("unsupported", "error")
                           and row["conf"] >= cfg.get("auto", 0.9))
        rows.append(row)
    return {"rows": rows, "usage": usage, "auto_threshold": cfg.get("auto", 0.9),
            "version": ".".join(str(x) for x in bl_info["version"])}


def _route_report(result):
    rows = result["rows"]
    done = [r for r in rows if r["got"] != "error"]
    right = sum(1 for r in done if r["right"])
    auto = [r for r in done if r["auto"]]
    auto_bad = [r for r in auto if not r["right"]]
    u = result["usage"]
    lines = ["V12 ROUTING BENCHMARK — does Jev send each kind of step to the right tool?",
             f"V12 {result.get('version', '?')}; {len(rows)} steps, one or more for every tool, "
             "worded the way the planner words them. Nothing was planned or run.", "",
             f"Right tool: {right} of {len(done)} ({right / max(1, len(done)):.0%})",
             f"Would have run without asking (confidence ≥ "
             f"{result.get('auto_threshold', 0.9):.0%}): {len(auto)}, of which wrong: "
             f"{len(auto_bad)}",
             f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
             f"≈${u.get('jev_cost', 0.0):.4f}", "", "By area (of the expected tool):"]
    areas = {}
    for r in done:
        want = r["expected"][0]
        area = TOOLS[want]["subsystem"] if want in TOOLS else "not supported"
        a = areas.setdefault(area, [0, 0])
        a[0] += 1
        a[1] += r["right"]
    for area, (n, ok) in areas.items():
        lines.append(f"  {area:<14} {ok}/{n}")
    wrong = [r for r in done if not r["right"]]
    if wrong:
        lines += ["", "Not right — expected, what Jev chose, and its answers at each level:"]
        for r in wrong:
            lines.append(f"  \"{r['step']}\": expected {' or '.join(r['expected'])}, got "
                         f"{r['got']} ({r['conf']:.0%})"
                         + ("  — WOULD HAVE RUN WITHOUT ASKING" if r["auto"] else ""))
            lines += [f"      {ln}" for ln in r["route"][:5]]
    else:
        lines += ["", "Every step went to the right tool."]
    errs = [r for r in rows if r["got"] == "error"]
    if errs:
        lines += ["", f"{len(errs)} steps could not be asked (Jev errors)."]
    return "\n".join(lines), {"right": right, "of": len(done), "auto": len(auto),
                              "auto_wrong": len(auto_bad)}


class V12_OT_route_benchmark(bpy.types.Operator):
    bl_idname = "v12.route_benchmark"
    bl_label = "Run routing benchmark"
    bl_description = (f"Measure whether Jev sends each kind of step to the right tool: "
                      f"{len(ROUTE_CASES)} steps "
                      "covering every tool, the borders between similar tools, and steps "
                      f"nothing should take. About {3 * len(ROUTE_CASES)} Jev calls (two or three "
                      "cents). Nothing is "
                      "planned or run and your scene isn't read; the report goes to the Text "
                      "Editor ('V12 Routing Benchmark')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        st = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}

        def done(result):
            text, summ = _route_report(result)
            txt = bpy.data.texts.get(ROUTE_BENCH_TEXT) or bpy.data.texts.new(ROUTE_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "route_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            st.status = (f"Routing benchmark: {summ['right']}/{summ['of']} steps went to the "
                         f"right tool; {summ['auto_wrong']} wrong ones would have run without "
                         f"asking. Full report: Text Editor › '{ROUTE_BENCH_TEXT}'; "
                         "route_benchmark.json is in the views folder.")
            log("BENCHMARK " + st.status)
        _start_job(run_route_benchmark, (cfg,), done,
                   on_error=lambda m: f"Routing benchmark failed: {m}")
        return {'FINISHED'}



# -----------------------------------------------------------------------------
# Operator benchmark (0.22.0): does V12 find the Blender operation a step means?
# -----------------------------------------------------------------------------
# Two stages, as for settings: V12's own word matching shortlists 12 of Blender's live list,
# then Jev chooses. Nothing is planned or run and the scene isn't read.
OP_BENCH_TEXT = "V12 Operator Benchmark"
# (what the step asks, in a planner's words; 'mesh' or 'uv'; the operations that are right).
# () = none of Blender's operations should be chosen.
OP_CASES = [
    ("extrude the top 20 cm upward", "mesh",
     ("mesh.extrude_region_move", "mesh.extrude_context_move", "mesh.extrude_faces_move",
      "mesh.extrude_region", "mesh.extrude_context")),
    ("push the top face out 5 cm along its normal", "mesh",
     ("mesh.extrude_region_shrink_fatten", "mesh.extrude_region_move",
      "mesh.extrude_context_move", "mesh.extrude_faces_move")),
    ("inset the top face by 1 cm", "mesh", ("mesh.inset",)),
    ("bevel the edges by 5 mm with 3 segments", "mesh", ("mesh.bevel",)),
    ("fill the holes", "mesh", ("mesh.fill_holes", "mesh.fill")),
    ("fill the open end with a grid of faces", "mesh", ("mesh.fill_grid",)),
    ("merge points closer than 1 mm", "mesh", ("mesh.remove_doubles",)),
    ("flip the normals", "mesh", ("mesh.flip_normals",)),
    ("recalculate the normals so they point outward", "mesh", ("mesh.normals_make_consistent",)),
    ("triangulate the faces", "mesh", ("mesh.quads_convert_to_tris",)),
    ("turn the triangles back into quads", "mesh", ("mesh.tris_convert_to_quads",)),
    ("subdivide the faces twice", "mesh", ("mesh.subdivide",)),
    ("dissolve the top face", "mesh", ("mesh.dissolve_faces", "mesh.delete")),
    ("delete the bottom faces", "mesh", ("mesh.delete",)),
    ("mark seams on the edges", "mesh", ("mesh.mark_seam",)),
    ("mark the edges as sharp", "mesh", ("mesh.mark_sharp",)),
    ("make it symmetric from left to right", "mesh", ("mesh.symmetrize",)),
    ("turn the faces into a wireframe 1 cm thick", "mesh", ("mesh.wireframe",)),
    ("smooth out the bumps of the surface", "mesh",
     ("mesh.vertices_smooth", "mesh.vertices_smooth_laplacian")),
    ("poke a point into the middle of each face", "mesh", ("mesh.poke",)),
    ("bridge the two open edge loops", "mesh", ("mesh.bridge_edge_loops",)),
    ("split the top faces off into a separate object", "mesh", ("mesh.separate",)),
    ("simplify the flat areas by dissolving edges that aren't needed", "mesh",
     ("mesh.dissolve_limited", "mesh.decimate")),
    ("round the opening into a perfect circle", "mesh", ("mesh.circularize",)),
    ("give the faces a thickness of 2 cm", "mesh", ("mesh.solidify",)),
    ("shade the faces smooth", "mesh", ("mesh.faces_shade_smooth",)),
    ("pack the UV islands with a small margin", "uv", ("uv.pack_islands",)),
    ("make all the UV islands the same scale", "uv", ("uv.average_islands_scale",)),
    ("reset the UVs", "uv", ("uv.reset",)),
    ("weld the UVs that are close together", "uv", ("uv.weld", "uv.remove_doubles")),
    ("line the UVs up along U", "uv", ("uv.align",)),
    ("minimize the stretch of the UVs", "uv", ("uv.minimize_stretch",)),
    # nothing of Blender's mesh or UV operations should take these
    ("sculpt wrinkles into the forehead", "mesh", ()),
    ("paint the vertex weights for the arm bone", "mesh", ()),
    ("give it a red glossy material", "mesh", ()),
    ("export the UV layout to an image file", "uv", ()),
]


def run_op_benchmark(cfg, report):
    """Background thread. For every case: is a right operation on the shortlist, and which
    does Jev choose? Nothing is planned or run."""
    usage = {"jev_calls": 0, "jev_tokens": 0}
    rows, errors = [], 0
    for i, (words, fam, want) in enumerate(OP_CASES):
        report(f"Operator benchmark: step {i + 1}/{len(OP_CASES)}…")
        row = {"step": words, "family": fam, "expected": list(want)}
        try:
            e, conf, named, short, cat = _choose_operation(
                cfg, words, words, words, fam, "the object", usage)
            got = e["id"] if e else "none"
            if e and conf < cfg["reject"]:
                got = "unsure"
            row.update(got=got, conf=round(conf, 3), top=named[:3],
                       shortlist=[x["id"] for x in short], offered=len(cat),
                       on_list=bool(set(want) & {x["id"] for x in short}) if want else None)
        except ServiceError as ex:
            errors += 1
            row.update(got="error", conf=0.0)
            if errors > 4:
                raise ServiceError(f"Benchmark stopped after repeated Jev errors: {ex}")
        row["right"] = (row["got"] in want) if want else row["got"] in ("none", "unsure")
        rows.append(row)
    return {"rows": rows, "usage": usage,
            "version": ".".join(str(x) for x in bl_info["version"]),
            "blender": ".".join(str(x) for x in bpy.app.version)}


def _op_report(result):
    rows = result["rows"]
    done = [r for r in rows if r["got"] != "error"]
    real = [r for r in done if r["expected"]]
    none = [r for r in done if not r["expected"]]
    right = sum(1 for r in done if r["right"])
    listed = sum(1 for r in real if r["on_list"])
    u = result["usage"]
    lines = ["V12 OPERATOR BENCHMARK — does V12 find the Blender operation a step means?",
             f"V12 {result.get('version', '?')} in Blender {result.get('blender', '?')}; "
             f"{len(rows)} steps. Nothing was planned or run; every real step would wait for "
             "approval anyway.", "",
             f"Right: {right} of {len(done)}",
             f"  A right operation on V12's shortlist of {OP_SHORTLIST}: {listed} of {len(real)}",
             f"  Jev chose a right one: {sum(1 for r in real if r['right'])} of {len(real)}",
             f"  Steps no operation should take, turned down: "
             f"{sum(1 for r in none if r['right'])} of {len(none)}",
             f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
             f"≈${u.get('jev_cost', 0.0):.4f}"]
    wrong = [r for r in done if not r["right"]]
    if wrong:
        lines += ["", "Not right — expected, what Jev chose, its top answers, the shortlist:"]
        for r in wrong:
            lines.append(f"  \"{r['step']}\" ({r['family']}): expected "
                         f"{' or '.join(r['expected']) or 'none'}, got {r['got']} "
                         f"({r['conf']:.0%})")
            lines.append(f"      Jev: {_fmt_top(r.get('top') or [])}")
            lines.append(f"      shortlist: {', '.join(r.get('shortlist') or []) or '(empty)'}")
    else:
        lines += ["", "Every step was right."]
    return "\n".join(lines), {"right": right, "of": len(done), "listed": listed,
                               "real": len(real)}


class V12_OT_op_benchmark(bpy.types.Operator):
    bl_idname = "v12.op_benchmark"
    bl_label = "Run operator benchmark"
    bl_description = (f"Measure whether V12 finds the Blender mesh or UV operation a step "
                      f"means: {len(OP_CASES)} steps, about {len(OP_CASES)} Jev calls (a "
                      "fraction of a cent). Nothing is planned or run and your scene isn't "
                      f"read; the report goes to the Text Editor ('{OP_BENCH_TEXT}')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        st = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}

        def done(result):
            text, summ = _op_report(result)
            txt = bpy.data.texts.get(OP_BENCH_TEXT) or bpy.data.texts.new(OP_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "op_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            st.status = (f"Operator benchmark: {summ['right']}/{summ['of']} right; a right "
                         f"operation was on the shortlist in {summ['listed']}/{summ['real']}. "
                         f"Full report: Text Editor › '{OP_BENCH_TEXT}'.")
            log("BENCHMARK " + st.status)
        _start_job(run_op_benchmark, (cfg,), done,
                   on_error=lambda m: f"Operator benchmark failed: {m}")
        return {'FINISHED'}


# -----------------------------------------------------------------------------
# Settings benchmark: does V12 find the setting a step means?
# -----------------------------------------------------------------------------
# The settings layer decides in two stages, and they fail differently: V12's own word matching
# shortlists 12 settings (if the right one isn't among them, Jev can't choose it), then Jev
# chooses, and V12 settles what to do with the answer (use it, propose the closest setting and
# wait for approval, or turn the step down). This measures all three, on throwaway things in a
# throwaway scene. Nothing of the user's is read or changed.
SETTING_BENCH_TEXT = "V12 Settings Benchmark"
# (the thing, 'of' words, setting words, value, the step, the settings that are right).
# A right answer: (owner kind:name, setting id); 'input:Name' = a geometry-nodes input.
# Several = any of them is right. None = no such setting exists: 'none' is the right answer.
SETTING_CASES = [
    ("table", "bevel modifier", "width", "0.05 m",
     "Set the width of the Bevel modifier of {table} to 0.05 m", [("modifier:Bevel", "width")]),
    ("table", "bevel", "roundness", "x2", "Make the bevel of {table} rounder",
     [("modifier:Bevel", "segments")]),
    ("table", "bevel", "segments", "4", "Set the bevel segments of {table} to 4",
     [("modifier:Bevel", "segments")]),
    ("table", "bevel", "limit method", "angle",
     "Limit the bevel of {table} to sharp edges, by angle", [("modifier:Bevel", "limit_method")]),
    ("table", "subdivision", "smoothness", "3", "Make {table} smoother by raising its "
     "subdivision", [("modifier:Subdivision", "levels"), ("modifier:Subdivision",
                                                           "render_levels")]),
    ("table", "subdivision modifier", "render levels", "3",
     "Set the render levels of the Subdivision modifier of {table} to 3",
     [("modifier:Subdivision", "render_levels")]),
    ("table", "subdivision modifier", "show in viewport", "off",
     "Switch off the Subdivision modifier of {table} in the viewport",
     [("modifier:Subdivision", "show_viewport")]),
    ("table", "array", "number of copies", "8", "Make 8 copies in the array of {table}",
     [("modifier:Array", "count")]),
    ("table", "array modifier", "spacing between copies", "x2",
     "Space the copies of the array of {table} twice as far apart",
     # (0.19.3: Constant Offset was also counted right until here; it is off on a new Array,
     # so changing it moves nothing — the answer key was wrong)
     [("modifier:Array", "relative_offset_displace")]),
    ("table", "solidify", "thickness", "x2", "Make the solidify of {table} twice as thick",
     [("modifier:Solidify", "thickness")]),
    ("table", "material", "roughness", "0.2",
     "Set the roughness of the material of {table} to 0.2",
     [("material:Bench Oak", "node:Principled BSDF|in:Roughness")]),
    ("table", "material", "shininess", "x0.5", "Make the material of {table} shinier",
     [("material:Bench Oak", "node:Principled BSDF|in:Roughness"),
      ("material:Bench Oak", "node:Principled BSDF|in:Specular IOR Level")]),
    ("table", "material", "metallic", "1", "Make the material of {table} fully metallic",
     [("material:Bench Oak", "node:Principled BSDF|in:Metallic")]),
    ("table", "material", "base colour", "0.02, 0.2, 0.05",
     "Change the base colour of the material of {table} to dark green",
     [("material:Bench Oak", "node:Principled BSDF|in:Base Color")]),
    ("table", "material", "glow strength", "0.5", "Make the material of {table} glow faintly",
     [("material:Bench Oak", "node:Principled BSDF|in:Emission Strength")]),
    ("ground", "geometry nodes", "Density", "12",
     "Set the Density input of the geometry nodes of {ground} to 12",
     [("modifier:Scatter", "input:Density")]),
    ("ground", "geometry nodes", "how many rocks", "x3",
     "Scatter three times as many rocks on {ground}", [("modifier:Scatter", "input:Density")]),
    ("ground", "geometry nodes", "random seed", "7",
     "Give the scatter on {ground} a different random layout",
     [("modifier:Scatter", "input:Seed")]),
    ("ground", "geometry nodes", "rock size", "x0.5",
     "Make the scattered rocks on {ground} half as big",
     [("modifier:Scatter", "input:Rock Scale")]),
    ("ground", "geometry nodes", "rock object", "{vase}",
     "Use {vase} as the rock in the geometry nodes of {ground}",
     [("modifier:Scatter", "input:Rock")]),
    ("key", "light", "strength", "500", "Set the strength of {key} to 500",
     [("data", "energy")]),
    ("key", "light", "brightness", "x2", "Make {key} twice as bright", [("data", "energy")]),
    ("key", "light", "colour", "warm white", "Change the colour of {key} to warm white",
     [("data", "color")]),
    ("key", "light", "size", "x2", "Make {key} bigger so its shadows are softer",
     [("data", "size"), ("data", "size_y"), ("data", "shadow_soft_size")]),
    ("spot", "spot light", "cone angle", "30 degrees", "Narrow the cone of {spot} to 30 degrees",
     [("data", "spot_size")]),
    ("spot", "spot light", "edge softness", "0.5", "Soften the edge of the cone of {spot}",
     [("data", "spot_blend")]),
    ("cam", "camera", "focal length", "85 mm", "Set the focal length of {cam} to 85 mm",
     [("data", "lens")]),
    ("cam", "camera", "zoom", "x1.5", "Zoom {cam} in", [("data", "lens")]),
    ("cam", "camera", "depth of field", "on", "Turn on depth of field on {cam}",
     [("data", "dof.use_dof")]),
    ("cam", "camera", "aperture f-stop", "1.8",
     "Blur the background more on {cam} with a wider aperture",
     [("data", "dof.aperture_fstop")]),
    ("cam", "camera", "far clipping distance", "1000 m",
     "Let {cam} see farther before things are cut off", [("data", "clip_end")]),
    ("cam", "camera", "projection type", "orthographic", "Make {cam} orthographic",
     [("data", "type")]),
    ("flag", "cloth", "mass", "x2", "Make the cloth of {flag} twice as heavy",
     [("modifier:Cloth", "settings.mass")]),
    ("flag", "cloth", "stiffness", "x2", "Make the cloth of {flag} stiffer",
     [("modifier:Cloth", "settings.tension_stiffness"),
      ("modifier:Cloth", "settings.compression_stiffness"),
      ("modifier:Cloth", "settings.bending_stiffness"),
      ("modifier:Cloth", "settings.shear_stiffness")]),
    ("vase", "track to constraint", "influence", "0.5",
     "Make the Track To constraint of {vase} half as strong",
     [("constraint:Track To", "influence")]),
    ("vase", "object", "visibility in renders", "on", "Hide {vase} in renders",
     [("object", "hide_render")]),
    ("vase", "object", "viewport display", "wire", "Show {vase} as wireframe in the viewport",
     [("object", "display_type")]),
    ("", "render settings", "transparent background", "on",
     "Turn on transparent background in the render settings", [("render", "film_transparent")]),
    ("", "output", "file format", "png", "Save renders as PNG",
     [("render", "image_settings.file_format")]),
    ("", "render settings", "resolution scale", "50%", "Render at half resolution",
     [("render", "resolution_percentage")]),
    ("", "render settings", "frame rate", "30", "Set the frame rate to 30",
     [("render", "fps")]),
    ("", "colour management", "look", "high contrast",
     "Use a more contrasty look in colour management", [("color", "look")]),
    ("", "colour management", "exposure", "1", "Raise the exposure by one stop",
     [("color", "exposure")]),
    ("table", "", "flux capacitor", "5", "Set the flux capacitor of {table} to 5", None),
    ("table", "bevel modifier", "tyre pressure", "2", "Set the tyre pressure of the bevel of "
     "{table} to 2 bar", None),
]
# Added in 0.19.2, after the first real run, and reported apart from the steps above: none of
# these was used to adjust V12's word lists, the question or the rule for proposing the
# closest setting. Thirteen with a right answer, in words Blender doesn't use; five that name a
# real thing and ask for something it doesn't have (where proposing "the closest" would be
# wrong).
SETTING_CASES_NEW = [
    ("table", "array modifier", "merge copies", "on",
     "Merge the touching copies of the array of {table}",
     [("modifier:Array", "use_merge_vertices")]),
    ("table", "solidify modifier", "direction", "1",
     "Make the solidify of {table} grow outwards only", [("modifier:Solidify", "offset")]),
    ("table", "material", "transparency", "0.5", "Make the material of {table} half see-through",
     [("material:Bench Oak", "node:Principled BSDF|in:Alpha"),
      ("material:Bench Oak", "node:Principled BSDF|in:Transmission Weight")]),
    ("key", "light", "shadows", "off", "Stop {key} from casting shadows",
     [("data", "use_shadow")]),
    ("spot", "spot light", "brightness", "x0.5", "Dim {spot} to half", [("data", "energy")]),
    ("cam", "camera", "sensor width", "36 mm", "Set the sensor width of {cam} to 36 mm",
     [("data", "sensor_width")]),
    ("cam", "camera", "focus distance", "3 m", "Focus {cam} at 3 m",
     [("data", "dof.focus_distance")]),
    ("flag", "cloth", "simulation accuracy", "10",
     "Make the cloth simulation of {flag} more accurate", [("modifier:Cloth", "settings.quality")]),
    ("vase", "object", "selectable", "on", "Make {vase} unselectable",
     [("object", "hide_select")]),
    ("vase", "object", "shadow", "off", "Stop {vase} from casting shadows in renders",
     [("object", "visible_shadow")]),
    ("", "render settings", "width", "1920", "Set the render width to 1920 pixels",
     [("render", "resolution_x")]),
    ("", "render settings", "render engine", "cycles", "Switch the render engine to Cycles",
     [("render", "engine")]),
    ("", "colour management", "view transform", "filmic", "Use the Filmic view transform",
     [("color", "view_transform")]),
    ("key", "light", "focal length", "50 mm", "Set the focal length of {key} to 50 mm", None),
    ("cam", "camera", "roughness", "0.3", "Set the roughness of {cam} to 0.3", None),
    ("flag", "cloth", "waterproofing", "on", "Make the cloth of {flag} waterproof", None),
    ("vase", "track to constraint", "wattage", "60",
     "Set the wattage of the Track To constraint of {vase} to 60 W", None),
    ("", "render settings", "number of wheels", "6",
     "Set the number of wheels in the render settings to 6", None),
]


def _setbench_prepare():
    """Main thread: build a few things with settings in a throwaway scene, read what settings
    they (and the scene) have, and delete them again. Returns plain data for the background
    job: {catalogs, cases}."""
    import bmesh
    kinds = ("objects", "meshes", "lights", "cameras", "materials", "node_groups")
    before = {k: set(getattr(bpy.data, k)) for k in kinds}
    sc = bpy.data.scenes.new("V12 Settings Benchmark")
    out = {"catalogs": {}, "cases": [], "skipped": []}
    try:
        def mesh(name, grid=False):
            me = bpy.data.meshes.new(name)
            bm = bmesh.new()
            if grid:
                bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=1.0)
            else:
                bmesh.ops.create_cube(bm, size=1.0)
            bm.to_mesh(me)
            bm.free()
            o = bpy.data.objects.new(name, me)
            sc.collection.objects.link(o)
            return o
        obj = {}
        t = obj["table"] = mesh("Bench Table")
        for name, kind in (("Bevel", 'BEVEL'), ("Subdivision", 'SUBSURF'), ("Array", 'ARRAY'),
                           ("Solidify", 'SOLIDIFY')):
            t.modifiers.new(name, kind)
        mat = bpy.data.materials.new("Bench Oak")
        try:
            mat.use_nodes = True
        except Exception:
            pass
        t.data.materials.append(mat)
        v = obj["vase"] = mesh("Bench Vase")
        v.constraints.new('TRACK_TO').name = "Track To"
        f = obj["flag"] = mesh("Bench Flag", grid=True)
        f.modifiers.new("Cloth", 'CLOTH')
        for key, name, kind in (("key", "Bench Key Light", 'AREA'), ("spot", "Bench Spot", 'SPOT')):
            lo = obj[key] = bpy.data.objects.new(name, bpy.data.lights.new(name, kind))
            sc.collection.objects.link(lo)
        co = obj["cam"] = bpy.data.objects.new("Bench Camera", bpy.data.cameras.new("Bench Camera"))
        sc.collection.objects.link(co)
        g = obj["ground"] = mesh("Bench Ground", grid=True)
        try:
            ng = bpy.data.node_groups.new("Bench Scatter", "GeometryNodeTree")
            new = ng.interface.new_socket
            new("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
            new("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
            new("Density", in_out='INPUT', socket_type='NodeSocketFloat').default_value = 5.0
            new("Seed", in_out='INPUT', socket_type='NodeSocketInt')
            new("Rock Scale", in_out='INPUT', socket_type='NodeSocketFloat').default_value = 1.0
            new("Rock", in_out='INPUT', socket_type='NodeSocketObject')
            n_in, n_out = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
            pts = ng.nodes.new("GeometryNodeDistributePointsOnFaces")
            inst = ng.nodes.new("GeometryNodeInstanceOnPoints")
            info = ng.nodes.new("GeometryNodeObjectInfo")
            join = ng.nodes.new("GeometryNodeJoinGeometry")
            link = ng.links.new
            link(n_in.outputs["Geometry"], pts.inputs["Mesh"])
            link(n_in.outputs["Density"], pts.inputs["Density"])
            link(n_in.outputs["Seed"], pts.inputs["Seed"])
            link(pts.outputs["Points"], inst.inputs["Points"])
            link(n_in.outputs["Rock Scale"], inst.inputs["Scale"])
            link(n_in.outputs["Rock"], info.inputs["Object"])
            link(info.outputs["Geometry"], inst.inputs["Instance"])
            link(n_in.outputs["Geometry"], join.inputs[0])
            link(inst.outputs["Instances"], join.inputs[0])
            link(join.outputs[0], n_out.inputs["Geometry"])
            g.modifiers.new("Scatter", 'NODES').node_group = ng
            inputs = {it.name: it.identifier for it in ng.interface.items_tree
                      if it.item_type == 'SOCKET' and it.in_out == 'INPUT'}
        except Exception:
            traceback.print_exc()
            inputs = {}
        names = {k: o.name for k, o in obj.items()}
        _SETTINGS_SCENE[0] = sc  # render and colour settings: the throwaway scene's, so the
        #                          benchmark is the same in every file and reads nothing of yours
        for k in list(names) + [""]:
            out["catalogs"][names.get(k, "")] = _settings_catalog(names.get(k, ""))
        first = len(SETTING_CASES)
        for i, (key, of, setting, value, step, want) in enumerate(SETTING_CASES +
                                                                  SETTING_CASES_NEW):
            oname = names.get(key, "")
            have = {(o["key"], s["id"]) for o in out["catalogs"][oname] for s in o["settings"]}
            expected = []
            for owner, sid in want or []:
                if sid.startswith("input:"):
                    sid = "input:" + inputs.get(sid[6:], "?")
                pair = (f"{oname}|{owner}", sid)
                if pair in have:
                    expected.append(list(pair))
            case = {"object": oname, "of": of, "setting": setting,
                    "value": value.format(**names), "step": step.format(**names),
                    "expected": expected, "none": want is None, "new": i >= first}
            # a setting this Blender version names differently: don't count the step
            (out["cases"] if expected or want is None else out["skipped"]).append(case)
    finally:
        _SETTINGS_SCENE[0] = None
        for k in kinds:
            coll = getattr(bpy.data, k)
            for block in set(coll) - before[k]:
                try:
                    coll.remove(block)
                except Exception:
                    pass
        bpy.data.scenes.remove(sc)
    return out


def run_setting_benchmark(cfg, prep, report):
    """Background: for every step, shortlist by words, let Jev choose, settle it the way
    planning does, and score each stage."""
    usage = {"jev_calls": 0, "jev_tokens": 0}
    rows, errors = [], 0
    auto_at = cfg.get("auto", 0.9)
    for i, c in enumerate(prep["cases"]):
        report(f"Settings benchmark: step {i + 1}/{len(prep['cases'])}…")
        ranked = _rank_settings(prep["catalogs"][c["object"]], c["of"], c["setting"])
        ids = [[o["key"], s["id"]] for _, o, s in ranked]
        rank = next((k + 1 for k, x in enumerate(ids) if x in c["expected"]), 0)

        def label(o, s):
            return f"{o['label'].split(' (')[0].split(': ')[0]} > {s['name']}"
        row = {"step": c["step"], "words": f"{c['setting']}" + (f" of {c['of']}" if c["of"] else ""),
               "value": c["value"], "new": bool(c.get("new")),
               "expected": [e[1] for e in c["expected"]] or ["none"],
               "shortlisted": bool(rank) or c["none"], "rank": rank, "candidates": len(ranked)}
        got, how, conf = None, "none", 1.0
        if not ranked:
            row.update(chosen="none", jev="none", how="none", conf=1.0, top=[])
        else:
            try:
                choice, conf, top, keys, probs = _ask_which_setting(
                    cfg, c["step"], c["step"], c["object"], c["of"], c["setting"], ranked,
                    usage, c["value"])
            except ServiceError as e:
                errors += 1
                row.update(chosen="error", jev="error", how="error", conf=0.0, top=[],
                           right=False, auto=False, note=str(e)[:160])
                rows.append(row)
                if errors > 4:
                    raise ServiceError(f"Benchmark stopped after repeated Jev errors: {e}")
                continue
            # (a link to an object can't be checked here: the test objects are gone)
            pick, how, share = _settle_setting(cfg, choice, conf, probs, keys, c["value"],
                                               check_links=False)
            if pick is not None:
                got = [keys[pick][0]["key"], keys[pick][1]["id"]]
                ps = keys[pick][1]
                try:   # what V12 would set (a link to an object can't be checked here)
                    _, shown, vnotes = _parse_setting_value(ps, c["value"])
                    row.update(was=_show_value(ps), becomes=shown)
                    if "limited to what Blender allows" in vnotes:
                        row["value_cut"] = True
                except ValueError as e:
                    if ps["kind"] not in _ID_KINDS.values():
                        row["value_note"] = str(e)[:160]
                if ps.get("off_by"):
                    row["off_by"] = ps["off_by"]
            row.update(chosen=label(*keys[pick]) if pick else "none",
                       jev=label(*keys[choice]) if choice in keys else "none",
                       how=how, conf=round(conf, 3), share=round(share, 3),
                       top=[[label(*keys[k]) if k in keys else k, round(p, 2)] for k, p in top],
                       # [setting, kind, Jev's share, can take the value, could be proposed]
                       cands=[[label(o, s), s["kind"], round(probs.get(k, 0.0), 3),
                               _can_take(s, c["value"], False),
                               _can_take(s, c["value"], False, strict=True)]
                              for k, (o, s) in keys.items()],
                       p_none=round(probs.get("none", 0.0), 3))
            if how == "value":
                row["jev_right"] = [keys[choice][0]["key"], keys[choice][1]["id"]] in c["expected"]
                try:
                    _parse_setting_value(keys[choice][1], c["value"])
                except ValueError as e:
                    row["value_note"] = str(e)[:160]
        # right: the right setting, AND a value that does what the step asks — not cut down by
        # Blender's limits (how 0.19.2 set an 85 mm lens to 1 mm). A setting whose switch is
        # off is not wrong by itself (focusing a camera whose depth of field is off): planning
        # says so and waits for approval, so it doesn't count as running unasked.
        row["right"] = (got is None) if c["none"] else (
            got in c["expected"] and not row.get("value_cut") and not row.get("value_note"))
        row["auto"] = bool(how == "chosen" and conf >= auto_at and not row.get("off_by"))
        rows.append(row)
    return {"rows": rows, "usage": usage, "skipped": [c["step"] for c in prep["skipped"]],
            "auto_threshold": auto_at, "closest_share": SETTING_CLOSEST_SHARE,
            "closest_lead": SETTING_CLOSEST_LEAD,
            "version": ".".join(str(x) for x in bl_info["version"])}


# The real runs, scored as this benchmark scores now (the right setting AND a value that does
# what the step asks). Before 0.19.3 only the setting was scored; the numbers it gave then are
# in brackets.
SETTING_FIRST_RUN = ("0.19.1, 16 Nov 2026: 33 of 45 (reported then: 36); one wrong would have "
                     "run without asking: 85 mm set as 1 mm")
SETTING_LAST_RUN = ("0.19.2, 17 Nov 2026: 60 of 63 (reported then: 63); two wrong would have "
                    "run without asking: 85 mm and 36 mm set as 1 mm")


def _setting_report(result):
    rows = [r for r in result["rows"] if r["chosen"] != "error"]
    right = [r for r in rows if r["right"]]
    have = [r for r in rows if r["expected"] != ["none"]]   # steps that have a right setting
    nones = [r for r in rows if r["expected"] == ["none"]]
    listed = sum(1 for r in have if r["shortlisted"])
    first = sum(1 for r in have if r["rank"] == 1)
    auto = [r for r in rows if r["auto"]]
    auto_bad = [r for r in auto if not r["right"]]
    closest = [r for r in rows if r.get("how") == "closest"]
    closest_bad = [r for r in closest if not r["right"]]
    chosen_ok = [r for r in right if r.get("how") == "chosen"]
    u = result["usage"]

    def part(new):
        rs = [r for r in rows if bool(r.get("new")) == new]
        return sum(1 for r in rs if r["right"]), len(rs)
    old_r, old_n = part(False)
    new_r, new_n = part(True)
    lines = ["V12 SETTINGS BENCHMARK — does V12 find the setting a step means?",
             f"V12 {result.get('version', '?')}; {len(rows)} steps on throwaway objects in a "
             "throwaway scene. Nothing of yours was read or changed.", "",
             f"Right: {len(right)} of {len(rows)} ({len(right) / max(1, len(rows)):.0%})",
             f"  the steps of the first run: {old_r} of {old_n}   (first run: "
             f"{SETTING_FIRST_RUN})",
             f"  (last run: {SETTING_LAST_RUN})"]
    if new_n:
        lines.append(f"  steps added in 0.19.2: {new_r} of {new_n}")
    lines += ["How the right ones were reached:",
              f"  Jev chose the setting: {len(chosen_ok)} "
              f"({sum(1 for r in chosen_ok if r['auto'])} would have run without asking)",
              f"  V12 proposed the closest setting that can take the value (it waits for "
              f"approval): {len(closest) - len(closest_bad)}",
              f"  rightly turned down, there is no such setting: "
              f"{sum(1 for r in nones if r['right'])} of {len(nones)}",
              f"Stage 1, V12's word matching: the right setting was among the "
              f"{SETTING_CANDIDATES} shown to Jev in {listed} of the {len(have)} steps that "
              f"have one (first on the list in {first})",
              f"Would have run without asking (confidence ≥ "
              f"{result.get('auto_threshold', 0.9):.0%}): {len(auto)}, of which wrong: "
              f"{len(auto_bad)}",
              f"Proposed as the closest, waiting for approval: {len(closest)}, of which wrong: "
              f"{len(closest_bad)}",
              f"Jev: {u['jev_calls']} calls, {u['jev_tokens']:,} tokens, "
              f"≈${u.get('jev_cost', 0.0):.4f}"]
    wrong = [r for r in rows if not r["right"]]
    if wrong:
        lines += ["", "Not right:"]
        for r in wrong:
            how = r.get("how", "")
            got = (f"proposed {r['chosen']} ({r.get('share', 0):.0%}; it would wait for "
                   "approval)" if how == "closest" else
                   f"chose {r['chosen']} ({r['conf']:.0%})" if how == "chosen" else
                   "turned the step down")
            if r["expected"] == ["none"]:
                why = f"there is no such setting, and V12 {got}"
            elif not r["shortlisted"]:
                why = (f"the right setting ({' or '.join(r['expected'])}) was NOT on the list "
                       f"Jev saw (V12's word matching); V12 {got}")
            elif how == "value":
                why = ("Jev chose " + ("the right setting" if r.get("jev_right") else r["jev"])
                       + f", but the value '{r.get('value', '')}' wasn't understood: "
                       f"{r.get('value_note', '')}")
            elif r.get("value_cut"):
                why = (f"the right setting, but '{r.get('value', '')}' would be cut down to "
                       f"{r.get('becomes', '?')} by Blender's limits (was {r.get('was', '?')})")
            elif r.get("off_by"):
                why = (f"V12 {got}, which does nothing while '{r['off_by']}' is off; expected "
                       f"{' or '.join(r['expected'])} (place {r['rank']} on the list)")
            elif r.get("value_note") and how in ("chosen", "closest"):
                why = (f"the right setting, but the value '{r.get('value', '')}' wasn't "
                       f"understood: {r['value_note']}")
            else:
                why = (f"expected {' or '.join(r['expected'])} (place {r['rank']} on the "
                       f"list); V12 {got}")
            lines.append(f"  \"{r['step']}\" [{r['words']}]: {why}"
                         + ("  — WOULD HAVE RUN WITHOUT ASKING" if r["auto"] else ""))
            if r.get("top"):
                lines.append("      Jev: " + ", ".join(f"{n} {p:.0%}" for n, p in r["top"]))
    else:
        lines += ["", "Every step found its setting."]
    if closest:
        lines += ["", "Proposed as the closest (Jev didn't commit; each waits for approval):"]
        lines += [f"  {'right' if r['right'] else 'WRONG'}: \"{r['step']}\" → {r['chosen']} "
                  f"({r.get('share', 0):.0%}; 'none' {r.get('p_none', 0):.0%})" for r in closest]
    off = [r for r in rows if r.get("off_by")]
    if off:
        lines += ["", "Settings that do nothing until a switch is on (V12 says so and waits for "
                      "approval): " + "; ".join(f"\"{r['step']}\" ({r['off_by']} is off)"
                                                for r in off)]
    asks = [r for r in chosen_ok if not r["auto"]]
    if asks:
        lines += ["", f"Right, but would ask first ({len(asks)}): "
                  + "; ".join(f"\"{r['step']}\" {r['conf']:.0%}" for r in asks)]
    if result.get("skipped"):
        lines += ["", f"Not asked ({len(result['skipped'])}): this Blender version names the "
                      "setting differently: " + "; ".join(result["skipped"])]
    errs = [r for r in result["rows"] if r["chosen"] == "error"]
    if errs:
        lines += ["", f"{len(errs)} steps could not be asked (Jev errors)."]
    return "\n".join(lines), {"right": len(right), "of": len(rows), "shortlisted": listed,
                              "auto": len(auto), "auto_wrong": len(auto_bad),
                              "closest": len(closest), "closest_wrong": len(closest_bad)}


class V12_OT_setting_benchmark(bpy.types.Operator):
    bl_idname = "v12.setting_benchmark"
    bl_label = "Run settings benchmark"
    bl_description = ("Measure whether V12 finds the setting a step means: 63 steps on "
                      "throwaway objects in a throwaway scene (modifiers, geometry-nodes inputs, "
                      "a material, lights, a camera, cloth, a constraint, render and colour "
                      "settings), seven of which ask for a setting that doesn't exist. About 62 "
                      "Jev calls (well under a cent). Nothing of yours is read or changed; the "
                      "report goes to the Text Editor ('V12 Settings Benchmark')")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def execute(self, context):
        st = context.window_manager.v12
        cfg = cfg_from_prefs()
        if not cfg.get("jev_key"):
            self.report({'WARNING'}, "Add your Jev / OpenRouter key in the preferences first")
            return {'CANCELLED'}
        prep = _setbench_prepare()

        def done(result):
            text, summ = _setting_report(result)
            txt = bpy.data.texts.get(SETTING_BENCH_TEXT) or bpy.data.texts.new(SETTING_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "setting_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1)
            except OSError:
                pass
            st.status = (f"Settings benchmark: {summ['right']}/{summ['of']} steps right; "
                         f"{summ['auto_wrong']} wrong ones would have run without asking; "
                         f"{summ['closest_wrong']} of {summ['closest']} proposals of the "
                         f"closest setting were wrong. Full report: Text Editor › "
                         f"'{SETTING_BENCH_TEXT}'; setting_benchmark.json is in the views "
                         "folder.")
            log("BENCHMARK " + st.status)
        _start_job(run_setting_benchmark, (cfg, prep), done,
                   on_error=lambda m: f"Settings benchmark failed: {m}")
        return {'FINISHED'}



# -----------------------------------------------------------------------------
# Planner benchmark: which local model plans best on THIS computer
# -----------------------------------------------------------------------------
# Fixed requests taken from real failures (a left-out rig step, steering and driving merged,
# an invented glass tint, stripes, multi-part scenes), given to each model exactly as V12
# gives them, and scored by fixed rules. Only the planner is asked — no Jev calls, no cost —
# and the user's scene isn't touched (the scenes are written out as text).

def _pb_scene(objs, rigs=None):
    """A scene snapshot as the planner sees it. objs: (name, type, location, part names)."""
    objects = []
    for name, typ, loc, parts in objs:
        e = {"name": name, "type": typ, "location": [float(x) for x in loc]}
        if parts:
            e["parts"], e["part_examples"] = len(parts), list(parts[:6])
        objects.append(e)
    sc = {"active_object": None, "selected": [], "objects": objects,
          "object_count": len(objects) + sum(len(p or []) for *_, p in objs),
          "frame_range": [1, 250], "fps": 24.0, "render_engine": "BLENDER_EEVEE",
          "_all_names": [o[0] for o in objs] + [p for *_, ps in objs for p in (ps or [])],
          "_parts": {}, "_top_of": {}}
    if rigs:
        sc["vehicle_rigs"] = rigs
    return sc


_PB_CAR_PARTS = ["Body", "Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR", "Windshield",
                 "Headlight_L", "Headlight_R", "Bumper_F", "Bumper_R", "Mirror_L", "Mirror_R"]
_PB_CAM_LIGHT = [("Camera", "camera", (7.4, -6.9, 5), None), ("Light", "light", (4, 1, 6), None)]
_PB_SCENES = {
    "car": _pb_scene([("Car", "empty", (0, 0, 0), _PB_CAR_PARTS)] + _PB_CAM_LIGHT),
    "car_mesh": _pb_scene([("Car", "mesh", (3, -1, 0), None)] + _PB_CAM_LIGHT),
    "car_rig": _pb_scene([("Car Rig", "armature", (0, 0, 0), None),
                          ("Car", "empty", (0, 0, 0), _PB_CAR_PARTS)] + _PB_CAM_LIGHT,
                         rigs=[{"rig": "Car Rig", "vehicle": "Car",
                                "wheels": ["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"],
                                "steering_bones": True, "animated": "not yet",
                                "how_to_animate": "one step per motion, e.g. 'Animate Car Rig "
                                                  "steering left, then right' or 'Drive Car "
                                                  "Rig 10 m forward'"}]),
    "bottle": _pb_scene([("Perfume Bottle", "mesh", (0, 0, 0), None)] + _PB_CAM_LIGHT),
    "empty": _pb_scene(_PB_CAM_LIGHT),
    "two": _pb_scene([("Cube", "mesh", (-2, 0, 1), None), ("Sphere", "mesh", (2, 0, 1), None)]
                     + _PB_CAM_LIGHT),
    "table": _pb_scene([("Table", "mesh", (0, 0, 0.4), None)] + _PB_CAM_LIGHT),
}


def _rx(pattern):
    r = re.compile(pattern, re.IGNORECASE)
    return lambda text: bool(r.search(text or ""))


def _first(steps, test):
    return next((i for i, x in enumerate(steps) if test(x)), None)


def _any(test):
    return lambda steps: _first(steps, test) is not None


def _before(a, b):
    def f(steps):
        i, j = _first(steps, a), _first(steps, b)
        return i is not None and j is not None and i < j
    return f


def _separate(*tests):
    """No step does two of these things at once."""
    return lambda steps: not any(sum(1 for t in tests if t(x)) > 1 for x in steps)


def _count(lo, hi):
    return lambda steps: lo <= len(steps) <= hi


_RIG, _DRIVE = _rx(r"\brig"), _rx(r"\bdriv|\bforward")
_STEER = _rx(r"steer|\bturn\w* (to the )?(left|right)")
_WOOD, _GLASS = _rx(r"wood|grain"), _rx(r"glass")
_CUBE, _BEVEL, _RENDER = _rx(r"\bcube"), _rx(r"bevel"), _rx(r"\brender")
_TABLE, _VASE = _rx(r"\btable"), _rx(r"\bvase")
_MOVE = _rx(r"\bmove|\braise|\blift|upward|translat")

PB_SPLIT_CASES = [
    {"id": "rig, then drive and steer", "scene": "car",
     "prompt": "Rig the car, then drive it 10 metres forward while steering left and then right.",
     "checks": [("has a rigging step", _any(_RIG)), ("has a driving step", _any(_DRIVE)),
                ("has a steering step", _any(_STEER)),
                ("steering and driving are separate steps",
                 lambda s: not any(_DRIVE(x) and _STEER(x) for x in s)),
                ("rigging is its own step", _any(lambda x: _RIG(x) and not _DRIVE(x)
                                                 and not _STEER(x))),
                ("rigging comes before driving", _before(_RIG, _DRIVE)),
                ("2-5 steps", _count(2, 5))]},
    {"id": "wood cap, glass body", "scene": "bottle",
     "prompt": "Give the bottle cap a wooden texture with detailed grain, and the body of the "
               "bottle a high-quality glass material.",
     "checks": [("the cap gets the wood", _any(lambda x: _WOOD(x) and _rx(r"\bcap")(x))),
                ("the body gets the glass", _any(lambda x: _GLASS(x) and _rx(r"\bbody")(x))),
                ("wood and glass are separate steps",
                 lambda s: not any(_WOOD(x) and _GLASS(x) for x in s)),
                ("no tint invented for the glass",
                 lambda s: not any(_GLASS(x) and _COLOR_WORDS.search(x) for x in s)),
                ("2-4 steps", _count(2, 4))]},
    {"id": "glass, paint + stripe, wheels", "scene": "car",
     "prompt": "Change the windows' materials so that they're intact, high-quality glass. Give "
               "the car's paint a white and black, glossy, high-end finish with a racing stripe "
               "running down the middle of the chassis. Restore the car's wheels so that "
               "they're new, with white rims and high-end rubber.",
     "checks": [("the windows get glass", _any(lambda x: _GLASS(x) and
                                               _rx(r"window|windshield")(x))),
                ("white paint in a step of its own",
                 _any(lambda x: _rx(r"white")(x) and not _rx(r"stripe|rim|wheel|tyre|tire")(x))),
                ("a black stripe in a step of its own",
                 _any(lambda x: _rx(r"stripe")(x) and _rx(r"black")(x)
                      and not _rx(r"rim|tyre|tire|glass")(x))),
                ("white rims", _any(lambda x: _rx(r"\brims?\b")(x) and _rx(r"white")(x))),
                ("rubber tyres", _any(_rx(r"rubber|tyre|tire"))),
                ("rims and tyres are separate steps",
                 _separate(_rx(r"\brims?\b"), _rx(r"rubber|tyres?\b|tires?\b"))),
                ("no photo texture for paint, glass or rubber",
                 lambda s: not any(_rx(r"textur")(x) for x in s)),
                ("5-7 steps", _count(5, 7))]},
    {"id": "undo the material changes", "scene": "car",
     "prompt": "Reset all material and texturing changes.",
     "checks": [("exactly 1 step", _count(1, 1)),
                ("restores the original materials",
                 _any(lambda x: _rx(r"restor|original|revert|reset")(x) and
                      _rx(r"material|textur")(x))),
                ("deletes nothing", lambda s: not any(_rx(r"delet")(x) for x in s)),
                ("doesn't repaint with new materials",
                 lambda s: not any(_rx(r"plain|solid|plastic|gr[ae]y")(x) for x in s))]},
    {"id": "race stripes", "scene": "car_mesh",
     "prompt": "Add black race stripes running down the middle of the car",
     "checks": [("mentions stripes", _any(_rx(r"stripe"))), ("keeps them black",
                                                             _any(_rx(r"black"))),
                ("deletes nothing", lambda s: not any(_rx(r"delet|remov")(x) for x in s)),
                ("1-2 steps", _count(1, 2))]},
    {"id": "cube, bevel, render", "scene": "empty",
     "prompt": "Add a red cube, bevel its edges, then render an image of it.",
     "checks": [("adds a cube", _any(_CUBE)), ("makes it red", _any(_rx(r"\bred\b"))),
                ("bevels", _any(_BEVEL)), ("renders", _any(_RENDER)),
                ("cube, bevel and render are separate steps",
                 _separate(_rx(r"\b(add|create|insert)\s+(?:(?!bevel)\w+\s+){0,3}cube\b"),
                           _BEVEL, _RENDER)),
                ("cube before bevel before render",
                 lambda s: _before(_CUBE, _BEVEL)(s) and _before(_BEVEL, _RENDER)(s)),
                ("3-4 steps", _count(3, 4))]},
    {"id": "table scene, five parts", "scene": "empty",
     "prompt": "Make a low wooden table with four legs, put a vase on top of it, give the vase "
               "a blue ceramic material, then add a sun light and a camera that looks at the "
               "table.",
     "checks": [("makes the table", _any(_TABLE)), ("adds the vase", _any(_VASE)),
                ("blue ceramic on the vase", _any(lambda x: _rx(r"blue")(x) and
                                                  _rx(r"ceramic")(x))),
                ("adds a sun light", _any(_rx(r"\bsun"))), ("adds a camera",
                                                            _any(_rx(r"camera"))),
                ("table, vase, light and camera are separate steps",
                 _separate(_rx(r"table.*\bleg|\blegs?\b"), _rx(r"\bput\b.*\bvase|\bvase\b.*\bon\b"),
                           _rx(r"\bsun"), _rx(r"camera"))),
                ("table before vase", _before(_TABLE, _VASE)), ("4-8 steps", _count(4, 8))]},
    {"id": "one object only", "scene": "two",
     "prompt": "Make the sphere metallic gold.",
     "checks": [("exactly 1 step", _count(1, 1)), ("names the sphere", _any(_rx(r"sphere"))),
                ("gold", _any(_rx(r"gold"))),
                ("leaves the cube alone", lambda s: not any(_CUBE(x) for x in s))]},
    {"id": "clear keys, then move", "scene": "car",
     "prompt": "Delete the car's keyframes and move it 2 metres up.",
     "checks": [("clears the keyframes", _any(_rx(r"key ?frame|animation"))),
                ("moves it up", _any(lambda x: _MOVE(x) or _rx(r"\bup\b")(x))),
                ("keyframes first", _before(_rx(r"key ?frame|animation"), _MOVE)),
                ("clearing and moving are separate steps",
                 _separate(_rx(r"key ?frame|animation"), _MOVE)),
                ("2-3 steps", _count(2, 3))]},
]


def _near(v, want, tol):
    try:
        return abs(float(v) - want) <= tol
    except (TypeError, ValueError):
        return False


def _legs(parts):
    n = {"none": 1, "left_right": 2, "front_back": 2, "four_corners": 4}
    return sum(n.get(p.get("mirror"), 1) for p in parts if _rx(r"\bleg")(p.get("name")))


PB_FILL_CASES = [
    {"id": "clear glass on the body", "scene": "bottle", "tool": "set_material",
     "prompt": "Give the bottle cap a wooden texture with detailed grain, and the body of the "
               "bottle a high-quality glass material.",
     "step": "Give the body of the Perfume Bottle a high-quality glass material",
     "checks": [("object: Perfume Bottle", lambda a: a.get("object") == "Perfume Bottle"),
                ("part: the body", lambda a: _rx(r"body")(a.get("part"))),
                ("no tint invented", lambda a: min(a.get("color") or [0]) >= 0.85)]},
    {"id": "black rubber tyres", "scene": "car_mesh", "tool": "set_material",
     "prompt": "Restore the car's wheels so that they're new, with white rims and high-end "
               "rubber.",
     "step": "Give the tyres of Car black rubber",
     "checks": [("object: Car", lambda a: a.get("object") == "Car"),
                ("part: the tyres", lambda a: _rx(r"tyre|tire")(a.get("part"))),
                ("black", lambda a: max(a.get("color") or [1]) <= 0.2)]},
    {"id": "cube size and height", "scene": "empty", "tool": "add_primitive",
     "prompt": "Add a red cube 3 metres wide, 4 metres above the ground",
     "step": "Add a cube 3 metres wide, 4 metres above the ground",
     "checks": [("size 3 m", lambda a: _near(a.get("size"), 3, 0.05)),
                ("4 m up (centre at 4-5.5 m)",
                 lambda a: 3.95 <= float((a.get("location") or [0, 0, 0])[2]) <= 5.55)]},
    {"id": "drive distance and time", "scene": "car_rig", "tool": "animate_drive",
     "prompt": "Drive the car 25 m forward over 6 seconds",
     "step": "Drive Car Rig 25 m forward over 6 seconds",
     "checks": [("rig: Car Rig", lambda a: a.get("rig") == "Car Rig"),
                ("25 m", lambda a: _near(a.get("distance"), 25, 0.01)),
                ("6 s", lambda a: _near(a.get("seconds"), 6, 0.01))]},
    {"id": "move up from where it is", "scene": "car_mesh", "tool": "move_object",
     "prompt": "Move the car 2 metres up", "step": "Move the car 2 metres up",
     "checks": [("object: Car", lambda a: a.get("object") == "Car"),
                ("ends at (3, -1, 2)", lambda a: all(_near(x, w, 0.05) for x, w in zip(
                    a.get("location") or [], [0, 0, 2] if a.get("relative") else [3, -1, 2])))]},
    {"id": "black stripes", "scene": "car_mesh", "tool": "add_stripes",
     "prompt": "Add black race stripes running down the middle of the car",
     "step": "Add black race stripes running down the middle of the car",
     "checks": [("object: Car", lambda a: a.get("object") == "Car"),
                ("black", lambda a: max(a.get("color") or [1]) <= 0.15),
                ("automatic or a plausible width",
                 lambda a: float(a.get("width") or 0) == 0 or 0.05 <= float(a["width"]) <= 0.8)]},
    {"id": "camera 5 m in front", "scene": "table", "tool": "add_camera",
     "prompt": "Add a camera that looks at the table from the front, 5 metres away",
     "step": "Add a camera that looks at the table from the front, 5 metres away",
     "checks": [("target: Table", lambda a: a.get("target") == "Table"),
                ("about 5 m away", lambda a: 3.5 <= math.dist(
                    a.get("location") or [0, 0, 0], (0, 0, 0.4)) <= 6.5),
                ("in front (negative Y)", lambda a: float((a.get("location") or [0, 0, 0])[1])
                 < -1)]},
    {"id": "low table from parts", "scene": "empty", "tool": "build_assembly",
     "prompt": "Make a low wooden table with four legs",
     "step": "Make a low wooden table with four legs",
     "checks": [("a table top", lambda a: any(_rx(r"top|surface")(p["name"])
                                              for p in a.get("parts") or [])),
                ("exactly 4 legs (after mirroring)", lambda a: _legs(a.get("parts") or []) == 4),
                ("low (legs at most 0.6 m)", lambda a: all(
                    p["dimensions"][2] <= 0.6 for p in a.get("parts") or []
                    if _rx(r"\bleg")(p["name"])) and _legs(a.get("parts") or []) > 0),
                ("wood-coloured top", lambda a: any(
                    _rx(r"top|surface")(p["name"]) and p["color"][0] > p["color"][1] >
                    p["color"][2] for p in a.get("parts") or []))]},
]


def _pb_run_case(cfg, case, kind, usage):
    scene = _PB_SCENES[case["scene"]]
    if kind == "split":
        dec = llm_json(cfg, DECOMPOSE_SYSTEM + _capabilities_text(),
                       _decompose_user(scene, case["prompt"]), _STEPS_SCHEMA, usage, hard=True)
        out = [str(x).strip() for x in (dec.get("steps") or []) if str(x).strip()][:12]
        return out, out
    tdef = TOOLS[case["tool"]]
    params = {k: s for k, s in tdef["params"].items() if s["kind"] not in ("choice", "internal")}
    raw = llm_json(cfg, FILL_SYSTEM, _fill_user(case["tool"], tdef, params, scene, [],
                                                case["prompt"], case["step"]),
                   _fill_schema(params), usage,
                   hard=any(s["kind"] == "parts" for s in params.values()))
    args, _ = coerce_args(tdef, raw)
    return args, {k: args.get(k) for k in params}


def _ollama_caps(cfg, model):
    try:
        return _http_json("POST", cfg["ollama_url"] + "/api/show", {"model": model},
                          timeout=10).get("capabilities") or []
    except (_ConnFail, _HTTPFail, ValueError, AttributeError):
        return []


def _ollama_unload(cfg, model):
    try:
        _http_json("POST", cfg["ollama_url"] + "/api/generate",
                   {"model": model, "keep_alive": 0}, timeout=30)
    except (_ConnFail, _HTTPFail, ValueError):
        pass


def run_planner_benchmark(cfg, models, compare_thinking, report):
    """Background: every case on every model (and thinking setting), scored by rules."""
    cases = [("split", c) for c in PB_SPLIT_CASES] + [("fill", c) for c in PB_FILL_CASES]
    runs = []
    for model in models:
        caps = _ollama_caps(cfg, model)
        thinks = ["OFF", "HARD"] if compare_thinking and "thinking" in caps else \
            [cfg.get("local_think", "HARD") if "thinking" in caps or not caps else "OFF"]
        for think in thinks:
            mcfg = dict(cfg, ollama_model=model, local_think=think, planner="OLLAMA")
            run = {"model": model, "think": think, "can_think": "thinking" in caps,
                   "vision": "vision" in caps, "cases": [], "missing": False}
            runs.append(run)
            for k, (kind, case) in enumerate(cases):
                report(f"Planner benchmark: {model}, thinking {think.lower()}, case "
                       f"{k + 1}/{len(cases)}…")
                u = {"llm_calls": 0}
                t0 = time.time()
                row = {"kind": kind, "id": case["id"]}
                try:
                    out, shown = _pb_run_case(mcfg, case, kind, u)
                    row["passed"] = [n for n, test in case["checks"] if _safe_check(test, out)]
                    row["failed"] = [n for n, test in case["checks"] if n not in row["passed"]]
                    row["output"] = shown
                except ServiceError as e:
                    if "doesn't have the model" in str(e):
                        run["missing"] = True
                        break
                    row["error"] = str(e)[:200]
                    row["passed"], row["failed"] = [], [n for n, _ in case["checks"]]
                row["score"] = len(row["passed"]) / max(1, len(case["checks"]))
                row["seconds"] = round(time.time() - t0 - u.get("llm_load_s", 0.0), 2)
                row["load_s"] = round(u.get("llm_load_s", 0.0), 1)
                row["tokens"], row["gen_s"] = u.get("llm_out_tokens", 0), u.get("llm_gen_s", 0)
                run["cases"].append(row)
            run["fit"] = _ollama_fit(mcfg, model)
            if run["missing"]:
                break
        _ollama_unload(cfg, model)  # make room for the next model
    return {"runs": runs, "gpu": _gpu_memory(), "when": time.strftime("%Y-%m-%d %H:%M")}


def _safe_check(test, out):
    try:
        return bool(test(out))
    except (TypeError, ValueError, KeyError, IndexError, AttributeError):
        return False


_THINK_LABEL = {"OFF": "off", "HARD": "plan+fix", "ALL": "every call"}


def _pb_summary(run):
    def avg(kind):
        sc = [c["score"] for c in run["cases"] if c["kind"] == kind]
        return sum(sc) / len(sc) if sc else 0.0
    toks = sum(c["tokens"] for c in run["cases"])
    gen = sum(c["gen_s"] for c in run["cases"])
    secs = [c["seconds"] for c in run["cases"]]
    return {"split": avg("split"), "fill": avg("fill"),
            "overall": (avg("split") + avg("fill")) / 2,
            "s_per_call": sum(secs) / len(secs) if secs else 0.0,
            "tps": toks / gen if gen else 0.0,
            "errors": sum(1 for c in run["cases"] if "error" in c)}


def _pb_report(result):
    runs = [r for r in result["runs"] if not r["missing"]]
    gpu = result.get("gpu")
    lines = [f"V12 planner benchmark — {result['when']}"
             + (f" — GPU: {gpu['name']}, {gpu['gb']:.0f} GB" if gpu else ""),
             f"{len(PB_SPLIT_CASES)} requests to split into steps and {len(PB_FILL_CASES)} steps "
             "to fill arguments for, taken from earlier V12 failures and scored by fixed rules. "
             "Only the planner is asked (no Jev calls); your scene isn't touched.", ""]
    for r in result["runs"]:
        if r["missing"]:
            lines.append(f"(skipped {r['model']}: not downloaded — ollama pull {r['model']})")
    head = f"{'model':<22}{'thinking':<11}{'steps':>7}{'args':>7}{'overall':>9}" \
           f"{'s/call':>8}{'tok/s':>7}{'on GPU':>8}"
    lines += [head, "-" * len(head)]
    best = None
    for r in runs:
        s = _pb_summary(r)
        fit = f"{r['fit'][1]:.0%}" if r.get("fit") else "?"
        lines.append(f"{r['model'][:21]:<22}{_THINK_LABEL.get(r['think'], r['think']):<11}"
                     f"{s['split']:>7.0%}{s['fill']:>7.0%}{s['overall']:>9.0%}"
                     f"{s['s_per_call']:>8.1f}{s['tps']:>7.0f}{fit:>8}"
                     + (f"  ({s['errors']} errors)" if s["errors"] else ""))
        key = (round(s["overall"], 2), -s["s_per_call"])
        if best is None or key > best[0]:
            best = (key, r, s)
    if best:
        r, s = best[1], best[2]
        lines += ["", f"Best here: {r['model']} with thinking {_THINK_LABEL[r['think']]} "
                      f"({s['overall']:.0%}, {s['s_per_call']:.1f} s per call). To use it: "
                      f"Local model = {r['model']}, Thinking = "
                      + {"OFF": "Off", "HARD": "Planning and fixes",
                         "ALL": "Every call"}[r["think"]] + "."]
    lines += ["", "s/call excludes the time to load the model. 'on GPU' below 100% means part of "
                  "the model runs on the CPU, which is much slower.", ""]
    for r in runs:
        lines.append(f"== {r['model']} — thinking {_THINK_LABEL.get(r['think'], r['think'])}")
        for c in r["cases"]:
            mark = "✓" if c["score"] == 1 else "~" if c["score"] > 0 else "✗"
            lines.append(f"  {mark} {c['kind']:<5} {c['id']:<28} "
                         f"{len(c['passed'])}/{len(c['passed']) + len(c['failed'])}  "
                         f"{c['seconds']:.1f} s")
            if "error" in c:
                lines.append(f"        error: {c['error']}")
            for f_ in c["failed"]:
                lines.append(f"        missed: {f_}")
            if "output" in c and c["score"] < 1:
                o = c["output"]
                lines.append("        got: " + (" | ".join(f"{i + 1}. {x}" for i, x in
                                                         enumerate(o)) if isinstance(o, list)
                                              else json.dumps(o)[:300]))
        lines.append("")
    return "\n".join(lines), best


PLANNER_BENCH_TEXT = "V12 Planner Benchmark"


def _installed_ladder_models(cfg):
    """The configured local model plus every installed model from V12's list."""
    try:
        tags = _http_json("GET", cfg["ollama_url"] + "/api/tags", timeout=3)
        names = [m.get("name", "") for m in tags.get("models", [])]
    except (_ConnFail, _HTTPFail, ValueError, AttributeError):
        names = []
    have = {n[:-7] if n.endswith(":latest") else n for n in names}
    out = [cfg["ollama_model"]]
    out += [m["tag"] for m in LOCAL_LADDER if m["tag"] in have and m["tag"] not in out]
    return out


class V12_OT_planner_benchmark(bpy.types.Operator):
    bl_idname = "v12.planner_benchmark"
    bl_label = "Planner benchmark"
    bl_description = ("Compare local planner models on this computer: 17 fixed planning jobs "
                      "taken from earlier V12 failures, scored by rules, with speed and how much "
                      "of each model fits on the GPU. Free (no Jev calls); takes a few minutes "
                      "per model. Report: Text Editor › 'V12 Planner Benchmark'")

    models: bpy.props.StringProperty(
        name="Models", description="Ollama model names, separated by commas")
    compare_thinking: bpy.props.BoolProperty(
        name="Try with and without thinking", default=True,
        description="Run each model that can think twice: thinking off, and thinking on "
                    "planning and fixes. Doubles the time")

    @classmethod
    def poll(cls, context):
        return not context.window_manager.v12.busy

    def invoke(self, context, event):
        cfg = cfg_from_prefs()
        if not self.models:
            self.models = ", ".join(_installed_ladder_models(cfg))
        return context.window_manager.invoke_props_dialog(self, width=460)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "models")
        col.prop(self, "compare_thinking")
        _wrap(col, "Add any model you've pulled. The list starts with your current model and "
                   "the installed models from V12's list (" + ", ".join(
                       m["tag"] for m in LOCAL_LADDER) + ").", 440)

    def execute(self, context):
        st = context.window_manager.v12
        cfg = cfg_from_prefs()
        models = [m.strip() for m in self.models.split(",") if m.strip()] or \
            [cfg["ollama_model"]]
        st.status = f"Planner benchmark: {len(models)} model(s)…"

        def done(result):
            text, best = _pb_report(result)
            txt = bpy.data.texts.get(PLANNER_BENCH_TEXT) or bpy.data.texts.new(PLANNER_BENCH_TEXT)
            txt.clear()
            txt.write(text)
            try:
                with open(os.path.join(_views_dir(), "planner_benchmark.json"), "w",
                          encoding="utf-8") as f:
                    json.dump(result, f, indent=1, default=str)
            except OSError:
                pass
            if best:
                r, s = best[1], best[2]
                st.status = (f"Planner benchmark: best here is {r['model']} with thinking "
                             f"{_THINK_LABEL[r['think']]} ({s['overall']:.0%} of checks, "
                             f"{s['s_per_call']:.1f} s per call). Full report: Text Editor › "
                             f"'{PLANNER_BENCH_TEXT}'.")
            else:
                st.status = ("Planner benchmark: none of the models could run — see Text "
                             f"Editor › '{PLANNER_BENCH_TEXT}'.")
            log("BENCHMARK " + st.status)
        _start_job(run_planner_benchmark, (cfg, models, self.compare_thinking), done,
                   on_error=lambda m: f"Planner benchmark failed: {m}")
        return {'FINISHED'}


class V12_OT_update_vehicle(bpy.types.Operator):
    bl_idname = "v12.update_vehicle"
    bl_label = "Update vehicle path"
    bl_description = ("After editing a vehicle's 'steer' or 'distance' curves by hand, "
                      "recompute where the body goes when it turns. Straight driving and the "
                      "wheels already follow your edits live")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        rigs = _vehicle_rigs_animated()
        if not rigs:
            self.report({'WARNING'}, "No animated vehicle rig in the scene")
            return {'CANCELLED'}
        ensure_object_mode()
        msgs = []
        for arm in rigs:
            r = _update_vehicle(arm)
            msgs.append(f"{arm.name}: " + ("straight, live" if r["mode"] == "straight" else
                                           f"turns {r['heading']:+.0f}°, {r['keys']} path keys"))
        context.window_manager.v12.status = "Vehicle path updated — " + "; ".join(msgs)
        context.scene.frame_set(context.scene.frame_current)
        return {'FINISHED'}


class V12_OT_test(bpy.types.Operator):
    bl_idname = "v12.test"
    bl_label = "Test connections"
    bl_description = "Check that Ollama is running with your model and that Jev accepts your key"

    def execute(self, context):
        st = context.window_manager.v12
        if st.busy:
            return {'CANCELLED'}
        st.test_result = ""

        def done(result):
            st2 = bpy.context.window_manager.v12
            st2.test_result = json.dumps(result["lines"])
            ok = all(k in ("OK", "INFO") for k, _ in result["lines"])
            st2.status = "Connections OK" if ok else "Connection problem — see below"

        _start_job(test_connections, (cfg_from_prefs(),), done)
        return {'FINISHED'}


_PREVIEWS = {"coll": None}


def _thumb_icon(path):
    """icon_id of a thumbnail file (loaded once into a preview collection), or 0."""
    pc = _PREVIEWS["coll"]
    if pc is None or not path or not os.path.isfile(path):
        return 0
    if path not in pc:
        try:
            pc.load(path, path, 'IMAGE')
        except Exception:
            return 0
    return pc[path].icon_id


_SHORT_LICENSE = {"cc0": "CC0", "by": "CC BY", "by-sa": "CC BY-SA", "by-nc": "CC BY-NC",
                  "by-nc-sa": "CC BY-NC-SA"}


def _step_candidates(s):
    try:
        args = json.loads(s.args_json or "{}")
        cands = json.loads(args.get("candidates") or "[]")
        chosen = json.loads(args.get("asset") or "{}") if args.get("asset") else {}
    except (ValueError, TypeError):
        return [], {}
    return cands, chosen


def _draw_candidates(layout, step_index, s, width):
    cands, chosen = _step_candidates(s)
    if not cands or s.status == "done":
        return
    box = layout.box()
    noun = "Textures" if s.tool == "apply_library_texture" else "Models"
    box.label(text=f"{noun} found — Use one, or open its page", icon='IMAGE_DATA')
    sc = _ui_scale()
    cols = 2 if width >= 260 * sc else 1
    chars = max(10, int((width / cols - 30 * sc) / (7.0 * sc)))
    grid = box.grid_flow(row_major=True, columns=cols, even_columns=True, even_rows=False,
                         align=False)
    for j, c in enumerate(cands):
        cell = grid.box().column(align=True)
        icon = _thumb_icon(c.get("thumb_path", ""))
        if icon:
            cell.template_icon(icon_value=icon, scale=5.0 if cols == 2 else 7.0)
        else:
            cell.label(text="no preview", icon='IMAGE')
        title = c.get("title") or "?"
        cell.label(text=title if len(title) <= chars else title[:chars - 1] + "…")
        info = f"{c.get('source_label', '')} · {_SHORT_LICENSE.get(c.get('license'), '?')}"
        if c.get("jev") is not None:
            info += f" · Jev {c['jev']:.0%}"
        cell.label(text=info)
        is_chosen = chosen.get("id") == c.get("id") and chosen.get("source") == c.get("source")
        row = cell.row(align=True)
        row.enabled = s.status != "done"
        op = row.operator("v12.pick_asset", text="Chosen" if is_chosen else "Use",
                          icon='CHECKMARK' if is_chosen else 'NONE', depress=is_chosen)
        op.step, op.index = step_index, j
        if c.get("page"):
            row.operator("wm.url_open", text="", icon='URL').url = c["page"]


_ICONS = {"ready": 'CHECKMARK', "confirm": 'ERROR', "blocked": 'CANCEL', "done": 'CHECKBOX_HLT',
          "failed": 'X', "not_run": 'REMOVE'}


def _ui_scale():
    try:
        return max(0.5, bpy.context.preferences.system.ui_scale)
    except Exception:
        return 1.0


def _wrap(layout, text, width, icon='NONE'):
    sc = _ui_scale()  # region width is in pixels; characters get wider as the UI scales up
    chars = max(16, int((width - 40 * sc) / (7.4 * sc)))
    for i, line in enumerate(textwrap.wrap(text, chars) or [""]):
        layout.label(text=line, icon=icon if i == 0 else 'BLANK1')


class V12_PT_panel(bpy.types.Panel):
    bl_label = "V12 Assistant"
    bl_idname = "V12_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "V12"

    def draw(self, context):
        st = context.window_manager.v12
        width = context.region.width
        layout = self.layout

        col = layout.column(align=True)
        col.prop(st, "prompt", text="")
        row = col.row(align=True)
        row.enabled = not st.busy
        row.scale_y = 1.3
        row.operator("v12.plan", icon='PLAY')

        box = layout.box()
        _wrap(box, st.status, width, icon='TIME' if st.busy else 'INFO')

        if len(st.steps):
            plan = layout.box()
            head = plan.row()
            head.label(text=st.plan_label or "Plan", icon='SEQUENCE')
            head.prop(st, "show_details", text="", icon='ZOOM_IN')
            for i, s in enumerate(st.steps):
                sb = plan.box()
                r = sb.row()
                r.label(text=f"{i + 1}. {s.tool or 'no tool'}", icon=_ICONS.get(s.status, 'DOT'))
                if s.status == "confirm":
                    r.prop(s, "approved", text="OK")
                if s.status not in ("done",):
                    op = r.operator("v12.remove_step", text="", icon='PANEL_CLOSE', emboss=False)
                    op.index = i
                _wrap(sb, s.instruction, width - 20)
                if s.reason and s.status in ("confirm", "blocked"):
                    _wrap(sb, s.reason, width - 20, icon='QUESTION')
                if s.result:
                    _wrap(sb, s.result, width - 20, icon='FORWARD')
                if TOOLS.get(s.tool, {}).get("downloads"):
                    _draw_candidates(sb, i, s, width - 20)
                if st.show_details:
                    if s.args_json and s.args_json != "{}":
                        _wrap(sb, "args " + s.args_json, width - 20)
                    if s.route:
                        _wrap(sb, "route " + s.route, width - 20)
            row = plan.row(align=True)
            row.enabled = not st.busy
            sub = row.row(align=True)
            pending = any(s.status != "done" for s in st.steps)
            sub.enabled = pending
            sub.operator("v12.run", icon='PLAY',
                         text="Run" if pending else "Applied")
            row.operator("v12.clear", icon='TRASH')

        vb = layout.box()
        head = vb.row()
        rnd = f" · after fix {st.verify_round}" if st.verify_round else ""
        head.label(text=f"Visual check{rnd}", icon='HIDE_OFF')
        for c in st.checks:
            if c.passed:
                _wrap(vb, f"{c.prob:.0%}  {c.question}", width - 20, icon='CHECKMARK')
                continue
            r = vb.row()
            r.label(text=f"{c.prob:.0%}  {'failed' if c.use else 'ignored'}",
                    icon='X' if c.use else 'REMOVE')
            r.prop(c, "use", text="Fix")
            _wrap(vb, c.question, width - 20, icon='BLANK1')
        row = vb.row(align=True)
        row.enabled = not st.busy
        row.operator("v12.check", icon='VIEWZOOM')
        row.operator("v12.fix", icon='MODIFIER')
        sub = row.row(align=True)
        sub.enabled = bool(st.views_dir)
        sub.operator("v12.open_views", text="", icon='FILE_FOLDER')

        if _vehicle_rigs_animated():
            ab = layout.box()
            ab.label(text="Vehicle animation", icon='AUTO')
            _wrap(ab, "Edit the 'steer' and 'distance' curves on the Root bone (Graph Editor). "
                      "Wheels and straight driving follow live; press this after changing "
                      "timing on a turning drive.", width - 20)
            ab.operator("v12.update_vehicle", icon='FILE_REFRESH')

        tb = layout.box()
        row = tb.row(align=True)
        row.operator("v12.test", icon='LINKED')
        if getattr(get_prefs(), "show_benchmarks", False):
            row = tb.row(align=True)
            row.operator("v12.part_benchmark", text="Part benchmark", icon='EXPERIMENTAL')
            row.operator("v12.planner_benchmark", text="Planner benchmark", icon='TIME')
            row = tb.row(align=True)
            row.operator("v12.route_benchmark", text="Routing benchmark", icon='TRACKING')
            row.operator("v12.setting_benchmark", text="Settings benchmark",
                         icon='PREFERENCES')
            row = tb.row(align=True)
            row.operator("v12.op_benchmark", text="Operator benchmark", icon='MESH_DATA')
        if st.test_result:
            for kind, msg in json.loads(st.test_result):
                _wrap(tb, msg, width - 20, icon={"OK": 'CHECKMARK', "INFO": 'INFO'}.get(
                    kind, 'ERROR'))


# =============================================================================
# 17. Registration
# =============================================================================

classes = (V12Preferences, V12Step, V12Check, V12State, V12_OT_plan, V12_OT_run,
           V12_OT_remove_step, V12_OT_clear, V12_OT_check, V12_OT_fix, V12_OT_pick_asset,
           V12_OT_open_views, V12_OT_update_vehicle, V12_OT_part_benchmark,
           V12_OT_planner_benchmark, V12_OT_route_benchmark, V12_OT_setting_benchmark,
           V12_OT_op_benchmark,
           V12_OT_test,
           V12_PT_panel)


def register():
    import bpy.utils.previews
    _PREVIEWS["coll"] = bpy.utils.previews.new()
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.v12 = bpy.props.PointerProperty(type=V12State)


def unregister():
    for poll in list(_JOBS.values()):
        if bpy.app.timers.is_registered(poll):
            bpy.app.timers.unregister(poll)
    _JOBS.clear()
    if _PREVIEWS["coll"] is not None:
        import bpy.utils.previews
        bpy.utils.previews.remove(_PREVIEWS["coll"])
        _PREVIEWS["coll"] = None
    del bpy.types.WindowManager.v12
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()
