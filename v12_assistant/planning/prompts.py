"""The planner's instructions and the checks on its answers.

DECOMPOSE_SYSTEM (splitting a request into steps), FILL_SYSTEM (filling
in a tool's values), the JSON schemas for both, and coerce_args, which
checks and clamps every value before a tool may run.
"""

import json
import math

from ..core.registry import TOOLS
from ..tools.paint import FINISHES
from ..tools.assembly import _coerce_parts, PART_MIRRORS, PARTS_GUIDE
from ..tools.modeling import ANCHORS, SHAPES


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
