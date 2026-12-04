"""The routing tree and the tool registry.

SUBSYSTEMS (9 areas) and CATEGORIES (36) are the descriptions Jev reads when
it routes a step. @tool registers a tool in TOOLS; _tools_in lists the tools
of an area or category.
"""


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


def _tools_in(subsystem, category=None):
    return {n: t["description"] for n, t in TOOLS.items()
            if t["subsystem"] == subsystem and (category is None or t["category"] == category)}
