"""The calls the rule harness makes: one case per tool (a few tools get two). Every size is in
metres, as the planner gives it. `setup` runs first and is not judged. Values may be callables
taking the scene state (e.g. the rig's name, known only once the rig exists)."""
import os
import json

HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "checker.png")
EXPORT = os.path.join(HERE, "out", "box.glb")


def rig_name(_):
    import bpy
    return next(o.name for o in bpy.data.objects if o.type == 'ARMATURE' and o.name.endswith("Rig"))


TABLE_PARTS = [
    {"name": "Top", "shape": "cube", "dimensions": [1.2, 0.7, 0.05], "rotation_degrees": [0, 0, 0],
     "attach_to": "", "anchor": "on_top_of", "inset_front_back": 0.0, "inset_left_right": 0.0,
     "offset": [0, 0, 0.7], "mirror": "none", "color": [0.5, 0.3, 0.1], "finish": "matte"},
    {"name": "Leg front left", "shape": "cube", "dimensions": [0.06, 0.06, 0.7],
     "rotation_degrees": [0, 0, 0], "attach_to": "Top", "anchor": "under",
     "inset_front_back": 0.05, "inset_left_right": 0.05, "offset": [0, 0, 0],
     "mirror": "left_right_front_back", "color": [0.5, 0.3, 0.1], "finish": "matte"},
]

def _op(obj, op, values, area="all"):
    return {"object": obj, "part": "", "operation": op, "area": area, "op": op,
            "values": json.dumps(values)}


# (case id, tool, args, setup steps [(tool, args)], notes)
CASES = [
    ("add_primitive", "add_primitive", {"shape": "cube", "name": "NewCube", "size": 0.5, "location": [1, 1, 0.25]}, []),
    ("move_object", "move_object", {"object": "Ball", "location": [1, -1, 0.4], "relative": False}, []),
    ("move_object relative", "move_object", {"object": "Ball", "location": [0, 0, 1], "relative": True}, []),
    ("rotate_object", "rotate_object", {"object": "Box", "rotation_degrees": [0, 0, 45], "relative": True}, []),
    ("scale_object", "scale_object", {"object": "Ball", "scale": [2, 2, 2], "relative": True}, []),
    ("add_bevel", "add_bevel", {"object": "Box", "width": 0.05, "segments": 2}, []),
    ("add_subdivision", "add_subdivision", {"object": "Ball", "levels": 1}, []),
    ("add_mirror", "add_mirror", {"object": "Box", "axis": "x"}, []),
    ("add_array", "add_array", {"object": "Box", "count": 3, "relative_offset": [1.2, 0, 0]}, []),
    ("add_solidify", "add_solidify", {"object": "Ground", "thickness": 0.1}, []),
    ("set_shading", "set_shading", {"object": "Ball", "smooth": True}, []),
    ("set_dimensions", "set_dimensions", {"object": "Box", "dimensions": [2, 1, 1], "keep_proportions": False}, []),
    ("place_relative", "place_relative", {"object": "Ball", "anchor": "on_top_of", "reference": "Box"}, []),
    ("duplicate_object", "duplicate_object", {"object": "Ball", "name": "Ball2", "offset": [0, 2, 0]}, []),
    ("parent_object", "parent_object", {"object": "Ball", "parent": "Box"}, []),
    ("join_objects", "join_objects", {"object": "Cutter", "target": "Box"}, []),
    ("boolean_cut", "boolean_cut", {"object": "Box", "cutter": "Cutter"}, []),
    ("press_into", "press_into", {"object": "Box", "presser": "Studs"}, []),
    ("set_material", "set_material", {"object": "Ball", "color": [0.8, 0.1, 0.1], "finish": "glossy"}, []),
    ("set_procedural_material", "set_procedural_material", {"object": "Box", "pattern": "wood"}, []),
    ("add_stripes", "add_stripes", {"object": "Car", "layout": "twin", "color": [0.02, 0.02, 0.02]},
     [("set_material", {"object": "Car", "color": [0.9, 0.9, 0.9], "finish": "glossy"})]),
    ("restore_materials", "restore_materials", {"object": "Ball"},
     [("set_material", {"object": "Ball", "color": [0.1, 0.8, 0.1], "finish": "matte"})]),
    ("apply_image_texture", "apply_image_texture", {"object": "Box", "image_path": IMG, "mapping": "box", "scale": 1.0}, []),
    ("uv_unwrap", "uv_unwrap", {"object": "Ball", "method": "smart"}, []),
    ("add_bone_chain", "add_bone_chain", {"object": "Ball", "bones": 3, "name": "Arm"}, []),
    ("bind_to_armature", "bind_to_armature", {"object": "Ball", "armature": "Arm"},
     [("add_bone_chain", {"object": "Ball", "bones": 3, "name": "Arm"})]),
    ("keyframe_transform", "keyframe_transform", {"object": "Ball", "frame": 10, "channel": "location", "value": [1, 1, 1]}, []),
    ("set_frame_range", "set_frame_range", {"start": 1, "end": 120, "fps": 24}, []),
    ("add_rigid_body", "add_rigid_body", {"object": "Ball"}, []),
    ("add_cloth", "add_cloth", {"object": "Ground"}, []),
    ("add_collision", "add_collision", {"object": "Box"}, []),
    ("fluid_domain", "fluid_domain", {"object": "Box", "resolution": 32}, []),
    ("fluid_flow", "fluid_flow", {"object": "Ball"}, [("fluid_domain", {"object": "Box", "resolution": 32})]),
    ("fluid_effector", "fluid_effector", {"object": "Cutter"}, [("fluid_domain", {"object": "Box", "resolution": 32})]),
    ("add_light", "add_light", {"light_type": "point", "name": "Key", "location": [3, -3, 4], "energy": 100, "target": "Box"}, []),
    ("add_camera", "add_camera", {"name": "Cam", "location": [6, -6, 4], "target": "Box", "focal_length": 50}, []),
    ("frame_camera", "frame_camera", {"camera": "Cam", "target": "Box", "direction": "front_left"},
     [("add_camera", {"name": "Cam", "location": [6, -6, 4], "focal_length": 50})]),
    ("arrange_cameras", "arrange_cameras", {"target": "Box"},
     [("add_camera", {"name": "Wide", "location": [6, -6, 4], "focal_length": 24}),
      ("add_camera", {"name": "Tele", "location": [6, -6, 4], "focal_length": 85})]),
    ("light_around", "light_around", {"target": "Box", "mood": "neutral"}, []),
    ("render_settings", "render_settings", {"quality": "preview", "resolution_x": 640, "resolution_y": 360}, []),
    ("delete_object", "delete_object", {"object": "Ball"}, []),
    ("export_gltf", "export_gltf", {"filepath": EXPORT, "object": "Box"}, []),
    ("build_assembly", "build_assembly", {"name": "Table", "parts": TABLE_PARTS, "anchor": "on_ground"}, []),
    ("rig_vehicle", "rig_vehicle", {"object": "Car"}, []),
    ("animate_steering", "animate_steering", {"rig": rig_name, "pattern": "left_then_right"}, [("rig_vehicle", {"object": "Car"})]),
    ("animate_drive", "animate_drive", {"rig": rig_name, "distance": 5, "seconds": 2}, [("rig_vehicle", {"object": "Car"})]),
    ("reset_object", "reset_object", {"object": "Ball", "what": "everything"},
     [("move_object", {"object": "Ball", "location": [1, 1, 1], "relative": True}),
      ("keyframe_transform", {"object": "Ball", "frame": 5, "channel": "location", "value": [0, 0, 2]})]),
    ("change_setting", "change_setting", {"object": "Box", "of": "Bevel", "setting": "Width", "value": "5 cm"},
     [("add_bevel", {"object": "Box", "width": 0.02, "segments": 2})]),
    ("remove_modifier", "remove_modifier", {"object": "Box", "modifier": "Bevel"},
     [("add_bevel", {"object": "Box", "width": 0.02, "segments": 2})]),
    ("apply_modifier", "apply_modifier", {"object": "Box", "modifier": "Bevel"},
     [("add_bevel", {"object": "Box", "width": 0.02, "segments": 2})]),
    ("move_modifier", "move_modifier", {"object": "Box", "modifier": "Bevel", "where": "last"},
     [("add_bevel", {"object": "Box", "width": 0.02, "segments": 2}), ("add_subdivision", {"object": "Box", "levels": 1})]),
    ("repair_geometry_nodes", "repair_geometry_nodes", {"object": "Box"}, [("press_into", {"object": "Box", "presser": "Studs"})]),
    # 0.21.1: settings, and which way they go
    ("render_settings final", "render_settings", {"quality": "final"},
     [("change_setting", {"object": "", "of": "render", "setting": "width", "value": "3840", "owner": "|render", "path": "resolution_x"}),
      ("change_setting", {"object": "", "of": "render", "setting": "height", "value": "2160", "owner": "|render", "path": "resolution_y"})]),
    ("render_settings final from wip", "render_settings", {"quality": "final"},
     [("render_settings", {"quality": "work_in_progress"})]),
    ("change_setting samples x2", "change_setting",
     {"object": "", "of": "render", "setting": "samples", "value": "x2", "owner": "|cycles", "path": "samples"},
     [("render_settings", {"quality": "work_in_progress"})]),
    ("change_setting device", "change_setting",
     {"object": "", "of": "render", "setting": "device", "value": "GPU Compute", "owner": "|cycles", "path": "device"},
     [("render_settings", {"quality": "work_in_progress"})]),
    ("change_setting transparent", "change_setting",
     {"object": "", "of": "render settings", "setting": "transparent background", "value": "on", "owner": "|render", "path": "film_transparent"}, []),
    ("change_setting light dim", "change_setting",
     {"object": "Key", "of": "the light", "setting": "power", "value": "-20%"},
     [("add_light", {"light_type": "point", "name": "Key", "location": [3, -3, 4], "energy": 100, "target": "Box"})]),
    ("change_setting roughness", "change_setting",
     {"object": "Ball", "of": "material", "setting": "roughness", "value": "0.2"},
     [("set_material", {"object": "Ball", "color": [0.8, 0.1, 0.1], "finish": "matte"})]),
    # 0.22.0: Blender's own mesh and UV operations ('op' and 'values' as planning leaves them)
    ("mesh_operation extrude top", "mesh_operation", _op("Box", "mesh.extrude_region_move",
     {"TRANSFORM_OT_translate.value": [0, 0, 0.2]}, "top"), []),
    ("mesh_operation push out top", "mesh_operation", _op("Box", "mesh.extrude_region_shrink_fatten",
     {"TRANSFORM_OT_shrink_fatten.value": 0.1}, "top"), []),
    ("mesh_operation inset top", "mesh_operation", _op("Box", "mesh.inset", {"thickness": 0.1}, "top"), []),
    ("mesh_operation bevel", "mesh_operation", _op("Box", "mesh.bevel", {"offset": 0.05, "segments": 2}), []),
    ("mesh_operation subdivide top", "mesh_operation", _op("Box", "mesh.subdivide", {"number_cuts": 2}, "top"), []),
    ("mesh_operation merge by distance", "mesh_operation", _op("Ball", "mesh.remove_doubles", {"threshold": 0.001}), []),
    ("mesh_operation flip normals", "mesh_operation", _op("Ball", "mesh.flip_normals", {}), []),
    ("mesh_operation triangulate", "mesh_operation", _op("Ground", "mesh.quads_convert_to_tris", {}), []),
    ("mesh_operation mark seams", "mesh_operation", _op("Box", "mesh.mark_seam", {}, "top"), []),
    ("mesh_operation wireframe", "mesh_operation", _op("Ground", "mesh.wireframe", {"thickness": 0.02}), []),
    ("mesh_operation solidify", "mesh_operation", _op("Ground", "mesh.solidify", {"thickness": 0.05}), []),
    ("uv_operation pack", "uv_operation", _op("Ball", "uv.pack_islands", {"margin": 0.01}), []),
    ("uv_operation reset", "uv_operation", _op("Ball", "uv.reset", {}), []),
    ("uv_operation average scale", "uv_operation", _op("Box", "uv.average_islands_scale", {}), []),
]


def _sc():
    import bpy
    return bpy.context.scene


def _top(name):
    def read():
        import bpy
        o = bpy.data.objects[name]
        bpy.context.view_layer.update()
        u = bpy.context.scene.unit_settings.scale_length or 1.0
        return round(max((o.matrix_world @ v.co).z for v in o.data.vertices) * u, 5)
    return read


def _light(name):
    def read():
        import bpy
        return bpy.data.objects[name].data.energy
    return read


# "goes the way asked": (what, read it, way) per case; way is up / down / same, judged as
# after >= before, after <= before, after == before.
DIRECTION = {
    "render_settings final": [
        ("render samples", lambda: _sc().cycles.samples, "up"),
        ("noise threshold", lambda: _sc().cycles.adaptive_threshold, "down"),
        ("render denoising", lambda: int(_sc().cycles.use_denoising), "up"),
        ("resolution", lambda: (_sc().render.resolution_x, _sc().render.resolution_y), "same"),
        ("resolution scale", lambda: _sc().render.resolution_percentage, "up")],
    "render_settings final from wip": [
        ("render samples", lambda: _sc().cycles.samples, "up"),
        ("noise threshold", lambda: _sc().cycles.adaptive_threshold, "down"),
        ("resolution", lambda: (_sc().render.resolution_x, _sc().render.resolution_y), "same")],
    "change_setting samples x2": [("render samples", lambda: _sc().cycles.samples, "up")],
    "change_setting light dim": [("light power", _light("Key"), "down")],
    "mesh_operation extrude top": [("top of Box", _top("Box"), "up")],
    "mesh_operation push out top": [("top of Box", _top("Box"), "up")],
}

NOT_RUN = {
    "render": "renders images to disk; always asks first",
    "import_asset": "downloads from the internet",
    "apply_library_texture": "downloads from the internet",
}

# tools that act on a kind of object by design, beyond the objects they are given
SCOPE = {
    "arrange_cameras": {"CAMERA"},
    "light_around": {"LIGHT", "CAMERA"},
}
