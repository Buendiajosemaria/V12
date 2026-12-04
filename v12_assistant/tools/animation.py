"""Animation tools: keyframes and the frame range."""

import math

from mathutils import Euler, Matrix

from ..core.errors import ToolError
from ..core.params import P_choice, P_int, P_obj, P_vec
from ..core.blender import _scene, _view_layer
from ..core.registry import tool
from .modeling import _set_world_location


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
