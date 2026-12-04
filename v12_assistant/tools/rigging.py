"""Rigging tools: a chain of bones, and binding a mesh to an armature."""

import bpy

from ..core.errors import ToolError
from ..core.params import P_int, P_obj, P_str
from ..core.blender import _link, _override, _require_mesh, _select_only, _world_bbox
from ..core.registry import tool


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
