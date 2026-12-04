"""Scene tools: deleting objects and exporting glTF."""

import bpy

from ..core.params import P_obj, P_str
from ..core.blender import _override, _require_saved_for_relative, _select_only
from ..core.registry import tool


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
