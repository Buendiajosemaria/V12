"""Phase 0: every operator Blender describes, sorted by the allow rules in the plan.
Writes census.json: one row per operator."""
import json, sys
import bpy

NEVER_FAMILIES = {"wm", "screen", "preferences", "file", "script", "ui", "console", "text",
                  "info", "outliner", "buttons", "view2d", "view3d", "image", "sequencer",
                  "clip", "cachefile", "extensions", "asset", "buttons", "palette",
                  "sound", "font", "spreadsheet", "dpaint", "workspace", "export_scene",
                  "import_scene", "export_mesh", "import_mesh", "export_anim",
                  "import_anim", "export_curve", "import_curve", "wm_obj", "wm_ply",
                  "wm_stl", "geometry_nodes_bake", "fluid", "ptcache", "render",
                  "cycles", "eevee", "sculpt_curves", "gpencil", "grease_pencil",
                  "paint", "brush", "sculpt", "texture", "cloth", "lattice", "boid",
                  "particle", "material", "world", "scene", "camera", "anim", "graph",
                  "nla", "action", "marker", "pose", "armature", "poselib", "constraint",
                  "node", "transform", "uv", "mesh", "object", "curve", "curves",
                  "pointcloud", "rigidbody", "surface", "safe_areas", "collection",
                  "geometry", "dpaint", "tracking"}
FIRST = {"mesh", "uv"}                     # phase 2
LATER = {"object", "curve", "curves", "armature", "pose", "anim", "graph", "nla", "action",
         "transform", "material", "constraint", "rigidbody", "particle", "node",
         "geometry", "lattice", "surface", "collection", "marker", "texture"}  # phase 3
NOT_SCENE = {"wm", "screen", "preferences", "file", "script", "ui", "console", "text", "info",
             "outliner", "buttons", "view2d", "view3d", "sequencer", "clip", "extensions",
             "asset", "workspace", "spreadsheet", "palette", "sound", "cachefile",
             "safe_areas", "render", "cycles", "eevee", "image", "font", "ptcache",
             "fluid", "geometry_nodes_bake", "export_scene", "import_scene", "export_mesh",
             "import_mesh", "export_anim", "import_anim", "export_curve", "import_curve",
             "wm_obj", "wm_ply", "wm_stl", "dpaint", "tracking", "boid", "cloth",
             "poselib", "scene", "world", "camera"}
rows = []
for fam in sorted(dir(bpy.ops)):
    if fam.startswith("_"):
        continue
    sub = getattr(bpy.ops, fam)
    for name in sorted(dir(sub)):
        if name.startswith("_"):
            continue
        try:
            op = getattr(sub, name)
            rna = op.get_rna_type()
        except Exception:
            continue
        props = [p for p in rna.properties if p.identifier != "rna_type"]
        try:
            opts = sorted(op.bl_options)
        except Exception:
            opts = []
        fp = any(p.identifier in ("filepath", "directory", "filename", "files") for p in props)
        if fam in NOT_SCENE:
            klass = "never: not scene data"
        elif fp:
            klass = "never: file path"
        elif "INTERNAL" in opts:
            klass = "never: internal to Blender"
        elif "UNDO" not in opts and "REGISTER" not in opts:
            klass = "never: no undo step"
        elif fam in FIRST:
            klass = "phase 2: mesh and UV"
        elif fam in LATER:
            klass = "phase 3: wider reach"
        else:
            klass = "later: painting, sculpting and other editors"
        rows.append({"op": f"{fam}.{name}", "family": fam, "props": len(props),
                     "options": opts, "file": fp, "class": klass,
                     "desc": (rna.description or "")[:200]})
json.dump(rows, open(sys.argv[-1], "w"), indent=1)
import collections
c = collections.Counter(r["class"] for r in rows)
print("operators:", len(rows))
for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
    print(f"  {v:5d}  {k}")
