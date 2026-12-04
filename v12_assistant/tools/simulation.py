"""Simulation tools: rigid bodies, cloth, collision, and fluids."""

import bpy

from ..core.errors import ToolError
from ..core.params import P_choice, P_int, P_num, P_obj
from ..core.blender import _override, _require_mesh, _scene, _select_only, _world_bbox
from ..core.registry import tool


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
