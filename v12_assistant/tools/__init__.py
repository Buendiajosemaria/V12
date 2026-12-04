"""The tools, one file per kind of work. Each tool is a function decorated with @tool
(core/registry.py): the decorator gives its name, area, category, the description
Jev reads and its parameters; the function does the Blender work and returns
(message, object).

This file imports every tool module, which fills TOOLS, then fixes TOOLS' order.
"""

from ..core.registry import TOOLS
from . import (  # each module adds its tools to TOOLS as it loads
    modeling,
    paint,
    materials,
    stripes,
    texturing,
    uv,
    blender_ops,
    rigging,
    animation,
    simulation,
    rendering,
    scene,
    assembly,
    library,
    vehicles,
    settings,
    modifier_stack,
    geometry_nodes,
)

# Jev is offered the tools of a category in the order TOOLS holds them. Modules import
# each other, so the order they happen to load in is not the order above: sort by
# module, then by where each tool is written in its file.
MODULES = [
    modeling, paint, materials, stripes, texturing, uv,
    blender_ops, rigging, animation, simulation, rendering, scene,
    assembly, library, vehicles, settings, modifier_stack, geometry_nodes,
]
_rank = {m.__name__: i for i, m in enumerate(MODULES)}
_ordered = sorted(TOOLS.values(), key=lambda t: (_rank[t["fn"].__module__],
                                                 t["fn"].__code__.co_firstlineno))
TOOLS.clear()
TOOLS.update((t["name"], t) for t in _ordered)
