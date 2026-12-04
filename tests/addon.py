"""Load V12 for the tests, whichever shape it has: the package (0.23.0 and later) or one
file (0.22.0 and earlier, kept for comparing results across versions).

    A = addon.load("v12_assistant")      # a module name, a package folder or a .py file
    A.register(); A.run_step(...); A.TOOLS
    A.patch("jev_ask", fake)             # swap a function everywhere it was imported

In the package a function lives in one file and is imported by others under the same name, so
replacing it in one place is not enough: patch() replaces it in every file that holds it.
"""
import importlib
import importlib.util
import os
import sys

# where each name the tests use lives in the package
WHERE = {
    "TOOLS": "core.registry",
    "ToolError": "core.errors",
    "StepBlocked": "core.errors",
    "run_step": "executor",
    "execute_plan": "executor",
    "route_steps": "planning.router",
    "jev_route": "planning.router",
    "build_plan": "planning.router",
    "scene_snapshot": "planning.scene_view",
}


class _Flat:
    def __init__(self, module):
        self._m = module

    def __getattr__(self, name):
        return getattr(self._m, name)

    def patch(self, name, value):
        setattr(self._m, name, value)


class _Package:
    def __init__(self, package):
        self._p = package

    def __getattr__(self, name):
        if name in WHERE:
            return getattr(importlib.import_module(f"{self._p.__name__}.{WHERE[name]}"), name)
        return getattr(self._p, name)

    def patch(self, name, value):
        prefix = self._p.__name__ + "."
        hits = 0
        for mname, mod in list(sys.modules.items()):
            if mod is not None and (mname == self._p.__name__ or mname.startswith(prefix)) \
                    and name in vars(mod):
                setattr(mod, name, value)
                hits += 1
        if not hits:
            raise AttributeError(f"no module of {self._p.__name__} has '{name}'")


def load(target="v12_assistant"):
    if target.endswith(".py"):
        spec = importlib.util.spec_from_file_location("v12", target)
        m = importlib.util.module_from_spec(spec)
        sys.modules["v12"] = m
        spec.loader.exec_module(m)
        return _Flat(m)
    if os.path.isdir(target):
        target = os.path.abspath(target)
        sys.path.insert(0, os.path.dirname(target))
        target = os.path.basename(target)
    m = importlib.import_module(target)
    return _Flat(m) if hasattr(m, "run_step") else _Package(m)
