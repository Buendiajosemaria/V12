"""The parameter types a tool declares (P_num, P_vec, P_obj, P_choice, ...).

P_choice values are picked by Jev, P_internal values are filled in by V12's
own code, and every other kind is filled in by the planner. All of them are
checked and clamped by coerce_args (planning/prompts.py).
"""


# kind "choice" parameters are decided by Jev (discrete options).
# Every other kind is filled by the local LLM, then validated in Python.


def P_obj(desc, optional=False):
    return {"kind": "object", "desc": desc, "optional": optional, "default": ""}


def P_num(desc, default, lo, hi):
    return {"kind": "number", "desc": desc, "default": default, "min": lo, "max": hi}


def P_int(desc, default, lo, hi):
    return {"kind": "integer", "desc": desc, "default": default, "min": lo, "max": hi}


def P_vec(desc, default):
    return {"kind": "vector", "desc": desc, "default": list(default)}


def P_color(desc, default):
    return {"kind": "color", "desc": desc, "default": list(default)}


def P_str(desc, default=""):
    return {"kind": "string", "desc": desc, "default": default}


def P_bool(desc, default):
    return {"kind": "boolean", "desc": desc, "default": default}


def P_parts(desc):
    """A structured parts list for build_assembly (filled by the local model, then validated)."""
    return {"kind": "parts", "desc": desc, "default": []}


def P_internal(desc):
    """Filled by code during planning (e.g. the chosen library model), never by a model."""
    return {"kind": "internal", "desc": desc, "default": ""}


def P_choice(desc, options, default, when=None):
    """options: {label: description}. Decided by a Jev Choice question. when=<regex>: only
    asked if the step's own words match it; otherwise the default is used without asking."""
    spec = {"kind": "choice", "desc": desc, "options": options, "default": default}
    if when is not None:
        spec["when"] = when
    return spec
