"""Removing, applying and reordering modifiers."""

import bpy

from ..core.errors import _NoFit, StepBlocked, ToolError
from ..core.params import P_choice, P_internal, P_obj, P_str
from ..core.threads import _call_on_main
from ..core.words import _tokens
from ..core.blender import ensure_object_mode, _find_object, _override, _view_layer
from ..core.registry import tool
from ..services.llm import _choice_result, _fmt_top, jev_ask
from .settings import _owner_parts, _owner_target, _settings_catalog, _type_words


def _stack_owners(obj_name):
    """Main thread: the modifiers and constraints of an object (and of its mesh children)."""
    return [{"key": o["key"], "label": o["label"]} for o in _settings_catalog(obj_name)
            if _owner_parts(o["key"])[1] in ("modifier", "constraint")]


def _pick_stack_item(cfg, request, step, obj, words, usage, report):
    """Which modifier or constraint do the words mean? One there, or one whose name or kind
    fits: that one. Otherwise Jev chooses."""
    owners = _call_on_main(_stack_owners, obj)
    if not owners:
        if _call_on_main(_find_object, obj) is None:
            return "", ["which modifier is meant will be decided when it runs"]
        raise _NoFit(f"'{obj}' has no modifiers or constraints")
    q = set(_tokens(words))
    fits = [o for o in owners if q and q & set(_tokens(o["label"]))]
    if len(owners) == 1 and (not q or fits):
        return owners[0]["key"], [f"'{words}' = {owners[0]['label'].split(' (')[0]}"]
    if len(fits) == 1:
        return fits[0]["key"], [f"'{words}' = {fits[0]['label'].split(' (')[0]}"]
    keys = {f"m{i + 1}": o for i, o in enumerate(owners[:12])}
    crit = {k: o["label"] for k, o in keys.items()}
    crit["none"] = "None of these is what this step means."
    report("Jev: which modifier is meant…")
    ans = jev_ask(cfg, {"user_request": request, "this_step": step, "on": obj},
                  {"which": {"type": "choice", "instructions":
                             f"Which ONE of the object's modifiers or constraints does this "
                             f"step mean by '{words}'? They are listed in stack order.",
                             "criteria": crit}}, usage)
    choice, conf, top = _choice_result(ans.get("which", {}))
    if choice not in keys or conf < cfg["reject"]:
        raise StepBlocked(f"Couldn't tell which modifier '{words}' is on '{obj}' (it has: "
                          + ", ".join(o["label"].split(" (")[0] for o in owners[:6]) + ")")
    notes = [f"'{words}' = {keys[choice]['label'].split(' (')[0]} (Jev {conf:.0%})"]
    if conf < cfg["auto"]:
        named = [(keys[k]["label"].split(" (")[0] if k in keys else "none of them", v)
                 for k, v in top]
        notes.append(f"Jev unsure which modifier is meant ({_fmt_top(named)})")
    return keys[choice]["key"], notes


def _prepare_stack(cfg, request, step, args, usage, report):
    obj = (args.get("object") or "").strip()
    if obj in ("@last", "@active", ""):
        return args, []
    key, notes = _pick_stack_item(cfg, request, step, obj, args.get("modifier", ""), usage,
                                  report)
    return dict(args, owner=key), notes


def _stack_item(a):
    """(object, 'modifier' | 'constraint', the live modifier or constraint) for a stack tool."""
    key = a.get("owner", "")
    if not key:
        owners = _stack_owners(a["object"].name)
        q = set(_tokens(a.get("modifier", "")))
        fits = [o for o in owners if q & set(_tokens(o["label"]))] or \
            (owners if len(owners) == 1 else [])
        if len(fits) != 1:
            raise ToolError(f"Can't tell which modifier '{a.get('modifier', '')}' is on "
                            f"'{a['object'].name}'")
        key = fits[0]["key"]
    obj_name, kind, name = _owner_parts(key)
    _, target = _owner_target(key)
    return _find_object(obj_name), kind, target


_STACK_PARAMS = {
    "object": P_obj("the object the modifier is on"),
    "modifier": P_str("which modifier, in the user's words: its kind or its name ('bevel', "
                      "'the subdivision', 'geometry nodes', 'Mirror.001')"),
    "owner": P_internal("which modifier (found while planning)"),
}


@tool("remove_modifier", "adjust", "modifier_stack",
      "Remove ONE modifier (or constraint) from an object: take off the bevel, delete the "
      "subdivision, remove the geometry nodes. The mesh itself is not changed.",
      params=dict(_STACK_PARAMS), destructive="remove a modifier or constraint",
      prepare=_prepare_stack)
def t_remove_modifier(a, st):
    o, kind, item = _stack_item(a)
    name = item.name
    words = _type_words(item)
    (o.modifiers if kind == "modifier" else o.constraints).remove(item)
    _view_layer().update()
    return f"Removed the {words} '{name}' from '{o.name}'", a["object"]


@tool("apply_modifier", "adjust", "modifier_stack",
      "APPLY one modifier: make its effect a permanent part of the mesh and take the modifier "
      "off (bake in the bevel, apply the mirror, make the geometry-nodes result real mesh).",
      params=dict(_STACK_PARAMS),
      confirm="Applying a modifier is permanent: the mesh changes and the modifier is gone",
      prepare=_prepare_stack)
def t_apply_modifier(a, st):
    o, kind, item = _stack_item(a)
    if kind != "modifier":
        raise ToolError("Only modifiers can be applied, not constraints")
    name, words = item.name, _type_words(item)
    if o.data is not None and o.data.users > 1:
        raise ToolError(f"'{o.name}' shares its mesh with {o.data.users - 1} other object(s); "
                        "Blender can't apply a modifier to shared mesh data")
    ensure_object_mode()
    before = len(o.data.polygons) if o.type == 'MESH' else 0
    try:
        with _override(active=o, selected=[o]):
            bpy.ops.object.modifier_apply(modifier=name)
    except RuntimeError as e:
        raise ToolError(f"Blender couldn't apply '{name}': {str(e).strip().splitlines()[-1]}")
    after = len(o.data.polygons) if o.type == 'MESH' else 0
    return (f"Applied the {words} '{name}' to '{o.name}' ({before:,} → {after:,} faces); it is "
            "now part of the mesh"), a["object"]


@tool("move_modifier", "adjust", "modifier_stack",
      "Change the ORDER of an object's modifiers: move one to the top (first), to the bottom "
      "(last), or one place up or down. Order matters: each modifier works on the result of "
      "the ones above it.",
      params=dict(_STACK_PARAMS, where=P_choice(
          "where the modifier goes in the stack",
          {"first": "To the top: it works first, on the original mesh.",
           "last": "To the bottom: it works last, on the result of all the others.",
           "up": "One place up (earlier).", "down": "One place down (later)."}, "first")),
      prepare=_prepare_stack)
def t_move_modifier(a, st):
    o, kind, item = _stack_item(a)
    if kind != "modifier":
        raise ToolError("Only modifiers have an order to change")
    mods = list(o.modifiers)
    i = mods.index(item)
    j = {"first": 0, "last": len(mods) - 1, "up": max(0, i - 1),
         "down": min(len(mods) - 1, i + 1)}[a["where"]]
    if i != j:
        o.modifiers.move(i, j)
    _view_layer().update()
    return (f"'{item.name}' is now modifier {j + 1} of {len(mods)} on '{o.name}': "
            + " → ".join(m.name for m in o.modifiers)), a["object"]
