"""From a request to a plan.

build_plan: the planner splits the request; check_steps asks Jev whether a
step combines actions or a part of the request has no step. route_steps:
for each step, jev_route picks area -> category -> tool, the values are
filled in and checked, the part is found, and the step gets its status:
ready, waits for approval, or blocked.
"""

import json
import re
import time

import bpy

from ..core.errors import _NoFit, ServiceError, StepBlocked
from ..core.threads import _call_on_main
from ..core.registry import CATEGORIES, SUBSYSTEMS, TOOLS, _tools_in, UNSUPPORTED
from ..core.describe import _color_name
from ..services.llm import _choice_result, _fmt_top, jev_ask, llm_json
from ..parts.finder import (
    _all_members, _marks_for, MEMBER_HINT, _part_candidates, _region_string, resolve_part_deep,
)
from .prompts import (
    _capabilities_text, coerce_args, DECOMPOSE_SYSTEM, FILL_SYSTEM, _param_doc, _schema_for,
)
from .scene_view import _dossier_text, _llm_scene, _planner_look


MAX_REROUTES = 2
_SCOPE = ("Route THIS STEP by its own words ('this_step'). The user's request is context only: "
          "other steps of the plan handle the rest of it. ")


def jev_route(cfg, prompt, instr, scene, usage, exclude=()):
    """Three-tier routing with backtracking. Returns (tool_name, min_confidence, route_lines).

    If Jev is torn between two areas or categories (both plausible, together likely), it
    chooses directly among the concrete tools of both instead of blocking the step. If the
    branch it chose turns out to have no tool for the step ('unsupported' one level down),
    Jev is told so and asked again without that branch, up to MAX_REROUTES times; a step that
    needed this is never run without the user's OK.
    """
    state = {"user_request": prompt, "this_step": instr,
             "scene_objects": [f"{o['name']} ({o['type']}"
                               + (f", {o['parts']} parts" if o.get("parts") else "") + ")"
                               for o in scene["objects"]][:40]}
    if scene.get("vehicle_rigs"):
        state["vehicle_rigs"] = [f"{r['rig']} rigs {r['vehicle']} (wheels "
                                 f"{', '.join(r['wheels'])})" for r in scene["vehicle_rigs"]]
    route, confs, rerouted = [], [], []

    def tools_in(sub, cat=None):  # minus tools that already turned this step down
        return {k: v for k, v in _tools_in(sub, cat).items() if k not in exclude}

    def ask(label, instructions, options, fallible):
        """Returns (choice, None) when confident, or (None, top-two options) when split.
        fallible: 'unsupported' here means the branch above was wrong (raise _NoFit)."""
        # Always ask, even with a single option: "unsupported" must stay on the table, or a
        # step like "move the camera" gets forced onto the only camera tool ("add camera").
        crit = dict(options)
        crit["unsupported"] = UNSUPPORTED
        ans = jev_ask(cfg, state, {"q": {"type": "choice", "instructions": _SCOPE + instructions,
                                         "criteria": crit}}, usage)
        choice, conf, top = _choice_result(ans.get("q", {}))
        route.append(f"{label}: {choice} {conf:.0%}  [{_fmt_top(top)}]")
        if choice == "unsupported" or choice not in options:
            raise (_NoFit if fallible else StepBlocked)(
                f"No tool covers this step yet ({label}: {_fmt_top(top)})")
        if conf >= cfg["reject"]:
            confs.append(conf)
            return choice, None
        # A close second 'unsupported' means this branch may be the wrong one: look elsewhere,
        # as a clear 'unsupported' does (0.21.1: 'set the device to GPU' stopped at the
        # render preset, 56% against 44%, and the setting tool was never asked).
        p_none = dict(top).get("unsupported", 0.0)
        if fallible and p_none >= 0.25 and "unsupported" in [k for k, _ in top[:2]]:
            raise _NoFit(f"Probably no tool here ({label}: {_fmt_top(top)})")
        pair = [k for k, _ in top[:2] if k in options]
        if len(pair) == 2 and sum(pv for _, pv in top[:2]) >= 0.85:
            return None, pair
        raise StepBlocked(f"Too unclear to route ({label}: {_fmt_top(top)}). "
                          "Rephrase this step more specifically.")

    def flat(pair_label, tools):
        tname, _ = ask(f"tool across {pair_label}", "Which tool performs exactly this step?",
                       tools, True)
        if tname is None:
            raise StepBlocked(f"Too unclear to route even among the tools of {pair_label}. "
                              "Rephrase this step more specifically.")
        return tname

    def tried_note(tried, what):
        return (f" (Already checked: {', '.join(repr(t) for t in tried)} has no tool for this "
                f"step, so pick another {what}, or 'unsupported'.)" if tried else "")

    def in_subsystem(sub):
        tried = []
        while True:
            cats = {k: v for k, v in CATEGORIES[sub].items() if k not in tried and
                    tools_in(sub, k)}
            if not cats:
                raise _NoFit(f"No kind of {sub} operation fits this step")
            cat, pair = ask("category", f"Within {sub}, which kind of operation is this step?"
                            + tried_note(tried, "kind"), cats, True)
            if pair:
                return flat(" + ".join(pair), {**tools_in(sub, pair[0]),
                                               **tools_in(sub, pair[1])})
            try:
                tname, pair = ask("tool", "Which tool performs exactly this step?",
                                  tools_in(sub, cat), True)
            except _NoFit:
                if len(rerouted) >= MAX_REROUTES:
                    raise
                rerouted.append(f"{sub}/{cat}")
                route.append(f"  ↳ '{sub}/{cat}' has no tool for this step; asking again")
                tried.append(cat)
                continue
            if pair:
                raise StepBlocked(f"Unsure between {pair[0]} and {pair[1]} for this step. "
                                  "Rephrase it more specifically.")
            return tname

    tried_subs = []
    while True:
        subs = {k: v for k, v in SUBSYSTEMS.items() if k not in tried_subs and tools_in(k)}
        sub, pair = ask("subsystem", "Which area of Blender handles this step of the request?"
                        + tried_note(tried_subs, "area"), subs, False)
        try:
            if pair:
                tname = flat(" + ".join(pair), {**tools_in(pair[0]), **tools_in(pair[1])})
            else:
                tname = in_subsystem(sub)
            break
        except _NoFit as e:
            if pair or len(rerouted) >= MAX_REROUTES:
                raise StepBlocked(str(e) + (f"; also tried {', '.join(rerouted)}"
                                            if rerouted else ""))
            rerouted.append(sub)
            route.append(f"  ↳ nothing in '{sub}' fits this step; asking again")
            tried_subs.append(sub)
    conf = min(confs) if confs else 1.0
    if rerouted:  # Jev's first branch was wrong: never auto-run on the second guess
        conf = min(conf, cfg["auto"] - 0.01)
        route.append(f"re-routed after: {', '.join(rerouted)}")
    return tname, conf, route


_PART_SPLIT = re.compile(r"\s*(?:[;.!?]+\s+|,\s*(?:and\s+|then\s+)?|\s+and\s+then\s+|"
                         r"\s+then\s+|\s+and\s+(?:also\s+)?)", re.IGNORECASE)


def request_parts(prompt):
    """The request cut at 'and', 'then', commas and full stops: 'Get a model of a car and rig
    it' -> ['Get a model of a car', 'rig it']. Cuts can fall inside a description ('red and
    blue'); Jev decides which parts are separate actions, so those are harmless."""
    parts = [" ".join(x.split()).strip(" ,.;") for x in _PART_SPLIT.split(prompt or "")]
    parts = [x for x in parts if len(x) > 1]
    return parts[:8] if len(parts) > 1 else []


def check_steps(cfg, prompt, steps, usage, parts=None):
    """Returns (indexes of steps that combine actions, P(steps cover the whole request),
    parts of the request that are separate actions no step carries out)."""
    parts = request_parts(prompt) if parts is None else parts
    qs = {f"multi_{i}": {"type": "noul", "instructions":
                         f"Does step {i + 1} ('{st}') ask for more than one separate action, "
                         "such as creating something AND also resizing, moving, coloring or "
                         "aiming it? Building a whole object from parts, or arranging a group "
                         "of cameras or lights, counts as ONE action."}
          for i, st in enumerate(steps)}
    qs["coverage"] = {"type": "noul", "instructions":
                      "Do these steps together do everything the request asks for, without "
                      "leaving any part of it out?"}
    for j, part in enumerate(parts):
        qs[f"done_{j}"] = {"type": "noul", "instructions":
                           f"The request contains the words '{part}'. Does one of the steps "
                           "actually carry this out? Finding or creating an object is NOT "
                           "the same as rigging, animating, coloring or moving it."}
        if j:  # the first piece always starts an action
            qs[f"act_{j}"] = {"type": "noul", "instructions":
                              f"The request was cut into pieces at 'and', commas and 'then'. "
                              f"Is the piece '{part}' an action of its own, with its own verb "
                              "(like 'rig it' or 'make it red'), rather than words that "
                              f"continue the piece before it, '{parts[j - 1]}' (like "
                              "'transforms from the vehicle' continuing 'reset all the "
                              "animations', or 'blue cube' continuing 'make a red')?"}
    state = {"request": prompt, "steps": [f"{i + 1}. {x}" for i, x in enumerate(steps)]}
    answers, items = {}, list(qs.items())
    for k in range(0, len(items), 8):  # keep each request small
        answers.update(jev_ask(cfg, state, dict(items[k:k + 8]), usage))

    def p(key, default):
        return float(answers.get(key, {}).get("noul", default))
    multi = [i for i in range(len(steps)) if p(f"multi_{i}", 0.0) >= 0.6]
    # glue pieces that only continue the one before back onto it ('reset the animations' +
    # 'transforms from the vehicle' -> one action), then report actions some step misses
    groups = []
    for j, part in enumerate(parts):
        if j and p(f"act_{j}", 0.0) < 0.5 and groups:
            groups[-1][0] += " and " + part
            groups[-1][1].append(j)
        else:
            groups.append([part, [j]])
    missing = [text for text, idx in groups if any(p(f"done_{j}", 1.0) < 0.5 for j in idx)]
    return multi, p("coverage", 1.0), missing


_WAIT = re.compile(r"^\s*(?:then\s+)?(?:wait|pause|hold(?:\s+(?:it|still|there|the\s+\w+))?|"
                   r"stay|keep\s+\w+)\b[^.]*?\b(\d+(?:\.\d+)?)\s*(?:s\b|secs?\b|seconds?\b|"
                   r"frames?\b)", re.IGNORECASE)


def _fold_waits(steps):
    """'Wait for 5 seconds' isn't an action: fold it into the step before it as timing
    ('…, then hold for 5 seconds'), or into the next one if it comes first."""
    out, pending = [], ""
    for st_ in steps:
        m = _WAIT.match(st_)
        if m and len(st_) < 80:
            what = st_.strip().rstrip(".")
            what = what[:1].lower() + what[1:]
            if out:
                out[-1] = out[-1].rstrip(".") + f", then {what}"
            else:
                pending = pending or f"{what[:1].upper() + what[1:]} first, then "
            continue
        out.append(pending + st_[:1].lower() + st_[1:] if pending else st_)
        pending = ""
    return out or steps


_STEPS_SCHEMA = {"type": "object", "properties": {"steps": {
    "type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 12}},
    "required": ["steps"]}


def _decompose_user(scene, prompt):
    return (f"Scene: {json.dumps(_llm_scene(scene))}{_dossier_text(scene, prompt)}"
            f"\n\nRequest: {prompt}")


def _fill_user(tname, tdef, llm_params, scene, earlier, prompt, instr):
    return (f"Tool: {tname} — {tdef['description']}\nArguments:\n" +
            "\n".join(_param_doc(k, s) for k, s in llm_params.items()) +
            f"\n\nScene: {json.dumps(_llm_scene(scene))}"
            f"{_dossier_text(scene, instr, 2)}\nEarlier steps in this plan:\n" +
            ("\n".join(earlier) or "(none)") +
            f"\n\nFull request: {prompt}\nThis step: {instr}")


def _fill_schema(llm_params):
    return {"type": "object", "properties": {k: _schema_for(s) for k, s in llm_params.items()},
            "required": list(llm_params)}


def build_plan(cfg, prompt, scene, report):
    usage = {"jev_calls": 0, "jev_tokens": 0, "llm_calls": 0, "llm_cost": 0.0}
    t0 = time.time()

    look, look_note = _planner_look(cfg, scene, prompt, report)
    report("Planner: splitting request into steps…")
    dec = llm_json(cfg, DECOMPOSE_SYSTEM + _capabilities_text(),
                   _decompose_user(scene, prompt) + look_note, _STEPS_SCHEMA, usage,
                   images=look or None, hard=True)
    steps = [str(s).strip() for s in (dec.get("steps") or []) if str(s).strip()][:12]
    if not steps:
        raise ServiceError("The planner returned no steps — try rephrasing.")

    # Jev checks the split: combined actions, and each part of the request left out.
    parts = request_parts(prompt)
    report("Jev: checking the steps…")
    multi, covered, missing = check_steps(cfg, prompt, steps, usage, parts)
    usage["checks"] = (f"combined: {[i + 1 for i in multi] or 'none'}, coverage {covered:.0%}"
                       + (f", missing: {missing}" if missing else ""))
    if multi or covered < 0.5 or missing:
        problems = []
        if multi:
            problems.append("These steps combine several actions and must each be split into "
                            "one action per step: " + "; ".join(f"step {i + 1} ('{steps[i]}')"
                                                                for i in multi))
        if missing:
            problems.append("No step does these parts of the request; add a step for each: " +
                            "; ".join(f"'{m}'" for m in missing))
        elif covered < 0.5:
            problems.append("The steps leave out part of the request. Add steps for everything "
                            "the request asks for.")
        report("Planner: fixing the steps…")
        dec = llm_json(cfg, DECOMPOSE_SYSTEM + _capabilities_text(),
                       _decompose_user(scene, prompt) + look_note + "\n\nYour previous steps:\n" +
                       "\n".join(f"{i + 1}. {x}" for i, x in enumerate(steps)) +
                       "\n\nProblems to fix:\n- " + "\n- ".join(problems), _STEPS_SCHEMA,
                       usage, images=look or None, hard=True)
        fixed = [str(x).strip() for x in (dec.get("steps") or []) if str(x).strip()][:12]
        if fixed:
            steps = fixed
            usage["checks"] += " -> replanned"
            if missing:
                report("Jev: checking the new steps…")
                _, _, missing = check_steps(cfg, prompt, steps, usage, missing)

    steps = _fold_waits(steps)

    # Still missing after the retry: add the user's own words as the step. Jev routes it
    # like any other step, and earlier steps tell the planner what 'it' refers to.
    added = {}
    for m in missing[:max(0, 12 - len(steps))]:
        added[len(steps)] = m
        steps.append(m[:1].upper() + m[1:])
    if added:
        usage["checks"] += f" -> added {len(added)} left-out part(s)"

    plan = route_steps(cfg, prompt, steps, scene, report, usage)
    for i, m in added.items():
        note = f"Added by V12: the planner left out '{m}' from your request"
        plan[i]["reason"] = note + ("; " + plan[i]["reason"] if plan[i]["reason"] else "")
        if plan[i]["status"] == "ready":
            plan[i]["status"] = "confirm"
    usage["seconds"] = round(time.time() - t0, 1)
    return {"plan": plan, "usage": usage}


_COLOR_WORDS = re.compile(
    r"\b(red|pink|rose|purple|violet|lilac|magenta|blue|navy|cyan|teal|turquoise|green|"
    r"emerald|lime|yellow|amber|gold(en)?|orange|brown|bronze|copper|black|white|grey|gray|"
    r"silver|beige|cream|smoky|smoked|tinted|tint|colou?red|frosted|"
    r"rojo|roja|rosa|rosado|morado|violeta|azul|celeste|verde|amarillo|ámbar|ambar|dorado|"
    r"naranja|marr[oó]n|caf[eé]|negro|negra|blanco|blanca|gris|plateado)\b", re.IGNORECASE)


def _guard_invented_tint(prompt, args, notes):
    """Glass takes its colour as a tint. If the user named no colour at all, a tint the
    planner filled in is invented (a 'perfume bottle' tempts it towards pink): make it clear."""
    if args.get("finish") == "glass" and isinstance(args.get("color"), list) and \
            not _COLOR_WORDS.search(prompt or ""):
        if any(abs(c - 1.0) > 0.03 for c in args["color"][:3]):
            notes.append("clear glass: your request names no tint, so the planner's "
                         f"{_color_name(args['color'])} tint was dropped")
        args["color"] = [1.0, 1.0, 1.0]


def _resolve_parts(cfg, prompt, instr, tdef, args, scene, usage, step, report, i):
    """Part words ('the bottle cap', 'the legs') -> real regions of the model, decided by Jev
    now, from colour-coded pictures of the candidates, so the plan shows what will change.
    Objects made earlier in this plan are resolved when the step runs instead."""
    notes = []
    for k, spec in tdef["params"].items():
        words = (args.get(k) or "").strip() if spec.get("part_of") else ""
        if not words:
            continue
        ref = (args.get(spec["part_of"]) or "").strip().lower()
        top = scene.get("_top_of", {}).get(ref, ref)
        entry = scene.get("_parts", {}).get(top)
        if not entry:
            if ref in scene.get("_top_of", {}):
                notes.append(f"'{args.get(spec['part_of'])}' is a single piece, so '{words}' "
                             "means all of it")
            else:
                notes.append(f"which part is '{words}' will be decided when it runs")
            continue
        cands = entry["cands"]
        if _all_members(cands) and not MEMBER_HINT.search(words):
            notes.append(f"'{entry['name']}' is {len(cands)} matching parts and '{words}' "
                         "doesn't single one out, so it means all of them")
            continue
        report(f"Rendering the parts of '{entry['name']}' for Jev (step {i + 1})…")
        cache = scene.setdefault("_marks", {})
        views = _marks_for(cfg, entry["name"], cands, cache)
        report(f"Jev: which part is '{words}' (step {i + 1})…")
        subs = scene.setdefault("_subparts", {})
        top_name = entry["name"]

        def sub(rid):
            if (top_name, rid) not in subs:
                def make():
                    t = bpy.data.objects.get(top_name)
                    return _part_candidates(t, rid) if t is not None else []
                subs[(top_name, rid)] = _call_on_main(make)
            return subs[(top_name, rid)]
        usage["_part_maybe"] = []
        try:
            ids, conf, top3, how, unsure, trail = resolve_part_deep(
                cfg, prompt, instr, words, cands, usage, views, sub,
                lambda cs, rid: _marks_for(cfg, top_name, cs, cache, only=rid), report)
        finally:
            maybe = usage.pop("_part_maybe", [])
        args["region"] = _region_string(ids)
        picked = trail[-1][1] if trail else [c for c in cands if set(c["ids"]) & set(ids)]
        desc = "; ".join(f"{c['color']}: {c['desc'].split('; currently')[0]}"
                         if how == "pictures" else c["desc"].split("; currently")[0]
                         for c in picked) or "the whole object"
        if trail:
            desc += " — " + ", then ".join(
                (f"singled out from {len(t[0]['ids'])} matching parts" if t[0].get("members")
                 else "found inside " + t[0]["desc"].split(" (")[0]) for t in trail)
        step["route"].append(f"part '{words}' ({how}): {args['region'] or 'whole'} {conf:.0%}"
                             f"  [{_fmt_top(top3)}]")
        notes.append(f"'{words}' = {desc} (Jev {conf:.0%}, from {how})")
        if conf < cfg["auto"] or unsure:
            also = "; ".join(
                (f"{c['color']}: " if how == "pictures" else "") +
                c["desc"].split("; currently")[0].split("; each ")[0].split(" (")[0]
                + f" (Jev {p:.0%})" for c, p in maybe[:2])
            notes.append(f"Jev unsure which part is '{words}'"
                         + (f" — it may also mean {also}; if so, name it in the request"
                            if also else ""))
    return notes


def route_steps(cfg, prompt, steps, scene, report, usage):
    """Route each step to a tool, fill its arguments, and gate it. `prompt` is always the
    user's own request, so safety checks (e.g. 'did they ask to delete?') use their words."""
    known = {n.lower() for n in scene.get("_all_names") or
             [o["name"] for o in scene["objects"]]}
    blocked_makers = {}  # name -> step number of a blocked step that would have created it
    plan = []
    for i, instr in enumerate(steps):
        step = {"instruction": instr, "tool": "", "args": {}, "status": "blocked",
                "reason": "", "confidence": 0.0, "route": []}
        plan.append(step)
        try:
            excluded, prior_route = [], []
            while True:
                report(f"Jev: routing step {i + 1}/{len(steps)}…")
                tname, conf, route = jev_route(cfg, prompt, instr, scene, usage, excluded)
                route = prior_route + route
                tdef = TOOLS[tname]
                step.update(tool=tname, confidence=conf, route=route)
                if excluded:
                    conf = min(conf, cfg["auto"] - 0.01)
                    step["confidence"] = conf
                notes = []
                back = next((ln for ln in route if ln.startswith("re-routed after: ")), None)
                if back:
                    notes.append(f"Jev's first choice ({back[17:]}) had no tool for this step, so "
                                 "it was routed again — check it")

                # Numeric / name arguments: local model, constrained by a JSON schema
                llm_params = {k: s for k, s in tdef["params"].items()
                              if s["kind"] not in ("choice", "internal")}
                raw = {}
                if llm_params:
                    report(f"Planner: arguments for step {i + 1}…")
                    earlier = [f"{j + 1}. {p['instruction']} -> {p['tool'] or 'blocked'} "
                               f"{json.dumps(p['args'])}" for j, p in enumerate(plan[:-1])]
                    user = _fill_user(tname, tdef, llm_params, scene, earlier, prompt, instr)
                    raw = llm_json(cfg, FILL_SYSTEM, user, _fill_schema(llm_params), usage,
                                   hard=any(s["kind"] == "parts" for s in llm_params.values()))

                # Discrete options: Jev, all in one batched request
                choice_params = {k: s for k, s in tdef["params"].items()
                                 if s["kind"] == "choice" and
                                 (s.get("when") is None or s["when"].search(instr))}
                if choice_params:
                    report(f"Jev: options for step {i + 1}…")
                    qs = {k: {"type": "choice", "instructions":
                              f"Decide for THIS step only ({s['desc']}). The other steps of the "
                              "plan already do the rest of the request, so pick what this step's "
                              "own words ask for.", "criteria": s["options"]}
                          for k, s in choice_params.items()}
                    others = [f"{j + 1}. {x}" for j, x in enumerate(steps) if j != i]
                    jstate = {"user_request": prompt, "this_step": instr}
                    if others:
                        jstate["other_steps_in_plan"] = others
                    answers = jev_ask(cfg, jstate, qs, usage)
                    for k, s in choice_params.items():
                        ch, c, top = _choice_result(answers.get(k, {}))
                        if ch in s["options"] and c >= cfg["reject"]:
                            raw[k] = ch
                            step["route"].append(f"{k}: {ch} {c:.0%}")
                            if c < cfg["auto"]:
                                notes.append(f"Jev unsure about {k} ({_fmt_top(top)})")
                        elif top and top[0][0] in s["options"]:
                            raw[k] = top[0][0]  # Jev's best guess beats a blind default
                            step["route"].append(f"{k}: {top[0][0]} {top[0][1]:.0%} (best guess)")
                            notes.append(f"Jev unsure about {k}; took its best guess "
                                         f"'{top[0][0]}' ({_fmt_top(top)})")
                        else:
                            raw[k] = s["default"]
                            notes.append(f"Jev unsure about {k}; using '{s['default']}'")

                args, cnotes = coerce_args(tdef, raw)
                _guard_invented_tint(prompt, args, cnotes)
                step["args"] = args
                if tdef.get("prepare"):  # e.g. search the model libraries; Jev picks the model
                    try:
                        args, pnotes = tdef["prepare"](cfg, prompt, instr, args, usage, report)
                    except _NoFit as e:  # this tool can't do the step after all: route again
                        if len(excluded) >= 2:
                            raise StepBlocked(f"No tool fits this step ({tname}: {e})")
                        excluded.append(tname)
                        prior_route = route + [f"  ↳ {tname} turned it down ({e}); "
                                               "routing again"]
                        continue
                    cnotes += pnotes
                cnotes += _resolve_parts(cfg, prompt, instr, tdef, args, scene, usage, step,
                                         report, i)
                notes += cnotes
                step["args"] = args
                break

            # Object references must exist now or be created earlier in this plan
            for k, s in tdef["params"].items():
                ref = args.get(k, "") if s["kind"] == "object" else None
                if ref and ref not in ("@last", "@active") and ref.lower() not in known:
                    if ref.lower() in blocked_makers:
                        notes.append(f"waits for step {blocked_makers[ref.lower()]}, which makes "
                                     f"'{ref}' but is blocked")
                    else:
                        notes.append(f"'{ref}' isn't in the scene")
            if tdef["creates"] and args.get("name"):
                known.add(args["name"].lower())

            # Destructive steps: Jev checks the user actually asked for it
            if tdef["destructive"]:
                report(f"Jev: checking destructive step {i + 1}…")
                ans = jev_ask(cfg, {"user_request": prompt},
                              {"asked": {"type": "noul", "instructions":
                                         f"Does the user's request explicitly ask to "
                                         f"{tdef['destructive']}?"}}, usage)
                p = float(ans.get("asked", {}).get("noul", 0.0))
                step["route"].append(f"explicitly requested: {p:.0%}")
                if p < 0.8:
                    raise StepBlocked(f"Destructive, and the request didn't clearly ask to "
                                      f"{tdef['destructive']} (Jev {p:.0%})")
                notes.append("Destructive — needs your approval")

            if tdef["confirm"]:
                notes.append(tdef["confirm"])
            needs_ok = (conf < cfg["auto"] or tdef["destructive"] or tdef["confirm"]
                        or any("isn't in the scene" in n or "unsure" in n or "waits for" in n
                               for n in notes))
            if conf < cfg["auto"]:
                notes.insert(0, f"Routing confidence {conf:.0%}")
            step["status"] = "confirm" if needs_ok else "ready"
            step["reason"] = "; ".join(notes)
        except StepBlocked as e:
            step["status"], step["reason"] = "blocked", str(e)
            if e.step_args is not None:
                step["args"] = e.step_args
            made = step["args"].get("name") if isinstance(step["args"], dict) else None
            if step["tool"] and TOOLS[step["tool"]]["creates"] and made:
                blocked_makers[made.lower()] = i + 1
    return plan
