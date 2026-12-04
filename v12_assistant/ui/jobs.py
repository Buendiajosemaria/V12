"""Background jobs and what happens when each finishes.

_start_job runs work on a thread and checks on it with a Blender timer;
_on_plan_done loads a plan into the panel; _do_run runs it (downloading first if
needed); begin_visual_check and start_fix chain the check and fix rounds.
"""

import json
import os
import queue
import threading
import traceback

import bpy

from ..core.errors import ServiceError, ToolError
from ..core.logs import log
from ..core.threads import _drain_main_calls, _TLS
from ..core.blender import _override
from ..core.config import cfg_from_prefs
from ..core.registry import TOOLS
from ..services.libraries import asset_ready, download_assets
from ..executor import execute_plan
from ..planning.scene_view import scene_snapshot
from ..check import capture_views, fix_job, PASS_THRESHOLD, scene_facts, verify_job


_JOBS = {}  # id -> poll function; each background job polls its own queue


def _redraw():
    wm = bpy.context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def _start_job(target, args, on_done, on_error=None):
    """Run target(*args, report=...) on a thread; on_done(result) runs on the main thread and
    may start another job (the visual check chains plan -> run -> check -> fix)."""
    q = queue.Queue()

    def run():
        _TLS.note = lambda m: q.put(("note", m))  # live progress from a slow local model
        try:
            q.put(("done", target(*args, report=lambda m: q.put(("status", m)))))
        except ServiceError as e:
            q.put(("error", str(e)))
        except Exception as e:
            traceback.print_exc()
            q.put(("error", f"Unexpected error: {e}"))

    key = id(q)

    def poll():
        return _poll_queue(key, q, on_done, on_error)

    _JOBS[key] = poll
    bpy.context.window_manager.v12.busy = True
    threading.Thread(target=run, daemon=True).start()
    bpy.app.timers.register(poll, first_interval=0.1)


def _poll_queue(key, q, on_done, on_error=None):
    _drain_main_calls()  # renders the planner asked for (pictures of parts)
    ui = bpy.context.window_manager.v12
    finished = False
    while True:
        try:
            kind, payload = q.get_nowait()
        except queue.Empty:
            break
        if kind == "status":
            _JOB_STATUS[key] = payload
            ui.status = payload
        elif kind == "note":
            base = _JOB_STATUS.get(key, ui.status)
            _JOB_STATUS.setdefault(key, base)
            ui.status = f"{base}  [{payload}]" if payload else base
        elif kind == "error":
            ui.status = on_error(payload) if on_error else payload
            log(f"ERROR {payload}")
            finished = True
        elif kind == "done":
            finished = True
            _JOBS.pop(key, None)
            ui.busy = bool(_JOBS)  # clear before on_done, which may run or start a job
            try:
                on_done(payload)
            except Exception as e:
                traceback.print_exc()
                ui.status = f"Unexpected error: {e}"
    if finished:
        _JOBS.pop(key, None)
        _JOB_STATUS.pop(key, None)
        ui.busy = bool(_JOBS)
        _redraw()
        return None
    _redraw()
    return 0.1


_JOB_STATUS = {}  # job key -> its last status line, so live notes can be appended to it


def _poll_job():
    """Pump every running job once (used by tests; Blender's timers do this normally)."""
    for poll in list(_JOBS.values()):
        poll()
    return 0.1 if _JOBS else None


_APPLIED = []  # (tool, args) applied for the current request, across fix rounds


def _step_key(tool, args):
    a = {k: v for k, v in (args or {}).items() if k not in ("candidates",)}
    return tool, json.dumps(a, sort_keys=True)


def _on_plan_done(result):
    _APPLIED.clear()  # a new request
    _load_plan(result["plan"], result["usage"], "Plan")


def _usage_summary(u):
    cost = u.get("jev_cost", 0.0)
    return (f"{u['jev_calls']} Jev calls, {u['jev_tokens']:,} tokens (≈${cost:.5f}), "
            f"{u['llm_calls']} planner calls"
            + (f" (≈${u['llm_cost']:.4f}, {u['llm_model'].split('/')[-1]})"
               if u.get("llm_model") else
               f" (≈${u['llm_cost']:.4f})" if u.get("llm_cost") else
               f" (local, {u['llm_out_tokens'] / u['llm_gen_s']:.0f} tokens/s"
               + (f", thought on {u['llm_thought']}" if u.get("llm_thought") else "") + ")"
               if u.get("llm_gen_s") else " (local)")
            + (f" [planner fell back to: {', '.join(u['llm_fallbacks'])}]"
               if u.get("llm_fallbacks") else "")
            + (f", largest prompt {u['llm_prompt_max']:,} of {u['llm_ctx']:,} tokens"
               if u.get("llm_prompt_max") and u.get("llm_ctx") else "")
            + f", {u.get('seconds', 0)} s")


def _load_plan(plan, usage, label, autorun=None):
    ui = bpy.context.window_manager.v12
    cfg = cfg_from_prefs()
    ui.plan_label = label
    ui.steps.clear()
    for p in plan:
        item = ui.steps.add()
        item.instruction = p["instruction"]
        item.tool = p["tool"]
        item.args_json = json.dumps(p["args"])
        item.status = p["status"]
        item.reason = p["reason"]
        item.route = " | ".join(p["route"])
        item.confidence = p["confidence"]
        log(f"STEP {item.instruction!r} -> {item.tool or '-'} [{item.status}] "
            f"{item.args_json} :: {item.route} :: {item.reason}")
    if usage.get("checks"):
        log(f"CHECKS {usage['checks']}")
    summary = _usage_summary(usage)
    log(f"{label.upper()} {summary}")
    all_ready = len(ui.steps) > 0 and all(s.status == "ready" for s in ui.steps)
    if autorun is None:
        autorun = cfg["autorun"]
    if all_ready and autorun:
        ui.status = f"{label} ready ({summary}) — running it now, because Jev is confident " \
                    "about every step…"
        ui.auto_ran = True
        _run_from_timer()
    else:
        ui.auto_ran = False
        ui.status = f"{label}: review the steps, then press Run. Nothing changes until you do. " \
                    f"({summary})"


def _run_from_timer():
    try:
        with _override():
            bpy.ops.v12.run('EXEC_DEFAULT')
    except Exception:
        traceback.print_exc()
        _do_run(bpy.context.window_manager.v12)


def _do_run(ui):
    for i, s in enumerate(ui.steps):
        if s.status == "blocked":
            ui.status = f"Step {i + 1} is blocked — remove it (×) or rephrase the request."
            return False
        if s.status == "confirm" and not s.approved:
            ui.status = f"Step {i + 1} needs your approval — tick its checkbox, then Run."
            return False
    todo = [s for s in ui.steps if s.status not in ("done",)]
    if not todo:
        ui.status = ("Nothing to run: every step is already applied. Plans run by themselves "
                     "when Jev is confident about every step; untick 'Run immediately when "
                     "every step is confident' in the preferences to always review first.")
        return False
    cfg_dl = cfg_from_prefs()
    pending = []
    for s in todo:
        if TOOLS.get(s.tool, {}).get("downloads"):
            try:
                a = json.loads(json.loads(s.args_json).get("asset") or "{}")
            except ValueError:
                a = {}
            if a and not asset_ready(cfg_dl, a):
                pending.append(a)
    if pending:  # fetch first (background), then run the whole plan
        ui.status = f"Downloading {len(pending)} model(s) / texture(s)…"
        log("DOWNLOAD " + "; ".join(f"{a['title']} ({a['source_label']})" for a in pending))
        _start_job(download_assets, (cfg_dl, pending), _after_download,
                   on_error=lambda m: f"{m} Nothing in the scene was changed.")
        return True
    touched = []
    results = execute_plan([{"tool": s.tool, "args": json.loads(s.args_json)} for s in todo],
                           touched)
    for s, (status, msg) in zip(todo, results):
        s.status, s.result = status, msg
        log(f"RUN {s.tool}: {status} — {msg} | {s.args_json[:300]}")
        if status == "done":
            _APPLIED.append(_step_key(s.tool, json.loads(s.args_json or "{}")))
    failed = next((i for i, s in enumerate(ui.steps) if s.status == "failed"), None)
    if failed is None:
        how = " automatically (Jev was confident about every step)" if ui.auto_ran else ""
        ui.auto_ran = False
        ui.status = f"Done — {len(todo)} step(s) applied{how}. Ctrl+Z undoes the whole plan."
        cfg = cfg_from_prefs()
        if cfg["verify"] and todo:
            skip = _skip_check_reason([s.tool for s in todo])
            if skip:
                ui.status += f" (Visual check skipped: {skip}.)"
            else:
                begin_visual_check(ui, touched, ui.verify_round, cfg, after_run=True,
                                   pictures=not _settings_only(todo))
    else:
        ui.status = (f"Step {failed + 1} failed: {ui.steps[failed].result}. Earlier steps were "
                     "applied (Ctrl+Z to undo them).")
    _redraw()
    return True


def _after_download(result):
    ui = bpy.context.window_manager.v12
    for title, how in result["done"]:
        log(f"DOWNLOADED {title} ({how})")
    ui.status = "Download finished — running the plan…"
    _run_from_timer()


def _skip_check_reason(tools):
    if any(t in ("render", "export_gltf") for t in tools):
        return "the plan rendered or exported"
    try:
        if bpy.app.is_job_running('RENDER'):
            return "a render is running"
    except Exception:
        pass
    return ""


_SETTINGS_TOOLS = {"render_settings", "set_frame_range"}


def _settings_only(steps):
    """True when every step only changed scene-wide settings (render, output, colour, world),
    which no picture of the objects shows (0.21.1)."""
    for s in steps:
        if s.tool in _SETTINGS_TOOLS:
            continue
        if s.tool == "change_setting":
            try:
                owner = json.loads(s.args_json or "{}").get("owner", "")
            except ValueError:
                owner = ""
            if owner.startswith("|"):
                continue
        return False
    return bool(steps)


def begin_visual_check(ui, focus, round_no, cfg=None, keep_checks=None, after_run=False,
                       pictures=True):
    """Main thread: capture views + measurements, then judge/fix on a background job.
    pictures=False: a plan that only changed settings is judged from the settings as read
    back from Blender (they are in the facts), not from pictures that can't show them."""
    cfg = cfg or cfg_from_prefs()
    request = ui.last_request or ui.prompt.strip()
    if not request:
        ui.status = "Type the request to check against first."
        return False
    if keep_checks is None:
        keep_checks = round_no > 0
    ui.status = "Capturing views…"
    try:
        facts = scene_facts(focus)
        views = capture_views(focus, cfg) if pictures and cfg.get("max_views", 4) > 0 else []
    except ToolError as e:
        ui.status = f"Visual check skipped: {e}."
        return False
    except Exception as e:
        traceback.print_exc()
        ui.status = f"Couldn't capture views: {e}"
        return False
    ui.views_dir = os.path.dirname(views[0]["path"]) if views else ""
    log(f"VIEWS {len(views)}: " + "; ".join(f"{v['label']} {v['size'][0]}x{v['size'][1]}"
                                            for v in views))
    log("FACTS\n" + facts)
    checks = [c.question for c in ui.checks] if keep_checks else []
    light_views = [{"label": v["label"], "b64": v["b64"]} for v in views]
    _LAST_CAPTURE.update(request=request, facts=facts, views=light_views,
                         settings_only=not pictures)
    _start_job(verify_job, (cfg, request, checks, facts, light_views, round_no),
               _on_verify_done,
               on_error=lambda msg: ("Plan applied, but the visual check couldn't run: "
                                     if after_run else "The visual check couldn't run: ") + msg)
    return True


_LAST_CAPTURE = {}  # facts + views of the latest check, reused when the user asks for a fix


def _on_verify_done(result):
    ui = bpy.context.window_manager.v12
    cfg = cfg_from_prefs()
    try:
        prev_failed = set(json.loads(ui.failed_json or "[]"))
    except ValueError:
        prev_failed = set()
    ignored = {c.question for c in ui.checks if not c.passed and not c.use}
    ui.checks.clear()
    for q, p in result["checks"]:
        c = ui.checks.add()
        c.question, c.prob, c.passed = q, p, p >= PASS_THRESHOLD
        c.use = q not in ignored
        log(f"CHECK {'PASS' if c.passed else 'FAIL'} {p:.0%} {q}")
    for q, why in result.get("rejected", []):
        log(f"CHECK REJECTED {q} — {why}")
    failed = [q for q, p in result["checks"] if p < PASS_THRESHOLD and q not in ignored]
    n_ignored = sum(1 for q, p in result["checks"] if p < PASS_THRESHOLD and q in ignored)
    ui.failed_json = json.dumps(failed)
    n, k = len(result["checks"]), len(failed)
    u = result["usage"]
    cost = u.get("jev_cost", 0.0) + u.get("llm_cost", 0.0)
    mode = (" (judged from the settings as read back from Blender: pictures can't show them)"
            if _LAST_CAPTURE.get("settings_only") else
            " (judged from measurements only: Jev didn't accept the images)"
            if result["text_only"] else "")
    if any(q == "(fallback)" for q, _ in result.get("rejected", [])):
        mode += " (the planner's checks were unusable, so each part of your request was checked)"
    log(f"VERIFY round {result['round']}: {n - k}/{n} passed{mode} :: {_usage_summary(u)}")
    ign = f", {n_ignored} ignored" if n_ignored else ""
    if not failed:
        ui.status = f"Visual check passed: {n - n_ignored} of {n}{ign}{mode}. (≈${cost:.5f})"
        return
    if result["round"] > 0 and set(failed) == prev_failed:
        ui.status = (f"{k} of {n} checks still fail after the fix. Untick any you disagree with, "
                     "or press Plan fix to try again. Ctrl+Z undoes the fix.")
        return
    if cfg["auto_fix"] and result["round"] < cfg["max_fix_rounds"]:
        start_fix(ui, cfg)
        return
    ui.status = (f"{k} of {n} checks failed{ign}{mode}. Untick any check you think is wrong, "
                 "then press Plan fix. Nothing changes until you Run the fix.")


def start_fix(ui, cfg=None):
    """Plan fixes for the failed checks the user kept ticked (background job)."""
    cfg = cfg or cfg_from_prefs()
    failed = [(c.question, c.prob) for c in ui.checks if not c.passed and c.use]
    if not failed:
        ui.status = "No failed checks are ticked for fixing."
        return False
    if _LAST_CAPTURE.get("request") != (ui.last_request or ui.prompt.strip()):
        ui.status = "Press Check result first, so the fix is planned from the current scene."
        return False
    def used(s):
        try:
            a = {k: v for k, v in json.loads(s.args_json or "{}").items()
                 if k not in ("candidates", "asset", "region") and v not in ("", None)}
        except ValueError:
            a = {}
        return json.dumps(a)[:220]
    prev = [f"{s.instruction} -> {s.tool or 'no tool'} {used(s)} ({s.status})"
            for s in ui.steps]
    passed = [(c.question, c.prob) for c in ui.checks if c.passed]
    _start_job(fix_job, (cfg, _LAST_CAPTURE["request"], _LAST_CAPTURE["facts"],
                         _LAST_CAPTURE["views"], failed, prev, scene_snapshot(), passed),
               _on_fix_done)
    return True


def _on_fix_done(result):
    ui = bpy.context.window_manager.v12
    cfg = cfg_from_prefs()
    if not result["plan"]:
        ui.status = ("The planner found no fix with the available tools. The failed checks may "
                     "need a manual change, or may be wrong (untick them).")
        return
    ui.verify_round += 1
    for q, p in result["failed"]:
        log(f"FIXING {p:.0%} {q}")
    for step in result["plan"]:
        if step.get("tool") and _step_key(step["tool"], step.get("args")) in _APPLIED:
            step["status"] = "confirm" if step["status"] != "blocked" else "blocked"
            step["reason"] = ("Exactly repeats a step that already ran and still failed the "
                              "check, so it would likely change nothing — edit the request or "
                              "untick the check" + ("; " + step["reason"] if step["reason"]
                                                    else ""))
    _load_plan(result["plan"], result["usage"], f"Proposed fix {ui.verify_round}",
               autorun=cfg["auto_fix"] and cfg["autorun"])
