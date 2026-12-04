"""Test connections: Ollama and the planner model, the graphics card,
the model libraries and Jev, each reported in plain words.
"""

import base64

from ..core.errors import ServiceError
from ..services.llm import (
    _check_cloud_planner, _choice_result, _ConnFail, _gpu_memory, _http_json, _HTTPFail, jev_ask,
    _JEV_ROUTE_CACHE, _ladder_text, LOCAL_LADDER, ollama_json, _recommend_local, _tiny_png,
)
from ..services.libraries import (
    ICOSA_API, POLYHAVEN_API, POLYPIZZA_API, _sf_headers, SKETCHFAB_API,
)


def test_connections(cfg, report):
    lines = []
    if cfg.get("planner") == "OPENROUTER":
        _check_cloud_planner(cfg, report, lines)
        return _check_jev(cfg, report, lines)
    report("Checking Ollama…")
    try:
        ver = _http_json("GET", cfg["ollama_url"] + "/api/version", timeout=5).get("version", "?")
        tags = _http_json("GET", cfg["ollama_url"] + "/api/tags", timeout=5)
        names = [m.get("name", "") for m in tags.get("models", [])]
        want = cfg["ollama_model"]
        if want in names or f"{want}:latest" in names:
            sight, room, caps = "", "", []
            try:
                show = _http_json("POST", cfg["ollama_url"] + "/api/show", {"model": want},
                                  timeout=5)
                caps = show.get("capabilities") or []
                if caps:
                    sight = " and can see images" if "vision" in caps else \
                        " (text only: it won't see the views; Jev still will)"
                most = max([int(v) for k, v in (show.get("model_info") or {}).items()
                            if k.endswith(".context_length") and str(v).isdigit()] or [0])
                ctx = int(cfg.get("ollama_ctx") or 16384)
                if most and ctx > most:
                    lines.append(("ERROR", f"Context window is set to {ctx:,} tokens, but "
                                           f"'{want}' only supports {most:,}; lower it in the "
                                           "preferences"))
                else:
                    room = f"; context window {ctx:,} tokens" + \
                        (f" (model supports up to {most:,})" if most else "")
            except (_ConnFail, _HTTPFail, ValueError, TypeError):
                pass
            lines.append(("OK", f"Ollama {ver}: model '{want}' is installed{sight}{room}"))
            _check_local_planner(cfg, report, lines, caps)
        else:
            have = ", ".join(names) or "none"
            lines.append(("ERROR", f"Ollama {ver} is running, but '{want}' isn't downloaded "
                                   f"(you have: {have}). In PowerShell: ollama pull {want}"))
        _suggest_local_model(cfg, lines, names)
    except (_ConnFail, _HTTPFail) as e:
        lines.append(("ERROR", f"Can't reach Ollama at {cfg['ollama_url']} ({e}). "
                               "Start Ollama from the Start menu."))
    return _check_jev(cfg, report, lines)


def _ollama_fit(cfg, model):
    """(GB the loaded model takes, share of it in graphics memory) from Ollama's /api/ps."""
    try:
        ps = _http_json("GET", cfg["ollama_url"] + "/api/ps", timeout=5) or {}
    except (_ConnFail, _HTTPFail, ValueError):
        return None
    for m in ps.get("models") or []:
        if model in (m.get("name"), m.get("model")) or \
                f"{model}:latest" in (m.get("name"), m.get("model")):
            size = float(m.get("size") or 0)
            if size > 0:
                return size / 2 ** 30, min(1.0, float(m.get("size_vram") or 0) / size)
    return None


def _check_local_planner(cfg, report, lines, caps):
    """Load the local model once with a real (tiny) planner call: does it answer in JSON, see
    a picture, think, and fit on the GPU — and how fast is it here."""
    want = cfg["ollama_model"]
    report(f"Loading {want} for a test answer (the first load can take a minute)…")
    u = {"llm_calls": 0}
    try:
        if "vision" in caps and cfg.get("vision_planner", True):
            r = ollama_json(cfg, "You look at pictures and answer in JSON.",
                            "What colour fills this picture?",
                            {"type": "object", "properties": {"colour": {
                                "type": "string", "enum": ["red", "green", "blue", "other"]}},
                             "required": ["colour"]},
                            images=[base64.b64encode(_tiny_png((220, 30, 30))).decode("ascii")],
                            usage=u)
            seen = ("saw the test picture correctly" if str(r.get("colour")).lower() == "red"
                    else f"misread the test picture ({r.get('colour')})")
        else:
            r = ollama_json(cfg, "Reply with JSON.", "Is a cube a 3D shape?",
                            {"type": "object", "properties": {"answer": {"type": "boolean"}},
                             "required": ["answer"]}, usage=u)
            seen = f"answered {r.get('answer')}"
    except ServiceError as e:
        lines.append(("ERROR", str(e)))
        return
    bits = [seen]
    if u.get("llm_gen_s"):
        bits.append(f"{u['llm_out_tokens'] / u['llm_gen_s']:.0f} tokens/s")
    if u.get("llm_load_s", 0) > 1:
        bits.append(f"loaded in {u['llm_load_s']:.0f} s")
    if "thinking" in caps:
        bits.append({"OFF": "thinking off", "HARD": "thinks on planning and fixes",
                     "ALL": "thinks on every call"}[cfg.get("local_think", "HARD")])
    elif caps:
        bits.append("can't think (the Thinking setting has no effect)")
    fit = _ollama_fit(cfg, want)
    ok = True
    if fit:
        gb, share = fit
        if share >= 0.99:
            bits.append(f"runs fully on the GPU ({gb:.1f} GB with its context)")
        else:
            ok = share >= 0.9
            bits.append(f"only {share:.0%} of its {gb:.1f} GB fits on the GPU; the rest runs on "
                        "the CPU, so plans will be slow. Lower the context window or pick a "
                        "smaller model")
    lines.append(("OK" if ok else "ERROR", f"Planner {want}: " + "; ".join(bits)))


def _suggest_local_model(cfg, lines, installed):
    want = cfg["ollama_model"]
    have = {n.split(":latest")[0] for n in installed} | set(installed)
    gpu = _gpu_memory()
    if not gpu:
        lines.append(("INFO", "Couldn't read your GPU's memory (needs an NVIDIA card or a Mac). "
                              "Strongest local planner by graphics memory: " + _ladder_text()))
        return
    rec = _recommend_local(gpu["gb"])
    head = f"GPU: {gpu['name']}, {gpu['gb']:.0f} GB usable. "
    rank = {m["tag"]: i for i, m in enumerate(LOCAL_LADDER)}
    if want == rec["tag"]:
        lines.append(("INFO", head + f"'{want}' is the strongest planner in V12's list that "
                                     "fits."))
        return
    if rank.get(want, 99) < rank[rec["tag"]]:
        need = LOCAL_LADDER[rank[want]]["need"]
        lines.append(("INFO", head + f"'{want}' wants about {need:g} GB, more than this card "
                                     f"comfortably holds. If the planner line above says it isn't "
                                     f"fully on the GPU, {rec['tag']} fits."))
        return
    how = ("it's installed: compare it with your current model using the Planner benchmark, "
           "then set it as Local model" if rec["tag"] in have else
           f"get it in PowerShell with  ollama pull {rec['tag']}  then compare it with your "
           "current model using the Planner benchmark")
    lines.append(("INFO", head + f"Strongest planner that fits: {rec['tag']} "
                                 f"({rec['gb']:g} GB download; {rec['note']}) — {how}."))


def _check_libraries(cfg, report, lines):
    if cfg.get("use_polyhaven", True):
        report("Checking Poly Haven…")
        try:
            _http_json("GET", POLYHAVEN_API + "/types", timeout=10)
            lines.append(("OK", "Poly Haven reachable: free CC0 models (mostly props, "
                                "furniture, plants)"))
        except (_HTTPFail, _ConnFail) as e:
            lines.append(("ERROR", f"Can't reach Poly Haven ({e})"))
    if cfg.get("use_icosa", True):
        report("Checking Icosa Gallery…")
        try:
            r = _http_json("GET", f"{ICOSA_API}/assets?keywords=car&format=GLTF2&pageSize=1",
                           timeout=10)
            lines.append(("OK", "Icosa Gallery reachable: free Google Poly / Blocks models "
                                "(CC0 / CC BY)" if "assets" in (r or {}) else
                                "Icosa Gallery answered, but not with search results"))
        except _HTTPFail as e:
            lines.append(("ERROR", f"Icosa Gallery error {e.code}"))
        except _ConnFail as e:
            lines.append(("ERROR", f"Can't reach Icosa Gallery ({e})"))
    if cfg.get("polypizza_key"):
        report("Checking Poly Pizza…")
        try:
            r = _http_json("GET", f"{POLYPIZZA_API}/search/car?limit=1",
                           headers={"X-Auth-Token": cfg["polypizza_key"]}, timeout=10)
            lines.append(("OK", "Poly Pizza key accepted: free low-poly models (CC0 / CC BY), "
                                "incl. Quaternius and Kenney vehicles" if "results" in r else
                                "Poly Pizza answered, but not with search results"))
        except _HTTPFail as e:
            lines.append(("ERROR", "Poly Pizza rejected the key" if e.code in (401, 403) else
                          f"Poly Pizza error {e.code}"))
        except _ConnFail as e:
            lines.append(("ERROR", f"Can't reach Poly Pizza ({e})"))
    else:
        lines.append(("INFO", "No Poly Pizza key: add a free one (poly.pizza/settings/api) for "
                              "~10,000 low-poly models, many vehicles"))
    if cfg.get("sketchfab_token"):
        report("Checking Sketchfab…")
        me, err = None, None
        for scheme in ("Token", "Bearer"):
            try:
                me = _http_json("GET", SKETCHFAB_API + "/me", headers=_sf_headers(cfg, scheme),
                                timeout=10)
                break
            except (_HTTPFail, _ConnFail) as e:
                err = e
        if me is not None:
            lines.append(("OK", f"Sketchfab: signed in as {me.get('username', '?')} "
                                "(models provided by Sketchfab)"))
        else:
            lines.append(("ERROR", f"Sketchfab token not accepted ({err})"))
    else:
        lines.append(("INFO", "No Sketchfab token: add a free one for the largest catalog of "
                              "realistic models"))


def _check_jev(cfg, report, lines):
    _check_libraries(cfg, report, lines)
    report("Checking Jev…")
    try:
        usage = {"jev_calls": 0, "jev_tokens": 0}
        ans = jev_ask(cfg, "Add a red cube to the scene.",
                      {"t": {"type": "choice", "instructions": "Which area?",
                             "criteria": {"modeling": None, "audio": None}}}, usage)
        ch, c, _ = _choice_result(ans.get("t", {}))
        route = _JEV_ROUTE_CACHE.get(cfg["jev_provider_name"], cfg["jev_url"])
        lines.append(("OK", f"Jev via {route.split('//')[1]} ({cfg['jev_model']}) "
                            f"answered '{ch}' at {c:.0%} ({usage['jev_tokens']} tokens)"))
    except ServiceError as e:
        lines.append(("ERROR", str(e)))
    return {"lines": lines}
