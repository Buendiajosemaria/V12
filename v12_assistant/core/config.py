"""The preferences as a plain dictionary (cfg_from_prefs), which every other
file reads instead of the preferences panel; the planner presets and the
Jev providers. The panel itself is ui/prefs.py.
"""

import os
import tempfile

import bpy

# The add-on's own module name ("v12_assistant", or the longer name Blender gives an
# extension). Preferences are stored under it.
ADDON_ID = __package__.rpartition(".")[0]


# Cloud planner presets: (OpenRouter model id, label, tooltip, $ per million tokens in / out).
# Prices are the list prices when this version was written; Test connections reads the live
# ones from OpenRouter, and every run logs what it actually cost.
PLANNER_PRESETS = {
    "SONNET": ("anthropic/claude-sonnet-5.5", "Claude Sonnet 5.5 (recommended)",
               "Strongest plans and fixes for the price; sees the check views. Roughly 5-10 US "
               "cents per request ($2 / $10 per million tokens)", 2.0, 10.0),
    "HAIKU": ("anthropic/claude-haiku-5.5", "Claude Haiku 5.5 (budget)",
              "Much stronger than a small local model, for well under a cent per request; sees "
              "the check views ($0.10 / $0.50 per million tokens)", 0.10, 0.50),
    "GEMINI_FLASH": ("google/gemini-3.8-flash", "Gemini 3.8 Flash",
                     "Fast, sees the check views. Roughly 2-4 cents per request ($0.75 / $3.75 "
                     "per million tokens)", 0.75, 3.75),
    "OPUS": ("anthropic/claude-opus-5.5", "Claude Opus 5.5 (maximum)",
             "Most careful planner, for hard multi-part requests. Roughly 10-20 cents per "
             "request ($4 / $20 per million tokens)", 4.0, 20.0),
    "CUSTOM": ("", "Other OpenRouter model…",
               "Type any OpenRouter model id below. It must support structured outputs; Test "
               "connections checks this", 0.0, 0.0),
}
DEFAULT_CLOUD_PLANNER = PLANNER_PRESETS["SONNET"][0]


class _Defaults:
    """Used when the script is run from the Text Editor instead of installed."""
    ollama_url = "http://127.0.0.1:11434"
    ollama_model = "qwen3.8:27b"
    keep_alive = "5m"
    no_think = True
    llm_timeout = 180
    ollama_ctx = 16384
    planner = "OLLAMA"
    planner_or_preset = "SONNET"
    planner_or_model = ""
    planner_effort = "LOW"
    local_think = "HARD"
    ollama_stream = False  # scripts and tests without preferences: plain one-shot calls
    think_limit = 120
    planner_or_key = ""
    jev_provider = "AUTO"
    jev_api_key = ""
    jev_model_override = ""
    jev_url_override = ""
    verify_after_run = True
    auto_fix = False
    max_fix_rounds = 2
    view_res = 768
    max_views = 4
    vision_planner = True
    use_polyhaven = True
    texture_res = "2k"
    part_views = True
    use_icosa = True
    icosa_paintings = False
    sketchfab_token = ""
    polypizza_key = ""
    allow_sa = True
    allow_nc = False
    max_download_mb = 150
    max_faces = 300_000
    asset_cache_dir = ""
    keep_imported_cameras = False
    mark_as_asset = True
    auto_threshold = 0.90
    reject_threshold = 0.50
    autorun = True
    show_benchmarks = False


def get_prefs():
    try:
        return bpy.context.preferences.addons[ADDON_ID].preferences
    except Exception:
        return _Defaults


JEV_PROVIDERS = {
    "OPENROUTER": ("OpenRouter", "https://openrouter.ai/api/alpha/decisions", "typesafe/jev-1.14",
                   "OPENROUTER_API_KEY"),
    "TYPESAFE": ("TypeSafe", "https://api.typesafe.ai/v1/systemone", "jev-latest",
                 "TYPESAFE_API_KEY"),
}


def resolve_jev(provider, key, model_override="", url_override=""):
    """Returns (provider name, endpoint, model). Same request format on both providers."""
    key = (key or "").strip()
    if provider == "AUTO":
        if not key:
            provider = "OPENROUTER" if os.environ.get("OPENROUTER_API_KEY") else "TYPESAFE"
        else:
            provider = "OPENROUTER" if key.startswith("sk-or-") else "TYPESAFE"
    name, url, model, _ = JEV_PROVIDERS[provider]
    return name, (url_override.strip() or url), (model_override.strip() or model)


def _asset_cache_dir(p):
    d = bpy.path.abspath(p.asset_cache_dir.strip()) if p.asset_cache_dir.strip() else ""
    if not d:
        try:
            d = bpy.utils.user_resource('DATAFILES', path="v12_asset_cache", create=True)
        except Exception:
            d = os.path.join(tempfile.gettempdir(), "v12_asset_cache")
    os.makedirs(d, exist_ok=True)
    return d


def _cloud_model(p):
    """The OpenRouter model id the preferences point at."""
    preset = getattr(p, "planner_or_preset", "SONNET")
    if preset == "CUSTOM" or preset not in PLANNER_PRESETS:
        return p.planner_or_model.strip() or DEFAULT_CLOUD_PLANNER
    return PLANNER_PRESETS[preset][0]


def cfg_from_prefs():
    p = get_prefs()
    key = p.jev_api_key.strip()
    if not key:
        key = (os.environ.get("OPENROUTER_API_KEY") or os.environ.get("TYPESAFE_API_KEY", "")).strip()
    prov, jurl, jmodel = resolve_jev(p.jev_provider, key, p.jev_model_override,
                                     p.jev_url_override)
    overridden = bool(p.jev_url_override.strip())
    planner_key = p.planner_or_key.strip() or (key if key.startswith("sk-or-") else "") or \
        os.environ.get("OPENROUTER_API_KEY", "").strip()
    return {
        "planner": p.planner, "planner_model": _cloud_model(p),
        "planner_effort": getattr(p, "planner_effort", "LOW"), "planner_key": planner_key,
        "local_think": getattr(p, "local_think", "HARD"),
        "ollama_stream": bool(getattr(p, "ollama_stream", False)),
        "think_limit": int(getattr(p, "think_limit", 120)),
        "ollama_url": p.ollama_url.rstrip("/"), "ollama_model": p.ollama_model.strip(),
        "keep_alive": p.keep_alive.strip() or "5m", "no_think": p.no_think,
        "llm_timeout": p.llm_timeout, "ollama_ctx": p.ollama_ctx,
        "jev_key": key, "jev_provider_name": prov, "jev_url": jurl, "jev_model": jmodel,
        "jev_url_overridden": overridden,
        "auto": p.auto_threshold, "reject": p.reject_threshold, "autorun": p.autorun,
        "use_polyhaven": p.use_polyhaven, "sketchfab_token": p.sketchfab_token.strip(),
        "texture_res": p.texture_res, "part_views": p.part_views,
        "polypizza_key": p.polypizza_key.strip(),
        "use_icosa": p.use_icosa, "icosa_paintings": p.icosa_paintings,
        "allow_sa": p.allow_sa, "allow_nc": p.allow_nc,
        "max_download_mb": p.max_download_mb, "max_faces": p.max_faces,
        "asset_cache": _asset_cache_dir(p), "keep_imported_cameras": p.keep_imported_cameras,
        "mark_as_asset": p.mark_as_asset,
        "verify": p.verify_after_run, "auto_fix": p.auto_fix,
        "max_fix_rounds": p.max_fix_rounds,
        "view_res": p.view_res, "max_views": p.max_views, "vision_planner": p.vision_planner,
    }
