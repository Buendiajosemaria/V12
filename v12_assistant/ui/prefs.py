"""The preferences panel (V12Preferences): every setting, its default and how it
is drawn. Other files read the values through core/config.py.
"""

import textwrap

import bpy

from ..core.config import ADDON_ID, PLANNER_PRESETS, resolve_jev
from ..services.llm import OLLAMA_CTX_MAX


class V12Preferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    planner: bpy.props.EnumProperty(
        name="Planner runs on",
        items=[("OLLAMA", "This computer (Ollama)", "Free, private, limited by your GPU"),
               ("OPENROUTER", "OpenRouter (cloud)", "Stronger models for fractions of a cent "
                                                    "per request, using your OpenRouter key")],
        default="OLLAMA")
    planner_or_preset: bpy.props.EnumProperty(
        name="Cloud model",
        items=[(k, v[1], v[2]) for k, v in PLANNER_PRESETS.items()],
        default="SONNET",
        description="Which model plans on OpenRouter. Test connections shows its live price "
                    "and checks it can see images")
    planner_or_model: bpy.props.StringProperty(
        name="Model id", default="",
        description="Any OpenRouter model id, e.g. 'anthropic/claude-sonnet-5.5'. It must "
                    "support structured outputs (Test connections checks this)")
    planner_effort: bpy.props.EnumProperty(
        name="Thinking",
        items=[("OFF", "Off", "Answer directly: fastest and cheapest, weakest on multi-part "
                              "requests"),
               ("LOW", "Low", "A short think before each answer. Good default: catches most "
                              "left-out and merged steps for little extra cost"),
               ("MEDIUM", "Medium", "Longer thinking: better on long requests and fix plans; "
                                    "slower, about twice the cost"),
               ("HIGH", "High", "Most thorough; slowest and most expensive")],
        default="LOW",
        description="How much the cloud planner thinks before answering. Thinking is billed as "
                    "output tokens")
    planner_or_key: bpy.props.StringProperty(
        name="OpenRouter key (optional)", subtype='PASSWORD', default="",
        description="Leave empty to reuse the Jev key when it is an OpenRouter key (sk-or-...)")

    ollama_url: bpy.props.StringProperty(name="Ollama URL", default="http://127.0.0.1:11434")
    ollama_model: bpy.props.StringProperty(
        name="Local model", default="qwen3.8:27b",
        description="Exact Ollama model name, as shown by 'ollama list'. The default, "
                    "qwen3.8:27b (an 18 GB download), is the strongest local planner and needs "
                    "about 22 GB of graphics memory; Test connections says whether it fits and "
                    "names a smaller model if it doesn't")
    keep_alive: bpy.props.StringProperty(
        name="Keep model loaded for", default="5m",
        description="How long Ollama keeps the model in GPU memory after a request "
                    "(e.g. 30s, 5m, 0). Lower = VRAM freed sooner for Cycles")
    no_think: bpy.props.BoolProperty(
        name="Skip model 'thinking' (faster)", default=True,
        description="Ask thinking models to answer directly. The model's job here is small")
    local_think: bpy.props.EnumProperty(
        name="Thinking",
        items=[("OFF", "Off", "Answer straight away: fastest, weakest on multi-part requests"),
               ("HARD", "Planning and fixes", "Think before splitting the request into steps, "
                "planning fixes and building objects from parts; answer the small calls "
                "(arguments, checks) straight away. Free locally: it only costs time"),
               ("ALL", "Every call", "Think before every answer: most careful, slowest")],
        default="HARD",
        description="Whether the local model thinks before answering. Models that can't think "
                    "ignore this. The Planner benchmark shows what it buys on your GPU")
    ollama_ctx: bpy.props.IntProperty(
        name="Context window (tokens)", default=16384, min=4096, max=OLLAMA_CTX_MAX,
        description="How much text the local model reads at once. Ollama's default (often "
                    "4096) is too small for V12's prompts: Ollama then silently cuts off the "
                    "instructions. 16384 suits most 8-12 GB GPUs; lower it if the model gets "
                    "slow or runs out of memory, raise it for very large scenes")
    llm_timeout: bpy.props.IntProperty(
        name="Planner timeout (s)", default=180, min=10, max=1800,
        description="How long the planner may go without producing anything before V12 gives "
                    "up. With 'Stream answers' on, a slow model that is still writing or "
                    "thinking never times out; only a stalled one does")
    ollama_stream: bpy.props.BoolProperty(
        name="Stream answers", default=True,
        description="Read the local model's answer as it is written: slow models no longer "
                    "time out mid-answer, the status line shows the model thinking, and the "
                    "thinking limit works. Turn off only if your Ollama sits behind a proxy "
                    "that can't stream")
    think_limit: bpy.props.IntProperty(
        name="Thinking limit (s)", default=120, min=0, max=3600,
        description="If the local model is still thinking after this long, stop it and ask for "
                    "the answer directly. Keeps slow models from thinking for minutes. 0 = no "
                    "limit. Needs 'Stream answers'")
    jev_provider: bpy.props.EnumProperty(
        name="Jev provider",
        items=[("AUTO", "Auto (from key)", "OpenRouter if the key starts with 'sk-or-', "
                                           "otherwise TypeSafe"),
               ("OPENROUTER", "OpenRouter", "openrouter.ai — uses an OpenRouter key"),
               ("TYPESAFE", "TypeSafe", "api.typesafe.ai — uses a TypeSafe key")],
        default="AUTO")
    jev_api_key: bpy.props.StringProperty(
        name="Jev API key", subtype='PASSWORD', default="",
        description="Your OpenRouter key (sk-or-...) or TypeSafe key. Stored in Blender's "
                    "preferences. Leave empty to use OPENROUTER_API_KEY / TYPESAFE_API_KEY")
    jev_model_override: bpy.props.StringProperty(
        name="Model (optional)", default="",
        description="Leave empty for the provider default. OpenRouter: typesafe/jev-1.14 or "
                    "~typesafe/jev-latest. TypeSafe: jev-latest or a pinned version")
    jev_url_override: bpy.props.StringProperty(
        name="Endpoint (optional)", default="",
        description="Leave empty for the provider default")
    verify_after_run: bpy.props.BoolProperty(
        name="Check the result after each run", default=True,
        description="Render a few views, let Jev answer yes/no checks about them, and plan "
                    "fixes for what fails")
    auto_fix: bpy.props.BoolProperty(
        name="Fix automatically", default=False,
        description="Plan AND run fixes for failed checks without asking. Off: failed checks "
                    "are reported, you choose which to fix, and fix plans wait for Run")
    max_fix_rounds: bpy.props.IntProperty(
        name="Automatic fix rounds", default=2, min=0, max=3,
        description="With 'Fix automatically' on: how many fix rounds may run in a row")
    view_res: bpy.props.IntProperty(
        name="View size (px)", default=768, min=320, max=1568,
        description="Size of each checked view. Jev accepts 280-1568 px per side")
    max_views: bpy.props.IntProperty(
        name="Views", default=4, min=1, max=4,
        description="How many views are rendered and sent per check")
    vision_planner: bpy.props.BoolProperty(
        name="Planner sees the views too", default=True,
        description="Also send the views to the planner when it plans fixes (needs a vision "
                    "model; it falls back to text automatically)")
    use_polyhaven: bpy.props.BoolProperty(
        name="Search Poly Haven", default=True,
        description="Free CC0 models, no account needed (mostly props, furniture, plants)")
    part_views: bpy.props.BoolProperty(
        name="Show Jev the parts", default=True,
        description="When a step names a part ('the cap', 'the legs'), render the model with "
                    "each candidate part in its own colour and let Jev look at it. Off: Jev "
                    "decides from the text descriptions only (faster, cheaper)")
    texture_res: bpy.props.EnumProperty(
        name="Texture resolution", default="2k",
        items=[("1k", "1K", "Fast downloads (~2-5 MB a texture); fine for small or distant "
                            "objects"),
               ("2k", "2K", "Good detail for most close-ups (~5-15 MB a texture)"),
               ("4k", "4K", "Very detailed, large downloads (~20-60 MB a texture)")],
        description="Size of the library textures V12 downloads (Poly Haven)")
    use_icosa: bpy.props.BoolProperty(
        name="Search Icosa Gallery", default=True,
        description="No account needed. The open-source home of the old Google Poly library: "
                    "thousands of low-poly Blocks models (vehicles, animals, props) under "
                    "CC0 / CC BY")
    icosa_paintings: bpy.props.BoolProperty(
        name="Include Open Brush paintings", default=False,
        description="Icosa also hosts 3D paintings made of brush strokes. They aren't solid "
                    "meshes and their brush materials import poorly, so they're skipped unless "
                    "you turn this on")
    polypizza_key: bpy.props.StringProperty(
        name="Poly Pizza API key", subtype='PASSWORD', default="",
        description="Free: poly.pizza/settings/api (needs an account). ~10,000 low-poly models "
                    "under CC0 / CC BY, including Quaternius and Kenney vehicle packs")
    sketchfab_token: bpy.props.StringProperty(
        name="Sketchfab API token", subtype='PASSWORD', default="",
        description="Free: sketchfab.com > Settings > Password & API. Enables searching and "
                    "downloading Sketchfab's free models. Sketchfab is being wound down by Epic "
                    "in favour of Fab, so this source may stop working")
    allow_sa: bpy.props.BoolProperty(
        name="Allow share-alike (CC BY-SA)", default=True,
        description="Changes you make must be shared under the same license")
    allow_nc: bpy.props.BoolProperty(
        name="Allow non-commercial (CC BY-NC)", default=False,
        description="Only for non-commercial work, e.g. coursework. 'No derivatives' licenses "
                    "are always excluded, because rigging or editing a model changes it")
    max_download_mb: bpy.props.IntProperty(name="Max download (MB)", default=150, min=5,
                                           max=2000)
    max_faces: bpy.props.IntProperty(
        name="Max faces", default=300_000, min=1000, max=5_000_000,
        description="Skip heavier models; very dense models can make Blender slow")
    asset_cache_dir: bpy.props.StringProperty(
        name="Download folder", subtype='DIR_PATH', default="",
        description="Where downloaded models are kept and reused. Empty = Blender's user "
                    "data folder")
    keep_imported_cameras: bpy.props.BoolProperty(
        name="Keep cameras/lights that come with models", default=False)
    mark_as_asset: bpy.props.BoolProperty(
        name="Show imports in the Asset Browser", default=True,
        description="Mark each imported model's collection as an asset, with author and "
                    "license filled in")
    auto_threshold: bpy.props.FloatProperty(
        name="Auto-run above", default=0.90, min=0.5, max=1.0, subtype='FACTOR',
        description="Steps routed with at least this confidence run without asking")
    reject_threshold: bpy.props.FloatProperty(
        name="Block below", default=0.50, min=0.0, max=0.9, subtype='FACTOR',
        description="Steps routed below this confidence are blocked")
    autorun: bpy.props.BoolProperty(
        name="Run immediately when every step is confident", default=True)
    show_benchmarks: bpy.props.BoolProperty(
        name="Show benchmarks in the V12 panel",
        description="The Part, Planner, Routing and Settings benchmarks measure V12 itself. "
                    "They are for developing V12, not for regular use",
        default=False)

    def draw(self, context):
        col = self.layout.column()
        box = col.box()
        box.label(text="Planner — splits requests into steps, fills numbers", icon='CONSOLE')
        box.prop(self, "planner")
        if self.planner == "OPENROUTER":
            box.prop(self, "planner_or_preset")
            if self.planner_or_preset == "CUSTOM":
                box.prop(self, "planner_or_model")
            else:
                for j, ln in enumerate(textwrap.wrap(PLANNER_PRESETS[self.planner_or_preset][2],
                                                     90)):
                    box.label(text=ln, icon='INFO' if j == 0 else 'BLANK1')
            box.prop(self, "planner_effort", expand=True)
            for p in ("planner_or_key", "llm_timeout"):
                box.prop(self, p)
        else:
            for p in ("ollama_url", "ollama_model", "ollama_ctx", "keep_alive"):
                box.prop(self, p)
            box.prop(self, "local_think", expand=True)
            row = box.row()
            row.enabled = self.local_think != "OFF" and self.ollama_stream
            row.prop(self, "think_limit")
            box.prop(self, "ollama_stream")
            box.prop(self, "llm_timeout")
            box.label(text="Test connections names the strongest model your GPU fits; the "
                           "Planner benchmark compares models", icon='INFO')
        box = col.box()
        box.label(text="Jev — routes, picks options, gates", icon='CHECKMARK')
        for p in ("jev_provider", "jev_api_key", "jev_model_override", "jev_url_override"):
            box.prop(self, p)
        prov, url, model = resolve_jev(self.jev_provider, self.jev_api_key,
                                       self.jev_model_override, self.jev_url_override)
        box.label(text=f"Using {prov}: {model}", icon='INFO')
        box = col.box()
        box.label(text="Visual check — renders views, Jev judges, planner fixes",
                  icon='HIDE_OFF')
        box.prop(self, "verify_after_run")
        row = box.row()
        row.prop(self, "auto_fix")
        sub = row.row()
        sub.enabled = self.auto_fix
        sub.prop(self, "max_fix_rounds")
        box.prop(self, "max_views")
        row = box.row()
        row.prop(self, "view_res")
        row.prop(self, "vision_planner")
        box = col.box()
        box.label(text="Model libraries — free models, license-checked", icon='ASSET_MANAGER')
        row = box.row()
        row.prop(self, "use_polyhaven")
        row.prop(self, "texture_res")
        box.prop(self, "part_views")
        row.prop(self, "keep_imported_cameras")
        row = box.row()
        row.prop(self, "use_icosa")
        sub = row.row()
        sub.enabled = self.use_icosa
        sub.prop(self, "icosa_paintings")
        box.prop(self, "polypizza_key")
        box.prop(self, "sketchfab_token")
        row = box.row()
        row.prop(self, "allow_sa")
        row.prop(self, "allow_nc")
        row = box.row()
        row.prop(self, "max_download_mb")
        row.prop(self, "max_faces")
        box.prop(self, "asset_cache_dir")
        box.prop(self, "mark_as_asset")
        box = col.box()
        box.label(text="Gating", icon='LOCKED')
        row = box.row()
        row.prop(self, "auto_threshold")
        row.prop(self, "reject_threshold")
        box.prop(self, "autorun")
        box = col.box()
        box.label(text="Development", icon='EXPERIMENTAL')
        box.prop(self, "show_benchmarks")
