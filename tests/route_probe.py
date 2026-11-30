import bpy, sys, importlib.util
spec = importlib.util.spec_from_file_location("v12", sys.argv[1])
m = importlib.util.module_from_spec(spec); sys.modules["v12"] = m; spec.loader.exec_module(m)
def ans(choice, conf, probs): return {"q": {"choice": choice, "confidence": conf, "probabilities": probs}}
def fake(cfg, state, qs, usage):
    q = qs["q"]; ins = q["instructions"]; crit = q["criteria"]
    if "Which area of Blender" in ins:
        if "rendering" in crit: return ans("rendering", .8, {"rendering": .8, "adjust": .15, "unsupported": .05})
        return ans("adjust", .85, {"adjust": .85, "unsupported": .1})
    if "Within rendering" in ins:
        if "Already checked" in ins: return ans("unsupported", .7, {"unsupported": .7, "lighting": .2})
        return ans("settings", .9, {"settings": .9, "unsupported": .05})
    if "Within adjust" in ins: return ans("setting", .9, {"setting": .9, "unsupported": .05})
    if "Which tool performs" in ins:
        if "render_settings" in crit: return ans("render_settings", .45, {"render_settings": .56, "unsupported": .44})
        if "change_setting" in crit: return ans("change_setting", .92, {"change_setting": .92, "unsupported": .05})
    return ans("unsupported", .9, {"unsupported": .9})
m.jev_ask = fake
cfg = {"reject": 0.5, "auto": 0.9}
try:
    t, c, route = m.jev_route(cfg, "Adjust the scene settings...", "Enable GPU Compute as the Cycles render device", {"objects": []}, {})
    print("ROUTED:", t, f"{c:.2f}"); print("  " + "\n  ".join(route))
except m.StepBlocked as e:
    print("BLOCKED:", e)
