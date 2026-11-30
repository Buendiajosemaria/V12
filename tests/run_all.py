"""Run every case through the rules, each in its own Blender process. -> results_<tag>.json"""
import json, subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cases as C
tag = sys.argv[1] if len(sys.argv) > 1 else "run"
mod = sys.argv[2] if len(sys.argv) > 2 else "v12_assistant"
only = sys.argv[3].split(",") if len(sys.argv) > 3 else None
# the Python that has Blender's bpy module installed (default: the one running this script)
BPY = os.environ.get("V12_BPY", sys.executable)
def one(c):
    p = subprocess.run([BPY, os.path.join(HERE, "rules_run.py"), c[0], mod],
                       capture_output=True, text=True, timeout=900, cwd=HERE)
    line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
    return json.loads(line[7:]) if line else {"case": c[0], "tool": c[1], "crash": f"rc={p.returncode}", "trace": (p.stderr or p.stdout)[-600:]}
todo = [c for c in C.CASES if not only or c[0] in only]
with ThreadPoolExecutor(6) as ex:
    out = list(ex.map(one, todo))
json.dump(out, open(os.path.join(HERE, f"results_{tag}.json"), "w"), indent=1)
RULES = ["real sizes", "stays local", "undo restores", "stays editable", "says when nothing happened", "same result", "goes the way asked"]
tot = {r: [0, 0, 0] for r in RULES}
for r in out:
    for k in RULES:
        v = r.get("rules", {}).get(k, {}).get("ok")
        tot[k][0 if v is True else 1 if v is False else 2] += 1
print(f"cases {len(out)}, crashed {sum(1 for r in out if r.get('crash'))}, refused in plain scene {sum(1 for r in out if r.get('refused'))}")
for k, (p, f, n) in tot.items():
    print(f"  {k:28s} pass {p:3d}  fail {f:3d}  n/a {n:3d}")
