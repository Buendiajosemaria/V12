import json, subprocess, sys, os
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__))
rows = [r for r in json.load(open(os.path.join(HERE, "census.json"))) if r["class"].startswith("phase 2")]
def one(r):
    fam, name = r["op"].split(".")
    try:
        p = subprocess.run([os.environ.get("V12_BPY", sys.executable), os.path.join(HERE, "ops_try.py"), fam, name],
                           capture_output=True, text=True, timeout=40)
        line = next((l for l in p.stdout.splitlines() if l.startswith("RESULT ")), None)
        if line:
            return json.loads(line[7:])
        return {"op": r["op"], "crash": True, "rc": p.returncode, "tail": (p.stderr or p.stdout)[-300:]}
    except subprocess.TimeoutExpired:
        return {"op": r["op"], "timeout": True}
with ThreadPoolExecutor(6) as ex:
    out = list(ex.map(one, rows))
json.dump(out, open(os.path.join(HERE, "trials.json"), "w"), indent=1)
print("tried", len(out))
