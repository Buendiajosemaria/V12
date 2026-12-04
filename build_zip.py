"""Make the file Blender installs: dist/v12_assistant-<version>.zip, holding the v12_assistant
folder. In Blender: Edit > Preferences > Add-ons > Install from Disk, then choose the zip.

usage: python3 build_zip.py
"""
import ast
import os
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(HERE, "v12_assistant")


def version():
    tree = ast.parse(open(os.path.join(PKG, "__init__.py"), encoding="utf-8").read())
    for n in tree.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "bl_info":
            return ".".join(map(str, ast.literal_eval(n.value)["version"]))
    raise SystemExit("bl_info not found in v12_assistant/__init__.py")


def main():
    os.makedirs(os.path.join(HERE, "dist"), exist_ok=True)
    out = os.path.join(HERE, "dist", f"v12_assistant-{version()}.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(PKG):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for f in sorted(files):
                if f.endswith(".py"):
                    path = os.path.join(root, f)
                    z.write(path, os.path.relpath(path, HERE))
                    n += 1
    print(f"{out} ({n} files)")


if __name__ == "__main__":
    main()
