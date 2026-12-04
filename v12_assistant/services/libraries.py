"""The free model libraries (Poly Haven, Sketchfab, Poly Pizza, Icosa
Gallery): search, licence checks, Jev choosing a model from its
thumbnails, and downloads. Also Poly Haven textures.
"""

import base64
import hashlib
import io
import json
import os
import re
import socket
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

from ..core.errors import _NoFit, ServiceError, StepBlocked
from ..core.words import _tokens
from .llm import (
    ASSET_UA, _choice_result, _ConnFail, _fmt_top, _http_json, _HTTPFail, jev_ask, _ssl_context,
)


# Sources: Poly Haven (CC0, no account), Icosa Gallery (the open-source home of Google Poly /
# Blocks / Open Brush models; CC0 / CC BY, no account), Poly Pizza (free key) and Sketchfab
# (free CC models; needs the user's own API token, and Epic is winding Sketchfab down in
# favour of Fab, so it may stop working).
# Only glTF is downloaded — never .blend files, which can carry scripts.


POLYHAVEN_API = "https://api.polyhaven.com"
SKETCHFAB_API = "https://api.sketchfab.com/v3"
POLYPIZZA_API = "https://api.poly.pizza/v1"
ICOSA_API = "https://api.icosa.gallery/v1"

_LICENSES = {  # slug: (label, url)
    "cc0": ("CC0 public domain (no credit needed)",
            "https://creativecommons.org/publicdomain/zero/1.0/"),
    "by": ("CC BY 4.0 (credit the author)", "https://creativecommons.org/licenses/by/4.0/"),
    "by-sa": ("CC BY-SA 4.0 (credit; share changes under the same license)",
              "https://creativecommons.org/licenses/by-sa/4.0/"),
    "by-nc": ("CC BY-NC 4.0 (credit; non-commercial use only)",
              "https://creativecommons.org/licenses/by-nc/4.0/"),
    "by-nc-sa": ("CC BY-NC-SA 4.0 (credit; non-commercial; share alike)",
                 "https://creativecommons.org/licenses/by-nc-sa/4.0/"),
}


def license_slug(text):
    """Normalise a license name or slug from any source to cc0 / by / by-sa / by-nc / ..."""
    t = " " + re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()) + " "
    squashed = t.replace(" ", "")
    if " cc0 " in t or "publicdomain" in squashed or " zero " in t:
        return "cc0"
    if " standard " in t or " editorial " in t or " st " in t or " ed " in t:
        return "standard"
    if " by " in t or "attribution" in squashed:
        slug = "by"
        if "noncommercial" in squashed or " nc " in t:
            slug += "-nc"
        if "noderiv" in squashed or " nd " in t:
            slug += "-nd"
        if "sharealike" in squashed or " sa " in t:
            slug += "-sa"
        return slug
    return "unknown"


def license_label_url(slug, text=""):
    label, url = _LICENSES.get(slug, (slug, ""))
    m = re.search(r"(\d)\.(\d)", str(text or ""))
    if m and slug != "cc0" and url.endswith("/4.0/") and m.group(0) != "4.0":
        url = url[:-4] + m.group(0) + "/"
        label = label.replace("4.0", m.group(0))
    return label, url


def license_allowed(slug, cfg):
    if slug in ("cc0", "by"):
        return True, ""
    if "nd" in slug.split("-"):
        return False, "no-derivatives license (can't be modified or rigged)"
    if slug in ("standard", "unknown"):
        return False, "not a Creative Commons license"
    if "nc" in slug.split("-") and not cfg.get("allow_nc"):
        return False, "non-commercial license (allow it in the preferences)"
    if "sa" in slug.split("-") and not cfg.get("allow_sa"):
        return False, "share-alike license (allow it in the preferences)"
    return True, ""


_PHRASES = {"how many": "count density number amount", "how much": "amount factor strength",
            "how big": "scale size radius", "how strong": "strength influence factor",
            "frame rate": "fps", "frames per second": "fps", "depth of field": "dof depth field",
            "f stop": "fstop aperture", "f-stop": "fstop aperture", "fstop": "fstop aperture",
            "focal length": "lens focal length", "field of view": "lens angle field view",
            "transparent background": "film transparent", "see through": "alpha transmission",
            "render time": "samples time limit", "light bounces": "bounces max"}


def _text_score(query, title, tags):
    q = set(_tokens(query))
    if not q:
        return 0.0
    tt, tg = set(_tokens(title)), set(_tokens(" ".join(tags)))
    return sum(1.0 if w in tt else 0.6 if w in tg else 0.0 for w in q) / len(q)


def _http_bytes(url, headers=None, timeout=60, max_bytes=None, progress=None):
    req = urllib.request.Request(url, headers={"User-Agent": ASSET_UA, **(headers or {})})
    ctx = _ssl_context() if url.lower().startswith("https") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            total = int(r.headers.get("Content-Length") or 0)
            if max_bytes and total > max_bytes:
                raise ServiceError(f"The download is {total / 1e6:.0f} MB, over your "
                                   f"{max_bytes / 1e6:.0f} MB limit.")
            buf, got = io.BytesIO(), 0
            while True:
                chunk = r.read(1 << 16)
                if not chunk:
                    break
                got += len(chunk)
                if max_bytes and got > max_bytes:
                    raise ServiceError(f"The download passed your {max_bytes / 1e6:.0f} MB "
                                       "limit and was stopped.")
                buf.write(chunk)
                if progress:
                    progress(got, total)
            return buf.getvalue()
    except urllib.error.HTTPError as e:
        raise _HTTPFail(e.code, e.read().decode("utf-8", "replace")[:300])
    except urllib.error.URLError as e:
        raise _ConnFail(str(e.reason))
    except (socket.timeout, TimeoutError):
        raise _ConnFail("timed out")


def _image_dims(data):
    """(mime, width, height) for PNG/JPEG bytes, else None."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        import struct
        w, h = struct.unpack(">II", data[16:24])
        return "image/png", w, h
    if data[:2] == b"\xff\xd8":
        import struct
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return "image/jpeg", w, h
            seg = struct.unpack(">H", data[i + 2:i + 4])[0]
            i += 2 + seg
    return None


def _fetch_thumb(url):
    """A thumbnail Jev can take (PNG/JPEG, 280-1568 px per side), as (mime, base64)."""
    if not url:
        return None
    try:
        data = _http_bytes(url, timeout=20, max_bytes=4_000_000)
    except (_HTTPFail, _ConnFail, ServiceError):
        return None
    info = _image_dims(data)
    if not info or not (280 <= min(info[1:]) and max(info[1:]) <= 1568):
        return None
    return info[0], base64.b64encode(data).decode("ascii")


_PH_CACHE = {}


def _ph_thumb(url):
    parts = urllib.parse.urlsplit(url)
    q = dict(urllib.parse.parse_qsl(parts.query))
    q.update(width="512", height="512", format="png")
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(q)))


def search_polyhaven(cfg, query):
    if "models" not in _PH_CACHE:
        _PH_CACHE["models"] = _http_json("GET", POLYHAVEN_API + "/assets?type=models",
                                         timeout=30)
    out = []
    for aid, a in (_PH_CACHE["models"] or {}).items():
        if not isinstance(a, dict):
            continue
        tags = [str(x) for x in (a.get("tags") or [])] + \
            [str(x) for x in (a.get("categories") or [])]
        if isinstance(a.get("category"), str):
            tags.append(a["category"])
        title = a.get("name") or aid
        score = _text_score(query, title, tags)
        if score <= 0:
            continue
        authors = a.get("authors") or {}
        out.append({
            "source": "polyhaven", "source_label": "Poly Haven", "id": aid, "title": title,
            "author": ", ".join(authors) if isinstance(authors, dict) and authors else
            "Poly Haven", "license": "cc0", "page": f"https://polyhaven.com/a/{aid}",
            "thumb": _ph_thumb(a.get("thumbnail_url") or
                               f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png"),
            "faces": None, "size_mb": None, "tags": tags[:12], "score": score})
    out.sort(key=lambda c: -c["score"])
    return out[:12]


def _sf_headers(cfg, scheme="Token"):
    tok = cfg.get("sketchfab_token", "")
    return {"Authorization": f"{scheme} {tok}"} if tok else {}


def search_sketchfab(cfg, query):
    params = urllib.parse.urlencode({"type": "models", "q": query, "downloadable": "true",
                                     "count": 24})
    r = _http_json("GET", f"{SKETCHFAB_API}/search?{params}", headers=_sf_headers(cfg),
                   timeout=30)
    out = []
    for i, m in enumerate(r.get("results") or []):
        if not isinstance(m, dict) or not m.get("uid"):
            continue
        lic = m.get("license")
        if isinstance(lic, dict):
            lic_text = lic.get("slug") or lic.get("label") or lic.get("fullName") or ""
        else:
            lic_text = lic or ""
        tags = [t.get("name", "") if isinstance(t, dict) else str(t)
                for t in (m.get("tags") or [])]
        imgs = [x for x in ((m.get("thumbnails") or {}).get("images") or [])
                if isinstance(x, dict) and x.get("url")]
        ok = [x for x in imgs if 280 <= min(x.get("width", 0), x.get("height", 0)) and
              max(x.get("width", 0), x.get("height", 0)) <= 1568]
        thumb = min(ok, key=lambda x: x["width"] * x["height"])["url"] if ok else ""
        user = m.get("user") or {}
        gl = (m.get("archives") or {}).get("gltf") or {}
        size = gl.get("size")
        out.append({
            "source": "sketchfab", "source_label": "Sketchfab", "id": m["uid"],
            "title": m.get("name") or m["uid"],
            "author": user.get("displayName") or user.get("username") or "unknown author",
            "author_url": user.get("profileUrl", ""),
            "license": license_slug(lic_text), "license_text": str(lic_text),
            "page": m.get("viewerUrl") or f"https://sketchfab.com/3d-models/{m['uid']}",
            "thumb": thumb, "faces": m.get("faceCount") or gl.get("faceCount"),
            "size_mb": (size / 1e6) if size else None, "tags": tags[:12],
            "score": _text_score(query, m.get("name", ""), tags) + max(0.0, 0.3 - 0.0125 * i)})
    return out


def search_polypizza(cfg, query):
    """Poly Pizza: ~10k free low-poly models (incl. Quaternius and Kenney packs), CC0/CC-BY."""
    url = f"{POLYPIZZA_API}/search/{urllib.parse.quote(query)}?limit=24"
    r = _http_json("GET", url, headers={"X-Auth-Token": cfg.get("polypizza_key", "")}, timeout=30)
    out = []
    for i, m in enumerate(r.get("results") or []):
        if not isinstance(m, dict) or not m.get("ID") or not m.get("Download"):
            continue
        creator = m.get("Creator") or {}
        tags = [str(t) for t in (m.get("Tags") or [])]
        out.append({
            "source": "polypizza", "source_label": "Poly Pizza", "id": str(m["ID"]),
            "title": m.get("Title") or str(m["ID"]),
            "author": creator.get("Username") or "unknown author",
            "author_url": creator.get("PURL", ""),
            "license": license_slug(m.get("Licence", "")), "license_text": m.get("Licence", ""),
            "page": f"https://poly.pizza/m/{m['ID']}", "thumb": m.get("Thumbnail", ""),
            "download": m["Download"], "faces": m.get("TriangleCount"), "size_mb": None,
            "tags": tags[:12],
            "score": _text_score(query, m.get("Title", ""), tags) + max(0.0, 0.3 - 0.0125 * i)})
    return out


def _icosa_license(lic, version):
    """Icosa license codes (CREATIVE_COMMONS_BY, CREATIVE_COMMONS_BY_ND_3_0,
    CREATIVE_COMMONS_0, ...) -> (slug, text with a dotted version for the label)."""
    code = str(lic or "").upper()
    ver = str(version or "")
    m = re.search(r"_(\d)_(\d)$", code)
    if m:
        ver = ver or f"{m.group(1)}.{m.group(2)}"
        code = code[:m.start()]
    if code in ("CREATIVE_COMMONS_0", "CC0", "CREATIVE_COMMONS_ZERO", "PUBLIC_DOMAIN"):
        return "cc0", "CC0 1.0"
    if not code.startswith("CREATIVE_COMMONS"):
        return "unknown", code  # e.g. all rights reserved
    return license_slug(code.replace("_", " ")), f"{code} {ver}".strip()


def _icosa_gltf2(m):
    """The asset's glTF 2.0 format entry (Blender can't import glTF 1.0), preferring the one
    marked for download; None if there isn't one."""
    fmts = [f for f in (m.get("formats") or []) if isinstance(f, dict) and
            str(f.get("formatType") or "").upper() in ("GLTF2", "GLB")]
    usable = [f for f in fmts if (f.get("root") or {}).get("url") or f.get("zip_archive_url")]
    if not usable:
        return None
    return sorted(usable, key=lambda f: not f.get("isPreferredForDownload"))[0]


def search_icosa(cfg, query):
    """Icosa Gallery: open-source successor of Google Poly (Blocks low-poly models, Open Brush
    paintings, uploads). Public API, no key. Only glTF 2.0, remixable licenses."""
    params = [("keywords", query), ("format", "GLTF2"), ("license", "REMIXABLE"),
              ("orderBy", "BEST"), ("pageSize", "24"),
              ("triangleCountMax", str(int(cfg.get("max_faces", 300_000))))]
    r = _http_json("GET", f"{ICOSA_API}/assets?{urllib.parse.urlencode(params)}", timeout=30)
    out = []
    for i, m in enumerate((r or {}).get("assets") or []):
        if not isinstance(m, dict) or not m.get("assetId"):
            continue
        fmt = _icosa_gltf2(m)
        if fmt is None:
            continue
        types = {str(f.get("formatType") or "").upper() for f in (m.get("formats") or [])
                 if isinstance(f, dict)}
        if "TILT" in types and not cfg.get("icosa_paintings"):
            continue  # Open Brush paintings: brush strokes, not solid meshes
        slug, lic_text = _icosa_license(m.get("license"), m.get("licenseVersion"))
        tags = [str(t) for t in (m.get("tags") or [])]
        title = m.get("displayName") or m.get("name") or m["assetId"]
        slug_url = str(m.get("url") or m["assetId"])
        page = slug_url if slug_url.startswith("https://") else \
            f"https://icosa.gallery/view/{urllib.parse.quote(slug_url)}"
        thumb = ((m.get("thumbnail") or {}).get("url")) or ""
        faces = m.get("triangleCount") or (fmt.get("formatComplexity") or {}).get("triangleCount")
        out.append({
            "source": "icosa", "source_label": "Icosa Gallery", "id": str(m["assetId"]),
            "title": title, "author": m.get("authorName") or "unknown author",
            "author_url": "", "license": slug, "license_text": lic_text, "page": page,
            "thumb": thumb, "download": json.dumps({
                "root": fmt.get("root"), "resources": fmt.get("resources") or [],
                "zip": fmt.get("zip_archive_url") or ""}),
            "faces": faces, "size_mb": None, "tags": tags[:12],
            "score": _text_score(query, title, tags + [str(m.get("description") or "")[:200]])
            + max(0.0, 0.3 - 0.0125 * i)})
    return out


def search_assets(cfg, query, report):
    """Candidates from every enabled source, filtered by license and size, best first."""
    sources = []
    if cfg.get("use_polyhaven", True):
        sources.append(("Poly Haven", search_polyhaven))
    if cfg.get("use_icosa", True):
        sources.append(("Icosa Gallery", search_icosa))
    if cfg.get("polypizza_key"):
        sources.append(("Poly Pizza", search_polypizza))
    if cfg.get("sketchfab_token"):
        sources.append(("Sketchfab", search_sketchfab))
    cands, skipped, errors = [], {}, []
    for label, fn in sources:
        report(f"Searching {label} for '{query}'…")
        try:
            found = fn(cfg, query)
        except (_HTTPFail, _ConnFail, ServiceError) as e:
            errors.append(f"{label}: {e}")
            continue
        for c in found:
            ok, why = license_allowed(c["license"], cfg)
            if not ok:
                skipped[why] = skipped.get(why, 0) + 1
            elif c.get("faces") and c["faces"] > cfg.get("max_faces", 300_000):
                skipped["too many faces"] = skipped.get("too many faces", 0) + 1
            elif c.get("size_mb") and c["size_mb"] > cfg.get("max_download_mb", 150):
                skipped["download too large"] = skipped.get("download too large", 0) + 1
            else:
                label_, url = license_label_url(c["license"], c.get("license_text", ""))
                c.update(license_label=label_, license_url=url)
                cands.append(c)
    return _mix_sources(cands, 8), skipped, errors, [x[0] for x in sources]


def _mix_sources(cands, n):
    """Best few from EVERY source first (so one site's weak matches can't crowd out another's
    good ones), then fill the rest by score."""
    by_src = {}
    for c in sorted(cands, key=lambda c: -c["score"]):
        by_src.setdefault(c["source"], []).append(c)
    per = max(1, n // max(1, len(by_src)))
    picked = [c for lst in by_src.values() for c in lst[:per]]
    rest = sorted((c for c in cands if c not in picked), key=lambda c: -c["score"])
    return sorted(picked, key=lambda c: -c["score"]) + rest[:max(0, n - len(picked))]


def _describe_candidate(c):
    bits = [f'"{c["title"]}" by {c["author"]}', c["source_label"], c["license_label"]]
    if c.get("faces"):
        bits.append(f"{c['faces']:,} faces")
    if c.get("size_m"):
        bits.append(f"{c['size_m']:g} m across in real life")
    if c.get("tags"):
        bits.append("tags: " + ", ".join(c["tags"][:8]))
    return "; ".join(bits)


def fetch_thumbnails(cfg, cands, report):
    """Download every candidate's thumbnail (4 at a time, cached on disk). Sets c['thumb_path']
    for the panel and returns {candidate index: (mime, base64)} for images Jev can take."""
    from concurrent.futures import ThreadPoolExecutor
    folder = os.path.join(cfg["asset_cache"], "thumbs")
    os.makedirs(folder, exist_ok=True)

    def one(c):
        if not c.get("thumb"):
            return "", None
        base = os.path.join(folder, _safe_name(f"{c['source']}_{c['id']}"))
        data, path = None, ""
        for ext in (".png", ".jpg", ".webp"):
            if os.path.isfile(base + ext):
                path = base + ext
                with open(path, "rb") as f:
                    data = f.read()
                break
        if data is None:
            try:
                data = _http_bytes(c["thumb"], timeout=15, max_bytes=4_000_000)
            except (_HTTPFail, _ConnFail, ServiceError):
                return "", None
            ext = ".png" if data[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if data[:2] == b"\xff\xd8" \
                else ".webp" if data[:4] == b"RIFF" and data[8:12] == b"WEBP" else ""
            if not ext:
                return "", None
            path = base + ext
            with open(path, "wb") as f:
                f.write(data)
        info = _image_dims(data)
        ok = info and 280 <= min(info[1:]) and max(info[1:]) <= 1568
        return path, ((info[0], base64.b64encode(data).decode("ascii")) if ok else None)
    report(f"Fetching {len(cands)} thumbnails…")
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(one, cands))
    jev = {}
    for i, (c, (path, img)) in enumerate(zip(cands, results)):
        c["thumb_path"] = path
        if img:
            jev[i] = img
    return jev


def pick_asset(cfg, request, step, query, cands, usage, report, jev_images=None,
               noun="model", where=""):
    """Jev chooses among the candidates (with up to 4 thumbnails) or answers 'none'.
    Returns (pick or None, confidence, top, thumbnails seen, {candidate index: probability})."""
    keyed = {f"m{i + 1}": c for i, c in enumerate(cands)}
    crit = {k: _describe_candidate(c) for k, c in keyed.items()}
    crit["none"] = "None of these is what the user asked for."
    if jev_images is None:
        jev_images = fetch_thumbnails(cfg, cands, report)
    thumbs = [(f"m{i + 1}", img) for i, img in sorted(jev_images.items())][:4]
    head = (f"User request: {request}\nThis step: {step}\nSearched for: {query}\n"
            + (f"The {noun} will cover: {where}\n" if where else "") +
            f"Candidate {noun}s:\n" + "\n".join(f"{k}: {v}" for k, v in crit.items()
                                             if k != "none"))
    state = [head + ("\nThumbnails follow, each after its label." if thumbs else "")]
    for k, (mime, b64) in thumbs:
        state += [f"Thumbnail of {k}", {"type": "image_url",
                                         "image_url": {"url": f"data:{mime};base64,{b64}"}}]
    q = {"pick": {"type": "choice", "criteria": crit, "instructions":
                  f"Which candidate {noun} best matches what the user asked for? Use the "
                  "thumbnails to check color and "
                  f"{'pattern' if noun == 'texture' else 'shape'}. Choose none if nothing "
                  "fits." + (" A texture only fits if it is the same kind of surface in real "
                             "life as the thing it will cover: floor tiles are not a tyre, a "
                             "brick wall is not car paint." if noun == "texture" else "")}}
    report(f"Jev: choosing a {noun}…")
    try:
        ans = jev_ask(cfg, state if thumbs else state[0], q, usage)
    except ServiceError as e:
        if not thumbs or e.code not in (400, 413, 415, 422):
            raise
        thumbs = []
        ans = jev_ask(cfg, state[0], q, usage)
    choice, conf, top = _choice_result(ans.get("pick", {}))
    probs = ans.get("pick", {}).get("probabilities") or {}
    per = {i: float(probs.get(f"m{i + 1}", 0.0)) for i in range(len(cands))}
    return keyed.get(choice), conf, top, len(thumbs), per


_ASSET_KEYS = ("source", "source_label", "id", "title", "author", "author_url", "license",
               "license_label", "license_url", "page", "faces", "size_mb", "tags", "download",
               "kind", "size_m")


def _query_variants(query, step):
    """The planner's query first, then broader ones: the object named in the step ('a car'),
    then the last word of the query ('red sports car' -> 'car')."""
    out = [query]
    m = re.search(r"model of (?:an? |the |some )?(.+?)(?: named | called | scaled | about | that"
                  r" |,|\.|$)", step, re.IGNORECASE)
    if m:
        out.append(m.group(1))
    toks = _tokens(query)
    if len(toks) > 1:
        out.append(toks[-1])
    seen, res = set(), []
    for q in out:
        q = " ".join(str(q).split())
        if q and q.lower() not in seen:
            seen.add(q.lower())
            res.append(q)
    return res


def _candidate_record(c, jev_prob=None):
    rec = {k: c.get(k) for k in _ASSET_KEYS}
    rec["thumb_path"] = c.get("thumb_path", "")
    rec["jev"] = jev_prob
    return rec


def prepare_import_asset(cfg, request, step, args, usage, report):
    """Planning hook for import_asset: search (broadening if needed), fetch thumbnails, let
    Jev pick, and keep every candidate so the user can choose differently in the panel."""
    tried, all_skipped, all_errors, sources = [], {}, [], []
    cands, ids = [], set()
    for q in _query_variants(args.get("query") or step, step):
        if len(cands) >= 6:  # enough to choose from; broader words only fill a thin result
            break
        tried.append(q)
        found, skipped, errors, sources = search_assets(cfg, q, report)
        for k, n in skipped.items():
            all_skipped[k] = all_skipped.get(k, 0) + n
        all_errors += [e for e in errors if e not in all_errors]
        for c in found:
            if (c["source"], c["id"]) not in ids:
                ids.add((c["source"], c["id"]))
                cands.append(c)
        if cands and "query" not in args.get("_found_by", ""):
            args.setdefault("_found_by", q)
    cands = cands[:8]
    if cands:
        args["query"] = args.pop("_found_by", tried[0])
    args.pop("_found_by", None)
    if not cands:
        why = []
        if not sources:
            why.append("no model library is enabled in the preferences")
        why += all_errors
        why += [f"{n} skipped: {k}" for k, n in all_skipped.items()]
        keys = [k for n, k in (("Poly Pizza", "a free Poly Pizza key"),
                               ("Sketchfab", "a free Sketchfab token")) if n not in sources]
        if keys:
            why.append("add " + " or ".join(keys) + " in the preferences to search far more "
                       "models")
        raise StepBlocked("No usable free model found for " +
                          " / ".join(f"'{q}'" for q in tried) +
                          (" (" + "; ".join(why) + ")" if why else "") + ".")
    jev_images = fetch_thumbnails(cfg, cands, report)
    pick, conf, top, n_thumbs, per = pick_asset(cfg, request, step, args["query"], cands, usage,
                                                report, jev_images)
    args["candidates"] = json.dumps([_candidate_record(c, per.get(i))
                                     for i, c in enumerate(cands)])
    if pick is None or conf < cfg["reject"]:
        args["asset"] = ""
        raise StepBlocked(f"Jev doesn't think any of the {len(cands)} free models found for "
                          f"'{args['query']}' fits ({_fmt_top(top)}). Pick one below if it "
                          "does, or remove this step.", step_args=args)
    args["asset"] = json.dumps({k: pick.get(k) for k in _ASSET_KEYS})
    size = f", about {pick['size_mb']:.0f} MB" if pick.get("size_mb") else ""
    faces = f", {pick['faces']:,} faces" if pick.get("faces") else ""
    notes = [f"Downloads '{pick['title']}' by {pick['author']} from {pick['source_label']}"
             f" — {pick['license_label']}{faces}{size}",
             f"Jev's pick of {len(cands)} candidates ({conf:.0%}); choose another below"]
    if conf < cfg["auto"]:
        notes.append(f"Jev unsure ({_fmt_top(top)})")
    return args, notes


def _safe_name(text, limit=80):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text))[:limit] or "asset"


def asset_dir(cfg, a):
    return os.path.join(cfg["asset_cache"], _safe_name(a["source"]), _safe_name(a["id"]))


def asset_ready(cfg, a):
    """Path of the downloaded main file, or '' if it isn't downloaded yet."""
    d = asset_dir(cfg, a)
    try:
        with open(os.path.join(d, "v12_ready.json"), encoding="utf-8") as f:
            main = os.path.join(d, json.load(f)["main"])
        return main if os.path.isfile(main) else ""
    except (OSError, ValueError, KeyError):
        return ""


def _safe_join(base, rel):
    """Join a path from a download onto base, refusing anything that escapes it."""
    rel = str(rel).replace("\\", "/")
    if rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or "\x00" in rel:
        raise ServiceError(f"Refused an unsafe file path in the download: {rel}")
    base = os.path.abspath(base)
    full = os.path.abspath(os.path.join(base, rel))
    if os.path.commonpath([base, full]) != base:
        raise ServiceError(f"Refused an unsafe file path in the download: {rel}")
    return full


def _finish_download(cfg, a, tmp, main_rel):
    with open(os.path.join(tmp, "v12_ready.json"), "w", encoding="utf-8") as f:
        json.dump({"main": main_rel, "asset": a, "downloaded": time.strftime("%Y-%m-%d")}, f)
    final = asset_dir(cfg, a)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return os.path.join(final, main_rel)


def _download_polyhaven(cfg, a, report):
    files = _http_json("GET", f"{POLYHAVEN_API}/files/{urllib.parse.quote(a['id'])}",
                       timeout=30)
    gl = files.get("gltf") or {}
    if not gl:
        raise ServiceError(f"Poly Haven has no glTF version of '{a['title']}'.")
    res = sorted(gl, key=lambda r: ({"1k": 0, "2k": 1, "4k": 2}.get(r, 3), r))[0]
    entry = (gl[res] or {}).get("gltf") or {}
    if not entry.get("url"):
        raise ServiceError(f"Poly Haven returned no glTF file for '{a['title']}'.")
    include = entry.get("include") or {}
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    total = int(entry.get("size") or 0) + sum(int(f.get("size") or 0) for f in include.values())
    if total > limit:
        raise ServiceError(f"'{a['title']}' is {total / 1e6:.0f} MB, over your "
                           f"{limit / 1e6:.0f} MB limit.")
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    main_rel = _safe_name(os.path.basename(urllib.parse.urlsplit(entry["url"]).path))
    if not main_rel.lower().endswith(".gltf"):
        main_rel += ".gltf"
    jobs = [(entry, main_rel)] + [(f, rel) for rel, f in include.items()]
    for i, (f, rel) in enumerate(jobs):
        report(f"Downloading '{a['title']}' from Poly Haven: file {i + 1} of {len(jobs)}…")
        data = _http_bytes(f["url"], timeout=120, max_bytes=limit)
        if f.get("md5") and hashlib.md5(data).hexdigest() != f["md5"]:
            raise ServiceError(f"A file of '{a['title']}' failed its checksum; try again.")
        path = _safe_join(tmp, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as out:
            out.write(data)
    return _finish_download(cfg, a, tmp, main_rel)


def _sketchfab_link(cfg, uid):
    last = None
    for scheme in ("Token", "Bearer"):  # personal API token, or an OAuth token
        try:
            return _http_json("GET", f"{SKETCHFAB_API}/models/{urllib.parse.quote(uid)}/download",
                              headers=_sf_headers(cfg, scheme), timeout=30)
        except _HTTPFail as e:
            last = e
            if e.code == 401 and scheme == "Token":
                continue
            break
    if last.code == 401:
        raise ServiceError("Sketchfab rejected your API token (check it in the preferences).", 401)
    if last.code == 403:
        raise ServiceError("Sketchfab won't let this model be downloaded (the author may have "
                           "turned downloads off).", 403)
    if last.code == 429:
        raise ServiceError("Sketchfab download limit reached — try again later.", 429)
    raise ServiceError(f"Sketchfab download error {last.code}: {last.detail[:200]}", last.code)


def _download_sketchfab(cfg, a, report):
    if not cfg.get("sketchfab_token"):
        raise ServiceError("Downloading from Sketchfab needs your free API token (preferences).")
    try:
        link = _sketchfab_link(cfg, a["id"])
    except _ConnFail as e:
        raise ServiceError(f"Can't reach Sketchfab ({e}).")
    gl = link.get("gltf") or {}
    if not gl.get("url"):
        raise ServiceError(f"Sketchfab offered no glTF download for '{a['title']}'.")
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    if gl.get("size") and gl["size"] > limit:
        raise ServiceError(f"'{a['title']}' is {gl['size'] / 1e6:.0f} MB, over your "
                           f"{limit / 1e6:.0f} MB limit.")

    def progress(got, total):
        if total:
            report(f"Downloading '{a['title']}' from Sketchfab: {got * 100 // total}%…")
    data = _http_bytes(gl["url"], timeout=300, max_bytes=limit, progress=progress)
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    return _finish_download(cfg, a, tmp, _unzip_model(data, tmp, limit, "Sketchfab"))


def _unzip_model(data, tmp, limit, label):
    """Unpack a model archive into tmp (zip-slip safe); returns the main glTF's path in it."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise ServiceError(f"{label}'s download wasn't a valid zip archive.")
    members = [m for m in zf.infolist() if not m.is_dir()]
    if len(members) > 3000 or sum(m.file_size for m in members) > 4 * limit:
        raise ServiceError("The archive is suspiciously large once unpacked; refused.")
    for m in members:
        path = _safe_join(tmp, m.filename)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with zf.open(m) as src, open(path, "wb") as out:
            shutil.copyfileobj(src, out)
    mains = sorted((os.path.relpath(os.path.join(r, f), tmp) for r, _, fs in os.walk(tmp)
                    for f in fs if f.lower().endswith((".gltf", ".glb"))),
                   key=lambda x: (x.count(os.sep), not x.lower().startswith("scene"), x))
    if not mains:
        raise ServiceError("The archive contained no glTF model.")
    return mains[0]


def _download_polypizza(cfg, a, report):
    url = a.get("download")
    if not url or not str(url).lower().startswith("https://"):
        raise ServiceError(f"Poly Pizza gave no download link for '{a['title']}'.")
    limit = int(cfg.get("max_download_mb", 150) * 1e6)

    def progress(got, total):
        if total:
            report(f"Downloading '{a['title']}' from Poly Pizza: {got * 100 // total}%…")
    data = _http_bytes(url, timeout=180, max_bytes=limit, progress=progress)
    if data[:4] != b"glTF":
        raise ServiceError(f"Poly Pizza's file for '{a['title']}' isn't a GLB model; refused.")
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    with open(os.path.join(tmp, "model.glb"), "wb") as f:
        f.write(data)
    return _finish_download(cfg, a, tmp, "model.glb")


def _check_gltf2(path, base, title):
    """Refuse anything that isn't a glTF 2.0 model whose external files are all present
    inside the download folder."""
    with open(path, "rb") as f:
        head = f.read(12)
    if head[:4] == b"glTF":
        if int.from_bytes(head[4:8], "little") != 2:
            raise ServiceError(f"'{title}' is an old glTF 1.0 file, which Blender can't import.")
        return
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
    except (UnicodeDecodeError, ValueError):
        raise ServiceError(f"The file for '{title}' isn't a glTF model; refused.")
    if not str((doc.get("asset") or {}).get("version", "")).startswith("2"):
        raise ServiceError(f"'{title}' is an old glTF 1.0 file, which Blender can't import.")
    folder = os.path.dirname(path)
    for item in list(doc.get("buffers") or []) + list(doc.get("images") or []):
        uri = (item or {}).get("uri") if isinstance(item, dict) else None
        if not uri or uri.startswith("data:"):
            continue
        rel = urllib.parse.unquote(uri).replace("\\", "/")
        dep = os.path.abspath(os.path.join(folder, rel))
        if "://" in rel or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel) or \
                os.path.commonpath([os.path.abspath(base), dep]) != os.path.abspath(base):
            raise ServiceError(f"Refused an unsafe file path in the download: {uri}")
        if not os.path.isfile(dep):
            raise ServiceError(f"'{title}' is missing one of its files ({uri}).")


def _download_icosa(cfg, a, report):
    try:
        fmt = json.loads(a.get("download") or "{}")
    except ValueError:
        fmt = {}
    root, res, zip_url = fmt.get("root") or {}, fmt.get("resources") or [], fmt.get("zip")
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    if root.get("url"):
        main_rel = root.get("relativePath") or \
            os.path.basename(urllib.parse.urlsplit(root["url"]).path) or "model.gltf"
        jobs = [(root["url"], main_rel)] + [
            (r["url"], r.get("relativePath") or
             os.path.basename(urllib.parse.urlsplit(r["url"]).path))
            for r in res if isinstance(r, dict) and r.get("url")]
        got = 0
        for i, (url, rel) in enumerate(jobs):
            if not str(url).lower().startswith("https://"):
                raise ServiceError(f"Icosa gave a non-HTTPS link for '{a['title']}'; refused.")
            report(f"Downloading '{a['title']}' from Icosa Gallery: file {i + 1} of "
                   f"{len(jobs)}…")
            data = _http_bytes(url, timeout=180, max_bytes=max(1, limit - got))
            got += len(data)
            path = _safe_join(tmp, rel)
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        main_rel = os.path.relpath(_safe_join(tmp, main_rel), tmp)
    elif zip_url and str(zip_url).lower().startswith("https://"):
        report(f"Downloading '{a['title']}' from Icosa Gallery…")
        data = _http_bytes(zip_url, timeout=300, max_bytes=limit)
        main_rel = _unzip_model(data, tmp, limit, "Icosa Gallery")
    else:
        raise ServiceError(f"Icosa Gallery has no glTF 2.0 download for '{a['title']}'.")
    _check_gltf2(os.path.join(tmp, main_rel), tmp, a["title"])
    return _finish_download(cfg, a, tmp, main_rel)


def download_assets(cfg, assets, report):
    """Background: fetch every chosen model that isn't cached yet."""
    done = []
    for a in assets:
        if asset_ready(cfg, a):
            done.append((a["title"], "cached"))
            continue
        try:
            if a["source"] == "polyhaven" and a.get("kind") == "texture":
                _download_polyhaven_texture(cfg, a, report)
            elif a["source"] == "polyhaven":
                _download_polyhaven(cfg, a, report)
            elif a["source"] == "sketchfab":
                _download_sketchfab(cfg, a, report)
            elif a["source"] == "polypizza":
                _download_polypizza(cfg, a, report)
            elif a["source"] == "icosa":
                _download_icosa(cfg, a, report)
            else:
                raise ServiceError(f"Unknown model source '{a['source']}'.")
        except (_HTTPFail, _ConnFail) as e:
            shutil.rmtree(asset_dir(cfg, a) + ".part", ignore_errors=True)
            raise ServiceError(f"Downloading '{a['title']}' failed: {e}")
        except ServiceError:
            shutil.rmtree(asset_dir(cfg, a) + ".part", ignore_errors=True)
            raise
        done.append((a["title"], "downloaded"))
    return {"done": done}


# --- library textures --------------------------------------------------------------------


def search_polyhaven_textures(cfg, query):
    """Poly Haven texture search (CC0). Each texture knows its real-world size."""
    if "textures" not in _PH_CACHE:
        _PH_CACHE["textures"] = _http_json("GET", POLYHAVEN_API + "/assets?type=textures",
                                           timeout=30)
    out = []
    for aid, a in (_PH_CACHE["textures"] or {}).items():
        if not isinstance(a, dict):
            continue
        tags = [str(x) for x in (a.get("tags") or [])] + \
            [str(x) for x in (a.get("categories") or [])]
        if isinstance(a.get("category"), str):
            tags += [w for w in re.split(r"[/&]", a["category"]) if w.strip()]
        attrs = a.get("attributes") or {}
        if (attrs.get("aerial")):  # drone shots: kilometre-scale, useless on an object
            continue
        title = a.get("name") or aid
        score = _text_score(query, title, tags)
        if score <= 0:
            continue
        dims = [d for d in (a.get("dimensions") or []) if isinstance(d, (int, float)) and d > 0]
        authors = a.get("authors") or {}
        label, url = license_label_url("cc0")
        out.append({
            "source": "polyhaven", "source_label": "Poly Haven", "kind": "texture", "id": aid,
            "title": title, "author": ", ".join(authors) if isinstance(authors, dict) and
            authors else "Poly Haven", "license": "cc0", "license_label": label,
            "license_url": url, "page": f"https://polyhaven.com/a/{aid}",
            "thumb": _ph_thumb(a.get("thumbnail_url") or
                               f"https://cdn.polyhaven.com/asset_img/thumbs/{aid}.png"),
            "size_m": round(min(dims) / 1000.0, 3) if dims else None, "faces": None,
            "size_mb": None, "tags": tags[:12], "score": score})
    out.sort(key=lambda c: -c["score"])
    return out[:8]


def prepare_library_texture(cfg, request, step, args, usage, report):
    """Planning hook: search the texture library, Jev picks with the thumbnails."""
    if not cfg.get("use_polyhaven", True):
        raise StepBlocked("The texture library is switched off (tick 'Search Poly Haven' in "
                          "the preferences), or ask for a procedural pattern instead.")
    cands, ids, tried = [], set(), []
    for q in _query_variants(args.get("query") or step, step):
        if len(cands) >= 6:
            break
        tried.append(q)
        report(f"Searching Poly Haven textures for '{q}'…")
        try:
            found = search_polyhaven_textures(cfg, q)
        except _HTTPFail as e:
            raise StepBlocked(f"Poly Haven error {e.code}; try again, or ask for a procedural "
                              "pattern instead.")
        except _ConnFail as e:
            raise StepBlocked(f"Can't reach Poly Haven ({e}); ask for a procedural pattern "
                              "instead, which works offline.")
        for c in found:
            if c["id"] not in ids:
                ids.add(c["id"])
                cands.append(c)
    cands = cands[:8]
    if not cands:
        raise StepBlocked("No texture found for " + " / ".join(f"'{q}'" for q in tried) +
                          "; try other words (e.g. 'oak', 'walnut', 'pine'), or ask for a "
                          "procedural pattern.")
    jev_images = fetch_thumbnails(cfg, cands, report)
    part, target = (args.get("part") or "").strip(), str(args.get("object") or "").strip()
    pick, conf, top, n_thumbs, per = pick_asset(
        cfg, request, step, args.get("query") or step, cands, usage, report, jev_images,
        noun="texture", where=(f"the {part} of {target}" if part else target))
    args["candidates"] = json.dumps([_candidate_record(c, per.get(i))
                                     for i, c in enumerate(cands)])
    if pick is None and conf >= cfg["reject"]:
        # Jev is fairly sure none of them is the right kind of surface (rubber floor tiles for
        # a tyre): this step wants a plain material, not a photo texture. Route it again.
        raise _NoFit(f"none of the {len(cands)} library textures found for "
                     f"'{args.get('query') or step}' is the right kind of surface")
    if pick is None or conf < cfg["reject"]:
        args["asset"] = ""
        raise StepBlocked(f"Jev doesn't think any of the {len(cands)} textures found fits "
                          f"({_fmt_top(top)}). Pick one below if it does, or remove this step.",
                          step_args=args)
    args["asset"] = json.dumps({k: pick.get(k) for k in _ASSET_KEYS})
    size = f", {pick['size_m']:g} m across in real life" if pick.get("size_m") else ""
    notes = [f"Uses '{pick['title']}' by {pick['author']} (Poly Haven, CC0{size})",
             f"Jev's pick of {len(cands)} textures ({conf:.0%}); choose another below"]
    if conf < cfg["auto"]:
        notes.append(f"Jev unsure ({_fmt_top(top)})")
    return args, notes


_MAP_KEYS = {"diffuse": ("diffuse", "diff", "albedo", "color", "col", "basecolor",
                         "base_color"),
             "rough": ("rough", "roughness"), "normal": ("nor_gl", "normal_gl", "normal"),
             "metal": ("metal", "metallic", "metalness")}


def _download_polyhaven_texture(cfg, a, report):
    files = _http_json("GET", f"{POLYHAVEN_API}/files/{urllib.parse.quote(a['id'])}",
                       timeout=30)
    want = cfg.get("texture_res", "2k")
    order = [want] + [r for r in ("2k", "1k", "4k", "8k") if r != want]
    limit = int(cfg.get("max_download_mb", 150) * 1e6)
    lower = {str(k).lower(): v for k, v in (files or {}).items() if isinstance(v, dict)}
    jobs = {}
    for role, names in _MAP_KEYS.items():
        tree = next((lower[n] for n in names if n in lower), None)
        if not tree:
            continue
        res = next((r for r in order if isinstance(tree.get(r), dict)), None)
        if res is None:
            continue
        fmt = next((f for f in ("jpg", "png") if isinstance(tree[res].get(f), dict)), None)
        if fmt is None:
            continue
        jobs[role] = (tree[res][fmt], fmt)
    if "diffuse" not in jobs:
        raise ServiceError(f"Poly Haven has no color image for '{a['title']}'.")
    total = sum(int(f.get("size") or 0) for f, _ in jobs.values())
    if total > limit:
        raise ServiceError(f"'{a['title']}' is {total / 1e6:.0f} MB, over your "
                           f"{limit / 1e6:.0f} MB limit.")
    tmp = asset_dir(cfg, a) + ".part"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    maps, got = {}, 0
    for i, (role, (f, fmt)) in enumerate(jobs.items()):
        url = str(f.get("url") or "")
        if not url.lower().startswith("https://"):
            raise ServiceError(f"Poly Haven gave a non-HTTPS link for '{a['title']}'; refused.")
        report(f"Downloading '{a['title']}' from Poly Haven: {role} map ({i + 1} of "
               f"{len(jobs)})…")
        data = _http_bytes(url, timeout=120, max_bytes=max(1, limit - got))
        got += len(data)
        if f.get("md5") and hashlib.md5(data).hexdigest() != f["md5"]:
            raise ServiceError(f"The {role} map of '{a['title']}' arrived damaged (checksum).")
        if not (data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n"):
            raise ServiceError(f"The {role} map of '{a['title']}' isn't an image; refused.")
        rel = f"{role}.{fmt}"
        with open(os.path.join(tmp, rel), "wb") as fh:
            fh.write(data)
        maps[role] = rel
    with open(os.path.join(tmp, "maps.json"), "w", encoding="utf-8") as fh:
        json.dump(maps, fh)
    final = _finish_download(cfg, a, tmp, maps["diffuse"])
    ready = os.path.join(os.path.dirname(final), "v12_ready.json")
    with open(ready, encoding="utf-8") as fh:
        info = json.load(fh)
    info["maps"] = maps
    with open(ready, "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    return final
