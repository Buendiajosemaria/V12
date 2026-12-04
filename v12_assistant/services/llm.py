"""The two doors to the AI models, and the network code behind them.

llm_json: the planner, on Ollama (this computer) or OpenRouter, always
answering JSON that fits a schema. jev_ask: Jev's choice and yes/no
questions. Every model call in the add-on goes through one of these two.
Also the graphics-card check and the local model suggestions.
"""

import base64
import http.client
import json
import os
import socket
import ssl
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib

from ..core.errors import ServiceError
from ..core.threads import _note


class _HTTPFail(Exception):
    def __init__(self, code, detail):
        super().__init__(f"HTTP {code}: {detail}")
        self.code, self.detail = code, detail


class _ConnFail(Exception):
    pass


def _ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def _http_json(method, url, body=None, headers=None, timeout=30):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": ASSET_UA, **(headers or {})})
    ctx = _ssl_context() if url.lower().startswith("https") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise _HTTPFail(e.code, e.read().decode("utf-8", "replace")[:600])
    except urllib.error.URLError as e:
        raise _ConnFail(str(e.reason))
    except (socket.timeout, TimeoutError):
        raise _ConnFail("timed out")


OLLAMA_CTX_MAX = 65536


_NO_THINK_SWITCH = set()  # local models that refuse the think on/off switch

# Local planners worth running, strongest first. Tags and download sizes as listed on
# ollama.com (Nov 2026); 'need' = GB of graphics memory to hold the model plus a 16k-token
# context and a little for Blender's own viewport. Every one of them can see images.
LOCAL_LADDER = [
    {"tag": "qwen3.8:27b", "gb": 18, "need": 22,
     "note": "the strongest local planner; can think"},
    {"tag": "gemma4:26b", "gb": 18, "need": 21,
     "note": "mixture-of-experts (about 4B active), so quick for its size"},
    {"tag": "gemma4:12b", "gb": 7.7, "need": 11,
     "note": "the usual pick for 12-16 GB cards"},
    {"tag": "qwen3.5:9b", "gb": 6.6, "need": 8.5, "note": "can think"},
    {"tag": "qwen3.5:4b", "gb": 3.4, "need": 5, "note": "for 6-8 GB cards; can think"},
]


def _gpu_memory():
    """The graphics memory the local model can use: {'name', 'gb'} for the biggest NVIDIA card
    (via nvidia-smi) or a share of a Mac's unified memory; None if it can't be read."""
    flags = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW: no console flash
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=6, creationflags=flags).stdout
        best = None
        for line in out.splitlines():
            name, _, mb = line.rpartition(",")
            if name.strip() and mb.strip().replace(".", "", 1).isdigit():
                gb = float(mb) / 1024
                if best is None or gb > best["gb"]:
                    best = {"name": name.strip(), "gb": gb}
        if best:
            return best
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if sys.platform == "darwin":
        try:
            total = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True,
                                       text=True, timeout=6).stdout.strip()) / 2 ** 30
            return {"name": f"Apple unified memory ({total:.0f} GB)", "gb": total * 0.65}
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return None


def _recommend_local(gb):
    """The strongest ladder model that fits this much graphics memory."""
    for m in LOCAL_LADDER:
        if m["need"] <= gb + 0.3:
            return m
    return LOCAL_LADDER[-1]


def _ladder_text():
    return "; ".join(f"{m['need']:g}+ GB: {m['tag']}" for m in LOCAL_LADDER)


class _Stalled(Exception):
    """The local model produced nothing for too long ('first' token or mid-answer 'idle')."""

    def __init__(self, phase, seconds):
        super().__init__(f"{phase} {seconds}")
        self.phase, self.seconds = phase, seconds


class _ThinkLimit(Exception):
    """The model was still thinking when the thinking limit ran out."""

    def __init__(self, tokens, seconds):
        super().__init__(f"thinking {seconds:.0f} s")
        self.tokens, self.seconds = tokens, seconds


def _ollama_stream(url, body, idle, think_limit=0, label="The model", first=None):
    """POST to Ollama and read its answer as it is written (one JSON object per line).

    Reading the stream is what makes slow models usable: the timeout only fires when nothing
    arrives for `idle` seconds (the first token gets longer — the model may be loading), the
    status line shows the thinking as it happens, and thinking that runs past `think_limit`
    seconds can be cut off by closing the connection (Ollama stops generating when the
    client goes away). Returns Ollama's final object, with the whole message put together."""
    u = urllib.parse.urlsplit(url)
    secure = u.scheme.lower() == "https"
    first = first or max(idle, 600)
    try:
        if secure:
            conn = http.client.HTTPSConnection(u.hostname, u.port or 443, timeout=15,
                                               context=_ssl_context())
        else:
            conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=15)
        conn.request("POST", u.path or "/", json.dumps(dict(body, stream=True)).encode("utf-8"),
                     {"Content-Type": "application/json", "User-Agent": ASSET_UA})
    except (OSError, http.client.HTTPException) as e:
        raise _ConnFail(str(e) or type(e).__name__)
    try:
        conn.sock.settimeout(first)
        try:
            resp = conn.getresponse()
        except (socket.timeout, TimeoutError):
            raise _Stalled("first", first)
        except (OSError, http.client.HTTPException) as e:
            raise _ConnFail(str(e) or type(e).__name__)
        if resp.status >= 400:
            raise _HTTPFail(resp.status, resp.read().decode("utf-8", "replace")[:600])
        conn.sock.settimeout(idle)
        content, thinking, final = [], [], {}
        t0, t_note = time.time(), 0.0  # the first piece of text is announced straight away
        while True:
            try:
                line = resp.readline()
            except (socket.timeout, TimeoutError):
                raise _Stalled("idle", idle)
            except (OSError, http.client.HTTPException) as e:
                raise _ConnFail(str(e) or type(e).__name__)
            if not line:
                break
            try:
                part = json.loads(line)
            except ValueError:
                continue
            if part.get("error"):
                raise _HTTPFail(500, str(part["error"])[:600])
            m = part.get("message") or {}
            if m.get("thinking"):
                thinking.append(m["thinking"])
            if m.get("content"):
                content.append(m["content"])
            now = time.time()
            if now - t_note >= 1.0:
                t_note = now
                _note(f"{label} is " + (f"writing its answer ({len(content)} tokens)"
                                         if content else
                                         f"thinking ({now - t0:.0f} s, {len(thinking)} tokens)"))
            if thinking and not content and think_limit and now - t0 > think_limit:
                raise _ThinkLimit(len(thinking), now - t0)
            if part.get("done"):
                final = part
                break
        final = dict(final)
        final["message"] = {"role": "assistant", "content": "".join(content),
                            "thinking": "".join(thinking)}
        final.setdefault("eval_count", len(content) + len(thinking))
        final.setdefault("eval_duration", int((time.time() - t0) * 1e9))
        return final
    finally:
        _note("")
        conn.close()


def _runner_crashed(detail):
    """Ollama says its model process died, for a reason a fresh process might not hit again."""
    d = (detail or "").lower()
    return ("process has terminated" in d or "runner process" in d) and \
        "ecc" not in d and "out of memory" not in d


def _gpu_fault(detail, model):
    """A plain explanation when Ollama's error comes from the graphics card or its driver
    rather than from the request; '' if it's some other error."""
    d = (detail or "").lower()
    if "cuda" not in d and "process has terminated" not in d and "out of memory" not in d \
            and "vulkan" not in d and "metal" not in d:
        return ""
    raw = " ".join((detail or "").split())[:160]
    if "out of memory" in d:
        return (f"'{model}' doesn't fit in this computer's graphics memory right now (the "
                "card ran out of memory while loading or running it). Close other programs "
                "that use the GPU, lower 'Context window' in the add-on preferences, or use a "
                f"smaller model — Test connections names one that fits. [{raw}]")
    if "ecc" in d:
        return (f"The graphics card reported a memory fault while running '{model}', and "
                "Ollama's model process crashed (CUDA: uncorrectable ECC error). This comes "
                "from the card or its driver, not from your request or from V12. What to do: "
                "1) restart the computer — this error normally stays until the card is "
                "reset; 2) if it comes back, remove any GPU overclock or undervolt, check the "
                "card isn't overheating, and update the NVIDIA driver; 3) try a smaller model "
                "(set Local model to qwen3.5:9b): if that runs and the big one doesn't, the "
                "card's memory is the likely cause, and a memory test of the card (e.g. "
                f"OCCT's VRAM test) will confirm it. [{raw}]")
    return (f"Ollama's model process crashed while running '{model}', twice in a row. This "
            "comes from Ollama, the graphics driver or the card, not from your request. "
            "Restart Ollama (or the computer), update Ollama and the graphics driver, and if "
            f"it keeps happening try a smaller model. [{raw}]")


def ollama_json(cfg, system, user, schema, images=None, usage=None, hard=False):
    """One structured-output call to the local model. Returns parsed JSON.
    images: list of base64 PNG strings (no data: prefix), for vision models.

    The context window is set explicitly: Ollama's default is small (often 4096 tokens), and
    when a prompt doesn't fit it silently cuts off the START of the prompt (the instructions)
    or stops the answer midway. Both are detected from Ollama's own counts and retried once
    with a bigger window.

    hard=True marks the calls that need real reasoning (splitting the request into steps,
    planning fixes, building an object from parts): with Thinking on 'Planning and fixes' the
    model thinks first on those, and answers straight away on the small ones."""
    url = cfg["ollama_url"] + "/api/chat"
    msg = {"role": "user", "content": user}
    if images:
        msg["images"] = list(images)
    ctx = int(cfg.get("ollama_ctx") or 16384)
    body = {
        "model": cfg["ollama_model"],
        "messages": [{"role": "system", "content": system}, msg],
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": ctx},
        "keep_alive": cfg["keep_alive"],
    }
    mode = cfg.get("local_think", "HARD")
    think = mode == "ALL" or (mode == "HARD" and hard)
    if cfg["ollama_model"] not in _NO_THINK_SWITCH:
        body["think"] = think
    if usage is not None and think:
        usage["llm_thought"] = usage.get("llm_thought", 0) + 1

    model = cfg["ollama_model"]
    timeout = cfg["llm_timeout"]

    def post():
        if cfg.get("ollama_stream"):
            return _ollama_stream(url, body, timeout,
                                  int(cfg.get("think_limit") or 0) if body.get("think") else 0,
                                  label=model)
        return _http_json("POST", url, body, timeout=timeout)

    def call():
        try:
            try:
                return post()
            except _HTTPFail as e:
                if e.code == 400 and "think" in e.detail.lower() and "think" in body:
                    body.pop("think")  # model doesn't support the think switch
                    _NO_THINK_SWITCH.add(model)
                    return post()
                if e.code == 500 and _runner_crashed(e.detail):
                    # Ollama's model process died. It starts a fresh one on the next request,
                    # so one more try often works — except after a GPU memory fault, which
                    # stays until the card is reset (see _gpu_fault).
                    _note(f"{model} crashed inside Ollama; trying once more")
                    time.sleep(1.0)
                    return post()
                if images and e.code in (400, 500) and e.code != 404 and "images" in msg:
                    msg.pop("images", None)  # model can't take images: continue text-only
                    return post()
                raise
            except _ThinkLimit as e:
                # Still thinking when the limit ran out: ask again for the answer itself.
                body["think"] = False
                if usage is not None:
                    usage["llm_out_tokens"] = usage.get("llm_out_tokens", 0) + e.tokens
                    usage["llm_gen_s"] = usage.get("llm_gen_s", 0.0) + e.seconds
                    usage["llm_fallbacks"] = sorted(set(usage.get("llm_fallbacks", [])) |
                                                    {"thinking cut short"})
                return post()
        except _HTTPFail as e:
            if e.code == 404:
                raise ServiceError(f"Ollama doesn't have the model '{model}'. "
                                   f"In PowerShell run:  ollama pull {model}")
            fault = _gpu_fault(e.detail, model)
            if fault:
                raise ServiceError(fault)
            raise ServiceError(f"Ollama error {e.code}: {e.detail}")
        except _Stalled as e:
            slow = ("Test connections shows how much of the model is on the GPU; if part of it "
                    "is on the CPU, a smaller model or a smaller context window will be much "
                    "faster.")
            if e.phase == "first":
                raise ServiceError(f"'{model}' didn't start answering within {e.seconds} s. "
                                   f"It may not fit this computer's memory. {slow}")
            raise ServiceError(f"'{model}' stopped producing text for {e.seconds} s in the "
                               f"middle of an answer. {slow}")
        except _ThinkLimit:
            raise ServiceError(f"'{model}' kept thinking past the thinking limit twice. Set "
                               "Thinking to 'Off' for this model.")
        except _ConnFail as e:
            if str(e) == "timed out":  # only without streaming: the whole answer has a deadline
                raise ServiceError(
                    f"'{model}' was still working when the planner timeout ({timeout} s) ran "
                    "out — Ollama is running, the model is just slow here. Turn on 'Stream "
                    "answers' in the add-on preferences (then only a stalled model times "
                    "out), or raise 'Planner timeout'.")
            raise ServiceError(f"Can't reach Ollama at {cfg['ollama_url']} ({e}). "
                               "Is Ollama running? Start it from the Start menu.")

    retried_ctx = False
    for attempt in range(3):
        r = call()
        n_in, n_out = int(r.get("prompt_eval_count") or 0), int(r.get("eval_count") or 0)
        stopped = r.get("done_reason") or ""
        content = (r.get("message") or {}).get("content", "").strip()
        if content.startswith("```"):
            content = content.strip("`").split("\n", 1)[-1]
        if usage is not None:
            usage["llm_prompt_max"] = max(usage.get("llm_prompt_max", 0), n_in)
            usage["llm_ctx"] = body["options"]["num_ctx"]
            usage["llm_out_tokens"] = usage.get("llm_out_tokens", 0) + n_out
            usage["llm_gen_s"] = usage.get("llm_gen_s", 0.0) + \
                float(r.get("eval_duration") or 0) / 1e9
            usage["llm_load_s"] = usage.get("llm_load_s", 0.0) + \
                float(r.get("load_duration") or 0) / 1e9
        cut_input = n_in >= body["options"]["num_ctx"] - 8
        cut_output = stopped == "length"
        try:
            data = json.loads(content)
        except ValueError:
            data = None
        if data is not None and not cut_input:
            return data
        if (cut_input or cut_output) and not retried_ctx and \
                body["options"]["num_ctx"] < OLLAMA_CTX_MAX:
            body["options"]["num_ctx"] = min(OLLAMA_CTX_MAX, body["options"]["num_ctx"] * 2)
            retried_ctx = True
            continue  # one retry with twice the room (Ollama reloads the model for this)
        if data is None and not (cut_input or cut_output) and body.get("think"):
            body["think"] = False  # thought, then answered in prose: ask again without thinking
            if usage is not None:
                usage["llm_fallbacks"] = sorted(set(usage.get("llm_fallbacks", [])) |
                                                {"no thinking"})
            continue
        if cut_input or cut_output:
            raise ServiceError(
                f"The local model ran out of room: its context window "
                f"({body['options']['num_ctx']:,} tokens) filled up with a {n_in:,}-token prompt "
                f"and {n_out:,} tokens of answer, so "
                + ("the start of V12's instructions was cut off" if cut_input else
                   "its answer was cut off midway") +
                ". Raise 'Context window' in the add-on preferences (if your GPU has room)"
                + (", or set Thinking to 'Off' — the thinking used up the room"
                   if body.get("think") else "") + ".")
        raise ServiceError(f"The local model returned something that isn't JSON "
                           f"({n_out} tokens, stopped: {stopped or 'unknown'}): {content[:200]}")


OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


# A typical request: the split into steps, arguments for ~3 steps, the checks and one fix
# plan with 4 views. Used only for the estimate shown by Test connections.
TYPICAL_TOKENS_IN, TYPICAL_TOKENS_OUT = 20_000, 3_000
THINKING_TOKENS = {"OFF": 0, "LOW": 2_000, "MEDIUM": 6_000, "HIGH": 15_000}
_MAX_TOKENS = {"OFF": 8_192, "LOW": 12_000, "MEDIUM": 20_000, "HIGH": 32_000}

# Schema keywords that some providers refuse in strict structured-output mode (Anthropic
# rejects length and range limits, for example). They're dropped for cloud models: every
# answer is validated and clamped by V12's own code afterwards anyway (coerce_args, slicing).
_UNPORTABLE = {"maxItems", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
               "minLength", "maxLength", "pattern", "format", "multipleOf", "minProperties",
               "maxProperties", "uniqueItems"}


def _portable_schema(schema):
    """A strict-mode schema every major provider accepts: objects closed and fully required,
    no length/range keywords, minItems only as 0 or 1."""
    if isinstance(schema, list):
        return [_portable_schema(v) for v in schema]
    if not isinstance(schema, dict):
        return schema
    out = {}
    for k, v in schema.items():
        if k in _UNPORTABLE:
            continue
        if k == "minItems":
            out[k] = min(v, 1) if isinstance(v, int) else v
        elif k == "properties" and isinstance(v, dict):
            out[k] = {name: _portable_schema(sub) for name, sub in v.items()}
        elif k in ("enum", "required", "description", "type", "const"):
            out[k] = v
        else:
            out[k] = _portable_schema(v)
    if out.get("type") == "object":
        out["additionalProperties"] = False
        out.setdefault("properties", {})
        out["required"] = list(out["properties"])
    return out


_strict_schema = _portable_schema  # older name, kept for tests and callers


def _extract_json(text):
    """The JSON object in a model's answer, even if it's wrapped in a code fence or a sentence
    (only happens in the last-resort mode without a schema)."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].strip()
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
    except ValueError:
        pass
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                esc = (c == "\\") and not esc
                if c == '"' and not esc:
                    in_str = False
                elif c != "\\":
                    esc = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        data = json.loads(text[start:i + 1])
                        if isinstance(data, dict):
                            return data
                    except ValueError:
                        pass
                    break
        start = text.find("{", start + 1)
    raise ValueError("no JSON object")


def openrouter_json(cfg, system, user, schema, usage=None, images=None):
    """One structured-output call to a cloud planner model on OpenRouter.

    Tries the strongest form first and steps down only when OpenRouter or the provider says
    no: strict JSON schema -> non-strict schema -> plain JSON mode with the schema in the
    instructions. Separately, the images are dropped if no provider for the model takes
    them, and the thinking setting is dropped if the model won't accept it. An answer cut
    off by the token limit is retried once with twice the room."""
    if not cfg["planner_key"]:
        raise ServiceError("The planner is set to OpenRouter but there's no OpenRouter key. "
                           "Paste one in the add-on preferences (an sk-or- key used for Jev "
                           "works too).")
    model = cfg["planner_model"]
    effort = cfg.get("planner_effort", "LOW")
    st_ = {"images": bool(images), "reasoning": True, "mode": "strict",
           "max_tokens": _MAX_TOKENS.get(effort, 12_000)}

    def user_content():
        if not st_["images"]:
            return user
        return [{"type": "text", "text": user}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b}}
            for b in images]

    def build():
        sys_text = system
        body = {"model": model, "max_tokens": st_["max_tokens"],
                "provider": {"require_parameters": True}, "usage": {"include": True}}
        if st_["mode"] == "object":
            sys_text += ("\n\nAnswer with ONE JSON object and nothing else. It must match this "
                         "JSON schema exactly:\n" + json.dumps(schema))
            body["response_format"] = {"type": "json_object"}
        else:
            body["response_format"] = {"type": "json_schema", "json_schema": {
                "name": "v12_plan", "strict": st_["mode"] == "strict",
                "schema": _portable_schema(schema)}}
        body["messages"] = [{"role": "system", "content": sys_text},
                            {"role": "user", "content": user_content()}]
        if st_["reasoning"]:
            if effort == "OFF":
                body["reasoning"] = {"enabled": False}
                body["temperature"] = 0
            else:
                # Thinking models need their default temperature, so none is sent.
                body["reasoning"] = {"effort": effort.lower(), "exclude": True}
        return body

    headers = {"Authorization": f"Bearer {cfg['planner_key']}", "X-Title": "V12 Assistant"}
    tried = []
    r = None
    for _ in range(8):
        body = build()
        try:
            r = _http_json("POST", OPENROUTER_CHAT_URL, body, headers=headers,
                           timeout=cfg["llm_timeout"])
        except _HTTPFail as e:
            d = (e.detail or "").lower()
            if e.code in (401, 403):
                raise ServiceError(f"OpenRouter rejected the planner key (HTTP {e.code}).")
            if e.code == 402:
                raise ServiceError("OpenRouter says the account is out of credit (HTTP 402).")
            if e.code == 429:
                raise ServiceError("OpenRouter rate limit reached — wait a moment and try "
                                   "again.")
            if "not a valid model" in d or "model not found" in d or "unknown model" in d:
                raise ServiceError(f"OpenRouter doesn't know the model '{model}'. Check the "
                                   "id on openrouter.ai/models (it looks like "
                                   "'anthropic/claude-sonnet-5.5').")
            if e.code not in (400, 404, 422):
                raise ServiceError(f"OpenRouter planner error {e.code}: {e.detail[:300]}")
            if st_["images"] and ("image" in d or "vision" in d or "modalit" in d
                                  or e.code == 404 and not tried):
                st_["images"] = False  # no provider takes images: continue text-only
                tried.append("text-only")
                if usage is not None:
                    usage["llm_images_dropped"] = True
                continue
            if st_["reasoning"] and any(w in d for w in ("reasoning", "thinking", "effort",
                                                         "temperature")):
                st_["reasoning"] = False  # model won't take this thinking setting
                tried.append("default thinking")
                continue
            if st_["mode"] != "object":
                st_["mode"] = "loose" if st_["mode"] == "strict" else "object"
                tried.append(st_["mode"])
                continue
            if st_["reasoning"]:
                st_["reasoning"] = False
                tried.append("default thinking")
                continue
            if e.code == 404:
                raise ServiceError(f"OpenRouter has no provider for '{model}' that supports "
                                   f"the JSON output V12 needs (HTTP 404): {e.detail[:200]}. "
                                   "Pick another cloud model in the add-on preferences.")
            raise ServiceError(f"OpenRouter planner error {e.code}: {e.detail[:300]}")
        except _ConnFail as e:
            raise ServiceError(f"Can't reach OpenRouter ({e}).")
        if usage is not None:
            u = r.get("usage") or {}
            usage["llm_cost"] = usage.get("llm_cost", 0.0) + float(u.get("cost") or 0.0)
            usage["llm_tokens"] = usage.get("llm_tokens", 0) + int(u.get("total_tokens") or 0)
            usage["llm_model"] = r.get("model") or model
            if tried:
                usage["llm_fallbacks"] = sorted(set(usage.get("llm_fallbacks", [])) | set(tried))
        try:
            choice = r["choices"][0]
            content = (choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError):
            raise ServiceError(f"Unexpected OpenRouter response: {str(r)[:200]}")
        if (choice.get("finish_reason") or choice.get("native_finish_reason") or "") in \
                ("length", "max_tokens") and st_["max_tokens"] < 64_000:
            st_["max_tokens"] *= 2  # thinking or a long parts list used up the room
            tried.append("more room")
            continue
        try:
            return _extract_json(content)
        except ValueError:
            if st_["mode"] == "object" or not content:
                raise ServiceError(f"The planner model returned something that isn't JSON: "
                                   f"{content[:200] or '(empty answer)'}")
            st_["mode"] = "object"
            tried.append("object")
    raise ServiceError(f"The cloud planner '{model}' kept refusing V12's requests "
                       f"(tried: {', '.join(tried)}). Pick another cloud model.")


def _openrouter_model_info(cfg, model):
    """What OpenRouter says about a model: input kinds, structured-output support and the
    cheapest price among the providers that support it. None if it can't be read."""
    url = f"{OPENROUTER_MODELS_URL}/{urllib.parse.quote(model, safe='/:.-_')}/endpoints"
    headers = {"Authorization": f"Bearer {cfg['planner_key']}"} if cfg.get("planner_key") else {}
    try:
        data = (_http_json("GET", url, headers=headers, timeout=15) or {}).get("data") or {}
    except _HTTPFail as e:
        if e.code == 404:
            return {"missing": True}
        return None
    except (_ConnFail, ValueError):
        return None
    eps = [e for e in data.get("endpoints") or [] if isinstance(e, dict)]
    arch = data.get("architecture") or {}
    mods = arch.get("input_modalities") or []
    if not mods and isinstance(arch.get("modality"), str):
        mods = arch["modality"].split("->")[0].split("+")
    def params(e):
        return set(e.get("supported_parameters") or [])
    schema_eps = [e for e in eps if "structured_outputs" in params(e)]
    json_eps = [e for e in eps if "response_format" in params(e)]
    use = schema_eps or json_eps or eps
    def price(e, k):
        try:
            return float((e.get("pricing") or {}).get(k)) * 1e6
        except (TypeError, ValueError):
            return None
    prices = [(price(e, "prompt"), price(e, "completion")) for e in use]
    prices = [p for p in prices if None not in p]
    return {"missing": False, "name": data.get("name") or model, "images": "image" in mods,
            "providers": len(eps), "schema_providers": len(schema_eps),
            "json_providers": len(json_eps),
            "reasoning": any("reasoning" in params(e) for e in eps),
            "price": min(prices) if prices else None}


def _tiny_png(rgb, n=64):
    """A small solid-colour PNG, built without Blender: lets Test connections check that the
    planner really sees images."""
    raw = b"".join(b"\x00" + bytes(rgb) * n for _ in range(n))
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", n, n, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def _check_cloud_planner(cfg, report, lines):
    model = cfg["planner_model"]
    report(f"Checking the cloud planner ({model})…")
    info = _openrouter_model_info(cfg, model)
    if info and info.get("missing"):
        lines.append(("ERROR", f"OpenRouter doesn't know the model '{model}'. Check the id on "
                               "openrouter.ai/models, or pick a preset."))
        return
    if info:
        bits = []
        if info["schema_providers"]:
            bits.append(f"structured outputs on {info['schema_providers']} of "
                        f"{info['providers']} provider(s)")
        elif info["json_providers"]:
            bits.append("no strict structured outputs, only JSON mode (V12 will cope, but "
                        "plans may need retries)")
        else:
            bits.append("no JSON output support listed (V12 will try anyway)")
        bits.append("sees images" if info["images"] else "text only (won't see the views; Jev "
                                                          "still will)")
        if info["price"]:
            pin, pout = info["price"]
            think = THINKING_TOKENS.get(cfg.get("planner_effort", "LOW"), 0)
            est = (pin * TYPICAL_TOKENS_IN + pout * (TYPICAL_TOKENS_OUT + think)) / 1e6
            bits.append(f"${pin:.2f} / ${pout:.2f} per million tokens, so roughly "
                        f"${est:.3f} per typical request")
        lines.append(("OK" if info["schema_providers"] or info["json_providers"] else "ERROR",
                      f"Cloud planner {info['name']}: " + "; ".join(bits)))
    try:
        u = {"llm_calls": 0}
        if cfg.get("vision_planner", True) and (not info or info.get("images")):
            r = openrouter_json(
                cfg, "You look at pictures and answer in JSON.",
                "What colour fills this picture?",
                {"type": "object", "properties": {"colour": {
                    "type": "string", "enum": ["red", "green", "blue", "other"]}},
                 "required": ["colour"]}, u,
                images=[base64.b64encode(_tiny_png((220, 30, 30))).decode("ascii")])
            if u.get("llm_images_dropped"):
                seen = "answered, but without the picture (no provider took the image)"
            elif str(r.get("colour")).lower() == "red":
                seen = "answered and saw the test picture correctly"
            else:
                seen = f"answered, but misread the test picture ({r.get('colour')})"
        else:
            r = openrouter_json(cfg, "Reply with JSON.", "Is a cube a 3D shape?",
                                {"type": "object", "properties": {"answer": {"type": "boolean"}},
                                 "required": ["answer"]}, u)
            seen = f"answered {r.get('answer')}"
        how = f" (after: {', '.join(u['llm_fallbacks'])})" if u.get("llm_fallbacks") else ""
        lines.append(("OK", f"Planner: OpenRouter {u.get('llm_model', model)} {seen}{how} "
                            f"(≈${u.get('llm_cost', 0):.5f})"))
    except ServiceError as e:
        lines.append(("ERROR", str(e)))


def llm_json(cfg, system, user, schema, usage=None, images=None, hard=False):
    """The planner ("System Two"): local Ollama model or a cloud model on OpenRouter.
    images: optional base64 PNGs, sent only if the 'planner sees the views' option is on.
    hard: this call needs real reasoning (see ollama_json)."""
    if usage is not None:
        usage["llm_calls"] = usage.get("llm_calls", 0) + 1
    if images and not cfg.get("vision_planner", True):
        images = None
    extra = {"images": images} if images else {}
    if cfg.get("planner") == "OPENROUTER":
        return openrouter_json(cfg, system, user, schema, usage, **extra)
    return ollama_json(cfg, system, user, schema, usage=usage, hard=hard, **extra)


def jev_ask(cfg, state, questions, usage):
    """One TypeSafe System One call. Returns the `answers` map."""
    prov = cfg["jev_provider_name"]
    if not cfg["jev_key"]:
        raise ServiceError("No Jev API key. Paste your OpenRouter or TypeSafe key in Edit > "
                           "Preferences > Add-ons > V12 Assistant.")
    body = {"model": cfg["jev_model"], "state": state, "questions": questions}
    headers = {"Authorization": f"Bearer {cfg['jev_key']}"}
    if prov == "OpenRouter":
        headers["X-Title"] = "V12 Assistant"
    # OpenRouter serves Jev on two routes with the same format; if one has a server-side
    # failure (5xx / unreachable), try the other and remember whichever worked.
    urls = [cfg["jev_url"]]
    if prov == "OpenRouter" and not cfg.get("jev_url_overridden"):
        preferred = _JEV_ROUTE_CACHE.get("OpenRouter")
        urls = ([preferred] if preferred else []) + [u for u in OPENROUTER_JEV_ROUTES
                                                     if u != preferred]
    r, errors = None, []
    for url in urls:
        try:
            r = _http_json("POST", url, body, headers=headers,
                           timeout=90 if _has_images(state) else 30)
            if prov == "OpenRouter":
                _JEV_ROUTE_CACHE["OpenRouter"] = url
            break
        except _HTTPFail as e:
            route_problem = e.code >= 500 or e.code == 404
            if route_problem and url != urls[-1]:
                errors.append(f"{url} -> HTTP {e.code}")
                continue
            if e.code == 404 and errors and all("HTTP 404" in x for x in errors):
                _jev_http_error(prov, cfg, e, url)  # every route 404 -> wrong model name
            if route_problem and errors:
                raise ServiceError(f"{prov} is failing on every Jev route "
                                   f"({'; '.join(errors)}; {url} -> HTTP {e.code}: "
                                   f"{e.detail[:150]}). Try again later.")
            _jev_http_error(prov, cfg, e, url)
        except _ConnFail as e:
            if url != urls[-1]:
                errors.append(f"{url} -> {e}")
                continue
            raise ServiceError(f"Can't reach Jev at {url} ({e}).")
    return _jev_finish(r, usage)


def _has_images(state):
    return isinstance(state, list) and any(isinstance(x, dict) and x.get("type") == "image_url"
                                           for x in state)


OPENROUTER_JEV_ROUTES = ["https://openrouter.ai/api/alpha/decisions",
                         "https://openrouter.ai/api/v1/systemone"]
_JEV_ROUTE_CACHE = {}


def _jev_http_error(prov, cfg, e, url):
    if e.code in (401, 403):
        hint = ""
        if prov == "TypeSafe" and cfg["jev_key"].startswith("sk-or-"):
            hint = " This looks like an OpenRouter key — set Jev provider to OpenRouter or Auto."
        elif prov == "OpenRouter" and not cfg["jev_key"].startswith("sk-or-"):
            hint = " OpenRouter keys start with 'sk-or-' — is this a TypeSafe key?"
        raise ServiceError(f"{prov} rejected the API key (HTTP {e.code}).{hint}", e.code)
    if e.code == 402:
        raise ServiceError(f"{prov} says the account is out of credit (HTTP 402).", 402)
    if e.code == 404:
        raise ServiceError(f"{prov} doesn't know the model '{cfg['jev_model']}' or the "
                           f"endpoint {url} (HTTP 404): {e.detail[:200]}", 404)
    if e.code == 429:
        raise ServiceError(f"{prov} rate limit reached — wait a moment and try again.", 429)
    raise ServiceError(f"Jev error {e.code}: {e.detail}", e.code)


def _jev_finish(r, usage):
    usage["jev_calls"] += 1
    u = r.get("usage") or {}
    tokens = int(u.get("input_tokens", 0) or 0)
    usage["jev_tokens"] += tokens
    # OpenRouter reports the real cost; otherwise estimate at $0.042 per million input tokens
    usage["jev_cost"] = usage.get("jev_cost", 0.0) + float(
        u.get("cost") if u.get("cost") is not None else tokens * 0.042 / 1_000_000)
    answers = r.get("answers")
    if not isinstance(answers, dict):
        raise ServiceError(f"Unexpected Jev response: {str(r)[:200]}")
    return answers


def _choice_result(ans):
    probs = ans.get("probabilities") or {}
    conf = ans.get("confidence")
    if conf is None:
        conf = max(probs.values()) if probs else 0.0
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
    return ans.get("choice"), float(conf), [(k, float(v)) for k, v in top]


def _fmt_top(top):
    return ", ".join(f"{k} {v:.0%}" for k, v in top)


ASSET_UA = "V12-Assistant/0.8 (Blender add-on)"
