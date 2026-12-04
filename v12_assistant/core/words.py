"""Splitting text into comparable words, shared by the settings layer, Blender's
own commands and the model-library search.
"""

import re


_STOP = {"the", "a", "an", "of", "to", "on", "in", "its", "it", "for", "and", "is", "be", "set",
         "make", "change", "setting", "settings", "value", "option", "input", "modifier", "s",
         "this", "that", "with", "at", "by", "from", "turn", "use", "more", "less"}


def _tokens(text):
    out = []
    for w in re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).split():
        if w in _STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out
