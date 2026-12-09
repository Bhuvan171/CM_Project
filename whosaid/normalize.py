"""Text clean-up so that spelling conventions are not counted as recognition errors.

Applied identically to reference and hypothesis, for every system.
  * `native(english)` / `word(8)` annotations in Indic DiarBench -> the native form
  * tags such as <noise> dropped, punctuation and zero-width characters dropped
  * Devanagari: nukta dropped, chandrabindu -> anusvara; Indic digits -> ASCII
  * English words in Latin script -> native spelling, using a glossary harvested from the
    DiarBench annotations (so "fever" and "फीवर" compare as equal). No model output is used.
"""
import json, re, unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

GLOSS = Path(__file__).resolve().parent.parent / "config" / "glossary.json"
ALT = re.compile(r"([^\s()]+)\s*\(([^()]*)\)")
TAG = re.compile(r"<[^<>]*>|\[[^\[\]]*\]")
DIG = {ord(c): str(i) for base in (0x0966, 0x0CE6) for i, c in enumerate(chr(base + k) for k in range(10))}


def harvest(texts):
    """english/number -> most frequent native spelling, from `native(english)` annotations."""
    c = defaultdict(Counter)
    for t in texts:
        for nat, eng in ALT.findall(TAG.sub(" ", t)):
            e, n = _basic(eng), _basic(nat)
            if e and n and len(e.split()) == 1 and len(n.split()) == 1 and re.fullmatch(r"[a-z0-9']+", e):
                c[e][n] += 1
    return {e: v.most_common(1)[0][0] for e, v in c.items()}


def _basic(t):
    t = unicodedata.normalize("NFC", t).translate(DIG).lower()
    t = unicodedata.normalize("NFD", t).replace("़", "")       # nukta
    t = unicodedata.normalize("NFC", t).replace("ँ", "ं")  # chandrabindu
    t = re.sub("[​-‏﻿]", "", t)
    t = re.sub(r"(?<=\d)[,](?=\d)", "", t)
    t = "".join(ch if (unicodedata.category(ch)[0] in "LMN" or ch == "'") else " " for ch in t)
    return " ".join(t.replace("'", "").split())


@lru_cache(None)
def glossary(lang):
    return json.loads(GLOSS.read_text("utf8")).get(lang, {}) if GLOSS.exists() else {}


def normalize(t, lang):
    t = TAG.sub(" ", t or "")
    t = ALT.sub(r"\1", t)
    t = re.sub(r"(?<=\w)-(?=\w)", "", t)
    g = glossary(lang)
    return " ".join(g.get(w, w) for w in _basic(t).split())


def words(t, lang):
    return normalize(t, lang).split()
