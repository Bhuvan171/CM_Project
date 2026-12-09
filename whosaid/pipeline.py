"""Cached model outputs -> transcript words with times and owners -> evidence for the guard."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from .data import ROOT
from . import turns as T, align as A, guard as G, normalize as N

C = ROOT / "cache"


@lru_cache(4)
def chars(lang):
    from .models import script_vocab
    v = json.loads((ROOT / "models" / "omni_ctc" / "vocab.json").read_text("utf8"))
    return script_vocab(v, json.loads((ROOT / "models" / "omni_ctc" / "config.json").read_text())["pad_token_id"], lang)[1]


def npy(p): return np.load(p) if p.exists() else None


def diar_var(plan): return plan.split(".")[1] if plan[0] == "B" else "raw"


def build_evidence(lp, lang, P, E, vad_raw, vad_clean):
    """Everything the guard looks at, from raw model outputs."""
    ch = chars(lang); tt = T.turns(P) if P is not None else []; emb = None
    if E is not None and len(E) == len(tt) and len(tt):
        cent = {}
        for s in {t["speaker"] for t in tt}:
            # a speaker's reference voice = their longer turns with nobody else talking
            k = [i for i, t in enumerate(tt) if t["speaker"] == s and t["end"] - t["start"] >= 1.5 and
                 (T.span(P, t["start"], t["end"]) > .5).sum(1).mean() < 1.3]
            if k: c = E[k].mean(0); cent[s] = c / (np.linalg.norm(c) + 1e-9)
        emb = dict(turns=tt, E=E, cent=cent)
    wit = [{**w, "w": N.normalize(w["w"], lang)} for w in A.greedy(lp, ch)]   # same spelling rules as everyone else
    return dict(lp=lp, chars=ch, witness=[w for w in wit if w["w"]], diar=P, turns=tt, emb=emb, vad_raw=vad_raw, vad_clean=vad_clean)


def load_evidence(it, plan):
    v, i = diar_var(plan), f"{it['id']}.npy"
    return build_evidence(np.load(C / "ctc" / i).astype(np.float32), it["lang"], npy(C / f"diar.{v}" / i), npy(C / f"emb.{v}" / i),
                          npy(C / "vad.raw" / i), npy(C / "vad.clean" / i))


def segments(it, asr, plan, ev):
    """Recogniser output for one plan. The CTC model needs no separate run: its words are read off the cache."""
    if asr == "omni":
        tt = T.fixed_chunks(it["duration"]) if plan == "A" else T.ref_turns(it["ref"]) if plan == "O" and it["n_spk"] else [] if plan == "O" else T.turns(ev["diar"])
        return [{**t, "text": " ".join(w["w"] for w in ev["witness"] if t["start"] - .1 <= (w["start"] + w["end"]) / 2 < t["end"] + .1)} for t in tt]
    return json.loads((C / "asr" / asr / plan / f"{it['id']}.json").read_text("utf8"))


def place_words(segs, ev, dur, lang):
    out = []
    for k, s in enumerate(segs):
        for w in A.align(s["text"], ev["lp"], ev["chars"], max(0, s["start"] - .1), min(dur, s["end"] + .1), lang):
            w["seg"] = k
            w["speaker"] = s["speaker"] or (T.owner_at(ev["diar"], ev["turns"], w["start"], w["end"]) if ev["diar"] is not None else "S0")
            out.append(w)
    return out


def words_for(it, asr, plan, ev): return place_words(segments(it, asr, plan, ev), ev, it["duration"], it["lang"])


def to_segments(words):
    """Words -> one entry per word for the scorer."""
    return [dict(speaker=w["speaker"], start=w["start"], end=max(w["end"], w["start"] + .02), words=w["w"], status=w.get("status", "keep")) for w in words]
