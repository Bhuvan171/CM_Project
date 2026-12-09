"""The guard. Input: words with times and an owner, plus cached evidence. Output: the same words with a
status, minus removed phrases, plus a log of every decision that was not "keep".

Was it really said?   voice detector  x  second listener
    "second listener hears it" = its own transcript of that stretch resembles the phrase, OR the phrase's characters fit
    the audio well when it is asked to place them (it often stays silent on faint speech that it can still confirm)
    both yes -> keep | both no -> remove | disagree -> unsure_content
    exception: voice but nothing heard by the second listener, and the phrase is a known invented
    phrase or a repetition loop -> remove
Who really said it?   people overlapping, or the voice not clearly closer to one speaker -> unsure_owner
"""
from collections import Counter
import numpy as np
from rapidfuzz import fuzz
from .turns import span

DEFAULT = dict(vad_src="raw", vad_on=0.5, voice_min=0.2, heard_min=0.25, sim_min=45.0, fit_min=-2.5,
               overlap_max=0.5, margin_min=0.05, act_margin_min=0.2)
GAP = 0.6          # a pause this long starts a new phrase
LOOP = 4           # same 1-4 word sequence this many times in a row = loop


def phrases(words):
    """Group consecutive words of one recogniser segment and owner, split at pauses."""
    out = []
    for w in words:
        if out and out[-1][-1]["seg"] == w["seg"] and out[-1][-1]["speaker"] == w["speaker"] and w["start"] - out[-1][-1]["end"] <= GAP:
            out[-1].append(w)
        else: out.append([w])
    return out


def is_loop(ws):
    for n in range(1, 5):
        run = 1
        for i in range(n, len(ws) - n + 1, n):
            run = run + 1 if ws[i:i + n] == ws[i - n:i] else 1
            if run >= LOOP: return True
    return False


def evidence(words, ev):
    """Measurements for each phrase. `ev`: vad_raw, vad_clean, diar, witness, emb (see pipeline.load_evidence)."""
    out, wit = [], ev["witness"]
    for ph in phrases(words):
        a, b = ph[0]["start"], max(w["end"] for w in ph); txt = " ".join(w["w"] for w in ph); f = {}
        for k in ("raw", "clean"):
            v = ev.get("vad_" + k)
            f["vad_" + k] = None if v is None else float((span(v, a - .1, b + .1, 0.032) > 0.5).mean())
        h = "".join(x["w"] for x in wit if x["end"] > a - .3 and x["start"] < b + .3); t = txt.replace(" ", "")
        f["heard"] = len(h) / max(len(t), 1)
        f["sim"] = float(fuzz.partial_ratio(t, h)) if h and t else 0.0
        f["score"] = float(np.mean([w["score"] for w in ph])); f["loop"] = is_loop(txt.split())
        P = ev["diar"]; s = int(ph[0]["speaker"][1:]) if ph[0]["speaker"][1:].isdigit() else None
        if P is not None and s is not None:
            q = span(P, a, b); f["overlap"] = float(((q > .5).sum(1) >= 2).mean())
            o = np.delete(q.mean(0), s); f["act_margin"] = float(q.mean(0)[s] - o.max())
            f["margin"] = voice_margin(ev["emb"], ph[0]["speaker"], a, b)
        else: f.update(overlap=0.0, act_margin=1.0, margin=None)
        out.append((ph, txt, a, b, f))
    return out


def voice_margin(emb, spk, a, b):
    """cos(turn, own speaker) - cos(turn, closest other speaker); None when there is nothing to compare."""
    if not emb or len(emb["cent"]) < 2 or spk not in emb["cent"]: return None
    best = max(((min(b, t["end"]) - max(a, t["start"]), i) for i, t in enumerate(emb["turns"]) if t["speaker"] == spk), default=(0, None))
    if best[0] <= 0: return None
    e = emb["E"][best[1]]; c = emb["cent"]
    return float(e @ c[spk] - max(e @ v for k, v in c.items() if k != spk))


def content_decision(f, txt, p, known):
    v = {"raw": f["vad_raw"], "clean": f["vad_clean"]}
    v = dict(raw=v["raw"], clean=v["clean"], either=max(v["raw"] or 0, v["clean"] or 0), both=min(v["raw"] or 0, v["clean"] or 0))[p["vad_src"]]
    voice = v >= p["voice_min"]; heard = (f["heard"] >= p["heard_min"] and f["sim"] >= p["sim_min"]) or f["score"] >= p["fit_min"]
    if voice and heard: return "keep", None
    if not voice and not heard: return "remove", "no voice detected and second listener heard nothing similar"
    if voice:
        if f["loop"]: return "remove", "repetition loop not heard by second listener"
        if txt in known: return "remove", "known invented phrase not heard by second listener"
        return "unsure_content", "second listener heard nothing similar"
    return "unsure_content", "no voice detected"


def owner_decision(f, p):
    if f["overlap"] >= p["overlap_max"]: return "people talking at once"
    if f["act_margin"] < p["act_margin_min"]: return "speaker detector undecided"
    if f["margin"] is not None and f["margin"] < p["margin_min"]: return "voice not clearly one speaker"
    return None


def apply(evd, p=DEFAULT, known=frozenset(), content=True, owner=True):
    words, log = [], []
    for ph, txt, a, b, f in evd:
        st, why = content_decision(f, txt, p, known) if content else ("keep", None)
        if st == "keep" and owner:
            o = owner_decision(f, p)
            if o: st, why = "unsure_owner", o
        if st != "keep":
            log.append(dict(action=st, reason=why, speaker=ph[0]["speaker"], start=round(a, 2), end=round(b, 2),
                            text=" ".join(w["raw"] for w in ph), evidence={k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()}))
        if st != "remove": words += [{**w, "status": st} for w in ph]
    return words, log


def build_phrase_list(outputs, min_count=2):
    """Phrases a recogniser produced on at least `min_count` different no-speech tuning clips."""
    c = Counter(t for o in outputs for t in {" ".join(w["w"] for w in ph) for ph in phrases(o)} if t)
    return {t: n for t, n in c.most_common() if n >= min_count}
