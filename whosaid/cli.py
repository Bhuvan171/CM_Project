"""Audio in, safer transcript out.

    python -m whosaid.cli visit.wav --lang kn --out visit      # writes visit.json, visit.txt
    python -m whosaid.cli visit.wav --lang hi --asr whisper --no-guard
    python -m whosaid.cli visit.m4a --lang kn --asr iisc_kn_ft     # our Kannada fine-tune
"""
import argparse, gc, json
from pathlib import Path
import librosa, numpy as np, torch
from .data import ROOT, SR
from . import models as M, pipeline as P, guard as G, turns as T, roles


def free(): gc.collect(); torch.cuda.empty_cache()


def transcribe(y, lang, asr="parrotlet", guard=True, with_roles=True):
    fz = json.loads((ROOT / "config" / "frozen.json").read_text("utf8")) if (ROOT / "config" / "frozen.json").exists() else dict(params=G.DEFAULT, known={})
    dur = len(y) / SR
    m = M.Sortformer(); diar = m(y); del m; free()
    tt = T.turns(diar)
    m = M.Titanet(); E = m([y[int(t["start"] * SR): int(min(t["end"], t["start"] + 10) * SR)] for t in tt]) if tt else None; del m; free()
    m = M.OmniCTC(); lp = m.logprobs(y, lang); del m; free()
    s = M.Silero(); vr = s(y); vc = s(M.denoise(y)) if guard and fz["params"]["vad_src"] != "raw" else None
    m = M.WhisperFT(ROOT / "models" / asr, lang) if asr.startswith("iisc_") else {"parrotlet": M.Parrotlet, "whisper": M.Whisper}[asr]()
    cl = [y[int(max(0, t["start"] - .1) * SR): int((t["end"] + .1) * SR)] for t in tt]
    tx = m([c if len(c) > 1600 else np.pad(c, (0, 1600)) for c in cl], lang) if cl else []; del m; free()
    ev = P.build_evidence(lp, lang, diar, E, vr, vc)
    evd = G.evidence(P.place_words([{**t, "text": x} for t, x in zip(tt, tx)], ev, dur, lang), ev)
    kf = ROOT / "config" / f"known_{asr}.json"   # fine-tuned models: phrases they wrote on no-speech tuning clips
    known = fz["known"].get(asr) or (json.loads(kf.read_text("utf8")) if kf.exists() else [])
    words, log = G.apply(evd, fz["params"], frozenset(known), content=guard, owner=guard)
    lines = []
    for ph in G.phrases(words):
        l = dict(speaker=ph[0]["speaker"], start=round(ph[0]["start"], 2), end=round(ph[-1]["end"], 2), text=" ".join(w["raw"] for w in ph), status=ph[0]["status"])
        if l["status"] == "unsure_owner":
            q = T.span(diar, l["start"], l["end"]).mean(0); l["could_be"] = [f"S{i}" for i in np.argsort(-q)[:2] if q[i] > .1] or [l["speaker"]]
        lines.append(l)
    lines.sort(key=lambda l: l["start"])
    role = roles.label([(l["speaker"], l["text"]) for l in lines if l["status"] == "keep"]) if with_roles else {}
    for l in lines: l["role"] = role.get(l["speaker"], "unsure")
    return dict(language=lang, recogniser=asr, guard=guard, duration=round(dur, 2), roles=role, lines=lines, audit_log=log)


def to_text(r):
    o = []
    for l in r["lines"]:
        who = l["role"] if l["role"] != "unsure" else l["speaker"]
        if l["status"] == "unsure_owner": who = "SPEAKER UNSURE (" + " or ".join(r["roles"].get(s, s) if r["roles"].get(s, "unsure") != "unsure" else s for s in l["could_be"]) + ")"
        o.append(f"[{l['start']:7.2f}] {who}: {l['text']}" + ("   [CHECK: may not have been said]" if l["status"] == "unsure_content" else ""))
    rm = [x for x in r["audit_log"] if x["action"] == "remove"]
    o += ["", f"--- removed: {len(rm)} ---"] + [f"[{x['start']:7.2f}] {x['speaker']}: {x['text']}   ({x['reason']})" for x in rm]
    return "\n".join(o)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("audio"); a.add_argument("--lang", required=True, choices=["hi", "kn"]); a.add_argument("--asr", default="parrotlet", choices=["parrotlet", "whisper", "iisc_kn_ft", "iisc_hi_ft", "iisc_kn_ftn", "iisc_hi_ftn"])
    a.add_argument("--out"); a.add_argument("--no-guard", action="store_true"); a.add_argument("--no-roles", action="store_true"); a = a.parse_args()
    y, _ = librosa.load(a.audio, sr=SR, mono=True); r = transcribe(y, a.lang, a.asr, not a.no_guard, not a.no_roles)
    o = Path(a.out or Path(a.audio).with_suffix("")); t = to_text(r)
    Path(f"{o}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8"); Path(f"{o}.txt").write_text(t, "utf8"); print(t)


if __name__ == "__main__": main()
