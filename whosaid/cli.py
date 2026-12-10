"""Audio in, safer transcript out.

    python -m whosaid.cli visit.mp3 --lang kn --out visit      # writes visit.md (to read) and visit.json (for scoring)
    python -m whosaid.cli visit.webm --lang hi --asr whisper --no-guard
    python -m whosaid.cli visit.m4a --lang kn --asr iisc_kn_ft     # our Kannada fine-tune
    python -m whosaid.cli visit.mp3 --lang hi --check --english    # drop text the audio did not cause, plus English column
    python -m whosaid.cli visit.mp3 --lang hi --acd 1 --check      # experiment only: contrastive decoding made things worse
Any format ffmpeg can read works (mp3, webm, m4a, ogg, wav, flac).
"""
import argparse, gc, json
from pathlib import Path
import librosa, numpy as np, torch
from .data import ROOT, SR
from . import models as M, pipeline as P, guard as G, turns as T, roles


def free(): gc.collect(); torch.cuda.empty_cache()


def transcribe(y, lang, asr="parrotlet", guard=True, with_roles=True, acd=0.0, english=False, check=False):
    fz = json.loads((ROOT / "config" / "frozen.json").read_text("utf8")) if (ROOT / "config" / "frozen.json").exists() else dict(params=G.DEFAULT, known={})
    dur = len(y) / SR
    m = M.Sortformer(); diar = m(y); del m; free()
    tt = T.turns(diar)
    m = M.Titanet(); E = m([y[int(t["start"] * SR): int(min(t["end"], t["start"] + 10) * SR)] for t in tt]) if tt else None; del m; free()
    m = M.OmniCTC(); lp = m.logprobs(y, lang); del m; free()
    s = M.Silero(); vr = s(y); vc = s(M.denoise(y)) if guard and fz["params"]["vad_src"] != "raw" else None
    rv = ROOT / "config" / "grounding_reverse.json"
    rv = json.loads(rv.read_text()) if check and rv.exists() else None
    m = M.WhisperFT(ROOT / "models" / asr, lang) if asr.startswith("iisc_") else M.Parrotlet(
        acd=acd, check=json.loads((ROOT / "config" / "grounding.json").read_text())["tau"] if check else None,
        check_rev=(rv["tau_rev"], rv["min_words"]) if rv else None) if asr == "parrotlet" else M.Whisper()
    cl = [y[int(max(0, t["start"] - .1) * SR): int((t["end"] + .1) * SR)] for t in tt]
    tx = m([c if len(c) > 1600 else np.pad(c, (0, 1600)) for c in cl], lang) if cl else []
    pre = [dict(action="remove", reason=d["reason"],
                speaker=tt[d["clip"]]["speaker"], start=round(tt[d["clip"]]["start"], 2), end=round(tt[d["clip"]]["end"], 2), text=d["text"])
           for d in getattr(m, "dropped", [])]
    del m; free()
    ev = P.build_evidence(lp, lang, diar, E, vr, vc)
    evd = G.evidence(P.place_words([{**t, "text": x} for t, x in zip(tt, tx)], ev, dur, lang), ev)
    kf = ROOT / "config" / f"known_{asr}.json"   # fine-tuned models: phrases they wrote on no-speech tuning clips
    known = fz["known"].get(asr) or (json.loads(kf.read_text("utf8")) if kf.exists() else [])
    words, log = G.apply(evd, fz["params"], frozenset(known), content=guard, owner=guard); log = pre + log
    lines = []
    for ph in G.phrases(words):
        l = dict(speaker=ph[0]["speaker"], start=round(ph[0]["start"], 2), end=round(ph[-1]["end"], 2), text=" ".join(w["raw"] for w in ph), status=ph[0]["status"])
        if l["status"] == "unsure_owner":
            q = T.span(diar, l["start"], l["end"]).mean(0); l["could_be"] = [f"S{i}" for i in np.argsort(-q)[:2] if q[i] > .1] or [l["speaker"]]
        lines.append(l)
    lines.sort(key=lambda l: l["start"])
    role = roles.label([(l["speaker"], l["text"]) for l in lines if l["status"] == "keep"]) if with_roles else {}
    for l in lines: l["role"] = role.get(l["speaker"], "unsure")
    if english and lines:
        from .translate import Translator
        m = Translator()
        for l, t in zip(lines, m([l["text"] for l in lines], lang)): l["english"] = t
        del m; free()
    return dict(language=lang, recogniser=asr + (f" + contrastive decoding (a={acd})" if acd else "") + (" + grounding checks (silence, reverse)" if check else ""), guard=guard, duration=round(dur, 2), roles=role, lines=lines, audit_log=log)


def to_markdown(r, name):
    def t(s): return f"{int(s // 60)}:{int(s % 60):02d}"
    def cell(x): return str(x).replace("|", "\\|").replace("\n", " ")
    lang = {"hi": "Hindi", "kn": "Kannada"}[r["language"]]
    rm = [x for x in r["audit_log"] if x["action"] == "remove"]
    n_check = sum(l["status"] == "unsure_content" for l in r["lines"]); n_owner = sum(l["status"] == "unsure_owner" for l in r["lines"])
    o = [f"# Transcript: {name}", "",
         f"**Language:** {lang} · **Speech model:** {r['recogniser']} · **Guard:** {'on' if r['guard'] else 'off'} · **Length:** {t(r['duration'])}", "",
         f"{len(r['lines'])} lines: {n_check} marked *check*, {n_owner} with speaker unsure. {len(rm)} removed by the guard.", "",
         "## Transcript", ""]
    en = any("english" in l for l in r["lines"])
    o += ["| Time | Speaker | Text | English (machine translation, unchecked) | Note |", "|---|---|---|---|---|"] if en else \
         ["| Time | Speaker | Text | Note |", "|---|---|---|---|"]
    for l in r["lines"]:
        who = l["role"] if l["role"] != "unsure" else l["speaker"]
        if l["status"] == "unsure_owner": who = "Speaker unsure (" + " or ".join(r["roles"].get(s, s) if r["roles"].get(s, "unsure") != "unsure" else s for s in l["could_be"]) + ")"
        note = "Check: may not have been said" if l["status"] == "unsure_content" else ""
        o.append(f"| {t(l['start'])} | {cell(who)} | {cell(l['text'])} | " + (f"{cell(l.get('english', ''))} | " if en else "") + f"{note} |")
    o += ["", f"## Removed by the guard ({len(rm)})", ""]
    o += (["| Time | Speaker | Text | Reason |", "|---|---|---|---|"] + [f"| {t(x['start'])} | {cell(x['speaker'])} | {cell(x['text'])} | {cell(x['reason'])} |" for x in rm]) if rm else ["Nothing removed."]
    return "\n".join(o) + "\n"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("audio"); a.add_argument("--lang", required=True, choices=["hi", "kn"]); a.add_argument("--asr", default="parrotlet", choices=["parrotlet", "whisper", "iisc_kn_ft", "iisc_hi_ft", "iisc_kn_ftn", "iisc_hi_ftn"])
    a.add_argument("--out"); a.add_argument("--no-guard", action="store_true"); a.add_argument("--no-roles", action="store_true")
    a.add_argument("--acd", type=float, default=0.0, help="Parrotlet only, experiment, NOT recommended: audio-contrastive decoding strength (0 = off). "
                   "On test data it raised no-speech inventions from 32 to 55 of 150 clips and Eka WER by 3 points")
    a.add_argument("--check", action="store_true", help="Parrotlet only: drop text the audio did not cause (silence and reverse grounding checks, config/grounding*.json)")
    a.add_argument("--english", action="store_true", help="add an English machine-translation column (reading aid, unchecked)"); a = a.parse_args()
    if (a.acd or a.check) and a.asr != "parrotlet": a.error("--acd and --check work with --asr parrotlet only")
    y, _ = librosa.load(a.audio, sr=SR, mono=True); r = transcribe(y, a.lang, a.asr, not a.no_guard, not a.no_roles, a.acd, a.english, a.check)
    o = Path(a.out or Path(a.audio).with_suffix(""))
    Path(f"{o}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8"); Path(f"{o}.md").write_text(to_markdown(r, Path(a.audio).name), "utf8")
    print(f"wrote {o}.md and {o}.json")


if __name__ == "__main__": main()
