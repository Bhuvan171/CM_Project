"""Run each model once over the test audio and cache its raw output (cache/...). Resumable.

    python scripts/04_run_models.py STAGE [--sets clinicmix nospeech ...]
stages: clean | vad | ctc | diar | emb | asr --asr parrotlet|whisper --plan A|B.raw.raw|B.clean.raw|B.raw.clean|B.clean.clean|O
"""
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, SR, load_audio, load_items
from whosaid import turns as T

C = ROOT / "cache"


def wav(it, var): return load_audio(it["audio"] if var == "raw" else f"cache/clean/{it['id']}.flac")


def todo(items, path): return [i for i in items if not path(i).exists()]


def save_npy(p, a):
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_suffix(".tmp.npy"); np.save(t, a); t.rename(p)


def _clean(it):
    from whosaid.models import denoise
    p = C / "clean" / f"{it['id']}.flac"; t = p.with_suffix(".tmp.flac"); sf.write(t, denoise(load_audio(it["audio"])), SR); t.rename(p)


def _vad(a):
    it, var = a
    global _S
    try: _S
    except NameError:
        from whosaid.models import Silero
        _S = Silero()
    save_npy(C / f"vad.{var}" / f"{it['id']}.npy", _S(wav(it, var)).astype(np.float32))


def plan_turns(it, plan):
    if plan == "A": return T.fixed_chunks(it["duration"])
    if plan == "O": return T.ref_turns(it["ref"]) if it["n_spk"] else []
    return T.turns(np.load(C / f"diar.{plan.split('.')[1]}" / f"{it['id']}.npy"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--sets", nargs="+", default=["clinicmix", "nospeech", "humyn", "diarbench", "eka"])
    ap.add_argument("--asr"); ap.add_argument("--plan"); ap.add_argument("--var", default="raw"); ap.add_argument("--split"); ap.add_argument("--limit", type=int)
    ap.add_argument("--skip", help="config/finetune_<lang>.json: leave out its training recordings")
    a = ap.parse_args(); items = [i for s in a.sets for i in load_items(s) if not a.split or i["split"] == a.split][: a.limit]
    t0, st = time.time(), a.stage
    if st == "clean":
        (C / "clean").mkdir(parents=True, exist_ok=True); q = todo(items, lambda i: C / "clean" / f"{i['id']}.flac")
        with ThreadPoolExecutor(12) as ex: list(ex.map(_clean, q))
    elif st == "vad":
        q = [(i, a.var) for i in todo(items, lambda i: C / f"vad.{a.var}" / f"{i['id']}.npy")]
        if q:
            with ProcessPoolExecutor(8) as ex: list(ex.map(_vad, q, chunksize=4))
    elif st == "ctc":
        from whosaid.models import OmniCTC
        q = todo(items, lambda i: C / "ctc" / f"{i['id']}.npy"); m = OmniCTC() if q else None
        for n, i in enumerate(q):
            save_npy(C / "ctc" / f"{i['id']}.npy", m.logprobs(wav(i, "raw"), i["lang"]).astype(np.float16))
            if n % 50 == 0: print(st, n, len(q), round(time.time() - t0), flush=True)
    elif st == "diar":
        from whosaid.models import Sortformer
        q = todo(items, lambda i: C / f"diar.{a.var}" / f"{i['id']}.npy"); m = Sortformer() if q else None
        for n, i in enumerate(q):
            save_npy(C / f"diar.{a.var}" / f"{i['id']}.npy", m(wav(i, a.var)).astype(np.float32))
            if n % 50 == 0: print(st, n, len(q), round(time.time() - t0), flush=True)
    elif st == "emb":
        from whosaid.models import Titanet
        q = todo(items, lambda i: C / f"emb.{a.var}" / f"{i['id']}.npy"); m = Titanet() if q else None
        for i in q:   # voices are always compared on the original audio
            y = wav(i, "raw"); tt = T.turns(np.load(C / f"diar.{a.var}" / f"{i['id']}.npy"))
            E = m([y[int(t["start"] * SR): int(min(t["end"], t["start"] + 10) * SR)] for t in tt]) if tt else np.zeros((0, 192), np.float32)
            save_npy(C / f"emb.{a.var}" / f"{i['id']}.npy", E)
    elif st == "asr":
        from whosaid import models
        out = C / "asr" / a.asr / a.plan; out.mkdir(parents=True, exist_ok=True)
        q = todo(items, lambda i: out / f"{i['id']}.json"); var = a.plan.split(".")[2] if a.plan[0] == "B" else "raw"
        if a.skip: tr = set(json.loads(Path(a.skip).read_text("utf8"))["train"]); q = [i for i in q if i["id"] not in tr]
        ft = a.asr.split("_")[1] if a.asr.startswith("iisc_") else None     # iisc_<lang>[_ft]: one language only
        if ft: q = [i for i in q if i["lang"] == ft]
        m = (models.WhisperFT(ROOT / "models" / a.asr, ft) if ft else {"parrotlet": models.Parrotlet, "whisper": models.Whisper}[a.asr]()) if q else None
        for lang in ("hi", "kn"):
            ql = [i for i in q if i["lang"] == lang]
            for k in range(0, len(ql), 24):
                part = ql[k:k + 24]; clips, own = [], []; tts = [plan_turns(i, a.plan) for i in part]
                for j, (i, tt) in enumerate(zip(part, tts)):
                    y = wav(i, var)
                    for t in tt:
                        c = y[int(max(0, t["start"] - .1) * SR): int((t["end"] + .1) * SR)]
                        clips.append(c if len(c) > 1600 else np.pad(c, (0, 1600))); own.append(j)
                txt = m(clips, lang) if clips else []; segs = [[] for _ in part]
                for j, x in zip(own, txt): segs[j].append(x)
                for i, tt, s in zip(part, tts, segs):
                    (out / f"{i['id']}.json").write_text(json.dumps([{**t, "text": x} for t, x in zip(tt, s)], ensure_ascii=False), "utf8")
                print(a.asr, a.plan, lang, k + len(part), "/", len(ql), len(clips), "clips", round(time.time() - t0), "s", flush=True)
    print("DONE", " ".join(sys.argv[1:]), len(items), "items", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__": main()
