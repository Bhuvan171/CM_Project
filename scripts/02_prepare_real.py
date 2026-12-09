"""Convert the downloaded real datasets to items, and harvest the spelling glossary."""
import io, json, re, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, SR, save_items
from whosaid import normalize as N

D = ROOT / "data"
# 20% of source recordings are set aside for tuning. The listed ones were inspected by hand while debugging, so they
# can never be in the test set. Everything else is decided by a hash of the recording's name.
SEEN = {"hindi_001", "hindi_030", "hindi_038", "kannada_001", "kannada_008", "kannada_033", "kannada_057"}
def is_dev(group): return zlib.crc32(("split|" + group).encode()) % 5 == 0
MAX_SPK = 4  # limit of the diarizer; stated in the report


def write(raw, path):
    raw = raw["bytes"] if isinstance(raw, dict) else raw
    y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, y, SR)
    return len(y) / SR


def diarbench():
    items, gl = [], {}
    for lang, L in (("hi", "Hindi"), ("kn", "Kannada")):
        texts = []
        for f in sorted((D / "diarbench" / L).glob("*.parquet")):
            for r in pd.read_parquet(f).to_dict("records"):
                segs = [dict(speaker=s["speaker_id"], start=float(s["start_time"]), end=float(s["end_time"]),
                             words=s["transcript"]) for s in r["annotated_transcript"]]
                texts += [s["words"] for s in segs]
                if r["num_speakers"] > MAX_SPK: continue
                p = D / "wav" / "diarbench" / f"{r['sample_id']}.flac"
                dur = write(r["audio"], p)
                items.append(dict(id=r["sample_id"], set="diarbench", lang=lang, split="test", group=r["recording_id"],
                                  audio=str(p.relative_to(ROOT)), duration=dur, ref=segs, gaps=[],
                                  cond=r["dataset_type"], snr=None, n_spk=int(r["num_speakers"])))
        gl[lang] = N.harvest(texts)
        print(lang, "glossary", len(gl[lang]))
    (ROOT / "config" / "glossary.json").write_text(json.dumps(gl, ensure_ascii=False, indent=0, sort_keys=True), "utf8")
    seen = {i["group"] for i in items if i["id"] in SEEN}
    for i in items: i["split"] = "dev" if i["group"] in seen or is_dev(i["group"]) else "test"
    save_items("diarbench", items)


def humyn():
    items = []
    for f in sorted((D / "humyn" / "data").glob("*.parquet")):
        for r in pd.read_parquet(f).to_dict("records"):
            lang = {"hindi": "hi", "kannada": "kn", "hi": "hi", "kn": "kn"}.get(str(r["language"]).strip().lower())
            if not lang: continue
            tj = json.loads(r["transcript_json"])
            if isinstance(tj, dict): tj = next(v for v in tj.values() if isinstance(v, list))
            def g(s, *ks): return next(s[k] for k in ks if k in s)
            def sec(x):
                if isinstance(x, (int, float)): return float(x)
                try: return float(x)
                except ValueError:
                    t = 0.0
                    for q in str(x).replace(",", ".").split(":"): t = t * 60 + float(q)
                    return t
            segs = [dict(speaker=str(g(s, "speaker", "speaker_id", "speaker_label")),
                         start=sec(g(s, "start", "start_time", "start_timestamp")),
                         end=sec(g(s, "end", "end_time", "end_timestamp")),
                         words=str(g(s, "text", "transcript", "content"))) for s in tj]
            i = "humyn_" + re.sub(r"\W+", "_", Path(r["file_name"]).stem)
            p = D / "wav" / "humyn" / f"{i}.flac"
            dur = write(r["audio"], p)
            items.append(dict(id=i, set="humyn", lang=lang, split="dev", group=i, audio=str(p.relative_to(ROOT)),
                              duration=dur, ref=segs, gaps=[], cond="conversation", snr=None,
                              n_spk=len({s["speaker"] for s in segs})))
    save_items("humyn", items)


def eka():
    """Hindi demo consultations. No speaker labels are published, so this set scores words only."""
    items = []
    for f in sorted((D / "eka" / "hi").glob("*.parquet")):
        for r in pd.read_parquet(f).to_dict("records"):
            if r["recording_context"] != "conversation": continue
            i = "eka_" + re.sub(r"\W+", "_", r["session_id"][:13] + "_" + Path(r["file_name"]).stem)
            p = D / "wav" / "eka" / f"{i}.flac"
            dur = write(r["audio"], p)
            items.append(dict(id=i, set="eka", lang="hi", split="test", group=r["session_id"],
                              audio=str(p.relative_to(ROOT)), duration=dur,
                              ref=[dict(speaker="?", start=0.0, end=dur, words=r["text"])], gaps=[],
                              cond="demo consultation", snr=None, n_spk=None))
    save_items("eka", items)


if __name__ == "__main__":
    diarbench(); humyn(); eka()
