"""Test items. One item = {id, set, lang, split, group, audio, duration, ref, gaps, cond, snr, n_spk}.

ref   answer key: [{speaker, start, end, words}] (raw text, normalised at scoring time)
gaps  stretches that must produce no text: [{start, end, type}]
group unit for resampling in confidence intervals (a source recording or a generated conversation)
split "dev" = may be used to tune; "test" = only scored after config/frozen.json exists
"""
import io, json, re
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
ITEMS = ROOT / "data" / "items"
SR = 16000


def load_audio(p):
    y, sr = sf.read(ROOT / p, dtype="float32", always_2d=True)
    assert sr == SR, (p, sr)
    return y.mean(1)


def save_items(name, items):
    ITEMS.mkdir(parents=True, exist_ok=True)
    with open(ITEMS / f"{name}.jsonl", "w", encoding="utf8") as f:
        for it in items: f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(name, len(items), "items", round(sum(i["duration"] for i in items) / 3600, 2), "h")


def load_items(name):
    return [json.loads(l) for l in open(ITEMS / f"{name}.jsonl", encoding="utf8")]
