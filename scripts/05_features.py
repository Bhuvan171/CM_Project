"""CPU: align words and compute the guard's evidence for every recogniser/plan. Cached as pickles in cache/evd."""
import argparse, pickle, sys, os
os.environ.setdefault("OMP_NUM_THREADS", "1")
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from whosaid.data import ROOT, load_items
from whosaid import pipeline as P, guard as G

OUT = ROOT / "cache" / "evd"


def job(a):
    it, jobs = a; torch.set_num_threads(1); n = 0
    for plan in sorted({p for _, p in jobs}, key=P.diar_var):
        ev = None
        for asr in [x for x, p in jobs if p == plan]:
            f = OUT / f"{asr}.{plan}" / f"{it['id']}.pkl"
            src = P.C / "asr" / asr / plan / f"{it['id']}.json"
            if f.exists() or (asr != "omni" and not src.exists()): continue
            ev = ev or P.load_evidence(it, plan); w = P.words_for(it, asr, plan, ev)
            f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".tmp"); t.write_bytes(pickle.dumps(G.evidence(w, ev))); t.rename(f); n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--sets", nargs="+", default=["clinicmix", "nospeech", "humyn", "diarbench", "eka"])
    ap.add_argument("--asr", nargs="+", default=["parrotlet", "whisper", "omni"]); ap.add_argument("--plans", nargs="+", default=["A", "B.raw.raw", "O"])
    a = ap.parse_args(); items = [i for s in a.sets for i in load_items(s)]; jobs = [(x, p) for x in a.asr for p in a.plans]
    with ProcessPoolExecutor(24) as ex: n = sum(ex.map(job, [(i, jobs) for i in items], chunksize=2))
    print("FEATURES_DONE", n)
