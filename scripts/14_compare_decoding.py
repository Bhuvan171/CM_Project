"""Transcribe one file transcribe-first (28 s chunks, no speaker detection) with plain Parrotlet and with the
decoding-time checks, side by side, into demo/decoding/<file>_decoding.md. For trying the methods on any clip, e.g. the no-speech
clip where plain Parrotlet writes a prescription:

    .venv/bin/python scripts/14_compare_decoding.py data/wav/nospeech/ns_test_silence_09.flac --lang hi
    .venv/bin/python scripts/14_compare_decoding.py my_recording.webm --lang kn --english
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, librosa
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, SR
from whosaid import models as M, turns as T

a = argparse.ArgumentParser(); a.add_argument("audio"); a.add_argument("--lang", required=True, choices=["hi", "kn"])
a.add_argument("--english", action="store_true", help="add English machine translation of the acd + check column"); a = a.parse_args()
tau = json.loads((ROOT / "config" / "grounding.json").read_text())["tau"]
y, _ = librosa.load(a.audio, sr=SR, mono=True); tt = T.fixed_chunks(len(y) / SR)
cl = [y[int(t["start"] * SR): int(t["end"] * SR)] for t in tt]; cl = [c if len(c) > 1600 else np.pad(c, (0, 1600)) for c in cl]
p = M.Parrotlet()
r0 = M.run_batches(cl, 8, lambda c: p._batch_acd(c, acd=0, scores=True))     # plain decoding (same text as the authors')
r1 = M.run_batches(cl, 8, lambda c: p._batch_acd(c, acd=1, scores=True))     # audio-contrastive decoding
del p; M.torch.cuda.empty_cache()
en = None
if a.english:
    from whosaid.translate import Translator
    en = Translator()([t if g >= tau else "" for t, g in r1], a.lang)
cell = lambda s: s.replace("|", "\\|").replace("\n", " ") or "–"
L = [f"# Decoding comparison: {Path(a.audio).name}", "",
     f"Transcribe-first, {len(tt)} chunk(s). Grounding = how much the audio raised the probability of the text over silent audio "
     f"(mean log-probability gain per token). The check drops text with grounding below {tau} (chosen on tuning data).", "",
     "| Time | Plain Parrotlet | Grounding | Plain + check | Contrastive (acd) | Grounding | acd + check |" + (" English (machine translation, unchecked) |" if en else ""),
     "|---|---|---|---|---|---|---|" + ("---|" if en else "")]
for i, (t, (x0, g0), (x1, g1)) in enumerate(zip(tt, r0, r1)):
    row = f"| {int(t['start'] // 60)}:{int(t['start'] % 60):02d} | {cell(x0)} | {g0:.2f} | {cell(x0 if g0 >= tau else '')} | {cell(x1)} | {g1:.2f} | {cell(x1 if g1 >= tau else '')} |"
    L.append(row + (f" {cell(en[i])} |" if en else ""))
o = ROOT / "demo" / "decoding" / (Path(a.audio).stem + "_decoding.md"); o.parent.mkdir(parents=True, exist_ok=True)
o.write_text("\n".join(L) + "\n", "utf8"); print("wrote", o)
