"""Fine-tune a language's IISc Whisper on real DiarBench conversations (option B), keeping a held-out part untouched.

    python scripts/09_finetune.py split --lang kn     # writes config/finetune_<lang>.json once (refuses to overwrite)
    python scripts/09_finetune.py train --lang kn     # models/iisc_<lang>_ft, best epoch chosen on the dev part

Rules fixed before training:
  * Only DiarBench recordings in the old "test" part are split; whole source recordings go to one side.
  * At least 1 h and at least 10 source recordings are held out and never trained on. The old "dev" part is never trained on either:
    it picks the epoch and supplies the guard's list of known invented phrases. The guard's locked settings are reused unchanged.
  * Primary test: on the held-out part, system B (speakers first) with the fine-tuned model has lower tcpWER than with the
    untrained model, 95% interval of the paired difference (resampling source recordings) entirely below 0.
"""
import argparse, importlib, json, math, os, random, sys, time
from pathlib import Path
import numpy as np, torch
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from whosaid.data import ROOT, SR, load_items, load_audio
from whosaid import normalize as N

BASE = {"kn": "vasista22/whisper-kannada-medium", "hi": "vasista22/whisper-hindi-medium"}
SEED = 20261209


def cfg_path(lang): return ROOT / "config" / f"finetune_{lang}.json"


def split(lang, hold_h=1.0):
    p = cfg_path(lang)
    if p.exists(): sys.exit(f"{p} exists; the split is fixed")
    it = [i for i in load_items("diarbench") if i["lang"] == lang]
    pool = [i for i in it if i["split"] == "test"]; groups = sorted({i["group"] for i in pool}); random.Random(SEED).shuffle(groups)
    held, h = [], 0.0
    for g in groups:
        if h >= hold_h * 3600 and len(held) >= 10: break          # at least 1 h and at least 10 source recordings
        held.append(g); h += sum(i["duration"] for i in pool if i["group"] == g)
    ho = [i["id"] for i in pool if i["group"] in held]; tr = [i["id"] for i in pool if i["group"] not in held]
    dev = [i["id"] for i in it if i["split"] == "dev"]
    hours = lambda ids: round(sum(i["duration"] for i in it if i["id"] in ids) / 3600, 2)
    c = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), lang=lang, base=BASE[lang], seed=SEED, train=tr, heldout=ho, dev=dev,
             hours=dict(train=hours(tr), heldout=hours(ho), dev=hours(dev)), groups=dict(train=len(groups) - len(held), heldout=len(held)),
             rules=__doc__.split("Rules fixed before training:")[1].strip())
    p.write_text(json.dumps(c, ensure_ascii=False, indent=1), "utf8"); print({k: c[k] for k in ("hours", "groups")})


def turns_of(ids, max_ovl=0.3):
    """(audio clip, target text) for each reference turn: 0.4-30 s, mostly free of other speakers."""
    out = []
    for it in [i for s in ("diarbench",) for i in load_items(s) if i["id"] in set(ids)]:
        y = load_audio(it["audio"]); ref = it["ref"]
        for k, s in enumerate(ref):
            d = s["end"] - s["start"]; txt = N.normalize(s["words"], it["lang"])
            if not (0.4 <= d <= 29.5) or not txt: continue
            ov = sum(max(0, min(s["end"], o["end"]) - max(s["start"], o["start"])) for j, o in enumerate(ref) if j != k)
            if ov / d > max_ovl: continue
            out.append((y[int(max(0, s["start"] - .1) * SR): int((s["end"] + .1) * SR)], txt, it["id"]))
    return out


def negatives(n=300):
    """No-speech clips with empty transcripts, so the model learns it may write nothing.

    Built with the ClinicMix generator's own sound maker, from TUNING-side source files only (ESC-50 folds 1-2,
    every 4th MUSAN file, synthetic beeps, fans, room tone), with a fresh seed. Test-side sound files are never used.
    Half are short (0.5-8 s, like a falsely detected speaker turn), half long (8-28 s, like a transcribe-first chunk).
    """
    G = importlib.import_module("03_make_clinicmix"); nz = G.Noise(); r = np.random.default_rng([SEED, 7]); out = []
    for k in range(n):
        t = G.TYPES[k % len(G.TYPES)]; m = int((r.uniform(.5, 8) if k % 2 else r.uniform(8, 28)) * SR)
        y = G.event(t, m, "dev", r, nz) * r.uniform(.2, .7) + G.room_tone(m, r) * 10 ** (r.uniform(-60, -40) / 20)
        if t != "silence" and r.random() < .5: y += G.fan(m, r) * 10 ** (r.uniform(-45, -30) / 20)
        out.append(((y / max(1, np.abs(y).max() / .95)).astype(np.float32), "", f"neg_{t}_{k:03d}"))
    return out


def train(lang, epochs=5, lr=1e-5, bs=16, micro=int(os.environ.get("FT_MICRO", 8)), neg=int(os.environ.get("FT_NEG", 0))):
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from whosaid.models import WhisperFT
    c = json.loads(cfg_path(lang).read_text("utf8")); src = ROOT / "models" / f"iisc_{lang}"; dst = ROOT / "models" / f"iisc_{lang}_ft"
    torch.manual_seed(SEED); random.seed(SEED)
    tr, dv = turns_of(c["train"]), turns_of(c["dev"])
    if neg: tr += negatives(neg); dst = ROOT / "models" / f"iisc_{lang}_ftn"; print("plus", neg, "no-speech clips with empty transcripts", flush=True)
    if os.environ.get("FT_SMOKE"): tr, dv, epochs, dst = tr[:48], dv[:16], 1, ROOT / "cache" / "ft_smoke"
    print("train turns", len(tr), round(sum(len(a) for a, *_ in tr) / SR / 3600, 2), "h; dev turns", len(dv), flush=True)
    proc = WhisperProcessor.from_pretrained(src); m = WhisperForConditionalGeneration.from_pretrained(src, attn_implementation="sdpa").cuda()
    m.config.use_cache = False; m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})   # the saved model uses plain attention: about 40 GB at batch 16
    m.config.apply_spec_augment, m.config.mask_time_prob, m.config.mask_feature_prob = True, 0.05, 0.05
    prompt = WhisperFT.prompt_ids(proc, lang)                       # <|startoftranscript|><|kn|><|transcribe|><|notimestamps|>
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * math.ceil(len(tr) / bs); warm = max(1, steps // 10)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))

    def dev_wer():
        from whosaid.score import wer_stats
        m.eval(); f = WhisperFT(None, lang, model=m, proc=proc); hyp = f([a for a, *_ in dv]); m.train()
        e = n = 0
        for (a, t, _), h in zip(dv, hyp):
            r, hw = t.split(), N.normalize(h, lang).split()
            d = np.arange(len(hw) + 1)
            for i, x in enumerate(r, 1):
                p = d.copy(); d[0] = i
                for j, z in enumerate(hw, 1): d[j] = min(p[j] + 1, d[j - 1] + 1, p[j - 1] + (x != z))
            e += d[-1]; n += len(r)
        return 100 * e / n

    best = dev_wer(); print("epoch 0 (untrained) dev WER", round(best, 2), flush=True); hist = [best]; best_ep = 0
    for ep in range(1, epochs + 1):
        random.shuffle(tr); m.train(); t0 = time.time(); tot = 0
        for k in range(0, len(tr), bs):
            b = tr[k:k + bs]
            x = proc.feature_extractor([a for a, *_ in b], sampling_rate=SR, return_tensors="pt").input_features.cuda()
            lab = [prompt + proc.tokenizer(t, add_special_tokens=False).input_ids[:440] + [proc.tokenizer.eos_token_id] for _, t, _ in b]
            L = max(map(len, lab)); ids = torch.tensor([l + [-100] * (L - len(l)) for l in lab]).cuda()
            dec_in = ids[:, :-1].clone(); dec_in[dec_in == -100] = proc.tokenizer.eos_token_id; tgt = ids[:, 1:].clone()
            tgt[:, : len(prompt) - 1] = -100                         # do not learn the prompt itself
            nt = (tgt != -100).sum().item()
            for j in range(0, len(b), micro):                         # same update as batch `bs`, in pieces of `micro`
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(input_features=x[j:j + micro], decoder_input_ids=dec_in[j:j + micro]).logits
                    loss = torch.nn.functional.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), tgt[j:j + micro].reshape(-1), ignore_index=-100, reduction="sum") / nt
                loss.backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        print("peak GPU GB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True); w = dev_wer(); hist.append(w); print(f"epoch {ep} loss {tot / math.ceil(len(tr) / bs):.3f} dev WER {w:.2f} ({time.time() - t0:.0f} s)", flush=True)
        if w < best: best, best_ep = w, ep; m.save_pretrained(dst, safe_serialization=True); proc.save_pretrained(dst)
    if best_ep == 0: m = WhisperForConditionalGeneration.from_pretrained(src); m.save_pretrained(dst, safe_serialization=True); proc.save_pretrained(dst)
    for f in ("generation_config.json",): (dst / f).write_text((src / f).read_text())
    (dst / "train_log.json").write_text(json.dumps(dict(negatives=neg, dev_wer_by_epoch=hist, best_epoch=best_ep, epochs=epochs, lr=lr, batch=bs, train_turns=len(tr), dev_turns=len(dv)), indent=1))
    print("TRAIN_DONE best epoch", best_ep, "dev WER", round(best, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["split", "train"]); ap.add_argument("--lang", required=True, choices=list(BASE)); ap.add_argument("--epochs", type=int, default=5)
    a = ap.parse_args(); split(a.lang) if a.cmd == "split" else train(a.lang, a.epochs)
