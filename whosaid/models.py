"""Thin wrappers around the off-the-shelf models. Nothing here is trained by us."""
import json, os, re, subprocess, tempfile
from pathlib import Path
import numpy as np, soundfile as sf, torch, librosa
from .data import ROOT, SR
from . import normalize as N

M = ROOT / "models"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LANG = {"hi": "hindi", "kn": "kannada", "en": "english"}


def batched(clips, bs):
    """Yield index batches, longest first, so batches have similar lengths; short clips go in bigger batches."""
    o = sorted(range(len(clips)), key=lambda i: -len(clips[i])); i = 0
    while i < len(o):
        n = bs * (1 if len(clips[o[i]]) > 12 * SR else 2 if len(clips[o[i]]) > 5 * SR else 3); yield o[i:i + n]; i += n


def run_batches(clips, bs, fn):
    """fn(list of clips) -> texts, over all clips. If the shared GPU is full, halve the batch; if one clip fails, wait and retry."""
    import time
    out = [""] * len(clips); q = list(batched(clips, bs)); waits = 0
    while q:
        b = q.pop(0); oom = False
        try:
            for i, t in zip(b, fn([clips[i] for i in b])): out[i] = t.strip() if isinstance(t, str) else t
        except torch.OutOfMemoryError: oom = True
        torch.cuda.empty_cache()
        if not oom: waits = 0; continue
        if len(b) > 1: q[:0] = [b[:len(b) // 2], b[len(b) // 2:]]
        else:
            waits += 1
            if waits > 90: raise RuntimeError("GPU stayed full for 30 minutes")
            time.sleep(20); q.insert(0, b)
    return out


def words(t, lang):
    """Words of a transcript line, tags such as <noise> removed (as in the evaluation scripts)."""
    return N.normalize(re.sub(r"<[^>]*>|\[[^\]]*\]", " ", t), lang).split()


class Parrotlet:
    """ekacare/parrotlet-a-2.5-pro. Same steps as the authors' `transcribe`, but batched.

    Every clip is padded to 30 s by the feature extractor, so all prompts have equal length.
    Clips over 30 s would be cut silently by the model; we refuse them instead.

    acd > 0 turns on audio-contrastive decoding (ours, see _batch_acd); acd = 0 is the authors' decoding, unchanged.
    check = tau turns on the grounding check (ours): a clip's text is dropped if the audio barely raised its probability
    over silent audio (see _batch_acd); dropped texts are kept in self.dropped for the audit log.
    check_rev = (tau_rev, min_words) adds the reverse check (ours): a line of at least min_words words is also dropped if it
    is about as likely from the same audio played backwards (see reverse_grounding). Both thresholds come from tuning data.
    """
    name = "parrotlet"

    def __init__(self, bs=8, acd=0.0, beta=0.1, check=None, check_rev=None):
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, WhisperFeatureExtractor
        p = M / "parrotlet"; self.bs = bs if not acd else max(1, bs // 2); self.acd, self.beta = acd, beta
        if acd: self.name = "parrotlet_acd"
        self.check, self.check_rev, self.dropped = check, check_rev, []
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True   # 2.7x faster, same text on 178 of 179 test clips
        self.fe = WhisperFeatureExtractor.from_pretrained(p / "encoder")
        # full precision, as in the authors' loader: half precision changed outputs on no-speech clips
        from transformers import WhisperConfig
        from transformers.models.whisper.modeling_whisper import WhisperEncoder
        from safetensors.torch import load_file
        self.enc = WhisperEncoder(WhisperConfig.from_pretrained(p / "encoder"))
        self.enc.load_state_dict(load_file(p / "encoder" / "model.safetensors"))
        self.enc = self.enc.to(DEV, torch.float32).eval()
        c = json.loads((p / "projector" / "config.json").read_text()); self.k = c["encoder_projector_ds_rate"]
        sd = torch.load(p / "projector" / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.l1 = torch.nn.Linear(c["encoder_dim"] * self.k, c["linear_hidden_dim"])
        self.l2 = torch.nn.Linear(c["linear_hidden_dim"], c["llm_dim"])
        self.l1.load_state_dict({k.split(".")[-1]: v for k, v in sd.items() if "linear1" in k})
        self.l2.load_state_dict({k.split(".")[-1]: v for k, v in sd.items() if "linear2" in k})
        self.l1, self.l2 = self.l1.to(DEV, torch.float32), self.l2.to(DEV, torch.float32)
        self.tok = AutoTokenizer.from_pretrained(p / "decoder")
        self.dec = AutoModelForCausalLM.from_pretrained(p / "decoder", torch_dtype=torch.float32).to(DEV).eval()
        pr = ("<bos><start_of_turn>user\nYou are transcriptionist. Transcribe the audio given to you in verbatim manner. "
              "It can be in any language in India.\n\n<|audio_bos|><audio><|audio_eos|> Transcribe this audio.<end_of_turn>\n<start_of_turn>model\n")
        ids = self.tok(pr, add_special_tokens=False)["input_ids"]; a = ids.index(self.tok.convert_tokens_to_ids("<audio>"))
        e = self.dec.get_input_embeddings()
        with torch.no_grad(): self.pre, self.post = (e(torch.tensor([x], device=DEV)) for x in (ids[:a], ids[a + 1:]))

    @torch.no_grad()
    def _embed(self, cl):
        """Prompt + audio as decoder input embeddings."""
        assert all(len(c) <= 30 * SR for c in cl)
        f = self.fe(cl, sampling_rate=SR, return_tensors="pt").input_features.to(DEV, torch.float32)
        h = self.enc(f).last_hidden_state; B, T, C = h.shape
        h = h[:, : T // self.k * self.k].reshape(B, T // self.k, C * self.k)
        h = self.l2(torch.relu(self.l1(h)))
        return torch.cat([self.pre.expand(B, -1, -1), h, self.post.expand(B, -1, -1)], 1)

    @torch.no_grad()
    def _batch(self, cl):
        x = self._embed(cl)
        g = self.dec.generate(inputs_embeds=x, attention_mask=torch.ones(x.shape[:2], dtype=torch.long, device=DEV),
                              max_new_tokens=256 if len(cl[0]) <= 15 * SR else 440, do_sample=False,
                              repetition_penalty=1.2, pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)
        return self.tok.batch_decode(g, skip_special_tokens=True)

    @torch.no_grad()
    def _batch_acd(self, cl, acd=None, scores=False):
        """Audio-contrastive decoding. Greedy, like _batch, but each next token is chosen by

            (1 + a) * log p(token | audio)  -  a * log p(token | silence)

        among tokens with p(token | audio) >= beta * max p(token | audio). Both branches see the same prompt and the same
        text written so far; only the audio differs. A token the decoder would write just as readily with silence in place
        of the audio comes from its language prior (here a medical model, MedGemma), not from what was said, and loses.
        The plausibility cut keeps it from picking tokens the audio does not support at all. Every clip is padded to 30 s,
        so the silent branch has exactly as many audio positions as the real one.
        a = 0 is plain greedy decoding with the same repetition penalty, i.e. the same text as _batch.

        scores=True also returns each clip's grounding: the mean over the tokens written (end token included) of
        log p(token | audio) - log p(token | silence), before the repetition penalty. Real speech scores ~3.7 on tuning
        data; Parrotlet's prescriptions written over silence score 0.2-0.3 (the audio contributed almost nothing).
        """
        a = self.acd if acd is None else acd
        if not hasattr(self, "_null"): self._null = self._embed([np.zeros(SR, np.float32)])
        B = len(cl); x = self._embed(cl); X = torch.cat([x, self._null.expand(B, -1, -1)])
        mask = torch.ones(X.shape[:2], dtype=torch.long, device=DEV); e = self.dec.get_input_embeddings()
        out = self.dec(inputs_embeds=X, attention_mask=mask, use_cache=True); kv = out.past_key_values
        eos, pad, cut = self.tok.eos_token_id, self.tok.pad_token_id, float(np.log(self.beta))
        gen = torch.empty(B, 0, dtype=torch.long, device=DEV); done = torch.zeros(B, dtype=torch.bool, device=DEV)
        gs = torch.zeros(B, device=DEV); gn = torch.zeros(B, device=DEV)
        for _ in range(256 if len(cl[0]) <= 15 * SR else 440):
            lg = out.logits[:, -1].float(); raw = lg.log_softmax(-1)
            if gen.shape[1]:          # repetition penalty 1.2 on tokens already written, as in transformers
                g2 = gen.repeat(2, 1); s = lg.gather(1, g2); lg = lg.scatter(1, g2, torch.where(s < 0, s * 1.2, s / 1.2))
            lr, ln = lg[:B].log_softmax(-1), lg[B:].log_softmax(-1)
            sc = ((1 + a) * lr - a * ln).masked_fill(lr < lr.max(-1, keepdim=True).values + cut, float("-inf"))
            nxt = torch.where(done, torch.full_like(done, pad, dtype=torch.long), sc.argmax(-1))
            live = (~done).float(); gn += live
            gs += live * (raw[:B].gather(1, nxt[:, None])[:, 0] - raw[B:].gather(1, nxt[:, None])[:, 0])
            gen = torch.cat([gen, nxt[:, None]], 1); done |= nxt == eos
            if done.all(): break
            mask = torch.cat([mask, torch.ones(2 * B, 1, dtype=torch.long, device=DEV)], 1)
            out = self.dec(inputs_embeds=e(nxt.repeat(2))[:, None], attention_mask=mask, past_key_values=kv, use_cache=True); kv = out.past_key_values
        txt = self.tok.batch_decode(gen, skip_special_tokens=True)
        return list(zip(txt, (gs / gn.clamp(min=1)).tolist())) if scores else txt

    @torch.no_grad()
    def _logp(self, x, texts):
        """Teacher-forced log-probability of each text (its tokens + the end token) after the prompt embeddings x.
        Raw log-softmax, no repetition penalty. Returns (sum, token count) per text."""
        ids = [self.tok(t, add_special_tokens=False)["input_ids"] + [self.tok.eos_token_id] for t in texts]
        B, L = len(ids), max(map(len, ids))
        tok = torch.full((B, L), self.tok.pad_token_id, dtype=torch.long, device=DEV); m = torch.zeros(B, L, device=DEV)
        for i, s in enumerate(ids): tok[i, :len(s)] = torch.tensor(s, device=DEV); m[i, :len(s)] = 1
        X = torch.cat([x, self.dec.get_input_embeddings()(tok)], 1)
        att = torch.cat([torch.ones(x.shape[:2], device=DEV), m], 1).long()
        lg = self.dec(inputs_embeds=X, attention_mask=att).logits[:, x.shape[1] - 1:-1].float().log_softmax(-1)
        return (lg.gather(2, tok[..., None])[..., 0] * m).sum(1), m.sum(1)

    @torch.no_grad()
    def reverse_grounding(self, cl, texts):
        """Mean over each text's tokens (end token included) of log p(token | audio) - log p(token | the same audio played
        backwards). Reversal keeps a sound's loudness and spectrum (a cough still sounds like a cough) but leaves no words,
        so text that the sound prompted without anyone saying it scores near 0, while spoken words do not."""
        a, n = self._logp(self._embed(cl), texts)
        b, _ = self._logp(self._embed([np.ascontiguousarray(c[::-1]) for c in cl]), texts)
        return ((a - b) / n).tolist()

    def __call__(self, clips, lang):
        if self.check is None: return run_batches(clips, self.bs, self._batch_acd if self.acd else self._batch)
        res = run_batches(clips, self.bs, lambda c: self._batch_acd(c, scores=True)); self.dropped = []
        keep = [t.strip() for t, g in res]
        for i, (t, g) in enumerate(res):
            if g < self.check and keep[i]:
                self.dropped.append(dict(clip=i, text=keep[i], grounding=round(g, 2), reason="the audio barely raised the probability "
                                         f"of this text over silence (grounding {g:.2f} < {self.check})")); keep[i] = ""
            elif g < self.check: keep[i] = ""
        if self.check_rev:
            tau, k = self.check_rev
            idx = [i for i, t in enumerate(keep) if len(words(t, lang)) >= k]
            for b in range(0, len(idx), self.bs):
                jj = idx[b:b + self.bs]
                for i, v in zip(jj, self.reverse_grounding([clips[i] for i in jj], [keep[i] for i in jj])):
                    if v < tau:
                        self.dropped.append(dict(clip=i, text=keep[i], grounding=round(v, 2), reason="the text was about as likely from "
                                                 f"the same audio played backwards, so no spoken words carry it (reverse grounding {v:.2f} < {tau})"))
                        keep[i] = ""
        return keep


class Whisper:
    """openai/whisper-large-v3 with its standard safeguards (temperature fallback, no-speech rule) left on."""
    name = "whisper"
    # Loop check on token ids. The usual 1.35 rejects 64% of correct ~24 s Hindi and 100% of correct Kannada dev transcripts
    # (highest true values 1.76 and 3.29; a phrase looped 10 times scores 6.7 and 9.6), so each language has its own limit.
    LOOP = {"hi": 2.4, "kn": 4.0, "en": 1.35}
    # Output length limit, tokens per second of audio (+40): above nearly all real dev turns. Without it one looping clip holds up its whole batch.
    RATE = {"hi": 25, "kn": 40, "en": 25}

    def __init__(self, bs=8):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        p = M / "whisper"; self.bs = bs; self.p = WhisperProcessor.from_pretrained(p)
        self.m = WhisperForConditionalGeneration.from_pretrained(p, torch_dtype=torch.float16).to(DEV).eval()

    @torch.no_grad()
    def _batch(self, cl, lang):
        x = self.p(cl, sampling_rate=SR, return_tensors="pt", return_attention_mask=True)
        g = self.m.generate(x.input_features.to(DEV, torch.float16), attention_mask=x.attention_mask.to(DEV),
                                language=LANG[lang], task="transcribe", return_timestamps=True, max_new_tokens=min(440, int(self.RATE[lang] * len(cl[0]) / SR) + 40),
                                temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), compression_ratio_threshold=self.LOOP[lang],
                                logprob_threshold=-1.0, no_speech_threshold=0.6, condition_on_prev_tokens=False)
        return self.p.batch_decode(g, skip_special_tokens=True)

    def __call__(self, clips, lang): torch.manual_seed(0); return run_batches(clips, self.bs, lambda c: self._batch(c, lang))


class WhisperFT:
    """IISc Whisper-medium fine-tunes (vasista22/whisper-<lang>-medium) and our further fine-tunes of them.

    They were trained without timestamps, and their generation config has no language table, so the
    four start tokens are given directly and decoding is plain greedy with the same length cap as Whisper.
    """
    def __init__(self, path, lang, model=None, proc=None, bs=16):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.lang, self.bs = lang, bs; self.name = Path(str(path)).name if path else "ft"
        self.p = proc or WhisperProcessor.from_pretrained(path)
        self.m = model or WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float16).to(DEV).eval()
        self.prompt = self.prompt_ids(self.p, lang)

    @staticmethod
    def prompt_ids(proc, lang):
        return proc.tokenizer.convert_tokens_to_ids(["<|startoftranscript|>", f"<|{lang}|>", "<|transcribe|>", "<|notimestamps|>"])

    @torch.no_grad()
    def _batch(self, cl):
        from transformers.generation.utils import GenerationMixin
        x = self.p.feature_extractor(cl, sampling_rate=SR, return_tensors="pt").input_features.to(DEV, self.m.dtype)
        d = torch.tensor([self.prompt] * len(cl), device=DEV)
        g = GenerationMixin.generate(self.m, input_features=x, decoder_input_ids=d, do_sample=False, num_beams=1, use_cache=True,   # their config turns the cache off
                                     begin_suppress_tokens=[220],   # their config also forbids ending at once (token 50257), i.e. an empty answer
                                     max_new_tokens=min(440, int(Whisper.RATE[self.lang] * len(cl[0]) / SR) + 40))
        return self.p.tokenizer.batch_decode(g[:, len(self.prompt):], skip_special_tokens=True)

    def __call__(self, clips, lang=None):
        assert lang in (None, self.lang), (lang, self.lang)
        return run_batches(clips, self.bs, self._batch)


class OmniCTC:
    """Second listener and word aligner: omniASR-CTC-1B-v2 (frame-by-frame, no language-model decoder).

    Only the characters of the recording's own script (plus Latin and digits) are kept.
    """
    name = "omni"
    FPS = 50.0

    def __init__(self):
        from transformers import Wav2Vec2ForCTC
        p = M / "omni_ctc"
        self.m = Wav2Vec2ForCTC.from_pretrained(p, torch_dtype=torch.float16).to(DEV).eval()
        self.vocab = json.loads((p / "vocab.json").read_text("utf8")); self.blank = self.m.config.pad_token_id
        pc = json.loads((p / "preprocessor_config.json").read_text()); self.norm = pc.get("do_normalize", True)
        self.sub = {l: script_vocab(self.vocab, self.blank, l) for l in ("hi", "kn", "en")}

    @torch.no_grad()
    def logprobs(self, y, lang, win=12.0, ctx=2.0):
        """Whole-recording log-probs (frames x script characters) from overlapping windows."""
        ids, _ = self.sub[lang]; n = int(np.ceil(len(y) / SR * self.FPS)); out = np.full((n, len(ids)), -20.0, np.float32)
        W, C = int(win * SR), int(ctx * SR); st = list(range(0, len(y), W)); idx = torch.tensor(ids, device=DEV)
        for k in range(0, len(st), 8):
            part = st[k:k + 8]; xs = []
            for s in part:
                a, b = s - C, s + W + C
                x = np.pad(y[max(0, a):min(len(y), b)], (max(0, -a), max(0, b - len(y))))
                xs.append((x - x.mean()) / (x.std() + 1e-7) if self.norm else x)
            lp = self.m(torch.tensor(np.stack(xs), device=DEV, dtype=torch.float16)).logits[:, :, idx].float().log_softmax(-1).cpu().numpy()
            c = int(ctx * self.FPS)
            for s, l in zip(part, lp):
                f = int(round(s / SR * self.FPS)); q = l[c:c + int(win * self.FPS)]; q = q[: n - f]; out[f:f + len(q)] = q
        return out


def script_vocab(vocab, blank, lang):
    """(token ids kept, characters) with the blank first; characters[0] == ''."""
    rng = {"hi": (0x0900, 0x097F), "kn": (0x0C80, 0x0CFF), "en": (0, 0)}[lang]
    keep = [(i, t) for t, i in vocab.items() if len(t) == 1 and i != blank and
            (rng[0] < ord(t) <= rng[1] or t in "abcdefghijklmnopqrstuvwxyz0123456789" or t in " |")]
    keep.sort(); return [blank] + [i for i, _ in keep], [""] + [" " if t == "|" else t for _, t in keep]


class Sortformer:
    """NVIDIA streaming Sortformer v2 (CC BY 4.0): 80 ms activity probabilities for up to 4 speakers."""
    HOP = 0.08

    def __init__(self):
        from nemo.collections.asr.models import SortformerEncLabelModel
        f = next((M / "sortformer").glob("*.nemo"))
        self.m = SortformerEncLabelModel.restore_from(str(f), map_location=DEV, strict=False).eval()
        s = self.m.sortformer_modules  # the "very high latency" offline setting from the model card
        s.chunk_len, s.chunk_right_context, s.fifo_len, s.spkcache_update_period, s.spkcache_len = 340, 40, 40, 300, 188
        s._check_streaming_parameters()

    def __call__(self, y):
        with tempfile.TemporaryDirectory() as d:
            p = f"{d}/a.wav"; sf.write(p, y, SR)
            _, t = self.m.diarize(audio=[p], batch_size=1, include_tensor_outputs=True, verbose=False)
        return np.asarray(t[0].squeeze(0).float().cpu())


class Titanet:
    """Voice embeddings for the owner check."""
    def __init__(self):
        from nemo.collections.asr.models import EncDecSpeakerLabelModel
        self.m = EncDecSpeakerLabelModel.restore_from(str(next((M / "titanet").glob("*.nemo"))), map_location=DEV).eval()

    @torch.no_grad()
    def __call__(self, clips, bs=32):
        E = np.zeros((len(clips), 192), np.float32)
        for b in batched(clips, bs):
            L = torch.tensor([len(clips[i]) for i in b], device=DEV)
            x = torch.zeros(len(b), int(L.max()), device=DEV)
            for j, i in enumerate(b): x[j, : len(clips[i])] = torch.tensor(clips[i], device=DEV)
            _, e = self.m.forward(input_signal=x, input_signal_length=L)
            E[b] = torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
        return E


class Silero:
    """Voice detector: probability of speech every 32 ms."""
    HOP = 0.032

    def __init__(self):
        from silero_vad import load_silero_vad
        torch.set_num_threads(4); self.m = load_silero_vad(onnx=False)

    @torch.no_grad()
    def __call__(self, y):
        self.m.reset_states(); return self.m.audio_forward(torch.tensor(y).unsqueeze(0), sr=SR).squeeze(0).numpy()


def denoise(y):
    """DeepFilterNet 3 (official binary; works at 48 kHz)."""
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/a.wav", librosa.resample(y, orig_sr=SR, target_sr=48000), 48000, subtype="PCM_16")
        subprocess.run([str(M / "deep-filter"), "-D", "-o", f"{d}/o", f"{d}/a.wav"], check=True, capture_output=True)
        z, sr = sf.read(f"{d}/o/a.wav", dtype="float32")
    z = librosa.resample(z, orig_sr=sr, target_sr=SR)
    return np.pad(z, (0, max(0, len(y) - len(z))))[: len(y)]
