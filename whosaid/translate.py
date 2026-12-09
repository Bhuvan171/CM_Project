"""English reading aid for transcripts: machine translation, unchecked.

Used only to fill a display column (whosaid.cli --english). Never used by the guard or for any score.
Model: ai4bharat/indictrans2-indic-en-1B (MIT; gated, so it needs `hf auth login` and accepting its terms) when it has
been downloaded, else facebook/nllb-200-distilled-1.3B (CC BY-NC 4.0, no login). Both come from scripts/01_download.py.

IndicTrans2 reads every Indic language in Devanagari letters (its source vocabulary has 75,518 Devanagari entries and 88
Kannada ones), so Kannada is transliterated to Devanagari first, as its own preprocessing does.
"""
import re
import torch
from .data import ROOT
from .models import DEV

CODE = {"hi": "hin_Deva", "kn": "kan_Knda"}
TAG = re.compile(r"[\[<][^\]>]*[\]>]")          # [Unintelligible], <cough>: kept as they are, never translated


class Translator:
    def __init__(self):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        it = ROOT / "models" / "indictrans"
        self.indictrans = (it / ".done").exists()
        p = it if self.indictrans else ROOT / "models" / "nllb"
        self.name = "IndicTrans2 1B" if self.indictrans else "NLLB-200 1.3B"
        self.tok = AutoTokenizer.from_pretrained(p, trust_remote_code=self.indictrans)
        self.m = AutoModelForSeq2SeqLM.from_pretrained(p, trust_remote_code=self.indictrans, torch_dtype=torch.float32).to(DEV).eval()
        if self.indictrans:
            from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
            from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator
            self.norm = {l: IndicNormalizerFactory().get_normalizer(l) for l in CODE}; self.tr = UnicodeIndicTransliterator

    def _prep(self, t, lang):
        if not self.indictrans: return t
        t = self.norm[lang].normalize(t)
        if lang != "hi": t = self.tr.transliterate(t, lang, "hi")
        return f"{CODE[lang]} eng_Latn {t}"

    @torch.no_grad()
    def __call__(self, texts, lang, bs=16):
        """One English line per input line; empty lines stay empty.

        The translator can invent text too: on colloquial code-mixed Kannada NLLB looped ("...surprise party" x15) and
        turned "[Unintelligible]" into a sentence. So: tags are never translated, output length is capped per line
        relative to the input, repeated 4-grams are blocked, and a line that still looks broken is marked, not shown as fact.
        """
        out = [""] * len(texts); tags, core = {}, {}
        for i, t in enumerate(texts):
            tags[i] = " ".join(TAG.findall(t))
            c = re.sub(r"\s+", " ", TAG.sub(" ", t)).strip(" .…")
            if re.search(r"\w", c): core[i] = c
            else: out[i] = tags[i]
        if not self.indictrans: self.tok.src_lang = CODE[lang]
        kw = {} if self.indictrans else dict(forced_bos_token_id=self.tok.convert_tokens_to_ids("eng_Latn"))
        todo = sorted(core, key=lambda i: len(core[i]))       # similar lengths per batch, so the length cap fits each line
        for k in range(0, len(todo), bs):
            ix = todo[k:k + bs]
            x = self.tok([self._prep(core[i], lang) for i in ix], return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEV)
            n_in = int(x["attention_mask"].sum(1).max())
            g = self.m.generate(**x, num_beams=4, no_repeat_ngram_size=4, repetition_penalty=1.2, max_new_tokens=int(1.5 * n_in) + 3, **kw)
            for i, t in zip(ix, self.tok.batch_decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True)):
                t = re.sub(r"\s+'(?=\w)", "'", t.strip())       # IndicTrans2 detokenises "don't" as "don 't"
                t = t if self.sane(core[i], t) else "(translation unreliable: " + t[:80] + "…)"
                out[i] = (tags[i] + " " + t).strip()
        return out

    def sane(self, src, en):
        """False if the English looks like a loop or is far longer than the source."""
        w = en.lower().split()
        if not w: return False
        tri = [" ".join(w[j:j + 3]) for j in range(len(w) - 2)]
        if tri and len(set(tri)) / len(tri) < .7: return False
        return len(w) <= 2 * max(1, len(src.split())) + 3
