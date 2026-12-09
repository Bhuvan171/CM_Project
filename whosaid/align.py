"""Word times by CTC forced alignment, and the second listener's own transcript. CPU only."""
import numpy as np, torch, torchaudio
from . import normalize as N

FPS = 50.0


def greedy(lp, chars):
    """Second listener's words with times, from whole-recording log-probs."""
    k = lp.argmax(1); out, cur, t0, t1, prev = [], "", None, None, 0
    for f, i in enumerate(k):
        if i != prev and i != 0:
            c = chars[i]
            if c == " ":
                if cur: out.append((cur, t0 / FPS, (t1 + 1) / FPS)); cur = ""
            else:
                if not cur: t0 = f
                cur += c
        if i != 0 and chars[i] != " ": t1 = f
        prev = i
    if cur: out.append((cur, t0 / FPS, (t1 + 1) / FPS))
    return [dict(w=w, start=a, end=b) for w, a, b in out]


def align(text, lp, chars, start, end, lang):
    """Place each word of `text` inside [start, end]. Returns [{w, raw, start, end, score}].

    score = mean log-probability the aligner gives the word's characters (near 0 = clearly heard).
    """
    toks = [(r, N.normalize(r, lang)) for r in text.split()]
    toks = [(r, n) for r, n in toks if n]
    if not toks: return []
    ci = {c: i for i, c in enumerate(chars)}; f0 = max(0, int(start * FPS)); P = lp[f0: max(int(end * FPS), f0 + 1)]
    ids, own = [], []
    for j, (_, n) in enumerate(toks):
        for c in n.replace(" ", ""):
            if c in ci: ids.append(ci[c]); own.append(j)
    need = len(ids) + sum(a == b for a, b in zip(ids, ids[1:]))
    res = [None] * len(toks)
    if ids and need <= len(P):
        a, s = torchaudio.functional.forced_align(torch.tensor(P)[None].float(), torch.tensor([ids], dtype=torch.int32), blank=0)
        for sp, j in zip(torchaudio.functional.merge_tokens(a[0], s[0].exp(), blank=0), own):
            v = float(np.log(max(sp.score, 1e-8))); r = res[j]
            if r is None: res[j] = [sp.start, sp.end, v, 1]
            else: r[1] = sp.end; r[2] += v; r[3] += 1
    out = []; tot = sum(len(n) for _, n in toks); c = 0; D = end - start
    for (raw, n), r in zip(toks, res):
        u = start + D * c / tot; c += len(n); v = start + D * c / tot
        if r: out.append(dict(w=n, raw=raw, start=f0 / FPS + r[0] / FPS, end=f0 / FPS + r[1] / FPS, score=r[2] / r[3]))
        else: out.append(dict(w=n, raw=raw, start=u, end=v, score=-12.0))
    # words that could not be aligned must not jump out of order
    for a, b in zip(out, out[1:]):
        if b["start"] < a["start"]: b["start"], b["end"] = a["end"], max(a["end"], b["end"])
    return out
