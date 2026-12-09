"""The ownership scorecard.

Segments/words are dicts: {speaker, start, end, words}. A hypothesis word may also carry
  status      "keep" | "unsure_content" | "unsure_owner"   (missing = keep)

Every output word lands in exactly one class:
  right     said, and credited to the right person
  wrong     said, but credited to someone else
  invented  placed where the answer key has no speech at all
  misheard  placed where people were talking, but nobody said that word
Invention during speech cannot be told apart from mishearing, so it is never counted as invented.
"""
from collections import Counter, defaultdict
import logging
import meeteval
from meeteval.io import SegLST
from rapidfuzz.distance import Levenshtein

logging.getLogger("preprocess").setLevel(logging.ERROR)
COLLAR = 5.0        # tcpWER collar, MeetEval default used in the literature
SWAP_WINDOW = 2.0   # seconds within which a word must occur under another speaker to be "wrong owner"
PAD = 0.5           # tolerance around reference speech before a word counts as invented


def seglst(segs, sid="r"):
    return SegLST([dict(session_id=sid, speaker=str(s["speaker"]), start_time=float(s["start"]),
                        end_time=max(float(s["end"]), float(s["start"]) + 1e-3), words=s["words"])
                   for s in segs if s["words"].strip()])


def spread(segs):
    """Segments -> single words, times shared out by word length."""
    out = []
    for s in segs:
        ws = s["words"].split()
        tot = sum(map(len, ws)) or 1
        t, dur = float(s["start"]), max(float(s["end"]) - float(s["start"]), 1e-3)
        for w in ws:
            d = dur * len(w) / tot
            out.append({**s, "start": t, "end": t + d, "words": w})
            t += d
    return out


def wer_stats(ref, hyp, collar=COLLAR):
    """tcpWER and DI-tcpWER error counts. Their difference is the cost of wrong speaker labels."""
    n = sum(len(s["words"].split()) for s in ref)
    r, h = seglst(ref), seglst(hyp)
    if not len(h):
        return dict(n=n, tcp=n, di=n, ins=0, dele=n, sub=0), {}
    if not len(r):
        k = sum(len(s["words"].split()) for s in hyp)
        return dict(n=0, tcp=k, di=k, ins=k, dele=0, sub=0), {}
    tcp = meeteval.wer.wer.time_constrained.time_constrained_minimum_permutation_word_error_rate(
        r, h, collar=collar, reference_sort="segment", hypothesis_sort="segment")
    di = meeteval.wer.wer.di_cp.greedy_di_tcp_word_error_rate(r, h, collar=collar)
    m = {str(b): str(a) for a, b in tcp.assignment if a is not None and b is not None}
    return dict(n=n, tcp=tcp.errors, di=min(di.errors, tcp.errors), ins=tcp.insertions,
                dele=tcp.deletions, sub=tcp.substitutions), m


def _align(rw, hw, collar=COLLAR):
    """Time-constrained edit alignment of two word lists -> index pairs (either side may be None)."""
    R, H = len(rw), len(hw)
    INF = 10 ** 9
    D = [[0] * (H + 1) for _ in range(R + 1)]
    for i in range(1, R + 1): D[i][0] = i
    for j in range(1, H + 1): D[0][j] = j
    def near(a, b): return a["start"] - collar <= b["end"] and b["start"] - collar <= a["end"]
    for i in range(1, R + 1):
        Di, Dp, a = D[i], D[i - 1], rw[i - 1]
        for j in range(1, H + 1):
            b = hw[j - 1]
            c = (Dp[j - 1] + (a["words"] != b["words"])) if near(a, b) else INF
            Di[j] = min(c, Dp[j] + 1, Di[j - 1] + 1)
    i, j, out = R, H, []
    while i or j:
        if i and j and near(rw[i - 1], hw[j - 1]) and D[i][j] == D[i - 1][j - 1] + (rw[i - 1]["words"] != hw[j - 1]["words"]):
            i -= 1; j -= 1; out.append((i, j))
        elif j and D[i][j] == D[i][j - 1] + 1:
            j -= 1; out.append((None, j))
        else:
            i -= 1; out.append((i, None))
    return out[::-1]


def classify(ref, hyp, mapping, collar=COLLAR):
    """Label every hypothesis word; returns (words with `cls`, counts of reference words missed)."""
    rw, hw = spread(ref), spread(hyp)
    rs, hs = defaultdict(list), defaultdict(list)
    for w in sorted(rw, key=lambda w: w["start"]): rs[str(w["speaker"])].append(w)
    for w in sorted(hw, key=lambda w: w["start"]): hs[str(w["speaker"])].append(w)
    for w in rw: w["used"] = False
    for h, ws in hs.items():
        r = rs.get(mapping.get(h), [])
        for i, j in _align(r, ws, collar):
            if j is not None and i is not None and r[i]["words"] == ws[j]["words"]:
                ws[j]["cls"], r[i]["used"] = "right", True
                ws[j]["true"] = mapping[h]
    # words left over: were they said by someone else at about that time?
    for h, ws in hs.items():
        for w in ws:
            if "cls" in w: continue
            mid, best = (w["start"] + w["end"]) / 2, None
            for s, r in rs.items():
                if s == mapping.get(h): continue
                for x in r:
                    if not x["used"] and x["words"] == w["words"]:
                        d = abs((x["start"] + x["end"]) / 2 - mid)
                        if d <= SWAP_WINDOW and (best is None or d < best[0]): best = (d, x, s)
            if best:
                best[1]["used"] = True
                w["cls"], w["true"] = "wrong", best[2]
            elif not any(s["start"] - PAD <= mid <= s["end"] + PAD for s in ref):
                w["cls"] = "invented"
            else:
                w["cls"] = "misheard"
    out = sorted((w for ws in hs.values() for w in ws), key=lambda w: w["start"])
    return out, sum(not w["used"] for w in rw)


def silence_seconds(ref, duration):
    iv = sorted((max(0, s["start"] - PAD), min(duration, s["end"] + PAD)) for s in ref)
    cov, e = 0.0, 0.0
    for a, b in iv:
        if b > e: cov += b - max(a, e); e = b
    return max(duration - cov, 0.0)


def score_recording(ref, hyp, duration, collar=COLLAR):
    """Raw counts for one recording; add counts over recordings, then call `rates`."""
    ref = [s for s in ref if s["words"].strip()]
    hyp = [s for s in hyp if s["words"].strip()]
    st, m = wer_stats(ref, hyp, collar)
    ws, missed = classify(ref, hyp, m, collar)
    c = Counter()
    for w in ws:
        c[w["cls"]] += 1
        k = w.get("status", "keep")
        if k != "keep":
            c["unsure"] += 1
            c[f"{w['cls']}_unsure"] += 1
    return dict(**st, right=c["right"], wrong=c["wrong"], invented=c["invented"], misheard=c["misheard"],
                unsure=c["unsure"], wrong_unsure=c["wrong_unsure"], invented_unsure=c["invented_unsure"],
                right_unsure=c["right_unsure"], misheard_unsure=c["misheard_unsure"],
                missed=missed, out=len(ws), sil=silence_seconds(ref, duration), dur=duration)


def rates(c):
    n, out = max(c["n"], 1), max(c["out"], 1)
    return dict(
        tcpwer=100 * c["tcp"] / n,
        owner_cost=100 * (c["tcp"] - c["di"]) / n,
        wrong_pct=100 * c["wrong"] / n,                                  # all wrong-owner words
        wrong_conf_pct=100 * (c["wrong"] - c["wrong_unsure"]) / n,       # stated without an "unsure" flag
        invented_per_min=60 * c["invented"] / max(c["sil"], 1e-9),
        invented_conf_per_min=60 * (c["invented"] - c["invented_unsure"]) / max(c["sil"], 1e-9),
        real_words_pct=100 * (c["right"] + c["wrong"]) / n,              # real words present in the output
        unsure_pct=100 * c["unsure"] / out,
    )
