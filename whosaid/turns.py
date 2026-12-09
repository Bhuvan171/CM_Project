"""Speaker-activity probabilities -> speaker turns, and questions about who was active when."""
import numpy as np

HOP = 0.08
MAXLEN = 28.0   # recognisers accept at most 30 s


def _runs(m):
    d = np.diff(np.r_[0, m.astype(int), 0]); return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def split_long(a, b, p, maxf):
    """Cut [a,b) at its quietest inner point until every piece fits."""
    if b - a <= maxf: return [(a, b)]
    lo, hi = a + (b - a) // 4, b - (b - a) // 4
    c = lo + int(np.argmin(p[lo:hi])); return split_long(a, c, p, maxf) + split_long(c, b, p, maxf)


def turns(P, on=0.5, gap=0.5, min_on=0.25):
    out = []
    for s in range(P.shape[1]):
        r = []
        for a, b in _runs(P[:, s] > on):
            if r and (a - r[-1][1]) * HOP <= gap: r[-1][1] = b
            else: r.append([a, b])
        for a, b in r:
            if (b - a) * HOP >= min_on:
                out += [dict(speaker=f"S{s}", start=x * HOP, end=y * HOP) for x, y in split_long(a, b, P[:, s], int(MAXLEN / HOP))]
    return sorted(out, key=lambda t: (t["start"], t["end"]))


def ref_turns(ref, gap=0.5):
    """Perfect speaker turns, from the answer key."""
    by, out = {}, []
    for s in sorted(ref, key=lambda s: s["start"]): by.setdefault(s["speaker"], []).append([s["start"], s["end"]])
    for k, iv in by.items():
        r = []
        for a, b in iv:
            if r and a - r[-1][1] <= gap and b - r[-1][0] <= MAXLEN: r[-1][1] = max(b, r[-1][1])
            else: r.append([a, b])
        for a, b in r:
            n = int(np.ceil((b - a) / MAXLEN)) or 1
            out += [dict(speaker=k, start=a + i * (b - a) / n, end=a + (i + 1) * (b - a) / n) for i in range(n)]
    return sorted(out, key=lambda t: t["start"])


def fixed_chunks(dur, L=MAXLEN):
    n = max(1, int(np.ceil(dur / L)))
    return [dict(speaker=None, start=i * L, end=min((i + 1) * L, dur)) for i in range(n) if min((i + 1) * L, dur) - i * L > 0.2]


def span(P, a, b, hop=HOP):
    i = min(max(0, int(a / hop)), len(P) - 1); return P[i: max(i + 1, int(np.ceil(b / hop)))]


def owner_at(P, T, a, b):
    """Most active speaker in [a, b]; if nobody is active, the speaker of the nearest turn.

    The fallback is what common ASR-first pipelines do, and is how invented text gets an owner.
    """
    q = span(P, a, b).mean(0)
    if q.max() > 0.5 or not T: return f"S{int(q.argmax())}"
    m = (a + b) / 2
    return min(T, key=lambda t: max(t["start"] - m, m - t["end"], 0))["speaker"]
