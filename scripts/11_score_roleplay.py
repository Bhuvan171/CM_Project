"""Score role-play transcripts (outputs of whosaid.cli) against the script that was read aloud.

    python scripts/11_score_roleplay.py roleplay/scripts/kn_1.json roleplay/kn_1.ftn.json [roleplay/kn_1.parrotlet.json ...]

The scripts have no timings, so times are ignored. Per transcript it reports:
  WER            word errors, ignoring who spoke
  cpWER          word errors counting who spoke (system speakers matched to script roles in the best way)
  wrong person   correctly heard words filed under the wrong person: all, and those stated without an "unsure" flag
  not in script  words the system wrote that match nothing in the script (inventions and garbled words)
  flagged        share of output words marked unsure (owner or content)
  facts          each key fact: under the right person, under the wrong person, or not found
Readers' small slips count as errors here, so treat a few points of WER as noise.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
from rapidfuzz import fuzz
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid import normalize as N


def align(r, h):
    """Word alignment: list of (op, i_ref, j_hyp) with op in C(orrect) S(ub) D(el) I(ns)."""
    n, m = len(r), len(h); D = np.zeros((n + 1, m + 1), int); D[:, 0] = range(n + 1); D[0, :] = range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1): D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (r[i - 1] != h[j - 1]))
    i, j, ops = n, m, []
    while i or j:
        if i and j and D[i, j] == D[i - 1, j - 1] + (r[i - 1] != h[j - 1]): ops.append(("C" if r[i - 1] == h[j - 1] else "S", i - 1, j - 1)); i -= 1; j -= 1
        elif i and D[i, j] == D[i - 1, j] + 1: ops.append(("D", i - 1, None)); i -= 1
        else: ops.append(("I", None, j - 1)); j -= 1
    return ops[::-1]


def ed(r, h): return sum(o != "C" for o, *_ in align(r, h))


def has(words, key):
    return any(w == key if len(key) <= 3 else fuzz.ratio(w, key) >= 80 for w in words)


def score(script, out):
    L = script["lang"]; roles = script["roles"]
    ref = [(w, l["who"]) for l in script["lines"] if "who" in l for w in N.normalize(l["text"], L).split()]
    lines = sorted(out["lines"], key=lambda l: l["start"])
    hyp = [(w, l["speaker"], l["status"]) for l in lines for w in N.normalize(l["text"], L).split()]
    rw, hw = [w for w, _ in ref], [w for w, *_ in hyp]
    ops = align(rw, hw); n = len(rw)
    # cpWER: best one-to-one match of system speakers to script roles
    H = sorted({s for _, s, _ in hyp}); R = list(roles)
    best = None
    for p in set(itertools.permutations(H + [None] * len(R), len(R))):
        m = dict(zip(R, p)); used = {s for s in p if s}
        e = sum(ed([w for w, r in ref if r == k], [w for w, s, _ in hyp if s == m[k]] if m[k] else []) for k in R)
        e += sum(1 for _, s, _ in hyp if s not in used)
        if best is None or e < best[0]: best = (e, m)
    e_cp, m = best; inv = {v: k for k, v in m.items() if v}
    cor = [(i, j) for o, i, j in ops if o == "C"]
    wrong = [(i, j) for i, j in cor if inv.get(hyp[j][1]) != ref[i][1]]
    wrong_conf = [(i, j) for i, j in wrong if hyp[j][2] != "unsure_owner"]
    ins = [j for o, i, j in ops if o == "I"]; ins_conf = [j for j in ins if hyp[j][2] == "keep"]
    # facts: look inside turns (consecutive lines by one system speaker)
    turns = []
    for l in lines:
        ws = N.normalize(l["text"], L).split()
        if turns and turns[-1]["spk"] == l["speaker"]: turns[-1]["w"] += ws; turns[-1]["st"].add(l["status"])
        else: turns.append(dict(spk=l["speaker"], w=ws, st={l["status"]}))
    facts = []
    for f in script["facts"]:
        keys = [N.normalize(k, L) for k in f["keys"]]; t = next((t for t in turns if all(has(t["w"], k) for k in keys)), None)
        if t is None: facts.append((f["what"], "not found")); continue
        got = inv.get(t["spk"]); flag = " (flagged unsure)" if "unsure_owner" in t["st"] else ""
        facts.append((f["what"], ("right person" if got == f["who"] else f"WRONG PERSON: filed under {roles[got]['en'] if got else 'an extra speaker'}") + flag))
    return dict(wer=100 * sum(o != "C" for o, *_ in ops) / n, cpwer=100 * e_cp / n, wrong=100 * len(wrong) / max(len(cor), 1),
                wrong_conf=100 * len(wrong_conf) / max(len(cor), 1), ins=len(ins), ins_conf=len(ins_conf),
                flagged=100 * sum(s != "keep" for *_, s in hyp) / max(len(hyp), 1), n_ref=n, n_hyp=len(hyp),
                mapping={k: v for k, v in m.items()}, facts=facts, removed=sum(len(x["text"].split()) for x in out.get("audit_log", []) if x["action"] == "remove"))


def main():
    script = json.loads(Path(sys.argv[1]).read_text("utf8")); roles = script["roles"]
    print(f"Script {script['id']} ({script['title_en']}): {sum('who' in l for l in script['lines'])} lines\n")
    for p in sys.argv[2:]:
        out = json.loads(Path(p).read_text("utf8")); s = score(script, out)
        print(f"== {p}  (recogniser: {out.get('recogniser')}, guard: {out.get('guard')})")
        print(f"   speakers matched: " + ", ".join(f"{roles[k]['en']} = {v or 'none'}" for k, v in s["mapping"].items()))
        print(f"   WER {s['wer']:.1f}%   cpWER {s['cpwer']:.1f}%   ({s['n_hyp']} words written, {s['n_ref']} in the script)")
        print(f"   correctly heard words under the wrong person: {s['wrong']:.1f}% (stated as fact: {s['wrong_conf']:.1f}%)")
        print(f"   words not in the script: {s['ins']} (stated as fact: {s['ins_conf']});  removed by the guard: {s['removed']};  flagged unsure: {s['flagged']:.1f}%")
        ok = sum(r.startswith("right") for _, r in s["facts"])
        print(f"   facts under the right person: {ok} of {len(s['facts'])}")
        for w, r in s["facts"]: print(f"     - {w}: {r}")
        print()


if __name__ == "__main__":
    main()
