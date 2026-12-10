"""Can the same audio played backwards catch the symptoms Parrotlet writes over a cough?

    .venv/bin/python scripts/15_reverse_check.py      # ~40 min on one A100; writes results/reverse_report.md

The grounding check (scripts/13) compares each clip's text with silent audio:
    g_sil = mean over tokens of  log p(token | audio) - log p(token | 1 s of silence)
A cough really does make "I have a pain in my back" likelier than silence does, so those texts pass (g_sil 1.8-2.8).
Here the comparison audio is the same clip reversed in time: same loudness, same spectrum, the cough still a cough,
but no words.
    g_rev = mean over tokens of  log p(token | audio) - log p(token | audio reversed)    (teacher-forced, end token included)
Text the sound prompted without anyone saying it is about as likely from the reversed clip (g_rev near 0); spoken
sentences are not, because reversed speech is unintelligible. One- or two-syllable replies ("haan", "hmm") survive
reversal, so the rule only judges lines of at least K words:
    reverse check: drop a line if it has >= K words and g_rev < tau_rev

Protocol, as for the grounding check: K and tau_rev are chosen on tuning data only (150 no-speech dev clips and the
DiarBench dev recordings on true turns). For each K in 1..5, tau_rev is the largest value that drops at most 1% of the
real-speech tuning turns with words; the K that removes the most no-speech tuning clips (together with the silence
check) wins, ties to the smaller K. Both are written to config/grounding_reverse.json before any test clip is scored.
Test: the same three sets as scripts/13 (no-speech test, DiarBench held-out, Eka), reusing its plain outputs.
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, SR, load_items, load_audio
from whosaid import models as M, normalize as N
from whosaid.score import score_recording

spec = importlib.util.spec_from_file_location("acd", ROOT / "scripts" / "13_acd_eval.py")
E = importlib.util.module_from_spec(spec); spec.loader.exec_module(E)
OUT, TAU, CFG = E.OUT, E.TAU, ROOT / "config" / "grounding_reverse.json"
KS, BUDGET = (1, 2, 3, 4, 5), 0.01


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def clips_of(its):
    cl, own = [], []
    for it in its:
        y = load_audio(it["audio"])
        for k, t in enumerate(E.turns(it)):
            c = y[int(max(0, t["start"] - .1) * SR): int((t["end"] + .1) * SR)]
            cl.append(c if len(c) > 1600 else np.pad(c, (0, 1600))); own.append((it["id"], k))
    return cl, own


def generate(p, name, its):
    """Plain Parrotlet text and g_sil per clip (as scripts/13 does for the test sets)."""
    f = OUT / f"{name}.a0.json"
    if f.exists(): return json.loads(f.read_text("utf8"))
    t0 = time.time(); cl, own = clips_of(its)
    res = M.run_batches(cl, 8, lambda c: p._batch_acd(c, acd=0, scores=True))
    out = {}
    for (i, k), (t, g) in zip(own, res): out.setdefault(i, []).append(dict(text=t.strip(), g=round(g, 4)))
    f.write_text(json.dumps(out, ensure_ascii=False), "utf8"); log(f"{name}: generated {len(cl)} clips in {time.time() - t0:.0f} s")
    return out


def reverse(p, name, its, out):
    """g_rev for every clip with text (None for empty text)."""
    f = OUT / f"{name}.rev.json"
    if f.exists(): return json.loads(f.read_text("utf8"))
    t0 = time.time(); cl, own = clips_of(its)
    txt = [out[i][k]["text"] for i, k in own]
    idx = sorted((j for j in range(len(cl)) if txt[j]), key=lambda j: len(txt[j])); res = {}
    for b in range(0, len(idx), 8):
        jj = idx[b:b + 8]
        for j, v in zip(jj, p.reverse_grounding([cl[j] for j in jj], [txt[j] for j in jj])): res[j] = round(v, 4)
        if b // 8 % 50 == 0: log(f"{name}: reverse-scored {b + len(jj)} / {len(idx)}")
    rev = {}
    for j, (i, k) in enumerate(own): rev.setdefault(i, []).append(res.get(j))
    f.write_text(json.dumps(rev), "utf8"); log(f"{name}: reverse-scored {len(idx)} clips in {time.time() - t0:.0f} s")
    return rev


def nwords(o, lang): return len(E.words(o["text"], lang))


def rules(tau_rev, K):
    rev_ok = lambda o, r, lang: r is None or nwords(o, lang) < K or r >= tau_rev
    return {"plain": lambda o, r, lang: True,
            "silence check": lambda o, r, lang: o["g"] >= TAU,
            "reverse check": rev_ok,
            "both": lambda o, r, lang: o["g"] >= TAU and rev_ok(o, r, lang)}


def kept_words(its, out, rev, keep):
    """No-speech clips that still have words, by sound."""
    by = {t: 0 for t in E.M_TYPES}
    for it in its:
        o, r = out[it["id"]][0], rev[it["id"]][0]
        if nwords(o, it["lang"]) and keep(o, r, it["lang"]): by[it["cond"]] += 1
    return by


def choose(tune_ns, tune_d, O, R):
    """K and tau_rev from tuning data only."""
    real = [(nwords(o, it["lang"]), r) for it in tune_d for o, r in zip(O["d"][it["id"]], R["d"][it["id"]])
            if nwords(o, it["lang"]) and r is not None]
    n_real = len(real); grid = []
    for K in KS:
        vals = sorted(r for n, r in real if n >= K); k = int(BUDGET * n_real)   # budget counted over all real turns with words
        tau = vals[k] if k < len(vals) else float("inf")
        removed = sum(kept_words(tune_ns, O["n"], R["n"], rules(-1e9, 99)["plain"]).values()) - \
                  sum(kept_words(tune_ns, O["n"], R["n"], rules(tau, K)["both"]).values())
        dropped = sum(n >= K and r < tau for n, r in real)
        grid.append(dict(K=K, tau_rev=round(tau, 4), real_dropped=dropped, real_turns=n_real, nospeech_removed=removed))
    best = max(grid, key=lambda g: (g["nospeech_removed"], -g["K"]))
    return best, grid


def score_set(s, out, rev, keep):
    rows = {}
    for it in E.items(s):
        ref = [{**x, "words": N.normalize(x["words"], it["lang"])} for x in it["ref"]]; h = []
        for t, o, r in zip(E.turns(it), out[it["id"]], rev[it["id"]]):
            if not keep(o, r, it["lang"]): continue
            w = " ".join(E.words(o["text"], it["lang"]))
            if w: h.append(dict(speaker=t["speaker"] or "S", start=t["start"], end=t["end"], words=w))
        if s == "eka": h = [{**x, "speaker": "S"} for x in h]
        rows[it["id"]] = (it, score_recording(ref, h, it["duration"], collar=1e3 if s == "eka" else 5.0))
    return rows


def main():
    log("loading Parrotlet"); p = M.Parrotlet()
    # ---- tuning: choose K and tau_rev, freeze them
    tune_ns = [i for i in load_items("nospeech") if i["split"] == "dev"]
    tune_d = [i for i in load_items("diarbench") if i["split"] == "dev"]
    O = {"n": generate(p, "tune_nospeech", tune_ns), "d": generate(p, "tune_diarbench", tune_d)}
    R = {"n": reverse(p, "tune_nospeech", tune_ns, O["n"]), "d": reverse(p, "tune_diarbench", tune_d, O["d"])}
    best, grid = choose(tune_ns, tune_d, O, R)
    if not CFG.exists():
        CFG.write_text(json.dumps({"tau_rev": best["tau_rev"], "min_words": best["K"],
            "rule": "drop a line with at least min_words words whose mean log p(token | audio) - log p(token | audio reversed) is below tau_rev",
            "chosen_on": "tuning data only: 150 no-speech dev clips, DiarBench dev recordings on true turns (scripts/15_reverse_check.py)",
            "target": "at most 1% of real-speech tuning turns with words dropped; K from 1..5 removing the most no-speech tuning clips",
            "grid": grid, "frozen": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1), "utf8")
    cfg = json.loads(CFG.read_text()); tau_rev, K = cfg["tau_rev"], cfg["min_words"]
    log(f"frozen: tau_rev = {tau_rev}, K = {K}")
    RU = rules(tau_rev, K)

    # ---- test
    T = {s: E.run(p, s, 0) for s in E.SETS}                        # plain outputs from scripts/13 (cached)
    V = {s: reverse(p, s, E.items(s), T[s]) for s in E.SETS}
    L = ["# Reverse check: catching what Parrotlet writes over a cough", "",
         f"*Generated by `scripts/15_reverse_check.py`. Silence check: tau = {TAU} (`config/grounding.json`). Reverse check: "
         f"drop a line of at least {K} word(s) whose grounding against the same audio played backwards is below {tau_rev} "
         f"(`config/grounding_reverse.json`, frozen {cfg['frozen']} from tuning data, before any test clip was scored).*", "",
         "## How K and the threshold were chosen (tuning data only)", "",
         "| K (min words) | tau_rev | Real tuning turns dropped | No-speech tuning clips removed (with the silence check) |",
         "|---|---|---|---|"]
    L += [f"| {g['K']} | {g['tau_rev']} | {g['real_dropped']} / {g['real_turns']} | {g['nospeech_removed']} |" for g in grid]
    tk = kept_words(tune_ns, O["n"], R["n"], RU["plain"]); L += ["", f"Tuning no-speech clips with words, plain: {sum(tk.values())} / {len(tune_ns)}."]

    its = E.items("nospeech")
    L += ["", "## No-speech test clips (150, whole clip)", "",
          "| Method | Clips with any words | " + " | ".join(t.capitalize() for t in E.M_TYPES) + " |", "|---" * (2 + len(E.M_TYPES)) + "|"]
    for m, keep in RU.items():
        by = kept_words(its, T["nospeech"], V["nospeech"], keep)
        L.append(f"| {m} | {sum(by.values())} / {len(its)} | " + " | ".join(f"{by[t]}/{sum(i['cond'] == t for i in its)}" for t in E.M_TYPES) + " |")
    L += ["", "**Every test clip where plain Parrotlet wrote words:**", "",
          "| Clip | Text | g_sil | g_rev | Silence check | Reverse check | Both |", "|---|---|---|---|---|---|---|"]
    for it in its:
        o, r = T["nospeech"][it["id"]][0], V["nospeech"][it["id"]][0]
        if not nwords(o, it["lang"]): continue
        f = lambda m: "kept" if RU[m](o, r, it["lang"]) else "**dropped**"
        L.append(f"| {it['id']} | {o['text'].replace('|', '/')[:80]} | {o['g']:.2f} | {r:.2f} | {f('silence check')} | {f('reverse check')} | {f('both')} |")

    for s, title in (("diarbench", "DiarBench held-out (real conversations, true speaker turns)"), ("eka", "Eka medical Hindi (28 s chunks)")):
        its = E.items(s); grp = {i["id"]: i["group"] for i in its}
        L += ["", f"## {title}", "", "| Language | Method | tcpWER % | Change vs plain (95% interval) | Real words kept % | Change vs plain (95% interval) | Lines dropped |",
              "|---|---|---|---|---|---|---|"]
        S = {m: score_set(s, T[s], V[s], keep) for m, keep in RU.items()}
        for lang in sorted({i["lang"] for i in its}):
            ids = [i["id"] for i in its if i["lang"] == lang]; g = {i: grp[i] for i in ids}
            bw = E.total([S["plain"][i][1] for i in ids])
            n_lines = sum(1 for i in ids for o in T[s][i] if o["text"])
            for m, keep in RU.items():
                tw = E.total([S[m][i][1] for i in ids])
                drop = sum(1 for i in ids for o, r in zip(T[s][i], V[s][i]) if o["text"] and not keep(o, r, lang))
                if m == "plain": d1 = d2 = ""
                else:
                    lo1, hi1 = E.boot({i: S["plain"][i] for i in ids}, {i: S[m][i] for i in ids}, g, "tcpwer")
                    lo2, hi2 = E.boot({i: S["plain"][i] for i in ids}, {i: S[m][i] for i in ids}, g, "real_words_pct")
                    d1 = f"{tw['tcpwer'] - bw['tcpwer']:+.1f} ({lo1:+.1f} to {hi1:+.1f})"
                    d2 = f"{tw['real_words_pct'] - bw['real_words_pct']:+.1f} ({lo2:+.1f} to {hi2:+.1f})"
                L.append(f"| {lang} | {m} | {tw['tcpwer']:.1f} | {d1} | {tw['real_words_pct']:.1f} | {d2} | {drop} / {n_lines} |")
        dr = [(i, o, r) for i in [x["id"] for x in its] for o, r in zip(T[s][i], V[s][i])
              if o["text"] and not RU["reverse check"](o, r, next(x["lang"] for x in its if x["id"] == i))]
        L += ["", f"Real-speech lines the reverse check drops ({len(dr)}):", ""] + \
             [f"- `{i}` (g_rev {r:.2f}, g_sil {o['g']:.2f}): {o['text'][:140]}" for i, o, r in dr[:30]]
    (ROOT / "results" / "reverse_report.md").write_text("\n".join(L) + "\n", "utf8")
    log("wrote results/reverse_report.md  -- DONE")


if __name__ == "__main__": main()
