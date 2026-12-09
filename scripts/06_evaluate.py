"""Tune on dev, freeze, then score test.

    python scripts/06_evaluate.py tune     # writes config/frozen.json (refuses to overwrite)
    python scripts/06_evaluate.py test     # needs config/frozen.json; writes results/*.csv
"""
import hashlib, itertools, json, os, pickle, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, load_items
from whosaid import guard as G, normalize as N, pipeline as P
from whosaid.score import score_recording, rates

EVD, FROZEN, RES = ROOT / "cache" / "evd", ROOT / "config" / "frozen.json", ROOT / "results"
ASRS = ["parrotlet", "whisper", "omni"]


def evd(it, asr, plan): return pickle.loads((EVD / f"{asr}.{plan}" / f"{it['id']}.pkl").read_bytes())
def have(it, asr, plan): return (EVD / f"{asr}.{plan}" / f"{it['id']}.pkl").exists()
def nref(it): return [{**s, "words": N.normalize(s["words"], it["lang"])} for s in it["ref"]]


def one(a):
    it, asr, plan, p, known, c, o = a
    w, log = G.apply(evd(it, asr, plan), p, known, content=c, owner=o)
    h = P.to_segments(w)
    if it["set"] == "eka": h = [{**x, "speaker": "S"} for x in h]      # no speaker labels published: words only
    s = score_recording(nref(it), h, it["duration"], collar=1e3 if it["set"] == "eka" else 5.0)   # Eka has no word times either
    s["removed"] = sum(len(x["text"].split()) for x in log if x["action"] == "remove")
    s["any_out"] = int(s["out"] > 0); s["any_conf"] = int(s["out"] - s["unsure"] > 0)
    return s


def total(rows): return {k: sum(r[k] for r in rows) for k in rows[0]}


# ---------------------------------------------------------------- tune
def tune():
    if FROZEN.exists(): sys.exit("config/frozen.json exists; thresholds are already frozen")
    items = [i for s in ("clinicmix", "nospeech", "humyn", "diarbench") for i in load_items(s) if i["split"] == "dev"]
    main = "B.raw.raw"; ns = [i for i in items if i["set"] == "nospeech"]; talk = [i for i in items if i["set"] != "nospeech"]
    known = {a: G.build_phrase_list([[w for ph in evd(i, a, "A") for w in ph[0]] for i in ns]) for a in ASRS}
    (RES / "invented_phrases.json").write_text(json.dumps(known, ensure_ascii=False, indent=1), "utf8")
    K = {a: frozenset(known[a]) for a in ASRS}; grid = []
    # every phrase's class is fixed, so thresholds can be searched without re-scoring
    tab = []
    with ProcessPoolExecutor(24) as ex:
        for r in ex.map(phrase_table, [(i, a, pl) for i in items for a in ("parrotlet", "whisper") for pl in ("A", main) if have(i, a, pl)], chunksize=2): tab += r
    df = pd.DataFrame(tab); df.to_parquet(ROOT / "cache" / "dev_phrases.parquet")
    n_real, n_inv = (df.right + df.wrong).sum(), df.invented.sum()
    known_ph = np.array([t in K[a] for t, a in zip(df.txt, df.asr)])
    for src, vm, hm, sm, fm in itertools.product(["raw", "clean", "either", "both"], [.05, .1, .2, .3, .5], [.1, .25, .4], [0, 30, 45, 60], [-1.5, -2.5, -3.5, -5, 0]):
        v = {"raw": df.vad_raw, "clean": df.vad_clean, "either": np.maximum(df.vad_raw, df.vad_clean), "both": np.minimum(df.vad_raw, df.vad_clean)}[src] >= vm
        h = ((df.heard >= hm) & (df.sim >= sm)) | (df.score >= fm); kn = known_ph
        rem = (~v & ~h) | (v & ~h & (df.loop | kn)); uns = (v & ~h & ~rem) | (~v & h)
        real = df.right + df.wrong
        grid.append(dict(vad_src=src, voice_min=vm, heard_min=hm, sim_min=float(sm), fit_min=float(fm), inv_removed=df.invented[rem].sum() / n_inv,
                         inv_handled=df.invented[rem | uns].sum() / n_inv, real_lost=real[rem].sum() / n_real, real_unsure=real[uns].sum() / n_real))
    g = pd.DataFrame(grid); ok = g[(g.real_lost <= .005) & (g.real_unsure <= .05)]
    best = ok.sort_values(["inv_handled", "inv_removed"], ascending=False).iloc[0]; g.to_csv(RES / "dev_content_grid.csv", index=False)
    # owner thresholds: flag as many wrong-owner words as possible while flagging at most 8% of correctly credited words
    q = df[(df.plan == main) & (df.set != "nospeech") & (df.asr == "parrotlet")]; og = []
    for om, am, mm in itertools.product([.3, .5, .8, 1.01], [-1, 0, .2, .4, .6], [-1, 0, .05, .1, .2, .3]):
        f = (q.overlap >= om) | (q.act_margin < am) | (q.margin.fillna(9) < mm)
        og.append(dict(overlap_max=om, act_margin_min=am, margin_min=mm, wrong_flagged=q.wrong[f].sum() / max(q.wrong.sum(), 1), right_flagged=q.right[f].sum() / q.right.sum()))
    og = pd.DataFrame(og); og.to_csv(RES / "dev_owner_grid.csv", index=False)
    bo = og[og.right_flagged <= .08].sort_values("wrong_flagged", ascending=False).iloc[0]
    p = {**G.DEFAULT, **{k: (best[k].item() if hasattr(best[k], "item") else best[k]) for k in ("vad_src", "voice_min", "heard_min", "sim_min", "fit_min")},
         **{k: float(bo[k]) for k in ("overlap_max", "act_margin_min", "margin_min")}}
    fz = dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), params=p, main_plan=main, known=known,
              dev_expectation=dict(content=best.to_dict(), owner=bo.to_dict()),
              rules=dict(content="max invented words handled s.t. <=0.5% real words removed and <=5% real words flagged",
                         owner="max wrong-owner words flagged s.t. <=8% correct words flagged"),
              success=dict(invented_cut_min_pct=50, real_words_lost_max_points=1.0))
    s = json.dumps(fz, ensure_ascii=False, indent=1, default=float); FROZEN.write_text(s, "utf8")
    (ROOT / "config" / "frozen.sha256").write_text(hashlib.sha256(s.encode()).hexdigest() + "\n")
    print(json.dumps({k: fz[k] for k in ("params", "dev_expectation")}, indent=1, default=float))


def phrase_table(a):
    from whosaid.score import wer_stats, classify
    it, asr, plan = a; e = evd(it, asr, plan); ws = []
    for k, (ph, *_ ) in enumerate(e): ws += [{**w, "ph": k} for w in ph]
    seg = [{**s, "ph": w["ph"]} for s, w in zip(P.to_segments(ws), ws)]; ref = nref(it)
    cls, _ = classify(ref, seg, wer_stats(ref, seg)[1]) if seg else ([], 0)
    cnt = defaultdict(lambda: dict(right=0, wrong=0, invented=0, misheard=0))
    for w in cls: cnt[w["ph"]][w["cls"]] += 1
    return [dict(id=it["id"], set=it["set"], lang=it["lang"], cond=it["cond"], asr=asr, plan=plan, txt=t, **f, **cnt[k]) for k, (_, t, _, _, f) in enumerate(e)]


# ---------------------------------------------------------------- test
def boot(rows_a, rows_b=None, n=2000):
    """95% interval for each rate (or its paired difference a-b), resampling whole source recordings."""
    ks = [k for k in rows_a[0] if k != "group"]; gs = sorted({r["group"] for r in rows_a}); ix = {g: i for i, g in enumerate(gs)}
    def mat(rows):
        m = np.zeros((len(gs), len(ks)))
        for r in rows: m[ix[r["group"]]] += [r[k] for k in ks]
        return m
    A = mat(rows_a); B = mat(rows_b) if rows_b else None; r = np.random.default_rng(0); out = defaultdict(list)
    for _ in range(n):
        w = np.bincount(r.integers(0, len(gs), len(gs)), minlength=len(gs)); x = rates(dict(zip(ks, w @ A)))
        y = rates(dict(zip(ks, w @ B))) if B is not None else None
        for k in x: out[k].append(x[k] - (y[k] if y else 0))
    return {k: np.percentile(v, [2.5, 97.5]) for k, v in out.items()}


def test():
    fz = json.loads(FROZEN.read_text("utf8")); p, main = fz["params"], fz["main_plan"]; known = {a: frozenset(v) for a, v in fz["known"].items()}
    items = [i for s in ("clinicmix", "nospeech", "diarbench", "eka") for i in load_items(s) if i["split"] == "test"]
    SYS = {"A transcribe-first": ("A", 0, 0), "A + guard": ("A", 1, 1), "B speakers-first": (main, 0, 0), "C guard": (main, 1, 1),
           "C content only": (main, 1, 0), "C owner only": (main, 0, 1), "Ceiling true turns": ("O", 0, 0)}
    # cleaning experiment (main recogniser only): which audio finds the speakers / which audio is transcribed
    SYS |= {"clean speakers, raw words": ("B.clean.raw", 0, 0), "raw speakers, clean words": ("B.raw.clean", 0, 0), "clean both": ("B.clean.clean", 0, 0)}
    jobs, key = [], []
    for a in ASRS:
        for s, (pl, c, o) in SYS.items():
            if a == "omni" and (c or o): continue          # it is the guard's own second listener
            for i in items:
                if pl == "O" and not i["n_spk"]: continue   # no answer key for turns
                if have(i, a, pl): jobs.append((i, a, pl, p, known[a], c, o)); key.append((a, s, i))
    with ProcessPoolExecutor(32) as ex: res = list(ex.map(one, jobs, chunksize=4))
    db = defaultdict(list)
    for (a, s, i), r in zip(key, res):
        r = {**r, "group": i["group"]}
        for cond in {"all", i["cond"]}:
            for l in {"all", i["lang"]}: db[i["set"], l, cond, a, s].append(r)
    rows, diffs = [], []
    for (st, l, c, a, s), rr in sorted(db.items()):
        t = total([{k: v for k, v in r.items() if k != "group"} for r in rr]); ci = boot(rr)
        rows.append(dict(set=st, lang=l, cond=c, asr=a, system=s, n_items=len(rr), n_groups=len({r["group"] for r in rr}), hours=t["dur"] / 3600, **rates(t),
                         clips_with_text_pct=100 * t["any_out"] / len(rr), clips_with_conf_text_pct=100 * t["any_conf"] / len(rr),
                         **{f"{k}_{e}": v[j] for k, v in ci.items() for j, e in enumerate(("lo", "hi"))}, **{"n_" + k: v for k, v in t.items()}))
    for (st, l, c, a, s), rr in sorted(db.items()):
        for x, y in (("C guard", "B speakers-first"), ("A + guard", "A transcribe-first"), ("B speakers-first", "A transcribe-first"),
                     *((z, "B speakers-first") for z in ("clean speakers, raw words", "raw speakers, clean words", "clean both"))):
            if s == x and (st, l, c, a, y) in db:
                yy = db[st, l, c, a, y]; ci = boot(rr, yy); f = lambda q: rates(total([{k: v for k, v in r.items() if k != "group"} for r in q])); u, v = f(rr), f(yy)
                diffs += [dict(set=st, lang=l, cond=c, asr=a, compare=f"{x} - {y}", metric=k, base=v[k], new=u[k], diff=u[k] - v[k], lo=ci[k][0], hi=ci[k][1]) for k in u]
    # what was actually written on no-speech test clips
    ex_ = defaultdict(list)
    for i in items:
        if i["set"] == "nospeech":
            for a in ASRS[:2]:
                for s in ("A", main):
                    if have(i, a, s):
                        t = " ".join(w["raw"] for ph in evd(i, a, s) for w in ph[0]); w, _ = G.apply(evd(i, a, s), p, known[a])
                        if t: ex_[f"{a}.{s}"].append(dict(clip=i["id"], sound=i["cond"], wrote=t, after_guard=" ".join(x["raw"] for x in w if x["status"] == "keep"),
                                                          flagged=" ".join(x["raw"] for x in w if x["status"] != "keep")))
    (RES / "nospeech_outputs.json").write_text(json.dumps(ex_, ensure_ascii=False, indent=1), "utf8")
    pd.DataFrame(rows).to_csv(RES / "scorecard.csv", index=False); pd.DataFrame(diffs).to_csv(RES / "differences.csv", index=False)
    print("TEST_DONE", len(rows), "rows")


if __name__ == "__main__":
    RES.mkdir(exist_ok=True); {"tune": tune, "test": test}[sys.argv[1]]()
