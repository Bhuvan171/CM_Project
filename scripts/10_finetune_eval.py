"""Score option B (fine-tuning on DiarBench) for one language. Guard settings: the locked ones in config/frozen.json, unchanged.

    python scripts/10_finetune_eval.py --lang kn      # results/finetune_<lang>.md, .csv, _diffs.csv
"""
import argparse, importlib, json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import pandas as pd
sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
from whosaid.data import ROOT, load_items
from whosaid import guard as G
from whosaid.score import rates
E = importlib.import_module("06_evaluate")

SYS = {"A": ("A", 0, 0), "B": ("B.raw.raw", 0, 0), "C": ("B.raw.raw", 1, 1), "Ceiling": ("O", 0, 0)}


def main(lang):
    c = json.loads((ROOT / "config" / f"finetune_{lang}.json").read_text("utf8")); fz = json.loads(E.FROZEN.read_text("utf8")); p = fz["params"]
    ho = set(c["heldout"]); base, ft, ftn = f"iisc_{lang}", f"iisc_{lang}_ft", f"iisc_{lang}_ftn"
    asrs = ["parrotlet", "whisper", base, ft] + ([ftn] if (ROOT / "models" / ftn / "train_log.json").exists() else [])
    known = {a: frozenset(fz["known"][a]) for a in ("parrotlet", "whisper")}
    nsd = [i for i in load_items("nospeech") if i["split"] == "dev" and i["lang"] == lang]
    for a in asrs[2:]: known[a] = frozenset(G.build_phrase_list([[w for ph in E.evd(i, a, "A") for w in ph[0]] for i in nsd if E.have(i, a, "A")]))
    for a in asrs[2:]: (ROOT / "config" / f"known_{a}.json").write_text(json.dumps(sorted(known[a]), ensure_ascii=False, indent=1), "utf8")
    sets = {"DiarBench held-out": [i for i in load_items("diarbench") if i["id"] in ho],
            "ClinicMix test": [i for i in load_items("clinicmix") if i["split"] == "test" and i["lang"] == lang],
            "No-speech test": [i for i in load_items("nospeech") if i["split"] == "test" and i["lang"] == lang]}
    jobs, key = [], []
    for sn, items in sets.items():
        for a in asrs:
            for s, (pl, cc, o) in SYS.items():
                for i in items:
                    if pl == "O" and not i["n_spk"]: continue
                    if E.have(i, a, pl): jobs.append((i, a, pl, p, known[a], cc, o)); key.append((sn, a, s, i))
    with ProcessPoolExecutor(32) as ex: res = list(ex.map(E.one, jobs, chunksize=2))
    db = defaultdict(list)
    for (sn, a, s, i), r in zip(key, res): db[sn, a, s].append({**r, "group": i["group"]})
    strip = lambda rr: [{k: v for k, v in r.items() if k != "group"} for r in rr]
    rows = []
    for (sn, a, s), rr in db.items():
        if len(rr) < len([i for i in sets[sn] if s != "Ceiling" or i["n_spk"]]): continue      # incomplete runs are not reported
        t = E.total(strip(rr)); ci = E.boot(rr)
        rows.append(dict(set=sn, asr=a, system=s, n=len(rr), groups=len({r["group"] for r in rr}), **rates(t),
                         conf_text_clips_pct=100 * t["any_conf"] / len(rr), text_clips_pct=100 * t["any_out"] / len(rr),
                         tcpwer_lo=ci["tcpwer"][0], tcpwer_hi=ci["tcpwer"][1]))
    diffs = []
    for sn in [k for k in sets if k != "No-speech test"]:     # nobody speaks there: word rates are meaningless
        for x, y in (((ft, "B"), (base, "B")), ((ft, "C"), (base, "C")), ((ft, "B"), ("parrotlet", "B")), ((ft, "C"), ("parrotlet", "C")),
                     ((ft, "C"), (ft, "B")), ((ft, "B"), (ft, "A")),
                     ((ftn, "B"), (ft, "B")), ((ftn, "C"), (ft, "C")), ((ftn, "A"), (ft, "A")), ((ftn, "B"), ("parrotlet", "B")), ((ftn, "C"), ("parrotlet", "C"))):
            if x in [(a, s) for (s_, a, s) in db if s_ == sn] and (sn, *y) in db and (sn, *x) in db and len(db[sn, *x]) == len(db[sn, *y]):
                ci = E.boot(db[sn, *x], db[sn, *y]); u, v = rates(E.total(strip(db[sn, *x]))), rates(E.total(strip(db[sn, *y])))
                for k in ("tcpwer", "real_words_pct", "wrong_conf_pct", "owner_cost"):
                    diffs.append(dict(set=sn, compare=f"{x[0]} {x[1]} - {y[0]} {y[1]}", metric=k, new=u[k], base=v[k], diff=u[k] - v[k], lo=ci[k][0], hi=ci[k][1]))
    R = ROOT / "results"; S, D = pd.DataFrame(rows), pd.DataFrame(diffs)
    S.to_csv(R / f"finetune_{lang}.csv", index=False); D.to_csv(R / f"finetune_{lang}_diffs.csv", index=False)
    name = {"parrotlet": "Parrotlet", "whisper": "Whisper large-v3", base: "IISc, untrained", ft: "IISc, fine-tuned (ours)", ftn: "IISc, fine-tuned + empty-transcript noise (ours)"}
    f = lambda v, d=1: "–" if pd.isna(v) else f"{v:.{d}f}"
    o = [f"# Fine-tuning on real conversations ({lang})\n", f"Split fixed {c['created']}: trained on {c['hours']['train']} h ({c['groups']['train']} source recordings); "
         f"held out {c['hours']['heldout']} h ({c['groups']['heldout']} recordings), never trained on. Guard settings unchanged from the main run.\n"]
    tl = ROOT / "models" / ft / "train_log.json"
    if tl.exists(): t = json.loads(tl.read_text()); o.append(f"Training: {t['train_turns']} speaker turns, best epoch {t['best_epoch']} of {t['epochs']} chosen on the dev part. Dev WER by epoch: {', '.join(f'{x:.1f}' for x in t['dev_wer_by_epoch'])}.\n")
    for sn in sets:
        q = S[S.set == sn]
        if sn == "No-speech test":
            o += [f"\n## {sn}\n", "| Recogniser | System | Clips with any text % | Clips with confident text % |", "|---|---|---|---|"]
            o += [f"| {name[a]} | {s} | {f(r.text_clips_pct)} | {f(r.conf_text_clips_pct)} |" for a in asrs for s in SYS for _, r in q[(q.asr == a) & (q.system == s)].iterrows()]
            continue
        if q.empty: continue
        o += [f"\n## {sn}\n", "| Recogniser | System | tcpWER % (95% interval) | Real words kept % | Confident wrong-owner % | Speaker-label cost | Marked unsure % | Clips with confident text % |", "|---|---|---|---|---|---|---|---|"]
        for a in asrs:
            for s in SYS:
                r = q[(q.asr == a) & (q.system == s)]
                if len(r): r = r.iloc[0]; o.append(f"| {name[a]} | {s} | {f(r.tcpwer)} ({f(r.tcpwer_lo)}–{f(r.tcpwer_hi)}) | {f(r.real_words_pct)} | {f(r.wrong_conf_pct, 2)} | {f(r.owner_cost)} | {f(r.unsure_pct)} | {f(r.conf_text_clips_pct)} |")
        d = D[(D.set == sn) & (D.metric.isin(["tcpwer", "real_words_pct"]))]
        if len(d):
            o += ["", "| Comparison | Measure | Before → after | Change (95% interval) |", "|---|---|---|---|"]
            o += [f"| {r['compare']} | {r.metric} | {f(r.base)} → {f(r.new)} | {r['diff']:+.1f} ({r.lo:+.1f} to {r.hi:+.1f}) |" for _, r in d.iterrows()]
    pr = D[(D.set == "DiarBench held-out") & (D["compare"] == f"{ft} B - {base} B") & (D.metric == "tcpwer")]
    if len(pr):
        r = pr.iloc[0]; ok = r.hi < 0
        o.insert(2, f"**Primary test (fixed before training): {'MET' if ok else 'NOT MET'}.** Held-out DiarBench, system B, fine-tuned minus untrained tcpWER: {r['diff']:+.1f} points ({r.lo:+.1f} to {r.hi:+.1f}).\n")
    (R / f"finetune_{lang}.md").write_text("\n".join(o) + "\n", "utf8"); print("\n".join(o))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--lang", required=True); main(ap.parse_args().lang)
