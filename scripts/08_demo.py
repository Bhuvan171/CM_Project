"""Build demo/index.html: one self-contained page comparing truth, ordinary transcript and guarded transcript."""
import base64, html, importlib, json, subprocess, sys, tempfile
from pathlib import Path
import soundfile as sf
ROOT = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from whosaid.data import load_items, load_audio, SR
from whosaid import guard as G, pipeline as P
from whosaid.score import wer_stats, classify
E = importlib.import_module("06_evaluate"); FZ = json.loads(E.FROZEN.read_text("utf8")); p = FZ["params"]; ASR = "parrotlet"; known = frozenset(FZ["known"][ASR]); MAIN = FZ["main_plan"]
WIN = 60.0   # seconds shown per conversation


def mp3(y):
    with tempfile.TemporaryDirectory() as d:
        sf.write(f"{d}/a.wav", y, SR); subprocess.run(["ffmpeg", "-v", "error", "-i", f"{d}/a.wav", "-b:a", "40k", f"{d}/a.mp3"], check=True)
        return "data:audio/mpeg;base64," + base64.b64encode(Path(f"{d}/a.mp3").read_bytes()).decode()


def judged(it, guard):
    w, log = G.apply(E.evd(it, ASR, MAIN), p, known, content=guard, owner=guard); s = P.to_segments(w); ref = E.nref(it); m = wer_stats(ref, s)[1]
    for a, b in zip(s, w): a["raw"], a["seg"] = b["raw"], b["seg"]
    c, _ = classify(ref, s, m); names = {h: r for h, r in m.items()}; return c, log, names


def lines(c, names, a, b):
    o = []
    for w in c:
        if not a <= w["start"] < b: continue
        k = (w["speaker"], w["status"], w["seg"])
        if not o or o[-1]["k"] != k or w["start"] - o[-1]["e"] > 2: o.append(dict(k=k, s=w["start"], e=w["end"], who=names.get(w["speaker"], "extra"), st=w["status"], w=[]))
        o[-1]["w"].append((w["raw"], w["cls"])); o[-1]["e"] = w["end"]
    return o


def pick():
    """Windows with the most errors in the plain transcript: an error showcase, and labelled as one."""
    out = []
    for st, lang, n in (("clinicmix", "hi", 1), ("clinicmix", "kn", 1), ("diarbench", "hi", 1), ("diarbench", "kn", 1)):
        best = []
        for it in load_items(st):
            if it["split"] != "test" or it["lang"] != lang or (st == "clinicmix" and it["cond"] == "loud"): continue
            c, *_ = judged(it, False); t = 0.0
            while t < max(it["duration"] - WIN / 2, 1):
                q = [w for w in c if t <= w["start"] < t + WIN]; r = sum(w["cls"] == "right" for w in q)
                if r > 25: best.append((sum(w["cls"] == "invented" for w in q) * (st == "clinicmix") + sum(w["cls"] == "wrong" for w in q), it["id"], t, it))
                t += 15
        best.sort(key=lambda x: (-x[0], x[1], x[2])); out += best[:n]
    return out


def main():
    esc = html.escape; cards = []
    for _, i, t, it in pick():
        y = load_audio(it["audio"])[int(t * SR): int((t + WIN) * SR)]; lab = {s: chr(65 + k) for k, s in enumerate(dict.fromkeys(s["speaker"] for s in sorted(it["ref"], key=lambda s: s["start"])))}
        def who(x): return "Person " + lab[x] if x in lab else "Extra speaker"
        def fmt(ls):
            h = ""
            for l in ls:
                tag = {"unsure_owner": "<b class=u>speaker unsure</b>", "unsure_content": "<b class=u>may not have been said</b>"}.get(l["st"], "")
                ws = " ".join(f"<span class={c}>{esc(w)}</span>" if c in ("wrong", "invented") else esc(w) for w, c in l["w"]); h += f"<p><i>{l['s'] - t:.0f}s</i><b>{who(l['who'])}</b> {tag} {ws}</p>"
            return h or "<p class=m>(nothing)</p>"
        c0, _, n0 = judged(it, False); c1, log, n1 = judged(it, True)
        truth = sorted([(s["start"], f"<p><i>{max(0, s['start'] - t):.0f}s</i><b>{who(s['speaker'])}</b> {esc(s['words'])}</p>") for s in it["ref"] if s["end"] > t and s["start"] < t + WIN] +
                       [(g["start"], f"<p class=gap><i>{max(0, g['start'] - t):.0f}s</i>nobody speaking: {esc(g['type'])}, {g['end'] - g['start']:.0f} seconds</p>") for g in it["gaps"] if g["end"] > t and g["start"] < t + WIN])
        rm = [x for x in log if x["action"] == "remove" and t <= x["start"] < t + WIN]; lg = "".join(f"<p><i>{x['start'] - t:.0f}s</i>{esc(x['text'])} <span class=m>({esc(x['reason'])})</span></p>" for x in rm) or "<p class=m>Nothing removed in this clip.</p>"
        kind = "Real conversation (Indic DiarBench)" if it["set"] == "diarbench" else f"Generated conversation (ClinicMix, {it['cond']} noise)"
        cards.append(f"<section><h2>{dict(hi='Hindi', kn='Kannada')[it['lang']]}</h2><p class=m>{kind}, {esc(i)}, from {t:.0f} s</p><audio controls preload=none src='{mp3(y)}'></audio>"
                     f"<div class=g><div><h3>What was said</h3>{''.join(x for _, x in truth)}</div><div><h3>Without the guard</h3>{fmt(lines(c0, n0, t, t + WIN))}</div><div><h3>With the guard</h3>{fmt(lines(c1, n1, t, t + WIN))}<details><summary>Removed text ({len(rm)})</summary>{lg}</details></div></div></section>")
    ns = []; items = {i["id"]: i for i in load_items("nospeech")}; ex = json.loads((E.RES / "nospeech_outputs.json").read_text("utf8")).get(f"{ASR}.A", [])
    seen = {}
    for x in ex:
        if x["sound"] in ("cough", "crying", "silence", "bustle", "fan", "beep") and seen.get(x["sound"], 0) < 2:
            seen[x["sound"]] = seen.get(x["sound"], 0) + 1; st = "removed" if not x["after_guard"] and not x["flagged"] else "flagged: may not have been said" if not x["after_guard"] else "still stated as fact"
            ns.append(f"<tr><td>{x['sound']}</td><td><audio controls preload=none src='{mp3(load_audio(items[x['clip']]['audio']))}'></audio></td><td>{esc(x['wrote'])}</td><td>{st}</td></tr>")
    css = """:root{--bg:#fff;--ink:#191919;--mute:#666;--line:#ddd;--bad:#b3261e;--inv:#a04a00;--badbg:#fde7e5;--invbg:#fff0e0}
@media(prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--mute:#a0a0a0;--line:#3a3a3a;--bad:#ff9d94;--inv:#ffb877;--badbg:#4a1f1b;--invbg:#472c10}}
body{background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,"Noto Sans","Noto Sans Devanagari","Noto Sans Kannada",sans-serif;max-width:1240px;margin:0 auto;padding:24px 16px}h1{font-size:28px;margin:0 0 8px}h2{font-size:21px;margin:40px 0 0}h3{font-size:16px;margin:0 0 8px}
.m{color:var(--mute)}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:24px;margin-top:16px}.g>div{border-top:2px solid var(--line);padding-top:12px;min-width:0}.g p{margin:0 0 10px;overflow-wrap:anywhere}i{font-style:normal;color:var(--mute);font-size:13px;margin-right:8px;font-variant-numeric:tabular-nums}
.wrong{background:var(--badbg);color:var(--bad);text-decoration:underline}.invented{background:var(--invbg);color:var(--inv);text-decoration:underline dotted}.u{border:1px solid currentColor;border-radius:4px;padding:0 5px;font-size:13px;font-weight:600}.gap{color:var(--mute);border-left:3px solid var(--line);padding-left:8px}
audio{width:100%;max-width:420px;margin-top:8px}.t{overflow-x:auto}table{border-collapse:collapse;width:100%;min-width:640px}td,th{text-align:left;border-bottom:1px solid var(--line);padding:8px;vertical-align:middle}td audio{width:240px;margin:0}"""
    (ROOT / "demo" / "index.html").write_text(f"""<!DOCTYPE html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Who Said What</title><style>{css}</style>
<h1>Who said what, and nobody said that</h1><p>The same audio, transcribed with and without our guard. Recogniser: Parrotlet-a 2.5 Pro.</p>
<p><span class=wrong>Red, underlined</span>: someone else said this. <span class=invented>Orange, dotted</span>: nobody said this. <b class=u>boxed</b>: the guard asks for a check.</p>
<p class=m>These clips were chosen because they contain many errors. They show what the errors look like, not how often they happen. For that, see results/report.md.</p>
{''.join(cards)}<section><h2>Nobody is speaking</h2><p class=m>Up to two clips per sound where the model wrote something, transcribed directly.</p><div class=t><table><tr><th>Sound</th><th>Listen</th><th>The model wrote</th><th>With the guard</th></tr>{''.join(ns)}</table></div></section></html>""", "utf8")
    print("DEMO_DONE", (ROOT / "demo" / "index.html").stat().st_size // 1024, "KB")


if __name__ == "__main__": main()
