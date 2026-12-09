"""Role-play scripts -> printable PDFs (one per language), from roleplay/scripts/<lang>_<n>.json.

    <python with weasyprint> scripts/12_make_script_pdfs.py      # writes demo_scripts_hindi.pdf, demo_scripts_kannada.pdf

The same JSON files are the answer keys used by scripts/11_score_roleplay.py, so the printed text and the scoring never disagree.
Edit a JSON file (e.g. to fix a phrase) and re-run this to reprint.
"""
import html, json
from pathlib import Path
from weasyprint import HTML

ROOT = Path(__file__).resolve().parent.parent
LANG = {"hi": "Hindi", "kn": "Kannada"}
CHIP = {"D": ("#1f4e79", "#dce9f6"), "P": ("#1e5c2e", "#dcefe0"), "R": ("#7a3d00", "#f8e6d2")}

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; @bottom-center { content: counter(page) " / " counter(pages); font: 9pt 'Noto Sans'; color: #777; } }
body { font-family: 'Noto Sans', 'Noto Sans Devanagari', 'Noto Sans Kannada', sans-serif; color: #1a1a1a; font-size: 10.5pt; line-height: 1.45; }
h1 { font-size: 20pt; margin: 0 0 2mm; } h2 { font-size: 15pt; margin: 0 0 1mm; } h3 { font-size: 11.5pt; margin: 5mm 0 1.5mm; }
.sub { color: #555; margin: 0 0 4mm; }
.box { border: 1px solid #ccc; border-radius: 3mm; padding: 3mm 5mm; margin: 3mm 0; background: #fafafa; }
ol.steps li { margin: 1.2mm 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.6pt; background: #f1f1f1; padding: 0.4mm 1mm; border-radius: 1mm; }
pre { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.4pt; background: #f1f1f1; padding: 2mm 3mm; border-radius: 2mm; white-space: pre-wrap; }
.script { page-break-before: always; }
.cast { border-collapse: collapse; margin: 2mm 0 4mm; } .cast td { padding: 1mm 4mm 1mm 0; }
.line { display: flex; align-items: flex-start; margin: 0 0 2.6mm; page-break-inside: avoid; }
.no { width: 7mm; color: #999; font-size: 9pt; padding-top: 1.6mm; flex: none; }
.chip { flex: none; width: 30mm; font-weight: 700; font-size: 9.5pt; border-radius: 1.5mm; padding: 1mm 2mm; margin-right: 3mm; }
.chip small { display: block; font-weight: 400; font-size: 8.5pt; }
.text { font-size: 15pt; line-height: 1.5; }
.note { display: block; font-size: 9pt; color: #8a5300; font-style: italic; margin-top: 0.5mm; }
.action { margin: 1mm 0 3.2mm 7mm; padding: 2mm 3mm; border-left: 1.2mm solid #b0b0b0; background: #f3f3f3; color: #555; font-style: italic; page-break-inside: avoid; }
table.key { border-collapse: collapse; width: 100%; margin: 1mm 0 3mm; font-size: 9.5pt; }
table.key th, table.key td { border-bottom: 1px solid #ddd; text-align: left; padding: 1.2mm 2mm; vertical-align: top; }
table.key th { background: #f1f1f1; }
"""


def chip(s, who):
    fg, bg = CHIP.get(who, ("#333", "#eee")); r = s["roles"][who]
    return f'<div class="chip" style="color:{fg};background:{bg}">{html.escape(r["en"])}<small>{html.escape(r["local"])}</small></div>'


def script_html(s):
    o = [f'<section class="script"><h2>{s["id"]} &nbsp;·&nbsp; {html.escape(s["title"])}</h2><p class="sub">{html.escape(s["title_en"])}</p>',
         f'<div class="box">{html.escape(s["setting"])}</div><table class="cast">']
    o += [f'<tr><td>{chip(s, k)}</td><td>read by: ______________________</td></tr>' for k in s["roles"]]
    o.append("</table>")
    n = 0
    for l in s["lines"]:
        if "action" in l: o.append(f'<div class="action">[ {html.escape(l["action"])} ]</div>'); continue
        n += 1; note = f'<span class="note">↳ {html.escape(l["note"])}</span>' if l.get("note") else ""
        o.append(f'<div class="line"><div class="no">{n}</div>{chip(s, l["who"])}<div class="text">{html.escape(l["text"])}{note}</div></div>')
    return "".join(o) + "</section>"


def key_html(ss):
    o = ['<section class="script"><h2>For the team: what gets scored</h2><p class="sub">Keep this page away from the readers until the recording is done.</p>',
         "<p>The scorer compares the system's transcript with these scripts: word errors, words put under the wrong person, words written "
         "that nobody said, and the facts below. A fact counts as <b>right</b> only if it appears under the person who said it.</p>"]
    for s in ss:
        o.append(f'<h3>{s["id"]} · {html.escape(s["title_en"])}</h3><table class="key"><tr><th>Fact</th><th>Said by</th><th>Looked for</th></tr>')
        o += [f'<tr><td>{html.escape(f["what"])}</td><td>{html.escape(s["roles"][f["who"]]["en"])}</td><td>{html.escape(" + ".join(f["keys"]))}</td></tr>' for f in s["facts"]]
        o.append("</table>")
    return "".join(o) + "</section>"


def intro_html(lang, ss):
    name = LANG[lang]; ids = ", ".join(s["id"] for s in ss)
    asr = f"iisc_{lang}_ftn" if (ROOT / "models" / f"iisc_{lang}_ftn" / "train_log.json").exists() else f"iisc_{lang}_ft"   # best model that exists
    return f"""<h1>Who Said What: demo scripts ({name})</h1>
<p class="sub">Group 9, Computing for Medicine. {len(ss)} short, fictional consultations to read aloud and record ({ids}). No real patient information.</p>
<h3>Before you start</h3>
<ol class="steps">
<li>One person per role. Write your name next to your role at the top of each script.</li>
<li>Everyone who speaks signs the consent form first.</li>
<li>Put one phone on the table, about 1 metre from everyone, using a voice-recorder app. Normal room noise and a fan are fine; avoid a TV or music with speech.</li>
</ol>
<h3>While recording</h3>
<ol class="steps">
<li>Read like a real clinic visit, not like a news reader. Small slips are fine; don't stop or restart.</li>
<li><b>Grey lines in [ brackets ] are actions, not words.</b> Hold each silence for the time given (count in your head) and do the action (cough, phone, fan).</li>
<li>Where a line says <i>cut in</i> or <i>start while … still talking</i>, really overlap. That is part of the test.</li>
<li>Record each script as one file, start to finish. Name it after the script: <code>{ss[0]["id"]}.m4a</code>, <code>{ss[-1]["id"]}.m4a</code>.</li>
</ol>
<h3>After recording</h3>
<div class="box">Copy the files into <code>cm_proj/roleplay/</code> on the server. Then, for each file (here <code>{ss[0]["id"]}</code>):
<pre>cd ~/cm_proj
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m whosaid.cli roleplay/{ss[0]["id"]}.m4a --lang {lang} --asr {asr} --out roleplay/{ss[0]["id"]}.ftn
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m whosaid.cli roleplay/{ss[0]["id"]}.m4a --lang {lang} --asr parrotlet --out roleplay/{ss[0]["id"]}.parrotlet
.venv/bin/python scripts/11_score_roleplay.py roleplay/scripts/{ss[0]["id"]}.json roleplay/{ss[0]["id"]}.ftn.json roleplay/{ss[0]["id"]}.parrotlet.json</pre>
The first two lines give the transcript with who said what, lines the system was unsure about, and what it removed. The last line scores both against the script.</div>"""


def main():
    for lang, name in LANG.items():
        ss = [json.loads(p.read_text("utf8")) for p in sorted((ROOT / "roleplay" / "scripts").glob(f"{lang}_*.json"))]
        if not ss: continue
        doc = f'<!DOCTYPE html><html lang="{lang}"><meta charset="utf-8"><style>{CSS}</style><body>{intro_html(lang, ss)}{"".join(map(script_html, ss))}{key_html(ss)}</body></html>'
        out = ROOT / f"demo_scripts_{name.lower()}.pdf"; HTML(string=doc, base_url=str(ROOT)).write_pdf(out); print("wrote", out)


if __name__ == "__main__":
    main()
