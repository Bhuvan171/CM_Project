"""Charts for the slides, built from the saved results (no model runs).

    .venv/bin/python slides/make_figures.py      # writes slides/figures/*.pdf

Every number is read from results/ except the dataset hours, which come from the
write-up (section 6) and the audio on disk.
"""
import csv
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
PREVIEW = Path(sys.argv[1]) if len(sys.argv) > 1 else None   # optional folder for PNG previews

# Palette, checked with the dataviz validator (all pairs, CVD-safe on a cream surface).
OLIVE, ORANGE, TEAL = "#5F7414", "#DB7F32", "#1B7FA3"
GREY, GREY_LIGHT = "#9C9A8C", "#C9C6B8"
INK, INK2, GRID = "#2A2A24", "#6B6A5E", "#E3E0D5"
CM = 1 / 2.54
TAU = json.loads((ROOT / "config" / "grounding.json").read_text())["tau"]

plt.rcParams.update({
    "font.family": ["Nimbus Sans", "Liberation Sans"], "font.size": 7.5, "text.color": INK,
    "axes.labelcolor": INK2, "axes.edgecolor": GREY_LIGHT, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6,
    "ytick.major.width": 0, "xtick.major.size": 2.5, "ytick.major.size": 0,
    "savefig.transparent": True, "pdf.fonttype": 42,
})

SCORE = list(csv.DictReader(open(ROOT / "results" / "scorecard.csv")))
DIFF = list(csv.DictReader(open(ROOT / "results" / "differences.csv")))


def score(s, asr, system, lang="all", cond="all"):
    r = [r for r in SCORE if (r["set"], r["lang"], r["cond"], r["asr"], r["system"]) == (s, lang, cond, asr, system)]
    return r[0]


def diff(s, asr, compare, metric, lang="all", cond="all"):
    r = [r for r in DIFF if (r["set"], r["lang"], r["cond"], r["asr"], r["compare"], r["metric"]) ==
         (s, lang, cond, asr, compare, metric)]
    return {k: float(r[0][k]) for k in ("base", "new", "diff", "lo", "hi")}


def tidy(ax, grid="x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.02)   # for the HTML/PDF build
    if PREVIEW:
        fig.savefig(PREVIEW / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02,
                    transparent=False, facecolor="#F4F1E8")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ---------------------------------------------------------------------------
# 1. Datasets: hours (tuning vs test) and what each one can test.
# ---------------------------------------------------------------------------
def fig_data():
    rows = [  # name, kind, tuning h, test h, [wrong owner, invented, real words lost, medical]
        ("Indic DiarBench", "real conversations", 3.8, 10.0, [1, 0, 1, 0]),
        ("ClinicMix v2 (ours)", "generated clinics", 2.6, 7.8, [1, 1, 1, 0]),
        ("No-speech clips (ours)", "clinic sounds, no speech", 0.41, 0.41, [0, 1, 0, 0]),
        ("Eka Medical ASR", "medical Hindi demos", 0.0, 0.55, [0, 0, 1, 1]),
        ("Humyn multi-speaker", "real conversations", 1.5, 0.0, None),
    ]
    cols = ["Wrong\nowner", "Invented\ntext", "Real words\nlost", "Medical\nwords"]
    fig = plt.figure(figsize=(12.6 * CM, 4.0 * CM))
    ax = fig.add_axes([0.25, 0.06, 0.36, 0.80])
    mx = fig.add_axes([0.64, 0.06, 0.36, 0.80])
    y = np.arange(len(rows))[::-1]
    for yi, (name, kind, tu, te, _) in zip(y, rows):
        ax.barh(yi, tu, height=0.5, color=GREY_LIGHT, edgecolor="none")
        ax.barh(yi, te, left=tu, height=0.5, color=OLIVE, edgecolor="none")
        if tu + te > 0:
            label = f"{tu + te:.1f} h" if tu + te >= 1 else f"{(tu + te) * 60:.0f} min"
            ax.text(tu + te + 0.2, yi, label, va="center", fontsize=7, color=INK)
        ax.text(-0.3, yi + 0.12, name, ha="right", va="center", fontsize=7.5, color=INK, weight="bold")
        ax.text(-0.3, yi - 0.24, kind, ha="right", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_yticks([])
    ax.set_xticks([0, 5, 10, 15])
    ax.set_xticklabels(["0", "5", "10", "15 h"])
    tidy(ax)
    ax.spines["left"].set_visible(False)
    ax.text(0, len(rows) - 0.25, "■", color=GREY_LIGHT, fontsize=7, va="bottom")
    ax.text(0.55, len(rows) - 0.25, "tuning", color=INK2, fontsize=6.5, va="bottom")
    ax.text(3.0, len(rows) - 0.25, "■", color=OLIVE, fontsize=7, va="bottom")
    ax.text(3.55, len(rows) - 0.25, "test (never used for tuning)", color=INK2, fontsize=6.5, va="bottom")

    mx.set_xlim(-0.5, len(cols) - 0.5)
    mx.set_ylim(-0.6, len(rows) - 0.4)
    mx.axis("off")
    for j, c in enumerate(cols):
        mx.text(j, len(rows) - 0.25, c, ha="center", va="bottom", fontsize=6.2, color=INK2, linespacing=1.0)
    for yi, (*_, tests) in zip(y, rows):
        if tests is None:
            mx.text((len(cols) - 1) / 2, yi, "tuning only", ha="center", va="center", fontsize=6.5, color=INK2,
                    style="italic")
            continue
        for j, t in enumerate(tests):
            mx.scatter(j, yi, s=34, color=OLIVE if t else "none", edgecolor=OLIVE if t else GREY_LIGHT,
                       linewidth=0.8)
    save(fig, "fig_data")


# ---------------------------------------------------------------------------
# 2. No-speech clips: share where the system states text as fact.
# ---------------------------------------------------------------------------
def fig_silence():
    systems = [("A transcribe-first", "A"), ("A + guard", "A + guard"),
               ("B speakers-first", "B"), ("C guard", "B + guard")]
    fig, axes = plt.subplots(1, 2, figsize=(12.6 * CM, 3.9 * CM), sharey=True)
    for ax, (asr, title) in zip(axes, [("parrotlet", "Parrotlet (medical model)"),
                                       ("whisper", "Whisper large-v3")]):
        vals = [float(score("nospeech", asr, s)["clips_with_conf_text_pct"]) for s, _ in systems]
        x = np.arange(len(vals))
        cols = [ORANGE if "guard" not in s else OLIVE for s, _ in systems]
        ax.bar(x, vals, width=0.55, color=cols, edgecolor="none")
        for xi, v in zip(x, vals):
            ax.text(xi, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, color=INK,
                    weight="bold" if v == 0 else "normal")
        ax.set_xticks(x)
        ax.set_xticklabels([t for _, t in systems], fontsize=7)
        ax.set_title(title, fontsize=8, color=INK, loc="left", pad=4, weight="bold")
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 50, 100])
        ax.set_yticklabels(["0", "50", "100%"])
        tidy(ax, "y")
    axes[0].set_ylabel("no-speech clips with text", fontsize=7)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_silence")


# ---------------------------------------------------------------------------
# 3. Wrong-owner words stated with confidence, before and after the guard.
# ---------------------------------------------------------------------------
def fig_owner():
    rows = [("parrotlet", "diarbench", "Parrotlet · real conversations"),
            ("parrotlet", "clinicmix", "Parrotlet · ClinicMix"),
            ("whisper", "diarbench", "Whisper · real conversations"),
            ("whisper", "clinicmix", "Whisper · ClinicMix")]
    fig, ax = plt.subplots(figsize=(8.4 * CM, 3.7 * CM))
    for i, (asr, s, name) in enumerate(rows):
        d = diff(s, asr, "C guard - B speakers-first", "wrong_conf_pct")
        y = len(rows) - 1 - i
        ax.plot([d["new"], d["base"]], [y, y], color=GREY_LIGHT, linewidth=2, solid_capstyle="round", zorder=1)
        ax.scatter(d["base"], y, s=40, color=GREY, zorder=2, edgecolor="white", linewidth=0.8)
        ax.scatter(d["new"], y, s=40, color=OLIVE, zorder=3, edgecolor="white", linewidth=0.8)
        ax.text(d["base"] + 0.18, y, f"{d['base']:.1f}%", va="center", fontsize=7, color=INK2)
        ax.text(d["new"] - 0.18, y, f"{d['new']:.1f}%", va="center", ha="right", fontsize=7.5, color=INK,
                weight="bold")
        ax.text(8.3, y, f"{d['diff']:+.1f}  [{d['lo']:+.1f}, {d['hi']:+.1f}]".replace("-", "−"),
                va="center", fontsize=7, color=INK)
        ax.text(-0.1, y, name, va="center", ha="right", fontsize=7.5, color=INK)
    ax.text(8.3, len(rows) - 0.35, "change  [95% CI]", va="center", fontsize=6.5, color=INK2)
    ax.set_xlim(0, 8)
    ax.set_ylim(-0.6, len(rows) - 0.3)
    ax.set_yticks([])
    ax.set_xticks([0, 2, 4, 6, 8])
    ax.set_xticklabels(["0", "2", "4", "6", "8%"])
    ax.set_xlabel("confident wrong-owner words, % of real words", fontsize=7)
    tidy(ax)
    ax.spines["left"].set_visible(False)
    ax.scatter([3.6], [len(rows) - 0.35], s=22, color=GREY, clip_on=False)
    ax.text(3.85, len(rows) - 0.35, "without guard", va="center", fontsize=6.5, color=INK2)
    ax.scatter([6.0], [len(rows) - 0.35], s=22, color=OLIVE, clip_on=False)
    ax.text(6.25, len(rows) - 0.35, "with guard", va="center", fontsize=6.5, color=INK2)
    save(fig, "fig_owner")


# ---------------------------------------------------------------------------
# 4. Error rate on real conversations: A, B, C (ours), perfect speaker turns.
# ---------------------------------------------------------------------------
def fig_tcpwer():
    systems = [("A transcribe-first", "A  transcribe first", GREY_LIGHT),
               ("B speakers-first", "B  speakers first", GREY),
               ("C guard", "C  B + guard (ours)", OLIVE),
               ("Ceiling true turns", "perfect speaker turns", TEAL)]
    fig, axes = plt.subplots(1, 2, figsize=(5.0 * CM, 3.6 * CM), sharey=True)
    y = np.arange(len(systems))[::-1]
    for ax, (lang, title) in zip(axes, [("hi", "Hindi"), ("kn", "Kannada")]):
        vals = [float(score("diarbench", "parrotlet", s, lang)["tcpwer"]) for s, _, _ in systems]
        ax.barh(y, vals, height=0.62, color=[c for *_, c in systems], edgecolor="none")
        for yi, v in zip(y, vals):
            ax.text(v + 2, yi, f"{v:.1f}", va="center", fontsize=6.8, color=INK)
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=3, weight="bold")
        ax.set_xlim(0, 90)
        ax.set_xticks([0, 40, 80])
        tidy(ax)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([t for _, t, _ in systems], fontsize=6.6)
    fig.text(0.62, -0.13, "tcpWER %  (real conversations, Parrotlet, lower is better)", ha="center",
             fontsize=6.5, color=INK2)
    fig.subplots_adjust(wspace=0.12)
    save(fig, "fig_tcpwer")


# ---------------------------------------------------------------------------
# 5. Cost: share of lines the guard marks unsure.
# ---------------------------------------------------------------------------
def fig_unsure():
    rows = []
    for s, sname in [("diarbench", "Real"), ("clinicmix", "ClinicMix")]:
        for asr, aname in [("parrotlet", "Parrotlet"), ("whisper", "Whisper")]:
            for lang, lname in [("hi", "Hindi"), ("kn", "Kannada")]:
                rows.append((f"{aname} · {lname} · {sname}", float(score(s, asr, "C guard", lang)["unsure_pct"])))
    fig, ax = plt.subplots(figsize=(4.4 * CM, 4.6 * CM))
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [v for _, v in rows], height=0.6, color=TEAL, edgecolor="none")
    for yi, (name, v) in zip(y, rows):
        ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, _ in rows], fontsize=6.3)
    ax.set_xlim(0, 60)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xticklabels(["0", "20", "40", "60%"])
    ax.set_xlabel("words marked unsure", fontsize=6.5)
    tidy(ax)
    save(fig, "fig_unsure")


# ---------------------------------------------------------------------------
# 6. H1: cleaning the audio first.
# ---------------------------------------------------------------------------
def fig_cleaning():
    setups = [("clean nothing", None), ("clean speakers, raw words", "clean speakers, raw words - B speakers-first"),
              ("raw speakers, clean words", "raw speakers, clean words - B speakers-first"),
              ("clean both", "clean both - B speakers-first")]
    labels = {"clean nothing": "No cleaning", "clean speakers, raw words": "Clean audio to find speakers\n(H1)",
              "raw speakers, clean words": "Clean audio to read words", "clean both": "Clean both"}
    fig, ax = plt.subplots(figsize=(9.6 * CM, 3.5 * CM))
    y = np.arange(len(setups))[::-1]
    for yi, (name, cmp) in zip(y, setups):
        if cmp is None:
            v = diff("clinicmix", "parrotlet", setups[1][1], "tcpwer")["base"]
            ax.barh(yi, v, height=0.55, color=GREY, edgecolor="none")
            ax.text(v + 1.5, yi, f"{v:.1f}", va="center", fontsize=7.5, color=INK)
            continue
        d = diff("clinicmix", "parrotlet", cmp, "tcpwer")
        ax.barh(yi, d["new"], height=0.55, color=ORANGE, edgecolor="none")
        ax.plot([d["base"] + d["lo"], d["base"] + d["hi"]], [yi, yi], color=INK, linewidth=0.8)
        ax.text(d["base"] + d["hi"] + 1.8, yi,
                f"{d['new']:.1f}   ({d['diff']:+.1f}  [{d['lo']:+.1f}, {d['hi']:+.1f}])", va="center",
                fontsize=7, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([labels[n] for n, _ in setups], fontsize=7)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("tcpWER %  (ClinicMix, Parrotlet, lower is better);  [95% CI of the change]", fontsize=6.8)
    ax.xaxis.set_label_coords(0.42, -0.22)
    tidy(ax)
    save(fig, "fig_cleaning")


# ---------------------------------------------------------------------------
# 7. Grounding check on the no-speech test clips, by sound.
# ---------------------------------------------------------------------------
def words(t):
    return re.sub(r"<[^>]*>|\[[^\]]*\]", " ", t).strip()


def nospeech_counts(path, check):
    d = json.loads(path.read_text())
    out = {"silence": 0, "cough": 0, "other": 0}
    for k, v in d.items():
        t = " ".join(words(x["text"]) for x in v if not (check and x["g"] < TAU)).strip()
        if t:
            snd = k.split("_")[2]
            out[snd if snd in out else "other"] += 1
    return out


def fig_check():
    runs = [("Parrotlet", "a0", False), ("+ grounding check (new)", "a0", True),
            ("contrastive decoding", "a1", False), ("contrastive + check", "a1", True)]
    fig, ax = plt.subplots(figsize=(5.4 * CM, 3.9 * CM))
    y = np.arange(len(runs))[::-1]
    parts = [("silence", ORANGE, "silence"), ("cough", TEAL, "cough"), ("other", GREY, "other sounds")]
    for yi, (name, a, check) in zip(y, runs):
        c = nospeech_counts(ROOT / "results" / "acd" / f"nospeech.{a}.json", check)
        left = 0
        for key, col, _ in parts:
            w = c[key]
            if w:
                ax.barh(yi, w - 0.4, left=left + 0.2, height=0.6, color=col, edgecolor="none")
                if w >= 4:
                    ax.text(left + w / 2, yi, str(w), ha="center", va="center", fontsize=6.5,
                            color="white", weight="bold")
            left += w
        ax.text(left + 1, yi, f"{left} / 150", va="center", fontsize=7, color=INK,
                weight="bold" if check and a == "a0" else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([n for n, *_ in runs], fontsize=7)
    ax.set_xlim(0, 68)
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("no-speech test clips with words", fontsize=6.5)
    tidy(ax)
    for i, (_, col, lab) in enumerate(parts):
        ax.scatter([1.5 + i * 17], [len(runs) - 0.25], marker="s", s=14, color=col, clip_on=False)
        ax.text(3.4 + i * 17, len(runs) - 0.25, lab, va="center", fontsize=6.3, color=INK2)
    ax.set_ylim(-0.5, len(runs) - 0.05)
    save(fig, "fig_check")


# ---------------------------------------------------------------------------
# 8. Grounding scores: real speech vs text written over silence or a cough.
# ---------------------------------------------------------------------------
def fig_grounding():
    rng = np.random.default_rng(0)
    acd = ROOT / "results" / "acd"
    dia = [t["g"] for v in json.loads((acd / "diarbench.a0.json").read_text()).values() for t in v
           if t["text"].strip()]
    eka = [t["g"] for v in json.loads((acd / "eka.a0.json").read_text()).values() for t in v if t["text"].strip()]
    ns = json.loads((acd / "nospeech.a0.json").read_text())
    sil = [(v[0]["g"], words(v[0]["text"])) for k, v in ns.items() if "_silence_" in k and words(v[0]["text"])]
    cough = [v[0]["g"] for k, v in ns.items() if "_cough_" in k and words(v[0]["text"])]
    rows = [(f"Real speech · Eka medical Hindi ({len(eka)} clips)", eka, OLIVE, 0.6, 9),
            (f"Real speech · conversation turns ({len(dia):,})", dia, OLIVE, 0.18, 4),
            (f"Nobody spoke · cough ({len(cough)} clips)", cough, TEAL, 0.9, 16),
            (f"Nobody spoke · silence ({len(sil)} clips)", [g for g, _ in sil], ORANGE, 0.9, 16)]
    fig, ax = plt.subplots(figsize=(9.6 * CM, 4.0 * CM))
    for i, (name, vals, col, alpha, s) in enumerate(rows):
        y = len(rows) - 1 - i
        jit = rng.uniform(-0.22, 0.22, len(vals))
        ax.scatter(vals, y + jit, s=s, color=col, alpha=alpha, edgecolor="none", zorder=2)
        ax.text(-0.15, y, name, ha="right", va="center", fontsize=7, color=INK)
    ax.axvspan(0, TAU, color=ORANGE, alpha=0.07, zorder=0)
    ax.axvline(TAU, color=INK, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
    ax.text(TAU, 3.5, f"dropped  ←  {TAU:.2f}  →  kept", ha="center", va="bottom", fontsize=7, color=INK,
            clip_on=False)
    # name the three clusters of silence text from their own scores
    groups = {"prescription": [], "write it down": [], "Okay.": []}
    for g, t in sil:
        key = "prescription" if "prescrib" in t else "write it down" if "write it down" in t else "Okay."
        groups[key].append(g)
    low = groups["prescription"] + groups["write it down"]
    ax.text(np.mean(low), -0.38, "prescriptions,\n“write it down”", ha="center", va="top",
            fontsize=6.3, color=INK2, linespacing=1.05)
    ax.text(np.mean(groups["Okay."]) + 0.3, -0.38, "“Okay.”", ha="center", va="top", fontsize=6.3, color=INK2)
    ax.text(max(cough) + 0.25, 1, "“I have a pain in my back” …", ha="left", va="center", fontsize=6.3,
            color=INK2)
    ax.set_xlim(0, 9)
    ax.set_ylim(-1.15, len(rows) - 0.55)
    ax.set_yticks([])
    ax.set_xticks(range(0, 10))
    ax.set_xlabel("grounding score: how much the audio raised the text's probability over silence", fontsize=7)
    tidy(ax)
    ax.spines["left"].set_visible(False)
    save(fig, "fig_grounding")


# ---------------------------------------------------------------------------
# 9. Reverse check on the no-speech test clips, by sound (scripts/15_reverse_check.py).
# ---------------------------------------------------------------------------
def fig_reverse():
    sys.path.insert(0, str(ROOT))
    from whosaid.data import load_items
    from whosaid.normalize import normalize
    rv = json.loads((ROOT / "config" / "grounding_reverse.json").read_text())
    out = json.loads((ROOT / "results" / "acd" / "nospeech.a0.json").read_text("utf8"))
    rev = json.loads((ROOT / "results" / "acd" / "nospeech.rev.json").read_text())
    its = [i for i in load_items("nospeech") if i["split"] == "test"]
    nw = lambda o, lang: len(normalize(re.sub(r"<[^>]*>|\[[^\]]*\]", " ", o["text"]), lang).split())
    rules = {"Parrotlet": lambda o, r, l: True,
             "+ silence check": lambda o, r, l: o["g"] >= TAU,
             "+ reverse check (new)": lambda o, r, l: o["g"] >= TAU and (r is None or nw(o, l) < rv["min_words"] or r >= rv["tau_rev"])}
    fig, ax = plt.subplots(figsize=(5.4 * CM, 3.2 * CM))
    y = np.arange(len(rules))[::-1]
    parts = [("silence", ORANGE, "silence"), ("cough", TEAL, "cough"), ("other", GREY, "other sounds")]
    for yi, (name, keep) in zip(y, rules.items()):
        c = {"silence": 0, "cough": 0, "other": 0}
        for it in its:
            o, r = out[it["id"]][0], rev[it["id"]][0]
            if nw(o, it["lang"]) and keep(o, r, it["lang"]):
                c[it["cond"] if it["cond"] in c else "other"] += 1
        left = 0
        for key, col, _ in parts:
            w = c[key]
            if w:
                ax.barh(yi, w - 0.4, left=left + 0.2, height=0.6, color=col, edgecolor="none")
                if w >= 3:
                    ax.text(left + w / 2, yi, str(w), ha="center", va="center", fontsize=6.5, color="white", weight="bold")
            left += w
        ax.text(left + 1, yi, f"{left} / 150", va="center", fontsize=7, color=INK, weight="bold" if "reverse" in name else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(list(rules), fontsize=7)
    ax.set_xlim(0, 42)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("no-speech test clips with words", fontsize=6.5)
    tidy(ax)
    for i, (_, col, lab) in enumerate(parts):
        ax.scatter([1 + i * 11], [len(rules) - 0.25], marker="s", s=14, color=col, clip_on=False)
        ax.text(2.2 + i * 11, len(rules) - 0.25, lab, va="center", fontsize=6.3, color=INK2)
    ax.set_ylim(-0.5, len(rules) - 0.05)
    save(fig, "fig_reverse")


if __name__ == "__main__":
    for f in (fig_data, fig_silence, fig_owner, fig_tcpwer, fig_unsure, fig_cleaning, fig_check, fig_grounding, fig_reverse):
        f()
