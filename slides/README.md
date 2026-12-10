# Slides

**The deck: [whosaid_slides.pdf](whosaid_slides.pdf)**: 35 pages, 16:9, end-semester presentation (Group 9).
**The talk: [speaking_script.pdf](speaking_script.pdf)**: who says what, slide by slide (ten speakers, about 16 minutes).

Copies of both sit at the top of the repo as `Group09_Final_Project_Presentation.pdf` and `Group09_Speaking_Script.pdf`;
the build scripts refresh them.

| Section | What it covers |
|---|---|
| Background | What an AI scribe does, the two errors (wrong owner, no owner), why word error rate misses both |
| Hypothesis | H1 (clean the audio), H2 (the guard), H3 (grounding checks), each with its pass mark |
| Data | The five datasets, how ClinicMix is built, how tuning and test are kept apart |
| Methodology | The pipeline, the four designs compared, the guard's two questions, the grounding check, the reverse check, the scoring |
| Results | Text written over silence, wrong owners, error rate, cost, H1, the grounding check, the reverse check |
| Conclusion | Three findings, limits and next steps, how to run it, references |

Every number on the slides comes from `results/` (`report.md`, `scorecard.csv`, `differences.csv`, `acd_report.md`,
`reverse_report.md`, `acd/*.json`).

## Files

| File | What it is |
|---|---|
| `whosaid_slides.pdf` | The rendered deck |
| `deck.html` | Source of the PDF: the deck as HTML, styled after the MidcenturyModern Beamer template in olive |
| `build_pdf.sh` | Rebuilds the charts and prints `deck.html` to `whosaid_slides.pdf` |
| `make_figures.py` | Draws every chart from `results/` into `figures/` (PDF and SVG) |
| `figures/` | The charts |
| `whosaid_slides.tex` | The same deck as Beamer source, for the midcentury-olive LaTeX template |
| `preview_theme/` | Stand-ins for the template's `tdstyle.tex` and theme file, for builds without the real template |
| `speaking_script.md` | The speaking script (source) |
| `speaking_script.pdf`, `make_script_pdf.py` | The script as an A4 PDF, one speaker per page, and its builder |

## Rebuilding the PDF

```bash
slides/build_pdf.sh
```

No LaTeX needed. It uses headless Chromium (found automatically in `~/.cache/ms-playwright`; otherwise set
`CHROME=/path/to/chrome`) and prints `overflow check: data-overflow="none"` when every slide fits its page.

Speaking script: `.venv/bin/python slides/make_script_pdf.py` after editing `speaking_script.md`.

## Building the LaTeX version

Copy `whosaid_slides.tex` and `figures/fig_*.pdf` into the template folder (next to `tdstyle.tex` and
`beamerthememidcenturymodern.sty`, with the charts in its `figures/` folder), then run `./check.sh`, or XeLaTeX twice.
Without the template, put the two files from `preview_theme/` beside the `.tex` instead; the result is close to the
template but not identical.

The `.tex` and `deck.html` carry the same text: when you change one, change the other.
