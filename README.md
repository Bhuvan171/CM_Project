# Who Said What, and Nobody Said That

**Catching two silent errors of AI medical scribes, in Hindi and Kannada: words credited to the wrong speaker, and words nobody said.**

Group 9 · Computing for Medicine, end-semester project

AI scribes turn a doctor–patient conversation into the patient's record. In a busy Indian clinic, two errors get through
unnoticed. A *wrong owner*: the relative says "no allergy" and the transcript puts it under the patient's name. *No owner*:
the patient only coughs, and the speech model writes "I have a pain in my back". Word error rate sees neither, so we
measure both separately, and we built a guard that sits between speech recognition and note writing. It needs no training,
works with any recogniser, flags lines it cannot vouch for, and logs every removal with its reason. Two decoding-time checks
then compare the model's text against silent audio and against the same audio played backwards, to drop text the audio did
not cause.

## Slides and talk

- **[Group09_Final_Project_Presentation.pdf](Group09_Final_Project_Presentation.pdf)**: the presentation (35 pages)
- **[Group09_Speaking_Script.pdf](Group09_Speaking_Script.pdf)**: who says what, slide by slide (ten speakers, about 16 minutes)
- [slides/](slides/): sources for both, and how to rebuild them ([slides/README.md](slides/README.md))
- [Who_Said_What_and_Nobody_Said_That.md](Who_Said_What_and_Nobody_Said_That.md): the full write-up

## Results in brief

All on held-out test data; thresholds were fixed on tuning data first. Intervals are 95%, from resampling whole recordings.

| Finding | Number |
|---|---|
| Text written over no speech, stated as fact (design A: Parrotlet / Whisper) | 22% / 83% of clips → **0%** with the guard |
| Confident wrong-owner words, real conversations (Parrotlet) | 3.7% → **1.8%** (−1.8 points, −2.8 to −1.0) |
| Price of the guard | 21–49% of words marked unsure; Parrotlet lost 2.1 points of real words on ClinicMix |
| No-speech clips with invented words, Parrotlet alone | 32 / 150 → 24 (silence check) → **11** (+ reverse check) |
| Cough clips with an invented symptom | 16 / 25 → **3 / 25** with the reverse check |
| Price of the two checks | 0.2–0.4 points of real words; error rate moves by 0.2 points or less |
| Cleaning the audio first (H1) | not supported: every set-up got worse (+3.6 to +13.0 tcpWER) |

Full tables: [results/report.md](results/report.md), [results/acd_report.md](results/acd_report.md) (silence check),
[results/reverse_report.md](results/reverse_report.md) (reverse check).

## Running it

```bash
GPU=0 ./run_all.sh                     # set-up, downloads, test data, all models, tuning, scoring, report
.venv/bin/python -m whosaid.cli visit.mp3 --lang kn --out visit                     # one recording -> visit.md + visit.json
.venv/bin/python -m whosaid.cli visit.webm --lang hi --check --english --out visit  # + both checks, + English column
.venv/bin/python scripts/13_acd_eval.py          # silence check evaluation
.venv/bin/python scripts/15_reverse_check.py     # reverse check: tuning, then test (~40 min on one A100)
```

Any audio format ffmpeg reads works. The English column (IndicTrans2) needs a Hugging Face login; everything else downloads
without one. Model and dataset versions are pinned in `config/revisions.json`.

| Path | What it holds |
|---|---|
| `whosaid/` | The pipeline, the guard (`guard.py`), the scorer (`score.py`), the checks (`models.py`), the CLI (`cli.py`) |
| `scripts/` | Numbered steps, from download to report |
| `config/` | Thresholds fixed before testing: `frozen.json` (guard), `grounding.json`, `grounding_reverse.json` |
| `results/` | Every number, as Markdown, CSV and JSON |
| `slides/` | The presentation and speaking script, with their sources |

## Team

Group 9: Aarush, Bhuvan, Dalvin, Dhruv Jha, Dhruv Kumar, Divjot, Gaurav, Johan, Kuleen, Vishvanth.
