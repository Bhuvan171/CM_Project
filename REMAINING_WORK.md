# Remaining work

> **Delete this file once every box below is ticked**: `git rm REMAINING_WORK.md && git commit -m "Remaining work finished"`.
> It lists what was unfinished on 9 Dec 2026 (22:40 IST), when the first server's GPUs froze and work moved to another server.
> Tick boxes as you go. If something is dropped on purpose, write why next to it instead of ticking it.

## Where things stand

| Part | State |
|---|---|
| Main study (A / B / guard, cleaning 2×2, no-speech clips, Eka) | **Done** 5 Dec. Guard settings frozen in `config/frozen.json` before testing. Results in `results/` and in section 8 of `Who_Said_What_and_Nobody_Said_That.md`. |
| Kannada fine-tune (`iisc_kn_ft`, trained on 3.46 h of DiarBench) | Trained and scored, **but with the decoding bug** (below). Pass mark met: −29.6 points vs untrained (−35.1 to −24.1); ties Parrotlet on held-out real speech (67.6 vs 67.0). |
| Hindi fine-tune (`iisc_hi_ft`) | Same: trained and scored with the bug. Pass mark met: −27.8 (−35.8 to −15.9); ties Parrotlet (43.9 vs 42.5). |
| Kannada fine-tune + 300 empty-transcript noise clips (`iisc_kn_ftn`) | Trained. Only scored with the bug, so its main result is not known yet. |
| Hindi fine-tune + noise clips (`iisc_hi_ftn`) | **Not trained**: the GPU froze during round 1. |
| Role-play scripts | Written: `demo_scripts_hindi.pdf`, `demo_scripts_kannada.pdf`, answer keys in `roleplay/scripts/`, scorer `scripts/11_score_roleplay.py`. **Nothing recorded yet.** |

**The decoding bug.** The IISc models' generation config forbids ending the transcript at the first step, so no IISc model could ever return an empty transcript. It is fixed in `whosaid/models.py` (`WhisperFT`). Every IISc result in `results/finetune_*.md` and `results/finetune_*_eos_blocked.md` is from **before** the fix. On tuning no-speech clips, the fixed noise-trained Kannada model left 71 of 72 empty and still transcribed real speech; that is a small check, not the test result.

## 0. Set up the new server

The repository holds code, settings, splits and results only. Data (6.5 GB), models (31 GB, including the fine-tuned ones) and model outputs (2.7 GB) are not in git.

- [ ] **Either** copy `data/`, `models/` and `cache/` from the old server (fastest: about 40 GB, and no model needs re-running), **or** rebuild everything: `GPU=0 ./run_all.sh` (downloads, builds the test data, runs every model; about a day of GPU). Rebuilding skips tuning because `config/frozen.json` exists, so the frozen settings are used as intended. Check the rebuilt test data against `config/testdata.md5`. Re-run outputs may differ slightly from the committed `results/` because GPUs are not exactly deterministic.
- [ ] Build the environment: `scripts/00_setup.sh` (creates `.venv`; exact versions used are in `requirements.lock.txt`).
- [ ] `.venv/bin/python -m pytest -q` → 13 passed.
- [ ] Do **not** run `scripts/09_finetune.py split` or `scripts/06_evaluate.py tune`: the splits and the guard settings are fixed on purpose.

## 1. Finish the fine-tuning experiment (GPU, about 3 h on a free 40 GB GPU)

One command does all of it and skips anything already finished:
`GPU=0 scripts/finish_finetune.sh > logs/finish_finetune.log 2>&1`
It trains any missing model (if `models/` was not copied, that includes the three trained ones, about 1–1.5 h each), re-runs every IISc model with the fixed decoding, and writes `results/finetune_kn.md` and `results/finetune_hi.md`.

- [ ] `models/iisc_hi_ftn` trained.
- [ ] All IISc outputs re-run with the fixed decoding. If `cache/` was copied from the old server, first move away any old `cache/asr/iisc_*` and `cache/evd/iisc_*` that predate the fix (on the old server they are already in `cache/old/eos_blocked/`).
- [ ] Pass marks re-checked for both languages (the "Primary test" line at the top of each report).
- [ ] The follow-up question answered (`config/finetune_noise_rule.md`): do the noise clips cut text on the **no-speech test clips** without clearly hurting held-out tcpWER? Compare with the `_eos_blocked` reports.

## 2. Role-plays (people, then GPU)

- [ ] A native speaker checks the wording in `roleplay/scripts/*.json` (Kannada especially). After any edit, rebuild the PDFs: install `weasyprint` in a separate environment, then `python scripts/12_make_script_pdfs.py`. Rebuild them anyway once `iisc_hi_ftn` exists; the Hindi PDF currently names `iisc_hi_ft` because the noise-trained Hindi model doesn't exist yet.
- [ ] Every speaker signs the consent form.
- [ ] Record `hi_1`, `hi_2`, `kn_1`, `kn_2` (page 1 of each PDF) and put the files in `roleplay/`. Recordings and transcripts are git-ignored: never commit voices.
- [ ] Run the command-line tool with the fine-tuned model and with Parrotlet, then score both with `scripts/11_score_roleplay.py` (exact commands are on page 1 of the PDFs).
- [ ] Doctor/patient labelling needs Ollama with `gemma2:9b` on the new server (`ollama pull gemma2:9b`; set `OLLAMA_URL` if it isn't on localhost). It has never been tested on a consultation, and on a film-launch clip it wrongly labelled speakers "patient" and "companion". Test it on the role-plays; if it is wrong, say so, or run with `--no-roles`.

## 3. Write-up (no GPU)

- [ ] Add the fine-tuning work to `Who_Said_What_and_Nobody_Said_That.md`: why (Kannada recognition was the bottleneck), the split and pass mark fixed before training, results for both languages against the untrained model and Parrotlet, the empty-transcript follow-up (labelled as decided after seeing results), and the decoding bug and its fix.
- [ ] Report character error next to word error for Kannada. Its words are long, so word error overstates the damage (fine-tuned, tuning data: WER 60.1 % vs CER 27.7 %; a quarter of word errors are 1–2 letters off).
- [ ] Flag the Hindi speaker numbers on the generated conversations as affected by a data flaw. The speaker detector finds one speaker too many in 63 of 90 Hindi test files (22 of 90 for Kannada), even in quiet audio, so Hindi speaker-label cost is 22–27 points there vs 4–6 for Kannada. Real Hindi conversations don't show this (8.2 vs 8.5 on DiarBench). Optional check: compare how similar each Hindi source speaker's voice is across their own sentences, against Kannada.
- [ ] Rename our generated set; "ClinicMix" is also the name of the team repository's generator.
- [ ] State the limits:
  - The guard flags about 30 % of words on noisy audio. Correctly credited words were flagged 13–16 % of the time on test, against a target of at most 8 % on tuning data. It was not retuned, because that would use test results.
  - Second-listener scores on all of DiarBench were printed before the dev/test split existed; nothing was tuned on them.
  - Whisper's retry and length settings were changed mid-run, using tuning data only.
  - The role labeller is untested.
- [ ] Look at `results/fig_*.png`, rebuild the demo page (`scripts/08_demo.py` → `demo/index.html`, not in git) and check it in a browser.
- [ ] Merge into the team deck. Both projects independently find that cleaning the audio does not help work out who spoke, with different denoisers, speaker splitters and data.

## 4. Optional, after the presentation

- More conversational Kannada from IndicVoices (needs a Hugging Face login and accepting its terms). Kannada stopped improving after 2 training rounds, a sign of too little data.
- An English test set: PriMock57 (CC BY 4.0, doctor and patient on separate channels).

## 5. When all of the above is done

- [ ] Delete this file and commit the deletion.
