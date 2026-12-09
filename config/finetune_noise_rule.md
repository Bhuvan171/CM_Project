# Added 2026-12-09, after the first Kannada fine-tune was seen to write text on every no-speech test clip (transcribe-first design)

Same split, data and settings as the first fine-tune, plus 300 no-speech clips with empty transcripts, made only from
tuning-side sound files (see scripts/09_finetune.py, negatives()). Epoch chosen on dev WER exactly as before.
Model names: iisc_<lang>_ftn. Reported against iisc_<lang>_ft on the same held-out sets:
  1. No-speech TEST clips: share with any text and with confident text, designs A and B.
  2. Held-out DiarBench, design B: tcpWER, paired 95% interval (should not get clearly worse).
  3. ClinicMix test: invented words per silent minute.
This is a follow-up experiment, decided after seeing test results of the first fine-tune; it is labelled that way.

## Decoding bug found and fixed (2026-12-09, 21:30)
The IISc models' generation config forbids the end-of-text token as the first output (begin_suppress_tokens 50257), so no IISc model
could ever return an empty transcript; the empty-transcript training could not show at inference. Found because the retrained model
still wrote text on every no-speech test clip. Fix: allow it (whosaid/models.py, WhisperFT). Applied to ALL IISc models (untrained,
fine-tuned, fine-tuned + noise) and all of them re-run; outputs and report from before the fix are kept in cache/old/eos_blocked/ and
results/finetune_<lang>_eos_blocked.md. Check on tuning no-speech clips before re-running: fine-tuned+noise left 71/72 empty, real speech 0/8 empty.
