# Fine-tuning on real conversations (kn)

Split fixed 2026-12-09 17:35:36: trained on 3.46 h (34 source recordings); held out 1.24 h (11 recordings), never trained on. Guard settings unchanged from the main run.

**Primary test (fixed before training): MET.** Held-out DiarBench, system B, fine-tuned minus untrained tcpWER: -29.6 points (-35.1 to -24.1).

Training: 1673 speaker turns, best epoch 2 of 5 chosen on the dev part. Dev WER by epoch: 93.7, 62.5, 60.0, 61.0, 60.5, 60.5.


## DiarBench held-out

| Recogniser | System | tcpWER % (95% interval) | Real words kept % | Confident wrong-owner % | Speaker-label cost | Marked unsure % | Clips with confident text % |
|---|---|---|---|---|---|---|---|
| Parrotlet | A | 69.1 (63.1–73.7) | 36.5 | 1.75 | 5.8 | 0.0 | 100.0 |
| Parrotlet | B | 67.0 (60.0–72.6) | 41.5 | 1.61 | 5.8 | 0.0 | 100.0 |
| Parrotlet | C | 67.0 (59.9–72.6) | 41.5 | 0.41 | 5.8 | 39.6 | 100.0 |
| Parrotlet | Ceiling | 64.8 (58.6–69.5) | 41.1 | 0.63 | 2.5 | 0.0 | 100.0 |
| Whisper large-v3 | A | 96.4 (94.1–99.6) | 6.1 | 0.17 | 2.4 | 0.0 | 100.0 |
| Whisper large-v3 | B | 96.1 (93.5–99.5) | 7.1 | 0.28 | 3.3 | 0.0 | 100.0 |
| Whisper large-v3 | C | 96.0 (93.4–99.3) | 7.2 | 0.08 | 3.2 | 45.8 | 100.0 |
| IISc, untrained | A | 98.0 (95.4–99.0) | 2.2 | 0.03 | 0.1 | 0.0 | 100.0 |
| IISc, untrained | B | 97.2 (94.6–99.0) | 7.8 | 0.56 | 5.1 | 0.0 | 100.0 |
| IISc, untrained | C | 96.8 (94.2–98.7) | 7.8 | 0.09 | 4.6 | 60.8 | 100.0 |
| IISc, untrained | Ceiling | 95.2 (92.5–97.1) | 8.1 | 0.63 | 3.4 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | A | 76.2 (70.9–80.1) | 27.7 | 1.28 | 4.5 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | B | 67.6 (59.8–74.7) | 42.3 | 1.87 | 5.9 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | C | 67.2 (59.4–74.6) | 42.1 | 0.37 | 5.9 | 39.5 | 100.0 |
| IISc, fine-tuned (ours) | Ceiling | 64.9 (58.5–70.2) | 42.4 | 0.67 | 2.0 | 0.0 | 100.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | A | 77.3 (72.2–81.0) | 26.3 | 1.22 | 4.1 | 0.0 | 100.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | B | 67.3 (59.4–74.8) | 43.1 | 1.85 | 5.8 | 0.0 | 100.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | C | 67.0 (59.2–74.6) | 43.1 | 0.40 | 5.7 | 41.1 | 100.0 |

| Comparison | Measure | Before → after | Change (95% interval) |
|---|---|---|---|
| iisc_kn_ft B - iisc_kn B | tcpwer | 97.2 → 67.6 | -29.6 (-35.1 to -24.1) |
| iisc_kn_ft B - iisc_kn B | real_words_pct | 7.8 → 42.3 | +34.5 (+30.7 to +39.1) |
| iisc_kn_ft C - iisc_kn C | tcpwer | 96.8 → 67.2 | -29.6 (-35.3 to -23.9) |
| iisc_kn_ft C - iisc_kn C | real_words_pct | 7.8 → 42.1 | +34.3 (+30.5 to +39.1) |
| iisc_kn_ft B - parrotlet B | tcpwer | 67.0 → 67.6 | +0.5 (-1.6 to +3.0) |
| iisc_kn_ft B - parrotlet B | real_words_pct | 41.5 → 42.3 | +0.8 (-1.1 to +2.3) |
| iisc_kn_ft C - parrotlet C | tcpwer | 67.0 → 67.2 | +0.2 (-2.0 to +2.8) |
| iisc_kn_ft C - parrotlet C | real_words_pct | 41.5 → 42.1 | +0.6 (-1.2 to +2.1) |
| iisc_kn_ft C - iisc_kn_ft B | tcpwer | 67.6 → 67.2 | -0.4 (-0.6 to -0.1) |
| iisc_kn_ft C - iisc_kn_ft B | real_words_pct | 42.3 → 42.1 | -0.2 (-0.3 to -0.1) |
| iisc_kn_ft B - iisc_kn_ft A | tcpwer | 76.2 → 67.6 | -8.6 (-12.5 to -3.8) |
| iisc_kn_ft B - iisc_kn_ft A | real_words_pct | 27.7 → 42.3 | +14.6 (+12.2 to +16.9) |
| iisc_kn_ftn B - iisc_kn_ft B | tcpwer | 67.6 → 67.3 | -0.3 (-0.9 to +0.5) |
| iisc_kn_ftn B - iisc_kn_ft B | real_words_pct | 42.3 → 43.1 | +0.9 (+0.1 to +1.5) |
| iisc_kn_ftn C - iisc_kn_ft C | tcpwer | 67.2 → 67.0 | -0.2 (-0.7 to +0.4) |
| iisc_kn_ftn C - iisc_kn_ft C | real_words_pct | 42.1 → 43.1 | +0.9 (+0.2 to +1.5) |
| iisc_kn_ftn A - iisc_kn_ft A | tcpwer | 76.2 → 77.3 | +1.1 (+0.4 to +2.0) |
| iisc_kn_ftn A - iisc_kn_ft A | real_words_pct | 27.7 → 26.3 | -1.4 (-2.3 to -0.5) |
| iisc_kn_ftn B - parrotlet B | tcpwer | 67.0 → 67.3 | +0.2 (-2.2 to +3.4) |
| iisc_kn_ftn B - parrotlet B | real_words_pct | 41.5 → 43.1 | +1.7 (-0.7 to +3.2) |
| iisc_kn_ftn C - parrotlet C | tcpwer | 67.0 → 67.0 | -0.0 (-2.3 to +2.9) |
| iisc_kn_ftn C - parrotlet C | real_words_pct | 41.5 → 43.1 | +1.6 (-0.8 to +3.2) |

## ClinicMix test

| Recogniser | System | tcpWER % (95% interval) | Real words kept % | Confident wrong-owner % | Speaker-label cost | Marked unsure % | Clips with confident text % |
|---|---|---|---|---|---|---|---|
| Parrotlet | A | 61.9 (50.6–80.4) | 58.5 | 1.82 | 6.8 | 0.0 | 100.0 |
| Parrotlet | B | 51.4 (47.2–56.5) | 58.9 | 0.81 | 4.4 | 0.0 | 98.9 |
| Parrotlet | C | 50.3 (46.8–54.1) | 57.4 | 0.46 | 3.5 | 20.7 | 93.3 |
| Parrotlet | Ceiling | 48.7 (44.9–52.8) | 60.0 | 0.12 | 1.3 | 0.0 | 100.0 |
| Whisper large-v3 | A | 94.0 (91.8–96.6) | 14.5 | 0.35 | 3.8 | 0.0 | 100.0 |
| Whisper large-v3 | B | 95.7 (93.5–98.0) | 16.9 | 0.20 | 4.2 | 0.0 | 98.9 |
| Whisper large-v3 | C | 92.8 (91.3–94.4) | 16.8 | 0.13 | 3.4 | 22.9 | 94.4 |
| IISc, untrained | A | 81.5 (77.8–84.8) | 23.0 | 0.60 | 2.6 | 0.0 | 100.0 |
| IISc, untrained | B | 77.5 (71.3–83.7) | 45.6 | 0.65 | 5.8 | 0.0 | 98.9 |
| IISc, untrained | C | 67.9 (63.6–72.5) | 45.0 | 0.32 | 4.2 | 27.0 | 94.4 |
| IISc, untrained | Ceiling | 67.9 (63.0–72.7) | 44.0 | 0.12 | 3.7 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | A | 75.4 (69.7–82.1) | 39.3 | 1.06 | 6.6 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | B | 80.7 (72.8–90.6) | 48.5 | 0.79 | 4.1 | 0.0 | 98.9 |
| IISc, fine-tuned (ours) | C | 66.0 (62.3–69.8) | 47.2 | 0.33 | 3.9 | 22.9 | 93.3 |
| IISc, fine-tuned (ours) | Ceiling | 72.6 (66.0–80.1) | 48.6 | 0.09 | 0.7 | 0.0 | 100.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | A | 82.3 (76.7–88.4) | 34.3 | 0.90 | 6.9 | 0.0 | 100.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | B | 83.8 (76.5–92.6) | 46.7 | 0.67 | 3.9 | 0.0 | 98.9 |
| IISc, fine-tuned + empty-transcript noise (ours) | C | 69.9 (66.0–74.2) | 45.5 | 0.27 | 3.9 | 25.0 | 93.3 |

| Comparison | Measure | Before → after | Change (95% interval) |
|---|---|---|---|
| iisc_kn_ft B - iisc_kn B | tcpwer | 77.5 → 80.7 | +3.2 (-1.6 to +8.8) |
| iisc_kn_ft B - iisc_kn B | real_words_pct | 45.6 → 48.5 | +2.9 (+1.4 to +4.5) |
| iisc_kn_ft C - iisc_kn C | tcpwer | 67.9 → 66.0 | -1.9 (-3.8 to -0.1) |
| iisc_kn_ft C - iisc_kn C | real_words_pct | 45.0 → 47.2 | +2.2 (+0.9 to +3.6) |
| iisc_kn_ft B - parrotlet B | tcpwer | 51.4 → 80.7 | +29.3 (+24.1 to +35.7) |
| iisc_kn_ft B - parrotlet B | real_words_pct | 58.9 → 48.5 | -10.4 (-11.5 to -9.2) |
| iisc_kn_ft C - parrotlet C | tcpwer | 50.3 → 66.0 | +15.7 (+14.3 to +17.2) |
| iisc_kn_ft C - parrotlet C | real_words_pct | 57.4 → 47.2 | -10.2 (-11.3 to -8.9) |
| iisc_kn_ft C - iisc_kn_ft B | tcpwer | 80.7 → 66.0 | -14.7 (-22.6 to -8.7) |
| iisc_kn_ft C - iisc_kn_ft B | real_words_pct | 48.5 → 47.2 | -1.3 (-1.8 to -0.8) |
| iisc_kn_ft B - iisc_kn_ft A | tcpwer | 75.4 → 80.7 | +5.2 (-0.3 to +11.6) |
| iisc_kn_ft B - iisc_kn_ft A | real_words_pct | 39.3 → 48.5 | +9.3 (+6.9 to +11.5) |
| iisc_kn_ftn B - iisc_kn_ft B | tcpwer | 80.7 → 83.8 | +3.2 (-0.8 to +6.9) |
| iisc_kn_ftn B - iisc_kn_ft B | real_words_pct | 48.5 → 46.7 | -1.8 (-2.4 to -1.3) |
| iisc_kn_ftn C - iisc_kn_ft C | tcpwer | 66.0 → 69.9 | +4.0 (+2.9 to +5.2) |
| iisc_kn_ftn C - iisc_kn_ft C | real_words_pct | 47.2 → 45.5 | -1.8 (-2.4 to -1.1) |
| iisc_kn_ftn A - iisc_kn_ft A | tcpwer | 75.4 → 82.3 | +6.9 (+3.3 to +10.4) |
| iisc_kn_ftn A - iisc_kn_ft A | real_words_pct | 39.3 → 34.3 | -5.0 (-6.6 to -3.6) |
| iisc_kn_ftn B - parrotlet B | tcpwer | 51.4 → 83.8 | +32.5 (+28.0 to +37.9) |
| iisc_kn_ftn B - parrotlet B | real_words_pct | 58.9 → 46.7 | -12.2 (-13.4 to -11.0) |
| iisc_kn_ftn C - parrotlet C | tcpwer | 50.3 → 69.9 | +19.7 (+17.7 to +21.7) |
| iisc_kn_ftn C - parrotlet C | real_words_pct | 57.4 → 45.5 | -11.9 (-13.3 to -10.7) |

## No-speech test

| Recogniser | System | Clips with any text % | Clips with confident text % |
|---|---|---|---|
| Parrotlet | A | 22.2 | 22.2 |
| Parrotlet | B | 1.4 | 1.4 |
| Parrotlet | C | 1.4 | 0.0 |
| Whisper large-v3 | A | 68.1 | 68.1 |
| Whisper large-v3 | B | 38.9 | 38.9 |
| Whisper large-v3 | C | 4.2 | 0.0 |
| IISc, untrained | A | 100.0 | 100.0 |
| IISc, untrained | B | 40.3 | 40.3 |
| IISc, untrained | C | 1.4 | 0.0 |
| IISc, fine-tuned (ours) | A | 100.0 | 100.0 |
| IISc, fine-tuned (ours) | B | 40.3 | 40.3 |
| IISc, fine-tuned (ours) | C | 5.6 | 0.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | A | 100.0 | 100.0 |
| IISc, fine-tuned + empty-transcript noise (ours) | B | 40.3 | 40.3 |
| IISc, fine-tuned + empty-transcript noise (ours) | C | 9.7 | 0.0 |
