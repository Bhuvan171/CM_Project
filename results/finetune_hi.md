# Fine-tuning on real conversations (hi)

Split fixed 2026-12-09 17:35:38: trained on 3.51 h (34 source recordings); held out 1.81 h (10 recordings), never trained on. Guard settings unchanged from the main run.

**Primary test (fixed before training): MET.** Held-out DiarBench, system B, fine-tuned minus untrained tcpWER: -27.8 points (-35.8 to -15.9).

Training: 1033 speaker turns, best epoch 4 of 5 chosen on the dev part. Dev WER by epoch: 40.8, 21.0, 19.6, 19.6, 19.4, 19.5.


## DiarBench held-out

| Recogniser | System | tcpWER % (95% interval) | Real words kept % | Confident wrong-owner % | Speaker-label cost | Marked unsure % | Clips with confident text % |
|---|---|---|---|---|---|---|---|
| Parrotlet | A | 45.0 (25.0–58.6) | 64.1 | 4.53 | 8.3 | 0.0 | 100.0 |
| Parrotlet | B | 42.5 (23.8–55.6) | 70.6 | 4.78 | 9.8 | 0.0 | 100.0 |
| Parrotlet | C | 41.6 (22.1–55.2) | 70.6 | 0.99 | 9.7 | 23.5 | 100.0 |
| Parrotlet | Ceiling | 33.7 (16.4–46.9) | 70.7 | 1.35 | 2.3 | 0.0 | 100.0 |
| Whisper large-v3 | A | 50.5 (32.8–63.8) | 58.9 | 4.11 | 8.6 | 0.0 | 100.0 |
| Whisper large-v3 | B | 52.8 (33.5–67.7) | 61.9 | 5.10 | 11.2 | 0.0 | 100.0 |
| Whisper large-v3 | C | 52.7 (33.4–67.6) | 61.9 | 1.18 | 11.2 | 25.1 | 100.0 |
| IISc, untrained | A | 71.5 (50.6–84.9) | 32.2 | 1.64 | 3.7 | 0.0 | 100.0 |
| IISc, untrained | B | 71.7 (39.2–95.7) | 49.8 | 4.11 | 12.1 | 0.0 | 100.0 |
| IISc, untrained | C | 71.4 (39.2–95.2) | 49.7 | 0.79 | 12.1 | 44.0 | 100.0 |
| IISc, untrained | Ceiling | 59.7 (38.9–75.3) | 50.7 | 1.61 | 6.0 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | A | 49.3 (30.3–62.1) | 60.6 | 4.78 | 9.3 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | B | 43.9 (22.4–59.9) | 75.8 | 5.60 | 11.8 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | C | 42.8 (22.0–58.0) | 75.6 | 0.90 | 11.6 | 27.1 | 100.0 |
| IISc, fine-tuned (ours) | Ceiling | 33.6 (17.7–46.3) | 76.1 | 1.37 | 2.3 | 0.0 | 100.0 |

| Comparison | Measure | Before → after | Change (95% interval) |
|---|---|---|---|
| iisc_hi_ft B - iisc_hi B | tcpwer | 71.7 → 43.9 | -27.8 (-35.8 to -15.9) |
| iisc_hi_ft B - iisc_hi B | real_words_pct | 49.8 → 75.8 | +26.1 (+17.2 to +31.7) |
| iisc_hi_ft C - iisc_hi C | tcpwer | 71.4 → 42.8 | -28.6 (-37.3 to -16.1) |
| iisc_hi_ft C - iisc_hi C | real_words_pct | 49.7 → 75.6 | +25.9 (+17.2 to +31.5) |
| iisc_hi_ft B - parrotlet B | tcpwer | 42.5 → 43.9 | +1.4 (-5.6 to +5.2) |
| iisc_hi_ft B - parrotlet B | real_words_pct | 70.6 → 75.8 | +5.2 (+0.0 to +8.8) |
| iisc_hi_ft C - parrotlet C | tcpwer | 41.6 → 42.8 | +1.2 (-3.7 to +3.6) |
| iisc_hi_ft C - parrotlet C | real_words_pct | 70.6 → 75.6 | +5.0 (+0.0 to +8.6) |
| iisc_hi_ft C - iisc_hi_ft B | tcpwer | 43.9 → 42.8 | -1.1 (-2.0 to -0.0) |
| iisc_hi_ft C - iisc_hi_ft B | real_words_pct | 75.8 → 75.6 | -0.2 (-0.3 to +0.0) |
| iisc_hi_ft B - iisc_hi_ft A | tcpwer | 49.3 → 43.9 | -5.4 (-12.5 to -0.8) |
| iisc_hi_ft B - iisc_hi_ft A | real_words_pct | 60.6 → 75.8 | +15.2 (+10.5 to +18.1) |

## ClinicMix test

| Recogniser | System | tcpWER % (95% interval) | Real words kept % | Confident wrong-owner % | Speaker-label cost | Marked unsure % | Clips with confident text % |
|---|---|---|---|---|---|---|---|
| Parrotlet | A | 87.9 (82.2–94.4) | 53.9 | 12.26 | 32.3 | 0.0 | 100.0 |
| Parrotlet | B | 79.0 (75.2–83.3) | 50.2 | 9.93 | 25.9 | 0.0 | 100.0 |
| Parrotlet | C | 76.9 (73.7–80.7) | 47.8 | 5.90 | 22.5 | 37.1 | 86.7 |
| Parrotlet | Ceiling | 54.2 (50.0–58.3) | 51.0 | 0.20 | 2.2 | 0.0 | 100.0 |
| Whisper large-v3 | A | 91.5 (88.4–95.0) | 32.5 | 7.18 | 20.8 | 0.0 | 100.0 |
| Whisper large-v3 | B | 92.0 (89.1–95.4) | 35.8 | 6.81 | 22.6 | 0.0 | 100.0 |
| Whisper large-v3 | C | 88.6 (85.8–91.7) | 34.5 | 4.07 | 19.7 | 37.8 | 87.8 |
| IISc, untrained | A | 102.8 (99.5–106.2) | 12.3 | 2.48 | 10.7 | 0.0 | 100.0 |
| IISc, untrained | B | 114.0 (106.9–121.6) | 29.9 | 6.10 | 21.0 | 0.0 | 100.0 |
| IISc, untrained | C | 98.7 (94.8–102.4) | 28.4 | 3.53 | 17.0 | 57.1 | 85.6 |
| IISc, untrained | Ceiling | 77.9 (73.5–82.6) | 29.4 | 0.33 | 4.2 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | A | 101.8 (97.4–107.0) | 31.6 | 6.64 | 22.0 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | B | 103.8 (98.0–110.3) | 43.2 | 8.93 | 26.9 | 0.0 | 100.0 |
| IISc, fine-tuned (ours) | C | 88.8 (85.4–92.6) | 40.9 | 4.91 | 21.9 | 43.3 | 87.8 |
| IISc, fine-tuned (ours) | Ceiling | 72.4 (67.2–77.5) | 44.9 | 0.33 | 2.0 | 0.0 | 100.0 |

| Comparison | Measure | Before → after | Change (95% interval) |
|---|---|---|---|
| iisc_hi_ft B - iisc_hi B | tcpwer | 114.0 → 103.8 | -10.2 (-16.2 to -4.5) |
| iisc_hi_ft B - iisc_hi B | real_words_pct | 29.9 → 43.2 | +13.3 (+11.4 to +15.0) |
| iisc_hi_ft C - iisc_hi C | tcpwer | 98.7 → 88.8 | -9.9 (-13.4 to -6.5) |
| iisc_hi_ft C - iisc_hi C | real_words_pct | 28.4 → 40.9 | +12.6 (+10.8 to +14.3) |
| iisc_hi_ft B - parrotlet B | tcpwer | 79.0 → 103.8 | +24.8 (+20.3 to +29.9) |
| iisc_hi_ft B - parrotlet B | real_words_pct | 50.2 → 43.2 | -7.0 (-8.4 to -5.5) |
| iisc_hi_ft C - parrotlet C | tcpwer | 76.9 → 88.8 | +11.9 (+10.4 to +13.5) |
| iisc_hi_ft C - parrotlet C | real_words_pct | 47.8 → 40.9 | -6.8 (-8.1 to -5.5) |
| iisc_hi_ft C - iisc_hi_ft B | tcpwer | 103.8 → 88.8 | -15.0 (-20.0 to -10.5) |
| iisc_hi_ft C - iisc_hi_ft B | real_words_pct | 43.2 → 40.9 | -2.3 (-2.8 to -1.7) |
| iisc_hi_ft B - iisc_hi_ft A | tcpwer | 101.8 → 103.8 | +2.0 (-2.3 to +6.7) |
| iisc_hi_ft B - iisc_hi_ft A | real_words_pct | 31.6 → 43.2 | +11.6 (+9.8 to +13.1) |

## No-speech test

| Recogniser | System | Clips with any text % | Clips with confident text % |
|---|---|---|---|
| Parrotlet | A | 21.8 | 21.8 |
| Parrotlet | B | 5.1 | 5.1 |
| Parrotlet | C | 0.0 | 0.0 |
| Whisper large-v3 | A | 96.2 | 96.2 |
| Whisper large-v3 | B | 38.5 | 38.5 |
| Whisper large-v3 | C | 6.4 | 0.0 |
| IISc, untrained | A | 100.0 | 100.0 |
| IISc, untrained | B | 38.5 | 38.5 |
| IISc, untrained | C | 7.7 | 0.0 |
| IISc, fine-tuned (ours) | A | 100.0 | 100.0 |
| IISc, fine-tuned (ours) | B | 38.5 | 38.5 |
| IISc, fine-tuned (ours) | C | 9.0 | 0.0 |
