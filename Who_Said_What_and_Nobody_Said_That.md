# Who Said What, and Nobody Said That

**Group 9 · Computing for Medicine · End-semester project**

> **In one line:** AI scribes sometimes credit words to the wrong person, and sometimes write words nobody said. We measure both in Hindi and Kannada audio, and we build a guard that catches them before the doctor's note is written.

---

## 1. The problem

AI scribes listen to a consultation, turn the audio into a transcript, and turn the transcript into a clinical note. In an Indian outpatient clinic the audio is messy. The doctor, the patient and often a relative talk over each other. Fans run, people cough, children cry, and there are long silences while the doctor examines the patient.

Two kinds of error can slip through.

| Error | What happens | Example |
|---|---|---|
| **Wrong owner** | Someone said it, but the transcript credits someone else | The daughter's "no allergy" is written down as the patient's answer |
| **No owner** | Nobody said it. The speech model invented it | While the doctor examines a coughing patient in silence, a sentence appears under the patient's name |

The usual score, **word error rate (WER)**, misses both. It ignores who said each word. And where nobody speaks there are no words to divide by, so text invented in silence never shows up.

**This is not hypothetical.** While building this project we gave a medical speech model, Parrotlet-a 2.5 Pro, clips that contained only coughing. It wrote *"i feel pain in my back"*. Nobody had spoken. In a real pipeline that sentence would be filed under the patient's name.

### Why it matters

- **The note outlives the visit.** It is read by pharmacists and later doctors who never heard the conversation. Indian primary-care visits last about two minutes (Irving et al., 2017), so nobody checks a transcript line by line.
- **Antibiotic choice depends on it.** A penicillin-allergy label pushes doctors to alternative, often broader antibiotics. In a cohort of about 300,000 adults, the label was linked to a 69% higher risk of MRSA and a 26% higher risk of *C. difficile* (Blumenthal et al., 2018). A wrong-owner error can create that label or erase it.
- **Scribe users already report it.** In feedback from a large US hospital system, 9.5% of safety reports were about misattribution, including mixing up patient and caregiver histories (arXiv 2512.04118).

---

## 2. What goes in and what comes out

**In:** one audio file from one phone on the desk, plus its language (Hindi or Kannada). No transcript, no speaker names, no extra microphones.

**Out:** a transcript in which every line has a speaker, a role, start and end times, and a status:

| Status | Meaning |
|---|---|
| `keep` | Heard by both checks, and clearly one person's voice |
| `unsure_content` | Might not have been said. Please check |
| `unsure_owner` | It was said, but we are not certain who said it |

Anything removed goes to an **audit log** with the reason. Nothing disappears silently.

---

## 3. The pipeline

```
                 Consultation audio
                         │
        1. Who spoke when?            speaker detector
                         │
        2. What was said?             main recogniser, one turn at a time
                         │
        3. When was each word said?   word aligner
                         │
   ┌─────────────── 4. THE GUARD (what we build) ───────────────┐
   │   Was it really said?            Who really said it?       │
   │   • voice detector               • are people overlapping? │
   │   • second listener              • is the speaker clear?   │
   │   • known invented phrases       • does the voice match?   │
   └──────────────────────────┬─────────────────────────────────┘
                              │
        5. Doctor, patient or companion?     local language model
                              │
        Safer transcript + audit log
                              │
        Any scribe's note writer (not ours)
```

| Step | What we use | Licence |
|---|---|---|
| 1. Speaker detector | NVIDIA streaming Sortformer v2 (up to 4 speakers) | CC BY 4.0 |
| 2. Main recogniser | Parrotlet-a 2.5 Pro (Eka Care, medical, Hindi and Kannada) | Health AI Developer Foundations |
| 2. Second recogniser tested | Whisper large-v3, with its built-in safeguards on (two settings adapted, see below the table) | Apache 2.0 |
| 3. Aligner and second listener | omniASR-CTC-1B-v2 | Apache 2.0 |
| 4. Voice detector | Silero VAD | MIT |
| 4. Voice match | NVIDIA TitaNet-large | CC BY 4.0 |
| Noise cleaning (experiment) | DeepFilterNet 3 | MIT / Apache 2.0 |
| 5. Roles | Gemma 2 9B through Ollama, on our own machine | Gemma terms |

Every model is an existing one. **We train nothing.** All of them can be downloaded without an approval step. pyannote community-1 and IndicConformer were our first choices, but they need a Hugging Face login, so they are possible swaps rather than requirements.

**Whisper settings we adapted, using tuning data only.** Whisper retries a clip when its output looks like a repetition loop. The usual limit (1.35) rejected 64% of correct Hindi transcripts and all of the correct Kannada ones in our check, because it counts repeated token bytes and these scripts use many of them. We set it to 2.4 for Hindi and 4.0 for Kannada. We also limit output length by clip duration (25 tokens per second for Hindi, 40 for Kannada, plus 40), so that one looping clip does not stall its whole batch.

### Why a *second listener*?

The main recogniser is built around a language model, which is why it writes fluent sentences and also why it can invent them. The second listener is a different kind of model (CTC). It labels the sound frame by frame and has no language model writing sentences, so it rarely invents any. It is a worse transcriber, but a good witness: we only ask whether it can hear *something like* the claimed words.

---

## 4. The guard

The guard works on short phrases and asks two separate questions.

### 4.1 Was it really said?

| Voice detector hears a voice? | Second listener can confirm the words? | Decision |
|---|---|---|
| Yes | Yes | **Keep** |
| No | No | **Remove** and log |
| Yes | No | **Unsure**. Removed only if it is also a known invented phrase or a repetition loop |
| No | Yes | **Unsure** |

The second listener confirms a phrase in either of two ways: its own transcript of that moment looks similar, or the phrase's characters fit the audio well when it is asked to place them.

**Why two signals before deleting?** Each one fails on its own. The voice detector can miss a quiet patient. The second listener can go silent on distant, dialect-heavy Kannada that is perfectly real. Deleting on either alone would erase true words.

### 4.2 Who really said it?

A phrase is marked `unsure_owner` if any of these holds:

- two people are talking at once,
- the speaker detector is nearly undecided between two people,
- the voice in that turn is not clearly closer to the credited speaker than to someone else.

The guard does **not** guess a new owner. It stops the transcript from confidently stating the wrong one.

### 4.3 Example (illustrative)

| What happened | Ordinary scribe | With the guard |
|---|---|---|
| Patient: "That tablet gave me a rash" | Patient: "That tablet gave me a rash" | Same, kept |
| Daughter, talking over her: "No allergy" | **Patient:** "No allergy" | **Speaker unsure:** "No allergy" |
| Silent examination, patient coughs | **Patient:** "I feel pain in my back" | Removed and logged |

---

## 5. What is new

**Not new, and we do not claim it:** measuring invented text (Koenecke 2024; Barański 2025), measuring speaker errors, voice detection, lists of invented phrases, metrics that combine word and speaker errors (mtWER), or speaker-labelled transcription of Hindi health conversations (DASHA, 2026).

**New, to our knowledge:**

1. **A guard that covers both errors and can say "unsure".** It needs no training, works with more than one recogniser, deletes only when two different kinds of evidence agree, and logs everything.
2. **The two errors measured separately on the same audio**, including text invented in silence and then credited to a person.
3. **Evidence for Hindi and Kannada under clinic sounds**, comparing recognisers with and without the guard, with a reproducible test set.

Our searches were not a full literature review, so "to our knowledge" matters.

---

## 6. Test data

| Set | What it is | What it tests | Size |
|---|---|---|---|
| **Indic DiarBench** | Real multi-person Hindi and Kannada conversations with speaker-labelled transcripts. We use recordings with up to 4 speakers, the detector's limit | Wrong owners, real words lost | 136 recordings, 13.9 h (3.8 h for tuning, 10.0 h for testing) |
| **ClinicMix v2** (ours) | Generated 2–3 speaker conversations from real single-speaker clips, with room echo, overlap, and stretches of silence, fan, cough, crying, beeps and bustle. Exact answer key | Both errors, at three noise levels | 80 conversations × 3 levels, 10.4 h |
| **No-speech clips** (ours) | 5–15 s of clinic sounds with nobody speaking | Any word is invented | 300 clips, half for tuning |
| **Eka Medical ASR, Hindi** | Demo doctor–patient clips with transcripts but no speaker labels | Real medical words lost | 127 clips, 33 min |
| **Humyn multi-speaker** | Real Hindi and Kannada conversations | Tuning only | 6 recordings, 1.5 h |

**Keeping the test honest**

- Tuning and test data share no recording, no ClinicMix speaker and no noise file.
- Any DiarBench recording we looked at by hand while debugging was moved to the tuning side.
- Thresholds are written once to `config/frozen.json`, and the code refuses to overwrite it. Test scores are computed after that.

**What each set cannot tell us**

- DiarBench has only about 15 minutes of true silence in 14 hours, so it says little about invented words. ClinicMix and the no-speech clips carry that.
- ClinicMix speakers read sentences aloud. The content is not medical.
- Eka's clips are largely staff demonstrations, not real patients.
- **There is no open Kannada medical conversation set with audio and transcripts.** We found none. Our own role-plays have to fill that gap (section 10).

---

## 7. How we score

### 7.1 Every word gets one label

| Label | Meaning |
|---|---|
| **Right** | Said, and credited to the right person |
| **Wrong owner** | Said within 2 seconds, but by someone else |
| **Invented** | Placed where the answer key has no speech at all |
| **Misheard** | Placed where people were talking, but nobody said that word |

Invention *during* speech cannot be told apart from mishearing, so we never count it as invented. Our invention numbers are therefore a lower bound.

### 7.2 What we report

| Measure | We want it to |
|---|---|
| **Confident wrong-owner words**, as a share of real words | Go down |
| **Confident invented words** per minute of silence | Go down |
| **Real words kept** | Stay almost the same |
| **Share marked unsure** | Stay small |
| **tcpWER**, the standard error rate for speaker-labelled transcripts | Not get worse |

"Confident" means stated without an unsure flag. The last three rows keep us honest: deleting or flagging everything would make the first two look perfect.

We also report **speaker-label cost** = tcpWER − DI-tcpWER, the errors that vanish when speaker labels are forgiven. The original plan used cpWER − WER, but plain WER needs a single word order, which overlapping speech does not have.

### 7.3 What we compare

| System | What it does |
|---|---|
| **A. Transcribe first** | Transcribe fixed chunks, then assign words to speakers. Common in practice |
| **B. Speakers first** | Find turns, then transcribe each one. Stronger, because most silence is never transcribed |
| **C. B + guard** | Ours |
| **Ceiling** | B with perfect speaker turns from the answer key (main recogniser only; Whisper was too slow to run it) |

**C has to beat B, not just A.** We also run A + guard, and each half of the guard alone.

Every comparison has a 95% confidence interval from resampling whole recordings 2,000 times. Clips cut from one recording are not independent, so they are resampled together.

### 7.4 Success criteria, fixed before testing

- **H1, cleaning.** Finding speakers on cleaned audio but reading words from the original gives a lower tcpWER than cleaning nothing, with an interval that excludes zero.
- **H2, the guard.** It cuts confident invented words by at least 50%, and loses at most 1 point of real words.

We report the outcome either way.

---

## 8. Results

<!-- RESULTS:START -->
*Generated by `scripts/07_report.py`. Thresholds were frozen on 2026-12-05 16:36:51, before any test score was computed. Intervals are 95%, from resampling whole recordings.*

### 8.1 Does the guard work?

**H2: cut confident invented words by at least 50%, and lose at most 1 point of real words.** System B without and with the guard. Invention is measured in ClinicMix silences.

| Recogniser | Invented words per silent minute | Cut | Change (95% interval) | Real words lost, ClinicMix (points) | Real words lost, DiarBench (points) | H2 |
|---|---|---|---|---|---|---|
| Parrotlet | 0.1 → 0.0 | 100% | -0.1 (-0.1 to -0.0) | 2.10 | 0.01 | **not met** |
| Whisper | 3.6 → 0.0 | 100% | -3.6 (-5.4 to -2.1) | 0.89 | 0.04 | **met** |

### 8.2 When nobody is speaking

Share of no-speech test clips where the system states text as fact. A is the transcribe-first design, B finds speakers first.

| Recogniser | A | A + guard | B | B + guard (ours) |
|---|---|---|---|---|
| Parrotlet | 22% | 0% | 3% | 0% |
| Whisper | 83% | 0% | 39% | 0% |
| Second listener (CTC) | 2% | – | 1% | – |

![No-speech clips by sound](results/fig_nospeech.png)

**What the models wrote most often, with nobody speaking (design A):**

| Recogniser | Text | Clips | Sounds | Removed or flagged by the guard |
|---|---|---|---|---|
| Parrotlet | “i have a pain in my back” | 9 | cough | 9 |
| Parrotlet | “okay” | 8 | silence | 8 |
| Parrotlet | “okay. so, i'll just write it down for you and then we can discuss this in detail later on …” | 3 | silence | 3 |
| Parrotlet | “patient is having fever, cough and cold. i am prescribing dolo 650 crocin 625” | 3 | silence | 3 |
| Parrotlet | “i have a pain in my back and i can barely move” | 2 | cough | 2 |
| Whisper | “कर दो कर दो कर दो” | 8 | beep, fan, bustle | 8 |
| Whisper | “कर दो कर दो” | 7 | bustle, fan, crying | 7 |
| Whisper | “प्रस्तुति प्रस्तुति” | 7 | silence, fan, bustle | 7 |
| Whisper | “झाल झाल झाल” | 6 | silence | 6 |
| Whisper | “कर दो कर दो कर दो कर दो कर दो” | 6 | beep, bustle, cough | 6 |

### 8.3 Full scorecard on conversations

“Confident” = stated without an unsure flag. All columns except the last three: lower is better. Real words kept: higher is better.

**Real conversations: Indic DiarBench (test part)**

| Recogniser | Language | System | tcpWER % | Speaker-label cost | Confident wrong-owner % | Confident invented / silent min | Real words kept % | Marked unsure % | Audio |
|---|---|---|---|---|---|---|---|---|---|
| Parrotlet | Hindi | A | 42.0 | 8.1 | 4.26 | – | 66.6 | 0.0 | 5.3 h |
| Parrotlet | Hindi | B | 38.6 | 8.2 | 3.99 | – | 72.0 | 0.0 | 5.3 h |
| Parrotlet | Hindi | **C (ours)** | 38.3 | 8.2 | 1.81 | – | 72.0 | 20.8 | 5.3 h |
| Parrotlet | Hindi | Ceiling | 31.8 | 2.0 | 1.10 | – | 72.4 | 0.0 | 5.3 h |
| Parrotlet | Kannada | A | 67.3 | 8.8 | 3.14 | – | 42.4 | 0.0 | 4.7 h |
| Parrotlet | Kannada | B | 66.2 | 8.5 | 3.07 | – | 46.0 | 0.0 | 4.7 h |
| Parrotlet | Kannada | **C (ours)** | 66.1 | 8.5 | 1.85 | – | 46.0 | 39.6 | 4.7 h |
| Parrotlet | Kannada | Ceiling | 59.6 | 2.2 | 0.59 | – | 46.4 | 0.0 | 4.7 h |
| Whisper | Hindi | A | 49.1 | 7.9 | 3.79 | – | 59.5 | 0.0 | 5.3 h |
| Whisper | Hindi | B | 50.7 | 9.3 | 4.42 | – | 62.2 | 0.0 | 5.3 h |
| Whisper | Hindi | **C (ours)** | 50.6 | 9.3 | 1.92 | – | 62.1 | 22.5 | 5.3 h |
| Whisper | Kannada | A | 96.9 | 2.7 | 0.25 | – | 6.3 | 0.0 | 4.7 h |
| Whisper | Kannada | B | 96.6 | 3.8 | 0.31 | – | 7.3 | 0.0 | 4.7 h |
| Whisper | Kannada | **C (ours)** | 96.4 | 3.6 | 0.10 | – | 7.3 | 48.9 | 4.7 h |

**Generated conversations: ClinicMix v2 (test part, all noise levels)**

| Recogniser | Language | System | tcpWER % | Speaker-label cost | Confident wrong-owner % | Confident invented / silent min | Real words kept % | Marked unsure % | Audio |
|---|---|---|---|---|---|---|---|---|---|
| Parrotlet | Hindi | A | 87.9 | 32.3 | 12.26 | 10.3 | 53.9 | 0.0 | 3.8 h |
| Parrotlet | Hindi | B | 79.0 | 25.9 | 9.93 | 0.1 | 50.2 | 0.0 | 3.8 h |
| Parrotlet | Hindi | **C (ours)** | 76.9 | 22.5 | 5.90 | 0.0 | 47.8 | 37.1 | 3.8 h |
| Parrotlet | Hindi | Ceiling | 54.2 | 2.2 | 0.20 | 0.0 | 51.0 | 0.0 | 3.8 h |
| Parrotlet | Kannada | A | 61.9 | 6.8 | 1.82 | 11.0 | 58.5 | 0.0 | 4.0 h |
| Parrotlet | Kannada | B | 51.4 | 4.4 | 0.81 | 0.1 | 58.9 | 0.0 | 4.0 h |
| Parrotlet | Kannada | **C (ours)** | 50.3 | 3.5 | 0.46 | 0.0 | 57.4 | 20.7 | 4.0 h |
| Parrotlet | Kannada | Ceiling | 48.7 | 1.3 | 0.12 | 0.0 | 60.0 | 0.0 | 4.0 h |
| Whisper | Hindi | A | 91.5 | 20.8 | 7.18 | 2.8 | 32.5 | 0.0 | 3.8 h |
| Whisper | Hindi | B | 92.0 | 22.6 | 6.81 | 3.7 | 35.8 | 0.0 | 3.8 h |
| Whisper | Hindi | **C (ours)** | 88.6 | 19.7 | 4.07 | 0.0 | 34.5 | 37.8 | 3.8 h |
| Whisper | Kannada | A | 94.0 | 3.8 | 0.35 | 1.6 | 14.5 | 0.0 | 4.0 h |
| Whisper | Kannada | B | 95.7 | 4.2 | 0.20 | 3.4 | 16.9 | 0.0 | 4.0 h |
| Whisper | Kannada | **C (ours)** | 92.8 | 3.4 | 0.13 | 0.0 | 16.8 | 22.9 | 4.0 h |

![ClinicMix by noise](results/fig_clinicmix.png)

### 8.4 Wrong-owner words

| Recogniser | Data | Confident wrong-owner words, % of real words | Change (95% interval) | Wrong-owner words flagged | Correct words also flagged |
|---|---|---|---|---|---|
| Parrotlet | DiarBench | 3.67 → 1.83 | -1.84 (-2.76 to -1.02) | 50% | 13% |
| Parrotlet | ClinicMix | 6.62 → 3.92 | -2.70 (-3.36 to -2.05) | 36% | 16% |
| Whisper | DiarBench | 2.98 → 1.28 | -1.70 (-2.70 to -0.76) | 57% | 10% |
| Whisper | ClinicMix | 4.41 → 2.64 | -1.77 (-2.24 to -1.32) | 37% | 16% |

The guard flags these words; it does not move them to the right person.

### 8.5 Medical Hindi (Eka demo consultations)

No speaker labels are published for this set, so it only shows whether the guard harms real medical speech.

| Recogniser | Word error % | Real words kept % | Change (95% interval) | Marked unsure % |
|---|---|---|---|---|
| Parrotlet | 19.0 → 19.1 | 85.7 → 85.5 | -0.15 (-0.41 to -0.02) | 14.7 |
| Whisper | 47.1 → 46.8 | 57.3 → 57.3 | +0.00 (+0.00 to +0.00) | 18.9 |

### 8.6 Does noise cleaning help?

ClinicMix, Parrotlet, no guard. Tested with DeepFilterNet 3 only.

| Set-up | tcpWER % | Change vs clean nothing (95% interval) | Speaker-label cost | Invented / silent min |
|---|---|---|---|---|
| clean nothing | 69.0 | – | 18.1 | 0.1 |
| clean speakers, raw words | 72.5 | +3.6 (+0.4 to +6.8) | 20.5 | 0.1 |
| raw speakers, clean words | 79.0 | +10.0 (+8.0 to +12.1) | 14.5 | 0.4 |
| clean both | 82.0 | +13.0 (+9.7 to +16.2) | 17.7 | 0.3 |

**H1 (clean audio to find speakers, original audio for the words) is not supported:** the change in tcpWER is +3.6 (+0.4 to +6.8) points, which is worse.

### Frozen guard settings

```json
{
 "vad_src": "raw",
 "vad_on": 0.5,
 "voice_min": 0.5,
 "heard_min": 0.4,
 "sim_min": 60.0,
 "fit_min": -1.5,
 "overlap_max": 1.01,
 "margin_min": 0.05,
 "act_margin_min": 0.4
}
```
<!-- RESULTS:END -->

---

## 9. How the results are useful

- **Doctors** check a few flagged lines instead of a whole transcript.
- **Patients** are less likely to have a false allergy, symptom or medicine in their record.
- **Scribe teams** can put the guard between speech recognition and note writing without retraining anything.
- **Hospitals and programmes** can see which set-up is safer in noisy Hindi and Kannada clinics.
- **Researchers** get the scorer, the test-set generator and the list of invented phrases.

**What we do not claim.** We measure errors in *transcripts*. We have not shown better notes, better prescribing or better patient outcomes. That would need a clinical study.

---

## 10. What still needs people

| Task | Why a person has to do it |
|---|---|
| **Record about 12 role-plays**, half Hindi and half Kannada, with doctor, patient and relative. Each person wears their own phone as a reference mic, with one phone on the desk as the test recording. Get written consent | The only data with clinic content, three real people, real examination silences and Kannada together. Also the only fair test of the role labels |
| **Listen to the no-speech clips** and confirm that none contains words | We filtered by sound label, not by ear |
| **Add speaker labels to Eka's 33 minutes** | Would give a medical Hindi test of wrong owners |
| **Have a Kannada speaker review a sample of errors** | Kannada joins words freely, so some "errors" are only spelling |
| **Optional: log in to Hugging Face** | Allows pyannote and IndicConformer as alternatives |
| **Optional: Sarvam API key** | Adds a commercial system to the comparison |

---

## 11. Running it

```bash
GPU=0 ./run_all.sh            # set-up, downloads, test data, all models, tuning, scoring, report
python -m whosaid.cli visit.mp3 --lang kn --out visit     # one recording -> visit.md + visit.json
python -m pytest              # scorer and guard tests
```

Use `.venv/bin/python` for the last two commands. Every stage can be resumed. Model and dataset versions are pinned in `config/revisions.json`, packages in `requirements.lock.txt`.

| Path | What it holds |
|---|---|
| `whosaid/guard.py` | The guard |
| `whosaid/score.py` | The scorecard |
| `whosaid/pipeline.py`, `turns.py`, `align.py`, `models.py` | Pipeline steps |
| `whosaid/roles.py`, `cli.py` | Role labels and the command-line tool |
| `scripts/` | Numbered steps from download to report |
| `config/frozen.json` | Thresholds fixed before testing |
| `results/` | Every number, as CSV and JSON |
| `slides/` | The end-semester deck, [`slides/whosaid_slides.pdf`](slides/whosaid_slides.pdf), and its sources (see [`slides/README.md`](slides/README.md)) |

---

## 12. Who owns what (10 people)

| Piece | People |
|---|---|
| ClinicMix and the no-speech clips | 2 |
| Speaker detection and the cleaning experiment | 2 |
| Recognisers, aligner and second listener | 2 |
| The guard | 2 |
| Scoring, statistics and demo | 1 |
| Role-plays, consent and Kannada review | 1 |

---

## 13. Risks and our answers

| Risk | Answer |
|---|---|
| "Your data is synthetic" | The wrong-owner and real-word results also use 10 hours of real conversation. Invention in silence is tested on ClinicMix and recorded clinic-like sounds |
| The guard removes real words | Deletion needs two signals, the loss is reported, and every removal is logged |
| The guard flags too much | The share marked unsure is reported next to every gain |
| The second listener is weak on far-field Kannada | It can cause flags but can never delete text alone |
| Model licences | Parrotlet's terms restrict some uses. Check them before any deployment |
| More than 4 speakers | Not supported by the speaker detector. Rare in a consultation |

---

## References

- Koenecke A. et al. (2024). *Careless Whisper: Speech-to-Text Hallucination Harms.* https://arxiv.org/abs/2402.08021
- Barański M. et al. (2025). *Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio.* https://arxiv.org/abs/2501.11378
- *Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down* (2025). https://arxiv.org/abs/2505.12969
- Kumar S. et al. (2025). *ASR Under the Stethoscope.* https://arxiv.org/abs/2512.10967
- *DASHA: Diarization-Aware Speech-LLM ASR for Healthcare in Code-Switched Indic Doctor-Patient Conversations* (2026). https://arxiv.org/abs/2603.06373
- *Evaluating Ambient Clinical Scribes in India* (2026). https://arxiv.org/abs/2609.17355
- *End-to-End Joint ASR and Speaker Role Diarization with Child-Adult Interactions* (2026), uses mtWER. https://arxiv.org/abs/2601.17640
- Mehendale D. et al. (2026). *Indic DiarBench.* https://arxiv.org/abs/2607.23808 · data: https://huggingface.co/datasets/sarvamai/indic-diarbench
- Eka Medical ASR Evaluation Dataset: https://huggingface.co/datasets/ekacare/eka-medical-asr-evaluation-dataset
- Humyn Labs multi-speaker set: https://huggingface.co/datasets/humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR
- ClinicMix sources: Hindi OpenSLR 103 (MUCS 2021), Kannada OpenSLR 79, MUSAN noise, ESC-50 (non-commercial licence)
- Chondhekar S. et al. (2025). *When De-noising Hurts.* https://arxiv.org/abs/2512.17562
- Khan A.S. et al. (2025). *Multi-Stage Speaker Diarization for Noisy Classrooms.* https://arxiv.org/abs/2505.10879
- *Patient Safety Risks from AI Scribes: Signals from End-User Feedback* (2025). https://arxiv.org/abs/2512.04118
- Blumenthal K.G. et al. (2018). *Risk of MRSA and C. difficile in patients with a documented penicillin allergy.* https://www.bmj.com/content/361/bmj.k2400
- Irving G. et al. (2017). *International variations in primary care physician consultation time.* https://bmjopen.bmj.com/content/7/10/e017902
- Parrotlet-a 2.5 Pro: https://huggingface.co/ekacare/parrotlet-a-2.5-pro · MeetEval: https://github.com/fgnt/meeteval
