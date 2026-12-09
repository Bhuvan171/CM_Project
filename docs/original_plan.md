# Who Said What, and Nobody Said That

**Group 9 · Computing for Medicine · End-semester project plan**

> **In one line:** Every word in a clinic transcript should belong to a real person who said it. We measure the two ways this breaks (words credited to the wrong person, and words nobody said), and we build a guard that removes both before the doctor's note is written.

---

## 1. Problem statement

AI scribes listen to a consultation, turn the audio into a transcript, and turn the transcript into a clinical note. In an Indian outpatient department (OPD), that audio is messy. The doctor, the patient and often a relative talk over each other. Fans run overhead, people cough in the queue, children cry, and there are long silences while the doctor examines the patient.

Every word in the transcript should land in one of three places:

| Word type | What it means | Example |
|---|---|---|
| **Right owner** | Someone said it, and the transcript credits the right person | Correct |
| **Wrong owner** | Someone said it, but the transcript credits someone else | The daughter's "no allergy" is written down as the patient's answer |
| **No owner** | Nobody said it. The speech model invented it | During a silent examination with a fan running, a sentence appears under the patient's name |

The standard score for speech systems, **word error rate (WER)**, misses the first problem and hides the second:

- **Wrong owner:** WER ignores who said each word. A transcript with every word right but under the wrong person gets a perfect score.
- **No owner:** when nobody is speaking, the correct transcript is empty. WER can't be calculated there, so text invented in silence never shows up in the usual reports.

**Our problem statement:**
In noisy Indian clinic audio with several speakers, how often do today's speech systems credit words to the wrong person or invent words nobody said? Can a simple guard, placed before the note is written, remove most of those errors without losing real words?

### Why we changed the plan after the mid-semester presentation

At mid-semester we proposed measuring wrong-speaker errors on synthetic conversations and testing where noise cleaning belongs in the pipeline. Three things pushed us further.

1. **The same noise causes a second failure.** The fans, coughs and silences that confuse speaker detection also make speech models invent text. An audit of Whisper found that about 1% of transcriptions contained whole invented phrases, and 38% of those were harmful (Koenecke et al., 2024). Sounds with no speech in them are enough to trigger it (Barański et al., 2025). In real Indian clinical interviews, Sarvam's insertion errors (words added that weren't said) were around 37% in English and 39% in Hindi, which the authors attribute to invented text (Kumar et al., 2025).
2. **The two errors combine into something worse.** Once a word is invented, the pipeline still credits it to whichever speaker it picked. So the transcript says *the patient* said something that nobody said. Measuring only wrong owners would miss the most dangerous case.
3. **We had to build, not just measure.** The mid-semester plan was mostly measurement. We now also ship a guard that any scribe can plug in.

**What stays from mid-semester:** the ClinicMix generator, the slide-4 hypothesis ("clean audio to find the speaker, raw audio to read the words"), cpWER next to plain WER, and the baselines and ceiling.

**What's new:** stretches with no speech inside every test conversation, the guard, two more recognisers (Sarvam and Parrotlet), a single "ownership" scorecard, and a check on real Indian conversations.

**What's cut:** the two channel "cheat checks" (the real-audio check replaces them) and most role-plays (we keep 3–5 for the demo).

---

## 2. The use case

### The scene

It's a weekday morning in a district hospital OPD in Karnataka. The doctor has a scribe running on a phone on the desk. An elderly woman comes in with her daughter. The consultation lasts about two minutes. A fan is running, the queue is noisy, and a child is crying outside.

**What goes wrong: wrong owner**
> **Doctor:** Any allergy to medicines?
> **Patient (quietly):** That penicillin tablet gave me a rash last time.
> **Daughter (talking over her):** No, no allergy.
>
> **Scribe note:** *Patient denies drug allergy.*

**What goes wrong: no owner**
> The doctor listens to the chest for 15 seconds. Nobody speaks, but the fan hums and someone coughs in the queue.
> The speech model writes a short phrase anyway, and the pipeline files it under "Patient."
> The note now contains a statement no one made.

### Why nobody catches it

- Indian primary-care consultations average about **two minutes** (Irving et al., 2017, as reported). The doctor has no time to check a transcript line by line.
- The note is read later by people who never heard the conversation: the pharmacist, the next doctor, and the programme's records.

### Why it matters for antibiotics (AMR)

Antibiotic decisions depend on the history in the note: allergies, antibiotics already taken, symptoms and how long they've lasted. Both errors corrupt exactly that history.

- **Allergy labels shape antibiotic choice.** About 10% of people report a penicillin allergy, but 90–95% of them aren't truly allergic (CMAJ, 2019). A penicillin-allergy label pushes doctors to alternative, often broader antibiotics. In a cohort of about 300,000 adults, the label was linked to a 69% higher risk of MRSA and a 26% higher risk of *C. difficile*, mostly because of those alternative drugs (Blumenthal et al., BMJ 2018). A wrong-owner error can create a false allergy label or erase a real one.
- **An invented symptom or medicine** can push the doctor toward an antibiotic the patient doesn't need.
- **Scribe users already report this.** In AI-scribe safety feedback at a large US hospital system, 9.5% of reports were about misattribution, including mixing up the patient's and caregiver's histories (arXiv 2512.04118). Even in the US, a relative is in the room in roughly 4 in 10 routine visits (Wolff & Roter, 2011).

### Who uses what we build

- **Any scribe pipeline.** That includes the Karnataka AMR deployment and the dozen scribe teams in our class. Our guard sits between speech recognition and note writing.
  - **Input:** consultation audio.
  - **Output:** a transcript where every line has an owner, invented text is removed, and doubtful lines are flagged "unsure."
- **The doctor** gets a cleaner note, plus a few visible "unsure" flags instead of silent errors.
- **The programme team** gets a scorecard showing which speech system and which set-up to deploy in noisy OPDs.

### Why now

Scribes are moving into Indian clinics in Kannada and Hindi, in exactly these noisy conditions. We found no published measurement of how often they invent words or credit words to the wrong person in that setting. Someone needs to measure it and fix it before the notes reach patients' records.

---

## 3. What's new and why we chose this

### What already exists

- **Invented words (hallucination):**
  - An English audit of Whisper found that about 1% of transcriptions contained invented phrases, and 38% of those were harmful (Koenecke et al., 2024).
  - An English study showed that sounds with no speech trigger invented text, and filtered out commonly invented phrases afterwards (Barański et al., 2025).
  - A Hindi study tested invented text with generic recorded noise (arXiv 2511.14219).
  - Fixes so far mostly retrain the model (e.g. Calm-Whisper, 2025).
- **Speaker attribution in Indian languages:** Indic DiarBench (2026) measures cpWER on real Indian conversations in 22 languages. Sarvam's pipeline had the lowest overall error, but its Kannada cpWER was still around 51%. These are not clinical conversations, and the benchmark doesn't separate out invented words.
- **Clinical speech recognition in India:** an audit of real Kannada, Hindi and English clinical interviews found Kannada hardest, patients transcribed worse than doctors, and high insertion rates for Sarvam (Kumar et al., 2025). It measured overall error, not errors under specific clinic sounds, and not speaker attribution.
- **Noise cleaning:**
  - Cleaning made medical speech recognition worse in 40 of 40 set-ups (Chondhekar et al., 2025).
  - Cleaning helped speaker detection in noisy classrooms (Khan et al., 2025).

### What is new in our project

1. **One scorecard for both errors.** Each word is counted as right owner, wrong owner or no owner. As far as we could find, no published work measures both on the same audio.
2. **Invented words under clinic sounds, in Kannada and Hindi, across four recognisers** that are used or recommended for Indian clinical speech: Whisper, IndicConformer, Sarvam and Parrotlet. We found no published study of this.
3. **The "clean for who, raw for what" rule, tested on both errors at once.** Two 2025 papers point in opposite directions on noise cleaning. We test whether cleaning belongs on the speaker-detection side only.
4. **A guard that needs no training.** It works in front of any recogniser, needs no retraining, and runs on free Colab.
5. **An open test set with an exact answer key.** It records who said each word, and which stretches must produce no text at all.

### Why we chose this

- **The harm is documented, but the measurement in our setting is missing.** That is a real gap, not a crowded one.
- **The direction of the results is close to guaranteed.** When no one is speaking, the correct transcript is empty, so any word produced is an invented word. The answer key costs nothing and leaves no room for argument.
- **It continues our mid-semester work.** The generator, the hypothesis and the scoring all carry over.
- **It complements the other teams rather than competing with them.** Twelve teams are building scribes. We build the layer that makes any of them safer.
- **It hits all four grading criteria:**
  - *Working and reproducible:* one command reruns everything.
  - *Real-world readiness:* a drop-in guard, plus a recommendation on which set-up to deploy.
  - *Fairness of speech models:* every result is reported separately for Kannada and Hindi.
  - *Privacy and safety:* no patient data is used, invented clinical statements are removed, and every removal is logged for audit.

---

## 4. The pipeline

### 4.1 Test data

**A. ClinicMix v2 (synthetic, with an exact answer key)**
- **Speech:** clips from Kathbath (Kannada and Hindi, CC0 licence), 2–3 speakers per conversation.
- **Timeline:** turns with natural gaps and some overlap. Each conversation also gets 3–5 stretches with no speech (5–15 seconds each): examination silence, a fan, a cough, crying, an equipment beep.
- **Background noise:** MUSAN noise (CC BY 4.0) at three levels, from quiet to loud.
- **Answer key:** who said each word and when, and which stretches must produce no text.
- **Size:** about 60 conversations (30 Kannada, 30 Hindi), each 2–3 minutes long, rendered at all three noise levels.

**B. No-speech clip set**
- About 300 clips of 5–15 seconds across six sound types, taken from MUSAN, CC0 clips from Freesound, and our own phone recordings. Each clip's licence is logged.
- The set is split in half. One half builds the list of phrases models tend to invent. The other half tests that list, so the guard is never tested on the clips used to build it.

**C. Real-audio check**
- Indic DiarBench Kannada (about 8.5 hours) and Hindi (about 10.7 hours), under a CC BY 4.0 licence. These are real conversations, with transcripts that credit each line to a speaker, carry timestamps and mark non-speech. They let us confirm that our findings hold beyond synthetic audio.

**D. Demo recordings**
- 3–5 role-played consultations recorded by volunteers on a phone in a noisy room, with consent.

### 4.2 Off-the-shelf components

| Job | Tool |
|---|---|
| Who is speaking, and when | pyannote community-1 |
| Noise cleaning | DeepFilterNet |
| Speech recognition | Whisper large-v3 · IndicConformer (CTC decoding) · Sarvam Saaras (API) · Parrotlet (Eka Care's medical recogniser) |
| Scoring | MeetEval (cpWER, WER, DER, plus a viewer that shows each error on screen) |

*CTC in one line:* the model's output is tied to the audio frame by frame, and it doesn't run a language model that writes fluent sentences. We expect it to have much less room to invent text, and we will measure that.

### 4.3 The run

1. **Clean a copy:** DeepFilterNet makes a noise-cleaned copy of the audio.
2. **Decide whether anyone is speaking, and who:** pyannote runs on either the raw or the cleaned copy.
3. **Decide what was said:** each recogniser runs on each speaker segment, from either the raw or the cleaned copy.

That gives a 2 × 2 grid (raw or cleaned audio for speaker detection, crossed with raw or cleaned for the words), run for each of the four recognisers.

### 4.4 The guard (what we build)

The guard sits after speech recognition and before note writing. It does four things:

- **G1. Speech gate.** A speech detector run on the *cleaned* audio decides which stretches contain a voice. Any text produced in a stretch with no voice is removed.
- **G2. Cross-check.** If Whisper, Sarvam or Parrotlet writes several words where IndicConformer finds almost nothing, the text is flagged.
- **G3. Known invented phrases.** We remove phrases these models are known to invent in Kannada, Hindi and English. We build the list by running each model on the first half of the no-speech clip set.
- **G4. Overlap flag.** Where two people speak at once, the line is marked "unsure" rather than guessed.

**Output:** a JSON transcript in which every line has an owner (speaker label, start and end time, text) plus any flags. It also includes an **audit log** of everything removed. Nothing disappears silently, so a reviewer can always see what the guard took out.

### 4.5 Scoring: the ownership scorecard

For every recogniser, set-up and language, we report three numbers.

| Measure | What it tells us | How we compute it |
|---|---|---|
| **Wrong-owner cost** | Real words credited to the wrong person | cpWER minus plain WER |
| **No-owner rate** | Invented words | Share of no-speech stretches with any output, invented words per minute of no-speech, and extra words inserted into real speech |
| **Real-word accuracy** | Whether the guard deletes real words | Plain WER, which must not get worse |

*cpWER in one line:* it joins all the words credited to each speaker, tries every way of matching our speakers to the true speakers, and counts errors under the best match. A correct word under the wrong person counts as an error.

We also report how accurately speakers are detected (DER). Every comparison comes with a **95% confidence interval**, computed by resampling the conversations thousands of times.

### 4.6 Hypotheses and what we expect

**H1: clean for who, raw for what.**
Of the four set-ups, using cleaned audio to decide who is speaking and raw audio to read the words gives the **lowest wrong-owner cost and the lowest no-owner rate** at high noise. It counts as supported if it beats both "clean everything" and "clean nothing," with a 95% interval that excludes zero.

**H2: the guard works.**
On held-out no-speech clips, the guard cuts no-owner words by at least a preset share for every recogniser that invents text. On real speech, it raises plain WER by no more than a preset amount. We fix both numbers after the pilot.

**Commitment:** the rules, noise levels and thresholds are committed to the repository before the test half of the data is opened. Whatever the outcome, we report it.

**What we expect to find:**
- The recognisers that write fluent text (Whisper, and we expect Parrotlet and Sarvam too) will produce words on a large share of no-speech clips. IndicConformer will produce far fewer.
- Wrong-owner cost will be large, and higher in Kannada than in Hindi.
- Cleaning everything will not stop invented text and will hurt word accuracy. Cleaning only for the speech gate and speaker detection will help on both errors.
- The guard will remove most invented text with almost no loss of real words.

---

## 5. Deliverables

1. **ClinicMix v2:** an open generator for noisy, multi-speaker Kannada and Hindi test conversations, with an exact answer key. We release the mixes along with the seeds used to make them.
2. **The guard:** an installable Python module and command-line tool. Audio goes in; a transcript with an owner on every line, flags and an audit log comes out. It works in front of any recogniser.
3. **The ownership scorecard:** results for four recognisers × three noise levels × two languages, the 2 × 2 noise-cleaning result, and a breakdown by type of sound (fan, cough, crying, silence, beep).
4. **The invented-phrase list:** an open list of the Kannada, Hindi and English phrases these models invent in clinic sounds.
5. **The real-audio check:** the same scorecard on Indic DiarBench Kannada and Hindi.
6. **Demo app:** a three-column view of one clip (truth, baseline, guarded). Wrong-owner words are red and no-owner words are orange. Toggles switch the guard and the noise cleaning on and off.
7. **Reproducibility:** pinned package versions, fixed random seeds, a Colab notebook, and one command that regenerates every number.
8. **Write-up:** a short report in paper format and the end-semester slides.

**The headline result we are aiming for:**
> "Under clinic sounds, today's speech systems credit X% of words to the wrong person and invent words in Y% of silent stretches. Our guard cuts invented words by Z% without losing real speech, and the 'clean for who, raw for what' set-up reduces both errors."

---

## 6. Build order (about two weeks)

| When | What |
|---|---|
| Days 1–2 | Request Kathbath access. Generator makes 10 conversations with answer keys. MeetEval scores a perfect transcript at 0%. |
| Day 3 | **Checkpoint:** Whisper and IndicConformer on the 10 conversations plus 50 no-speech clips. First scorecard. |
| Days 4–5 | Scale to 60 conversations and 3 noise levels. Add Sarvam and Parrotlet. |
| Days 6–7 | Run the 2 × 2. Build the invented-phrase list from the first half of the no-speech set. |
| Days 8–9 | Build the guard (G1–G4). Commit the thresholds. Run once on the held-out half. |
| Day 10 | Real-audio check on Indic DiarBench. |
| Days 11–12 | Demo recordings, demo app, one-command rerun tested on a fresh machine. |
| Days 13–14 | Report, slides, rehearsal. |

---

## 7. Who owns what (10 people)

| Piece | People |
|---|---|
| ClinicMix v2 generator | 2 |
| No-speech clip set and invented-phrase list | 1 |
| Speaker detection and the 2 × 2 runs | 2 |
| Running the four recognisers | 2 |
| The guard (G1–G4) | 2 |
| Scoring, statistics and the demo app | 1 |

Every person owns one technical piece and presents it.

---

## 8. Risks and our answers

| Risk | Answer |
|---|---|
| IndicConformer barely invents anything | That is a result: it means cross-checking against it works, and it tells deployers which kind of model to choose. |
| "Your data is synthetic" | The real-audio check on Indic DiarBench and the role-play clips back up the synthetic results. |
| Sarvam or Parrotlet access, cost or terms | The core results run on Whisper and IndicConformer, which are open. The other two are added if access allows, and we check each one's terms before release. |
| Kannada recognition is weak overall | We report wrong-owner and no-owner errors separately from word accuracy, so poor recognition can't hide either finding. |
| The guard removes real words | Plain WER is a hard limit in H2, and every removal is logged so we can inspect it. |

---

## References

- Koenecke A. et al. (2024). *Careless Whisper: Speech-to-Text Hallucination Harms.* ACM FAccT. https://arxiv.org/abs/2402.08021
- Barański M. et al. (2025). *Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio.* ICASSP. https://arxiv.org/abs/2501.11378
- Kumar S. et al. (2025). *ASR Under the Stethoscope: Evaluating Biases in Clinical Speech Recognition across Indian Languages.* https://arxiv.org/abs/2512.10967
- *Listen Like a Teacher: Mitigating Whisper Hallucinations using Adaptive Layer Attention and Knowledge Distillation* (2025). https://arxiv.org/abs/2511.14219
- *Calm-Whisper: Reduce Whisper Hallucination On Non-Speech By Calming Crazy Heads Down* (2025). https://arxiv.org/abs/2505.12969
- Mehendale D. et al. (2026). *Indic DiarBench: A Multilingual Joint Diarization and ASR Benchmark for Indian Languages.* https://arxiv.org/abs/2607.23808 · Data: https://huggingface.co/datasets/sarvamai/indic-diarbench
- Chondhekar S. et al. (2025). *When De-noising Hurts: A Systematic Study of Speech Enhancement Effects on Modern Medical ASR Systems.* https://arxiv.org/abs/2512.17562
- Khan A.S. et al. (2025). *Multi-Stage Speaker Diarization for Noisy Classrooms.* https://arxiv.org/abs/2505.10879
- Wolff J.L., Roter D.L. (2011). *Family presence in routine medical visits: a meta-analytical review.* Social Science & Medicine. https://pmc.ncbi.nlm.nih.gov/articles/PMC3070824
- *Patient safety issues raised in AI scribe user feedback* (2025). https://arxiv.org/abs/2512.04118
- Blumenthal K.G. et al. (2018). *Risk of MRSA and C. difficile in patients with a documented penicillin allergy.* BMJ 361:k2400. https://www.bmj.com/content/361/bmj.k2400
- *Penicillin allergy is commonly reported, but 9 out of 10 times, penicillin will be tolerated* (2019). CMAJ 191(8):E231. https://www.cmaj.ca/content/191/8/e231
- Irving G. et al. (2017). *International variations in primary care physician consultation time: a systematic review of 67 countries.* BMJ Open 7:e017902. https://bmjopen.bmj.com/content/7/10/e017902
- pyannote community-1: https://huggingface.co/pyannote/speaker-diarization-community-1
- MeetEval: https://github.com/fgnt/meeteval
