# Speaking script: Who Said What, and Nobody Said That

Group 9 · for `Group09_Final_Project_Presentation.pdf` (35 pages). About 16 minutes: ten speakers, about 1.5 minutes each.
"Page" means the PDF page; the footer number on the slide is lower because section pages are not counted.
Every number below is the one on the slide. Read it in your own words; the times are a guide.

| # | Speaker | Pages | Slides | Time |
|---|---|---|---|---|
| 1 | Divjot | 1–4 | Title, how an AI scribe works, two errors | 1:30 |
| 2 | Vishvanth | 5–8 | Why it matters, word error rate is blind, hypotheses | 1:45 |
| 3 | Dhruv Kumar | 9–12 | Five datasets, ClinicMix, keeping the test honest | 1:30 |
| 4 | Dhruv Jha | 13–15 | The pipeline, four designs | 1:20 |
| 5 | Dalvin | 16–17 | Guard question 1 and 2 | 1:30 |
| 6 | Aarush | 18–20 | The grounding check, the reverse check, scoring | 2:00 |
| 7 | Gaurav | 21–24 | Words over silence, the guard over silence, wrong owners | 1:30 |
| 8 | Kuleen | 25–28 | Error rate, the cost, H1, grounding-check results | 1:45 |
| 9 | Johan | 29–32 | What the check catches, reverse-check results, three findings | 1:45 |
| 10 | Bhuvan | 33–35 | Limits, **Kannada example**, the tool, close and questions | 2:00 |

---

## 1. Divjot: opening and the problem (pages 1–4)

**Page 1, title.**
Good morning. We are Group 9, and our project is called *Who Said What, and Nobody Said That*. It is about two quiet
mistakes that AI medical scribes make, and we studied them in Hindi and Kannada.

**Page 2, section: Background.**

**Page 3, How an AI scribe works.**
An AI scribe listens to a consultation, usually through one phone on the desk: the doctor, the patient, and often a
relative. A speech recogniser turns the sound into words. That becomes a transcript of who said what, and a note
writer turns the transcript into the clinical note, which pharmacists and later doctors read.
In Indian primary care a visit lasts about two minutes. Nobody has time to check the transcript, so whatever it says
becomes the record.

**Page 4, Two errors slip through.**
Two kinds of error get through. The first is a **wrong owner**: the words were said, but by someone else. Here the
patient says a tablet gave them a rash, the daughter talks over them and says "no allergy", and the transcript puts
"no allergy" under the patient's name. This example is illustrative.
The second is **no owner**: nobody said it at all. During a silent examination the patient only coughs, and the
transcript says "I have a pain in my back". That one is real: Parrotlet, a medical speech model, wrote a symptom on 16
of our 25 cough-only test clips.
Both look like ordinary, fluent text, so nobody doubts them. Vishvanth will tell you why that matters.

---

## 2. Vishvanth: why it matters, and our hypotheses (pages 5–8)

**Page 5, Why it matters.**
Three numbers. In a study of about 300,000 adults, a penicillin-allergy label went with a 69% higher risk of MRSA and
a 26% higher risk of *C. difficile*, because doctors switch to broader antibiotics. In feedback from a large US
hospital system, 9.5% of AI-scribe safety reports were about misattribution, such as mixing up the patient's and the
caregiver's history. And with two-minute visits, nobody checks. So a wrong owner can create or erase an allergy label,
and that changes which antibiotic the next doctor gives.

**Page 6, The usual score is blind.**
The usual score, word error rate, sees neither error. On the left the words are identical and only the speaker is
wrong, so the error rate is zero. On the right nothing was said but seven words were written: there are no reference
words to divide by, so the error rate is undefined, and over a whole visit those words just look like ordinary
mistakes. So we score owners and silence separately.

**Page 7, section: Hypotheses.**

**Page 8, Hypotheses.**
Our core idea: put a guard between speech recognition and note writing. It refuses to state an owner or a sentence as
fact unless the audio supports it, and it must not lose real words.
We fixed two hypotheses before testing. **H1**: removing noise before finding speakers lowers the error rate.
**H2**: the guard cuts confident invented words by at least half and loses at most one point of real words.
**H3**, our two grounding checks, we added later, after looking at test outputs. We say that openly; their thresholds
were set on tuning data only. Dhruv Kumar will take you through our data.

---

## 3. Dhruv Kumar: data (pages 9–12)

**Page 9, section: Data.**

**Page 10, Five datasets.**
We used five datasets, each chosen to expose one failure. Indic DiarBench: real Hindi and Kannada conversations, 13.8
hours, for wrong owners and lost words. ClinicMix, which we built: 10.4 hours. Our no-speech clips: 300 clips of 5 to
15 seconds of silence, fan, cough, crying, beeps and bustle, where any word written is invented. Eka: 33 minutes of
medical Hindi, to check that we don't lose medical words. And Humyn, used only for tuning. The green part of each bar
is test data, never used for tuning.

**Page 11, ClinicMix.**
ClinicMix gives us an exact answer key. We take real single-speaker Hindi and Kannada recordings and mix them into
two- and three-speaker conversations, with room echo, people talking over each other, and clinic sounds: fans, coughs,
crying, beeps. 80 conversations at three noise levels. Because we built it, we know exactly who said every word, when,
and where the silences are.

**Page 12, Keeping the test honest.**
We kept the test honest. We tuned on one part, froze every threshold on 5 December at 16:36 (the code refuses to
overwrite it), and only then computed test scores. No recording, speaker or noise file is shared between tuning and
test.
The data has limits: the real conversations have only about 15 minutes of silence in 14 hours, ClinicMix speakers read
sentences aloud, the Eka clips are staff demonstrations, and there is no open Kannada medical conversation dataset at
all. Dhruv Jha will explain our method.

---

## 4. Dhruv Jha: the pipeline and the designs (pages 13–15)

**Page 13, section: Method.**

**Page 14, The pipeline.**
Our pipeline has five steps, and every model is off the shelf. We train nothing. One: who spoke when, with NVIDIA's
Sortformer. Two: what was said, with Parrotlet, a medical model, or Whisper. Three: when each word was said, with a
CTC aligner. Four: the guard, which is ours. Five: whether each speaker is the doctor, the patient or a companion,
with Gemma running on our own machine.
The input is one audio file from one phone. The output is a transcript where every line is marked *keep*, *unsure
content* or *unsure owner*, plus an audit log: nothing is removed without a logged reason.

**Page 15, Four designs compared.**
We compare four designs. **A** cuts the audio into 28-second chunks, transcribes them, then assigns words to speakers.
**B** finds the speaker turns first and transcribes each turn. **C** is B plus our guard. And the **ceiling** uses
perfect turns from the answer key.
The key point: C has to beat B, not just A. B already skips most of the silence, so beating A alone would be too
easy. Dalvin will explain how the guard works.

---

## 5. Dalvin: the guard (pages 16–17)

**Page 16, Guard, question 1: was it really said?**
The guard asks two questions. The first: was it really said? It uses two independent signals. A voice detector: does
it hear a voice? And a second listener: a different kind of model, CTC, which labels the sound frame by frame and has
no language model writing sentences. Parrotlet wrote text on 22% of no-speech clips; the second listener on only 2%.
If both signals confirm, the line is kept. If neither does, it is removed and logged. If they disagree, it is marked
unsure. We need both to delete, because each fails alone: the voice detector misses quiet patients, and the second
listener misses distant Kannada.

**Page 17, Guard, question 2: who really said it?**
The second question: who really said it? A line is marked "unsure owner" if two people talk at once, if the speaker
detector is nearly undecided, or if the voice sounds closer to someone else. The guard never moves words to a new
speaker; it only flags them. A flagged line tells the doctor exactly where to check. A confident wrong name tells them
nothing is wrong. Aarush will explain the new check we added.

---

## 6. Aarush: the grounding check, the reverse check, and scoring (pages 18–20)

**Page 18, New: the grounding check.**
While testing, we found Parrotlet writing a whole prescription, "patient is having fever, cough and cold, I am
prescribing Dolo 650, Crocin 625", over 12 seconds of pure silence. So we added a grounding check. We take the text the
model wrote and score it twice: how likely is it given the real audio, and how likely given one second of silence. The
difference, averaged over the text, is the grounding score *g*. For this prescription *g* is 0.33; real speech has a
median of 3.4. Below 1.49, a threshold set on tuning data, the line is dropped and the reason logged.
In plain words: if a sentence is almost as likely with silence as with the real audio, the model wrote it from habit,
not from sound. It costs one extra pass and no training.

**Page 19, New: the reverse check.**
That check has a blind spot: coughs. A cough really does make "I have a pain in my back" more likely than silence does,
so those sentences pass. So we added a second comparison: the same audio, played backwards. Reversed, a cough still
sounds like a cough, but speech has no words left in it. If a sentence is just as likely from the reversed clip, the
sound prompted it and nobody said it. For the cough sentence the reverse score is minus 0.08; real sentences have a
median of 3.5. Very short replies like "haan" survive reversal, so we only judge lines of five or more words, and drop
them below 1.51. Both numbers were set on tuning data, before we looked at any test clip.

**Page 20, Scoring.**
To score all this, every word gets one label against the answer key: **right**; **wrong owner**, said within two
seconds but by someone else; **invented**, placed where nobody was speaking; or **misheard**. We want confident
wrong-owner words and confident invented words to go down, real words kept to hold, the share marked unsure to stay
small, and the standard error rate, tcpWER, not to get worse. Every interval is a 95% interval from resampling whole
recordings 2,000 times. Gaurav will start the results.

---

## 7. Gaurav: results on silence and wrong owners (pages 21–24)

**Page 21, section: Results.**

**Page 22, Words over silence.**
First, what the models write when nobody speaks. These are real outputs. Over a cough, Parrotlet wrote "I have a pain
in my back" on 9 clips. Over silence, it wrote the Dolo prescription on 3 clips, and "I'll just write it down for you"
on 3 more. Whisper wrote "kar do kar do kar do", which means "do it, do it, do it", over fans and beeps on 8 clips.

**Page 23, The guard over silence.**
With the guard, none of this is stated as fact any more. In design A, Parrotlet wrote text on 22% of no-speech clips
and Whisper on 83%. With the guard, both are at 0%. Most of it is removed; on 1 to 5% of clips a line stays but is
marked unsure. So H2's invention target is met for both recognisers: invented words per silent minute fell by 100%.

**Page 24, Wrong owners.**
Confident wrong-owner words roughly halve. For Parrotlet on real conversations, from 3.7% to 1.8%; on ClinicMix, from
6.6% to 3.9%. Whisper shows the same, and every interval is below zero. To be clear, the guard flags these words, it
does not fix them, and 10 to 16% of correctly credited words get flagged too. Kuleen will cover the cost.

---

## 8. Kuleen: error rate, cost, H1, and the grounding check (pages 25–28)

**Page 25, Error rate.**
The overall error rate holds. Because the guard flags rather than deletes, tcpWER barely moves: 38.6 to 38.3 in Hindi,
66.2 to 66.1 in Kannada. With perfect speaker turns it would fall by 6 to 7 points, so the biggest remaining error is
finding the speakers, not recognising the words.

**Page 26, The cost.**
The cost is the share of words marked unsure: 21 to 49% depending on the set. That is too many for a two-minute visit,
and it is the guard's main weakness. On H2: Whisper meets it. Parrotlet does not: it lost 2.1 points of real words on
ClinicMix, over our 1-point limit.

**Page 27, H1: cleaning the audio.**
H1 was not supported. Running a noise remover first made every set-up worse: cleaning before finding speakers raised
the error rate by 3.6 points, and cleaning before transcribing was worse still. This matches a 2025 paper called
"When De-noising Hurts".

**Page 28, The grounding check.**
Now the grounding check. On the 150 no-speech test clips it cut the clips with invented words from 32 to 24, and it
removed all 4 invented prescriptions. On real speech it cost nothing measurable: Hindi 33.7 to 33.6, Kannada 64.8 to
64.6, and Eka medical Hindi unchanged, with 0 of 127 clips dropped. So H3 is met. We also tried a published fix,
contrastive decoding, and it made things worse: 32 to 55 clips. Johan will show what the checks do and don't catch.

---

## 9. Johan: what the checks catch, and the findings (pages 29–32)

**Page 29, What the check catches.**
Each dot here is one line of text. Real speech sits on the right, well above 1.49. Prescriptions written over silence
sit near zero and are dropped. But symptoms written over a cough sit at 1.8 to 2.8: the cough itself makes those
sentences more likely, so the silence check keeps them. That is why we added the reverse check.

**Page 30, The reverse check.**
And it works. On the cough-only test clips, invented symptoms fell from 16 of 25 to 3 of 25. Across all 150 no-speech
clips, from 32 with invented words to 11, and the 11 left are mostly a single "Okay." over silence, too short to judge.
The price is small but real: Hindi keeps 70.3% of real words instead of 70.7%, Kannada 40.9% instead of 41.2%, and
the error rate barely moves. On real test speech the reverse check dropped 1.4% of lines, a bit above the 1% we
aimed for on tuning data.

**Page 31, section: Conclusion.**

**Page 32, Three findings.**
Three findings. One: the guard removed or flagged 100% of the text written over no speech. Two: it roughly halved
confident wrong-owner words, at the cost of many unsure flags. Three: our two new checks cut no-speech clips with
invented words from 32 to 11, removing every invented prescription and 13 of 16 cough symptoms, for 0.2 to 0.4 points
of real words. None of it needs training. Bhuvan will cover our limits and finish with an example in Kannada.

---

## 10. Bhuvan: limits, the Kannada example, the tool, and the close (pages 33–35)

**Page 33, Limits and next steps.**
Thank you, Johan. First, our limits. We measured transcripts, not notes or patient outcomes. Too many words are marked
unsure. There is no open Kannada medical data. 3 of 25 cough clips still get invented text, and the checks cost 0.2 to
0.4 points of real words. And Parrotlet's licence restricts some uses. Next, we want 12 consented role-plays in Hindi
and Kannada, a Kannada speaker to review our errors, speaker labels for the Eka clips, and better speaker detection.

**Page 34, Try it.**
Our project covers Hindi and Kannada, so let me show you the problem the way it sounds in a Kannada clinic. I'll say it
in Kannada first, then explain.

**In Kannada** (adjust it to how you naturally speak):

> ನಮಸ್ಕಾರ ಎಲ್ಲರಿಗೂ. ಒಂದು ಕ್ಲಿನಿಕ್‌ನಲ್ಲಿ ಮಾತುಕತೆ ಹೀಗಿರುತ್ತೆ.
>
> **ಡಾಕ್ಟರ್:** ನಿಮಗೆ ಯಾವುದಾದರೂ ಮಾತ್ರೆಯಿಂದ ಅಲರ್ಜಿ ಇದೆಯಾ?
>
> **ರೋಗಿ:** ಹೋದ ಸಲ ಆ ಮಾತ್ರೆ ತಗೊಂಡಾಗ ಮೈಮೇಲೆಲ್ಲಾ ಗುಳ್ಳೆ ಆಗಿತ್ತು.
>
> **ಮಗಳು** (ಮಧ್ಯದಲ್ಲೇ): ಇಲ್ಲ ಡಾಕ್ಟ್ರೇ, ಅಮ್ಮನಿಗೆ ಯಾವ ಅಲರ್ಜಿನೂ ಇಲ್ಲ.
>
> ಸಾಮಾನ್ಯ AI ಸ್ಕ್ರೈಬ್ "ಅಲರ್ಜಿ ಇಲ್ಲ" ಅನ್ನೋದನ್ನ ರೋಗಿನೇ ಹೇಳಿದ್ರು ಅಂತ ಬರೆಯಬಹುದು. ನಮ್ಮ ಗಾರ್ಡ್ ಅದನ್ನ
> "ಯಾರು ಹೇಳಿದ್ರು ಅಂತ ಖಚಿತ ಇಲ್ಲ" ಅಂತ ಗುರುತು ಮಾಡುತ್ತೆ.
>
> ರೋಗಿ ಕೆಮ್ಮಿದಾಗ, ಯಾರೂ ಮಾತಾಡದಿದ್ರೂ, ಮಾಡೆಲ್ "ನನಗೆ ಬೆನ್ನು ನೋವು ಇದೆ" ಅಂತ ಬರೆಯುತ್ತೆ.
> ನಮ್ಮ ಗಾರ್ಡ್ ಅದನ್ನ ತೆಗೆದು ಹಾಕುತ್ತೆ, ಕಾರಣವನ್ನೂ ಬರೆದಿಡುತ್ತೆ.

**Then in English:**
In English: the doctor asks if the patient is allergic to any tablet. The mother says the last tablet gave her a rash
all over. The daughter cuts in: "No, doctor, mother has no allergy." An ordinary scribe can write "no allergy" under
the patient's name; our guard marks it "not sure who said it". And when the patient only coughs and nobody speaks, the
model can still write "I have back pain"; our guard removes it and writes down why.

The tool does this on any recording with one command: an mp3 or webm from a phone, with the language, here Kannada,
plus the grounding check and an English translation column. You get a table with the time, the speaker, their role, the
text, the English, and a status for every line. Every removed line is listed with its reason. The Dolo prescription
was removed because the audio barely raised its probability over silence; "I have a pain in my back", written over a
cough, was removed because it was just as likely from the same audio played backwards.

**Close (leave page 35, References, on screen for questions).**
To sum up: AI scribes can put words under the wrong name, and write words that nobody said. We measured both errors
separately, in Hindi and Kannada, and built a guard that catches them without retraining any model. Thank you. We're
happy to take your questions.

**Demo tip for Bhuvan.** Run the tool before the talk and open the saved result, rather than running it live (the
model takes about a minute to load and needs the GPU):

```bash
.venv/bin/python -m whosaid.cli demo/samples/kannada_032.webm --lang kn --check --english --out demo/samples/kn032_demo
# then open demo/samples/kn032_demo.md
```
