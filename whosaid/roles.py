"""S0/S1/... -> doctor, patient, companion or unsure, using a local LLM through Ollama. Text never leaves the machine."""
import json, os, urllib.request

URL, MODEL = os.environ.get("OLLAMA_URL", "http://localhost:11434"), os.environ.get("ROLE_MODEL", "gemma2:9b")
ROLES = ("doctor", "patient", "companion", "unsure")
PROMPT = """Below is the start of a transcript that may be a medical consultation in Hindi, Kannada or English. Speakers have anonymous labels.
Decide each speaker's role:
- doctor: asks about symptoms, examines, advises or prescribes
- patient: the person who is ill and describes their own symptoms
- companion: a relative or attendant who talks about the patient
- unsure: the text does not make it clear, or it is not a medical consultation
Give at most one doctor and at most one patient. Prefer unsure over guessing.

Transcript:
{t}

Answer with JSON only, for exactly these speakers: {s}. Example: {{"S0": "doctor", "S1": "unsure"}}"""


def label(lines, max_lines=60):
    """lines: [(speaker, text)]. Returns {speaker: role}; every speaker is "unsure" if the LLM is unavailable."""
    sp = sorted({s for s, _ in lines}); out = {s: "unsure" for s in sp}
    if not sp: return out
    body = dict(model=MODEL, stream=False, format="json", options=dict(temperature=0, seed=0, num_ctx=8192),
                prompt=PROMPT.format(t="\n".join(f"{s}: {t}" for s, t in lines[:max_lines]), s=", ".join(sp)))
    try:
        r = urllib.request.Request(URL + "/api/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
        a = json.loads(json.loads(urllib.request.urlopen(r, timeout=300).read())["response"])
    except Exception: return out
    for s in sp:
        v = str(a.get(s, "")).strip().lower()
        if v in ROLES: out[s] = v
    for role in ("doctor", "patient"):   # contradictory answer -> do not pick one at random
        k = [s for s in sp if out[s] == role]
        if len(k) > 1: out.update({s: "unsure" for s in k})
    return out
