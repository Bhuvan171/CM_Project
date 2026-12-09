"""ClinicMix v2 + the no-speech clip set. Fully determined by SEED and the downloaded sources.

Speakers and noise files are disjoint between dev and test. Each conversation is rendered at three
noise levels from one timeline, so levels can be compared pairwise.
"""
import sys, zlib
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf, librosa, pyroomacoustics as pra
from scipy.signal import lfilter, butter
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, SR, load_audio, save_items

SEED = 20261204
SNRS = {"quiet": 20, "medium": 10, "loud": 0}
N_CONV = {"dev": 10, "test": 30}          # per language
TYPES = ["silence", "fan", "cough", "crying", "beep", "bustle"]
N_CLIPS = 25                              # per type and split -> 300 clips
D = ROOT / "data"


def rng_for(*k): return np.random.default_rng([SEED, zlib.crc32("|".join(map(str, k)).encode())])
def rms(y): return float(np.sqrt(np.mean(y ** 2) + 1e-12))


def active_rms(y):
    f = y[: len(y) // 400 * 400].reshape(-1, 400)
    e = np.sqrt((f ** 2).mean(1)); return float(np.sqrt((e[e > 0.1 * e.max()] ** 2).mean()) + 1e-9)


def loop_to(y, n, r):
    if len(y) < n: y = np.tile(y, n // len(y) + 1)
    o = r.integers(0, len(y) - n + 1); return y[o:o + n].copy()


def fan(n, r):
    """Ceiling-fan noise: low-passed air noise, slow blade modulation and a little mains hum."""
    b, a = butter(2, r.uniform(400, 1200) / (SR / 2)); t = np.arange(n) / SR
    y = lfilter(b, a, r.standard_normal(n)); y /= rms(y)
    y *= 1 + r.uniform(.1, .4) * np.sin(2 * np.pi * r.uniform(2, 8) * t)
    for k in (1, 2, 4): y += r.uniform(0, .15) * np.sin(2 * np.pi * 50 * k * t + r.uniform(0, 6))
    return y / rms(y)


def room_tone(n, r):
    b, a = butter(1, 600 / (SR / 2)); y = lfilter(b, a, r.standard_normal(n)); return y / rms(y)


def beep(n, r):
    y, f, p = np.zeros(n), r.uniform(700, 2200), r.uniform(.8, 2.5); d = int(r.uniform(.08, .25) * SR)
    env = np.hanning(d) ** .3
    for s in np.arange(r.uniform(0, .5), n / SR, p):
        i = int(s * SR); e = min(d, n - i)
        if e > 0: y[i:i + e] += (np.sin(2 * np.pi * f * np.arange(d) / SR) * env)[:e]
    return y / (np.abs(y).max() + 1e-9)


class Noise:
    """Recorded sounds, split by source file so dev and test never share one."""
    def __init__(self):
        e = pd.read_csv(D / "esc50" / "esc50.csv")
        self.f = {}
        for t, cats in dict(cough=["coughing", "sneezing"], crying=["crying_baby"],
                            fan=["vacuum_cleaner", "washing_machine"],
                            bustle=["footsteps", "door_wood_knock", "door_wood_creaks", "clock_tick", "car_horn", "engine"]).items():
            q = e[e.category.isin(cats)]
            # ESC folds keep clips cut from one Freesound original together
            self.f[t, "dev"] = [D / "esc50" / "audio" / x for x in q[q.fold <= 2].filename]
            self.f[t, "test"] = [D / "esc50" / "audio" / x for x in q[q.fold > 2].filename]
        m = sorted((D / "musan" / "noise").rglob("*.wav"))
        self.f["bg", "dev"], self.f["bg", "test"] = m[::4], [x for i, x in enumerate(m) if i % 4]
        self.c = {}

    def get(self, t, split, r):
        p = self.f[t, split][r.integers(len(self.f[t, split]))]
        if p not in self.c:
            y, sr = sf.read(p, dtype="float32", always_2d=True); y = y.mean(1)
            if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            y = y[np.abs(y) > 0] if (np.abs(y) > 0).mean() < .5 else y   # ESC pads short clips with zeros
            self.c[p] = y if len(y) > 1600 else np.resize(y if len(y) else np.zeros(1600), 1600)
        return self.c[p]


def event(t, n, split, r, nz):
    """A `n`-sample stretch of sound type t, peak about 1."""
    if t == "silence": y = np.zeros(n)
    elif t == "beep": y = beep(n, r)
    elif t == "fan" and r.random() < .5: y = fan(n, r)
    elif t in ("cough", "bustle"):
        y, i = np.zeros(n), int(r.uniform(0, .8) * SR)
        while i < n - 1600:
            s = nz.get(t, split, r); e = min(len(s), n - i); y[i:i + e] += s[:e] / (np.abs(s).max() + 1e-9)
            i += e + int(r.uniform(.5, 3) * SR)
    else: y = loop_to(nz.get(t, split, r), n, r)
    k = min(800, n // 4); y[:k] *= np.linspace(0, 1, k); y[-k:] *= np.linspace(1, 0, k)
    return y / (np.abs(y).max() + 1e-9)


def trim(y):
    _, (a, b) = librosa.effects.trim(y, top_db=35); return y[max(0, a - 800): b + 800]


def conversation(lang, split, k, man, nz):
    r = rng_for("conv", lang, split, k)
    nspk = 3 if r.random() < .6 else 2
    spk = [str(s) for s in r.choice(sorted(man.speaker.unique()), nspk, replace=False)]
    pool = {s: list(r.permutation(man[man.speaker == s].index)) for s in spk}
    # room with the phone on the desk; first speaker (doctor) sits closest
    dim = [r.uniform(3, 5), r.uniform(3, 5), 3.0]; mic = [dim[0] / 2, dim[1] / 2, .8]
    ab, mo = pra.inverse_sabine(r.uniform(.25, .6), dim)
    rirs = []
    for i in range(nspk):
        a, d = r.uniform(0, 2 * np.pi), r.uniform(.5, .8) if i == 0 else r.uniform(.8, 1.4)
        room = pra.ShoeBox(dim, fs=SR, materials=pra.Material(ab), max_order=min(mo, 25))
        room.add_source([mic[0] + d * np.cos(a), mic[1] + d * np.sin(a), 1.2]); room.add_microphone(mic)
        room.compute_rir(); h = np.array(room.rir[0][0]); j = int(np.abs(h).argmax()); rirs.append(h[max(0, j - 20):])
    target = r.uniform(120, 180); gaps_left = list(r.permutation(TYPES)[: r.integers(3, 6)])
    gap_at = sorted(r.uniform(12, target - 10, len(gaps_left)))
    t, segs, gaps, prev, gi = r.uniform(.5, 2), [], [], None, 0
    used = set()
    while t < target and any(pool.values()):
        if gi < len(gaps_left) and t > gap_at[gi]:
            t0 = max([s["end"] for s in segs] + [t]); L = r.uniform(5, 15)
            gaps.append(dict(start=t0 + .6, end=t0 + .6 + L, type=str(gaps_left[gi]))); t = t0 + L + 1.2; gi += 1; prev = None
        c = [s for s in spk if s != prev and pool[s]]
        if not c: break
        s = str(r.choice(c)); row = man.loc[pool[s].pop()]
        if row.text in used: continue              # nobody repeats a sentence within a conversation
        used.add(row.text)
        y = trim(load_audio(Path("data") / row.path)); L = len(y) / SR
        st = t
        if prev and r.random() < .5 and segs[-1]["end"] - segs[-1]["start"] > 2: st = segs[-1]["end"] - r.uniform(.4, 1.5)   # talks over
        segs.append(dict(speaker=s, start=round(st, 3), end=round(st + L, 3), words=row.text, _y=y, _i=spk.index(s)))
        t = max(x["end"] for x in segs) + r.uniform(.1, 1.0); prev = s
    n = int((max([s["end"] for s in segs] + [g["end"] for g in gaps]) + 1.5) * SR)
    speech = np.zeros(n + SR); lev = {s: 10 ** (r.uniform(-4, 0) / 20) for s in spk}
    for s in segs:
        y = s.pop("_y"); i = s.pop("_i"); w = np.convolve(y / active_rms(y), rirs[i] / (np.abs(rirs[i]).max() + 1e-9))
        w *= lev[s["speaker"]] / active_rms(w); a = int(s["start"] * SR); e = min(len(w), len(speech) - a); speech[a:a + e] += w[:e]
    speech = speech[:n]; ev = np.zeros(n)
    for g in gaps:
        a, b = int(g["start"] * SR), int(g["end"] * SR); ev[a:b] += event(g["type"], b - a, split, r, nz) * r.uniform(.5, 1.5)
    bg = loop_to(nz.get("bg", split, r), n, r); bg = bg / rms(bg) + fan(n, r) * r.uniform(.3, 1); bg /= rms(bg)
    items, out = [], D / "wav" / "clinicmix"; out.mkdir(parents=True, exist_ok=True)
    for name, snr in SNRS.items():
        y = speech + ev + bg * 10 ** (-snr / 20); y = .7 * y / np.abs(y).max()
        i = f"cm_{split}_{lang}_{k:02d}_{name}"; sf.write(out / f"{i}.flac", y, SR)
        items.append(dict(id=i, set="clinicmix", lang=lang, split=split, group=f"{split}_{lang}_{k:02d}",
                          audio=f"data/wav/clinicmix/{i}.flac", duration=n / SR, ref=segs, gaps=gaps, cond=name, snr=snr, n_spk=nspk))
    return items


def clips(nz):
    items, out = [], D / "wav" / "nospeech"; out.mkdir(parents=True, exist_ok=True)
    for split in ("dev", "test"):
        for t in TYPES:
            for k in range(N_CLIPS):
                r = rng_for("clip", split, t, k); n = int(r.uniform(5, 15) * SR)
                y = event(t, n, split, r, nz) * r.uniform(.2, .7) + room_tone(n, r) * 10 ** (r.uniform(-60, -40) / 20)
                if t not in ("silence",) and r.random() < .5: y += fan(n, r) * 10 ** (r.uniform(-45, -30) / 20)
                y /= max(1, np.abs(y).max() / .95); i = f"ns_{split}_{t}_{k:02d}"; sf.write(out / f"{i}.flac", y, SR)
                items.append(dict(id=i, set="nospeech", lang=("hi", "kn")[k % 2], split=split, group=i,
                                  audio=f"data/wav/nospeech/{i}.flac", duration=n / SR, ref=[],
                                  gaps=[dict(start=0, end=n / SR, type=t)], cond=t, snr=None, n_spk=0))
    save_items("nospeech", items)


if __name__ == "__main__":
    man = pd.read_csv(D / "speech" / "manifest.csv"); nz = Noise(); items = []
    for lang in ("hi", "kn"):
        m = man[man.lang == lang]; sp = sorted(m.speaker.unique()); p = rng_for("split", lang).permutation(sp)
        nd = max(5, len(sp) // 3); parts = dict(dev=set(p[:nd]), test=set(p[nd:]))
        print(lang, "speakers dev/test", {k: len(v) for k, v in parts.items()})
        for split in ("dev", "test"):
            q = m[m.speaker.isin(parts[split])]
            for k in range(N_CONV[split]): items += conversation(lang, split, k, q, nz)
    save_items("clinicmix", items); clips(nz)
