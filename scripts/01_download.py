"""Download everything that is openly available (no login, no gated repos). Re-runnable.

Model/dataset revisions are resolved once and recorded in config/revisions.json so a re-run on
another machine gets the same files.
"""
import io, json, os, re, stat, sys, tarfile, time, zipfile, urllib.request
from pathlib import Path
import numpy as np, soundfile as sf, librosa, pandas as pd
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parent.parent
D, M = ROOT / "data", ROOT / "models"
REV = ROOT / "config" / "revisions.json"
revs = json.loads(REV.read_text()) if REV.exists() else {}
api = HfApi(token=False)

MODELS = {
    "parrotlet": ("ekacare/parrotlet-a-2.5-pro", None),
    "whisper": ("openai/whisper-large-v3", ["*.json", "*.txt", "model.safetensors"]),
    "omni_ctc": ("aadel4/omniASR-CTC-1B-v2", None),
    "sortformer": ("nvidia/diar_streaming_sortformer_4spk-v2", ["*.nemo"]),
    "titanet": ("nvidia/speakerverification_en_titanet_large", ["*.nemo"]),
    # IISc Whisper-medium fine-tunes (Apache 2.0): starting points for our own fine-tuning (scripts/09_finetune.py)
    "iisc_kn": ("vasista22/whisper-kannada-medium", ["*.json", "*.txt", "*.bin"]),
    "iisc_hi": ("vasista22/whisper-hindi-medium", ["*.json", "*.txt", "*.bin"]),
    # Hindi/Kannada -> English, only for the optional reading-aid column (whosaid.cli --english). CC BY-NC 4.0, no login
    "nllb": ("facebook/nllb-200-distilled-1.3B", ["*.json", "*.model", "pytorch_model.bin"]),
    # Better Indic -> English for the same column. MIT licence, but gated: needs `hf auth login` and accepting its terms
    "indictrans": ("ai4bharat/indictrans2-indic-en-1B", ["*.json", "*.py", "model.SRC", "model.TGT", "model.safetensors"]),
}
LOGIN = {"ai4bharat/indictrans2-indic-en-1B"}   # the only download that needs a Hugging Face login
DATASETS = {
    "diarbench": ("sarvamai/indic-diarbench", ["Hindi/*", "Kannada/*", "README.md"]),
    "eka": ("ekacare/eka-medical-asr-evaluation-dataset", ["hi/*", "README.md"]),
    "humyn": ("humyn-labs/Indic-High-Fidelity-MultiSpeaker-ASR", ["data/*", "README.md"]),
    "musan": ("FluidInference/musan", ["noise/*", "README*"]),
}


def hf(name, repo, pats, kind, base):
    out = base / name
    if (out / ".done").exists():
        return
    key = f"{kind}:{repo}"
    if key not in revs:
        info = api.model_info(repo) if kind == "model" else api.dataset_info(repo)
        revs[key] = info.sha
        REV.write_text(json.dumps(revs, indent=1, sort_keys=True))
    print("get", repo, revs[key], flush=True)
    for k in range(12):      # anonymous access is rate limited; wait and resume rather than give up
        try:
            snapshot_download(repo, repo_type=kind, revision=revs[key], allow_patterns=pats,
                              local_dir=out, token=None if repo in LOGIN else False, max_workers=2)
            break
        except Exception as e:
            if k == 11 or "429" not in str(e): raise
            print("rate limited, waiting 5 min", flush=True); time.sleep(310)
    (out / ".done").touch()


def fetch(url, path):
    if path.exists():
        return path
    print("get", url, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while b := r.read(1 << 20):
            f.write(b)
    tmp.rename(path)
    return path


# Unmodified copy of OpenSLR 79 (CC BY-SA 4.0), same file sizes as openslr.org, which is very slow from India
KN = "https://huggingface.co/datasets/sumitj39/kannada-asr-openslr-79/resolve/8f5f7cb8189537222c61380388de502206baa9ca"
PER_SPK = {"hi": 10 ** 9, "kn": 40}  # utterances kept per speaker


def add(rows, out, lang, spk, uid, raw, text, counts):
    if counts.get(spk, 0) >= PER_SPK[lang]:
        return
    y, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    if not 1.0 <= len(y) / 16000 <= 12:
        return
    counts[spk] = counts.get(spk, 0) + 1
    p = out / f"{spk}_{uid}.flac"
    sf.write(p, y, 16000)
    rows.append(dict(path=str(p.relative_to(D)), lang=lang, speaker=spk, text=text.strip(),
                     duration=len(y) / 16000))


def speech():
    """Single-speaker clips with speaker IDs, used as raw material for ClinicMix."""
    man = D / "speech" / "manifest.csv"
    if man.exists():
        return
    tmp, rows = D / "_tmp", []
    # Hindi: SLR103 test split. File name = sentence_speaker: 386 sentences, each read by about 10 of 19 people
    out = D / "speech" / "hi"; out.mkdir(parents=True, exist_ok=True)
    t = fetch("https://www.openslr.org/resources/103/Hindi_test.tar.gz", tmp / "hi.tgz")
    with tarfile.open(t) as tf:
        mem = tf.getmembers()
        txt = {}
        for m in mem:
            if m.isfile() and m.name.endswith("transcription.txt"):
                for l in tf.extractfile(m).read().decode("utf8").splitlines():
                    k, _, v = l.partition(" ")
                    txt[k.strip()] = v
        counts = {}
        for m in mem:
            if m.name.endswith(".wav"):
                k = Path(m.name).stem
                if k in txt:
                    u, _, s = k.partition("_")
                    add(rows, out, "hi", "hi" + s, u, tf.extractfile(m).read(), txt[k], counts)
    print("hi speakers", len(counts), "clips", sum(counts.values()), flush=True)
    # Kannada: SLR79 (file name = knX_speaker_utterance)
    out = D / "speech" / "kn"; out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for g in ("female", "male"):
        idx = fetch(f"{KN}/line_index_{g}.tsv", tmp / f"kn_{g}.tsv")
        txt = {l.split("\t")[0].strip(): l.split("\t")[-1] for l in idx.read_text("utf8").splitlines() if "\t" in l}
        z = fetch(f"{KN}/kn_in_{g}.zip", tmp / f"kn_{g}.zip")
        with zipfile.ZipFile(z) as zf:
            for n in sorted(zf.namelist()):
                k = Path(n).stem
                if n.endswith(".wav") and k in txt:
                    a = k.split("_")
                    add(rows, out, "kn", "kn" + a[0][-1] + a[1], a[2], zf.read(n), txt[k], counts)
    print("kn speakers", len(counts), "clips", sum(counts.values()), flush=True)
    m = pd.DataFrame(rows); m = m[m.groupby("speaker").speaker.transform("count") >= 20]
    m.to_csv(man, index=False)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()


def esc50():
    out = D / "esc50"
    if (out / "esc50.csv").exists():
        return
    z = fetch("https://github.com/karolpiczak/ESC-50/archive/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6.zip", D / "esc.zip")
    (out / "audio").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if "/audio/" in n and n.endswith(".wav"):
                (out / "audio" / Path(n).name).write_bytes(zf.read(n))
        csv = [n for n in zf.namelist() if n.endswith("meta/esc50.csv")][0]
        (out / "esc50.csv").write_bytes(zf.read(csv))
    z.unlink()


def deepfilter():
    p = fetch("https://github.com/Rikorose/DeepFilterNet/releases/download/v0.5.6/deep-filter-0.5.6-x86_64-unknown-linux-musl",
              M / "deep-filter")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)


if __name__ == "__main__":
    only = sys.argv[1:]
    fails = []
    jobs = [(f"m:{k}", lambda k=k, v=v: hf(k, *v, "model", M)) for k, v in MODELS.items()]
    order = ["omni_ctc", "sortformer", "titanet", "whisper", "parrotlet", "iisc_kn", "iisc_hi", "nllb", "indictrans"]
    jobs.sort(key=lambda j: order.index(j[0][2:]))
    jobs = [(f"d:{k}", lambda k=k, v=v: hf(k, *v, "dataset", D)) for k, v in DATASETS.items()] + \
           [("speech", speech), ("esc50", esc50), ("deepfilter", deepfilter)] + jobs
    for n, j in jobs:
        if only and n not in only: continue
        try:
            j(); print("OK", n, flush=True)
        except Exception as e:
            fails.append(n); print("FAIL", n, repr(e)[:400], flush=True)
    print("DOWNLOAD_DONE fails:", fails)
    sys.exit(bool(fails))
