"""Exit 1 (and list the gaps) unless every model output needed for tuning and scoring exists."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from whosaid.data import ROOT, load_items
ALL = ["clinicmix", "nospeech", "humyn", "diarbench", "eka"]; CN = ["clinicmix", "nospeech"]; CD = ["clinicmix", "diarbench"]
need = [("ctc", ALL, "npy")] + [(f"asr/{m}/{p}", s, "json") for m in ("parrotlet", "whisper") for p, s in (("B.raw.raw", ALL), ("A", ALL))] + [("asr/parrotlet/O", CD, "json")]
need += [(f"asr/parrotlet/{p}", CN, "json") for p in ("B.clean.raw", "B.raw.clean", "B.clean.clean")]
bad = 0
for d, sets, ext in need:
    ids = [i["id"] for s in sets for i in load_items(s)]; n = sum(not (ROOT / "cache" / d / f"{i}.{ext}").exists() for i in ids); bad += n
    print(f"{d:30s} {len(ids) - n}/{len(ids)}")
sys.exit(bool(bad))
