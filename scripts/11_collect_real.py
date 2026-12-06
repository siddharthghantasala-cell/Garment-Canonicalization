"""Copy real photos from a nested folder tree into data/real/<id>_<state>.jpg (what 05 and 04 read).

Expected input (folder names are case-insensitive; "Straight" = the flat ground-truth shot):

    photos/
      Plain/        Straight/  Folded/  Crumpled/  Hanging/
      Logo/         Straight/  Folded/  Crumpled/  Hanging/
      Full Design/  Straight/  Folded/  Crumpled/  Hanging/

Inside the four state folders of one category, the SAME top must have the SAME file name
(e.g. Plain/Straight/03.jpg, Plain/Folded/03.jpg, ...). The category and state words are ignored,
so Logo/Straight/logostraight3.jpg and Logo/Crumpled/logocrumpled3.jpg also match.
Any image type Pillow can open works (.jpg, .png, .heic); everything is re-saved as JPEG.

Output:
    data/real/<category>-<name>_<state>.jpg     e.g. plain-03_flat.jpg, logo-03_folded.jpg
    data/real/categories.csv                    id,category  (for per-category results)

Tops without a Straight photo are skipped (no ground truth) and listed; so are file names
that appear in one state folder but not in Straight.

    python scripts/11_collect_real.py --src path/to/photos --dst data/real
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

try:                                  # .heic support if pillow-heif is installed (it is in this repo)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

STATE = {"straight": "flat", "flat": "flat", "folded": "folded", "crumpled": "crumpled", "hanging": "hanging"}
IMG = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True, help="the top-level photos folder")
ap.add_argument("--dst", default="data/real")
ap.add_argument("--max-side", type=int, default=2048, help="downscale so the long side is at most this")
a = ap.parse_args()
src, dst = Path(a.src), Path(a.dst)
dst.mkdir(parents=True, exist_ok=True)

slug = lambda s: re.sub(r"[^a-z0-9]+", "", s.lower())        # "Full Design" -> "fulldesign", "IMG 03" -> "img03"
def short_name(cat, stem):
    """'logocrumpled3' / 'logostraight3' / '03' -> '3' / '3' / '03': drop the category and state words."""
    k = stem.replace(cat, "", 1)
    for w in STATE:
        k = k.replace(w, "", 1)
    return k or stem


found = defaultdict(dict)                                     # (category, name) -> {state: path}
for cat_dir in sorted(p for p in src.iterdir() if p.is_dir()):
    for st_dir in sorted(p for p in cat_dir.iterdir() if p.is_dir()):
        state = STATE.get(st_dir.name.strip().lower())
        if state is None:
            print(f"[skip] unknown state folder: {st_dir}")
            continue
        for f in sorted(st_dir.iterdir()):
            if f.suffix.lower() in IMG:
                found[(slug(cat_dir.name), short_name(slug(cat_dir.name), slug(f.stem)))][state] = f

rows, missing_flat, n = [], [], 0
for (cat, name), states in sorted(found.items()):
    if "flat" not in states:
        missing_flat.append(f"{cat}/{name} (has {sorted(states)})")
        continue
    gid = f"{cat}-{name}"
    rows.append((gid, cat))
    for state, f in states.items():
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")   # apply the phone's rotation flag
        im.thumbnail((a.max_side, a.max_side))
        im.save(dst / f"{gid}_{state}.jpg", quality=95)
        n += 1

with open(dst / "categories.csv", "w", newline="") as fh:
    csv.writer(fh).writerows([("id", "category"), *rows])

per = defaultdict(lambda: defaultdict(int))
for (cat, name), states in found.items():
    if "flat" in states:
        for s in states:
            per[cat][s] += 1
print(f"wrote {n} images for {len(rows)} tops to {dst}")
for cat in sorted(per):
    print(f"  {cat:>12}: " + "  ".join(f"{s} {per[cat][s]}" for s in ("flat", "crumpled", "folded", "hanging")))
if missing_flat:
    print("\nSKIPPED (no Straight photo with the same file name):")
    print("\n".join("  " + m for m in missing_flat))
    sys.exit(1)
