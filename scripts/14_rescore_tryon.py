"""Re-score the try-on study without CatVTON safety-filter placeholders (GPU, ~3 min for 50 pairs).

CatVTON's safety filter sometimes replaces an ordinary try-on with a white "NSFW" placeholder (or a black
image). Such an image must not be scored: a placeholder in the RAW condition makes raw look far worse than
it is and inflates every raw -> canonicalized gain. This script:
  1. flags every pair where ANY condition (clean, raw, each ours_*) holds a placeholder;
  2. scores the remaining pairs against the real person photo (LPIPS, DISTS, SSIM, and L1/LPIPS inside the
     try-on mask), the same for every condition;
  3. prints averages, gap closed = (raw - model) / (raw - clean), and paired 95% bootstrap CIs, win counts
     and sign tests for raw -> zero-shot, raw -> ours and zero-shot -> ours.

    python scripts/14_rescore_tryon.py --results {WORK}/outputs/tryon20 --viton {GC}/VITON-HD | tee {WORK}/outputs/tryon20/rescore.txt
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from garmentcanon.eval.metrics import PairedMetrics
from garmentcanon.eval.tryon_eval import _is_black, _load, _to_t

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--viton", required=True)
ap.add_argument("--zs", default="ours_zeroshot")
ap.add_argument("--ours", default="ours_pyr_frozen_lr5e5-step_500")
ap.add_argument("--boot", type=int, default=10000)
a = ap.parse_args()
R, V = Path(a.results), Path(a.viton) / "test"
conds = {"raw": "raw", "zero-shot": a.zs, "ours": a.ours, "clean": "clean"}
keys = None
for f in conds.values():
    ks = {p.stem for p in (R / f).glob("*.jpg")}
    keys = ks if keys is None else keys & ks
keys = sorted(k for k in keys if (V / "image" / f"{k}.jpg").exists())
flag = {k: [c for c, f in conds.items() if _is_black(R / f / f"{k}.jpg")] for k in keys}
bad = {k: v for k, v in flag.items() if v}
print(f"pairs with all 4 try-ons: {len(keys)}")
print(f"pairs with a safety-filter placeholder (dropped): {len(bad)}")
for c in conds:
    print(f"   placeholders in {c:9}: {sum(c in v for v in bad.values())}")
keys = [k for k in keys if k not in bad]
print(f"pairs scored: {len(keys)}\n")

pm, size = PairedMetrics("cuda"), (768, 1024)
per = {c: [] for c in conds}
for k in keys:
    gt = _load(V / "image" / f"{k}.jpg", size)
    mk = Image.open(V / "agnostic-mask" / f"{k}_mask.png").convert("L").resize(size, Image.NEAREST)
    mk = (_to_t(mk)[None] > 0.5).float()
    for c, f in conds.items():
        x = _load(R / f / f"{k}.jpg", size)
        r = pm(x, gt) | {f"mask/{n}": v for n, v in pm.masked(x, gt, mk).items()}
        per[c].append(r)
mets = ["LPIPS", "DISTS", "SSIM", "mask/LPIPS", "mask/L1"]
up = {"SSIM"}
mean = {c: {m: float(np.mean([r[m] for r in per[c]])) for m in mets} for c in conds}
print(f"{'metric':12}" + "".join(f"{c:>11}" for c in conds) + "   gap closed: zero-shot  ours")
for m in mets:
    def gap(c):
        raw, cl, v = mean["raw"][m], mean["clean"][m], mean[c][m]
        return (v - raw) / (cl - raw) if abs(cl - raw) > 1e-9 else float("nan")
    print(f"{m:12}" + "".join(f"{mean[c][m]:11.4f}" for c in conds) + f"   {gap('zero-shot'):17.2f} {gap('ours'):5.2f}")

rng = np.random.default_rng(0)
for A, B in (("raw", "zero-shot"), ("raw", "ours"), ("zero-shot", "ours")):
    print(f"\n== {A} -> {B}  (n = {len(keys)} pairs)")
    print(f"{'metric':12}{'B-A':>9}   {'95% CI':^20} {'B better':>9}  sign p")
    for m in mets:
        d = np.array([per[B][i][m] - per[A][i][m] for i in range(len(keys))])
        bs = d[rng.integers(0, len(d), (a.boot, len(d)))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        better = d > 0 if m in up else d < 0
        n_nz, w = int((d != 0).sum()), int(better.sum())
        p = min(1.0, 2 * sum(math.comb(n_nz, i) for i in range(min(w, n_nz - w) + 1)) / 2 ** n_nz) if n_nz else 1.0
        cred = (lo > 0 if m in up else hi < 0)
        print(f"{m:12}{d.mean():+9.4f}   [{lo:+.4f}, {hi:+.4f}] {w:5d}/{len(d)}  {p:7.3g}" + ("  <-- credible" if cred else ""))
(R / "rescore.json").write_text(json.dumps({"dropped": bad, "n": len(keys), "mean": mean}, indent=2))
