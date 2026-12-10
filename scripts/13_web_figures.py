"""Figures for the project web page (docs/index.html, served by GitHub Pages from docs/).

Part A (always; CPU, seconds): charts drawn from the final numbers, copied from
  outputs/big_paired_stats.txt, outputs/tryon20/, outputs/real_paired_stats.txt and the 10_late_drift log.
Part B (--synthetic, --viton; CPU): synthetic training-pair examples and the noise-leak illustration.
Part C (--outputs; Colab, needs the Drive outputs): copies the saved comparison grids and builds the
  try-on grid (needs --viton) and the real-photo grid (needs --real; uses SAM for the ground truth).

    # laptop (A + B)
    python scripts/13_web_figures.py --out docs/assets --synthetic data/synthetic/procedural_test --viton VITON-HD
    # Colab (C), then download the folder into docs/assets
    python scripts/13_web_figures.py --out {WORK}/web_assets --outputs {WORK}/outputs --viton {GC}/VITON-HD --real {GC}/data/real --skip-charts
Example images are chosen by position (first N), never by result.
"""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="docs/assets")
ap.add_argument("--synthetic")
ap.add_argument("--viton")
ap.add_argument("--outputs")
ap.add_argument("--real")
ap.add_argument("--skip-charts", action="store_true")
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
ZS, OURS, GOOD = "#9aa0a6", "#1f6feb", "#1a7f37"


def save(fig, name):
    fig.savefig(out / name, dpi=150, bbox_inches="tight")
    print("wrote", out / name)


def grid(rows, titles, cell=220, name=None):
    from garmentcanon.utils.common import image_grid
    g = image_grid(rows, titles, cell=cell)
    g.save(out / name, quality=90)
    print("wrote", out / name)


# ------------------------------------------------------------------ A. charts
if not a.skip_charts:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # A1. SD v1 noise schedule: how much of the clean image survives at each timestep
    b = np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2
    s = np.sqrt(np.cumprod(1 - b))
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(np.arange(1000), s, color=OURS)
    ax.plot([950, 999], s[[950, 999]], "o", color="#cf222e")
    ax.text(560, 0.55, f"t = 950: {s[950]:.3f}\nt = 999: {s[999]:.3f}\n7-9% of the clean image\nis still in the 'noise'",
            color="#cf222e", fontsize=9)
    ax.set_xlabel("timestep t"); ax.set_ylabel("signal kept, sqrt(ᾱ_t)")
    ax.set_title("Stable Diffusion v1 never reaches pure noise")
    save(fig, "noise_schedule.png"); plt.close(fig)

    # A2. the failure and the fix: LPIPS on the first 20 synthetic test images
    labels = ["zero-shot", "old\nlr 1e-4\nstep 500", "old\nlr 1e-5\nstep 300", "old\nlr 1e-5\nstep 3000",
              "fix\nstep 500", "fix\nstep 750", "fix\nstep 1000"]
    vals = [0.288, 0.656, 0.291, 0.615, 0.2762, 0.3029, 0.3457]
    cols = [ZS, "#cf222e", "#cf222e", "#cf222e", OURS, "#79a8f2", "#79a8f2"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bar(range(len(vals)), vals, color=cols)
    ax.axhline(0.288, color=ZS, ls="--", lw=1)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(vals)), labels, fontsize=8)
    ax.set_ylabel("LPIPS (lower = better)")
    ax.set_title("First 20 test images: plain fine-tuning (red) breaks the model;\npyramid noise + frozen adapter (blue) beats zero-shot at step 500", fontsize=10)
    save(fig, "failure_and_fix.png"); plt.close(fig)

    # A3. overshoot: LPIPS change vs zero-shot (test images 100-119) at full and half LoRA strength
    fig, ax = plt.subplots(figsize=(6.3, 3))
    steps = [500, 750, 1000]
    ax.plot(steps, [0.0008, -0.0037, 0.0236], "o-", color="#cf222e", label="LoRA scale 1.0 (as trained)")
    ax.plot(steps, [-0.0019, -0.0030, -0.0038], "o-", color=OURS, label="LoRA scale 0.5 (update halved)")
    ax.axhline(0, color=ZS, lw=1, ls="--")
    ax.set_xticks(steps); ax.set_xlabel("training step"); ax.set_ylabel("LPIPS minus zero-shot\n(below 0 = better)")
    ax.set_title("Later checkpoints overshoot; halving the update recovers them")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "overshoot.png"); plt.close(fig)

    # A4. headline effects: % improvement (right = better) with 95% bootstrap CI, synthetic vs real
    def rel(base, d, lo, hi, lower_better):
        f = -100 / base if lower_better else 100 / base
        v = sorted([lo * f, hi * f])
        return d * f, v[0], v[1]
    rows = [("SSIM", 0.7671, .0218, .0192, .0243, 0.7715, .0187, .0107, .0282, False),
            ("LPIPS", 0.2866, -.0092, -.0120, -.0064, 0.3784, -.0122, -.0224, -.0039, True),
            ("DISTS", 0.2528, -.0019, -.0033, -.0005, 0.2979, -.0053, -.0104, -.0006, True)]
    fig, ax = plt.subplots(figsize=(6.5, 3))
    for i, (m, b1, d1, l1, h1, b2, d2, l2, h2, lb) in enumerate(rows):
        for k, (bb, dd, ll, hh, c, lab) in enumerate([(b1, d1, l1, h1, OURS, "synthetic, n = 1,000"),
                                                       (b2, d2, l2, h2, GOOD, "real photos, n = 90")]):
            v, lo, hi = rel(bb, dd, ll, hh, lb)
            y = i + (0.15 if k == 0 else -0.15)
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="o", color=c, capsize=3, label=lab if i == 0 else None)
    ax.axvline(0, color=ZS, ls="--", lw=1)
    ax.set_yticks(range(3), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xlabel("improvement over zero-shot, % (right = better), 95% CI")
    ax.set_title("Fine-tuned vs zero-shot: same-size gains on synthetic and real photos")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "effects_synthetic_vs_real.png"); plt.close(fig)

    # A5. real photos by state
    st = {"crumpled": [(0.7752, .0218, .0087, .0380, False), (0.3778, -.0131, -.0332, .0038, True), (0.3002, -.0064, -.0178, .0038, True)],
          "folded": [(0.7766, .0100, .0016, .0218, False), (0.3796, -.0045, -.0119, .0012, True), (0.3008, -.0010, -.0065, .0041, True)],
          "hanging": [(0.7629, .0244, .0077, .0446, False), (0.3778, -.0192, -.0414, -.0029, True), (0.2927, -.0084, -.0179, -.0009, True)]}
    colors = {"crumpled": "#bf8700", "folded": "#8250df", "hanging": GOOD}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, m in enumerate(["SSIM", "LPIPS", "DISTS"]):
        for k, (name, vals_) in enumerate(st.items()):
            bb, dd, ll, hh, lb = vals_[i]
            v, lo, hi = rel(bb, dd, ll, hh, lb)
            ax.errorbar(v, i + (k - 1) * 0.22, xerr=[[v - lo], [hi - v]], fmt="o", color=colors[name], capsize=3,
                        label=f"{name} (n = 30)" if i == 0 else None)
    ax.axvline(0, color=ZS, ls="--", lw=1)
    ax.set_yticks(range(3), ["SSIM", "LPIPS", "DISTS"]); ax.invert_yaxis()
    ax.set_xlabel("improvement over zero-shot, % (right = better), 95% CI")
    ax.set_title("Real photos by state (hanging was never in the training data)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "real_by_state.png"); plt.close(fig)

    # A6. try-on: share of the crumpling loss won back ("gap closed" = (raw - model) / (raw - clean))
    ms = ["LPIPS", "DISTS", "SSIM", "in-mask LPIPS", "in-mask L1"]
    z, o = [0.63, 0.76, 0.59, 0.50, 0.55], [0.78, 0.94, 0.61, 0.61, 0.63]
    x = np.arange(len(ms))
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.bar(x - 0.2, z, 0.4, color=ZS, label="zero-shot canonicalization")
    ax.bar(x + 0.2, o, 0.4, color=OURS, label="ours (fine-tuned)")
    for i in range(len(ms)):
        ax.text(x[i] - 0.2, z[i] + 0.02, f"{z[i]:.2f}", ha="center", fontsize=8)
        ax.text(x[i] + 0.2, o[i] + 0.02, f"{o[i]:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x, ms, fontsize=9); ax.set_ylim(0, 1.1)
    ax.set_ylabel("gap closed (1 = as good\nas the catalog image)")
    ax.set_title("CatVTON try-on, 50 pairs: canonicalizing first recovers most of the loss")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "tryon_gap_closed.png"); plt.close(fig)

    # A7. visible vs hidden colour error on synthetic (L1, lower = better)
    fig, ax = plt.subplots(figsize=(4.5, 3))
    ax.bar([-0.2, 0.8], [0.2104, 0.2636], 0.4, color=ZS, label="zero-shot")
    ax.bar([0.2, 1.2], [0.1645, 0.2189], 0.4, color=OURS, label="ours")
    for xx, v in zip([-0.2, 0.8, 0.2, 1.2], [0.2104, 0.2636, 0.1645, 0.2189]):
        ax.text(xx, v + 0.004, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks([0, 1], ["visible parts\n(copy)", "hidden parts\n(guess)"])
    ax.set_ylabel("colour error L1 (lower = better)")
    ax.set_title("Synthetic, n = 1,000: -22% / -17%")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "visible_hidden_l1.png"); plt.close(fig)

# ------------------------------------------------------------------ B. synthetic examples + leak illustration
if a.synthetic:
    import json
    import cv2
    root = Path(a.synthetic)
    man = [json.loads(l) for l in open(root / "manifest.jsonl") if l.strip()]
    rows, seen = [], {"crumpled": 0, "folded": 0}
    for r in man:                                    # first 3 crumpled + first 3 folded, by position
        if seen.get(r["state"], 9) < 3:
            seen[r["state"]] += 1
            rows.append([Image.open(root / r["input"]), Image.open(root / r["target"])])
    rows2 = [rows[i] + rows[i + 1] for i in range(0, len(rows), 2)]
    grid(rows2, ["synthetic input", "true catalog", "synthetic input", "true catalog"], cell=200,
         name="synthetic_pairs.jpg")

    # leak illustration in pixel space (the real leak lives in the 64x64 latent; same idea)
    tgt = Image.open(root / man[0]["target"]).convert("RGB").resize((256, 256))
    x = np.asarray(tgt, np.float32) / 127.5 - 1
    rng = np.random.default_rng(0)
    sa = np.sqrt(np.cumprod(1 - np.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000) ** 2))[950]

    def pyramid(shape, disc=0.8, levels=4):
        h, w, c = shape
        e = rng.standard_normal(shape)
        for i in range(1, levels + 1):
            lo = rng.standard_normal((max(h >> i, 1), max(w >> i, 1), c)).astype(np.float32)
            e = e + cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR) * disc ** i
        return e / e.std()
    cols = []
    for name, eps in (("Gaussian noise", rng.standard_normal(x.shape)), ("pyramid noise", pyramid(x.shape))):
        z = sa * x + np.sqrt(1 - sa ** 2) * eps
        blur = cv2.GaussianBlur(z.astype(np.float32), (0, 0), 12)
        blur = (blur - blur.mean()) / (blur.std() + 1e-6)
        to_img = lambda v: Image.fromarray(np.clip((v - v.min()) / (v.max() - v.min() + 1e-6) * 255, 0, 255).astype(np.uint8))
        cols += [to_img(z.mean(-1)), to_img(blur.mean(-1))]
    grid([[tgt] + cols], ["target", "t=950, Gaussian", "...blurred", "t=950, pyramid", "...blurred"], cell=200,
         name="leak_illustration.jpg")

    for f in ("crumple_demo.png", "visibility_demo.png"):
        if Path("assets", f).exists():
            shutil.copy(Path("assets", f), out / f)

# ------------------------------------------------------------------ C. results from the Drive outputs (Colab)
if a.outputs:
    O = Path(a.outputs)
    for src, dst in [("compare4_zs_vs_step500.jpg", "compare4_synthetic.jpg"),
                     ("late_drift/late_drift.jpg", "late_drift_grid.jpg"),
                     ("shape_test/start_test_finetuned.jpg", "donor_test_old.jpg"),      # 07 on the old recipe
                     ("shape_test/start_test_zero-shot.jpg", "donor_test_zeroshot.jpg")]:
        if (O / src).exists():
            shutil.copy(O / src, out / dst); print("copied", dst)
    for p in sorted(O.glob("shape_test*/start_test_*.jpg")):
        shutil.copy(p, out / f"{p.parent.name}_{p.name}"); print("copied", p.name)
    if (O / "real_gt_preview.jpg").exists():
        im = Image.open(O / "real_gt_preview.jpg"); im.thumbnail((1400, 99999))
        im.save(out / "real_gt_preview_small.jpg", quality=85); print("wrote real_gt_preview_small.jpg")

    R = O / "tryon20"
    if a.viton and (R / "raw_inputs").exists():
        V = Path(a.viton) / "test"
        tag = "pyr_frozen_lr5e5-step_500"
        rows = []
        for f in sorted((R / "raw_inputs").glob("*.jpg"))[:12]:
            k = f.stem
            need = [V / "image" / f"{k}.jpg", f, R / "raw" / f"{k}.jpg", R / f"canon_{tag}" / f"{k}.jpg",
                    R / f"ours_{tag}" / f"{k}.jpg", V / "cloth" / f"{k}.jpg", R / "clean" / f"{k}.jpg"]
            from garmentcanon.eval.tryon_eval import _is_black      # skip safety-filter placeholders
            if all(p.exists() for p in need) and not any(_is_black(p) for p in need[2:5:2] + need[6:]):
                rows.append([Image.open(p) for p in need])
        rows = rows[:4]
        if rows:
            grid(rows, ["person", "crumpled photo", "try-on: raw", "ours: catalog", "try-on: ours",
                        "true catalog", "try-on: true"], cell=180, name="tryon_grid.jpg")

    if a.real and (O / "real_s500" / "samples").exists():
        os.environ.setdefault("GC_TRIM_CUTOUT", "logo-7")      # same cutout setting as the final eval
        from garmentcanon.data.real_photos import STATES, frame_prediction, index_real_photos, load_rgb, prepare_flat_gt
        idx = index_real_photos(a.real)
        picked = []
        for cat in ("plain", "logo", "print"):                 # first 3 tops of each category, by position
            picked += [g for g in sorted(idx) if g.startswith(cat + "-")][:3]
        rows = []
        for i, gid in enumerate(picked):
            stt = STATES[i % 3]
            zs = O / "real_zs" / "samples" / f"real_{gid}_{stt}.jpg"
            s5 = O / "real_s500" / "samples" / f"real_{gid}_{stt}.jpg"
            if stt in idx[gid] and zs.exists() and s5.exists():
                gt = prepare_flat_gt(load_rgb(idx[gid]["flat"]), gid)[0]
                fr = lambda p: Image.fromarray(frame_prediction(np.array(Image.open(p).convert("RGB"))))
                rows.append([Image.fromarray(load_rgb(idx[gid][stt])), Image.fromarray(gt), fr(zs), fr(s5)])
                print(gid, stt)
        if rows:
            grid(rows, ["real photo", "ground truth (flat)", "zero-shot", "ours"], cell=220, name="real_grid.jpg")
print("done")
