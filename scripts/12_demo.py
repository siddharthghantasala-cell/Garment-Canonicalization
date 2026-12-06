"""Live demo (Tier 3): casual garment photo -> catalog image -> virtual try-on.

    pip install gradio
    python scripts/12_demo.py --ckpt runs/pyr_frozen_lr5e5/step_500.pt --viton VITON-HD --real data/real --share

--share prints a public gradio.live link (valid while the process runs, up to 72 h): open it on any
device, e.g. the laptop used for the presentation. On Colab, keep the cell running.

What the page does
  1. Canonicalize: the uploaded photo goes through TryOffDiff twice, zero-shot and fine-tuned, with
     the same seed, so the two outputs differ only by the fine-tuning. One model is loaded: zero-shot
     = LoRA scale 0. That is exactly zero-shot only because the final run froze the adapter
     (adapter_lr_mult=0); for a checkpoint with a trained adapter the script warns.
  2. Try on (optional): pick a person from the VITON-HD test set (their try-on masks ship with the
     dataset, so no person segmentation is needed); CatVTON dresses them in the fine-tuned output and,
     for comparison, in the raw photo. CatVTON loads on the first try-on click (~1 min).
Timing on a Colab T4: ~10-20 s for step 1, ~50 s per try-on at 20 CatVTON steps.
"""
import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True, help="fine-tuned checkpoint (final model: step_500.pt)")
ap.add_argument("--viton", help="VITON-HD root with test/image and test/agnostic-mask (enables try-on)")
ap.add_argument("--real", help="folder of real photos (data/real) offered as clickable examples")
ap.add_argument("--persons", type=int, default=16, help="how many VITON-HD people to offer")
ap.add_argument("--share", action="store_true", help="public gradio.live link")
ap.add_argument("--port", type=int, default=7860)
a = ap.parse_args()

import gradio as gr  # noqa: E402  (after argparse so --help works without gradio)

from garmentcanon.models.components import load_finetuned  # noqa: E402
from garmentcanon.models.tryoffdiff import TryOffDiffRunner  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = TryOffDiffRunner(dev)
st = torch.load(a.ckpt, map_location="cpu", weights_only=False)
if st["cfg"].get("adapter_lr_mult", 1) != 0:
    print("[warn] this checkpoint trained the adapter: LoRA scale 0 is NOT exactly zero-shot")
load_finetuned(model.c.net, a.ckpt)
model.c.net.eval()
STEP = st.get("step")


def set_lora_scale(s: float):
    """W = W0 + s * (B @ A) in every LoRA layer: s=0 is the base model, s=1 the fine-tuned one."""
    for m in model.c.net.unet.modules():
        if hasattr(m, "lora_A") and "default" in getattr(m, "scaling", {}):
            if not hasattr(m, "_s0"):
                m._s0 = m.scaling["default"]
            m.scaling["default"] = m._s0 * s


def canonicalize(photo, seed, steps):
    if photo is None:
        raise gr.Error("Upload a garment photo first (or click an example).")
    photo = ImageOps.exif_transpose(photo).convert("RGB")
    t0 = time.time()
    outs = []
    for s in (0.0, 1.0):
        set_lora_scale(s)
        outs.append(model([photo], steps=int(steps), guidance=2.0, seed=int(seed))[0])
    set_lora_scale(1.0)
    return outs[0], outs[1], outs[1], f"Canonicalized in {time.time() - t0:.0f} s (seed {int(seed)})."


# ---------------------------------------------------------------- try-on
persons = []
if a.viton:
    img_dir, mask_dir = Path(a.viton) / "test" / "image", Path(a.viton) / "test" / "agnostic-mask"
    for p in sorted(img_dir.glob("*.jpg")):
        if (mask_dir / f"{p.stem}_mask.png").exists():
            persons.append((p, mask_dir / f"{p.stem}_mask.png"))
        if len(persons) >= a.persons:
            break
_vton = None


def tryon(raw_photo, canon, person_idx, also_raw, vton_steps):
    global _vton
    if not persons:
        raise gr.Error("Start the demo with --viton to enable try-on.")
    if canon is None:
        raise gr.Error("Canonicalize a photo first.")
    if person_idx is None:
        raise gr.Error("Click a person first.")
    if _vton is None:
        from garmentcanon.models.catvton import CatVTONRunner
        _vton = CatVTONRunner(dev)
    t0 = time.time()
    pp, mp = persons[person_idx]
    person, mask = Image.open(pp).convert("RGB"), Image.open(mp).convert("L")
    ours = _vton(person, canon, mask, steps=int(vton_steps))
    raw = _vton(person, ImageOps.exif_transpose(raw_photo).convert("RGB"), mask,
                steps=int(vton_steps)) if also_raw and raw_photo is not None else None
    return ours, raw, f"Try-on done in {time.time() - t0:.0f} s."


# ---------------------------------------------------------------- page
examples = []
if a.real:
    from garmentcanon.data.real_photos import STATES, index_real_photos
    for gid, s in index_real_photos(a.real).items():      # one photo per top, cycling through the states
        st_ = STATES[len(examples) % len(STATES)]
        if st_ in s:
            examples.append(str(s[st_]))

with gr.Blocks(title="Garment canonicalization") as demo:
    gr.Markdown("# Garment canonicalization\nA casual photo of a crumpled, folded or hanging top -> "
                "the clean catalog image virtual try-on needs. Left: TryOffDiff zero-shot. "
                f"Right: our LoRA fine-tune (step {STEP}), same seed.")
    with gr.Row():
        photo = gr.Image(type="pil", label="Your garment photo", height=360)
        zs_out = gr.Image(label="Zero-shot TryOffDiff", height=360)
        ft_out = gr.Image(label="Ours (fine-tuned)", height=360)
    with gr.Row():
        seed = gr.Number(value=0, precision=0, label="Seed")
        steps = gr.Slider(10, 50, value=20, step=5, label="Sampling steps")
        go = gr.Button("Canonicalize", variant="primary")
    status = gr.Markdown()
    if examples:
        gr.Examples(examples=examples, inputs=photo, label="Real photos from our test set", examples_per_page=12)
    canon_state, person_state = gr.State(), gr.State()
    go.click(canonicalize, [photo, seed, steps], [zs_out, ft_out, canon_state, status])

    if persons:
        gr.Markdown("## Try it on\nClick a person, then **Try on**.")
        gallery = gr.Gallery(value=[str(p) for p, _ in persons], columns=8, height=220,
                             allow_preview=False, label="People (VITON-HD test set)")
        picked = gr.Markdown("No person selected.")

        def pick(evt: gr.SelectData):
            return evt.index, f"Selected person {evt.index + 1}."
        gallery.select(pick, None, [person_state, picked])
        with gr.Row():
            also_raw = gr.Checkbox(value=True, label="Also try on the raw photo, for comparison (+~50 s)")
            vton_steps = gr.Slider(10, 50, value=20, step=5, label="Try-on steps")
            go2 = gr.Button("Try on", variant="primary")
        with gr.Row():
            ours_vt = gr.Image(label="Try-on with our catalog image", height=420)
            raw_vt = gr.Image(label="Try-on with the raw photo", height=420)
        status2 = gr.Markdown()
        go2.click(tryon, [photo, canon_state, person_state, also_raw, vton_steps], [ours_vt, raw_vt, status2])

demo.queue(default_concurrency_limit=1).launch(share=a.share, server_port=a.port)
