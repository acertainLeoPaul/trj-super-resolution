"""Vimeo-90K falsification sweep, rebuilt cleanly.

Rationale for a rewrite rather than another patch: the previous module accumulated
five failed launches, and one of them silently reused a non-shuffled checkpoint
under a shuffled filename. Two structural changes fix that class of bug:

* every job is an independent Modal call, so no parent loop can be orphaned;
* each checkpoint stores its own (tag, seed, ratio, shuffle) and loading verifies
  it against the request, so a mismatched file fails loudly instead of silently.

    modal run vimeo2.py::launch
    modal run vimeo2.py::collect
"""

import os

import modal

from train import MINUTES

DATA = "/data"
CKPT = "/ckpt"
CLIPS = os.path.join(DATA, "vimeo_6000_128.pt")

app = modal.App("jacsr-vimeo2")
data_vol = modal.Volume.from_name("jacsr-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("jacsr-ckpt", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("torch==2.10.0", "torchvision==0.25.0", "numpy", "pillow", "datasets")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("model", "loss", "temporal", "train")
)

CONFIGS = [
    ("noTRJ", 0.0, False),
    ("trj15", 0.15, False),
    ("trj30", 0.30, False),
    ("shuf_noTRJ", 0.0, True),
    ("shuf_trj30", 0.30, True),
]


def ckpt_path(tag: str, seed: int, shuffle: bool, misalign: bool = False) -> str:
    return os.path.join(CKPT, f"vm2_{tag}_{int(shuffle)}{int(misalign)}_s{seed}.pt")


# ------------------------------------------------------------------ data ops


def shift_frames(t, max_shift=6):
    """Displace each sample's spatial content by a random offset.

    Simulates imperfect temporal registration (the analogue of a bad motion
    vector field for a model that consumes pixels rather than MVs). Wrapped
    content is zeroed rather than left to reappear on the opposite edge, so the
    shift never invents plausible-looking structure.
    """
    import torch

    b, c, h, w = t.shape
    out = torch.empty_like(t)
    dev = t.device
    for i in range(b):
        dy = int(torch.randint(-max_shift, max_shift + 1, (1,), device=dev))
        dx = int(torch.randint(-max_shift, max_shift + 1, (1,), device=dev))
        s = torch.roll(t[i], shifts=(dy, dx), dims=(1, 2))
        if dy > 0:
            s[:, :dy, :] = 0
        elif dy < 0:
            s[:, dy:, :] = 0
        if dx > 0:
            s[:, :, :dx] = 0
        elif dx < 0:
            s[:, :, dx:] = 0
        out[i] = s
    return out


def make_batch(clips, idx, scale, peak, shuffle_neighbours, misalign=False):
    import torch

    from train import degrade

    clean = clips[idx].to("cuda").float() / 255.0  # [B, 3, 3, H, W]
    b = clean.shape[0]
    prev_c, next_c = clean[:, 0], clean[:, 2]
    if misalign:
        prev_c, next_c = shift_frames(prev_c), shift_frames(next_c)
    centre = degrade(clean[:, 1], scale, peak=peak)
    prev = degrade(prev_c, scale, peak=peak)
    nxt = degrade(next_c, scale, peak=peak)
    if shuffle_neighbours:
        perm = torch.randperm(b, device=clean.device)
        prev = degrade(clean[perm, 0], scale, peak=peak)
        nxt = degrade(clean[perm, 2], scale, peak=peak)
    return torch.cat([prev, centre, nxt], dim=1), clean[:, 1]


def evaluate(model, clips, scale=2, n=256, peak_train=60, shuffle_neighbours=False, misalign=False):
    import math

    import torch

    model.eval()
    out = {}
    with torch.no_grad():
        idx = torch.arange(min(n, clips.shape[0]))
        for name, p in [("clean", None), ("noisy", peak_train), ("ood_heavy", 6), ("ood_light", 200)]:
            x, c = make_batch(clips, idx, scale, p, shuffle_neighbours, misalign)
            pred = model(x).clamp(0, 1)
            mse = float(torch.mean((pred - c) ** 2))
            out[f"psnr_{name}"] = round(10 * math.log10(1 / max(mse, 1e-10)), 3)
    model.train()
    return out


# ------------------------------------------------------------------- workers


@app.function(image=image, gpu="A100", volumes={DATA: data_vol, CKPT: ckpt_vol}, timeout=25 * MINUTES)
def job(tag: str, ratio: float, seed: int, steps: int = 2400, warmup: int = 500,
        batch: int = 24, scale: int = 2, peak: int = 60, shuffle: bool = False,
        misalign: bool = False) -> dict:
    import torch
    import torch.nn.functional as F

    from temporal import TemporalSRNet, spatial_mask, trj_penalty
    from train import _gnorm, degrade  # noqa: F401

    torch.manual_seed(seed)
    clips = torch.load(CLIPS, map_location="cpu")
    n = clips.shape[0]

    meta = {"tag": tag, "seed": seed, "ratio": ratio, "shuffle": shuffle, "misalign": misalign}
    path = ckpt_path(tag, seed, shuffle, misalign)

    model = TemporalSRNet(scale=scale, width=48, blocks=6).cuda()
    reused = False

    # import a pre-rewrite checkpoint, but only if it really is this condition
    legacy = os.path.join(CKPT, f"vimeo_{tag}_s{seed}.pt")
    if not os.path.exists(path) and not shuffle and not misalign and os.path.exists(legacy):
        path = legacy
    if os.path.exists(path):
        blob = torch.load(path, map_location="cuda")
        state = blob.get("model", blob.get("state_dict", blob))
        stored = blob.get("meta") if isinstance(blob, dict) else None
        if stored is not None:
            mism = [k for k in meta if stored.get(k) != meta[k]]
            if mism:
                raise RuntimeError(f"checkpoint {path} metadata mismatch on {mism}: {stored} vs {meta}")
        model.load_state_dict(state)
        reused = True
        met = evaluate(model, clips, scale, shuffle_neighbours=shuffle, misalign=misalign)
        return {**met, **meta, "reused": True}

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    ema = None

    for step in range(steps):
        idx = torch.randint(0, n, (batch,))
        x, clean = make_batch(clips, idx, scale, peak, shuffle, misalign)
        rec = F.mse_loss(model(x), clean)
        gamma = 0.0
        if ratio > 0 and step >= warmup:
            mask = spatial_mask(x[:, 3:6])
            pen = trj_penalty(model, x, mask, include_centre=True) / x[0].numel()
            nr, np_ = _gnorm(rec, params), _gnorm(pen, params)
            if nr is not None and np_ is not None and float(np_) > 1e-12:
                raw = min(float(ratio * (nr / np_)), 1e4)
                ema = raw if ema is None else 0.95 * ema + 0.05 * raw
                gamma = ema
                rec = rec + ema * pen
        opt.zero_grad(set_to_none=True)
        rec.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 600 == 0:
            print(f"  [{tag} s{seed}] step {step} gamma {gamma:.3e}", flush=True)

    met = evaluate(model, clips, scale, shuffle_neighbours=shuffle, misalign=misalign)
    torch.save({"model": model.state_dict(), "meta": meta}, ckpt_path(tag, seed, shuffle, misalign))
    ckpt_vol.commit()
    print(f"{tag} s{seed}: clean {met['psnr_clean']:.3f} ood {met['psnr_ood_heavy']:.3f}", flush=True)
    return {**met, **meta, "reused": reused}


@app.function(image=image, volumes={DATA: data_vol, CKPT: ckpt_vol}, timeout=15 * MINUTES)
def collect() -> dict:
    import statistics as st

    import torch

    out = {}
    for tag, ratio, shuffle in CONFIGS:
        rows = []
        for seed in range(3):
            p = ckpt_path(tag, seed, shuffle)
            if not os.path.exists(p):
                continue
            blob = torch.load(p, map_location="cpu")
            meta = blob.get("meta", {})
            rows.append({"seed": seed, "has_meta": bool(meta)})
        out[tag] = rows
    return out


@app.local_entrypoint()
def launch(seeds: int = 3, steps: int = 2400):
    ids = []
    for tag, ratio, shuffle in CONFIGS:
        for s in range(seeds):
            call = job.spawn(tag=tag, ratio=ratio, seed=s, steps=steps, shuffle=shuffle)
            ids.append((tag, s, call.object_id))
            print(f"spawned {tag} s{s}: {call.object_id}")
    return ids


@app.local_entrypoint()
def debug_spawn():
    import modal
    import traceback
    c = job.spawn(tag="noTRJ", ratio=0.0, seed=0, steps=1, shuffle=False)
    print("call id:", c.object_id)
    try:
        print("RESULT:", c.get(timeout=300))
    except Exception:
        traceback.print_exc()


@app.function(image=image, gpu="A100", volumes={DATA: data_vol, CKPT: ckpt_vol}, timeout=30 * MINUTES)
def score_all() -> dict:
    """Score every vm2 checkpoint from disk, independent of which jobs finished."""
    import glob
    import statistics as st

    import torch

    from temporal import TemporalSRNet

    clips = torch.load(CLIPS, map_location="cpu")
    out = {}
    seen = set()
    files = sorted(glob.glob(os.path.join(CKPT, "vm2_*.pt"))) + sorted(
        glob.glob(os.path.join(CKPT, "vimeo_*.pt"))
    )
    for p in files:
        blob = torch.load(p, map_location="cuda")
        if isinstance(blob, dict) and "meta" in blob:
            meta, state = blob["meta"], blob["model"]
        else:
            # legacy files carry no metadata; derive the condition from the name
            # (the contaminated vimeo_shuf_* file was already deleted)
            name = os.path.basename(p)[len("vimeo_"):-3]
            tag, _, seed = name.rpartition("_s")
            if "shuf" in tag:
                continue
            meta = {"tag": tag, "shuffle": False, "seed": int(seed)}
            state = blob.get("state_dict", blob) if isinstance(blob, dict) else blob
        key = (meta["tag"], meta["seed"])
        if key in seen:
            continue
        seen.add(key)
        m = TemporalSRNet(scale=2, width=48, blocks=6).cuda()
        m.load_state_dict(state)
        met = evaluate(m, clips, shuffle_neighbours=meta["shuffle"],
                       misalign=meta.get("misalign", False))
        out.setdefault(meta["tag"], []).append(met)
    summary = {}
    for tag, rows in out.items():
        summary[tag] = {
            "n": len(rows),
            "clean": round(st.mean(r["psnr_clean"] for r in rows), 3),
            "noisy": round(st.mean(r["psnr_noisy"] for r in rows), 3),
            "ood_heavy": round(st.mean(r["psnr_ood_heavy"] for r in rows), 3),
            "sd": round(st.stdev([r["psnr_ood_heavy"] for r in rows]), 3) if len(rows) > 1 else None,
        }
    return summary


@app.local_entrypoint()
def score():
    res = score_all.remote()
    print()
    print(f"{'config':<14}{'n':>3}{'clean':>9}{'noisy':>9}{'ood_hv':>9}{'sd':>8}")
    for k, v in sorted(res.items()):
        sd = f"{v['sd']:.3f}" if v["sd"] is not None else "-"
        print(f"{k:<14}{v['n']:>3}{v['clean']:>9.3f}{v['noisy']:>9.3f}{v['ood_heavy']:>9.3f}{sd:>8}")


@app.local_entrypoint()
def misaligned(seeds: int = 3, steps: int = 2400):
    """Temporal context that is spatially wrong: the analogue of bad MVs."""
    job_fn = modal.Function.from_name("jacsr-vimeo2", "job")
    ids = []
    for tag, ratio in [("misal_noTRJ", 0.0), ("misal_trj30", 0.30)]:
        for s in range(seeds):
            c = job_fn.spawn(tag=tag, ratio=ratio, seed=s, steps=steps, misalign=True)
            ids.append((tag, s, c.object_id))
            print(f"spawned {tag} s{s}: {c.object_id}")
    return ids


@app.function(image=image, gpu="A100", volumes={DATA: data_vol}, timeout=10 * MINUTES)
def check_shift():
    """Confirm the shift actually perturbs frames, and by a plausible amount."""
    import torch

    clips = torch.load(CLIPS, map_location="cpu")
    clean = clips[:8].to("cuda").float() / 255.0
    prev = clean[:, 0]
    shifted = shift_frames(prev, max_shift=6)
    delta = (shifted - prev).abs().mean().item()
    zeroed = (shifted == 0).float().mean().item()
    # also measure the natural adjacent-frame difference for scale
    natural = (clean[:, 0] - clean[:, 1]).abs().mean().item()
    return {
        "shift_delta": round(delta, 4),
        "natural_neighbour_delta": round(natural, 4),
        "fraction_zeroed": round(zeroed, 4),
    }


@app.local_entrypoint()
def shift_report():
    print(check_shift.remote())
