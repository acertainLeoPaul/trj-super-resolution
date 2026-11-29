"""Falsification test on real video motion (Vimeo-90K).

The CIFAR and static-scene experiments build a frame stack by degrading one
image three times with independent noise. That tests cross-frame sensitivity,
but the "neighbours" carry no genuine motion information, so it is a favourable
case for a penalty that suppresses cross-frame dependence.

Vimeo-90K supplies 7-frame clips of real motion. If the TRJ penalty still helps
here, the claim generalises; if it degrades real-video PSNR, that is a scope
limit the report must state.

    modal run vimeo.py::probe        # inspect the mirror's structure
    modal run vimeo.py::run          # falsification sweep
"""

import os

import modal

from train import MINUTES

DATA = "/data"
CKPT = "/ckpt"

app = modal.App("jacsr-vimeo")
data_vol = modal.Volume.from_name("jacsr-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("jacsr-ckpt", create_if_missing=True)

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "torch==2.10.0",
        "torchvision==0.25.0",
        "numpy",
        "pillow",
        "pyarrow",
        "datasets",
        "huggingface-hub",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_python_source("model", "loss", "temporal", "train", "bench")
)

TRIPLET_REPO = "danjacobellis/vimeo90k_triplet"


@app.function(image=image, volumes={DATA: data_vol}, timeout=30 * MINUTES, cpu=8)
def probe() -> dict:
    """Find out what the mirror actually stores before committing to a pipeline."""
    import io

    import numpy as np
    import torch
    from datasets import load_dataset
    from PIL import Image

    ds = load_dataset(TRIPLET_REPO, split="train", streaming=True)
    row = next(iter(ds))
    out = {"keys": list(row.keys())}
    print("keys:", out["keys"], flush=True)

    for k, v in row.items():
        if hasattr(v, "size") and hasattr(v, "mode"):
            arr = np.asarray(v.convert("RGB"))
            out[k] = {"kind": "PIL", "size": v.size, "mode": v.mode, "shape": arr.shape}
        elif isinstance(v, (list, tuple)) and v and hasattr(v[0], "size"):
            out[k] = {"kind": "list[PIL]", "n": len(v), "size": v[0].size}
        else:
            out[k] = {"kind": type(v).__name__, "preview": str(v)[:80]}
        print(f"  {k}: {out[k]}", flush=True)
    return out


@app.function(image=image, volumes={DATA: data_vol}, timeout=90 * MINUTES, cpu=16)
def cache_clips(limit: int = 6000, size: int = 128) -> dict:
    """Cache real consecutive frame triples.

    The mirror stores one frame per row, three rows per group (sharing a label),
    and within a group adjacent frames differ by ~0.059 MAD — genuine motion.
    Frames repeat across neighbouring groups, so we take every group once.
    """
    import numpy as np
    import torch
    from datasets import load_dataset
    from PIL import Image

    dest = os.path.join(DATA, f"vimeo_{limit}_{size}.pt")
    if os.path.exists(dest):
        t = torch.load(dest, map_location="cpu")
        return {"clips": int(t.shape[0]), "shape": list(t.shape), "cached": True}

    ds = load_dataset(TRIPLET_REPO, split="train", streaming=True)

    def to_tensor(img, size):
        w, h = img.size
        s = min(w, h)
        left, top = (w - s) // 2, (h - s) // 2
        img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
        return torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.uint8)).permute(2, 0, 1)

    clips, group, last = [], [], None
    for row in ds:
        lbl = row["label"]
        if last is not None and lbl != last:
            if len(group) >= 3:
                clips.append(torch.stack([to_tensor(g, size) for g in group[:3]]))
            group = []
            if len(clips) >= limit:
                break
        group.append(row["image"])
        last = lbl

    if not clips:
        raise RuntimeError("no clips parsed; schema assumptions wrong")

    t = torch.stack(clips).contiguous()
    torch.save(t, dest)
    data_vol.commit()
    return {"clips": int(t.shape[0]), "shape": list(t.shape), "cached": False}


@app.function(image=image, timeout=30 * MINUTES, cpu=8)
def probe_consecutive(n: int = 9) -> dict:
    """Are consecutive rows a triplet, or is each row one frame of a 7-frame clip?

    219,573 rows = 3 x 73,191, the Vimeo-90K-T triplet count, which suggests
    three consecutive rows form one triplet. This checks that numerically:
    consecutive frames should be far more similar than frames 3 apart.
    """
    import numpy as np
    from datasets import load_dataset

    ds = load_dataset(TRIPLET_REPO, split="train", streaming=True)
    imgs = []
    for i, row in enumerate(ds):
        if i >= n:
            break
        imgs.append(np.asarray(row["image"].convert("RGB"), dtype=np.float32) / 255.0)
        print(f"row {i}: shape={imgs[-1].shape} label={row['label']}", flush=True)

    def mad(a, b):
        return float(np.abs(a - b).mean())

    print()
    print("adjacent (i, i+1):", flush=True)
    for i in range(len(imgs) - 1):
        print(f"  {i}->{i+1}: {mad(imgs[i], imgs[i+1]):.4f}", flush=True)
    print()
    print("skip-2 (i, i+2):", flush=True)
    for i in range(len(imgs) - 2):
        print(f"  {i}->{i+2}: {mad(imgs[i], imgs[i+2]):.4f}", flush=True)
    return {"rows": len(imgs)}


@app.local_entrypoint()
def probe_run():
    out = probe.remote()
    print(out)


def vimeo_triple_batch(clips, idx, scale, device, peak, shuffle_neighbours=False):
    """Degrade each frame of a real clip independently, as a temporal stack.

    shuffle_neighbours replaces x_{t-1} and x_{t+1} with frames from other clips,
    which keeps the noisiness identical but removes motion continuity. Comparing
    against the true stack isolates how much the penalty depends on neighbours
    being informative rather than merely present.
    """
    import torch

    from train import degrade

    clean = clips[idx].to(device).float() / 255.0  # [B,3,3,H,W]
    B = clean.shape[0]
    centre = degrade(clean[:, 1], scale, peak=peak)
    prev = degrade(clean[:, 0], scale, peak=peak)
    nxt = degrade(clean[:, 2], scale, peak=peak)

    if shuffle_neighbours:
        perm = torch.randperm(B, device=device)
        prev = degrade(clean[perm, 0], scale, peak=peak)
        nxt = degrade(clean[perm, 2], scale, peak=peak)

    return torch.cat([prev, centre, nxt], dim=1), clean[:, 1]


def train_vimeo(
    steps=2400,
    warmup=500,
    target_ratio=0.0,
    batch=24,
    scale=2,
    lr=2e-4,
    seed=0,
    log_every=400,
    peak=60,
    shuffle_neighbours=False,
):
    import torch
    import torch.nn.functional as F

    from temporal import TemporalSRNet, spatial_mask, trj_penalty
    from train import _gnorm

    torch.manual_seed(seed)
    clips = torch.load(os.path.join(DATA, "vimeo_6000_128.pt"), map_location="cpu")
    n = clips.shape[0]

    model = TemporalSRNet(scale=scale, width=48, blocks=6).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    ema = None
    for step in range(steps):
        idx = torch.randint(0, n, (batch,))
        x, clean = vimeo_triple_batch(clips, idx, scale, "cuda", peak, shuffle_neighbours)
        rec = F.mse_loss(model(x), clean)
        gamma = 0.0

        if target_ratio > 0 and step >= warmup:
            mask = spatial_mask(x[:, 3:6])
            pen = trj_penalty(model, x, mask, include_centre=True) / x[0].numel()
            nr, npen = _gnorm(rec, params), _gnorm(pen, params)
            if nr is not None and npen is not None and float(npen) > 1e-12:
                raw = min(float(target_ratio * (nr / npen)), 1e4)
                ema = raw if ema is None else 0.95 * ema + 0.05 * raw
                gamma = ema
                rec = rec + ema * pen

        opt.zero_grad(set_to_none=True)
        rec.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % log_every == 0:
            print(f"  step {step} gamma {gamma:.3e}", flush=True)
    return model


def eval_vimeo(model, scale=2, n=256, peak_train=60, shuffle_neighbours=False):
    import torch

    from train import degrade

    clips = torch.load(os.path.join(DATA, "vimeo_6000_128.pt"), map_location="cpu")
    model.eval()
    out = {}
    with torch.no_grad():
        idx = torch.arange(min(n, clips.shape[0]))
        x, clean = vimeo_triple_batch(clips, idx, scale, "cuda", peak_train, shuffle_neighbours)
        for name, p in [("clean", None), ("noisy", peak_train), ("ood_heavy", 6), ("ood_light", 200)]:
            c = clips[idx].to("cuda").float() / 255.0
            xx, cc = vimeo_triple_batch(clips, idx, scale, "cuda", p, shuffle_neighbours)
            pred = model(xx).clamp(0, 1)
            mse = float(torch.mean((pred - cc) ** 2))
            import math as _m

            out[f"psnr_{name}"] = round(10 * _m.log10(1 / max(mse, 1e-10)), 3)
    model.train()
    return out


@app.function(
    image=image,
    gpu="A100",
    volumes={DATA: data_vol, CKPT: ckpt_vol},
    timeout=10 * 60 * MINUTES,
)
def run_config(tag: str, ratio: float, seed: int, steps: int = 2400, shuffle: bool = False) -> dict:
    import torch

    m = train_vimeo(steps=steps, target_ratio=ratio, seed=seed, shuffle_neighbours=shuffle)
    met = eval_vimeo(m, shuffle_neighbours=shuffle)
    met.update({"tag": tag, "ratio": ratio, "seed": seed})
    torch.save(m.state_dict(), os.path.join(CKPT, f"vimeo_{tag}_{int(shuffle)}_s{seed}.pt"))
    ckpt_vol.commit()
    print(
        f"{tag} s{seed}: clean {met['psnr_clean']:.3f} noisy {met['psnr_noisy']:.3f} "
        f"ood {met['psnr_ood_heavy']:.3f}",
        flush=True,
    )
    return met




@app.function(
    image=image,
    gpu="A100",
    volumes={DATA: data_vol, CKPT: ckpt_vol},
    timeout=25 * MINUTES,
)
def run_config_resumable(tag: str, ratio: float, seed: int, steps: int = 2400, shuffle: bool = False) -> dict:
    """Train one configuration unless its checkpoint already exists."""
    import os

    import torch

    from temporal import TemporalSRNet

    path = os.path.join(CKPT, f"vimeo_{tag}_{int(shuffle)}_s{seed}.pt")
    # checkpoints from before the shuffle flag was added to the name
    legacy = os.path.join(CKPT, f"vimeo_{tag}_s{seed}.pt")
    if not os.path.exists(path) and not shuffle and os.path.exists(legacy):
        path = legacy
    if os.path.exists(path):
        m = TemporalSRNet(scale=2, width=48, blocks=6).cuda()
        m.load_state_dict(torch.load(path, map_location="cuda"))
        met = eval_vimeo(m, shuffle_neighbours=shuffle)
        met.update({"tag": tag, "ratio": ratio, "seed": seed, "reused": True})
        print(f"{tag} s{seed}: reused existing checkpoint", flush=True)
        return met

    m = train_vimeo(steps=steps, target_ratio=ratio, seed=seed, shuffle_neighbours=shuffle)
    met = eval_vimeo(m, shuffle_neighbours=shuffle)
    met.update({"tag": tag, "ratio": ratio, "seed": seed, "reused": False})
    torch.save(m.state_dict(), path)
    ckpt_vol.commit()
    print(
        f"{tag} s{seed}: clean {met['psnr_clean']:.3f} noisy {met['psnr_noisy']:.3f} "
        f"ood {met['psnr_ood_heavy']:.3f}",
        flush=True,
    )
    return met


CONFIGS = [
    ("noTRJ", 0.0, False),
    ("trj15", 0.15, False),
    ("trj30", 0.30, False),
    ("shuf_noTRJ", 0.0, True),
    ("shuf_trj30", 0.30, True),
]


@app.local_entrypoint()
def launch(seeds: int = 3, steps: int = 2400, only: str = ""):
    """Fire every job independently; nothing to lose if this client dies."""
    wanted = set(only.split(",")) if only else None
    calls = []
    for tag, ratio, shuffle in CONFIGS:
        if wanted and tag not in wanted:
            continue
        for s in range(seeds):
            c = run_config_resumable.spawn(tag=tag, ratio=ratio, seed=s, steps=steps, shuffle=shuffle)
            calls.append((tag, s, c.object_id))
            print(f"spawned {tag} s{s}: {c.object_id}")
    return calls


@app.local_entrypoint()
def debug_one():
    import traceback
    try:
        r = run_config_resumable.remote(tag="shuf_trj30", ratio=0.30, seed=0, steps=60, shuffle=True)
        print("OK:", r)
    except Exception:
        traceback.print_exc()
