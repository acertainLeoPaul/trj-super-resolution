"""Experiments needed before the report is defensible.

Two gaps in the earlier runs:

* No competing smoothness prior. If any regulariser yields the same robustness
  gain, TRJ is not the contribution. Total variation is the obvious control.
* One seed per configuration, so no error bars.

    modal run paper_experiments.py::run_all
"""

import os

import modal

from train import MINUTES
from bench import (
    CKPT,
    DATA,
    app,
    ckpt_vol,
    data_vol,
    eval_temporal,
    image,
    stack_centered,
    train_temporal,
)
from train import _gnorm


def tv_penalty(y):
    """Total variation of the output: the standard smoothness prior."""
    dx = (y[:, :, :, 1:] - y[:, :, :, :-1]).abs().mean()
    dy = (y[:, :, 1:, :] - y[:, :, :-1, :]).abs().mean()
    return dx + dy


def train_temporal_reg(
    kind="trj",
    steps=2400,
    warmup=500,
    target_ratio=0.15,
    batch=24,
    scale=2,
    lr=2e-4,
    seed=0,
    log_every=400,
    peak=60,
):
    """Temporal model with either the TRJ prior or the TV control."""
    import torch
    import torch.nn.functional as F

    from temporal import TemporalSRNet, spatial_mask, trj_penalty

    torch.manual_seed(seed)
    from train import make_dataset

    tensors = make_dataset(limit=4000)
    n = tensors.shape[0]

    model = TemporalSRNet(scale=scale, width=48, blocks=6).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    ema = None
    for step in range(steps):
        idx = torch.randint(0, n, (batch,))
        x, clean = stack_centered(tensors, idx, scale, "cuda", peak)

        out = model(x)
        rec = F.mse_loss(out, clean)
        gamma_eff = 0.0

        if target_ratio <= 0 or step < warmup:
            loss = rec
        else:
            if kind == "trj":
                mask = spatial_mask(x[:, 3:6])
                pen = trj_penalty(model, x, mask) / x[0].numel()
            elif kind == "trj_all":
                mask = spatial_mask(x[:, 3:6])
                pen = trj_penalty(model, x, mask, include_centre=True) / x[0].numel()
            else:
                pen = tv_penalty(out)

            nr = _gnorm(rec, params)
            np_ = _gnorm(pen, params)
            if nr is None or np_ is None or float(np_) < 1e-12:
                loss = rec
            else:
                raw = min(float(target_ratio * (nr / np_)), 1e4)
                ema = raw if ema is None else 0.95 * ema + 0.05 * raw
                gamma_eff = ema
                loss = rec + ema * pen

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % log_every == 0:
            print(f"  [{kind} s{seed}] step {step} rec {rec.item():.5f} gamma {gamma_eff:.3e}", flush=True)

    return model


@app.function(
    image=image,
    gpu="A100",
    volumes={DATA: data_vol, CKPT: ckpt_vol},
    timeout=8 * 60 * MINUTES,
)
def run_all(steps: int = 2400, warmup: int = 500, seeds: int = 3) -> dict:
    import torch

    out = {}

    def record(tag, met):
        met.pop("flicker_stack", None)
        out[tag] = {k: round(float(v), 4) for k, v in met.items() if isinstance(v, (int, float))}
        print(
            f"{tag:<22} clean {met['psnr_clean']:.3f} ood_hv {met['psnr_ood_heavy']:.3f} "
            f"flicker {met['flicker_model']:.4f}",
            flush=True,
        )

    for seed in range(seeds):
        m = train_temporal(steps=steps, warmup=warmup, target_ratio=0.0, seed=seed)
        record(f"trj_r0.00_s{seed}", eval_temporal(m))

        m = train_temporal(steps=steps, warmup=warmup, target_ratio=0.15, seed=seed)
        record(f"trj_r0.15_s{seed}", eval_temporal(m))

    # competing smoothness prior, same balancing, same budget
    for seed in range(seeds):
        m = train_temporal_reg(kind="tv", steps=steps, warmup=warmup, target_ratio=0.15, seed=seed)
        record(f"tv_r0.15_s{seed}", eval_temporal(m))

    return out


@app.local_entrypoint()
def paper_run(seeds: int = 3, steps: int = 2400):
    res = run_all.remote(seeds=seeds, steps=steps)
    print("\n=== ALL RUNS ===")
    for k in sorted(res):
        m = res[k]
        print(f"{k:<24} {m}")


@app.function(image=image, gpu="A100", timeout=20 * MINUTES, cpu=8)
def probe_benchmark():
    """Can we load a standard SR benchmark at all? Report what works."""
    import traceback

    from datasets import load_dataset

    attempts = [
        ("eugenesiow/Set5", dict(name="bicubic_x2", split="validation", trust_remote_code=True)),
        ("eugenesiow/Set5", dict(name="bicubic_x2", split="val", trust_remote_code=True)),
        ("eugenesiow/Set14", dict(name="bicubic_x2", split="validation", trust_remote_code=True)),
        ("eugenesiow/BSD100", dict(name="bicubic_x2", split="validation", trust_remote_code=True)),
        ("eugenesiow/Urban100", dict(name="bicubic_x2", split="validation", trust_remote_code=True)),
    ]
    for repo, kw in attempts:
        try:
            ds = load_dataset(repo, **kw)
            row = next(iter(ds))
            print(f"OK   {repo} {kw.get('name')} n={len(ds)} keys={list(row.keys())}", flush=True)
        except Exception as exc:
            print(f"FAIL {repo} {kw.get('name')}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)


BENCH = {
    "Set5": "Set5_HR.tar.gz",
    "Set14": "Set14_HR.tar.gz",
    "BSD100": "BSD100_HR.tar.gz",
}


@app.function(
    image=image,
    volumes={DATA: data_vol},
    timeout=30 * MINUTES,
    cpu=8,
)
def fetch_benchmarks() -> dict:
    """Download standard SR benchmark HR sets directly from their tarballs.

    The HF dataset scripts are no longer loadable, but the archives they point
    at are still served, so we take those and build our own degradations.
    """
    import io
    import os
    import tarfile
    import urllib.request

    import numpy as np
    import torch
    from PIL import Image

    out = {}
    for name, tar in BENCH.items():
        dest = os.path.join(DATA, f"bench_{name}.pt")
        if os.path.exists(dest):
            out[name] = len(torch.load(dest, map_location="cpu"))
            continue

        url = f"https://huggingface.co/datasets/eugenesiow/{name}/resolve/main/data/{tar}"
        raw = urllib.request.urlopen(url, timeout=180).read()
        imgs = []
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
            for m in tf.getmembers():
                if not m.isfile() or not m.name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    continue
                im = Image.open(io.BytesIO(tf.extractfile(m).read())).convert("RGB")
                arr = np.asarray(im, dtype=np.uint8)
                imgs.append(torch.from_numpy(arr).permute(2, 0, 1))
        torch.save(imgs, dest)  # list: benchmark images differ in size
        out[name] = len(imgs)
        print(f"{name}: {len(imgs)} images, sizes {sorted({tuple(i.shape) for i in imgs})[:3]}", flush=True)

    data_vol.commit()
    return out


def patches_from(img, size=96, per_image=8, seed=0):
    """Crop patches so the benchmark is not one giant full-resolution image."""
    import torch

    g = torch.Generator().manual_seed(seed)
    c, h, w = img.shape
    out = []
    for _ in range(per_image):
        if h <= size or w <= size:
            y = x = 0
            ph, pw = min(h, size), min(w, size)
        else:
            y = int(torch.randint(0, h - size, (1,), generator=g))
            x = int(torch.randint(0, w - size, (1,), generator=g))
            ph = pw = size
        out.append(img[:, y : y + ph, x : x + pw])
    return out


@app.function(image=image, gpu="A100", volumes={DATA: data_vol, CKPT: ckpt_vol}, timeout=60 * MINUTES)
def benchmark_public(which: str = "Set5", per_image: int = 8, size: int = 96) -> dict:
    """Evaluate every trained model on a held-out standard benchmark."""
    import torch
    import torch.nn.functional as F

    from bench import eval_singleframe, make_dataset  # noqa: F401
    from model import SRNet
    from temporal import TemporalSRNet
    from train import degrade

    path = os.path.join(DATA, f"bench_{which}.pt")
    imgs = torch.load(path, map_location="cpu")

    patches = []
    for i in range(len(imgs)):
        patches.extend(patches_from(imgs[i], size=size, per_image=per_image, seed=i))
    clean = torch.stack(patches).cuda().float() / 255.0
    print(f"{which}: {clean.shape[0]} patches of {size}x{size}", flush=True)

    def load_single():
        m = SRNet(scale=2, width=48, blocks=6).cuda()
        p = os.path.join(CKPT, "r0_00.pt")
        if os.path.exists(p):
            m.load_state_dict(torch.load(p, map_location="cuda"))
        return m.eval()

    def load_temporal(tag):
        m = TemporalSRNet(scale=2, width=48, blocks=6).cuda()
        p = os.path.join(CKPT, tag)
        if os.path.exists(p):
            m.load_state_dict(torch.load(p, map_location="cuda"))
        return m.eval()

    def score(fn, temporal):
        res = {}
        for name, peak in [("clean", None), ("noisy60", 60), ("ood_heavy6", 6), ("ood_light200", 200)]:
            lo = degrade(clean, 2, peak=peak)
            x = torch.cat([lo, lo, lo], 1) if temporal else lo
            with torch.no_grad():
                pred = fn(x).clamp(0, 1)
            mse = float(torch.mean((pred - clean) ** 2))
            import math as _m

            res[name] = round(10 * _m.log10(1 / max(mse, 1e-10)), 3)
        return res

    out = {}
    out["single_baseline"] = score(load_single(), False)
    out["temporal_r0.00"] = score(load_temporal("tmp_r0_00.pt"), True)
    out["temporal_trj_r0.15"] = score(load_temporal("tmp_r0_15.pt"), True)
    out["temporal_trj_r0.30"] = score(load_temporal("tmp_r0_30.pt"), True)

    for k, v in out.items():
        print(f"  {k:<22} {v}", flush=True)
    return out


@app.local_entrypoint()
def bench_public(which: str = "Set5", per_image: int = 8):
    for name in which.split(","):
        res = benchmark_public.remote(which=name, per_image=per_image)
        print()
        print("=== {} ===".format(name))
        for k, v in res.items():
            print(f"  {k:<24} {v}")


@app.function(
    image=image,
    gpu="A100",
    volumes={DATA: data_vol, CKPT: ckpt_vol},
    timeout=4 * 60 * MINUTES,
)
def run_full_jacobian(seed: int = 0, ratio: float = 0.15, steps: int = 2400, warmup: int = 500) -> dict:
    """Penalise ALL three Jacobian blocks, including the centre.

    This isolates the contribution of sparing J_t: same model, same ratio, same
    schedule, same seed as the TRJ run, differing only in which blocks the
    penalty covers.
    """
    import torch

    m = train_temporal_reg(
        kind="trj_all",
        steps=steps,
        warmup=warmup,
        target_ratio=ratio,
        seed=seed,
    )
    met = eval_temporal(m)
    met.pop("flicker_stack", None)
    torch.save(m.state_dict(), os.path.join(CKPT, "full_r0_15.pt"))
    ckpt_vol.commit()
    tag = "full_r0.15_s%d" % seed
    print(
        f"{tag:<20} clean {met['psnr_clean']:.3f} ood_hv {met['psnr_ood_heavy']:.3f} "
        f"flicker {met['flicker_model']:.4f}",
        flush=True,
    )
    return {k: round(float(v), 4) for k, v in met.items() if isinstance(v, (int, float))}


@app.local_entrypoint()
def full_control(seeds: int = 3, ratio: float = 0.15):
    out = []
    for s in range(seeds):
        out.append(run_full_jacobian.remote(seed=s, ratio=ratio))
    print()
    for i, m in enumerate(out):
        print(
            f"full_jac s{i}  clean {m['psnr_clean']:.3f}  ood_hv {m['psnr_ood_heavy']:.3f}  "
            f"flicker {m['flicker_model']:.4f}"
        )
