"""Jacobian-regularised super-resolution: balanced training + stability eval.

Three things this fixes relative to the first attempt:

1. Static gamma overpowered MSE by ~6x and flattened gradients. Now there is a
   pure-reconstruction warmup, then gamma is derived each step so the Jacobian
   gradient norm is a fixed fraction of the reconstruction gradient norm.
2. The edge mask was computed from the clean target, which the model never sees.
   It is now computed from the degraded input only.
3. PSNR alone cannot see why a smoothness prior would help. Evaluation adds
   out-of-distribution noise and temporal flicker on noisy frame sequences.
"""

import math
import os

import modal

MINUTES = 60
APP = "jacsr"
DATA = "/data"
CKPT = "/ckpt"

app = modal.App(APP)

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(
        "torch==2.10.0",
        "torchvision==0.25.0",
        "numpy",
        "pillow",
        "datasets",
        "huggingface-hub",
    )
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .uv_pip_install("matplotlib")
    .add_local_python_source("model", "loss", "temporal", "train", "bench")
)

data_vol = modal.Volume.from_name("jacsr-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("jacsr-ckpt", create_if_missing=True)


# ------------------------------------------------------------------ data


def degrade(x, scale, peak=None, blur=True):
    """Blur -> downsample -> optional Poisson shot noise."""
    import torch
    import torch.nn.functional as F

    if blur:
        k = 1 + 2 * (scale // 2)
        w = torch.ones(3, 1, k, k, device=x.device) / (k * k)
        x = F.conv2d(x, w, padding=k // 2, groups=3)
    low = F.interpolate(
        x, scale_factor=1 / scale, mode="bilinear", align_corners=False, antialias=True
    )
    if peak is not None:
        low = torch.poisson((low * peak).clamp_min(0)) / peak
    return low.clamp(0, 1)


def make_dataset(root=DATA, limit=4000):
    import numpy as np
    import torch
    from datasets import load_dataset

    path = os.path.join(root, f"cifar_{limit}.pt")
    if os.path.exists(path):
        return torch.load(path, map_location="cpu")

    ds = load_dataset("uoft-cs/cifar10", split="train", streaming=True)
    imgs = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        imgs.append(
            torch.from_numpy(np.asarray(row["img"].convert("RGB"), dtype=np.uint8)).permute(2, 0, 1)
        )
    t = torch.stack(imgs).contiguous()
    torch.save(t, path)
    return t


@app.function(image=image, volumes={DATA: data_vol}, timeout=30 * MINUTES, cpu=8)
def prepare(limit: int = 4000) -> int:
    t = make_dataset(limit=limit)
    data_vol.commit()
    return int(t.shape[0])


# ------------------------------------------------------------------ train


def _gnorm(loss, params):
    import torch

    try:
        gs = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    except RuntimeError:
        return None
    sq = 0.0
    for g in gs:
        if g is not None:
            sq = sq + g.pow(2).sum()
    return sq.sqrt()


def train_balanced(
    steps=1800,
    warmup=500,
    target_ratio=0.05,
    batch=32,
    scale=2,
    lr=2e-4,
    seed=0,
    log_every=100,
    peak=60,
):
    """Train one model. target_ratio=0 means pure reconstruction."""
    import torch
    import torch.nn.functional as F

    from loss import edge_mask, jacobian_via_jvp
    from model import SRNet

    torch.manual_seed(seed)
    tensors = make_dataset(limit=4000)
    n = tensors.shape[0]

    model = SRNet(scale=scale, width=48, blocks=6).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    ema = None
    for step in range(steps):
        idx = torch.randint(0, n, (batch,))
        clean = tensors[idx].cuda().float() / 255.0
        low = degrade(clean, scale, peak=peak)

        pred = model(low)
        rec = F.mse_loss(pred, clean)

        gamma_eff = 0.0
        if target_ratio <= 0 or step < warmup:
            loss = rec
        else:
            hi_in = F.interpolate(low, scale_factor=scale, mode="bicubic", align_corners=False)
            mask = edge_mask(hi_in)  # input only: no ground-truth leak
            jac = jacobian_via_jvp(model, low, mask) / low[0].numel()

            n_rec = _gnorm(rec, params)
            n_jac = _gnorm(jac, params)
            if n_rec is None or n_jac is None or float(n_jac) < 1e-12:
                loss = rec
            else:
                raw = float(target_ratio * (n_rec / n_jac))
                raw = min(raw, 1e4)
                ema = raw if ema is None else 0.95 * ema + 0.05 * raw
                gamma_eff = ema
                loss = rec + ema * jac

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()

        if step % log_every == 0:
            print(
                f"step {step} rec {rec.item():.5f} gamma {gamma_eff:.3e} loss {loss.item():.5f}",
                flush=True,
            )

    return model


# ------------------------------------------------------------------- eval


def _psnr(pred, clean):
    import torch

    mse = torch.mean((pred - clean) ** 2).item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def evaluate(model, scale=2, n=256, n_scenes=32, frames=16):
    """PSNR in-distribution, OOD noise, and temporal flicker on noisy frames."""
    import torch
    import torch.nn.functional as F

    tensors = make_dataset(limit=4000)
    model.eval()
    out = {}

    with torch.no_grad():
        clean = tensors[:n].cuda().float() / 255.0

        low = degrade(clean, scale, peak=None)
        out["psnr_clean"] = _psnr(model(low).clamp(0, 1), clean)

        low_t = degrade(clean, scale, peak=60)
        out["psnr_noisy"] = _psnr(model(low_t).clamp(0, 1), clean)

        low_h = degrade(clean, scale, peak=6)
        out["psnr_ood_heavy"] = _psnr(model(low_h).clamp(0, 1), clean)

        low_l = degrade(clean, scale, peak=200)
        out["psnr_ood_light"] = _psnr(model(low_l).clamp(0, 1), clean)

        bic = F.interpolate(low, scale_factor=scale, mode="bicubic", align_corners=False)
        out["psnr_bicubic"] = _psnr(bic.clamp(0, 1), clean)

        # temporal: a static scene with independent noise per frame
        scenes = tensors[:n_scenes].cuda().float() / 255.0
        ours, ref = [], []
        for _ in range(frames):
            lo = degrade(scenes, scale, peak=20)
            ours.append(model(lo).clamp(0, 1))
            ref.append(
                F.interpolate(lo, scale_factor=scale, mode="bicubic", align_corners=False).clamp(0, 1)
            )

        def flicker(seq):
            s = torch.stack(seq)
            return (s[1:] - s[:-1]).abs().mean().item()

        out["flicker_model"] = flicker(ours)
        out["flicker_bicubic"] = flicker(ref)
        out["flicker_ratio_vs_bicubic"] = out["flicker_model"] / (out["flicker_bicubic"] + 1e-12)

    model.train()
    return out


# --------------------------------------------------------------- modal fns


@app.function(image=image, gpu="A100", volumes={DATA: data_vol, CKPT: ckpt_vol}, timeout=4 * 60 * MINUTES)
def train_one(target_ratio: float, steps: int = 1800, warmup: int = 500, seed: int = 0) -> dict:
    import torch

    print(f"=== target_ratio={target_ratio} ===", flush=True)
    m = train_balanced(steps=steps, warmup=warmup, target_ratio=target_ratio, seed=seed)
    metrics = evaluate(m)
    tag = f"r{target_ratio:.2f}".replace(".", "_")
    torch.save(m.state_dict(), os.path.join(CKPT, f"{tag}.pt"))
    ckpt_vol.commit()
    metrics["target_ratio"] = target_ratio
    print("METRICS", {k: round(v, 4) for k, v in metrics.items()}, flush=True)
    return metrics


@app.function(image=image, gpu="A100", volumes={DATA: data_vol, CKPT: ckpt_vol}, timeout=6 * 60 * MINUTES)
def sweep(ratios: list, steps: int = 1800, warmup: int = 500) -> list:
    """Train each ratio in one container so the GPU stays warm."""
    results = []
    for r in ratios:
        try:
            results.append(train_one.local(target_ratio=r, steps=steps, warmup=warmup))
        except Exception as exc:
            print("FAILED", r, type(exc).__name__, str(exc)[:200], flush=True)
            results.append({"target_ratio": r, "error": str(exc)[:200]})
    return results


@app.local_entrypoint()
def run(ratios: str = "0.0,0.02,0.05,0.10,0.20", steps: int = 1800, warmup: int = 500):
    rs = [float(x) for x in ratios.split(",")]
    print("caching:", prepare.remote(limit=4000))
    res = sweep.remote(ratios=rs, steps=steps, warmup=warmup)
    print("\n=== TABLE ===")
    print(f"{'ratio':>6} {'clean':>7} {'noisy':>7} {'ood_hv':>7} {'ood_lt':>7} {'flicker':>8} {'vs_bic':>7}")
    for m in res:
        if "error" in m:
            continue
        print(
            f"{m['target_ratio']:>6.2f} {m['psnr_clean']:>7.3f} {m['psnr_noisy']:>7.3f} "
            f"{m['psnr_ood_heavy']:>7.3f} {m['psnr_ood_light']:>7.3f} "
            f"{m['flicker_model']:>8.4f} {m['flicker_ratio_vs_bicubic']:>6.3f}x"
        )
