"""Benchmark: single-frame vs 3-frame, with and without TRJ.

    modal run bench.py::run --steps 2400 --ratios 0.05,0.15,0.30
"""

import math
import os

import modal

from train import MINUTES, degrade, image, make_dataset, prepare, _gnorm

app = modal.App("jacsr-bench")
DATA = "/data"
CKPT = "/ckpt"
data_vol = modal.Volume.from_name("jacsr-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("jacsr-ckpt", create_if_missing=True)

STACK = 3
CENTER = 1


def stack_centered(tensors, idx, scale, device, peak):
    """Build [x_{t-1}, x_t, x_{t+1}] each degraded independently.

    Frames are the same scene with independent noise, so the temporal signal is
    genuinely uninformative except through redundancy; that is exactly the
    regime where cross-frame sensitivity is harmful.
    """
    import torch

    clean = tensors[idx].to(device).float() / 255.0
    frames = []
    for _ in range(STACK):
        frames.append(degrade(clean, scale, peak=peak))
    return torch.cat(frames, dim=1), clean


def train_temporal(
    steps=2400,
    warmup=500,
    target_ratio=0.0,
    batch=24,
    scale=2,
    lr=2e-4,
    seed=0,
    log_every=200,
    peak=60,
    include_centre=False,
):
    import torch
    import torch.nn.functional as F

    from temporal import TemporalSRNet, spatial_mask, trj_penalty

    torch.manual_seed(seed)
    tensors = make_dataset(limit=4000)
    n = tensors.shape[0]

    model = TemporalSRNet(scale=scale, width=48, blocks=6).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    ema = None
    for step in range(steps):
        idx = torch.randint(0, n, (batch,))
        x, clean = stack_centered(tensors, idx, scale, "cuda", peak)

        rec = F.mse_loss(model(x), clean)
        gamma_eff = 0.0

        if target_ratio <= 0 or step < warmup:
            loss = rec
        else:
            mask = spatial_mask(x[:, 3:6])
            pen = trj_penalty(model, x, mask, include_centre=include_centre)
            pen = pen / x[0].numel()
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
            print(f"  step {step} rec {rec.item():.5f} gamma {gamma_eff:.3e}", flush=True)
    return model


def eval_temporal(model, scale=2, n=256, n_scenes=32, frames=16, peak_train=60):
    import torch
    import torch.nn.functional as F

    tensors = make_dataset(limit=4000)
    model.eval()
    out = {}

    def run(x):
        with torch.no_grad():
            return model(x).clamp(0, 1)

    with torch.no_grad():
        # clean optics, noise-free: build a stack from the same clean frame
        idx = torch.arange(n)
        clean = tensors[idx].cuda().float() / 255.0
        lo = degrade(clean, scale, peak=None)
        x = torch.cat([lo, lo, lo], dim=1)
        out["psnr_clean"] = psnr(run(x), clean)

        lo_t = degrade(clean, scale, peak=peak_train)
        x = torch.cat([lo_t, lo_t, lo_t], dim=1)
        out["psnr_noisy"] = psnr(run(x), clean)

        lo_h = degrade(clean, scale, peak=6)
        x = torch.cat([lo_h, lo_h, lo_h], dim=1)
        out["psnr_ood_heavy"] = psnr(run(x), clean)

        lo_l = degrade(clean, scale, peak=200)
        x = torch.cat([lo_l, lo_l, lo_l], dim=1)
        out["psnr_ood_light"] = psnr(run(x), clean)

        bic = F.interpolate(lo, scale_factor=scale, mode="bicubic", align_corners=False)
        out["psnr_bicubic"] = psnr(bic.clamp(0, 1), clean)

        scenes = tensors[:n_scenes].cuda().float() / 255.0
        ours = []
        for _ in range(frames):
            x, _c = stack_centered(tensors, torch.arange(n_scenes), scale, "cuda", 20)
            ours.append(run(x))

        s = torch.stack(ours)
        out["flicker_model"] = (s[1:] - s[:-1]).abs().mean().item()
        out["flicker_stack"] = s

    model.train()
    return out


def psnr(pred, clean):
    import torch

    mse = torch.mean((pred - clean) ** 2).item()
    return 10 * math.log10(1.0 / max(mse, 1e-10))


def eval_singleframe(path, scale=2, n=256, n_scenes=32, frames=16, peak_train=60):
    """Re-evaluate the saved single-frame baseline for a like-for-like row."""
    import torch

    from model import SRNet

    tensors = make_dataset(limit=4000)
    m = SRNet(scale=scale, width=48, blocks=6).cuda()
    m.load_state_dict(torch.load(path, map_location="cuda"))
    m.eval()
    out = {}
    with torch.no_grad():
        clean = tensors[:n].cuda().float() / 255.0
        out["psnr_clean"] = psnr(m(degrade(clean, scale, peak=None)).clamp(0, 1), clean)
        out["psnr_noisy"] = psnr(m(degrade(clean, scale, peak=peak_train)).clamp(0, 1), clean)
        out["psnr_ood_heavy"] = psnr(m(degrade(clean, scale, peak=6)).clamp(0, 1), clean)
        out["psnr_ood_light"] = psnr(m(degrade(clean, scale, peak=200)).clamp(0, 1), clean)

        scenes = tensors[:n_scenes].cuda().float() / 255.0
        seq = [m(degrade(scenes, scale, peak=20)).clamp(0, 1) for _ in range(frames)]
        s = torch.stack(seq)
        out["flicker_model"] = (s[1:] - s[:-1]).abs().mean().item()
    return out


@app.function(image=image, gpu="A100", volumes={"/data": data_vol, "/ckpt": ckpt_vol}, timeout=3 * 60 * MINUTES)
def smoke_temporal():
    import torch
    import torch.nn.functional as F

    from temporal import TemporalSRNet, spatial_mask, split_blocks, trj_penalty

    torch.manual_seed(0)
    m = TemporalSRNet(scale=2, width=32, blocks=4).cuda()
    x = torch.rand(2, 9, 32, 32, device="cuda")
    y = m(x)
    print("output", tuple(y.shape), "(expect 2,3,64,64)")

    mask = spatial_mask(x[:, 3:6])
    print(f"mask mean {mask.mean().item():.3f}")

    with_temporal = trj_penalty(m, x, mask, include_centre=False)
    with_centre = trj_penalty(m, x, mask, include_centre=True)
    print(f"temporal only {with_temporal.item():.4f} | incl centre {with_centre.item():.4f}")
    assert float(with_temporal) <= float(with_centre) + 1e-3, "temporal block must be a subset"
    print("centre block contributes", float(with_centre - with_temporal), "(should be > 0)")
    print("SMOKE OK")


@app.function(image=image, gpu="A100", volumes={"/data": data_vol, "/ckpt": ckpt_vol}, timeout=8 * 60 * MINUTES)
def sweep_temporal(ratios: list, steps: int = 2400, warmup: int = 500) -> list:
    import torch

    make_dataset(limit=4000)  # ensures the cached tensor file exists
    results = []
    for r in ratios:
        print(f"=== temporal ratio={r} ===", flush=True)
        m = train_temporal(steps=steps, warmup=warmup, target_ratio=r)
        met = eval_temporal(m)
        met["target_ratio"] = r
        met.pop("flicker_stack", None)
        tag = f"tmp_r{r:.2f}".replace(".", "_")
        torch.save(m.state_dict(), os.path.join(CKPT, f"{tag}.pt"))
        ckpt_vol.commit()
        results.append(met)
    return results


@app.function(image=image, gpu="A100", volumes={"/data": data_vol, "/ckpt": ckpt_vol}, timeout=15 * MINUTES)
def make_artifacts():
    """Before/after strip + flicker heatmap from the best temporal model."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import torch.nn.functional as F

    from temporal import TemporalSRNet

    tensors = make_dataset(limit=4000)
    scale, peak = 2, 20
    scenes = tensors[:8].cuda().float() / 255.0

    # two noisy realisations of the same scene -> flicker = difference
    def one_run(model=None):
        x, _ = stack_centered(tensors, torch.arange(8), scale, "cuda", peak)
        with torch.no_grad():
            if model is None:
                return F.interpolate(x[:, 3:6], scale_factor=scale, mode="bicubic",
                                     align_corners=False).clamp(0, 1), x
            return model(x).clamp(0, 1), x

    net = TemporalSRNet(scale=scale, width=48, blocks=6).cuda()
    path = os.path.join(CKPT, "tmp_r0_30.pt")
    if os.path.exists(path):
        net.load_state_dict(torch.load(path, map_location="cuda"))
    net.eval()

    a1, _ = one_run(None)
    b1, x1 = one_run(net)
    a2, _ = one_run(None)
    b2, _ = one_run(net)

    fig, axes = plt.subplots(3, 8, figsize=(20, 8))
    for i in range(8):
        gt = scenes[i].cpu().permute(1, 2, 0).numpy()
        bic = a1[i].cpu().permute(1, 2, 0).numpy()
        ours = b1[i].cpu().permute(1, 2, 0).numpy()
        for r, (img, name) in enumerate([(gt, "ground truth"), (bic, "bicubic"), (ours, "TRJ")]):
            axes[r, i].imshow(np.clip(img, 0, 1), interpolation="nearest")
            axes[r, i].axis("off")
            if i == 0:
                axes[r, i].set_title(name, loc="left", fontsize=11)
    plt.tight_layout()
    plt.savefig("/tmp/sr_strip.png", dpi=130, bbox_inches="tight")
    plt.close()

    # flicker heatmap: |frame1 - frame2| under independent noise
    fl_bic = (a1 - a2).abs().mean(1)
    fl_ours = (b1 - b2).abs().mean(1)
    vmax = max(float(fl_bic.max()), float(fl_ours.max()))

    fig, axes = plt.subplots(2, 8, figsize=(20, 5.6))
    for i in range(8):
        axes[0, i].imshow(fl_bic[i].cpu().numpy(), cmap="inferno", vmin=0, vmax=vmax)
        axes[1, i].imshow(fl_ours[i].cpu().numpy(), cmap="inferno", vmin=0, vmax=vmax)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
        if i == 0:
            axes[0, i].set_title("bicubic flicker", loc="left", fontsize=11)
            axes[1, i].set_title("TRJ flicker", loc="left", fontsize=11)
    plt.tight_layout()
    plt.savefig("/tmp/sr_flicker.png", dpi=130, bbox_inches="tight")
    plt.close()

    import base64

    return {
        "strip_png": base64.b64encode(open("/tmp/sr_strip.png", "rb").read()).decode(),
        "flicker_png": base64.b64encode(open("/tmp/sr_flicker.png", "rb").read()).decode(),
        "mean_flicker_bicubic": float(fl_bic.mean()),
        "mean_flicker_trj": float(fl_ours.mean()),
    }


@app.local_entrypoint()
def run(steps: int = 2400, warmup: int = 500):
    res = sweep_temporal.remote(ratios=[0.0, 0.05, 0.15, 0.30], steps=steps, warmup=warmup)
    print("\n=== TEMPORAL TABLE ===")
    for m in res:
        print(
            f"ratio {m['target_ratio']:>5.2f}  clean {m['psnr_clean']:.3f}  noisy {m['psnr_noisy']:.3f}  "
            f"ood_heavy {m['psnr_ood_heavy']:.3f}  ood_light {m['psnr_ood_light']:.3f}  "
            f"flicker {m['flicker_model']:.4f}"
        )
    return res

@app.local_entrypoint()
def artifacts():
    import base64
    import pathlib

    data = make_artifacts.remote()
    out = pathlib.Path("artifacts")
    out.mkdir(exist_ok=True)
    (out / "sr_strip.png").write_bytes(base64.b64decode(data["strip_png"]))
    (out / "sr_flicker.png").write_bytes(base64.b64decode(data["flicker_png"]))
    print("saved to", out.resolve())
    print("flicker bicubic", round(data["mean_flicker_bicubic"], 5))
    print("flicker trj    ", round(data["mean_flicker_trj"], 5))


@app.function(image=image, gpu="A100", volumes={"/data": data_vol}, timeout=30 * MINUTES)
def diag_temporal(steps: int = 400):
    """Is the cross-frame Jacobian actually non-trivial after training?

    At initialisation the residual tail is zero, so the output is exactly the
    bicubic centre frame and d/dx_{t-1} is exactly 0. If it stayed 0, TRJ would
    regularise nothing.
    """
    import torch

    from temporal import TemporalSRNet, spatial_mask, trj_penalty

    m = TemporalSRNet(scale=2, width=48, blocks=6).cuda()

    def measure(tag):
        x, _ = stack_centered(make_dataset(limit=4000), torch.arange(8), 2, "cuda", 60)
        mask = spatial_mask(x[:, 3:6])
        t_only = float(trj_penalty(m, x, mask, include_centre=False))
        c_only = float(trj_penalty(m, x, mask, include_centre=True)) - t_only
        print(f"{tag}: temporal {t_only:.2f}  centre {c_only:.2f}  ratio {t_only/(c_only+1e-9):.4f}", flush=True)
        return t_only, c_only

    measure("init")
    m = train_temporal(steps=steps, warmup=10, target_ratio=0.0)
    measure("trained")
