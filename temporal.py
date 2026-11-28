"""3-frame temporal super-resolution with Temporal Radioactive Jacobian (TRJ).

Input is the stack [x_{t-1}, x_t, x_{t+1}] (9 channels); output is the upscaled
centre frame y_t.

TRJ penalises only the *temporal* input derivatives:

    || d y_t / d x_{t-1} ||^2  +  || d y_t / d x_{t+1} ||^2

and leaves the spatial self-derivative d y_t / d x_t unpenalised, so edge
sharpness in the current frame is not traded away. That separation is the whole
point: a blanket Jacobian penalty blurs, whereas penalising only cross-frame
sensitivity suppresses responses to transient noise spikes.
"""

import torch
import torch.nn.functional as F

from model import ResidualBlock


class TemporalSRNet(torch.nn.Module):
    """Compact 3-frame model: 9-channel input, residual on bicubic centre."""

    def __init__(self, scale=2, width=48, blocks=6):
        super().__init__()
        self.scale = scale
        self.head = torch.nn.Conv2d(9, width, 3, padding=1)
        self.body = torch.nn.Sequential(*[ResidualBlock(width) for _ in range(blocks)])
        self.tail = torch.nn.Conv2d(width, 3 * scale * scale, 3, padding=1)
        torch.nn.init.zeros_(self.tail.weight)
        torch.nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        # centre frame is channels 3:6 of the stack
        base = F.interpolate(
            x[:, 3:6], scale_factor=self.scale, mode="bicubic", align_corners=False
        )
        h = self.body(self.head(x))
        h = F.pixel_shuffle(self.tail(h), self.scale)
        return base + h


def split_blocks(jtv):
    """Split a JVP result [B,9,H,W] into (prev, centre, next) [B,3,H,W] each."""
    return jtv[:, 0:3], jtv[:, 3:6], jtv[:, 6:9]


def trj_penalty(fn, x, mask=None, n_probes=2, include_centre=False):
    """Hutchinson estimate of the temporal Jacobian norm only.

    E_v[ ||J^T v||^2 ] = tr(J^T J). Restricting the sum to the prev/next blocks
    restricts the trace to the cross-frame sensitivities.
    """
    total = x.new_zeros(())
    for _ in range(n_probes):
        xg = x.detach().requires_grad_(True)
        y = fn(xg)
        v = torch.randn_like(y)
        (jtv,) = torch.autograd.grad(y, xg, grad_outputs=v, create_graph=True)

        prev, centre, nxt = split_blocks(jtv)
        blocks = [prev, nxt] + ([centre] if include_centre else [])

        acc = x.new_zeros(())
        for b in blocks:
            sq = b.pow(2)
            if mask is not None:
                sq = _apply_mask(sq, mask)
            acc = acc + sq.flatten(1).sum(dim=1).mean()
        total = total + acc
    return total / n_probes


def _apply_mask(sq, mask):
    m = mask.unsqueeze(1) if mask.dim() == 3 else mask
    if m.shape[-1] != sq.shape[-1] or m.shape[-2] != sq.shape[-2]:
        m = F.interpolate(m.float(), size=sq.shape[-2:], mode="bilinear", align_corners=False)
    return sq * m


def spatial_mask(x, percentile=0.75):
    """Mask from the image only (no ground truth), as in the spatial variant."""
    g = x.mean(1, keepdim=True)
    gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0)).abs()
    gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1)).abs()
    mag = gx + gy
    flat = mag.flatten(1)
    thr = flat.quantile(percentile, dim=1).view(-1, 1, 1, 1)
    spread = flat.mean(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
    return ((thr - mag) / (0.5 * spread)).clamp(0, 1).detach()


def count_params(m):
    return sum(p.numel() for p in m.parameters())
