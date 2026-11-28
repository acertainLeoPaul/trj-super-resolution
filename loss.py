"""The objective:

    L = E_x[ || f_theta(x_tilde) - x ||^2  +  gamma || (1/p) (M * J_f(x_tilde)) ||^2_F ]

where x_tilde is a corrupted view of x, J is the Jacobian of the network output
w.r.t. its input, and M masks which input-output sensitivities are penalised.

Two pieces worth being precise about:

* The Frobenius norm of the Jacobian, summed over output channels, is a
  smoothness prior: it penalises how fast the output moves when the input does.
  Contractive autoencoders use the same term.
* M matters. An upscaler *must* respond sharply to real edges, so a blanket
  Jacobian penalty just blurs the image. Masking by local gradient magnitude
  penalises sensitivity in flat regions and leaves edges alone.
"""

import torch
import torch.nn.functional as F


def _apply_mask(sq, mask):
    m = mask.unsqueeze(1) if mask.dim() == 3 else mask
    if m.shape[-1] != sq.shape[-1] or m.shape[-2] != sq.shape[-2]:
        m = F.interpolate(m.float(), size=sq.shape[-2:], mode="bilinear", align_corners=False)
    return sq * m


def jacobian_penalty(fn, x, mask=None, n_probes=2):
    """Hutchinson estimate of ||J||^2_F: E_v[||J^T v||^2] with v ~ N(0, I).

    Differentiating sum(y^2) gives 2 J^T y, whose norm is a single directional
    derivative rather than the Frobenius norm. Averaging over random output
    probes recovers tr(J^T J) unbiasedly.
    """
    total = x.new_zeros(())
    for _ in range(n_probes):
        xg = x.detach().requires_grad_(True)
        y = fn(xg)
        v = torch.randn_like(y)
        (jtv,) = torch.autograd.grad(y, xg, grad_outputs=v, create_graph=True)
        sq = jtv.pow(2)
        if mask is not None:
            sq = _apply_mask(sq, mask)
        total = total + sq.flatten(1).sum(dim=1).mean()
    return total / n_probes


def jacobian_via_jvp(fn, x, mask=None, eps=1e-3):
    """Cheaper approximation: finite-difference directional derivatives.

    One random probe direction per sample, so it needs an extra forward pass
    rather than a backward through a backward.
    """
    noise = torch.randn_like(x)
    y0 = fn(x)
    y1 = fn(x + eps * noise)
    sq = ((y1 - y0) / eps).pow(2)
    if mask is not None:
        sq = _apply_mask(sq, mask)
    return sq.flatten(1).sum(dim=1).mean()


def edge_mask(x, percentile=0.75):
    """Near 1 in flat regions, near 0 where the image has real structure.

    The threshold is relative to each image's own gradient distribution. An
    absolute cutoff either passes every pixel (penalty does nothing) or none
    (blurs real edges).
    """
    g = x.mean(1, keepdim=True)
    gx = F.pad(g[:, :, :, 1:] - g[:, :, :, :-1], (0, 1, 0, 0)).abs()
    gy = F.pad(g[:, :, 1:, :] - g[:, :, :-1, :], (0, 0, 0, 1)).abs()
    mag = gx + gy

    flat = mag.flatten(1)
    thr = flat.quantile(percentile, dim=1).view(-1, 1, 1, 1)
    spread = flat.mean(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
    return ((thr - mag) / (0.5 * spread)).clamp(0, 1).detach()


def reconstruction_loss(pred, target):
    return F.mse_loss(pred, target)


def total_loss(fn, corrupt, clean, gamma=0.01, mask=None, mode="jvp"):
    """The full objective."""
    pred = fn(corrupt)
    rec = reconstruction_loss(pred, clean)
    if gamma <= 0:
        return rec, rec.detach(), corrupt.new_zeros(())

    if mask is None:
        mask = edge_mask(clean)
    jac = (jacobian_penalty if mode == "exact" else jacobian_via_jvp)(fn, corrupt, mask)

    # 1/p normalisation from the formula, p = input dimensionality
    p = corrupt[0].numel()
    return rec + gamma * jac / p, rec.detach(), jac.detach()
