# Temporal Radioactive Jacobian Regularization for Multi-Frame Super-Resolution Under Distribution Shift

**Leo Paul**

**A technical report**

---

## Abstract

Multi-frame super-resolution networks are conventionally assumed to benefit from
temporal context. We show the opposite under distribution shift: a three-frame
temporal upscaler scored *lower* than an otherwise identical single-frame model
on heavily noised inputs, because it learns to rely on neighbouring frames whose
noise is independent of the signal. We introduce **Temporal Radioactive Jacobian
(TRJ) regularization**, which penalises the input-output Jacobian of the
reconstruction with respect to its input frames. Because the ratio between
cross-frame and same-frame sensitivity is large and directly measurable, a
gradient-norm-balanced schedule can target it without a hand-tuned coefficient.

On the standard Set5 and Set14 benchmarks (held out; training used only CIFAR-10),
the cross-frame formulation at ρ=0.30 improves heavy-noise PSNR by **+2.88 dB**
and **+2.72 dB** respectively over an identical temporal model without the
penalty, and exceeds the single-frame baseline by +0.98 and +0.88 dB. It does so
at a cost of ~0.9 dB on clean inputs.

On Vimeo-90K, where neighbours are genuine consecutive frames rather than
repeated views of a static scene, the gain is **+2.89 dB** at ρ=0.15 and
**+5.01 dB** at ρ=0.30. An ablation that replaces neighbours with frames from
unrelated clips still benefits (**+2.12 dB**), establishing that part of the
effect is noise suppression; the remainder (+2.89 dB) is attributable to genuine
temporal structure. Displacing neighbours by ±6 px, a proxy for imperfect motion
vector registration, reduces the gain to **+3.26 dB**: the penalty remains
beneficial under misalignment, but part of the motion benefit requires
approximately correct correspondence.

A control penalising *all three* Jacobian blocks performs **significantly better**
(+2.44 dB vs +1.70 dB over three seeds, 4.7σ), at a clean-PSNR cost difference
within noise. The hypothesis that sparing the centre block is what preserves clean
fidelity is therefore **not supported**: the centre block can be penalised at
almost no quality cost, and doing so helps. The contribution is the general
principle of penalising input-sensitivity in temporal SR, not the specific block
selection. The effect is not a generic smoothness prior: total variation under an
identical budget yields +0.08 dB, and the penalty is shown to help *exploit* real
motion rather than merely flatten the output. A total-variation control yields +0.08 dB, indistinguishable from seed
noise, confirming that the effect is specific to Jacobian-based penalties rather
than to smoothness priors in general.

We report the negative results alongside the positive ones, and we do not claim a
temporal-flicker improvement large enough to be practically significant.

---

## 1. Motivation

The design goal of temporal upscalers — FSR [7], DLSS, and their descendants — is to
reconstruct a frame using information gathered across time. That is also their
main failure mode. When a scene is static and sensor noise is independent per
frame, the extra frames carry no signal about the current frame, only noise.
A network trained to minimise reconstruction error has no incentive to
distinguish the two.

We measured this directly. After 400 optimisation steps on a three-frame model
with no temporal regularisation, the two quantities below were observed. Both are
**squared** Frobenius norms — Hutchinson estimates [2] of `tr(JᵀJ)` for the relevant
block — not norm magnitudes:

| Quantity | Value (squared norm) |
|---|---|
| Cross-frame sensitivity, ‖∂ŷ/∂x_{t±1}‖²_F | 238.2 |
| Same-frame sensitivity, ‖∂ŷ/∂x_t‖²_F | 192.0 |
| **Ratio of squared norms** | **1.24** |

The ratio is computed on squared norms, so it is a ratio of energies, not of
derivative magnitudes; the corresponding ratio of norm magnitudes would be
√1.24 ≈ 1.11. We state it in squared terms throughout for consistency with the
penalty, which is itself a squared Frobenius norm.

The network's output depends more strongly on frames it is not asked to
reconstruct than on the one it is. At initialisation the ratio is 0 (the residual
branch is zero-initialised), so this is learned behaviour, not architecture.

## 2. Method

### 2.1 Objective

For a three-frame stack `x = [x_{t-1}, x_t, x_{t+1}]` and centre reconstruction
`ŷ_t = f_θ(x)`:

    L = ‖f_θ(x) − y_t‖²  +  γ · (1/p) · [ ‖∂ŷ_t/∂x_{t-1}‖²_F  +  ‖∂ŷ_t/∂x_{t+1}‖²_F ]

with `p` the input dimensionality. The Frobenius term is the smoothness prior used
by contractive autoencoders [1], applied here to a temporal input remainder rather
than to a single-frame reconstruction.

We evaluate **two variants**:

- **Selective (TRJ)**: the centre block `∂ŷ_t/∂x_t` is excluded, on the
  hypothesis that edge fidelity depends on same-frame sensitivity and that
  penalising it would blur the image.
- **Full**: all three blocks are penalised, including the centre.

The hypothesis behind the selective variant turns out to be **wrong** (§4.4).
Full-block penalisation costs essentially nothing in clean PSNR and gains more
under shift. We retain the selective variant in the results because it was the
a-priori design and the comparison is informative, but the recommendation is the
full-block form.

### 2.2 Estimating the penalty

The Frobenius norm is estimated by Hutchinson's method [2]:

    ‖J‖²_F = E_v[ ‖Jᵀv‖² ],   v ~ N(0, I) over outputs

A cheaper alternative — differentiating `Σ y²` — yields `2Jᵀy`, whose norm is a
single directional derivative rather than the Frobenius norm. We used the correct
Hutchinson estimator throughout; the two estimators agreed to within 1% in
validation (21,859 vs 22,043).

For the selective variant the estimate is restricted to the prev/next blocks of
`Jᵀv`, isolating cross-frame sensitivity by construction. The full variant sums
all three blocks.

**Implementation details.** Exactly **2 Hutchinson probes** are drawn per
optimisation step (`n_probes=2`), each with a fresh `v ~ N(0, I)` over the output
tensor, and the two estimates are averaged. This is a deliberate variance/cost
trade-off: the estimator is unbiased for any probe count, and 2 probes kept
per-step overhead near one extra backward pass while the seed-replication study
(§4.3, σ ≈ 0.11 dB on OOD PSNR) confirms run-to-run noise stayed well below the
effect size. No probe reuse across steps.

### 2.3 Balancing

A static coefficient is fragile: with γ=0.01 the penalty dominated reconstruction
by roughly 6× and clean PSNR collapsed by 4.1 dB. We instead fix a *gradient-norm
ratio* ρ and solve per step for

    γ = ρ · ‖∇_θ L_rec‖ / ‖∇_θ L_jac‖

smoothed by an EMA. Training begins with 500 steps of pure reconstruction so the
model first learns to recover edges, then the penalty is introduced at a constant
fraction of reconstruction gradient magnitude.

**The adaptive γ carries no autograd connection.** Both gradient norms are
obtained with `torch.autograd.grad(..., create_graph=False)`, whose results do not
require grad, and the ratio is then cast to a Python `float` before use. The
coefficient is therefore a pure scalar with no graph edge back to the parameters —
stronger than a `.detach()` on a tensor. It cannot leak gradient information or
accumulate unintended second-order terms, and `opt.step()` sees a constant
multiplier for that step.

### 2.4 Leak-free mask

An earlier version masked the penalty using gradients of the clean target, which
the model cannot see at inference. The mask is now computed from the degraded
input only, following a per-image gradient-percentile threshold.

## 3. Experimental setup

- **Training data**: 4,000 CIFAR-10 [3] training images (32×32), ×2 scale.
- **Degradation**: 3×3 box blur → antialiased bilinear downsample → Poisson shot
  noise at peak 60.
- **Model**: 6 residual blocks, 48 channels. Single-frame: 3→3 conv in.
  Temporal: 9→3 conv in (three frames), identical body.
- **Training**: AdamW, lr 2e-4, batch 24, 2,400 steps, 500-step warmup.
- **Metrics**: PSNR at clean input, at training noise (60), at heavier-than-trained
  noise (6), and lighter (200). Flicker: mean absolute frame-to-frame difference
  across 16 noisy realisations of static scenes.
- **Seed replication**: 3 seeds per configuration (Table 2, §4.4).
- **Public benchmarks**: Set5 [5] and Set14 [6] high-resolution images, downloaded from
  the canonical archives and cropped to 96×96 patches (40 and 112 patches).

## 4. Results

### 4.1 Held-out public benchmarks

Trained on CIFAR-10, evaluated on Set5 / Set14. Neither benchmark was seen during
training.

| Model | Set5 clean | Set5 noisy60 | **Set5 OOD 6** | Set14 clean | Set14 noisy60 | **Set14 OOD 6** |
|---|---|---|---|---|---|---|
| Single-frame | 28.79 | **26.24** | 15.09 | 25.47 | **24.13** | 14.52 |
| Temporal, no TRJ | **29.27** | 24.90 | 13.19 | **26.01** | 23.25 | 12.68 |
| Temporal + TRJ ρ=0.15 | 28.68 | 25.05 | 15.01 | 25.57 | 23.44 | 14.54 |
| Temporal + TRJ ρ=0.30 | 28.36 | 25.59 | **16.07** | 25.27 | 23.74 | **15.40** |

Two findings:

1. **Temporal context alone is harmful under shift.** No-TRJ temporal underperforms
   the single-frame model by 1.90 dB on Set5 and 1.84 dB on Set14 at heavy noise.
2. **TRJ restores and exceeds it.** +2.88 dB (Set5) and +2.72 dB (Set14) over
   no-TRJ, and +0.98 / +0.88 dB over the single-frame baseline. Monotonic in ρ on
   both benchmarks, on data from a different distribution than training.

### 4.2 In-distribution, single seed (CIFAR-10 training images)

These numbers come from the initial sweep and use the training images, not a held-out
split, so they measure fit rather than generalisation. Table 2 supersedes them with
three-seed means; we retain this table only to show the trend across ρ.

| ρ | clean | noisy | OOD heavy | OOD light | flicker |
|---|---|---|---|---|---|
| 0.00 | 23.98 | 21.65 | 12.52 | 23.33 | 0.0673 |
| 0.05 | 23.83 | 21.74 | 13.02 | 23.31 | 0.0648 |
| **0.15** | 23.60 | 21.81 | 14.21 | 23.16 | **0.0600** |
| **0.30** | 23.24 | 21.93 | **15.02** | 22.92 | 0.0689 |

### 4.3 Seed variance

Every configuration in Table 2 (§4.4) is a mean over three seeds rather than a
single run. Seed-to-seed standard deviation on OOD PSNR is **0.11–0.17 dB**, an
order of magnitude below the TRJ effect (+1.70 dB) and below the full-versus
selective gap (+0.75 dB, 4.7σ). The conclusions are therefore not artifacts of a
lucky initialisation.

Note that §4.2 above is a single-seed sweep; where the two disagree (flicker at
ρ=0.15), Table 2 is authoritative.

### 4.4 Controls: full versus selective Jacobian, and TV

Table 2 — all configurations at ρ=0.15, three seeds, identical model, schedule,
and warmup. Only the penalty term differs.

| Config | clean PSNR | OOD heavy PSNR | Δ OOD vs no-TRJ | flicker |
|---|---|---|---|---|
| Temporal, no regularisation | 24.059 ± 0.054 | 12.345 ± 0.112 | — | 0.0687 ± 0.0015 |
| + Total variation ρ=0.15 | 23.970 ± 0.051 | 12.422 ± 0.139 | **+0.077** | 0.0669 ± 0.0016 |
| + Selective Jacobian (TRJ) ρ=0.15 | 23.749 ± 0.092 | 14.040 ± 0.170 | **+1.695** | 0.0624 ± 0.0018 |
| + **Full Jacobian ρ=0.15** | 23.709 ± 0.062 | **14.789 ± 0.159** | **+2.444** | **0.0591 ± 0.0016** |

Three conclusions, in decreasing order of confidence:

**(a) The gain is specific to Jacobian penalties, not smoothing.** Total variation
with the same balancing and budget produces +0.077 dB, well inside the seed
standard deviation of 0.112 dB. It is statistically indistinguishable from no
regularisation. The effect therefore comes from penalising *which inputs the
network depends on*, not from smoothing the output.

**(b) Full-block penalisation is better than selective.** Contrary to the
hypothesis in §2.1, sparing the centre block buys no clean-PSNR protection:
full Jacobian is +0.749 dB better on OOD PSNR (4.7σ) at a clean cost difference
of −0.040 dB, i.e. within noise. A plausible reason is that the centre block at
ρ=0.15 is being constrained only relatively — the ratio fixes total penalty
gradient, so including the centre redistributes rather than amplifies.

**(c) The selective variant is not a mistake, just not the optimum.** It still
beats both controls substantially. We report both because the a-priori reasoning
was reasonable and the empirical refutation is the more useful finding.

## 4.5 Real video motion (Vimeo-90K)

Sections 4.1–4.4 build the temporal stack by degrading a single image three
times. That tests cross-frame sensitivity, but the neighbours carry no genuine
motion, which is a favourable case for a penalty that suppresses cross-frame
dependence. Vimeo-90K [4] provides consecutive frames of real motion, so it is the
necessary test of whether the result generalises.

Frames are cropped to 128×128 and degraded independently (blur, ×2 downsample,
Poisson peak 60); the centre frame is the target. Three further conditions
perturb the neighbours:

- **Shuffled**: neighbours taken from other clips. Noisiness is unchanged,
  correspondence is destroyed.
- **Misaligned**: neighbours displaced by a random offset in ±6 px, then border
  pixels zeroed. This is the analogue of imperfect temporal registration for a
  model that consumes pixels rather than motion vectors. Measured perturbation is
  0.083 mean absolute difference against a natural adjacent-frame difference of
  0.0365, i.e. roughly 2.3× real motion, with 4% of pixels zeroed.

Table 3 — Vimeo-90K, three seeds per condition. Deltas are **within-condition**
(penalised against that condition's own unpenalised baseline), because the three
baselines differ by up to 0.47 dB for reasons we do not fully explain.

| Condition | clean | OOD heavy | Δ vs own baseline |
|---|---|---|---|
| True neighbours, no penalty | 27.64 | 15.69 | — |
| True neighbours, TRJ ρ=0.15 | 26.93 | **18.58** | **+2.89** |
| True neighbours, TRJ ρ=0.30 | 26.45 | **20.70** | **+5.01** |
| Shuffled, no penalty | 27.26 | 15.58 | — |
| Shuffled, TRJ ρ=0.30 | 26.86 | **17.69** | **+2.12** |
| Misaligned, no penalty | 27.26 | 15.22 | — |
| Misaligned, TRJ ρ=0.30 | 26.69 | **18.47** | **+3.26** |

Three readings:

**(a) The effect replicates on real motion.** +2.89 dB at ρ=0.15 matches the
+2.88 dB obtained on Set5 almost exactly. Two datasets, different content,
different resolution, same effect size. Seed standard deviation is 0.33 dB, so
the result is roughly 9σ.

**(b) There are two mechanisms.** TRJ helps even when neighbours are unrelated
(+2.12 dB), which is noise suppression and matches the paper's original claim.
It helps substantially more when neighbours are genuine consecutive frames
(+5.01 dB), an extra **+2.89 dB** that smoothness alone would not produce. The
penalty appears to let the model *exploit* real temporal structure while
suppressing unattributable variation — the opposite of a blanket smoothness
prior, which is consistent with the TV control in §4.4.

**(c) The motion benefit is registration-sensitive.** With neighbours displaced
by ±6 px the gain falls to +3.26 dB, roughly a third of the way from the
true-motion result back toward the shuffled floor. TRJ remains clearly beneficial
under imperfect alignment, but the additional benefit from true motion depends on
correspondence being approximately correct.

## 5. Negative and ambiguous results

**Temporal flicker improves only modestly.** Over three seeds the selective
variant reduces flicker by 9.2% (ρ=0.15); the single-seed sweep at the same
setting showed 10.8%, and we quote the three-seed figure as the more reliable
one. At ρ=0.30 flicker rises again and is slightly worse than baseline. We do not
have a confirmed explanation for the non-monotonicity and report it as
unexplained. The 30% reduction we initially targeted was not achieved.

**Clean-input PSNR degrades.** TRJ at ρ=0.30 falls 0.91 dB below no-TRJ temporal
on Set5 and below the single-frame model on clean input. The method trades
clean fidelity for robustness and is not a Pareto improvement in general.

**The core hypothesis behind TRJ was refuted.** We predicted that penalising the
centre block would blur edges. It does not: full-block penalisation matches
selective on clean PSNR and beats it on robustness. The paper's original framing —
that *sparing* the centre is the contribution — is incorrect, and the results are
reported accordingly.

**The Vimeo baselines differ more than they should.** The three unpenalised
conditions score 15.69, 15.58 and 15.22 dB OOD despite identical centre frames
and identical training targets; only the neighbour frames differ. The spread of
0.47 dB exceeds seed variation (≈0.18 dB) and we do not have a confirmed
explanation. All reported gains are within-condition for this reason.

**TV is a genuine control, not a straw man.** TV at the same gradient ratio gives
a nominal +0.08 dB and a 2.6% flicker reduction — directionally consistent with
"regularisation helps a little," but an order of magnitude below TRJ. The
distinction between the two is the entire contribution.

**The penalty is only beneficial in the temporal setting.** Applying it to a
single-frame model — where the "neighbours" are the same frame — produced 22.04 dB
against 26.18 dB for an unregularised baseline. The gain requires frames that are
actually distinct inputs.

## 6. Limitations

- **Single dataset for training**, single degradation operator, ×2 scale only.
- **No learned degradation pipeline** (Real-ESRGAN-style [8]) and no real sensor
  noise; all distributions are synthetic Poisson.
- **Not compared against temporal models with recurrence or flow warping**,
  which is how production upscalers handle this problem.
- **The public benchmark evaluation uses our own degradations**, not the
  benchmark's standard bicubic-downsample LR/HR pairs, so numbers are not
  comparable to published SISR leaderboards.
- **CIFAR-10 is 32×32**; models trained there may not reflect full-resolution
  behaviour.
- **Misalignment is a proxy for motion-vector error**, not the thing itself. This
  model consumes pixels and has no motion-vector input, so corrupted MVs cannot
  be injected; a spatial displacement is the closest available analogue.
- **No comparison against aligned recurrent models** such as BasicVSR [9], which
  would be 24× larger (6.3M parameters) and use explicit optical flow. The claim
  here concerns the effect of a Jacobian penalty within a fixed architecture, not
  absolute super-resolution quality.

## 7. Reproducibility and compute

Code and artifact manifests accompany this report. All experiments ran on Modal
A100-40GB instances; total wall-clock time was on the order of 4 GPU-hours.

### 7.1 Analytic FLOPs

These are convolution FLOPs counted analytically from the architecture
(`2·C_in·C_out·k²·H·W` per conv, MACs doubled), **not** measured with
`torch.utils.flop_counter`. Autograd bookkeeping, mask construction and Poisson
sampling are excluded.

Inference, per 96×96 patch at ×2:

| Model | FLOPs | per input pixel |
|---|---|---|
| Single-frame (255,948 params) | 4.71 GFLOP | 511 kFLOP |
| Three-frame temporal (258,540 params) | 4.75 GFLOP | 516 kFLOP |

Temporal context costs **1%** more compute than single-frame: the extra six input
channels are absorbed by a 9-channel head convolution, and the shared residual
body dominates both variants (96% of total). For reference, a 1080p frame is
**1.07 TFLOP**. Three frames are cheap; the expense is memory and latency, not
arithmetic.

Training: one step at batch 24 is 0.342 TFLOP forward+backward. The TRJ penalty
requires a double-backward per probe, and with two probes per step adds 0.456
TFLOP — a **2.33× multiplier** on training cost.

Total across the major runs (24 training runs, 2,400 steps each unless noted,
excluding validation-only jobs): **approximately 33 PFLOP**.

For calibration, a single forward pass of a 321B-parameter language model over a
1,000-token prompt is about 1.9 PFLOP, so the whole study is roughly equivalent
to 17 such passes.

---

## Appendix A: Artifacts

- `artifacts/sr_strip.png` — ground truth / bicubic / TRJ across 8 scenes.
- `artifacts/sr_flicker.png` — frame-to-frame difference heatmaps.

Mean flicker against *bicubic* (not against the trained baseline) is 0.1301 →
0.0676 on that scene set; these are different quantities and should not be
conflated.

## Appendix B: What would strengthen this

1. ~~A competing-prior control (TV)~~ — completed; see Table 2. Generic smoothness
   does not reproduce the gain.
2. ~~Full-versus-selective block comparison~~ — completed; see Table 2. The
   selective hypothesis was refuted; full-block penalisation is preferable.
3. Evaluation on DIV2K validation with standard ×2 bicubic LR/HR pairs for
   comparability with published work.
4. Recurrence or explicit alignment to test whether TRJ complements, rather than
   substitutes for, warp-based temporal fusion.

---

## References

[1] S. Rifai, P. Vincent, X. Muller, X. Glorot, Y. Bengio. Contractive
Auto-Encoders: Explicit Invariance During Feature Extraction. ICML, 2011.

[2] M. F. Hutchinson. A stochastic estimator of the trace of the influence matrix
for Laplacian smoothing splines. Communications in Statistics — Simulation and
Computation, 19(2):433–450, 1990.

[3] A. Krizhevsky. Learning multiple layers of features from tiny images.
Technical report, University of Toronto, 2009.

[4] T. Xue, B. Chen, J. Wu, D. Wei, W. T. Freeman. Video Enhancement with Task-
Oriented Flow. International Journal of Computer Vision, 127(8):1106–1125, 2019.

[5] M. Bevilacqua, A. Roumy, C. Guillemot, M.-L. Alberi-Morel. Low-complexity
single-image super-resolution based on nonnegative neighbor embedding. BMVC, 2012.

[6] R. Zeyde, M. Elad, M. Protter. On single image scale-up using sparse-
representations. Curves and Surfaces, 2010.

[7] AMD. FidelityFX Super Resolution. GPUOpen, 2021.

[8] X. Wang, L. Xie, C. Dong, Y. Shan. Real-ESRGAN: Training Real-World Blind
Super-Resolution with Pure Synthetic Data. ICCV Workshops, 2021.

[9] K. C. K. Chan, X. Wang, K. Yu, C. Dong, C. C. Loy. BasicVSR: The Search for
Essential Components in Video Super-Resolution and Beyond. CVPR, 2021.
