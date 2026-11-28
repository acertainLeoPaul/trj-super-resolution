# Temporal Radioactive Jacobian Regularization

Code and artifacts for *Temporal Radioactive Jacobian Regularization for
Multi-Frame Super-Resolution Under Distribution Shift*.

**[📄 Read the paper (PDF)](PAPER.pdf)**

> **Status:** technical report. Not peer reviewed. Single training dataset,
> synthetic degradations only. See §6 of the paper for limitations.

## The result in one paragraph

A three-frame super-resolution model trained without temporal regularisation
performs *worse* than a single-frame model on heavily noised inputs, because it
learns to depend on neighbouring frames whose noise is independent of the signal.
Penalising the input-output Jacobian of the reconstruction (TRJ) recovers and
exceeds the single-frame baseline: **+2.88 dB / +2.72 dB** heavy-noise PSNR on
held-out Set5 / Set14 over an identical temporal model. A total-variation control
given the same budget yields only **+0.08 dB**, so the effect is specific to
Jacobian-based penalties rather than smoothing in general. A full-block control
scores **+2.44 dB** against the selective variant's +1.70 dB, which refuted our
initial hypothesis that sparing the centre block preserves clean fidelity.

## Key numbers (CIFAR-10, 3 seeds)

| Config | clean PSNR | OOD heavy PSNR | flicker |
|---|---|---|---|
| Temporal, no regularisation | 24.059 ± 0.054 | 12.345 ± 0.112 | 0.0687 |
| Temporal + TV ρ=0.15 | 23.970 ± 0.051 | 12.422 ± 0.139 | 0.0669 |
| Temporal + TRJ ρ=0.15 | 23.749 ± 0.092 | **14.040 ± 0.170** | 0.0624 |
| Temporal + full Jacobian ρ=0.15 | 23.709 ± 0.062 | **14.789 ± 0.159** | 0.0591 |

## Layout

| File | Purpose |
|---|---|
| `PAPER.pdf` | **the report** (canonical) |
| `src/PAPER.md` | markdown source for the PDF |
| `zenodo.json` | Zenodo deposition metadata |
| `model.py` | single-frame SR network |
| `temporal.py` | 3-frame temporal model + TRJ penalty |
| `loss.py` | Jacobian estimators (Hutchinson and JVP), masking |
| `train.py` | single-frame training, Modal image definition |
| `bench.py` | temporal training, evaluation, artifact rendering |
| `paper_experiments.py` | seeded controls: TV, full-Jacobian, public benchmarks |
| `pdfgen.py` | markdown → PDF renderer (`build`, `preview`) |
| `artifacts/` | strip and flicker-heatmap PNGs |

## Reproducing

Everything runs on Modal. You need a Modal account and an API token.

```bash
modal run paper_experiments.py::fetch_benchmarks
modal run paper_experiments.py::paper_run --seeds 3 --steps 2400
modal run paper_experiments.py::full_control --seeds 3 --ratio 0.15
modal run paper_experiments.py::bench_public --which Set5,Set14
modal run bench.py::artifacts
modal run pdfgen.py::build
```

## Configuration

| Parameter | Value |
|---|---|
| Model | 6 residual blocks, width 48 |
| Single-frame input | 3 channels |
| Temporal input | 9 channels (`[t-1, t, t+1]`, centre = channels 3:6) |
| Optimiser | AdamW, lr 2e-4, wd 0.01 |
| Schedule | 2,400 steps, 500-step reconstruction warmup |
| Batch | 24 |
| Hutchinson probes | 2 per step |
| γ | derived per step, `γ = ρ·‖∇L_rec‖/‖∇L_jac‖`, EMA 0.95 |
| Degradation | 3×3 box blur → antialias bilinear ↓2 → Poisson(peak 60) |

## Honest caveats

- **Clean PSNR drops** ~0.3 dB at ρ=0.15 versus unregularised temporal, and TRJ
  falls below the single-frame model on clean input at ρ=0.30.
- **Temporal flicker improves only 9.2%** (three-seed mean), and reverses at
  ρ=0.30. We do not have a confirmed explanation for the non-monotonicity.
- **The Set5/Set14 numbers use our own degradation pipeline**, not each
  benchmark's standard LR/HR pairs, so they are not comparable to published SISR
  leaderboards.
- **Only CIFAR-10 was used for training** (32×32). Behaviour at full resolution
  is untested.
- **The full-Jacobian control is included** — see Table 3 — because it bears on
  whether sparing the centre block is actually necessary.

## Citation

```bibtex
@techreport{paul2026trj,
  title  = {Temporal Radioactive Jacobian Regularization for Multi-Frame
            Super-Resolution Under Distribution Shift},
  author = {Paul, Leo},
  year   = {2026},
  note   = {Technical report}
}
```

## License

- **Code** (`*.py`): [Apache License 2.0](LICENSE) — includes an explicit patent
  grant. Copyright 2026 Leo Paul.
- **Paper and figures** (`PAPER.pdf`, `src/PAPER.md`, `artifacts/`):
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — reuse with
  attribution.
- **Benchmark images** (Set5, Set14): third-party, not redistributed. Downloaded
  at runtime into a gitignored `data/` directory; they retain their original
  terms.

SPDX identifier for the code: `Apache-2.0`.
