# Muon from Scratch

A from-scratch PyTorch implementation of the **Muon** optimizer, benchmarked against AdamW on a small GPT trained on a single GPU.

## What is Muon?

Muon (MomentUm Orthogonalized by Newton–Schulz), introduced by Keller Jordan (2024), updates each 2D weight matrix with an *orthogonalized* version of its momentum. Every step, the momentum matrix goes through a few Newton–Schulz iterations that push its singular values toward 1. This evens out the update across all directions, so a few dominant directions don't take over.

Moonshot AI's *Muon is Scalable for LLM Training* (2025) added weight decay and per-matrix update scaling. With those changes they reported roughly 2× the compute efficiency of AdamW under compute-optimal training, and later used the optimizer to train Kimi K2.

## Question

**Does Muon's speedup over AdamW still hold for a ~10M parameter GPT on one GPU?**

## Setup

- **Model:** 6-layer GPT, 384 dim, 6 heads (~10.7M params), untied output head
- **Data:** Tiny Shakespeare, character-level (90/10 train/val split)
- **Hardware:** Google Colab T4
- **Schedule:** linear warmup + cosine decay, gradient clipping at 1.0
- **Fairness:** both optimizers get learning-rate sweeps; wall-clock time excludes evaluation
- **Muon scope:** Muon updates hidden 2D matrices only; embeddings, output head and LayerNorm stay on AdamW (standard practice)

## Usage

    python train.py --optimizer adamw --lr 1e-3

Each run logs `step, train_loss, val_loss, elapsed_s` to `results/<run_name>.csv`.

## Results

_In progress. Single seed, learning rates not yet tuned._

### Tiny Shakespeare (char-level, ~1M chars)

| Optimizer | Dropout | Best val loss | Step |
|---|---|---|---|
| AdamW | 0.0 | 1.5226 | 800 |
| AdamW | 0.2 | **1.4808** | 1300 |
| Muon  | 0.2 | 1.5036 | 900 |

Muon reaches lower train loss faster, but the dataset is too small: it overfits sooner, so its best val loss ends up worse. To test optimization speed without data limits, the next runs use TinyStories (100MB, never repeated in a run).

## Roadmap

- [x] Small GPT + AdamW baseline
- [x] Newton–Schulz iteration + Muon optimizer
- [x] TinyStories dataset (removes overfitting)
- [ ] Learning-rate sweeps for both optimizers
- [ ] Multi-seed comparison: loss vs. steps and loss vs. wall-clock
- [ ] Ablations (Newton–Schulz steps, Moonshot's update scaling)
- [ ] Write-up

## References

- K. Jordan et al., *Muon: An optimizer for hidden layers in neural networks* (2024)
- J. Liu et al. (Moonshot AI), *Muon is Scalable for LLM Training* (2025)
- A. Karpathy, *nanoGPT*