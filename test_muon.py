"""Sanity checks for Newton-Schulz and Muon. Run: python test_muon.py"""
import torch

from muon import Muon, newton_schulz

torch.manual_seed(0)

# 1. Newton-Schulz should squeeze singular values towards 1.
#    Shapes match our model: square (attn proj), tall (mlp proj), wide (qkv, mlp fc).
#    With only 5 steps, a few very tiny singular values stay small; that's expected.
for shape in [(384, 384), (384, 1536), (1152, 384), (1536, 384)]:
    G = torch.randn(shape)
    sv = torch.linalg.svdvals(newton_schulz(G))
    frac = ((sv > 0.5) & (sv < 1.3)).float().mean().item()
    print(f"NS {str(shape):12s} max sv {sv.max():.3f} | {frac:.1%} of sv in [0.5, 1.3]")
    assert sv.max() < 1.3 and frac > 0.95, "Newton-Schulz did not orthogonalize"

# 2. With Moonshot scaling, the update RMS should be ~0.2 (like AdamW).
W = torch.nn.Parameter(torch.zeros(1536, 384))
opt = Muon([W], lr=1.0, weight_decay=0.0, momentum=0.0)
W.grad = torch.randn_like(W)
opt.step()
rms = W.detach().pow(2).mean().sqrt().item()
print(f"Muon update RMS (moonshot scale): {rms:.3f}  (target ~0.2)")
assert 0.15 < rms < 0.25

print("all tests passed")